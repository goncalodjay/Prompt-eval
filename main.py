"""CLI entrypoint for the prompt-evaluation pipeline.

Usage:
    python main.py --config config.yaml --dry-run   # validate only, no calls
    python main.py --config config.yaml             # full run
    python main.py --config config.yaml --no-upload # run but keep results local

Flow:
    1. Load & validate config.
    2. (dry-run) report unfilled placeholders and the planned matrix size, stop.
    3. Load documents from S3.
    4. Run the (doc x model) matrix -> raw JSONL (resumable).
    5. Aggregate -> ranked CSV + metadata.
    6. Upload artifacts to S3 (unless --no-upload).
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.config import ConfigError, load_config, validate_placeholders
from src.loader import load_documents
from src.reporter import aggregate, upload_to_s3, write_csv, write_metadata
from src.runner import run_matrix


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a Bedrock extraction prompt across many models."
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to the YAML config (default: config.yaml).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config and report the planned matrix without calling AWS.",
    )
    parser.add_argument(
        "--no-upload",
        action="store_true",
        help="Run the evaluation but do not upload results to S3.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Override the run id (default: UTC timestamp). Reuse to resume a run.",
    )
    return parser.parse_args(argv)


def _default_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv if argv is not None else sys.argv[1:])

    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"[config error] {exc}", file=sys.stderr)
        return 2

    warnings = validate_placeholders(cfg)

    if args.dry_run:
        print("=== DRY RUN ===")
        print(f"Region        : {cfg.aws.region}")
        print(f"Profile       : {cfg.aws.profile or '(default chain)'}")
        print(f"Input         : s3://{cfg.input.bucket}/{cfg.input.prefix} (*{cfg.input.suffix})")
        print(f"Output        : s3://{cfg.output.bucket}/{cfg.output.prefix}")
        print(f"Models        : {len(cfg.models)}")
        for m in cfg.models:
            print(f"                - {m.label} [{m.resolved_id(cfg.aws.region)}] ({m.inference})")
        print(f"Judge         : {cfg.judge.label} [{cfg.judge.resolved_id(cfg.aws.region)}]")
        print(f"Concurrency   : {cfg.run.concurrency}")
        print(f"Extraction tool: {cfg.extraction_tool.name}")
        max_docs = cfg.input.max_documents if cfg.input.max_documents is not None else "all"
        print(f"Max documents : {max_docs}")
        print(
            f"Planned calls : up to {len(cfg.models)} models x N docs x 2 "
            "(extract + judge)"
        )
        if warnings:
            print("\n[!] Unfilled placeholders detected:")
            for w in warnings:
                print(f"    - {w}")
            print("\nFill these in config.yaml before a real run.")
        else:
            print("\nNo placeholder warnings. Config looks ready.")
        return 0

    # Real run: refuse to proceed if placeholders are clearly unfilled.
    if warnings:
        print("[!] Cannot start a real run - config still has placeholders:", file=sys.stderr)
        for w in warnings:
            print(f"    - {w}", file=sys.stderr)
        print("Run with --dry-run to review, then fill config.yaml.", file=sys.stderr)
        return 3

    run_id = args.run_id or _default_run_id()
    local_dir = Path(cfg.output.local_dir) / run_id
    jsonl_path = local_dir / "results.jsonl"
    csv_path = local_dir / "summary.csv"
    meta_path = local_dir / "run-metadata.json"

    print(f"Run id: {run_id}")
    print(f"Loading documents from s3://{cfg.input.bucket}/{cfg.input.prefix} ...")
    documents = load_documents(cfg)
    if not documents:
        print("[!] No documents found under the input prefix. Nothing to do.", file=sys.stderr)
        return 4
    print(f"Loaded {len(documents)} documents.")

    total_cells = len(documents) * len(cfg.models)
    print(
        f"Matrix: {len(documents)} docs x {len(cfg.models)} models = "
        f"{total_cells} cells (each = 1 extraction + 1 judge call)."
    )

    def _progress(done: int, total: int, rec) -> None:
        status = rec.status
        faith = rec.faithfulness_avg
        faith_str = f"{faith:.2f}" if isinstance(faith, (int, float)) else "-"
        print(
            f"  [{done}/{total}] {rec.model_label} :: {rec.doc_id} "
            f"-> {status} (faith={faith_str})"
        )

    print("Running matrix (resumable checkpoint at results.jsonl)...")
    evaluated = run_matrix(cfg, documents, jsonl_path, progress=_progress)
    print(f"Evaluated {evaluated} new cells this run.")

    print("Aggregating results -> summary.csv ...")
    aggregates = aggregate(jsonl_path)
    write_csv(aggregates, csv_path)
    write_metadata(cfg, run_id, meta_path, evaluated)

    ranked = sorted(aggregates, key=lambda a: a.sort_key(), reverse=True)
    print("\n=== RANKING (by faithfulness, then relevance) ===")
    for rank, agg in enumerate(ranked, start=1):
        row = agg.to_row()
        print(
            f"  #{rank} {row['model_label']:<22} "
            f"faith={row['faithfulness_avg']} rel={row['relevance_avg']} "
            f"ok={row['cells_ok']}/{row['cells_total']}"
        )

    if args.no_upload:
        print(f"\nResults kept locally in: {local_dir}")
        return 0

    print("\nUploading artifacts to S3 ...")
    uri = upload_to_s3(cfg, run_id, [jsonl_path, csv_path, meta_path])
    print(f"Uploaded to: {uri}")
    print(f"Local copy : {local_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
