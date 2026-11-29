"""CLI entrypoint for the prompt-evaluation engine.

Usage:
    python main.py --task tasks/<name> --dry-run          # validate only, no calls
    python main.py --task tasks/<name>                    # full run
    python main.py --task tasks/<name> --run-id <run-id>  # resume a run

Flow:
    1. Load and validate the engine config, the task folder and the documents.
    2. (dry-run) print the planned matrix and stop.
    3. Write run metadata and a snapshot of the prompts and schema.
    4. Run the pending (doc x model) cells -> results.jsonl + run.log.
    5. Aggregate -> ranked summary.csv and final metadata.

Exit codes: 0 done, 1 no cell succeeded, 2 invalid config/task, 3 resume refused,
4 run failed, 130 interrupted.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from src.config import Config, ConfigError, load_config
from src.loader import Document, LoaderError, load_documents
from src.reporter import aggregate, format_cell, write_csv
from src.run_state import (
    ResumeError,
    cell_id,
    check_resumable,
    fingerprint,
    fingerprint_components,
    latest_records,
    read_metadata,
    snapshot_task,
    write_metadata,
)
from src.runner import STATUS_JUDGE_FAILED, STATUS_OK, FatalRunError, run_matrix
from src.task import Task, TaskError, expected_key, load_task

_RUN_ID_PATTERN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*")


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _run_id(text: str) -> str:
    if not _RUN_ID_PATTERN.fullmatch(text):
        raise argparse.ArgumentTypeError("use only letters, digits, '.', '_' and '-'")
    return text


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate an extraction task across several Bedrock models."
    )
    parser.add_argument("--task", required=True, help="Task folder, e.g. tasks/example.")
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to the engine config (default: config.yaml).",
    )
    parser.add_argument(
        "--docs-dir",
        default=None,
        help="Read documents from this folder instead of <task>/docs.",
    )
    parser.add_argument(
        "--limit",
        type=_positive_int,
        default=None,
        help="Only evaluate the first N documents (sorted by name).",
    )
    parser.add_argument(
        "--run-id",
        type=_run_id,
        default=None,
        help="Run id (default: UTC timestamp). Reuse it to resume a run.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config and task files and print the matrix size. No model calls.",
    )
    return parser.parse_args(argv)


def _default_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")


def _print_dry_run(
    cfg: Config, task: Task, docs_dir: Path, documents: list[Document]
) -> None:
    region = cfg.aws.region
    with_expected = sum(task.expected_for(d)[0] for d in documents)
    cells = len(documents) * len(cfg.models)
    print("=== DRY RUN ===")
    print(f"Task          : {task.name} ({task.root})")
    print(f"Region        : {region}")
    print(f"Profile       : {cfg.aws.profile or '(default chain)'}")
    print(f"Docs dir      : {docs_dir}")
    print(f"Documents     : {len(documents)} ({with_expected} with expected answers)")
    print(f"Models        : {len(cfg.models)}")
    for m in cfg.models:
        print(f"                - {m.label} [{m.resolved_id(region)}] ({m.inference})")
    print(f"Judge         : {cfg.judge.label} [{cfg.judge.resolved_id(region)}]")
    print(f"Concurrency   : {cfg.run.concurrency}")
    print(f"Matrix        : {len(documents)} docs x {len(cfg.models)} models = {cells} cells")
    print(f"Planned calls : up to {cells * 2} (extract + judge), excluding retries")
    print("\nConfig and task files are valid. No model was called.")


def main(argv: list[str] | None = None, client=None) -> int:
    """Run the CLI. ``client`` injects a Bedrock-compatible client (for tests)."""
    args = _parse_args(argv if argv is not None else sys.argv[1:])
    # Never let an unprintable character abort a run on a legacy console.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    try:
        cfg = load_config(args.config)
        task = load_task(args.task)

        run_id = args.run_id or _default_run_id()
        run_dir = Path(cfg.output.local_dir) / task.name / run_id
        previous = read_metadata(run_dir)

        # On resume, omitted --docs-dir / --limit fall back to the stored values.
        stored = previous or {}
        docs_dir = Path(args.docs_dir or stored.get("docs_dir") or task.docs_dir).resolve()
        limit = args.limit if args.limit is not None else stored.get("limit")
        documents = load_documents(docs_dir, limit)

        components = fingerprint_components(cfg, task, documents)
        if previous is not None:
            check_resumable(previous, components)
    except ConfigError as exc:
        print(f"[config error] {exc}", file=sys.stderr)
        return 2
    except (TaskError, LoaderError) as exc:
        print(f"[task error] {exc}", file=sys.stderr)
        return 2
    except ResumeError as exc:
        print(f"[resume error] {exc}", file=sys.stderr)
        return 3

    all_stems = {
        expected_key(p.relative_to(docs_dir).as_posix())
        for p in docs_dir.rglob("*")
        if p.suffix.lower() == ".md"
    }
    for orphan in sorted(set(task.expected) - all_stems):
        print(f"[warning] expected/{orphan}.json matches no document.", file=sys.stderr)

    if args.dry_run:
        _print_dry_run(cfg, task, docs_dir, documents)
        return 0

    jsonl_path = run_dir / "results.jsonl"
    csv_path = run_dir / "summary.csv"
    log_path = run_dir / "run.log"
    run_dir.mkdir(parents=True, exist_ok=True)

    region = cfg.aws.region
    now = _now()
    metadata = {
        "run_id": run_id,
        "task": task.name,
        "status": "running",
        "started_at": stored.get("started_at", now),
        "updated_at": now,
        "region": region,
        "docs_dir": str(docs_dir),
        "limit": limit,
        "documents": [d.doc_id for d in documents],
        "models": [
            {"id": m.resolved_id(region), "label": m.label, "inference": m.inference}
            for m in cfg.models
        ],
        "judge": {"id": cfg.judge.resolved_id(region), "label": cfg.judge.label},
        "inference_params": vars(cfg.inference_params),
        "fingerprint": fingerprint(components),
        "fingerprint_components": components,
        "cells_total": len(documents) * len(cfg.models),
    }
    write_metadata(run_dir, metadata)
    matrix = [
        cell_id(d.doc_id, m.resolved_id(region)) for d in documents for m in cfg.models
    ]

    def abort(status: str, message: str, detail: str, exit_code: int) -> int:
        """Record an early stop. Best effort: the disk itself may be failing."""
        try:
            records = _matrix_records(jsonl_path, matrix)
            metadata.update(_counts(records), status=status, error=detail, updated_at=_now())
            write_metadata(run_dir, metadata)
        except Exception as exc:  # noqa: BLE001
            print(f"[warning] metadata not updated: {type(exc).__name__}", file=sys.stderr)
        text = f"[run {status}] {message} Resume with --run-id {run_id}."
        print(text, file=sys.stderr, flush=True)
        try:
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(text + "\n")
        except OSError:
            pass
        return exit_code

    try:
        snapshot_task(task, run_dir)
        with log_path.open("a", encoding="utf-8", errors="replace") as log_file:

            def log(message: str) -> None:
                print(message, flush=True)
                log_file.write(message + "\n")
                log_file.flush()

            log(
                f"Run id: {run_id} task={task.name} started={now}\n"
                f"Matrix: {len(documents)} docs x {len(cfg.models)} models = "
                f"{metadata['cells_total']} cells"
            )
            evaluated = run_matrix(
                cfg,
                task,
                documents,
                jsonl_path,
                progress=lambda done, total, cell: log(
                    format_cell(done, total, cell, cfg.judge.label)
                ),
                client=client,
            )
            log(f"Evaluated {evaluated} cells in this invocation.")

            records = _matrix_records(jsonl_path, matrix)
            ranked = aggregate(records)
            write_csv(ranked, csv_path)

            counts = _counts(records)
            judge_failed = counts["cells_by_status"].get(STATUS_JUDGE_FAILED, 0)
            ok = counts["cells_by_status"].get(STATUS_OK, 0)
            metadata.update(
                counts,
                status="completed",
                updated_at=_now(),
                cells_evaluated_last_invocation=evaluated,
                ranking_incomplete=bool(judge_failed),
            )
            write_metadata(run_dir, metadata)

            _log_ranking(log, ranked)
            if judge_failed:
                log(
                    f"\nWARNING: ranking is INCOMPLETE: {judge_failed} cells are "
                    "judge_failed, so faithfulness and relevance were not used to rank. "
                    "Resume the run to fix it."
                )
            if len(records) > ok:
                log(
                    f"\n{len(records) - ok} cells are not ok. Retry them with: "
                    f"--task {args.task} --run-id {run_id}"
                )
            log(f"\nResults: {run_dir}")
            if not ok:
                log("[run error] No cell succeeded.")
                return 1
    except KeyboardInterrupt:
        return abort("interrupted", "Interrupted by user.", "KeyboardInterrupt", 130)
    except FatalRunError as exc:
        return abort("failed", f"{exc}.", str(exc), 4)
    except Exception as exc:  # noqa: BLE001 - e.g. unknown AWS profile, disk full
        # Only the type is shown; the full detail goes to run-metadata.json.
        return abort("failed", f"{type(exc).__name__}.", repr(exc), 4)
    return 0


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _matrix_records(jsonl_path: Path, matrix: list[str]) -> list[dict]:
    """Latest record of each cell in the current matrix."""
    latest = latest_records(jsonl_path)
    return [latest[c] for c in matrix if c in latest]


def _counts(records: list[dict]) -> dict:
    return {
        "cells_recorded": len(records),
        "cells_by_status": dict(Counter(r["status"] for r in records)),
    }


def _log_ranking(log, ranked) -> None:
    log("\n=== RANKING (success rate, accuracy, faithfulness, relevance) ===")
    for agg in ranked:
        row = {k: ("-" if v == "" else v) for k, v in agg.to_row().items()}
        log(
            f"  #{agg.rank} {row['model_label']:<22} success={row['success_rate']} "
            f"acc={row['accuracy_avg']} faith={row['faithfulness_avg']} "
            f"rel={row['relevance_avg']} ok={row['cells_ok']}/{row['cells_total']}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
