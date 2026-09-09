"""Matrix orchestration: runs (document x model) cells, judges each, and
checkpoints results to a JSONL file so runs are resumable.

Concurrency is bounded by a thread pool (Bedrock calls are I/O bound). Each
completed cell is appended to the JSONL under a lock, so a crash mid-run only
loses in-flight cells; a re-run with ``resume: true`` skips finished cells.
"""

from __future__ import annotations

import dataclasses
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .config import Config, ModelSpec
from .extractor import ExtractionResult, extract, make_bedrock_client
from .judge import JudgeResult, judge_extraction
from .loader import Document


def cell_id(doc_id: str, model_id: str) -> str:
    """Stable identity for one matrix cell."""
    return f"{doc_id}||{model_id}"


@dataclass
class CellResult:
    """A single (document x model) evaluation record written to JSONL."""

    cell_id: str
    doc_id: str
    doc_key: str
    model_id: str
    model_label: str
    status: str  # "ok" | "extraction_failed" | "judge_failed"
    # Extraction outcome
    extraction: dict[str, Any] | None
    extraction_error: str | None
    extraction_latency_ms: int
    extraction_input_tokens: int
    extraction_output_tokens: int
    extraction_attempts: int
    stop_reason: str | None
    # Judge outcome
    faithfulness_avg: float | None
    relevance_avg: float | None
    judge_fields: list[dict[str, Any]]
    judge_comment: str | None
    judge_error: str | None
    judge_latency_ms: int
    judge_input_tokens: int
    judge_output_tokens: int
    timestamp: str


def _load_done_cells(jsonl_path: Path) -> set[str]:
    """Read an existing checkpoint file and return the set of finished cells."""
    done: set[str] = set()
    if not jsonl_path.is_file():
        return done
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            cid = rec.get("cell_id")
            if cid:
                done.add(cid)
    return done


def _evaluate_cell(
    client,
    cfg: Config,
    doc: Document,
    model: ModelSpec,
) -> CellResult:
    """Run extraction + judge for one cell and package the result."""
    ts = datetime.now(timezone.utc).isoformat()
    resolved = model.resolved_id(cfg.aws.region)

    ext: ExtractionResult = extract(client, cfg, model, doc.body)
    if not ext.ok or ext.extraction is None:
        return CellResult(
            cell_id=cell_id(doc.doc_id, model.id),
            doc_id=doc.doc_id,
            doc_key=doc.key,
            model_id=resolved,
            model_label=model.label,
            status="extraction_failed",
            extraction=None,
            extraction_error=ext.error,
            extraction_latency_ms=ext.latency_ms,
            extraction_input_tokens=ext.input_tokens,
            extraction_output_tokens=ext.output_tokens,
            extraction_attempts=ext.attempts,
            stop_reason=ext.stop_reason,
            faithfulness_avg=None,
            relevance_avg=None,
            judge_fields=[],
            judge_comment=None,
            judge_error=None,
            judge_latency_ms=0,
            judge_input_tokens=0,
            judge_output_tokens=0,
            timestamp=ts,
        )

    verdict: JudgeResult = judge_extraction(client, cfg, doc.body, ext.extraction)
    status = "ok" if verdict.ok else "judge_failed"
    return CellResult(
        cell_id=cell_id(doc.doc_id, model.id),
        doc_id=doc.doc_id,
        doc_key=doc.key,
        model_id=resolved,
        model_label=model.label,
        status=status,
        extraction=ext.extraction,
        extraction_error=None,
        extraction_latency_ms=ext.latency_ms,
        extraction_input_tokens=ext.input_tokens,
        extraction_output_tokens=ext.output_tokens,
        extraction_attempts=ext.attempts,
        stop_reason=ext.stop_reason,
        faithfulness_avg=verdict.faithfulness_avg,
        relevance_avg=verdict.relevance_avg,
        judge_fields=[dataclasses.asdict(f) for f in verdict.fields],
        judge_comment=verdict.overall_comment,
        judge_error=verdict.error,
        judge_latency_ms=verdict.latency_ms,
        judge_input_tokens=verdict.input_tokens,
        judge_output_tokens=verdict.output_tokens,
        timestamp=ts,
    )


def run_matrix(
    cfg: Config,
    documents: list[Document],
    jsonl_path: Path,
    progress=None,
) -> int:
    """Execute the full matrix, appending each cell to ``jsonl_path``.

    Returns the number of cells evaluated in this invocation (excludes cells
    skipped via resume). ``progress`` is an optional callable(done, total, cell).
    """
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    done_cells = _load_done_cells(jsonl_path) if cfg.run.resume else set()

    # Build the list of pending cells.
    pending: list[tuple[Document, ModelSpec]] = []
    for doc in documents:
        for model in cfg.models:
            if cell_id(doc.doc_id, model.id) in done_cells:
                continue
            pending.append((doc, model))

    total = len(pending)
    if total == 0:
        return 0

    client = make_bedrock_client(cfg)
    write_lock = threading.Lock()
    completed = 0

    def _write(rec: CellResult) -> None:
        nonlocal completed
        with write_lock:
            with jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
            completed += 1
            if progress is not None:
                progress(completed, total, rec)

    with ThreadPoolExecutor(max_workers=cfg.run.concurrency) as pool:
        futures = {
            pool.submit(_evaluate_cell, client, cfg, doc, model): (doc, model)
            for doc, model in pending
        }
        for fut in as_completed(futures):
            doc, model = futures[fut]
            try:
                rec = fut.result()
            except Exception as exc:  # noqa: BLE001 - never let one cell kill the run
                ts = datetime.now(timezone.utc).isoformat()
                rec = CellResult(
                    cell_id=cell_id(doc.doc_id, model.id),
                    doc_id=doc.doc_id,
                    doc_key=doc.key,
                    model_id=model.resolved_id(cfg.aws.region),
                    model_label=model.label,
                    status="extraction_failed",
                    extraction=None,
                    extraction_error=f"unexpected: {exc!r}",
                    extraction_latency_ms=0,
                    extraction_input_tokens=0,
                    extraction_output_tokens=0,
                    extraction_attempts=0,
                    stop_reason=None,
                    faithfulness_avg=None,
                    relevance_avg=None,
                    judge_fields=[],
                    judge_comment=None,
                    judge_error=None,
                    judge_latency_ms=0,
                    judge_input_tokens=0,
                    judge_output_tokens=0,
                    timestamp=ts,
                )
            _write(rec)

    return completed
