"""Matrix orchestration: runs (document x model) cells and checkpoints them.

Concurrency is bounded by a thread pool (Bedrock calls are I/O bound). Each
completed cell is appended to the JSONL by the main thread. If the run stops
early (Ctrl+C, checkpoint error, auth failure), queued cells are cancelled, no
new call is started and the results of in-flight calls are still persisted.

On resume, ``ok`` cells are skipped, ``judge_failed`` cells are only judged
again, and every other cell is re-evaluated.
"""

from __future__ import annotations

import threading
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .bedrock import ACCESS_DENIED, CREDENTIAL_ERRORS, make_bedrock_client
from .config import Config, ModelSpec
from .extractor import ExtractionResult, extract
from .judge import JudgeResult, judge_extraction
from .loader import Document
from .run_state import append_record, cell_id, latest_records, terminate_last_line
from .task import Task
from .validation import compare_expected, validate_instance

STATUS_OK = "ok"
STATUS_EXTRACTION_FAILED = "extraction_failed"
STATUS_TRUNCATED = "truncated"
STATUS_SCHEMA_INVALID = "schema_invalid"
STATUS_JUDGE_FAILED = "judge_failed"

# How often the main thread wakes up, so Ctrl+C is handled on every platform.
_POLL_SECONDS = 0.2


class FatalRunError(RuntimeError):
    """An error that affects the whole run. The message is safe to log."""


@dataclass
class CellResult:
    """A single (document x model) evaluation record written to JSONL.

    ``*_error`` holds full detail; ``*_error_code`` never contains document
    content and is the only error text written to the logs.
    """

    cell_id: str
    doc_id: str
    model_id: str  # resolved id used in the call
    model_label: str
    status: str = STATUS_EXTRACTION_FAILED
    # Extraction outcome
    extraction: Any = None
    extraction_error: str | None = None
    extraction_error_code: str | None = None
    extraction_time_ms: int | None = None
    extraction_total_time_ms: int = 0
    extraction_input_tokens: int = 0
    extraction_output_tokens: int = 0
    extraction_attempts: int = 0
    extraction_reused: bool = False  # True when only the judge was re-run
    stop_reason: str | None = None
    # Validation and comparison
    schema_valid: bool | None = None
    schema_errors: list[dict[str, str]] = field(default_factory=list)
    accuracy: float | None = None
    mismatches: list[dict[str, Any]] = field(default_factory=list)
    # Judge outcome
    judge_model_id: str | None = None  # None when the judge was not called
    faithfulness_avg: float | None = None
    relevance_avg: float | None = None
    judge_fields: list[dict[str, Any]] = field(default_factory=list)
    judge_comment: str | None = None
    judge_error: str | None = None
    judge_error_code: str | None = None
    judge_time_ms: int | None = None
    judge_total_time_ms: int = 0
    judge_input_tokens: int = 0
    judge_output_tokens: int = 0
    judge_attempts: int = 0
    timestamp: str = ""


@dataclass(frozen=True)
class PendingCell:
    doc: Document
    model: ModelSpec
    previous: dict[str, Any] | None = None  # judge_failed record to re-judge


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_cell(cfg: Config, doc: Document, model: ModelSpec) -> CellResult:
    resolved = model.resolved_id(cfg.aws.region)
    return CellResult(
        cell_id=cell_id(doc.doc_id, resolved),
        doc_id=doc.doc_id,
        model_id=resolved,
        model_label=model.label,
        timestamp=_now(),
    )


def _reused_cell(model: ModelSpec, previous: dict[str, Any]) -> CellResult:
    """Keep the stored extraction and its metrics; reset the judge outcome."""
    kept = {
        f.name: previous[f.name]
        for f in fields(CellResult)
        if f.name in previous and not f.name.startswith(("judge_", "faithfulness", "relevance"))
    }
    kept.update(
        model_label=model.label,
        status=STATUS_JUDGE_FAILED,
        extraction_reused=True,
        timestamp=_now(),
    )
    return CellResult(**kept)


def _score_extraction(task: Task, doc: Document, cell: CellResult) -> bool:
    """Set status, schema validity and accuracy. True if the judge should run."""
    has_expected, expected = task.expected_for(doc)
    truncated = cell.stop_reason == "max_tokens"

    if cell.extraction is None:
        cell.status = STATUS_TRUNCATED if truncated else STATUS_EXTRACTION_FAILED
        cell.accuracy = 0.0 if has_expected else None
        return False

    try:
        cell.schema_errors = validate_instance(task.schema, cell.extraction)
    except Exception as exc:  # noqa: BLE001 - e.g. output nested too deeply
        cell.schema_errors = [
            {
                "path": "$",
                "log_path": "$",
                "message": f"Validation could not run: {exc!r}",
                "rule": type(exc).__name__,
            }
        ]
    cell.schema_valid = not cell.schema_errors

    if has_expected:
        try:
            cell.accuracy, cell.mismatches = compare_expected(expected, cell.extraction)
        except RecursionError:
            cell.accuracy = 0.0

    if truncated:
        cell.status = STATUS_TRUNCATED
    elif not cell.schema_valid:
        cell.status = STATUS_SCHEMA_INVALID
    else:
        cell.status = STATUS_JUDGE_FAILED  # until the judge succeeds
        return True
    return False


def _evaluate_cell(
    client, cfg: Config, task: Task, item: PendingCell, stop: threading.Event
) -> CellResult | None:
    """Run one cell. Returns None if the run stopped before any call was made."""
    if stop.is_set():
        return None
    doc, model = item.doc, item.model

    if item.previous is not None:
        cell = _reused_cell(model, item.previous)
    else:
        cell = _new_cell(cfg, doc, model)
        ext: ExtractionResult = extract(client, cfg, task, model, doc.body, stop)
        if ext.attempts == 0:
            return None
        cell.extraction = ext.extraction
        cell.extraction_error = ext.error
        cell.extraction_error_code = ext.error_code
        cell.extraction_time_ms = ext.time_ms
        cell.extraction_total_time_ms = ext.total_time_ms
        cell.extraction_input_tokens = ext.input_tokens
        cell.extraction_output_tokens = ext.output_tokens
        cell.extraction_attempts = ext.attempts
        cell.stop_reason = ext.stop_reason
        if not _score_extraction(task, doc, cell):
            return cell

    try:
        verdict = judge_extraction(client, cfg, task, doc.body, cell.extraction, stop)
    except Exception as exc:  # noqa: BLE001 - a judge crash is never the model's fault
        verdict = JudgeResult(
            error=f"unexpected: {exc!r}", error_code=type(exc).__name__, attempts=1
        )
    if verdict.attempts == 0 and item.previous is not None:
        return None  # nothing new to record

    cell.judge_model_id = cfg.judge.resolved_id(cfg.aws.region)
    cell.status = STATUS_OK if verdict.ok else STATUS_JUDGE_FAILED
    cell.faithfulness_avg = verdict.faithfulness_avg
    cell.relevance_avg = verdict.relevance_avg
    cell.judge_fields = [asdict(f) for f in verdict.fields]
    cell.judge_comment = verdict.overall_comment
    cell.judge_error = verdict.error
    cell.judge_error_code = verdict.error_code
    cell.judge_time_ms = verdict.time_ms
    cell.judge_total_time_ms = verdict.total_time_ms
    cell.judge_input_tokens = verdict.input_tokens
    cell.judge_output_tokens = verdict.output_tokens
    cell.judge_attempts = verdict.attempts
    return cell


def _crashed_cell(
    cfg: Config, task: Task, item: PendingCell, exc: Exception
) -> CellResult:
    """Record for an unexpected error; never downgrades a stored extraction."""
    if item.previous is not None:
        cell = _reused_cell(item.model, item.previous)
        cell.judge_error = f"unexpected: {exc!r}"
        cell.judge_error_code = type(exc).__name__
        return cell
    cell = _new_cell(cfg, item.doc, item.model)
    cell.extraction_error = f"unexpected: {exc!r}"
    cell.extraction_error_code = type(exc).__name__
    _score_extraction(task, item.doc, cell)
    return cell


class _AuthGuard:
    """Decides when an authentication error makes the whole run pointless."""

    def __init__(self, model_ids: set[str]):
        self._model_ids = model_ids  # every configured model under test
        self._denied: set[str] = set()
        self._allowed: set[str] = set()

    def check(self, cell: CellResult) -> None:
        judged_now = cell.judge_model_id is not None
        extract_code = None if cell.extraction_reused else cell.extraction_error_code
        judge_code = cell.judge_error_code if judged_now else None

        for code in (extract_code, judge_code):
            if code in CREDENTIAL_ERRORS:
                raise FatalRunError(f"Credential error: {code}")
        if judge_code == ACCESS_DENIED:
            raise FatalRunError(f"Access denied to the judge model {cell.judge_model_id}")
        # One model without access must not stop the others.
        if not cell.extraction_reused and cell.extraction is not None:
            self._allowed.add(cell.model_id)
        if extract_code == ACCESS_DENIED:
            self._denied.add(cell.model_id)
            if self._denied >= self._model_ids and not self._allowed:
                raise FatalRunError("Access denied to every model under test")


def pending_cells(
    cfg: Config, documents: list[Document], jsonl_path: Path
) -> list[PendingCell]:
    """Cells still to evaluate: everything whose latest status is not ``ok``."""
    latest = latest_records(jsonl_path) if cfg.run.resume else {}
    pending: list[PendingCell] = []
    for doc in documents:
        for model in cfg.models:
            record = latest.get(cell_id(doc.doc_id, model.resolved_id(cfg.aws.region)), {})
            status = record.get("status")
            if status == STATUS_OK:
                continue
            reusable = status == STATUS_JUDGE_FAILED and record.get("extraction") is not None
            pending.append(PendingCell(doc, model, record if reusable else None))
    return pending


def run_matrix(
    cfg: Config,
    task: Task,
    documents: list[Document],
    jsonl_path: Path,
    progress: Callable[[int, int, CellResult], None] | None = None,
    client=None,
) -> int:
    """Execute the pending part of the matrix, appending to ``jsonl_path``.

    Returns the number of cells recorded in this invocation. ``client`` lets
    callers inject a Bedrock-compatible client (used by tests).

    Raises ``FatalRunError`` on run-wide auth failures, and re-raises Ctrl+C or
    checkpoint/progress errors after cancelling queued work.
    """
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    pending = pending_cells(cfg, documents, jsonl_path)
    total = len(pending)
    if total == 0:
        return 0

    if client is None:
        client = make_bedrock_client(cfg)
    terminate_last_line(jsonl_path)
    stop = threading.Event()
    guard = _AuthGuard({m.resolved_id(cfg.aws.region) for m in cfg.models})
    futures: dict[Future, PendingCell] = {}
    written: set[Future] = set()

    def record(future: Future) -> CellResult | None:
        item = futures[future]
        try:
            cell = future.result()
        except Exception as exc:  # noqa: BLE001 - never let one cell kill the run
            cell = _crashed_cell(cfg, task, item, exc)
        if cell is not None:
            # Shallow copy: asdict() recurses too deeply for heavily nested output.
            append_record(
                jsonl_path, {f.name: getattr(cell, f.name) for f in fields(cell)}
            )
        written.add(future)
        if cell is not None and progress is not None:
            progress(len(written), total, cell)
        return cell

    pool = ThreadPoolExecutor(max_workers=cfg.run.concurrency)
    try:
        for item in pending:
            futures[pool.submit(_evaluate_cell, client, cfg, task, item, stop)] = item
        waiting = set(futures)
        while waiting:
            finished, waiting = wait(waiting, _POLL_SECONDS, return_when=FIRST_COMPLETED)
            for future in finished:
                cell = record(future)
                if cell is not None:
                    guard.check(cell)
    except BaseException:
        stop.set()
        pool.shutdown(wait=True, cancel_futures=True)
        for future in futures:
            if future in written or future.cancelled() or not future.done():
                continue
            try:
                terminate_last_line(jsonl_path)
                record(future)
            except Exception:  # noqa: BLE001 - best effort; the first error wins
                pass
        raise
    pool.shutdown()

    return len(written)
