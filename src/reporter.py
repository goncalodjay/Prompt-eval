"""Reporting: per-cell log lines and the ranked per-model CSV summary."""

from __future__ import annotations

import csv
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .runner import (
    STATUS_EXTRACTION_FAILED,
    STATUS_JUDGE_FAILED,
    STATUS_OK,
    STATUS_SCHEMA_INVALID,
    STATUS_TRUNCATED,
    CellResult,
)

_LOG_SCHEMA_ERRORS = 5


# --------------------------------------------------------------------------- #
# Cell log
# --------------------------------------------------------------------------- #
def _seconds(ms: int | None) -> str:
    return "-" if ms is None else f"{ms / 1000:.1f}s"


def format_cell(done: int, total: int, cell: CellResult, judge_label: str) -> str:
    """Multi-line log entry for one cell.

    Never includes document-derived content or raw service messages: only error
    codes, exception types and schema-declared paths.
    """
    schema = {True: "valid", False: "invalid", None: "-"}[cell.schema_valid]
    head = (
        f'[{done}/{total}] doc={cell.doc_id} model="{cell.model_label}" '
        f"id={cell.model_id} status={cell.status} schema={schema}"
    )
    if cell.accuracy is not None:
        head += f" accuracy={cell.accuracy:.2f}"
    lines = [head]

    extract = (
        f"       extract: in={cell.extraction_input_tokens} "
        f"out={cell.extraction_output_tokens} time={_seconds(cell.extraction_time_ms)} "
        f"total_time={_seconds(cell.extraction_total_time_ms)} "
        f"attempts={cell.extraction_attempts} stop={cell.stop_reason or '-'}"
    )
    if cell.extraction_reused:
        extract += " (reused)"
    lines.append(extract)

    if cell.judge_model_id is not None:
        judge = (
            f'       judge:   model="{judge_label}" in={cell.judge_input_tokens} '
            f"out={cell.judge_output_tokens} time={_seconds(cell.judge_time_ms)} "
            f"total_time={_seconds(cell.judge_total_time_ms)} "
            f"attempts={cell.judge_attempts}"
        )
        if cell.faithfulness_avg is not None and cell.relevance_avg is not None:
            judge += (
                f" faithfulness={cell.faithfulness_avg:.2f} "
                f"relevance={cell.relevance_avg:.2f}"
            )
        lines.append(judge)
    elif cell.status in (STATUS_SCHEMA_INVALID, STATUS_TRUNCATED):
        reason = cell.status.replace("_", " ")
        lines.append(f"       judge:   skipped ({reason})")

    if cell.extraction_error_code:
        lines.append(f"       error:   extract: {cell.extraction_error_code}")
    if cell.schema_errors:
        shown = "; ".join(
            f"{e['log_path']} violates '{e['rule']}'"
            for e in cell.schema_errors[:_LOG_SCHEMA_ERRORS]
        )
        extra = len(cell.schema_errors) - _LOG_SCHEMA_ERRORS
        if extra > 0:
            shown += f"; +{extra} more"
        lines.append(f"       error:   schema: {shown}")
    if cell.judge_error_code:
        lines.append(f"       error:   judge: {cell.judge_error_code}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def _avg(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


@dataclass
class ModelAggregate:
    model_id: str
    model_label: str
    cells_total: int = 0
    cells_ok: int = 0
    cells_extraction_failed: int = 0
    cells_truncated: int = 0
    cells_schema_invalid: int = 0
    cells_judge_failed: int = 0
    accuracy_values: list[float] = field(default_factory=list)
    faithfulness_values: list[float] = field(default_factory=list)
    relevance_values: list[float] = field(default_factory=list)
    extraction_times: list[int] = field(default_factory=list)
    extraction_input_tokens: int = 0
    extraction_output_tokens: int = 0
    judge_input_tokens: int = 0
    judge_output_tokens: int = 0
    rank: int = 0

    @property
    def cells_schema_valid(self) -> int:
        # A judge failure happens after a valid extraction, so it counts here.
        return self.cells_ok + self.cells_judge_failed

    @property
    def success_rate(self) -> float | None:
        """Schema-valid extractions over all cells."""
        return self.cells_schema_valid / self.cells_total if self.cells_total else None

    @property
    def schema_valid_rate(self) -> float | None:
        """Schema-valid over complete (not truncated) extractions returned."""
        returned = self.cells_schema_valid + self.cells_schema_invalid
        return self.cells_schema_valid / returned if returned else None

    def sort_key(self, use_judge: bool = True) -> tuple[float, ...]:
        """Higher is better. A missing metric ranks below a real 0.0.

        ``use_judge`` is False while any cell is judge_failed, so that a missing
        judge score can never push a model down.
        """
        metrics = [self.success_rate, _avg(self.accuracy_values)]
        if use_judge:
            metrics += [_avg(self.faithfulness_values), _avg(self.relevance_values)]
        return tuple(-1.0 if value is None else value for value in metrics)

    def to_row(self) -> dict[str, Any]:
        def fmt(value: float | None) -> Any:
            return "" if value is None else round(value, 4)

        p50 = (
            int(statistics.median(self.extraction_times)) if self.extraction_times else ""
        )
        return {
            "model_label": self.model_label,
            "model_id": self.model_id,
            "success_rate": fmt(self.success_rate),
            "schema_valid_rate": fmt(self.schema_valid_rate),
            "accuracy_avg": fmt(_avg(self.accuracy_values)),
            "faithfulness_avg": fmt(_avg(self.faithfulness_values)),
            "relevance_avg": fmt(_avg(self.relevance_values)),
            "cells_total": self.cells_total,
            "cells_ok": self.cells_ok,
            "cells_extraction_failed": self.cells_extraction_failed,
            "cells_truncated": self.cells_truncated,
            "cells_schema_invalid": self.cells_schema_invalid,
            "cells_judge_failed": self.cells_judge_failed,
            "extraction_latency_p50_ms": p50,
            "extraction_input_tokens": self.extraction_input_tokens,
            "extraction_output_tokens": self.extraction_output_tokens,
            "judge_input_tokens": self.judge_input_tokens,
            "judge_output_tokens": self.judge_output_tokens,
        }


CSV_COLUMNS = ["rank", *ModelAggregate("", "").to_row()]

_COUNTERS = {
    STATUS_OK: "cells_ok",
    STATUS_EXTRACTION_FAILED: "cells_extraction_failed",
    STATUS_TRUNCATED: "cells_truncated",
    STATUS_SCHEMA_INVALID: "cells_schema_invalid",
    STATUS_JUDGE_FAILED: "cells_judge_failed",
}


def aggregate(records: Iterable[dict[str, Any]]) -> list[ModelAggregate]:
    """Fold records (one per cell) into per-model aggregates, best first."""
    by_model: dict[str, ModelAggregate] = {}
    for rec in records:
        model_id = rec["model_id"]
        agg = by_model.get(model_id)
        if agg is None:
            agg = by_model[model_id] = ModelAggregate(model_id, rec["model_label"])

        agg.cells_total += 1
        counter = _COUNTERS[rec["status"]]
        setattr(agg, counter, getattr(agg, counter) + 1)

        for key, values in (
            ("accuracy", agg.accuracy_values),
            ("faithfulness_avg", agg.faithfulness_values),
            ("relevance_avg", agg.relevance_values),
            ("extraction_time_ms", agg.extraction_times),
        ):
            if rec.get(key) is not None:
                values.append(rec[key])
        for key in (
            "extraction_input_tokens",
            "extraction_output_tokens",
            "judge_input_tokens",
            "judge_output_tokens",
        ):
            setattr(agg, key, getattr(agg, key) + int(rec.get(key) or 0))

    use_judge = not any(a.cells_judge_failed for a in by_model.values())
    ranked = sorted(by_model.values(), key=lambda a: a.model_label)
    ranked.sort(key=lambda a: a.sort_key(use_judge), reverse=True)
    for position, agg in enumerate(ranked, start=1):
        previous = ranked[position - 2] if position > 1 else None
        tied = previous and previous.sort_key(use_judge) == agg.sort_key(use_judge)
        agg.rank = previous.rank if tied else position
    return ranked


def write_csv(ranked: list[ModelAggregate], csv_path: Path) -> None:
    """Write the ranked per-model summary CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for agg in ranked:
            writer.writerow({"rank": agg.rank, **agg.to_row()})
