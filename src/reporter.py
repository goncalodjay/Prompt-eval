"""Reporting: consolidate the raw JSONL into a per-model CSV summary and
upload everything (raw JSONL + summary CSV + run metadata) to S3.

The CSV is the human-facing artifact: one row per model, ranked so the best
model (highest faithfulness, then relevance) sorts to the top. The JSONL keeps
the full, auditable detail for any suspicious cell.
"""

from __future__ import annotations

import csv
import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import Config


@dataclass
class ModelAggregate:
    model_id: str
    model_label: str
    cells_total: int = 0
    cells_ok: int = 0
    cells_extraction_failed: int = 0
    cells_judge_failed: int = 0
    faithfulness_values: list[float] = field(default_factory=list)
    relevance_values: list[float] = field(default_factory=list)
    extraction_latencies: list[int] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0

    def _avg(self, values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    def _p50(self, values: list[int]) -> int | None:
        return int(statistics.median(values)) if values else None

    def to_row(self) -> dict[str, Any]:
        faith = self._avg(self.faithfulness_values)
        rel = self._avg(self.relevance_values)
        return {
            "model_label": self.model_label,
            "model_id": self.model_id,
            "faithfulness_avg": round(faith, 4) if faith is not None else "",
            "relevance_avg": round(rel, 4) if rel is not None else "",
            "cells_total": self.cells_total,
            "cells_ok": self.cells_ok,
            "cells_extraction_failed": self.cells_extraction_failed,
            "cells_judge_failed": self.cells_judge_failed,
            "success_rate": (
                round(self.cells_ok / self.cells_total, 4)
                if self.cells_total
                else ""
            ),
            "extraction_latency_p50_ms": self._p50(self.extraction_latencies) or "",
            "total_input_tokens": self.input_tokens,
            "total_output_tokens": self.output_tokens,
        }

    def sort_key(self) -> tuple[float, float, float]:
        # Rank by faithfulness, then relevance, then success rate (desc).
        faith = self._avg(self.faithfulness_values) or -1.0
        rel = self._avg(self.relevance_values) or -1.0
        succ = self.cells_ok / self.cells_total if self.cells_total else -1.0
        return (faith, rel, succ)


_CSV_COLUMNS = [
    "rank",
    "model_label",
    "model_id",
    "faithfulness_avg",
    "relevance_avg",
    "success_rate",
    "cells_total",
    "cells_ok",
    "cells_extraction_failed",
    "cells_judge_failed",
    "extraction_latency_p50_ms",
    "total_input_tokens",
    "total_output_tokens",
]


def aggregate(jsonl_path: Path) -> list[ModelAggregate]:
    """Fold the JSONL records into per-model aggregates."""
    by_model: dict[str, ModelAggregate] = {}

    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            mid = rec.get("model_id", "unknown")
            agg = by_model.get(mid)
            if agg is None:
                agg = ModelAggregate(
                    model_id=mid,
                    model_label=rec.get("model_label", mid),
                )
                by_model[mid] = agg

            agg.cells_total += 1
            status = rec.get("status")
            if status == "ok":
                agg.cells_ok += 1
            elif status == "extraction_failed":
                agg.cells_extraction_failed += 1
            elif status == "judge_failed":
                agg.cells_judge_failed += 1

            if rec.get("faithfulness_avg") is not None:
                agg.faithfulness_values.append(float(rec["faithfulness_avg"]))
            if rec.get("relevance_avg") is not None:
                agg.relevance_values.append(float(rec["relevance_avg"]))
            if rec.get("extraction_latency_ms"):
                agg.extraction_latencies.append(int(rec["extraction_latency_ms"]))
            agg.input_tokens += int(rec.get("extraction_input_tokens", 0))
            agg.input_tokens += int(rec.get("judge_input_tokens", 0))
            agg.output_tokens += int(rec.get("extraction_output_tokens", 0))
            agg.output_tokens += int(rec.get("judge_output_tokens", 0))

    return list(by_model.values())


def write_csv(aggregates: list[ModelAggregate], csv_path: Path) -> None:
    """Write the ranked per-model summary CSV."""
    ranked = sorted(aggregates, key=lambda a: a.sort_key(), reverse=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_COLUMNS)
        writer.writeheader()
        for rank, agg in enumerate(ranked, start=1):
            row = agg.to_row()
            row["rank"] = rank
            writer.writerow(row)


def write_metadata(cfg: Config, run_id: str, meta_path: Path, cell_count: int) -> None:
    """Persist the config snapshot + run info alongside the results."""
    meta = {
        "run_id": run_id,
        "region": cfg.aws.region,
        "input": {
            "bucket": cfg.input.bucket,
            "prefix": cfg.input.prefix,
            "suffix": cfg.input.suffix,
            "max_documents": cfg.input.max_documents,
        },
        "models": [
            {"id": m.id, "label": m.label, "inference": m.inference}
            for m in cfg.models
        ],
        "judge": {"id": cfg.judge.id, "label": cfg.judge.label},
        "inference_params": {
            "max_tokens": cfg.inference_params.max_tokens,
            "temperature": cfg.inference_params.temperature,
            "top_p": cfg.inference_params.top_p,
        },
        "extraction_tool": cfg.extraction_tool.name,
        "cells_evaluated_total": cell_count,
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)


def upload_to_s3(cfg: Config, run_id: str, files: list[Path]) -> str:
    """Upload the given files to s3://<output.bucket>/<output.prefix><run_id>/.

    Returns the S3 URI prefix where files were uploaded.
    """
    import boto3

    session_kwargs: dict[str, Any] = {"region_name": cfg.aws.region}
    if cfg.aws.profile:
        session_kwargs["profile_name"] = cfg.aws.profile
    s3 = boto3.Session(**session_kwargs).client("s3")

    base_prefix = f"{cfg.output.prefix.rstrip('/')}/{run_id}"
    for path in files:
        if not path.is_file():
            continue
        key = f"{base_prefix}/{path.name}"
        s3.upload_file(str(path), cfg.output.bucket, key)

    return f"s3://{cfg.output.bucket}/{base_prefix}/"
