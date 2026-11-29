"""Persistent run state: checkpoint file, fingerprint and run metadata."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from .config import Config
from .judge import JUDGE_SYSTEM, JUDGE_TOOL_DESCRIPTION, JUDGE_TOOL_NAME, JUDGE_TOOL_SCHEMA
from .loader import Document
from .task import PROMPT_FILES, TOOL_DESCRIPTION, TOOL_NAME, Task


class ResumeError(ValueError):
    """Raised when an existing run cannot be safely resumed."""


# --------------------------------------------------------------------------- #
# Checkpoint (JSONL)
# --------------------------------------------------------------------------- #
def cell_id(doc_id: str, resolved_model_id: str) -> str:
    """Stable identity for one matrix cell."""
    return f"{doc_id}||{resolved_model_id}"


def latest_records(jsonl_path: Path) -> dict[str, dict[str, Any]]:
    """Return the latest record per cell, skipping truncated or corrupt lines."""
    latest: dict[str, dict[str, Any]] = {}
    if not jsonl_path.is_file():
        return latest
    # Split bytes so a line cut inside a multi-byte character only loses itself.
    for line in jsonl_path.read_bytes().split(b"\n"):
        try:
            record = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
            continue
        if isinstance(record, dict) and record.get("cell_id"):
            latest[record["cell_id"]] = record
    return latest


def terminate_last_line(path: Path) -> None:
    """Ensure the file ends with a newline so the next append starts cleanly."""
    if not path.is_file() or path.stat().st_size == 0:
        return
    with path.open("rb+") as fh:
        fh.seek(-1, os.SEEK_END)
        if fh.read(1) != b"\n":
            fh.seek(0, os.SEEK_END)
            fh.write(b"\n")


def append_record(path: Path, record: dict[str, Any]) -> None:
    try:
        data = json.dumps(record, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError:  # lone surrogates in model output
        data = json.dumps(record).encode("ascii")
    with path.open("ab") as fh:
        fh.write(data + b"\n")


# --------------------------------------------------------------------------- #
# Fingerprint
# --------------------------------------------------------------------------- #
def _digest(value: Any) -> str:
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def fingerprint_components(cfg: Config, task: Task, documents: list[Document]) -> dict[str, str]:
    """Hashes of everything that makes results of a run comparable.

    The model list and run behavior (concurrency, retries) are deliberately
    excluded: cells are keyed by resolved model id, so models can be added.
    """
    params = cfg.inference_params
    judge = cfg.judge
    return {
        "system prompt": _digest(task.system),
        "user template": _digest(task.user_template),
        "schema": _digest(task.schema),
        "documents": _digest({d.doc_id: d.body for d in documents}),
        "expected answers": _digest(
            {d.doc_id: [task.expected_for(d)[1]] for d in documents if task.expected_for(d)[0]}
        ),
        "inference settings": _digest(
            {
                "region": cfg.aws.region,
                "max_tokens": params.max_tokens,
                "temperature": params.temperature,
                "top_p": params.top_p,
                "tool": [TOOL_NAME, TOOL_DESCRIPTION],
            }
        ),
        "judge settings": _digest(
            {
                "model": judge.resolved_id(cfg.aws.region),
                "max_tokens": judge.max_tokens,
                "temperature": judge.temperature,
                "top_p": judge.top_p,
                "prompt": JUDGE_SYSTEM,
                "tool": [JUDGE_TOOL_NAME, JUDGE_TOOL_DESCRIPTION, JUDGE_TOOL_SCHEMA],
            }
        ),
    }


def fingerprint(components: dict[str, str]) -> str:
    return _digest(components)


def check_resumable(metadata: dict[str, Any], components: dict[str, str]) -> None:
    if metadata.get("fingerprint") == fingerprint(components):
        return
    previous = metadata.get("fingerprint_components") or {}
    changed = [k for k, v in components.items() if previous.get(k) != v]
    raise ResumeError(
        f"Cannot resume run '{metadata.get('run_id')}': changed since it started: "
        f"{', '.join(changed) or 'unknown'}. Use a new --run-id."
    )


# --------------------------------------------------------------------------- #
# Metadata and snapshot
# --------------------------------------------------------------------------- #
def read_metadata(run_dir: Path) -> dict[str, Any] | None:
    """Return the metadata of an existing run, or None for a new run."""
    path = run_dir / "run-metadata.json"
    if not path.is_file():
        if (run_dir / "results.jsonl").is_file():
            raise ResumeError(f"{run_dir} has results but no run-metadata.json.")
        return None
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ResumeError(f"Unreadable run metadata: {path}") from exc
    if not isinstance(metadata, dict):
        raise ResumeError(f"Unreadable run metadata: {path}")
    return metadata


def write_metadata(run_dir: Path, metadata: dict[str, Any]) -> None:
    """Write the metadata atomically."""
    path = run_dir / "run-metadata.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def snapshot_task(task: Task, run_dir: Path) -> None:
    """Copy the prompt files and schema next to the results (first start only)."""
    target = run_dir / "snapshot"
    target.mkdir(parents=True, exist_ok=True)
    for name in PROMPT_FILES:
        destination = target / name
        if not destination.exists():
            destination.write_bytes((task.root / name).read_bytes())
