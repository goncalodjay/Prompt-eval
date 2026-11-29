"""Task folder loader: everything that is specific to one client/use case.

Layout::

    tasks/<name>/
        system.md              system prompt
        user.md                user prompt template, must contain {document}
        schema.json            tool input JSON Schema
        docs/*.md              input documents
        expected/<stem>.json   optional correct answers, mirroring docs/
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from .loader import Document, LoaderError, read_text
from .validation import check_schema, validate_instance

DOCUMENT_PLACEHOLDER = "{document}"
PROMPT_FILES = ("system.md", "user.md", "schema.json")
TOOL_NAME = "extract_fields"
TOOL_DESCRIPTION = "Extract the structured fields from the document."


class TaskError(ValueError):
    """Raised when a task folder is missing files or contains invalid ones."""


@dataclass(frozen=True)
class Task:
    name: str
    root: Path
    system: str
    user_template: str
    schema: dict[str, Any]
    expected: dict[str, Any] = field(default_factory=dict)  # keyed by stem path

    @property
    def docs_dir(self) -> Path:
        return self.root / "docs"

    def render_user(self, document: str) -> str:
        """Insert the document; any other braces in the template are untouched."""
        return self.user_template.replace(DOCUMENT_PLACEHOLDER, document)

    def expected_for(self, doc: Document) -> tuple[bool, Any]:
        """Return ``(has_expected, expected_answer)`` for a document."""
        key = expected_key(doc.doc_id)
        return key in self.expected, self.expected.get(key)


def expected_key(doc_id: str) -> str:
    """``a/b.md`` -> ``a/b``, the path of the expected file without suffix."""
    return PurePosixPath(doc_id).with_suffix("").as_posix()


def _read_required(path: Path) -> str:
    if not path.is_file():
        raise TaskError(f"Missing task file: {path}")
    try:
        text = read_text(path)
    except LoaderError as exc:
        raise TaskError(str(exc)) from exc
    if not text.strip():
        raise TaskError(f"Task file is empty: {path}")
    return text


def _read_json(path: Path) -> Any:
    try:
        return json.loads(_read_required(path))
    except json.JSONDecodeError as exc:
        raise TaskError(f"Invalid JSON in {path}: {exc}") from exc


def load_task(task_dir: str | Path) -> Task:
    """Load and validate a task folder, including every expected answer."""
    root = Path(task_dir).resolve()
    if not root.is_dir():
        raise TaskError(f"Task directory not found: {task_dir}")

    system = _read_required(root / "system.md")
    user_template = _read_required(root / "user.md")
    if DOCUMENT_PLACEHOLDER not in user_template:
        raise TaskError(f"user.md must contain the {DOCUMENT_PLACEHOLDER} placeholder.")

    schema = _read_json(root / "schema.json")
    try:
        check_schema(schema)
    except ValueError as exc:
        raise TaskError(f"schema.json: {exc}") from exc

    expected: dict[str, Any] = {}
    expected_dir = root / "expected"
    if expected_dir.is_dir():
        for path in sorted(expected_dir.rglob("*.json")):
            answer = _read_json(path)
            errors = validate_instance(schema, answer)
            if errors:
                # Messages quote values, so only path and rule are reported.
                details = "; ".join(
                    f"{e['log_path']} violates '{e['rule']}'" for e in errors[:5]
                )
                raise TaskError(f"Expected answer {path} violates schema.json: {details}")
            key = path.relative_to(expected_dir).with_suffix("").as_posix()
            expected[key] = answer

    return Task(
        name=root.name,
        root=root,
        system=system,
        user_template=user_template,
        schema=schema,
        expected=expected,
    )
