"""Local document loader: plain-text Markdown files from a docs directory."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class LoaderError(ValueError):
    """Raised when documents cannot be loaded."""


@dataclass(frozen=True)
class Document:
    """A single source document."""

    doc_id: str  # path relative to the docs dir, with forward slashes
    path: Path
    body: str  # text content fed to the prompt


def read_text(path: Path) -> str:
    """Read a UTF-8 text file, dropping a leading BOM if present."""
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise LoaderError(f"File is not valid UTF-8: {path} ({exc.reason})") from exc
    except OSError as exc:
        raise LoaderError(f"Cannot read file: {path} ({exc})") from exc


def load_documents(docs_dir: str | Path, limit: int | None = None) -> list[Document]:
    """Load every ``*.md`` file under ``docs_dir``, sorted by ``doc_id``.

    ``limit`` keeps only the first N documents in that order.
    """
    root = Path(docs_dir)
    if not root.is_dir():
        raise LoaderError(f"Docs directory not found: {root}")

    paths = {
        p.relative_to(root).as_posix(): p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() == ".md"
    }
    if not paths:
        raise LoaderError(f"No *.md documents found in: {root}")

    documents: list[Document] = []
    for doc_id in sorted(paths)[:limit]:
        body = read_text(paths[doc_id])
        if not body.strip():
            raise LoaderError(f"Document is empty: {paths[doc_id]}")
        documents.append(Document(doc_id=doc_id, path=paths[doc_id], body=body))
    return documents
