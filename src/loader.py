"""S3 document loader.

Lists and downloads the already-extracted JSON documents that serve as the
inputs to the evaluation matrix.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .config import Config


@dataclass(frozen=True)
class Document:
    """A single source document loaded from S3."""

    doc_id: str          # stable id (the S3 key relative to the prefix)
    key: str             # full S3 key
    body: str            # raw text content (JSON string) fed to the prompt
    parsed: Any          # parsed JSON (dict/list) if it parses, else None


def _make_s3_client(cfg: Config):
    import boto3

    session_kwargs: dict[str, Any] = {"region_name": cfg.aws.region}
    if cfg.aws.profile:
        session_kwargs["profile_name"] = cfg.aws.profile
    session = boto3.Session(**session_kwargs)
    return session.client("s3")


def load_documents(cfg: Config) -> list[Document]:
    """Download every matching JSON object under the configured input prefix.

    Returns them sorted by key for deterministic run ordering.
    """
    s3 = _make_s3_client(cfg)
    bucket = cfg.input.bucket
    prefix = cfg.input.prefix
    suffix = cfg.input.suffix

    keys: list[str] = []
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith("/"):
                continue  # skip folder markers
            if suffix and not key.endswith(suffix):
                continue
            keys.append(key)

    keys.sort()
    if cfg.input.max_documents is not None:
        keys = keys[: cfg.input.max_documents]

    documents: list[Document] = []
    for key in keys:
        resp = s3.get_object(Bucket=bucket, Key=key)
        body = resp["Body"].read().decode("utf-8")
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            parsed = None
        doc_id = key[len(prefix):] if key.startswith(prefix) else key
        documents.append(
            Document(doc_id=doc_id, key=key, body=body, parsed=parsed)
        )

    return documents
