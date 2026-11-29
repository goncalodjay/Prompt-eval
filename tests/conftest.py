"""Shared fixtures: a temporary task, config and a fake Bedrock client."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import pytest
import yaml
from botocore.exceptions import ClientError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "title": {"type": ["string", "null"]},
        "count": {"type": ["integer", "null"]},
    },
    "required": ["title", "count"],
}


def client_error(code: str) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": "fake"}}, "Converse")


def tool_response(name: str, payload) -> dict:
    return {
        "usage": {"inputTokens": 10, "outputTokens": 5},
        "stopReason": "tool_use",
        "output": {"message": {"content": [{"toolUse": {"name": name, "input": payload}}]}},
    }


def verdict(*fields: str, score: float = 1.0) -> dict:
    return {
        "fields": [
            {
                "field": f,
                "extracted_value": "x",
                "faithfulness": score,
                "relevance": score,
                "evidence": "",
            }
            for f in fields
        ],
        "overall_comment": "fine",
    }


class FakeBedrock:
    """Answers Converse calls from callables; records every request."""

    def __init__(self, extract=None, judge=None):
        self.extract = extract or (lambda req: {"title": "Alpha", "count": 1})
        self.judge = judge or (lambda req: verdict("title", "count"))
        self.requests: list[dict] = []
        self._lock = threading.Lock()

    def converse(self, **request):
        with self._lock:
            self.requests.append(request)
        name = request["toolConfig"]["toolChoice"]["tool"]["name"]
        handler = self.judge if name == "score_extraction" else self.extract
        payload = handler(request)
        if isinstance(payload, Exception):
            raise payload
        return tool_response(name, payload)


@pytest.fixture
def task_dir(tmp_path: Path) -> Path:
    root = tmp_path / "tasks" / "demo"
    (root / "docs").mkdir(parents=True)
    (root / "expected").mkdir()
    (root / "system.md").write_text("Extract.", encoding="utf-8")
    (root / "user.md").write_text('Format {"a": 1}\n{document}\n{other}', encoding="utf-8")
    (root / "schema.json").write_text(json.dumps(SCHEMA), encoding="utf-8")
    (root / "docs" / "a.md").write_text("SECRET-A Alpha 1", encoding="utf-8")
    (root / "docs" / "b.md").write_text("SECRET-B Beta 2", encoding="utf-8")
    (root / "expected" / "a.json").write_text('{"title": "Alpha", "count": 1}', encoding="utf-8")
    return root


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    config = {
        "aws": {"region": "us-east-1"},
        "output": {"local_dir": str(tmp_path / "out")},
        "models": [
            {"id": "vendor.good", "label": "Good"},
            {"id": "vendor.bad", "label": "Bad", "inference": "profile"},
        ],
        "inference_params": {"max_tokens": 100},
        "judge": {"id": "vendor.judge", "label": "Judge", "inference": "on_demand"},
        "run": {"concurrency": 2, "max_retries": 3, "base_backoff_seconds": 0},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path
