"""LLM-as-judge scoring for extractions (no ground truth).

The judge is a single, fixed, strong model. It receives the source document
and a model's extraction, then scores two dimensions PER FIELD:

* faithfulness -- is the extracted value supported by the source document?
  (guards against hallucinated / invented values)
* relevance    -- is the extracted value actually present/meaningful in the
  source text and sensible for the field?

The judge is itself forced to return a structured verdict via a tool schema,
including cited evidence (a quoted span from the document) for every field.
Per-field scores are aggregated into document-level faithfulness/relevance.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from typing import Any

from botocore.exceptions import ClientError

from .config import Config, JudgeConfig
from .extractor import _RETRYABLE, _sleep_backoff


# Tool schema the judge is forced to fill in. Per-field scores in [0,1] plus a
# quoted evidence span so verdicts are auditable rather than opaque.
_JUDGE_TOOL_NAME = "score_extraction"
_JUDGE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "fields": {
            "type": "array",
            "description": "One entry per extracted field being evaluated.",
            "items": {
                "type": "object",
                "properties": {
                    "field": {"type": "string", "description": "Field name."},
                    "extracted_value": {
                        "type": "string",
                        "description": "The value the model extracted (stringified).",
                    },
                    "faithfulness": {
                        "type": "number",
                        "description": (
                            "0.0-1.0. 1.0 = value is fully supported by the "
                            "document; 0.0 = invented / contradicted."
                        ),
                    },
                    "relevance": {
                        "type": "number",
                        "description": (
                            "0.0-1.0. 1.0 = value is present in the source text "
                            "and sensible for this field; 0.0 = irrelevant."
                        ),
                    },
                    "evidence": {
                        "type": "string",
                        "description": (
                            "Quoted span from the document supporting the value, "
                            "or empty string if none exists."
                        ),
                    },
                },
                "required": [
                    "field",
                    "extracted_value",
                    "faithfulness",
                    "relevance",
                    "evidence",
                ],
            },
        },
        "overall_comment": {
            "type": "string",
            "description": "One-sentence overall assessment.",
        },
    },
    "required": ["fields", "overall_comment"],
}

_JUDGE_SYSTEM = (
    "You are a strict, impartial evaluator of information-extraction quality. "
    "You are given a SOURCE DOCUMENT and a candidate EXTRACTION produced by "
    "another model. For every extracted field, judge two things independently:\n"
    "1) faithfulness: is the extracted value supported by the source document? "
    "Penalize any value that is invented, guessed, or contradicts the source.\n"
    "2) relevance: is the extracted value actually present in the source text "
    "and sensible for that field?\n"
    "You must cite a verbatim quoted span from the document as evidence for each "
    "field. If no supporting span exists, leave evidence empty and score "
    "faithfulness accordingly. Do not reward fluency; reward grounding. "
    "Always respond by calling the score_extraction tool."
)


@dataclass
class FieldScore:
    field: str
    extracted_value: str
    faithfulness: float
    relevance: float
    evidence: str


@dataclass
class JudgeResult:
    ok: bool
    fields: list[FieldScore] = field(default_factory=list)
    overall_comment: str | None = None
    faithfulness_avg: float | None = None
    relevance_avg: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    error: str | None = None
    attempts: int = 0


def _build_judge_tool_config() -> dict[str, Any]:
    return {
        "tools": [
            {
                "toolSpec": {
                    "name": _JUDGE_TOOL_NAME,
                    "description": "Record per-field faithfulness and relevance scores with evidence.",
                    "inputSchema": {"json": _JUDGE_TOOL_SCHEMA},
                }
            }
        ],
        "toolChoice": {"tool": {"name": _JUDGE_TOOL_NAME}},
    }


def _clamp01(value: Any) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, v))


def judge_extraction(
    client,
    cfg: Config,
    document_body: str,
    extraction: dict[str, Any],
) -> JudgeResult:
    """Score a single extraction against its source document."""
    judge: JudgeConfig = cfg.judge
    model_id = judge.resolved_id(cfg.aws.region)

    user_text = (
        "SOURCE DOCUMENT:\n"
        f"{document_body}\n\n"
        "CANDIDATE EXTRACTION (JSON):\n"
        f"{json.dumps(extraction, ensure_ascii=False, indent=2)}\n\n"
        "Evaluate every field in the candidate extraction. Call the "
        "score_extraction tool with your per-field verdicts."
    )

    request = {
        "modelId": model_id,
        "system": [{"text": _JUDGE_SYSTEM}],
        "messages": [{"role": "user", "content": [{"text": user_text}]}],
        "toolConfig": _build_judge_tool_config(),
        "inferenceConfig": {
            "maxTokens": judge.max_tokens,
            "temperature": judge.temperature,
            "topP": 1.0,
        },
    }

    last_error: str | None = None
    for attempt in range(1, cfg.run.max_retries + 1):
        start = time.monotonic()
        try:
            resp = client.converse(**request)
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "Unknown")
            last_error = f"{code}: {exc.response.get('Error', {}).get('Message', '')}"
            if code in _RETRYABLE and attempt < cfg.run.max_retries:
                _sleep_backoff(attempt, cfg.run.base_backoff_seconds)
                continue
            return JudgeResult(ok=False, error=last_error, attempts=attempt)
        except Exception as exc:  # noqa: BLE001
            return JudgeResult(ok=False, error=repr(exc), attempts=attempt)

        latency_ms = int((time.monotonic() - start) * 1000)
        return _parse_judge_response(resp, latency_ms, attempt)

    return JudgeResult(ok=False, error=last_error, attempts=cfg.run.max_retries)


def _parse_judge_response(
    resp: dict[str, Any],
    latency_ms: int,
    attempts: int,
) -> JudgeResult:
    usage = resp.get("usage", {})
    content = resp.get("output", {}).get("message", {}).get("content", [])

    verdict: dict[str, Any] | None = None
    for block in content:
        if "toolUse" in block and block["toolUse"].get("name") == _JUDGE_TOOL_NAME:
            verdict = block["toolUse"].get("input")
            break

    if verdict is None:
        return JudgeResult(
            ok=False,
            input_tokens=int(usage.get("inputTokens", 0)),
            output_tokens=int(usage.get("outputTokens", 0)),
            latency_ms=latency_ms,
            error="Judge did not return the forced tool call.",
            attempts=attempts,
        )

    fields: list[FieldScore] = []
    for entry in verdict.get("fields", []) or []:
        fields.append(
            FieldScore(
                field=str(entry.get("field", "")),
                extracted_value=str(entry.get("extracted_value", "")),
                faithfulness=_clamp01(entry.get("faithfulness")),
                relevance=_clamp01(entry.get("relevance")),
                evidence=str(entry.get("evidence", "")),
            )
        )

    faith_avg = (
        sum(f.faithfulness for f in fields) / len(fields) if fields else None
    )
    rel_avg = sum(f.relevance for f in fields) / len(fields) if fields else None

    return JudgeResult(
        ok=True,
        fields=fields,
        overall_comment=verdict.get("overall_comment"),
        faithfulness_avg=faith_avg,
        relevance_avg=rel_avg,
        input_tokens=int(usage.get("inputTokens", 0)),
        output_tokens=int(usage.get("outputTokens", 0)),
        latency_ms=latency_ms,
        attempts=attempts,
    )
