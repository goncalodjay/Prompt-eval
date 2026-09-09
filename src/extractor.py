"""Extraction via the Bedrock Converse API with a forced tool schema.

Every model under test is invoked through the unified Converse API and forced
(via ``toolChoice``) to call the extraction tool. This guarantees all models
return the same JSON shape, making the comparison fair and machine-parseable.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any

from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError

from .config import Config, ExtractionTool, InferenceParams, ModelSpec


# Error codes worth retrying (throttling / transient service issues).
_RETRYABLE = {
    "ThrottlingException",
    "TooManyRequestsException",
    "ServiceUnavailableException",
    "InternalServerException",
    "ModelTimeoutException",
    "ModelNotReadyException",
}


@dataclass
class ExtractionResult:
    """Outcome of one extraction call (one doc x one model)."""

    ok: bool
    extraction: dict[str, Any] | None = None
    raw_text: str | None = None          # any non-tool text the model emitted
    stop_reason: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    error: str | None = None
    attempts: int = 0


def make_bedrock_client(cfg: Config):
    """Create a bedrock-runtime client with adaptive retries disabled.

    We manage retries ourselves for fine-grained backoff and attempt counting,
    so botocore's built-in retry is set to a single attempt.
    """
    import boto3

    session_kwargs: dict[str, Any] = {"region_name": cfg.aws.region}
    if cfg.aws.profile:
        session_kwargs["profile_name"] = cfg.aws.profile
    session = boto3.Session(**session_kwargs)
    boto_cfg = BotoConfig(
        retries={"max_attempts": 1, "mode": "standard"},
        read_timeout=300,
        connect_timeout=15,
    )
    return session.client("bedrock-runtime", config=boto_cfg)


def _build_tool_config(tool: ExtractionTool) -> dict[str, Any]:
    """Build the Converse ``toolConfig`` that forces the extraction tool."""
    return {
        "tools": [
            {
                "toolSpec": {
                    "name": tool.name,
                    "description": tool.description,
                    "inputSchema": {"json": tool.input_schema},
                }
            }
        ],
        # Force the model to call our tool (no free-form answer).
        "toolChoice": {"tool": {"name": tool.name}},
    }


def _sleep_backoff(attempt: int, base: float) -> None:
    """Exponential backoff with full jitter."""
    delay = base * (2 ** (attempt - 1))
    time.sleep(delay * (0.5 + random.random() * 0.5))


def extract(
    client,
    cfg: Config,
    model: ModelSpec,
    document_body: str,
) -> ExtractionResult:
    """Run one extraction: prompt + forced tool schema against one model."""
    params: InferenceParams = cfg.inference_params
    model_id = model.resolved_id(cfg.aws.region)
    tool_config = _build_tool_config(cfg.extraction_tool)
    user_text = cfg.prompt.render_user(document_body)

    request = {
        "modelId": model_id,
        "system": [{"text": cfg.prompt.system}],
        "messages": [{"role": "user", "content": [{"text": user_text}]}],
        "toolConfig": tool_config,
        "inferenceConfig": {
            "maxTokens": params.max_tokens,
            "temperature": params.temperature,
            "topP": params.top_p,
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
            return ExtractionResult(ok=False, error=last_error, attempts=attempt)
        except Exception as exc:  # noqa: BLE001 - surface anything else as failure
            return ExtractionResult(ok=False, error=repr(exc), attempts=attempt)

        latency_ms = int((time.monotonic() - start) * 1000)
        return _parse_converse_response(resp, cfg.extraction_tool.name, latency_ms, attempt)

    return ExtractionResult(ok=False, error=last_error, attempts=cfg.run.max_retries)


def _parse_converse_response(
    resp: dict[str, Any],
    tool_name: str,
    latency_ms: int,
    attempts: int,
) -> ExtractionResult:
    """Pull the tool-use payload and token usage out of a Converse response."""
    usage = resp.get("usage", {})
    stop_reason = resp.get("stopReason")
    output = resp.get("output", {}).get("message", {})
    content = output.get("content", [])

    extraction: dict[str, Any] | None = None
    text_parts: list[str] = []
    for block in content:
        if "toolUse" in block:
            tu = block["toolUse"]
            if tu.get("name") == tool_name:
                extraction = tu.get("input")
        elif "text" in block:
            text_parts.append(block["text"])

    ok = extraction is not None
    return ExtractionResult(
        ok=ok,
        extraction=extraction,
        raw_text="\n".join(text_parts) if text_parts else None,
        stop_reason=stop_reason,
        input_tokens=int(usage.get("inputTokens", 0)),
        output_tokens=int(usage.get("outputTokens", 0)),
        latency_ms=latency_ms,
        error=None if ok else "Model did not return the forced tool call.",
        attempts=attempts,
    )
