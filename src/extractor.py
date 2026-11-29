"""Extraction via the Bedrock Converse API with a forced tool schema.

Every model under test is invoked through the unified Converse API and forced
(via ``toolChoice``) to call the extraction tool, so all outputs share one shape
and are directly comparable.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

from .bedrock import converse, forced_tool_config, sampling_config, tool_input
from .config import Config, ModelSpec
from .task import TOOL_DESCRIPTION, TOOL_NAME, Task


@dataclass
class ExtractionResult:
    """Outcome of one extraction call (one doc x one model)."""

    extraction: Any = None
    stop_reason: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    time_ms: int | None = None
    total_time_ms: int = 0
    attempts: int = 0
    error: str | None = None
    error_code: str | None = None  # safe to log

    @property
    def ok(self) -> bool:
        return self.extraction is not None


def extract(
    client,
    cfg: Config,
    task: Task,
    model: ModelSpec,
    document: str,
    stop: threading.Event | None = None,
) -> ExtractionResult:
    """Run one extraction: task prompt + forced tool schema against one model."""
    params = cfg.inference_params
    request = {
        "modelId": model.resolved_id(cfg.aws.region),
        "system": [{"text": task.system}],
        "messages": [{"role": "user", "content": [{"text": task.render_user(document)}]}],
        "toolConfig": forced_tool_config(TOOL_NAME, TOOL_DESCRIPTION, task.schema),
        "inferenceConfig": sampling_config(
            params.max_tokens, params.temperature, params.top_p
        ),
    }

    call = converse(client, request, cfg.run, stop)
    result = ExtractionResult(
        time_ms=call.time_ms,
        total_time_ms=call.total_time_ms,
        attempts=call.attempts,
        error=call.error,
        error_code=call.error_code,
    )
    if call.response is None:
        return result

    usage = call.response.get("usage", {})
    result.input_tokens = int(usage.get("inputTokens", 0))
    result.output_tokens = int(usage.get("outputTokens", 0))
    result.stop_reason = call.response.get("stopReason")
    result.extraction = tool_input(call.response, TOOL_NAME)
    if result.extraction is None:
        result.error_code = "NoToolCall"
        result.error = (
            f"Model did not return the forced tool call (stopReason={result.stop_reason})."
        )
    return result
