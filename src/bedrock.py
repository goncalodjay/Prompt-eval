"""Bedrock Converse client creation and the shared retry/timing wrapper."""

from __future__ import annotations

import random
import threading
import time
from dataclasses import dataclass
from typing import Any

from botocore.config import Config as BotoConfig
from botocore.exceptions import (
    ClientError,
    ConnectionClosedError,
    ConnectTimeoutError,
    EndpointConnectionError,
    ReadTimeoutError,
)

from .config import Config, RunConfig

# Error codes worth retrying (throttling / transient service issues).
_RETRYABLE = {
    "ThrottlingException",
    "TooManyRequestsException",
    "ServiceUnavailableException",
    "InternalServerException",
    "ModelTimeoutException",
    "ModelNotReadyException",
    "ModelErrorException",
}
_RETRYABLE_NETWORK = (
    ReadTimeoutError,
    ConnectTimeoutError,
    EndpointConnectionError,
    ConnectionClosedError,
)

ACCESS_DENIED = "AccessDeniedException"
# Error codes / exception types meaning no call in this run can succeed.
CREDENTIAL_ERRORS = {
    "NoCredentialsError",
    "PartialCredentialsError",
    "CredentialRetrievalError",
    "NoAuthTokenError",
    "TokenRetrievalError",
    "SSOError",
    "SSOTokenLoadError",
    "UnauthorizedSSOTokenError",
    "ProfileNotFound",
    "NoRegionError",
    "UnrecognizedClientException",
    "ExpiredTokenException",
    "InvalidSignatureException",
    "InvalidClientTokenId",
    "SignatureDoesNotMatch",
}
CANCELLED = "Cancelled"


@dataclass
class CallResult:
    """Outcome of one logical Converse call, including its retries."""

    response: dict[str, Any] | None
    error: str | None  # full detail; may echo request content
    error_code: str | None  # service error code or exception type; safe to log
    attempts: int
    time_ms: int | None  # successful attempt only; None if the call failed
    total_time_ms: int  # all attempts plus backoff


def make_bedrock_client(cfg: Config):
    """Create a bedrock-runtime client with botocore retries disabled.

    Retries are handled here for fine-grained backoff and attempt counting.
    """
    import boto3

    session_kwargs: dict[str, Any] = {"region_name": cfg.aws.region}
    if cfg.aws.profile:
        session_kwargs["profile_name"] = cfg.aws.profile
    session = boto3.Session(**session_kwargs)
    boto_cfg = BotoConfig(
        retries={"total_max_attempts": 1, "mode": "standard"},
        read_timeout=300,
        connect_timeout=15,
        max_pool_connections=max(10, cfg.run.concurrency),
    )
    return session.client("bedrock-runtime", config=boto_cfg)


def _backoff(attempt: int, base: float, stop: threading.Event) -> bool:
    """Exponential backoff with jitter. Returns True if the run is stopping."""
    delay = base * (2 ** (attempt - 1))
    return stop.wait(delay * (0.5 + random.random() * 0.5))


def _elapsed_ms(since: float) -> int:
    return int((time.monotonic() - since) * 1000)


def converse(
    client,
    request: dict[str, Any],
    run: RunConfig,
    stop: threading.Event | None = None,
) -> CallResult:
    """Call ``client.converse`` with retries. Never raises for call failures.

    Once ``stop`` is set no further attempt is started.
    """
    stop = stop or threading.Event()
    first_start = time.monotonic()
    attempts = 0
    error, code = "Run stopped before the call.", CANCELLED
    while not stop.is_set():
        attempts += 1
        start = time.monotonic()
        try:
            response = client.converse(**request)
        except ClientError as exc:
            info = exc.response.get("Error", {})
            code = str(info.get("Code", "Unknown"))
            error = f"{code}: {info.get('Message', '')}"
            retryable = code in _RETRYABLE
        except Exception as exc:  # noqa: BLE001 - surface anything else as failure
            code = type(exc).__name__
            error = repr(exc)
            retryable = isinstance(exc, _RETRYABLE_NETWORK)
        else:
            return CallResult(
                response=response,
                error=None,
                error_code=None,
                attempts=attempts,
                time_ms=_elapsed_ms(start),
                total_time_ms=_elapsed_ms(first_start),
            )
        if not retryable or attempts >= run.max_retries:
            break
        if _backoff(attempts, run.base_backoff_seconds, stop):
            break
    return CallResult(
        response=None,
        error=error,
        error_code=code,
        attempts=attempts,
        time_ms=None,
        total_time_ms=_elapsed_ms(first_start),
    )


def sampling_config(
    max_tokens: int, temperature: float | None, top_p: float | None
) -> dict[str, Any]:
    """Build ``inferenceConfig``, omitting unset sampling parameters."""
    config: dict[str, Any] = {"maxTokens": max_tokens}
    if temperature is not None:
        config["temperature"] = temperature
    if top_p is not None:
        config["topP"] = top_p
    return config


def forced_tool_config(name: str, description: str, schema: dict[str, Any]) -> dict[str, Any]:
    """Build a Converse ``toolConfig`` that forces a single tool."""
    return {
        "tools": [
            {
                "toolSpec": {
                    "name": name,
                    "description": description,
                    "inputSchema": {"json": schema},
                }
            }
        ],
        "toolChoice": {"tool": {"name": name}},
    }


def tool_input(response: dict[str, Any], name: str) -> Any:
    """Return the input of the first ``name`` tool call, or None."""
    content = response.get("output", {}).get("message", {}).get("content", [])
    for block in content:
        if "toolUse" in block and block["toolUse"].get("name") == name:
            return block["toolUse"].get("input")
    return None
