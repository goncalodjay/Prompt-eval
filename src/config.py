"""Typed loader for the engine configuration (``config.yaml``).

The engine config is client-agnostic: AWS settings, models, inference
parameters, judge, run behavior and the local output directory. Everything
client-specific (prompts, schema, documents) lives in a task folder.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class AwsConfig:
    region: str
    profile: str = ""


@dataclass(frozen=True)
class OutputConfig:
    local_dir: str


def resolve_model_id(model_id: str, inference: str, region: str) -> str:
    """Return the modelId used in the Converse call.

    Models that require an inference profile are addressed via a cross-region
    system-defined profile, whose id is the base model id prefixed with the geo
    derived from the region (e.g. ``us-east-1`` -> ``us.``).
    """
    if inference == "profile":
        geo = region.split("-", 1)[0]
        return f"{geo}.{model_id}"
    return model_id


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    inference: str  # "profile" | "on_demand"

    def resolved_id(self, region: str) -> str:
        return resolve_model_id(self.id, self.inference, region)


@dataclass(frozen=True)
class InferenceParams:
    max_tokens: int
    temperature: float | None = None  # None: omitted from the request
    top_p: float | None = None


@dataclass(frozen=True)
class JudgeConfig:
    id: str
    label: str
    inference: str
    max_tokens: int
    temperature: float | None = None
    top_p: float | None = None

    def resolved_id(self, region: str) -> str:
        return resolve_model_id(self.id, self.inference, region)


@dataclass(frozen=True)
class RunConfig:
    concurrency: int
    max_retries: int  # maximum attempts per call, including the first one
    base_backoff_seconds: float
    resume: bool


@dataclass(frozen=True)
class Config:
    aws: AwsConfig
    output: OutputConfig
    models: list[ModelSpec]
    inference_params: InferenceParams
    judge: JudgeConfig
    run: RunConfig


class ConfigError(ValueError):
    """Raised when the configuration is missing or invalid."""


def _require(mapping: dict[str, Any], key: str, ctx: str) -> Any:
    if key not in mapping or mapping[key] is None:
        raise ConfigError(f"Missing required config key '{key}' in {ctx}.")
    return mapping[key]


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{name} must be true or false.")
    return value


def _section(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = _require(raw, key, "root")
    if not isinstance(value, dict):
        raise ConfigError(f"'{key}' must be a mapping.")
    return value


def _check_inference(model_id: str, inference: str) -> str:
    if inference not in ("profile", "on_demand"):
        raise ConfigError(
            f"Model '{model_id}' has invalid inference '{inference}' "
            "(expected 'profile' or 'on_demand')."
        )
    return inference


def load_config(path: str | Path) -> Config:
    """Load and validate the YAML config into a typed ``Config`` object."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        raise ConfigError(f"Cannot parse {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("The config root must be a mapping.")

    try:
        cfg = _build_config(raw)
    except ConfigError:
        raise
    except (TypeError, ValueError, AttributeError) as exc:
        raise ConfigError(f"Invalid config value: {exc}") from exc

    if cfg.run.concurrency < 1:
        raise ConfigError("run.concurrency must be at least 1.")
    if cfg.run.max_retries < 1:
        raise ConfigError("run.max_retries must be at least 1.")
    if cfg.run.base_backoff_seconds < 0:
        raise ConfigError("run.base_backoff_seconds must not be negative.")
    return cfg


def _build_config(raw: dict[str, Any]) -> Config:
    aws_raw = _section(raw, "aws")
    output_raw = raw.get("output") or {}
    models_raw = _require(raw, "models", "root")
    params_raw = _section(raw, "inference_params")
    judge_raw = _section(raw, "judge")
    run_raw = _section(raw, "run")

    if not isinstance(models_raw, list) or not models_raw:
        raise ConfigError("'models' must be a non-empty list.")

    region = str(_require(aws_raw, "region", "aws"))

    models: list[ModelSpec] = []
    seen: set[str] = set()
    for entry in models_raw:
        model_id = str(_require(entry, "id", "models[]"))
        model = ModelSpec(
            id=model_id,
            label=str(entry.get("label") or model_id),
            inference=_check_inference(model_id, entry.get("inference", "on_demand")),
        )
        resolved = model.resolved_id(region)
        if resolved in seen:
            raise ConfigError(f"Duplicate model in 'models': {resolved}")
        seen.add(resolved)
        models.append(model)

    judge_id = str(_require(judge_raw, "id", "judge"))

    return Config(
        aws=AwsConfig(region=region, profile=aws_raw.get("profile", "") or ""),
        output=OutputConfig(local_dir=str(output_raw.get("local_dir") or "out")),
        models=models,
        inference_params=InferenceParams(
            max_tokens=int(params_raw.get("max_tokens", 4096)),
            temperature=_optional_float(params_raw.get("temperature")),
            top_p=_optional_float(params_raw.get("top_p")),
        ),
        judge=JudgeConfig(
            id=judge_id,
            label=str(judge_raw.get("label") or judge_id),
            inference=_check_inference(judge_id, judge_raw.get("inference", "profile")),
            max_tokens=int(judge_raw.get("max_tokens", 4096)),
            temperature=_optional_float(judge_raw.get("temperature")),
            top_p=_optional_float(judge_raw.get("top_p")),
        ),
        run=RunConfig(
            concurrency=int(run_raw.get("concurrency", 6)),
            max_retries=int(run_raw.get("max_retries", 5)),
            base_backoff_seconds=float(run_raw.get("base_backoff_seconds", 2.0)),
            resume=_boolean(run_raw.get("resume", True), "run.resume"),
        ),
    )
