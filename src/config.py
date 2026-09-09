"""Typed configuration loader for the prompt-evaluation pipeline.

Parses ``config.yaml`` into dataclasses and performs lightweight validation so
failures surface early (before any Bedrock/S3 calls are made).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


# --------------------------------------------------------------------------- #
# Dataclasses
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AwsConfig:
    region: str
    profile: str = ""


@dataclass(frozen=True)
class InputConfig:
    bucket: str
    prefix: str
    suffix: str
    max_documents: int | None = None


@dataclass(frozen=True)
class OutputConfig:
    bucket: str
    prefix: str
    local_dir: str


@dataclass(frozen=True)
class PromptConfig:
    system: str
    user_template: str

    def render_user(self, document: str) -> str:
        """Render the user prompt for a given document body."""
        return self.user_template.replace("{document}", document)


@dataclass(frozen=True)
class ExtractionTool:
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    inference: str  # "profile" | "on_demand"

    def resolved_id(self, region: str) -> str:
        """Return the modelId used in the Converse call.

        Models that require an inference profile are addressed via a
        cross-region system-defined profile, whose id is the base model id
        prefixed with the geo (derived from the region, e.g. ``us.``).
        """
        if self.inference == "profile":
            geo = region.split("-", 1)[0]  # us-east-1 -> us
            return f"{geo}.{self.id}"
        return self.id


@dataclass(frozen=True)
class InferenceParams:
    max_tokens: int
    temperature: float
    top_p: float


@dataclass(frozen=True)
class JudgeConfig:
    id: str
    label: str
    inference: str
    max_tokens: int
    temperature: float

    def resolved_id(self, region: str) -> str:
        if self.inference == "profile":
            geo = region.split("-", 1)[0]
            return f"{geo}.{self.id}"
        return self.id


@dataclass(frozen=True)
class RunConfig:
    concurrency: int
    max_retries: int
    base_backoff_seconds: float
    resume: bool


@dataclass(frozen=True)
class Config:
    aws: AwsConfig
    input: InputConfig
    output: OutputConfig
    prompt: PromptConfig
    extraction_tool: ExtractionTool
    models: list[ModelSpec]
    inference_params: InferenceParams
    judge: JudgeConfig
    run: RunConfig


# --------------------------------------------------------------------------- #
# Loading & validation
# --------------------------------------------------------------------------- #
class ConfigError(ValueError):
    """Raised when the configuration is missing or invalid."""


def _require(mapping: dict[str, Any], key: str, ctx: str) -> Any:
    if key not in mapping or mapping[key] is None:
        raise ConfigError(f"Missing required config key '{key}' in {ctx}.")
    return mapping[key]


def load_config(path: str | Path) -> Config:
    """Load and validate the YAML config into a typed ``Config`` object."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}

    aws_raw = _require(raw, "aws", "root")
    input_raw = _require(raw, "input", "root")
    output_raw = _require(raw, "output", "root")
    prompt_raw = _require(raw, "prompt", "root")
    tool_raw = _require(raw, "extraction_tool", "root")
    models_raw = _require(raw, "models", "root")
    params_raw = _require(raw, "inference_params", "root")
    judge_raw = _require(raw, "judge", "root")
    run_raw = _require(raw, "run", "root")

    if not isinstance(models_raw, list) or not models_raw:
        raise ConfigError("'models' must be a non-empty list.")

    models = [
        ModelSpec(
            id=_require(m, "id", "models[]"),
            label=m.get("label", m.get("id", "unknown")),
            inference=m.get("inference", "on_demand"),
        )
        for m in models_raw
    ]

    for m in models:
        if m.inference not in ("profile", "on_demand"):
            raise ConfigError(
                f"Model '{m.id}' has invalid inference '{m.inference}' "
                "(expected 'profile' or 'on_demand')."
            )

    cfg = Config(
        aws=AwsConfig(
            region=_require(aws_raw, "region", "aws"),
            profile=aws_raw.get("profile", "") or "",
        ),
        input=InputConfig(
            bucket=_require(input_raw, "bucket", "input"),
            prefix=input_raw.get("prefix", ""),
            suffix=input_raw.get("suffix", ".json"),
            max_documents=input_raw.get("max_documents"),
        ),
        output=OutputConfig(
            bucket=_require(output_raw, "bucket", "output"),
            prefix=output_raw.get("prefix", "eval-runs/"),
            local_dir=output_raw.get("local_dir", "out"),
        ),
        prompt=PromptConfig(
            system=_require(prompt_raw, "system", "prompt"),
            user_template=_require(prompt_raw, "user_template", "prompt"),
        ),
        extraction_tool=ExtractionTool(
            name=_require(tool_raw, "name", "extraction_tool"),
            description=tool_raw.get("description", ""),
            input_schema=_require(tool_raw, "input_schema", "extraction_tool"),
        ),
        models=models,
        inference_params=InferenceParams(
            max_tokens=int(params_raw.get("max_tokens", 4096)),
            temperature=float(params_raw.get("temperature", 0.0)),
            top_p=float(params_raw.get("top_p", 1.0)),
        ),
        judge=JudgeConfig(
            id=_require(judge_raw, "id", "judge"),
            label=judge_raw.get("label", judge_raw.get("id", "judge")),
            inference=judge_raw.get("inference", "profile"),
            max_tokens=int(judge_raw.get("max_tokens", 4096)),
            temperature=float(judge_raw.get("temperature", 0.0)),
        ),
        run=RunConfig(
            concurrency=int(run_raw.get("concurrency", 6)),
            max_retries=int(run_raw.get("max_retries", 5)),
            base_backoff_seconds=float(run_raw.get("base_backoff_seconds", 2.0)),
            resume=bool(run_raw.get("resume", True)),
        ),
    )
    return cfg


def validate_placeholders(cfg: Config) -> list[str]:
    """Return a list of human-readable warnings for unfilled TODO placeholders.

    Used by the ``--dry-run`` path so the user knows what still needs editing
    before a real run.
    """
    warnings: list[str] = []
    if cfg.input.bucket.startswith("TODO"):
        warnings.append("input.bucket still has a TODO placeholder.")
    if cfg.output.bucket.startswith("TODO"):
        warnings.append("output.bucket still has a TODO placeholder.")
    if "TODO" in cfg.prompt.system:
        warnings.append("prompt.system still contains TODO text.")
    if "TODO" in cfg.prompt.user_template:
        warnings.append("prompt.user_template still contains TODO text.")
    props = cfg.extraction_tool.input_schema.get("properties", {})
    if "example_field" in props:
        warnings.append(
            "extraction_tool.input_schema still uses the example placeholder "
            "schema (example_field)."
        )
    return warnings
