"""Configuration for the independent ``perfrace debug`` command."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from perfrace.run.config.gateway import ApiGatewayConfig
from perfrace.run.config.resources import HostResourcesConfig
from perfrace.settings import expand_environment


class DebugConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    mode: Literal["capture", "replay"]
    run_config: Path | None = Field(default=None, strict=False)
    source: Path | None = Field(default=None, alias="from", strict=False)
    until: Literal["REVIEW_DONE", "DONE"] | None = None
    task_budget_sec: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    output_dir: Path | None = Field(default=None, strict=False)
    harness_source: Path | None = Field(default=None, strict=False)
    api_gateway: ApiGatewayConfig | None = None
    host_resources: HostResourcesConfig | None = None

    @model_validator(mode="after")
    def validate_mode(self) -> "DebugConfig":
        if self.mode == "capture":
            if self.run_config is None:
                raise ValueError("Capture requires run_config")
            if self.model_fields_set - {"mode", "run_config"}:
                raise ValueError("Capture uses task and execution settings from run_config")
        else:
            if "run_config" in self.model_fields_set:
                raise ValueError("Replay restores saved settings; run_config is not accepted")
            if any(
                value is None
                for value in (
                    self.source,
                    self.until,
                    self.task_budget_sec,
                    self.output_dir,
                )
            ):
                raise ValueError("Replay requires from, until, task_budget_sec, and output_dir")
            if self.api_gateway is None or self.api_gateway.base_url is None:
                raise ValueError("Replay requires api_gateway.base_url for its new session")
            if self.until == "DONE" and self.task_budget_sec <= 300:
                raise ValueError("Replay until DONE requires task_budget_sec > 300")
            if self.host_resources is not None and self.host_resources.trial_process_isolation:
                raise ValueError("Review replay does not support trial_process_isolation")
        return self


def load_debug(path: Path) -> DebugConfig:
    """Resolve debug paths relative to the repository, like run configuration paths."""
    try:
        raw = expand_environment(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ValueError(f"Failed to read debug config {path}: {error}") from error
    config = DebugConfig.model_validate(raw)
    root = Path(__file__).resolve().parents[2]
    paths = {}
    for name in ("run_config", "source", "output_dir", "harness_source"):
        value = getattr(config, name)
        if value is not None:
            expanded = value.expanduser()
            paths[name] = (expanded if expanded.is_absolute() else root / expanded).resolve()
    return config.model_copy(update=paths)
