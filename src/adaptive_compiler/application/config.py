"""Configuration management for ORION (file + ORION_* env overrides)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pydantic import Field
from pydantic_settings import BaseSettings


def get_orion_home(home_override: Path | None = None) -> Path:
    """Return the ORION state directory (~/.orion or ORION_HOME)."""
    if home_override is not None:
        return home_override
    env_home = os.getenv("ORION_HOME")
    if env_home:
        return Path(env_home).expanduser()
    return Path.home() / ".orion"


class OrionConfig(BaseSettings):
    """Unified runtime configuration for CLI and service interfaces."""

    model_config = {"env_prefix": "ORION_", "case_sensitive": False}

    model_name: str = Field(default="ollama/llama3.1:8b")
    api_base: str | None = Field(default=None)
    telemetry_endpoint: str | None = Field(default=None)
    max_tokens: int = Field(default=2048, gt=0)
    timeout_seconds: float = Field(default=60.0, gt=0)
    service_name: str = Field(default="orion")
    enable_heuristic_gate: bool = Field(default=True)
    enable_heuristic_fastpath: bool = Field(default=True)
    enable_deterministic_math: bool = Field(default=True)
    async_durable: bool = Field(default=False)
    max_workers: int | None = Field(default=None)
    stream: bool = Field(default=False)


def config_file_path(home_dir: Path | None = None) -> Path:
    return get_orion_home(home_dir) / "config.json"


def load_config(home_dir: Path | None = None) -> OrionConfig:
    """Load config from ~/.orion/config.json with ORION_* env vars taking precedence."""
    path = config_file_path(home_dir)
    file_data: dict[str, Any] = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                file_data = loaded
        except (OSError, json.JSONDecodeError):
            file_data = {}

    env_cfg = OrionConfig()
    merged = {**file_data, **env_cfg.model_dump(include=env_cfg.model_fields_set)}
    return OrionConfig(**merged)


def save_config(cfg: OrionConfig, home_dir: Path | None = None) -> Path:
    """Persist configuration to ~/.orion/config.json."""
    home = get_orion_home(home_dir)
    home.mkdir(parents=True, exist_ok=True)
    path = config_file_path(home)
    path.write_text(json.dumps(cfg.model_dump(), indent=2), encoding="utf-8")
    return path


def ensure_orion_dirs(home_dir: Path | None = None) -> Path:
    """Initialize ORION state directories (sessions, logs, docs)."""
    home = get_orion_home(home_dir)
    (home / "sessions").mkdir(parents=True, exist_ok=True)
    (home / "logs").mkdir(parents=True, exist_ok=True)
    return home
