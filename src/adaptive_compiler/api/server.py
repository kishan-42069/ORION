"""FastAPI application factory for ORION.

Creates and wires the FastAPI app with lifespan, routers, and telemetry.
All heavy resources (gateway, profiler) are initialised once on startup
and torn down on shutdown via the lifespan context manager.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import Field
from pydantic_settings import BaseSettings

from adaptive_compiler.adapters.llm import LLMConfig, LLMGateway
from adaptive_compiler.telemetry import configure_telemetry

logger = logging.getLogger(__name__)


class AppSettings(BaseSettings):
    model_config = {"env_prefix": "ORION_", "case_sensitive": False}

    model_name: str = Field(default="ollama/llama3.1:8b")
    api_base: str | None = Field(default=None)
    telemetry_endpoint: str | None = Field(default=None)
    max_tokens: int = Field(default=2048)
    timeout_seconds: float = Field(default=60.0)
    service_name: str = Field(default="orion")
    enable_heuristic_gate: bool = Field(default=True)
    enable_heuristic_fastpath: bool = Field(default=True)
    enable_deterministic_math: bool = Field(default=True)
    async_durable: bool = Field(default=False)
    max_workers: int | None = Field(default=None)


# Module-level shared gateway — set during lifespan startup.
_gateway: LLMGateway | None = None


def get_gateway() -> LLMGateway:
    if _gateway is None:
        raise RuntimeError("Application not started: gateway not initialised.")
    return _gateway


def get_settings() -> AppSettings:
    return AppSettings()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    global _gateway
    settings: AppSettings = app.state.settings

    configure_telemetry(
        service_name=settings.service_name,
        export_endpoint=settings.telemetry_endpoint,
    )

    cfg = LLMConfig(
        model=settings.model_name,
        api_base=settings.api_base,
        max_tokens=settings.max_tokens,
        timeout=settings.timeout_seconds,
    )
    _gateway = LLMGateway(config=cfg)
    logger.info("ORION startup complete — model=%s", settings.model_name)

    yield

    _gateway = None
    logger.info("ORION shutdown complete.")


def create_app(settings: AppSettings | None = None) -> FastAPI:
    """Create and return the configured FastAPI application."""
    if settings is None:
        settings = AppSettings()

    app = FastAPI(
        title="ORION — Adaptive Reasoning Compiler",
        description=(
            "Orchestrated Reasoning and Intelligent Operations Network. "
            "Submits tasks, ingests documents, runs benchmarks, and inspects execution traces."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = settings

    from adaptive_compiler.api.routes import router
    app.include_router(router)

    return app
