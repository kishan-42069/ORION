"""FastAPI application factory for ORION.

Creates and wires the FastAPI app with lifespan, routers, and telemetry.
Shares configuration with the CLI-native OrionConfig.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from adaptive_compiler.adapters.llm import LLMConfig, LLMGateway
from adaptive_compiler.application.config import OrionConfig
from adaptive_compiler.telemetry import configure_telemetry

logger = logging.getLogger(__name__)


class AppSettings(OrionConfig):
    """FastAPI configuration inheriting ORION_* settings from OrionConfig."""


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
