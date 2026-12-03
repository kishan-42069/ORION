"""Unified LiteLLM gateway for chat completions and structured outputs.

Wraps LiteLLM to provide a single async interface for local Ollama/vLLM models
and cloud providers (OpenAI, Anthropic, Gemini) without code-level lock-in.
"""

from __future__ import annotations

import json
import os
from typing import Any, TypeVar

import litellm
from pydantic import BaseModel

# Suppress LiteLLM's verbose logging by default.
litellm.suppress_debug_info = True

T = TypeVar("T", bound=BaseModel)

# Default local model; override via ADAPTIVE_COMPILER_DEFAULT_MODEL env var.
_DEFAULT_MODEL = os.getenv("ADAPTIVE_COMPILER_DEFAULT_MODEL", "ollama/llama3.1:8b")

# Token budget guards: LiteLLM will raise if the response exceeds this.
_DEFAULT_MAX_TOKENS = int(os.getenv("ADAPTIVE_COMPILER_MAX_TOKENS", "4096"))


def compute_node_num_ctx(
    node_type: Any,
    *,
    has_evidence: bool = False,
    evidence_chars: int = 0,
) -> int:
    """Compute an appropriate Ollama context window size for a DAG node."""
    nt = node_type.value if hasattr(node_type, "value") else str(node_type)
    if nt in {"profile", "query_rewrite", "verify", "critique", "decompose", "compare"}:
        return 2048
    if nt in {"solve", "synthesize"}:
        if not has_evidence or evidence_chars <= 0:
            return 4096
        estimated_tokens = (evidence_chars // 3) + 2048
        if estimated_tokens <= 4096:
            return 4096
        if estimated_tokens <= 8192:
            return 8192
        return 16384
    return 4096


class LLMConfig(BaseModel):
    """Runtime configuration for a single LLM call."""

    model: str = _DEFAULT_MODEL
    temperature: float = 0.0
    max_tokens: int = _DEFAULT_MAX_TOKENS
    # Optional: base URL for local providers (e.g. Ollama at http://localhost:11434)
    api_base: str | None = None
    timeout: float = 60.0
    num_ctx: int | None = None
    keep_alive: str | None = "10m"


class LLMResponse(BaseModel):
    """Structured response returned from every LLM gateway call."""

    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class LLMGateway:
    """Async LiteLLM wrapper for chat completions and structured Pydantic outputs."""

    def __init__(self, config: LLMConfig | None = None) -> None:
        self._config = config or LLMConfig()

    def _resolve_config(self, config: LLMConfig | None) -> LLMConfig:
        """Merge explicitly set fields from an override config onto the gateway default."""
        if config is None:
            return self._config
        overrides = config.model_dump(include=config.model_fields_set)
        return self._config.model_copy(update=overrides)

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        config: LLMConfig | None = None,
    ) -> LLMResponse:
        """Send a chat completion request and return a structured response."""
        cfg = self._resolve_config(config)
        kwargs: dict[str, Any] = {
            "model": cfg.model,
            "messages": messages,
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens,
            "timeout": cfg.timeout,
        }
        if cfg.api_base:
            kwargs["api_base"] = cfg.api_base
        if cfg.model.startswith(("ollama/", "ollama_chat/")):
            if cfg.num_ctx is not None:
                kwargs["num_ctx"] = cfg.num_ctx
            if cfg.keep_alive is not None:
                kwargs["keep_alive"] = cfg.keep_alive

        response = await litellm.acompletion(**kwargs)
        choice = response.choices[0]
        usage = response.usage
        return LLMResponse(
            content=choice.message.content or "",
            model=response.model or cfg.model,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            total_tokens=usage.total_tokens if usage else 0,
        )

    async def complete_structured(
        self,
        messages: list[dict[str, str]],
        schema: type[T],
        *,
        config: LLMConfig | None = None,
    ) -> T:
        """Request a JSON-mode completion and parse it into a Pydantic model.

        Injects a JSON schema instruction into the system prompt so that any
        model (including local Ollama models without native JSON mode) produces
        parseable structured output.
        """
        cfg = self._resolve_config(config)

        schema_instruction = (
            "You MUST respond with ONLY a valid JSON object that strictly conforms "
            f"to this JSON schema:\n{json.dumps(schema.model_json_schema(), indent=2)}\n"
            "Do NOT include any explanation or prose outside the JSON object."
        )

        # Prepend schema instruction to the first system message, or insert one.
        augmented: list[dict[str, str]] = []
        injected = False
        for msg in messages:
            if msg.get("role") == "system" and not injected:
                augmented.append(
                    {"role": "system", "content": msg["content"] + "\n\n" + schema_instruction}
                )
                injected = True
            else:
                augmented.append(msg)
        if not injected:
            augmented.insert(0, {"role": "system", "content": schema_instruction})

        raw = await self.complete(augmented, config=cfg)

        # Strip markdown code fences or surrounding prose if present.
        content = raw.content.strip()
        if "```" in content:
            parts = content.split("```")
            if len(parts) >= 3:
                fenced = parts[1].strip()
                if fenced.startswith("json"):
                    fenced = fenced[4:].strip()
                content = fenced
        if not content.startswith("{") and "{" in content and "}" in content:
            start = content.find("{")
            end = content.rfind("}") + 1
            content = content[start:end]

        return schema.model_validate_json(content)

    def build_messages(
        self,
        system: str,
        user: str,
    ) -> list[dict[str, str]]:
        """Convenience builder for a standard [system, user] message list."""
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
