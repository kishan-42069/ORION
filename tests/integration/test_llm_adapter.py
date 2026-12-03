"""Integration tests for the LLM gateway (fully mocked — no live model calls)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import BaseModel

from adaptive_compiler.adapters.llm import LLMConfig, LLMGateway, LLMResponse


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_mock_response(content: str, model: str = "ollama/llama3.1:8b") -> MagicMock:
    """Build a minimal litellm-shaped response mock."""
    usage = MagicMock()
    usage.prompt_tokens = 10
    usage.completion_tokens = 20
    usage.total_tokens = 30

    choice = MagicMock()
    choice.message.content = content

    response = MagicMock()
    response.choices = [choice]
    response.model = model
    response.usage = usage
    return response


# ---------------------------------------------------------------------------
# Tests: LLMGateway.complete
# ---------------------------------------------------------------------------

class TestLLMGatewayComplete:
    @pytest.mark.asyncio
    async def test_complete_returns_llm_response(self) -> None:
        gw = LLMGateway(LLMConfig(model="ollama/llama3.1:8b"))
        mock_resp = _make_mock_response("Paris is the capital of France.")

        with patch("adaptive_compiler.adapters.llm.litellm.acompletion", new=AsyncMock(return_value=mock_resp)):
            result = await gw.complete([{"role": "user", "content": "Capital of France?"}])

        assert isinstance(result, LLMResponse)
        assert "Paris" in result.content
        assert result.total_tokens == 30
        assert result.prompt_tokens == 10

    @pytest.mark.asyncio
    async def test_complete_uses_config_model(self) -> None:
        cfg = LLMConfig(model="openai/gpt-4o")
        gw = LLMGateway(cfg)
        mock_resp = _make_mock_response("42", model="openai/gpt-4o")

        with patch("adaptive_compiler.adapters.llm.litellm.acompletion", new=AsyncMock(return_value=mock_resp)) as mock_call:
            await gw.complete([{"role": "user", "content": "Answer?"}])
            call_kwargs = mock_call.call_args.kwargs
            assert call_kwargs["model"] == "openai/gpt-4o"

    @pytest.mark.asyncio
    async def test_complete_passes_api_base_when_set(self) -> None:
        cfg = LLMConfig(model="ollama/mistral", api_base="http://localhost:11434")
        gw = LLMGateway(cfg)
        mock_resp = _make_mock_response("hi")

        with patch("adaptive_compiler.adapters.llm.litellm.acompletion", new=AsyncMock(return_value=mock_resp)) as mock_call:
            await gw.complete([{"role": "user", "content": "hi"}])
            call_kwargs = mock_call.call_args.kwargs
            assert call_kwargs["api_base"] == "http://localhost:11434"

    @pytest.mark.asyncio
    async def test_complete_no_api_base_by_default(self) -> None:
        gw = LLMGateway(LLMConfig())
        mock_resp = _make_mock_response("hi")

        with patch("adaptive_compiler.adapters.llm.litellm.acompletion", new=AsyncMock(return_value=mock_resp)) as mock_call:
            await gw.complete([{"role": "user", "content": "hi"}])
            call_kwargs = mock_call.call_args.kwargs
            assert "api_base" not in call_kwargs


# ---------------------------------------------------------------------------
# Tests: LLMGateway.complete_structured
# ---------------------------------------------------------------------------

class _TestSchema(BaseModel):
    answer: str
    confidence: float


class TestLLMGatewayStructured:
    @pytest.mark.asyncio
    async def test_structured_parses_valid_json(self) -> None:
        gw = LLMGateway()
        json_body = '{"answer": "Paris", "confidence": 0.98}'
        mock_resp = _make_mock_response(json_body)

        with patch("adaptive_compiler.adapters.llm.litellm.acompletion", new=AsyncMock(return_value=mock_resp)):
            result = await gw.complete_structured(
                [{"role": "user", "content": "Capital of France?"}],
                _TestSchema,
            )

        assert isinstance(result, _TestSchema)
        assert result.answer == "Paris"
        assert result.confidence == 0.98

    @pytest.mark.asyncio
    async def test_structured_strips_markdown_code_fences(self) -> None:
        gw = LLMGateway()
        fenced = '```json\n{"answer": "Berlin", "confidence": 0.9}\n```'
        mock_resp = _make_mock_response(fenced)

        with patch("adaptive_compiler.adapters.llm.litellm.acompletion", new=AsyncMock(return_value=mock_resp)):
            result = await gw.complete_structured(
                [{"role": "user", "content": "Capital of Germany?"}],
                _TestSchema,
            )

        assert result.answer == "Berlin"

    @pytest.mark.asyncio
    async def test_structured_injects_schema_into_system_prompt(self) -> None:
        gw = LLMGateway()
        mock_resp = _make_mock_response('{"answer": "x", "confidence": 0.5}')

        with patch("adaptive_compiler.adapters.llm.litellm.acompletion", new=AsyncMock(return_value=mock_resp)) as mock_call:
            await gw.complete_structured(
                [{"role": "system", "content": "You are helpful."},
                 {"role": "user", "content": "?"}],
                _TestSchema,
            )
            messages_sent = mock_call.call_args.kwargs["messages"]
            system_content = messages_sent[0]["content"]
            assert "JSON schema" in system_content
            assert "You are helpful." in system_content


# ---------------------------------------------------------------------------
# Tests: LLMGateway.build_messages
# ---------------------------------------------------------------------------

class TestBuildMessages:
    def test_builds_two_message_list(self) -> None:
        gw = LLMGateway()
        msgs = gw.build_messages("You are an assistant.", "What is 2+2?")
        assert len(msgs) == 2
        assert msgs[0]["role"] == "system"
        assert msgs[1]["role"] == "user"
        assert msgs[1]["content"] == "What is 2+2?"


class TestOllamaContextAllocation:
    def test_compute_node_num_ctx_buckets(self) -> None:
        from adaptive_compiler.adapters.llm import compute_node_num_ctx
        from adaptive_compiler.domain.enums import NodeType

        assert compute_node_num_ctx(NodeType.PROFILE) == 2048
        assert compute_node_num_ctx(NodeType.QUERY_REWRITE) == 2048
        assert compute_node_num_ctx(NodeType.VERIFY) == 2048
        assert compute_node_num_ctx(NodeType.SOLVE, has_evidence=False) == 4096
        assert compute_node_num_ctx(NodeType.SOLVE, has_evidence=True, evidence_chars=15000) == 8192
        assert compute_node_num_ctx(NodeType.SYNTHESIZE, has_evidence=True, evidence_chars=60000) == 16384

    @pytest.mark.asyncio
    async def test_ollama_passes_num_ctx_and_keep_alive(self) -> None:
        cfg = LLMConfig(model="ollama/rnj-1-16k:latest", num_ctx=2048, keep_alive="10m")
        gw = LLMGateway(cfg)
        mock_resp = _make_mock_response("ok")

        with patch("adaptive_compiler.adapters.llm.litellm.acompletion", new=AsyncMock(return_value=mock_resp)) as mock_call:
            await gw.complete([{"role": "user", "content": "hi"}])
            call_kwargs = mock_call.call_args.kwargs
            assert call_kwargs["num_ctx"] == 2048
            assert call_kwargs["keep_alive"] == "10m"

    @pytest.mark.asyncio
    async def test_non_ollama_omits_num_ctx_and_keep_alive(self) -> None:
        cfg = LLMConfig(model="openai/gpt-4o", num_ctx=2048, keep_alive="10m")
        gw = LLMGateway(cfg)
        mock_resp = _make_mock_response("ok", model="openai/gpt-4o")

        with patch("adaptive_compiler.adapters.llm.litellm.acompletion", new=AsyncMock(return_value=mock_resp)) as mock_call:
            await gw.complete([{"role": "user", "content": "hi"}])
            call_kwargs = mock_call.call_args.kwargs
            assert "num_ctx" not in call_kwargs
            assert "keep_alive" not in call_kwargs
