"""Unit tests for Phase 10: FastAPI REST Service, CLI & Tracing Telemetry."""

from __future__ import annotations

import argparse
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from httpx import AsyncClient

from adaptive_compiler.adapters.llm import LLMGateway, LLMResponse
from adaptive_compiler.api.routes import (
    BenchmarkRequest,
    BudgetOverride,
    DocumentIngestRequest,
    TaskRequest,
)
from adaptive_compiler.api.server import AppSettings, create_app
from adaptive_compiler.cli.main import _build_parser
from adaptive_compiler.telemetry import (
    async_trace_phase,
    configure_telemetry,
    get_tracer,
    record_exception,
    record_node_result,
    trace_phase,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mock_llm(content: str = "Test answer.") -> LLMGateway:
    llm = MagicMock(spec=LLMGateway)
    llm.complete = AsyncMock(
        return_value=LLMResponse(
            content=content,
            model="mock",
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
        )
    )
    return llm


def _test_app() -> TestClient:
    settings = AppSettings(model_name="ollama/test", max_tokens=256, timeout_seconds=10.0)
    app = create_app(settings=settings)
    return TestClient(app, raise_server_exceptions=False)


# ---------------------------------------------------------------------------
# 1. AppSettings Tests
# ---------------------------------------------------------------------------


class TestAppSettings:
    def test_defaults(self) -> None:
        s = AppSettings()
        assert s.model_name == "ollama/llama3.1:8b"
        assert s.max_tokens == 2048
        assert s.timeout_seconds == 60.0
        assert s.api_base is None
        assert s.telemetry_endpoint is None

    def test_custom_values(self) -> None:
        s = AppSettings(model_name="openai/gpt-4o", max_tokens=512)
        assert s.model_name == "openai/gpt-4o"
        assert s.max_tokens == 512


# ---------------------------------------------------------------------------
# 2. Request / Response Model Validation Tests
# ---------------------------------------------------------------------------


class TestRequestModels:
    def test_task_request_valid(self) -> None:
        r = TaskRequest(query="What is 2+2?")
        assert r.query == "What is 2+2?"
        assert r.constraints is None
        assert r.budget is None

    def test_task_request_with_budget(self) -> None:
        r = TaskRequest(query="Test", budget=BudgetOverride(max_tokens=512))
        assert r.budget is not None
        assert r.budget.max_tokens == 512

    def test_task_request_empty_query_fails(self) -> None:
        with pytest.raises(Exception):
            TaskRequest(query="")

    def test_document_ingest_request_valid(self) -> None:
        r = DocumentIngestRequest(title="Doc 1", content="Some content here.", format="markdown")
        assert r.format == "markdown"

    def test_document_ingest_invalid_format(self) -> None:
        with pytest.raises(Exception):
            DocumentIngestRequest(title="Doc", content="Content", format="docx")

    def test_benchmark_request_defaults(self) -> None:
        r = BenchmarkRequest()
        assert r.baselines is None
        assert r.category is None

    def test_benchmark_request_with_category(self) -> None:
        r = BenchmarkRequest(category="factual")
        assert r.category == "factual"

    def test_budget_override_defaults(self) -> None:
        b = BudgetOverride()
        assert b.max_tokens == 2048
        assert b.max_llm_calls == 10


# ---------------------------------------------------------------------------
# 3. FastAPI Endpoint Tests (using TestClient / sync)
# ---------------------------------------------------------------------------


class TestHealthEndpoint:
    def test_health_returns_200(self) -> None:
        client = _test_app()
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_response_body(self) -> None:
        client = _test_app()
        resp = client.get("/health")
        data = resp.json()
        assert data["status"] == "ok"
        assert "version" in data
        assert "model" in data


class TestTaskEndpointValidation:
    def test_submit_task_missing_query_returns_422(self) -> None:
        client = _test_app()
        resp = client.post("/tasks", json={})
        assert resp.status_code == 422

    def test_get_unknown_task_returns_404(self) -> None:
        client = _test_app()
        resp = client.get("/tasks/nonexistent-id-1234")
        assert resp.status_code == 404

    def test_get_trace_unknown_task_returns_404(self) -> None:
        client = _test_app()
        resp = client.get("/tasks/nonexistent-id-9999/trace")
        assert resp.status_code == 404


class TestDocumentEndpoints:
    def test_ingest_document_returns_201(self) -> None:
        client = _test_app()
        resp = client.post(
            "/documents",
            json={"title": "Test Doc", "content": "Some content text here.", "format": "txt"},
        )
        assert resp.status_code == 201
        data = resp.json()
        assert "document_id" in data
        assert data["status"] == "ingested"
        assert data["chunk_count"] >= 1

    def test_ingest_document_invalid_format_422(self) -> None:
        client = _test_app()
        resp = client.post(
            "/documents",
            json={"title": "Test", "content": "Content", "format": "docx"},
        )
        assert resp.status_code == 422

    def test_delete_document_returns_204(self) -> None:
        client = _test_app()
        resp = client.delete("/documents/some-doc-id")
        assert resp.status_code == 204


# ---------------------------------------------------------------------------
# 4. CLI Argument Parsing Tests
# ---------------------------------------------------------------------------


class TestCLIParser:
    def test_run_command_parses_query(self) -> None:
        parser = _build_parser()
        args = parser.parse_args(["run", "--query", "What is AI?"])
        assert args.command == "run"
        assert args.query == "What is AI?"

    def test_run_command_default_model(self) -> None:
        parser = _build_parser()
        args = parser.parse_args(["run", "--query", "Test"])
        assert args.model == "ollama/llama3.1:8b"

    def test_run_command_custom_model(self) -> None:
        parser = _build_parser()
        args = parser.parse_args(["run", "--query", "Test", "--model", "openai/gpt-4o"])
        assert args.model == "openai/gpt-4o"

    def test_run_no_retrieval_flag(self) -> None:
        parser = _build_parser()
        args = parser.parse_args(["run", "--query", "Test", "--no-retrieval"])
        assert args.no_retrieval is True

    def test_benchmark_command_parses(self) -> None:
        parser = _build_parser()
        args = parser.parse_args(["benchmark"])
        assert args.command == "benchmark"
        assert args.baselines is None
        assert args.category is None

    def test_benchmark_with_category(self) -> None:
        parser = _build_parser()
        args = parser.parse_args(["benchmark", "--category", "factual"])
        assert args.category == "factual"

    def test_benchmark_with_baselines(self) -> None:
        parser = _build_parser()
        args = parser.parse_args(["benchmark", "--baselines", "no_retrieval", "full_orion"])
        assert args.baselines == ["no_retrieval", "full_orion"]

    def test_ingest_command_parses(self) -> None:
        parser = _build_parser()
        args = parser.parse_args(["ingest", "/path/to/file.md"])
        assert args.command == "ingest"
        assert args.file == "/path/to/file.md"

    def test_health_command_parses(self) -> None:
        parser = _build_parser()
        args = parser.parse_args(["health"])
        assert args.command == "health"

    def test_missing_command_raises(self) -> None:
        parser = _build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args([])

    def test_run_missing_query_raises(self) -> None:
        parser = _build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["run"])


# ---------------------------------------------------------------------------
# 5. Telemetry Tests
# ---------------------------------------------------------------------------


class TestTelemetry:
    def test_configure_telemetry_no_error(self) -> None:
        configure_telemetry(service_name="test-orion")

    def test_get_tracer_returns_tracer(self) -> None:
        configure_telemetry()
        tracer = get_tracer()
        assert tracer is not None

    def test_trace_phase_context_manager(self) -> None:
        configure_telemetry()
        with trace_phase("test.phase", task_id="t-001") as span:
            assert span is not None

    def test_trace_phase_with_attributes(self) -> None:
        configure_telemetry()
        with trace_phase("test.phase", attributes={"key": "value"}) as span:
            assert span is not None

    @pytest.mark.asyncio
    async def test_async_trace_phase_context_manager(self) -> None:
        configure_telemetry()
        async with async_trace_phase("test.async.phase", task_id="t-002") as span:
            assert span is not None

    def test_record_node_result_no_error(self) -> None:
        configure_telemetry()
        with trace_phase("test.record") as span:
            record_node_result(span, prompt_tokens=10, completion_tokens=5, node_type="SOLVE")

    def test_record_exception_no_error(self) -> None:
        configure_telemetry()
        with trace_phase("test.exception") as span:
            record_exception(span, ValueError("test error"))

    def test_trace_phase_propagates_exception(self) -> None:
        configure_telemetry()
        with pytest.raises(RuntimeError):
            with trace_phase("test.error.phase"):
                raise RuntimeError("propagated")


class TestDirectInlineFastPathAPI:
    def test_trivial_arithmetic_completes_inline_under_500ms(self) -> None:
        import time
        from unittest.mock import AsyncMock, MagicMock, patch
        from fastapi.testclient import TestClient
        from adaptive_compiler.api.server import AppSettings, create_app

        app = create_app(AppSettings(model_name="ollama/rnj-1-16k:latest"))
        with TestClient(app) as client:
            mock_gw = MagicMock()
            mock_gw.complete = AsyncMock()
            mock_gw.complete_structured = AsyncMock()
            with patch("adaptive_compiler.api.routes.get_gateway", return_value=mock_gw):
                t0 = time.monotonic()
                resp = client.post("/tasks", json={"query": "2+2"})
                elapsed_ms = (time.monotonic() - t0) * 1000.0

                assert resp.status_code == 202
                data = resp.json()
                assert data["status"] == "completed"
                assert data["dag_node_count"] == 1
                assert data["profile"]["metadata"]["route"] == "DIRECT"
                assert data["profile"]["metadata"]["retrieval_strategy"] == "NO_RETRIEVAL"
                assert elapsed_ms < 500.0

                tid = data["task_id"]
                res = client.get(f"/tasks/{tid}")
                assert res.status_code == 200
                assert res.json()["final_answer"] == "4"

                trace = client.get(f"/tasks/{tid}/trace")
                assert trace.status_code == 200
                tr_data = trace.json()
                assert tr_data["success"] is True
                assert tr_data["total_llm_calls"] == 0
                assert [n["node_type"] for n in tr_data["nodes"]] == ["solve"]

    def test_attached_sources_route_to_adaptive_rag(self) -> None:
        from unittest.mock import AsyncMock, MagicMock, patch
        from fastapi.testclient import TestClient
        from adaptive_compiler.api.server import AppSettings, create_app

        app = create_app(AppSettings(model_name="ollama/rnj-1-16k:latest"))
        with TestClient(app) as client:
            mock_gw = MagicMock()
            mock_gw.complete = AsyncMock()
            mock_gw.complete_structured = AsyncMock()
            with patch("adaptive_compiler.api.routes.get_gateway", return_value=mock_gw):
                resp = client.post("/tasks", json={"query": "2+2", "sources": ["notes.pdf"]})
                assert resp.status_code == 202
                data = resp.json()
                assert data["dag_node_count"] > 1
                assert data["profile"]["retrieval_need"] == "mandatory"


    def test_word_math_routes_to_two_node_reasoning_fast_inline(self) -> None:
        from unittest.mock import AsyncMock, MagicMock, patch
        from fastapi.testclient import TestClient
        from adaptive_compiler.api.server import AppSettings, create_app

        app = create_app(AppSettings(model_name="ollama/rnj-1-16k:latest"))
        with TestClient(app) as client:
            mock_gw = MagicMock()
            mock_gw.complete = AsyncMock(
                return_value=MagicMock(
                    content="Let ball = x, bat = x + 100. 2*x + 100 = 110, so 105 + 5 = 110. The ball costs ₹5.",
                    prompt_tokens=90,
                    completion_tokens=45,
                    model="ollama/rnj-1-16k:latest",
                    total_tokens=135,
                )
            )
            mock_gw.complete_structured = AsyncMock()
            with patch("adaptive_compiler.api.routes.get_gateway", return_value=mock_gw):
                q = (
                    "A bat and a ball cost ₹110 in total. The bat costs ₹100 more than the ball. "
                    "How much does the ball cost? Verify your math before answering."
                )
                resp = client.post("/tasks", json={"query": q})
                assert resp.status_code == 202
                data = resp.json()
                assert data["status"] == "completed"
                assert data["dag_node_count"] == 2
                assert data["profile"]["metadata"]["route"] == "REASONING_FAST"
                assert data["profile"]["metadata"]["retrieval_strategy"] == "NO_RETRIEVAL"

                tid = data["task_id"]
                res = client.get(f"/tasks/{tid}")
                assert res.status_code == 200
                assert "₹5" in res.json()["final_answer"]

                trace = client.get(f"/tasks/{tid}/trace").json()
                assert trace["success"] is True
                assert trace["total_tokens"] < 300
                assert [n["node_type"] for n in trace["nodes"]] == ["solve", "verify"]
                mock_gw.complete.assert_awaited_once()
