"""Unit tests for ORION CLI, Runtime Pipeline & Tracing Telemetry."""

from __future__ import annotations

import asyncio
import json
import time
from io import StringIO
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from rich.console import Console
from rich.markdown import Markdown
from typer.testing import CliRunner

from adaptive_compiler.adapters.llm import LLMResponse
from adaptive_compiler.application.config import OrionConfig
from adaptive_compiler.application.run_logger import RunLogEntry
from adaptive_compiler.application.runtime import OrionRuntime, TaskExecutionResult
from adaptive_compiler.cli.main import app as cli_app
from adaptive_compiler.cli.renderers import (
    format_tokens_summary,
    render_logs,
    render_result,
    render_trace_nodes,
)
from adaptive_compiler.cli.session import run_interactive_session
from adaptive_compiler.domain.enums import (
    NodeStatus,
    NodeType,
    RetrievalNeed,
    TaskType,
)
from adaptive_compiler.domain.models import (
    Budget,
    ExecutionGraphModel,
    ExecutionNode,
    ExecutionTrace,
    NodeRecord,
    TaskProfile,
)
from adaptive_compiler.rag.memory_store import get_document_store
from adaptive_compiler.telemetry import (
    async_trace_phase,
    configure_telemetry,
    get_tracer,
    record_exception,
    record_node_result,
    trace_phase,
)

# ---------------------------------------------------------------------------
# 1. CLI Argument Parsing & Execution Tests
# ---------------------------------------------------------------------------


class TestCLIParser:
    def test_help_lists_core_commands_without_serve(self) -> None:
        runner = CliRunner()
        res = runner.invoke(cli_app, ["--help"])
        assert res.exit_code == 0
        for cmd in (
            "init",
            "status",
            "models",
            "run",
            "ingest",
            "config",
            "logs",
            "benchmark",
            "health",
        ):
            assert cmd in res.output
        assert "serve" not in res.output

    def test_run_help_shows_flags(self) -> None:
        runner = CliRunner()
        res = runner.invoke(cli_app, ["run", "--help"])
        assert res.exit_code == 0
        for flag in (
            "--query",
            "--model",
            "--no-retrieval",
            "--trace",
            "--stream",
            "--json",
        ):
            assert flag in res.output

    def test_run_missing_query_exits_nonzero(self) -> None:
        runner = CliRunner()
        res = runner.invoke(cli_app, ["run"])
        assert res.exit_code != 0

    def test_init_and_config_persist_in_orion_home(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ORION_HOME", str(tmp_path))
        runner = CliRunner()

        init_res = runner.invoke(
            cli_app, ["init", "--yes", "--model", "ollama/qwen2.5:7b"]
        )
        assert init_res.exit_code == 0
        assert (tmp_path / "config.json").is_file()

        get_res = runner.invoke(cli_app, ["config", "get", "model_name"])
        assert get_res.exit_code == 0
        assert "ollama/qwen2.5:7b" in get_res.output

        set_res = runner.invoke(cli_app, ["config", "set", "timeout_seconds", "120"])
        assert set_res.exit_code == 0
        get_t = runner.invoke(cli_app, ["config", "get", "timeout_seconds"])
        assert "120.0" in get_t.output

    def test_status_and_models_json(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ORION_HOME", str(tmp_path))
        runner = CliRunner()

        st_res = runner.invoke(cli_app, ["status", "--json"])
        assert st_res.exit_code == 0
        assert '"status": "ok"' in st_res.output

        m_res = runner.invoke(cli_app, ["models", "--json"])
        assert m_res.exit_code == 0
        assert '"active_model"' in m_res.output

    def test_run_trivial_math_cli_and_logs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ORION_HOME", str(tmp_path))
        runner = CliRunner()

        res = runner.invoke(cli_app, ["run", "--query", "2+2", "--json"])
        assert res.exit_code == 0
        assert '"final_answer": "4"' in res.output
        assert '"status": "completed"' in res.output

        logs_res = runner.invoke(cli_app, ["logs", "--json"])
        assert logs_res.exit_code == 0
        assert '"route": "DIRECT"' in logs_res.output

    def test_cli_ingest_and_grounded_rag_execution(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ORION_HOME", str(tmp_path))
        spec = tmp_path / "spec.md"
        spec.write_text(
            "# Section 9: Auth\nUses Ed25519 tokens.\n\n"
            "# Section 15: Storage\nUses pgvector HNSW.",
            encoding="utf-8",
        )

        runner = CliRunner()
        ing = runner.invoke(cli_app, ["ingest", str(spec)])
        assert ing.exit_code == 0
        assert "2 chunks" in ing.output

        docs = runner.invoke(cli_app, ["docs", "list"])
        assert docs.exit_code == 0
        assert "spec.md" in docs.output

        mock_gw = MagicMock()
        mock_gw.complete = AsyncMock(
            return_value=MagicMock(
                content=(
                    "Section 9 uses Ed25519 tokens [Doc1] and "
                    "Section 15 uses pgvector HNSW [Doc2]."
                ),
                prompt_tokens=80,
                completion_tokens=30,
                model="ollama/rnj-1-16k:latest",
                total_tokens=110,
            )
        )
        mock_gw.complete_structured = AsyncMock()
        with patch("adaptive_compiler.application.runtime.LLMGateway", return_value=mock_gw):
            run_res = runner.invoke(
                cli_app, ["run", "Compare Section 9 and Section 15", "--trace"]
            )
            assert run_res.exit_code == 0
            assert "Ed25519" in run_res.output
            assert "Execution Trace" in run_res.output

    def test_interactive_session_multiturn_and_slash_commands(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ORION_HOME", str(tmp_path))
        runtime = OrionRuntime(config=OrionConfig(), home_dir=tmp_path)
        inputs = iter(["2+2", "/trace", "/history", "/exit"])
        out = StringIO()
        con = Console(file=out, force_terminal=False)
        monkeypatch.setattr(con, "input", lambda _prompt="": next(inputs))

        rc = asyncio.run(run_interactive_session(runtime, con))
        assert rc == 0
        rendered = out.getvalue()
        assert "ORION" in rendered
        assert "4" in rendered
        assert "Execution Trace" in rendered
        sessions = runtime.session_store.list_sessions()
        assert len(sessions) == 1
        assert len(sessions[0].turns) == 2

    def test_cli_invokes_shared_runtime_execution(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ORION_HOME", str(tmp_path))
        get_document_store().clear()

        mock_gw = MagicMock()
        mock_gw.complete = AsyncMock()
        mock_gw.complete_structured = AsyncMock()

        runtime = OrionRuntime(
            config=OrionConfig(), home_dir=tmp_path, gateway=mock_gw
        )
        direct_res = asyncio.run(
            runtime.execute_task("Compare Section 9 and Section 15")
        )

        runner = CliRunner()
        with patch("adaptive_compiler.application.runtime.LLMGateway", return_value=mock_gw):
            cli_out = runner.invoke(
                cli_app, ["run", "Compare Section 9 and Section 15", "--json"]
            )
        assert cli_out.exit_code == 0
        cli_payload = json.loads(cli_out.output)
        assert direct_res.final_answer == cli_payload["final_answer"]
        assert direct_res.dag_node_count == cli_payload["dag_node_count"] == 4


# ---------------------------------------------------------------------------
# 2. Telemetry Tests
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
            record_node_result(
                span, prompt_tokens=10, completion_tokens=5, node_type="SOLVE"
            )

    def test_record_exception_no_error(self) -> None:
        configure_telemetry()
        with trace_phase("test.exception") as span:
            record_exception(span, ValueError("test error"))

    def test_trace_phase_propagates_exception(self) -> None:
        configure_telemetry()
        with pytest.raises(RuntimeError), trace_phase("test.error.phase"):
                raise RuntimeError("propagated")


# ---------------------------------------------------------------------------
# 3. Direct & Reasoning-Fast Runtime Execution Tests
# ---------------------------------------------------------------------------


class TestDirectInlineFastPath:
    def test_trivial_arithmetic_completes_inline_under_500ms(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ORION_HOME", str(tmp_path))
        mock_gw = MagicMock()
        mock_gw.complete = AsyncMock()
        mock_gw.complete_structured = AsyncMock()

        runtime = OrionRuntime(
            config=OrionConfig(model_name="ollama/rnj-1-16k:latest"),
            home_dir=tmp_path,
            gateway=mock_gw,
        )
        t0 = time.monotonic()
        res = asyncio.run(runtime.execute_task("2+2"))
        elapsed_ms = (time.monotonic() - t0) * 1000.0

        assert res.status == "completed"
        assert res.dag_node_count == 1
        assert res.profile.metadata["route"] == "DIRECT"
        assert res.profile.metadata["retrieval_strategy"] == "NO_RETRIEVAL"
        assert elapsed_ms < 500.0
        assert res.final_answer == "4"
        assert res.trace is not None
        assert res.trace.success is True
        assert res.trace.total_llm_calls == 0
        assert [nr.node_type.value for nr in res.trace.node_records] == ["solve"]

    def test_attached_sources_route_to_adaptive_rag(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ORION_HOME", str(tmp_path))
        mock_gw = MagicMock()
        mock_gw.complete = AsyncMock()
        mock_gw.complete_structured = AsyncMock()

        runtime = OrionRuntime(
            config=OrionConfig(model_name="ollama/rnj-1-16k:latest"),
            home_dir=tmp_path,
            gateway=mock_gw,
        )
        profile, dag, _ = asyncio.run(
            runtime.prepare_task("2+2", sources=["notes.pdf"])
        )
        assert len(dag.nodes) > 1
        assert profile.retrieval_need == RetrievalNeed.MANDATORY

    def test_word_math_routes_to_two_node_reasoning_fast_inline(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ORION_HOME", str(tmp_path))
        mock_gw = MagicMock()
        mock_gw.complete = AsyncMock(
            return_value=MagicMock(
                content=(
                    "Let ball = x, bat = x + 100. 2*x + 100 = 110, "
                    "so 105 + 5 = 110. The ball costs ₹5."
                ),
                prompt_tokens=90,
                completion_tokens=45,
                model="ollama/rnj-1-16k:latest",
                total_tokens=135,
            )
        )
        mock_gw.complete_structured = AsyncMock()

        runtime = OrionRuntime(
            config=OrionConfig(model_name="ollama/rnj-1-16k:latest"),
            home_dir=tmp_path,
            gateway=mock_gw,
        )
        q = (
            "A bat and a ball cost ₹110 in total. The bat costs ₹100 more than the ball. "
            "How much does the ball cost? Verify your math before answering."
        )
        res = asyncio.run(runtime.execute_task(q))

        assert res.status == "completed"
        assert res.dag_node_count == 2
        assert res.profile.metadata["route"] == "REASONING_FAST"
        assert res.profile.metadata["retrieval_strategy"] == "NO_RETRIEVAL"
        assert "₹5" in res.final_answer
        assert res.trace is not None
        assert res.trace.success is True
        assert res.trace.total_prompt_tokens == 90
        assert res.trace.total_completion_tokens == 45
        assert res.trace.total_tokens == 135
        assert res.trace.total_tokens < 300
        assert [nr.node_type.value for nr in res.trace.node_records] == [
            "solve",
            "verify",
        ]
        mock_gw.complete.assert_awaited_once()


# ---------------------------------------------------------------------------
# 4. Grounded RAG Pipeline Execution Tests
# ---------------------------------------------------------------------------


class TestGroundedRAGPipeline:
    def test_empty_missing_document_refuses_without_hallucination(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ORION_HOME", str(tmp_path))
        get_document_store().clear()
        mock_gw = MagicMock()
        mock_gw.complete = AsyncMock()
        mock_gw.complete_structured = AsyncMock()

        runtime = OrionRuntime(
            config=OrionConfig(model_name="ollama/rnj-1-16k:latest"),
            home_dir=tmp_path,
            gateway=mock_gw,
        )
        t0 = time.monotonic()
        res = asyncio.run(runtime.execute_task("Compare Section 9 and Section 15"))
        elapsed = time.monotonic() - t0

        assert res.dag_node_count == 4
        assert elapsed < 5.0
        assert res.status == "completed"
        assert "Section 9, Section 15" in res.final_answer
        assert "couldn't find information" in res.final_answer
        mock_gw.complete.assert_not_awaited()
        assert res.trace is not None
        assert [nr.node_type.value for nr in res.trace.node_records] == [
            "query_rewrite",
            "retrieve",
            "verify",
            "synthesize",
        ]

    def test_grounded_document_section_comparison_retrieves_and_logs_chunks(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ORION_HOME", str(tmp_path))
        get_document_store().clear()
        mock_gw = MagicMock()
        mock_gw.complete = AsyncMock(
            return_value=MagicMock(
                content=(
                    "Section 9 uses gRPC over HTTP/2 with mTLS [Doc1], whereas "
                    "Section 15 uses PostgreSQL 16 with pgvector HNSW indexes [Doc2]."
                ),
                prompt_tokens=110,
                completion_tokens=40,
                model="ollama/rnj-1-16k:latest",
                total_tokens=150,
            )
        )
        mock_gw.complete_structured = AsyncMock()

        runtime = OrionRuntime(
            config=OrionConfig(model_name="ollama/rnj-1-16k:latest"),
            home_dir=tmp_path,
            gateway=mock_gw,
        )
        doc_info = runtime.ingest_inline(
            title="System Spec v2",
            content=(
                "Section 9: Transport Layer\n"
                "Uses gRPC over HTTP/2 with mTLS.\n\n"
                "Section 15: Vector Storage\n"
                "Uses PostgreSQL 16 with pgvector HNSW indexes."
            ),
            doc_format="markdown",
        )
        doc_id = doc_info["document_id"]
        assert doc_info["chunk_count"] == 2

        res = asyncio.run(runtime.execute_task("Compare Section 9 and Section 15"))
        assert "gRPC over HTTP/2" in res.final_answer
        assert "pgvector" in res.final_answer
        assert len(res.citations) == 2

        assert res.trace is not None
        assert res.trace.success is True
        assert res.trace.total_prompt_tokens == 110
        assert res.trace.total_completion_tokens == 40
        assert res.trace.total_tokens == 150
        retrieve_node = next(
            nr for nr in res.trace.node_records if nr.node_type.value == "retrieve"
        )
        logged_chunks = retrieve_node.details.get("chunks", [])
        assert len(logged_chunks) == 2
        assert all("chunk_id" in c and "score" in c for c in logged_chunks)

        assert runtime.delete_document(doc_id) is True
        assert not runtime.document_store.has_documents()


# ---------------------------------------------------------------------------
# 5. Observability, Split Token & Rich Rendering Tests
# ---------------------------------------------------------------------------


class TestObservabilityAndRichRendering:
    def test_render_result_and_trace_split_and_fallback_tokens(self) -> None:
        assert (
            format_tokens_summary(120, 45, 165)
            == "165 tokens (120 prompt, 45 completion)"
        )
        assert format_tokens_summary(0, 0, 2409) == "2409 tokens"

        budget = Budget(
            max_tokens=1000,
            max_llm_calls=3,
            max_retrieval_rounds=1,
            timeout_seconds=30.0,
        )
        profile = TaskProfile(
            raw_task="Compare A vs B",
            task_type=TaskType.REASONING,
            complexity_score=0.5,
            uncertainty_score=0.3,
            retrieval_need=RetrievalNeed.MANDATORY,
            budget_allocation=budget,
            metadata={"route": "RAG_FAST", "retrieval_strategy": "MANDATORY"},
        )
        node = ExecutionNode(
            node_id="s1", node_type=NodeType.SYNTHESIZE, budget=budget
        )
        graph = ExecutionGraphModel(nodes={"s1": node})

        all_seven_injected = [
            {
                "doc_ref": f"Doc{i}",
                "section": f"Section {i}",
                "chunk_id": f"cid{i}",
                "score": 8.0 - i,
            }
            for i in range(1, 8)
        ]
        pruned = [
            {
                "section": "CLI Commands",
                "chunk_id": "28c32afaca87",
                "score": 1.208,
                "reason": "below_ratio",
            }
        ]
        trace_split = ExecutionTrace(
            task_id="task-split-1",
            profile=profile,
            graph_snapshot=graph,
            node_records=[
                NodeRecord(
                    node_id="r1",
                    node_type=NodeType.RETRIEVE,
                    status=NodeStatus.COMPLETED,
                    duration_seconds=0.01,
                    details={
                        "injected_chunks": all_seven_injected,
                        "pruned_chunks": pruned,
                    },
                ),
                NodeRecord(
                    node_id="s1",
                    node_type=NodeType.SYNTHESIZE,
                    status=NodeStatus.COMPLETED,
                    duration_seconds=1.25,
                    token_usage={"prompt": 120, "completion": 45, "total": 165},
                ),
            ],
            total_prompt_tokens=120,
            total_completion_tokens=45,
            total_tokens=165,
            total_llm_calls=1,
            total_duration_seconds=1.26,
            success=True,
        )
        res = TaskExecutionResult(
            task_id="task-split-1",
            status="completed",
            final_answer="Done.",
            citations=[],
            uncertainty_level="none",
            uncertainty_reasons=[],
            injection_warnings=[],
            profile=profile,
            dag_node_count=2,
            trace=trace_split,
        )
        out = StringIO()
        con = Console(file=out, force_terminal=False, width=180)
        render_result(con, res, show_trace=True)
        rendered = out.getvalue()
        assert "165 tokens (120 prompt, 45 completion)" in rendered
        assert "Prompt" in rendered and "Completion" in rendered and "Total" in rendered
        assert "[Doc7]" in rendered
        assert "Section 7" in rendered
        assert "CLI Commands(28c32afaca87)=1.208 [below_ratio]" in rendered

        out_fb = StringIO()
        con_fb = Console(file=out_fb, force_terminal=False, width=140)
        render_trace_nodes(
            con_fb,
            [
                {
                    "node_type": "synthesize",
                    "status": "completed",
                    "duration_seconds": 12.0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 2409,
                    "details": {},
                }
            ],
            total_prompt_tokens=0,
            total_completion_tokens=0,
            total_tokens=2409,
        )
        rendered_fb = out_fb.getvalue()
        assert "2409" in rendered_fb
        assert "Totals: 2409 tokens" in rendered_fb

    def test_render_logs_and_rich_comparison_table(self) -> None:
        entries = [
            RunLogEntry(
                task_id="111122223333",
                query="Compare verification vs selective replanning",
                model="ollama/rnj-1-16k:latest",
                status="completed",
                route="RAG_FAST",
                dag_node_count=4,
                total_prompt_tokens=410,
                total_completion_tokens=95,
                total_tokens=505,
                total_llm_calls=1,
                total_duration_seconds=8.5,
            ),
            RunLogEntry(
                task_id="3f2f62d80000",
                query="Legacy unsplit run",
                model="ollama/rnj-1-16k:latest",
                status="completed",
                route="RAG_FAST",
                dag_node_count=4,
                total_tokens=2409,
                total_llm_calls=1,
                total_duration_seconds=54.52,
            ),
        ]
        out = StringIO()
        con = Console(file=out, force_terminal=False, width=160)
        render_logs(con, entries)
        text = out.getvalue()
        assert "410" in text and "95" in text and "505" in text
        assert "2409" in text

        table_md = (
            "| Aspect | Verification | Selective Replanning | Citation |\n"
            "|---|---|---|---|\n"
            "| Target | Generated outputs via AST checks | Failed node and downstream dependents | [Doc1], [Doc2] |"
        )
        out_md = StringIO()
        con_md = Console(file=out_md, force_terminal=False, width=120)
        con_md.print(Markdown(table_md))
        rendered_md = out_md.getvalue()
        assert "[Doc1], [Doc2]" in rendered_md
        assert "Verification" in rendered_md
        assert "Selective Replanning" in rendered_md
        assert "─" in rendered_md or "|" in rendered_md

    def test_rag_fast_end_to_end_readme_pruning_and_split_tokens(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ORION_HOME", str(tmp_path))
        get_document_store().clear()

        mock_gw = MagicMock()
        mock_gw.complete = AsyncMock(
            return_value=LLMResponse(
                content=(
                    "| Aspect | Verification | Selective Replanning | Citation |\n"
                    "|---|---|---|---|\n"
                    "| Trigger / Scope | Generated outputs via AST and citation checks | "
                    "Failed node and downstream dependents | [Doc1], [Doc2] |\n\n"
                    "Grounded in Docs 1 & 2."
                ),
                model="test-model",
                prompt_tokens=210,
                completion_tokens=85,
                total_tokens=295,
            )
        )
        mock_gw.complete_structured = AsyncMock()

        runtime = OrionRuntime(
            config=OrionConfig(), home_dir=tmp_path, gateway=mock_gw
        )
        readme_sample = Path("README.md").read_text(encoding="utf-8")
        runtime.ingest_inline("README.md", readme_sample, doc_format="markdown")

        result = asyncio.run(
            runtime.execute_task(
                "Compare how ORION handles verification vs. selective replanning according to the ingested document."
            )
        )

        assert result.status == "completed"
        assert result.trace is not None
        assert result.trace.total_llm_calls == 1
        assert result.trace.total_prompt_tokens == 210
        assert result.trace.total_completion_tokens == 85
        assert result.trace.total_tokens == 295

        retrieve_rec = next(
            nr for nr in result.trace.node_records if nr.node_type.value == "retrieve"
        )
        injected_sections = [
            c["section"] for c in retrieve_rec.details.get("injected_chunks", [])
        ]
        assert (
            "Ingest a specification document and query sections"
            not in injected_sections
        )
        assert "CLI Commands" not in injected_sections
        assert (
            retrieve_rec.details["retrieved_count"]
            > retrieve_rec.details["injected_count"]
        )

        logs = runtime.run_logger.list_runs(limit=5)
        assert len(logs) == 1
        assert logs[0].total_prompt_tokens == 210
        assert logs[0].total_completion_tokens == 85
        assert logs[0].total_tokens == 295
