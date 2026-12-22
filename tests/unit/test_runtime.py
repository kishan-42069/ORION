"""Unit tests for Phase 6: Async Execution Runtime."""
from __future__ import annotations

import asyncio
import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from adaptive_compiler.domain.enums import (
    NodeStatus,
    NodeType,
    RetrievalNeed,
    TaskType,
)
from adaptive_compiler.domain.models import (
    Budget,
    ExecutionNode,
    TaskProfile,
)
from adaptive_compiler.domain.rag_models import EvidenceChunk
from adaptive_compiler.runtime.context import ExecutionContext, ContextWriteError
from adaptive_compiler.runtime.engine import AsyncExecutionEngine, ExecutionError
from adaptive_compiler.runtime.executors import dispatch
from adaptive_compiler.runtime.executors.base import ExecutorServices, NodeResult
from adaptive_compiler.runtime.graph import DAG


# ---------------------------------------------------------------------------
# Shared Budget / helpers
# ---------------------------------------------------------------------------

BUDGET = Budget(
    max_tokens=2000,
    max_llm_calls=20,
    max_retrieval_rounds=5,
    timeout_seconds=30.0,
)

NODE_BUDGET = Budget(
    max_tokens=500,
    max_llm_calls=5,
    max_retrieval_rounds=2,
    timeout_seconds=10.0,
)

SLOW_NODE_BUDGET = Budget(
    max_tokens=500,
    max_llm_calls=5,
    max_retrieval_rounds=2,
    timeout_seconds=0.1,  # very short — for timeout tests
)


def _profile() -> TaskProfile:
    return TaskProfile(
        task_id=str(uuid.uuid4()),
        raw_task="test query",
        task_type=TaskType.DIRECT_QA,
        complexity_score=0.2,
        uncertainty_score=0.1,
        retrieval_need=RetrievalNeed.NONE,
        budget_allocation=NODE_BUDGET,
    )


def _node(
    node_id: str,
    node_type: NodeType = NodeType.SOLVE,
    deps: list[str] | None = None,
    budget: Budget | None = None,
) -> ExecutionNode:
    return ExecutionNode(
        node_id=node_id,
        node_type=node_type,
        dependencies=deps or [],
        budget=budget or NODE_BUDGET,
        config={},
    )


def _ctx(profile: TaskProfile | None = None) -> ExecutionContext:
    p = profile or _profile()
    return ExecutionContext(task_id=p.task_id, profile=p)


def _dag(*nodes: ExecutionNode) -> DAG:
    dag = DAG()
    for n in nodes:
        dag.add_node(n)
    return dag


def _services(**overrides: Any) -> ExecutorServices:
    svc = MagicMock(spec=ExecutorServices)
    for k, v in overrides.items():
        setattr(svc, k, v)
    return svc


def _engine(
    dag: DAG,
    ctx: ExecutionContext,
    svc: ExecutorServices | None = None,
    global_timeout: float = 10.0,
) -> AsyncExecutionEngine:
    return AsyncExecutionEngine(
        dag=dag,
        context=ctx,
        services=svc or _services(),
        global_timeout_seconds=global_timeout,
    )


# ---------------------------------------------------------------------------
# ExecutionContext tests
# ---------------------------------------------------------------------------

class TestExecutionContext:
    def test_add_output_once(self) -> None:
        ctx = _ctx()
        ctx.add_output("n1", {"answer": "hello"})
        assert ctx.get_output("n1") == {"answer": "hello"}

    def test_add_output_twice_raises(self) -> None:
        ctx = _ctx()
        ctx.add_output("n1", {"answer": "hello"})
        with pytest.raises(ContextWriteError):
            ctx.add_output("n1", {"answer": "world"})

    def test_accumulate_tokens(self) -> None:
        ctx = _ctx()
        ctx.add_tokens(prompt=100, completion=50)
        ctx.add_tokens(prompt=200, completion=100)
        assert ctx.token_ledger["total"] == 450

    def test_add_evidence_deduplicates_by_chunk_id(self) -> None:
        ctx = _ctx()
        chunk = EvidenceChunk(
            chunk_id="c1",
            document_id="d1",
            content="hello world",
            embedding=[0.1, 0.2],
        )
        ctx.add_evidence([chunk])
        ctx.add_evidence([chunk])  # duplicate — should not double-add
        assert len(ctx.evidence) == 1

    def test_add_evidence_multiple_unique(self) -> None:
        ctx = _ctx()
        chunks = [
            EvidenceChunk(
                chunk_id=f"c{i}",
                document_id="d1",
                content=f"chunk {i}",
                embedding=[float(i)],
            )
            for i in range(3)
        ]
        ctx.add_evidence(chunks)
        assert len(ctx.evidence) == 3

    def test_to_trace_fields(self) -> None:
        p = _profile()
        ctx = ExecutionContext(task_id=p.task_id, profile=p)
        dag = _dag(_node("n1"))
        trace = ctx.to_trace(
            graph_snapshot=dag.to_model(),
            success=True,
            total_duration_seconds=1.5,
        )
        assert trace.success is True
        assert trace.total_duration_seconds == pytest.approx(1.5)
        assert trace.task_id == p.task_id

    def test_get_output_missing_raises_key_error(self) -> None:
        ctx = _ctx()
        with pytest.raises(KeyError):
            ctx.get_output("nonexistent")

    def test_has_output(self) -> None:
        ctx = _ctx()
        assert not ctx.has_output("x")
        ctx.add_output("x", {})
        assert ctx.has_output("x")


# ---------------------------------------------------------------------------
# DAG.nodes property (added for engine compatibility)
# ---------------------------------------------------------------------------

class TestDAGNodesProperty:
    def test_nodes_returns_dict(self) -> None:
        dag = DAG()
        n = _node("a")
        dag.add_node(n)
        nodes = dag.nodes
        assert isinstance(nodes, dict)
        assert "a" in nodes

    def test_nodes_is_snapshot(self) -> None:
        dag = DAG()
        dag.add_node(_node("a"))
        snap = dag.nodes
        dag.add_node(_node("b"))
        assert "b" not in snap  # snapshot taken before add


# ---------------------------------------------------------------------------
# Engine — topology
# ---------------------------------------------------------------------------

class TestEngineTopology:
    @pytest.mark.asyncio
    async def test_sequential_dag_b_after_a(self) -> None:
        """Node B (depends on A) must execute after A completes."""
        order: list[str] = []

        async def fake_exec(
            node: ExecutionNode,
            ctx: ExecutionContext,
            svc: ExecutorServices,
        ) -> NodeResult:
            order.append(node.node_id)
            return NodeResult(output={"done": True})

        a = _node("A", deps=[])
        b = _node("B", deps=["A"])
        dag = _dag(a, b)
        p = _profile()
        ctx = ExecutionContext(task_id=p.task_id, profile=p)
        eng = _engine(dag, ctx)

        with patch("adaptive_compiler.runtime.engine.dispatch", side_effect=fake_exec):
            trace = await eng.run()

        assert order.index("A") < order.index("B")
        assert trace.success is True

    @pytest.mark.asyncio
    async def test_parallel_nodes_both_fire(self) -> None:
        """Two independent nodes should both execute."""
        executed: set[str] = set()

        async def fake_exec(
            node: ExecutionNode,
            ctx: ExecutionContext,
            svc: ExecutorServices,
        ) -> NodeResult:
            executed.add(node.node_id)
            return NodeResult(output={"done": True})

        a = _node("A", deps=[])
        b = _node("B", deps=[])
        dag = _dag(a, b)
        p = _profile()
        ctx = ExecutionContext(task_id=p.task_id, profile=p)
        eng = _engine(dag, ctx)

        with patch("adaptive_compiler.runtime.engine.dispatch", side_effect=fake_exec):
            trace = await eng.run()

        assert "A" in executed
        assert "B" in executed
        assert trace.success is True


# ---------------------------------------------------------------------------
# Engine — failure containment
# ---------------------------------------------------------------------------

class TestEngineFailureContainment:
    @pytest.mark.asyncio
    async def test_failed_node_skips_downstream(self) -> None:
        executed: set[str] = set()

        async def fake_exec(
            node: ExecutionNode,
            ctx: ExecutionContext,
            svc: ExecutorServices,
        ) -> NodeResult:
            if node.node_id == "A":
                raise RuntimeError("A failed deliberately")
            executed.add(node.node_id)
            return NodeResult(output={"done": True})

        a = _node("A", deps=[])
        b = _node("B", deps=["A"])
        dag = _dag(a, b)
        p = _profile()
        ctx = ExecutionContext(task_id=p.task_id, profile=p)
        eng = _engine(dag, ctx)

        with patch("adaptive_compiler.runtime.engine.dispatch", side_effect=fake_exec):
            trace = await eng.run()

        assert "B" not in executed
        assert trace.success is False

    @pytest.mark.asyncio
    async def test_failed_node_trace_success_false(self) -> None:
        async def fail_exec(
            node: ExecutionNode,
            ctx: ExecutionContext,
            svc: ExecutorServices,
        ) -> NodeResult:
            raise RuntimeError("boom")

        a = _node("A")
        dag = _dag(a)
        p = _profile()
        ctx = ExecutionContext(task_id=p.task_id, profile=p)
        eng = _engine(dag, ctx)

        with patch("adaptive_compiler.runtime.engine.dispatch", side_effect=fail_exec):
            trace = await eng.run()

        assert trace.success is False


# ---------------------------------------------------------------------------
# Engine — per-node timeout
# ---------------------------------------------------------------------------

class TestEngineNodeTimeout:
    @pytest.mark.asyncio
    async def test_slow_node_times_out(self) -> None:
        async def slow_exec(
            node: ExecutionNode,
            ctx: ExecutionContext,
            svc: ExecutorServices,
        ) -> NodeResult:
            await asyncio.sleep(5.0)  # longer than 0.1s budget
            ctx.add_output(node.node_id, {"done": True})
            return NodeResult(output={"done": True})

        a = _node("A", budget=SLOW_NODE_BUDGET)
        dag = _dag(a)
        p = _profile()
        ctx = ExecutionContext(task_id=p.task_id, profile=p)
        eng = _engine(dag, ctx, global_timeout=10.0)

        with patch("adaptive_compiler.runtime.engine.dispatch", side_effect=slow_exec):
            trace = await eng.run()

        assert trace.success is False


# ---------------------------------------------------------------------------
# Engine — global timeout
# ---------------------------------------------------------------------------

class TestEngineGlobalTimeout:
    @pytest.mark.asyncio
    async def test_global_timeout_raises_execution_error(self) -> None:
        async def very_slow(
            node: ExecutionNode,
            ctx: ExecutionContext,
            svc: ExecutorServices,
        ) -> NodeResult:
            await asyncio.sleep(10.0)
            ctx.add_output(node.node_id, {})
            return NodeResult(output={})

        a = _node("A")
        dag = _dag(a)
        p = _profile()
        ctx = ExecutionContext(task_id=p.task_id, profile=p)
        eng = _engine(dag, ctx, global_timeout=0.05)

        with patch("adaptive_compiler.runtime.engine.dispatch", side_effect=very_slow):
            with pytest.raises(ExecutionError, match="timeout"):
                await eng.run()


# ---------------------------------------------------------------------------
# Executor — dispatch registry
# ---------------------------------------------------------------------------

class TestDispatchRegistry:
    @pytest.mark.asyncio
    async def test_unknown_node_type_raises_value_error(self) -> None:
        node = _node("x", node_type=NodeType.SOLVE)
        ctx = _ctx()
        svc = _services()

        with patch("adaptive_compiler.runtime.executors._REGISTRY", {}):
            with pytest.raises(ValueError, match="No executor registered"):
                await dispatch(node, ctx, svc)


# ---------------------------------------------------------------------------
# Executor — verify
# ---------------------------------------------------------------------------

class TestExecuteVerify:
    @pytest.mark.asyncio
    async def test_verify_empty_answer_fails_checks(self) -> None:
        from adaptive_compiler.runtime.executors.verify import execute_verify
        from adaptive_compiler.verifier.deterministic import DeterministicResult
        from adaptive_compiler.verifier.service import VerificationResult

        node = _node("v1", node_type=NodeType.VERIFY, deps=["s1"])
        ctx = _ctx()
        ctx.add_output("s1", {"answer": ""})

        fake_result = VerificationResult(
            tier1=DeterministicResult(passed=False, issues=["Answer is empty."], checks_run=[]),
            tier2=None, tier3=None,
            overall_passed=False, failure_summary="Answer is empty.",
        )
        svc = _services()
        svc.gateway = AsyncMock()
        with patch(
            "adaptive_compiler.runtime.executors.verify.VerifierService.verify",
            new=AsyncMock(return_value=fake_result),
        ):
            result = await execute_verify(node, ctx, svc)
        assert result.output.get("passed") is False

    @pytest.mark.asyncio
    async def test_verify_valid_answer_passes_non_empty(self) -> None:
        from adaptive_compiler.runtime.executors.verify import execute_verify
        from adaptive_compiler.verifier.deterministic import DeterministicResult
        from adaptive_compiler.verifier.service import VerificationResult

        node = _node("v1", node_type=NodeType.VERIFY, deps=["s1"])
        ctx = _ctx()
        ctx.add_output("s1", {"answer": "The capital of France is Paris."})

        fake_result = VerificationResult(
            tier1=DeterministicResult(passed=True, issues=[], checks_run=[]),
            tier2=None, tier3=None,
            overall_passed=True, failure_summary="",
        )
        svc = _services()
        svc.gateway = AsyncMock()
        with patch(
            "adaptive_compiler.runtime.executors.verify.VerifierService.verify",
            new=AsyncMock(return_value=fake_result),
        ):
            result = await execute_verify(node, ctx, svc)
        assert result.output.get("passed") is True


# ---------------------------------------------------------------------------
# Executor — compare
# ---------------------------------------------------------------------------

class TestExecuteCompare:
    @pytest.mark.asyncio
    async def test_compare_single_candidate_passthrough(self) -> None:
        from adaptive_compiler.runtime.executors.compare import execute_compare

        node = _node("cmp1", node_type=NodeType.COMPARE, deps=["s1"])
        ctx = _ctx()
        ctx.add_output("s1", {"answer": "only answer"})

        result = await execute_compare(node, ctx, _services())
        # Single candidate → pass through without LLM call
        assert result.output.get("merged_answer") == "only answer"
        assert result.prompt_tokens == 0
        assert result.completion_tokens == 0


# ---------------------------------------------------------------------------
# Engine — full 4-node DAG integration
# ---------------------------------------------------------------------------

class TestEngineFullDAG:
    @pytest.mark.asyncio
    async def test_four_node_dag_all_complete(self) -> None:
        """PROFILE -> SOLVE -> VERIFY -> SYNTHESIZE all complete; trace.success=True."""
        profile_node = _node("profile", node_type=NodeType.PROFILE, deps=[])
        solve_node = _node("solve", node_type=NodeType.SOLVE, deps=["profile"])
        verify_node = _node("verify", node_type=NodeType.VERIFY, deps=["solve"])
        synth_node = _node("synth", node_type=NodeType.SYNTHESIZE, deps=["verify"])

        dag = _dag(profile_node, solve_node, verify_node, synth_node)
        p = _profile()
        ctx = ExecutionContext(task_id=p.task_id, profile=p)
        eng = _engine(dag, ctx, global_timeout=10.0)

        async def fake_exec(
            node: ExecutionNode,
            ctx_: ExecutionContext,
            svc: ExecutorServices,
        ) -> NodeResult:
            payload: dict[str, Any] = {"done": True, "node_id": node.node_id}
            if node.node_type == NodeType.SOLVE:
                payload["answer"] = "computed answer"
            if node.node_type == NodeType.VERIFY:
                payload["passed"] = True
            if node.node_type == NodeType.SYNTHESIZE:
                payload["final_answer"] = "final"
            if node.node_type == NodeType.PROFILE:
                payload["task_profile"] = p.model_dump()
            return NodeResult(output=payload, prompt_tokens=5, completion_tokens=5)

        with patch("adaptive_compiler.runtime.engine.dispatch", side_effect=fake_exec):
            trace = await eng.run()

        assert trace.success is True
        assert trace.total_duration_seconds >= 0
        assert trace.total_tokens == 40  # 4 nodes × (5+5)

    @pytest.mark.asyncio
    async def test_all_nodes_completed_status(self) -> None:
        """After a successful run, all nodes in the DAG should be COMPLETED."""
        a = _node("A", deps=[])
        b = _node("B", deps=["A"])
        dag = _dag(a, b)
        p = _profile()
        ctx = ExecutionContext(task_id=p.task_id, profile=p)
        eng = _engine(dag, ctx)

        async def fake_exec(
            node: ExecutionNode,
            ctx_: ExecutionContext,
            svc: ExecutorServices,
        ) -> NodeResult:
            return NodeResult(output={"ok": True})

        with patch("adaptive_compiler.runtime.engine.dispatch", side_effect=fake_exec):
            trace = await eng.run()

        assert trace.success is True
        for record in trace.node_records:
            assert record.status == NodeStatus.COMPLETED


class TestDirectSolveFastPath:
    @pytest.mark.asyncio
    async def test_deterministic_arithmetic_zero_llm_calls(self) -> None:
        from adaptive_compiler.compiler.strategies import build_direct_path
        from adaptive_compiler.domain.enums import RetrievalNeed, TaskType
        from adaptive_compiler.domain.models import Budget, TaskProfile

        profile = TaskProfile(
            raw_task="2+2",
            task_type=TaskType.CODE_MATH,
            complexity_score=0.1,
            uncertainty_score=0.02,
            retrieval_need=RetrievalNeed.NONE,
            budget_allocation=Budget(
                max_tokens=1024, max_llm_calls=1, max_retrieval_rounds=0, timeout_seconds=15.0
            ),
            metadata={"route": "DIRECT", "complexity": "LOW", "retrieval_strategy": "NO_RETRIEVAL"},
        )
        dag = build_direct_path(profile)
        ctx = ExecutionContext(task_id=profile.task_id, profile=profile)
        mock_gw = MagicMock()
        mock_gw.complete = AsyncMock()
        services = ExecutorServices(gateway=mock_gw)

        eng = AsyncExecutionEngine(dag=dag, context=ctx, services=services)
        trace = await eng.run()

        assert trace.success is True
        assert trace.total_llm_calls == 0
        mock_gw.complete.assert_not_called()
        outputs = list(ctx.all_outputs().values())
        assert outputs[0]["final_answer"] == "4"


    @pytest.mark.asyncio
    async def test_profile_node_reuses_root_profile_without_redundant_call(self) -> None:
        from adaptive_compiler.runtime.executors.profile import execute_profile

        profile = _profile()
        ctx = ExecutionContext(task_id=profile.task_id, profile=profile)
        mock_profiler = MagicMock()
        mock_profiler.profile = AsyncMock()
        services = ExecutorServices(gateway=MagicMock(), profiler=mock_profiler)
        node = _node("p1", node_type=NodeType.PROFILE)

        res = await execute_profile(node, ctx, services)
        assert res.output["task_type"] == profile.task_type.value
        mock_profiler.profile.assert_not_awaited()
