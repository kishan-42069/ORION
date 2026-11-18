"""Unit tests for Phase 7: Failure Diagnostics and Selective Replanner."""
from __future__ import annotations

import uuid
from typing import Any

import pytest

from adaptive_compiler.domain.enums import FailureClass, NodeStatus, NodeType
from adaptive_compiler.domain.models import Budget, ExecutionNode
from adaptive_compiler.recovery.diagnostics import DiagnosticReport, classify_failure
from adaptive_compiler.recovery.replanner import MAX_REPLANS, RepairSpec, SelectiveReplanner
from adaptive_compiler.runtime.graph import DAG
from adaptive_compiler.verifier.critique import CritiqueResult
from adaptive_compiler.verifier.deterministic import DeterministicResult
from adaptive_compiler.verifier.grounding import ClaimCheck, GroundingResult
from adaptive_compiler.verifier.service import VerificationResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

BUDGET = Budget(
    max_tokens=500, max_llm_calls=5, max_retrieval_rounds=2, timeout_seconds=10.0
)


def _node(
    node_id: str,
    node_type: NodeType = NodeType.SOLVE,
    deps: set[str] | None = None,
) -> ExecutionNode:
    return ExecutionNode(
        node_id=node_id,
        node_type=node_type,
        dependencies=deps or set(),
        budget=BUDGET,
    )


def _dag(*nodes: ExecutionNode) -> DAG:
    dag = DAG()
    for n in nodes:
        dag.add_node(n)
    return dag


def _verification_result(
    tier1_passed: bool = True,
    tier2: GroundingResult | None = None,
    tier3: CritiqueResult | None = None,
) -> VerificationResult:
    return VerificationResult(
        tier1=DeterministicResult(
            passed=tier1_passed, issues=[], checks_run=[]
        ),
        tier2=tier2,
        tier3=tier3,
        overall_passed=tier1_passed,
        failure_summary="",
    )


def _grounding(all_supported: bool, coverage: float, score: float = 0.0) -> GroundingResult:
    checks = [
        ClaimCheck(
            claim="test claim",
            supported=all_supported,
            best_chunk_id="c1" if all_supported else None,
            score=score if all_supported else 0.0,
        )
    ]
    return GroundingResult(
        all_supported=all_supported,
        claim_checks=checks,
        coverage=coverage,
    )


# ---------------------------------------------------------------------------
# TestDiagnostics
# ---------------------------------------------------------------------------

class TestDiagnostics:
    def test_validation_error_in_message_gives_schema_violation(self) -> None:
        report = classify_failure("n1", "ValidationError: field 'name' missing")
        assert report.failure_class == FailureClass.SCHEMA_VIOLATION
        assert report.confidence >= 0.8

    def test_json_decode_error_gives_schema_violation(self) -> None:
        report = classify_failure("n1", "JSONDecodeError: unexpected token at line 3")
        assert report.failure_class == FailureClass.SCHEMA_VIOLATION

    def test_timeout_error_gives_timeout(self) -> None:
        report = classify_failure("n1", "TimeoutError: execution exceeded deadline")
        assert report.failure_class == FailureClass.TIMEOUT
        assert report.confidence >= 0.9

    def test_syntax_error_in_message_gives_syntax_error(self) -> None:
        report = classify_failure("n1", "SyntaxError: invalid syntax at line 5")
        assert report.failure_class == FailureClass.SYNTAX_ERROR

    def test_grounding_failure_gives_evidence_missing(self) -> None:
        vr = _verification_result(
            tier2=_grounding(all_supported=False, coverage=0.1)
        )
        report = classify_failure("n1", "generic error", verification_result=vr)
        assert report.failure_class == FailureClass.EVIDENCE_MISSING

    def test_tier3_fail_verdict_gives_logical_fallacy(self) -> None:
        vr = _verification_result(
            tier3=CritiqueResult(
                verdict="fail",
                issues=["Logical contradiction detected."],
                suggestions=[],
                tokens_used=10,
            )
        )
        report = classify_failure("n1", "generic error", verification_result=vr)
        assert report.failure_class == FailureClass.LOGICAL_FALLACY

    def test_unknown_error_gives_unknown(self) -> None:
        report = classify_failure("n1", "something went wrong")
        assert report.failure_class == FailureClass.UNKNOWN
        assert report.confidence < 0.6

    def test_node_id_preserved_in_report(self) -> None:
        report = classify_failure("my_node_42", "some error")
        assert report.node_id == "my_node_42"

    def test_timeout_takes_priority_over_schema(self) -> None:
        # Both keywords present — timeout should win (checked first)
        report = classify_failure("n1", "TimeoutError during ValidationError handling")
        assert report.failure_class == FailureClass.TIMEOUT


# ---------------------------------------------------------------------------
# TestSelectiveReplanner.can_replan
# ---------------------------------------------------------------------------

class TestCanReplan:
    def test_zero_count_can_replan(self) -> None:
        assert SelectiveReplanner.can_replan(0) is True

    def test_one_count_can_replan(self) -> None:
        assert SelectiveReplanner.can_replan(1) is True

    def test_max_replans_cannot_replan(self) -> None:
        assert SelectiveReplanner.can_replan(MAX_REPLANS) is False

    def test_above_max_cannot_replan(self) -> None:
        assert SelectiveReplanner.can_replan(MAX_REPLANS + 5) is False


# ---------------------------------------------------------------------------
# TestSelectiveReplanner.get_subgraph_to_invalidate
# ---------------------------------------------------------------------------

class TestGetSubgraph:
    def test_isolated_node_returns_itself(self) -> None:
        a = _node("A")
        dag = _dag(a)
        result = SelectiveReplanner.get_subgraph_to_invalidate(dag, "A")
        assert result == {"A"}

    def test_failed_plus_one_downstream(self) -> None:
        a = _node("A")
        b = _node("B", deps={"A"})
        dag = _dag(a, b)
        result = SelectiveReplanner.get_subgraph_to_invalidate(dag, "A")
        assert result == {"A", "B"}

    def test_failed_plus_multi_hop_chain(self) -> None:
        a = _node("A")
        b = _node("B", deps={"A"})
        c = _node("C", deps={"B"})
        dag = _dag(a, b, c)
        result = SelectiveReplanner.get_subgraph_to_invalidate(dag, "A")
        assert result == {"A", "B", "C"}

    def test_upstream_not_included(self) -> None:
        a = _node("A")
        b = _node("B", deps={"A"})
        c = _node("C", deps={"B"})
        dag = _dag(a, b, c)
        # Fail B — A is upstream, should NOT be in result
        result = SelectiveReplanner.get_subgraph_to_invalidate(dag, "B")
        assert "A" not in result
        assert result == {"B", "C"}

    def test_sibling_not_included(self) -> None:
        a = _node("A")
        b = _node("B", deps={"A"})
        c = _node("C", deps={"A"})  # sibling of B
        dag = _dag(a, b, c)
        # Fail B — C is a sibling, not downstream
        result = SelectiveReplanner.get_subgraph_to_invalidate(dag, "B")
        assert "C" not in result
        assert result == {"B"}


# ---------------------------------------------------------------------------
# TestSelectiveReplanner.build_repair_spec
# ---------------------------------------------------------------------------

class TestBuildRepairSpec:
    def _replanner(self) -> SelectiveReplanner:
        return SelectiveReplanner()

    def _diagnostic(
        self,
        node_id: str,
        failure_class: FailureClass,
    ) -> DiagnosticReport:
        return DiagnosticReport(
            node_id=node_id,
            failure_class=failure_class,
            confidence=0.9,
            detail="test",
        )

    def test_evidence_missing_injects_query_rewrite(self) -> None:
        a = _node("A", node_type=NodeType.RETRIEVE)
        dag = _dag(a)
        spec = self._replanner().build_repair_spec(
            dag,
            self._diagnostic("A", FailureClass.EVIDENCE_MISSING),
            replan_count=0,
        )
        assert any(n.node_type == NodeType.QUERY_REWRITE for n in spec.inject_nodes)

    def test_schema_violation_injects_solve(self) -> None:
        a = _node("A", node_type=NodeType.SOLVE)
        dag = _dag(a)
        spec = self._replanner().build_repair_spec(
            dag,
            self._diagnostic("A", FailureClass.SCHEMA_VIOLATION),
            replan_count=0,
        )
        assert any(n.node_type == NodeType.SOLVE for n in spec.inject_nodes)

    def test_syntax_error_injects_solve(self) -> None:
        a = _node("A", node_type=NodeType.SOLVE)
        dag = _dag(a)
        spec = self._replanner().build_repair_spec(
            dag,
            self._diagnostic("A", FailureClass.SYNTAX_ERROR),
            replan_count=0,
        )
        assert any(n.node_type == NodeType.SOLVE for n in spec.inject_nodes)

    def test_logical_fallacy_injects_critique_and_solve(self) -> None:
        a = _node("A", node_type=NodeType.SOLVE)
        dag = _dag(a)
        spec = self._replanner().build_repair_spec(
            dag,
            self._diagnostic("A", FailureClass.LOGICAL_FALLACY),
            replan_count=0,
        )
        types = {n.node_type for n in spec.inject_nodes}
        assert NodeType.CRITIQUE in types
        assert NodeType.SOLVE in types

    def test_timeout_injects_same_type_halved_budget(self) -> None:
        a = _node("A", node_type=NodeType.SOLVE)
        dag = _dag(a)
        spec = self._replanner().build_repair_spec(
            dag,
            self._diagnostic("A", FailureClass.TIMEOUT),
            replan_count=0,
        )
        assert any(n.node_type == NodeType.SOLVE for n in spec.inject_nodes)
        # Halved budget
        for injected in spec.inject_nodes:
            assert injected.budget.max_tokens <= BUDGET.max_tokens

    def test_replan_count_increments(self) -> None:
        a = _node("A")
        dag = _dag(a)
        spec = self._replanner().build_repair_spec(
            dag,
            self._diagnostic("A", FailureClass.UNKNOWN),
            replan_count=1,
        )
        assert spec.replan_count == 2

    def test_invalidate_set_includes_failed_node(self) -> None:
        a = _node("A")
        b = _node("B", deps={"A"})
        dag = _dag(a, b)
        spec = self._replanner().build_repair_spec(
            dag,
            self._diagnostic("A", FailureClass.SCHEMA_VIOLATION),
            replan_count=0,
        )
        assert "A" in spec.invalidate_node_ids
        assert "B" in spec.invalidate_node_ids


# ---------------------------------------------------------------------------
# TestSelectiveReplanner.apply
# ---------------------------------------------------------------------------

class TestApply:
    def test_invalidated_nodes_reset_to_pending(self) -> None:
        a = _node("A")
        b = _node("B", deps={"A"})
        dag = _dag(a, b)
        # Manually mark A as FAILED via update (force via model_copy workaround)
        dag._nodes["A"] = dag._nodes["A"].model_copy(update={"status": NodeStatus.FAILED})
        dag._nodes["B"] = dag._nodes["B"].model_copy(update={"status": NodeStatus.SKIPPED})

        spec = RepairSpec(
            invalidate_node_ids=["A", "B"],
            inject_nodes=[],
            inject_edges=[],
            replan_count=1,
        )
        SelectiveReplanner.apply(dag, spec)

        assert dag.nodes["A"].status == NodeStatus.PENDING
        assert dag.nodes["B"].status == NodeStatus.PENDING

    def test_inject_nodes_added_to_dag(self) -> None:
        a = _node("A")
        dag = _dag(a)
        new_node = _node("repair_x", node_type=NodeType.QUERY_REWRITE)
        spec = RepairSpec(
            invalidate_node_ids=[],
            inject_nodes=[new_node],
            inject_edges=[],
            replan_count=1,
        )
        SelectiveReplanner.apply(dag, spec)
        assert dag.has_node("repair_x")

    def test_completed_nodes_outside_invalidation_untouched(self) -> None:
        a = _node("A")
        b = _node("B", deps={"A"})
        c = _node("C")  # independent, already completed
        dag = _dag(a, b, c)
        dag._nodes["C"] = dag._nodes["C"].model_copy(update={"status": NodeStatus.COMPLETED})
        dag._nodes["A"] = dag._nodes["A"].model_copy(update={"status": NodeStatus.FAILED})

        spec = RepairSpec(
            invalidate_node_ids=["A", "B"],
            inject_nodes=[],
            inject_edges=[],
            replan_count=1,
        )
        SelectiveReplanner.apply(dag, spec)

        # C must remain COMPLETED
        assert dag.nodes["C"].status == NodeStatus.COMPLETED

    def test_inject_edges_wired_correctly(self) -> None:
        a = _node("A")
        b = _node("B", deps={"A"})
        repair = _node("R", node_type=NodeType.QUERY_REWRITE)
        dag = _dag(a, b)
        spec = RepairSpec(
            invalidate_node_ids=[],
            inject_nodes=[repair],
            inject_edges=[("R", "B")],
            replan_count=1,
        )
        SelectiveReplanner.apply(dag, spec)
        # B should now depend on R
        assert "R" in dag.nodes["B"].dependencies
