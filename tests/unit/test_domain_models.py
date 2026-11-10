"""Unit tests for core domain Pydantic v2 models and enums."""

import pytest
from pydantic import ValidationError

from adaptive_compiler.domain.enums import (
    NodeStatus,
    NodeType,
    RetrievalNeed,
    SufficiencyState,
    TaskType,
)
from adaptive_compiler.domain.models import Budget, ExecutionNode, TaskProfile
from adaptive_compiler.domain.rag_models import (
    EvidenceAssessment,
    EvidenceChunk,
    QueryPlan,
)


class TestBudget:
    def test_valid_budget(self) -> None:
        b = Budget(
            max_tokens=1024, max_llm_calls=3, max_retrieval_rounds=2, timeout_seconds=30.0
        )
        assert b.max_tokens == 1024

    def test_zero_tokens_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Budget(max_tokens=0, max_llm_calls=3, max_retrieval_rounds=2, timeout_seconds=30.0)

    def test_negative_timeout_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Budget(max_tokens=512, max_llm_calls=1, max_retrieval_rounds=0, timeout_seconds=-1.0)


class TestTaskProfile:
    def test_valid_profile(self, simple_profile: TaskProfile) -> None:
        assert simple_profile.task_type == TaskType.DIRECT_QA
        assert 0.0 <= simple_profile.complexity_score <= 1.0

    def test_complexity_above_one_rejected(self, default_budget: Budget) -> None:
        with pytest.raises(ValidationError):
            TaskProfile(
                raw_task="test",
                task_type=TaskType.REASONING,
                complexity_score=1.5,
                uncertainty_score=0.5,
                retrieval_need=RetrievalNeed.NONE,
                budget_allocation=default_budget,
            )

    def test_uncertainty_below_zero_rejected(self, default_budget: Budget) -> None:
        with pytest.raises(ValidationError):
            TaskProfile(
                raw_task="test",
                task_type=TaskType.REASONING,
                complexity_score=0.5,
                uncertainty_score=-0.1,
                retrieval_need=RetrievalNeed.NONE,
                budget_allocation=default_budget,
            )

    def test_empty_raw_task_rejected(self, default_budget: Budget) -> None:
        with pytest.raises(ValidationError):
            TaskProfile(
                raw_task="",
                task_type=TaskType.DIRECT_QA,
                complexity_score=0.1,
                uncertainty_score=0.1,
                retrieval_need=RetrievalNeed.NONE,
                budget_allocation=default_budget,
            )

    def test_task_id_auto_generated(self, simple_profile: TaskProfile) -> None:
        assert simple_profile.task_id != ""

    def test_serialization_round_trip(self, simple_profile: TaskProfile) -> None:
        json_str = simple_profile.model_dump_json()
        restored = TaskProfile.model_validate_json(json_str)
        assert restored.task_id == simple_profile.task_id
        assert restored.complexity_score == simple_profile.complexity_score


class TestExecutionNode:
    def test_node_defaults(self, default_budget: Budget) -> None:
        node = ExecutionNode(node_type=NodeType.SOLVE, budget=default_budget)
        assert node.status == NodeStatus.PENDING
        assert node.dependencies == set()
        assert node.output_payload is None

    def test_valid_transition_pending_to_running(self, default_budget: Budget) -> None:
        node = ExecutionNode(node_type=NodeType.SOLVE, budget=default_budget)
        updated = node.transition(NodeStatus.RUNNING)
        assert updated.status == NodeStatus.RUNNING

    def test_invalid_transition_pending_to_completed(self, default_budget: Budget) -> None:
        node = ExecutionNode(node_type=NodeType.SOLVE, budget=default_budget)
        with pytest.raises(ValueError, match="Invalid status transition"):
            node.transition(NodeStatus.COMPLETED)

    def test_terminal_state_no_further_transition(self, default_budget: Budget) -> None:
        node = ExecutionNode(node_type=NodeType.SOLVE, budget=default_budget)
        running = node.transition(NodeStatus.RUNNING)
        completed = running.transition(NodeStatus.COMPLETED)
        with pytest.raises(ValueError, match="Invalid status transition"):
            completed.transition(NodeStatus.RUNNING)


class TestEvidenceChunk:
    def test_chunk_id_auto_derived(self) -> None:
        chunk = EvidenceChunk(document_id="doc1", content="Hello world")
        assert len(chunk.chunk_id) == 64  # SHA-256 hex

    def test_explicit_chunk_id_preserved(self) -> None:
        chunk = EvidenceChunk(chunk_id="abc123", document_id="doc1", content="Hello")
        assert chunk.chunk_id == "abc123"

    def test_empty_content_rejected(self) -> None:
        with pytest.raises(ValidationError):
            EvidenceChunk(document_id="doc1", content="")


class TestEvidenceAssessment:
    def test_valid_assessment(self) -> None:
        ea = EvidenceAssessment(state=SufficiencyState.SUFFICIENT, confidence_score=0.95)
        assert ea.confidence_score == 0.95

    def test_confidence_above_one_rejected(self) -> None:
        with pytest.raises(ValidationError):
            EvidenceAssessment(state=SufficiencyState.SUFFICIENT, confidence_score=1.1)


class TestQueryPlan:
    def test_valid_query_plan(self) -> None:
        from adaptive_compiler.domain.enums import RetrievalRoute

        qp = QueryPlan(
            task_id="t1",
            retrieval_route=RetrievalRoute.MULTI_QUERY,
            sub_queries=["query A", "query B"],
        )
        assert len(qp.sub_queries) == 2

    def test_empty_sub_queries_rejected(self) -> None:
        from adaptive_compiler.domain.enums import RetrievalRoute

        with pytest.raises(ValidationError):
            QueryPlan(
                task_id="t1",
                retrieval_route=RetrievalRoute.SINGLE_RETRIEVAL,
                sub_queries=[],
            )
