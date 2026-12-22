"""Unit tests for the Task Profiler subsystem."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from adaptive_compiler.adapters.llm import LLMGateway
from adaptive_compiler.domain.enums import RetrievalNeed, TaskType
from adaptive_compiler.domain.models import TaskProfile
from adaptive_compiler.profiler.classifier import ClassifierOutput, TaskClassifier
from adaptive_compiler.profiler.heuristic import HeuristicResult, apply_heuristics
from adaptive_compiler.profiler.service import TaskProfiler, allocate_budget


# ---------------------------------------------------------------------------
# Heuristic Filter Tests
# ---------------------------------------------------------------------------

class TestHeuristicFilter:
    def test_greeting_detected(self) -> None:
        res = apply_heuristics("Hello there, how are you?")
        assert res.matched is True
        assert res.task_type == TaskType.DIRECT_QA
        assert res.complexity_score <= 0.1
        assert res.retrieval_need == RetrievalNeed.NONE

    def test_arithmetic_detected(self) -> None:
        res = apply_heuristics("What is 125 * 84?")
        assert res.matched is True
        assert res.task_type == TaskType.CODE_MATH
        assert res.retrieval_need == RetrievalNeed.NONE

    def test_math_keywords_detected(self) -> None:
        res = apply_heuristics("Solve for x in 2*x + 10 = 30")
        assert res.matched is True
        assert res.task_type == TaskType.CODE_MATH

    def test_code_snippet_detected(self) -> None:
        code_task = "def calculate_sum(a: int, b: int) -> int:\n    return a + b"
        res = apply_heuristics(code_task)
        assert res.matched is True
        assert res.task_type == TaskType.CODE_MATH
        assert res.retrieval_need == RetrievalNeed.NONE

    def test_programming_instruction_detected(self) -> None:
        res = apply_heuristics("Write a python script to parse CSV files")
        assert res.matched is True
        assert res.task_type == TaskType.CODE_MATH

    def test_attached_documents_triggers_retrieval(self) -> None:
        res = apply_heuristics("Summarize key findings", attached_documents=["report.pdf"])
        assert res.matched is True
        assert res.task_type == TaskType.KNOWLEDGE_RETRIEVAL
        assert res.retrieval_need == RetrievalNeed.MANDATORY

    def test_freshness_detected(self) -> None:
        res = apply_heuristics("What are the latest breaking tech news today?")
        assert res.knowledge_freshness_needed is True
        assert res.retrieval_need == RetrievalNeed.MANDATORY

    def test_multihop_comparison_detected(self) -> None:
        res = apply_heuristics("Compare PostgreSQL and MySQL in terms of index performance")
        assert res.matched is True
        assert res.task_type == TaskType.MULTI_HOP

    def test_inconclusive_query(self) -> None:
        res = apply_heuristics("Explain the historical causes of the French Revolution")
        assert res.matched is False


# ---------------------------------------------------------------------------
# Model-Assisted Classifier Tests
# ---------------------------------------------------------------------------

class TestTaskClassifier:
    @pytest.mark.asyncio
    async def test_classify_calls_complete_structured(self) -> None:
        mock_output = ClassifierOutput(
            task_type=TaskType.REASONING,
            complexity_score=0.8,
            uncertainty_score=0.3,
            knowledge_freshness_needed=False,
            retrieval_need=RetrievalNeed.NONE,
            rationale="Requires step-by-step game theory reasoning.",
        )

        mock_llm = MagicMock(spec=LLMGateway)
        mock_llm.build_messages = LLMGateway.build_messages.__get__(mock_llm)
        mock_llm.complete_structured = AsyncMock(return_value=mock_output)

        classifier = TaskClassifier(llm_gateway=mock_llm)
        result = await classifier.classify("What is the optimal strategy in Prisoner's Dilemma?")

        assert isinstance(result, ClassifierOutput)
        assert result.task_type == TaskType.REASONING
        assert result.complexity_score == 0.8
        assert mock_llm.complete_structured.await_count == 1


# ---------------------------------------------------------------------------
# Budget Allocation Tests
# ---------------------------------------------------------------------------

class TestBudgetAllocation:
    def test_direct_qa_budget(self) -> None:
        budget = allocate_budget(
            task_type=TaskType.DIRECT_QA,
            complexity_score=0.1,
            retrieval_need=RetrievalNeed.NONE,
        )
        assert budget.max_retrieval_rounds == 0
        assert budget.max_llm_calls == 1

    def test_multi_hop_budget_scaling(self) -> None:
        budget = allocate_budget(
            task_type=TaskType.MULTI_HOP,
            complexity_score=0.9,
            retrieval_need=RetrievalNeed.MANDATORY,
        )
        assert budget.max_retrieval_rounds == 3
        assert budget.max_tokens >= 8000

    def test_user_constraints_override(self) -> None:
        constraints = {"max_tokens": 12000, "timeout_seconds": 120.0}
        budget = allocate_budget(
            task_type=TaskType.DIRECT_QA,
            complexity_score=0.1,
            retrieval_need=RetrievalNeed.NONE,
            user_constraints=constraints,
        )
        assert budget.max_tokens == 12000
        assert budget.timeout_seconds == 120.0


# ---------------------------------------------------------------------------
# Unified TaskProfiler Service Tests
# ---------------------------------------------------------------------------

class TestTaskProfilerService:
    @pytest.mark.asyncio
    async def test_heuristic_path_bypasses_llm(self) -> None:
        mock_llm = MagicMock(spec=LLMGateway)
        mock_llm.complete_structured = AsyncMock()

        profiler = TaskProfiler(llm_gateway=mock_llm)
        profile = await profiler.profile("Hello! Who are you?")

        assert isinstance(profile, TaskProfile)
        assert profile.task_type == TaskType.DIRECT_QA
        assert profile.metadata.get("profiling_path") == "heuristic"
        # LLM must NOT be called on fast heuristic matches
        mock_llm.complete_structured.assert_not_called()

    @pytest.mark.asyncio
    async def test_inconclusive_path_invokes_llm_classifier(self) -> None:
        mock_output = ClassifierOutput(
            task_type=TaskType.KNOWLEDGE_RETRIEVAL,
            complexity_score=0.6,
            uncertainty_score=0.2,
            knowledge_freshness_needed=False,
            retrieval_need=RetrievalNeed.MANDATORY,
            rationale="Specific factual history question.",
        )

        mock_llm = MagicMock(spec=LLMGateway)
        mock_llm.build_messages = LLMGateway.build_messages.__get__(mock_llm)
        mock_llm.complete_structured = AsyncMock(return_value=mock_output)

        profiler = TaskProfiler(llm_gateway=mock_llm)
        profile = await profiler.profile("Explain the causes of the Peloponnesian War")

        assert isinstance(profile, TaskProfile)
        assert profile.task_type == TaskType.KNOWLEDGE_RETRIEVAL
        assert profile.metadata.get("profiling_path") == "model_assisted"
        assert profile.budget_allocation.max_retrieval_rounds >= 1
        mock_llm.complete_structured.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_profile_with_attached_documents(self) -> None:
        mock_llm = MagicMock(spec=LLMGateway)
        profiler = TaskProfiler(llm_gateway=mock_llm)

        profile = await profiler.profile(
            raw_task="Analyze this contract",
            attached_documents=["contract_v1.pdf"],
        )

        assert profile.task_type == TaskType.KNOWLEDGE_RETRIEVAL
        assert profile.retrieval_need == RetrievalNeed.MANDATORY
        assert "contract_v1.pdf" in profile.metadata.get("attached_documents", [])


    @pytest.mark.asyncio
    async def test_trivial_arithmetic_emits_direct_low_complexity_profile(self) -> None:
        mock_llm = MagicMock(spec=LLMGateway)
        mock_llm.complete_structured = AsyncMock()
        profiler = TaskProfiler(llm_gateway=mock_llm)

        profile = await profiler.profile("2+2")
        assert profile.metadata.get("route") == "DIRECT"
        assert profile.metadata.get("complexity") == "LOW"
        assert profile.metadata.get("retrieval_strategy") == "NO_RETRIEVAL"
        assert profile.retrieval_need == RetrievalNeed.NONE
        mock_llm.complete_structured.assert_not_called()

    @pytest.mark.asyncio
    async def test_simple_fact_emits_direct_route(self) -> None:
        mock_llm = MagicMock(spec=LLMGateway)
        mock_llm.complete_structured = AsyncMock()
        profiler = TaskProfiler(llm_gateway=mock_llm)

        profile = await profiler.profile("What is the capital of France?")
        assert profile.metadata.get("route") == "DIRECT"
        assert profile.metadata.get("complexity") == "LOW"
        assert profile.retrieval_need == RetrievalNeed.NONE
        mock_llm.complete_structured.assert_not_called()

    @pytest.mark.asyncio
    async def test_fastpath_toggle_disables_heuristic_gate(self) -> None:
        mock_output = ClassifierOutput(
            task_type=TaskType.DIRECT_QA,
            complexity_score=0.1,
            uncertainty_score=0.05,
            knowledge_freshness_needed=False,
            retrieval_need=RetrievalNeed.NONE,
            rationale="Simple arithmetic.",
        )
        mock_llm = MagicMock(spec=LLMGateway)
        mock_llm.build_messages = LLMGateway.build_messages.__get__(mock_llm)
        mock_llm.complete_structured = AsyncMock(return_value=mock_output)

        profiler = TaskProfiler(llm_gateway=mock_llm, enable_heuristic_fastpath=False)
        profile = await profiler.profile("2+2")
        assert profile.metadata.get("profiling_path") == "model_assisted"
        mock_llm.complete_structured.assert_awaited_once()


    @pytest.mark.asyncio
    async def test_word_math_emits_reasoning_fast_profile(self) -> None:
        mock_llm = MagicMock(spec=LLMGateway)
        mock_llm.complete_structured = AsyncMock()
        profiler = TaskProfiler(llm_gateway=mock_llm)

        q = (
            "A bat and a ball cost ₹110 in total. The bat costs ₹100 more than the ball. "
            "How much does the ball cost? Verify your math before answering."
        )
        profile = await profiler.profile(q)
        assert profile.metadata.get("route") == "REASONING_FAST"
        assert profile.metadata.get("complexity") == "MEDIUM"
        assert profile.metadata.get("retrieval_strategy") == "NO_RETRIEVAL"
        assert profile.retrieval_need == RetrievalNeed.NONE
        mock_llm.complete_structured.assert_not_called()


    @pytest.mark.asyncio
    async def test_compare_according_to_ingested_document_routes_to_rag_fast(self) -> None:
        mock_llm = MagicMock(spec=LLMGateway)
        mock_llm.complete_structured = AsyncMock()
        profiler = TaskProfiler(llm_gateway=mock_llm)

        profile = await profiler.profile(
            "Compare how ORION handles verification vs. selective replanning according to the ingested document."
        )
        assert profile.task_type == TaskType.KNOWLEDGE_RETRIEVAL
        assert profile.retrieval_need == RetrievalNeed.MANDATORY
        assert profile.metadata.get("route") == "RAG_FAST"
        mock_llm.complete_structured.assert_not_called()
