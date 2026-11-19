"""Unit tests for Phase 9: Evaluation Harness & Benchmark Suite."""

from __future__ import annotations

import argparse
from unittest.mock import AsyncMock, MagicMock

import pytest

from adaptive_compiler.adapters.llm import LLMGateway, LLMResponse
from adaptive_compiler.domain.enums import TaskType
from adaptive_compiler.domain.rag_models import EvidenceChunk
from adaptive_compiler.evaluation.ablations import AblationConfig
from adaptive_compiler.evaluation.baselines import BaselineRunner, BaselineType
from adaptive_compiler.evaluation.benchmark import (
    BenchmarkReport,
    _baseline_output_to_task_metrics,
    format_markdown_report,
    run_benchmark,
)
from adaptive_compiler.evaluation.datasets.fixtures import BENCHMARK_TASKS, load_benchmark_dataset
from adaptive_compiler.evaluation.datasets.models import EvalTask
from adaptive_compiler.evaluation.metrics import (
    AggregateMetrics,
    TaskMetrics,
    _percentile,
    aggregate_metrics,
    compute_accuracy,
    compute_citation_precision,
    compute_citation_recall,
    compute_grounding_score,
    normalize_text,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _chunk(chunk_id: str, content: str) -> EvidenceChunk:
    return EvidenceChunk(chunk_id=chunk_id, document_id=f"doc-{chunk_id}", content=content)


def _mock_llm(content: str = "Test answer", total_tokens: int = 50) -> LLMGateway:
    llm = MagicMock(spec=LLMGateway)
    llm.complete = AsyncMock(
        return_value=LLMResponse(
            content=content,
            model="mock-model",
            prompt_tokens=30,
            completion_tokens=20,
            total_tokens=total_tokens,
        )
    )
    return llm


def _task(
    query: str = "What is 2+2?",
    expected: str = "4",
    category: str = "reasoning_math",
    corpus: list[EvidenceChunk] | None = None,
    gold_chunk_ids: list[str] | None = None,
) -> EvalTask:
    return EvalTask(
        task_id="test-001",
        query=query,
        task_type=TaskType.DIRECT_QA,
        expected_answer=expected,
        gold_chunk_ids=gold_chunk_ids or [],
        corpus=corpus or [],
        category=category,
    )


# ---------------------------------------------------------------------------
# 1. Dataset Tests
# ---------------------------------------------------------------------------


class TestBenchmarkDataset:
    def test_all_tasks_have_required_fields(self) -> None:
        for task in BENCHMARK_TASKS:
            assert task.task_id
            assert task.query
            assert task.expected_answer
            assert task.category in ("factual", "multi_hop", "reasoning_math", "adversarial")

    def test_load_all_returns_full_dataset(self) -> None:
        tasks = load_benchmark_dataset()
        assert len(tasks) == len(BENCHMARK_TASKS)

    def test_load_filtered_factual(self) -> None:
        tasks = load_benchmark_dataset(category="factual")
        assert all(t.category == "factual" for t in tasks)
        assert len(tasks) >= 1

    def test_load_filtered_multi_hop(self) -> None:
        tasks = load_benchmark_dataset(category="multi_hop")
        assert all(t.category == "multi_hop" for t in tasks)

    def test_load_filtered_math(self) -> None:
        tasks = load_benchmark_dataset(category="reasoning_math")
        assert all(t.category == "reasoning_math" for t in tasks)

    def test_load_filtered_adversarial(self) -> None:
        tasks = load_benchmark_dataset(category="adversarial")
        assert all(t.category == "adversarial" for t in tasks)

    def test_all_four_categories_present(self) -> None:
        cats = {t.category for t in BENCHMARK_TASKS}
        assert "factual" in cats
        assert "multi_hop" in cats
        assert "reasoning_math" in cats
        assert "adversarial" in cats

    def test_factual_tasks_have_corpus(self) -> None:
        factual = load_benchmark_dataset(category="factual")
        for t in factual:
            assert len(t.corpus) >= 1

    def test_math_tasks_have_no_corpus(self) -> None:
        math_tasks = [t for t in BENCHMARK_TASKS if t.category == "reasoning_math"]
        for t in math_tasks:
            assert t.corpus == []


# ---------------------------------------------------------------------------
# 2. Metrics Tests
# ---------------------------------------------------------------------------


class TestNormalizeText:
    def test_lowercases(self) -> None:
        assert normalize_text("HELLO") == "hello"

    def test_strips_punctuation(self) -> None:
        assert normalize_text("hello, world!") == "hello world"

    def test_collapses_whitespace(self) -> None:
        assert normalize_text("  a   b  ") == "a b"


class TestComputeAccuracy:
    def test_exact_match_returns_one(self) -> None:
        assert compute_accuracy("1969", "1969") == 1.0

    def test_case_insensitive_exact_match(self) -> None:
        assert compute_accuracy("George Orwell", "george orwell") == 1.0

    def test_substring_containment_returns_partial(self) -> None:
        score = compute_accuracy("The answer is 1969 as recorded.", "1969")
        assert score >= 0.8

    def test_mismatch_returns_low_score(self) -> None:
        score = compute_accuracy("I do not know.", "1969")
        assert score < 0.5

    def test_empty_predicted_returns_zero(self) -> None:
        assert compute_accuracy("", "1969") == 0.0


class TestComputeGroundingScore:
    def test_all_gold_cited_returns_one(self) -> None:
        score = compute_grounding_score("answer", ["c1", "c2"], ["c1", "c2"])
        assert score == 1.0

    def test_no_gold_chunks_returns_one(self) -> None:
        score = compute_grounding_score("answer", [], [])
        assert score == 1.0

    def test_partial_citation_returns_partial(self) -> None:
        score = compute_grounding_score("answer", ["c1", "c2"], ["c1"])
        assert score == 0.5

    def test_no_gold_cited_returns_zero(self) -> None:
        score = compute_grounding_score("answer", ["c1", "c2"], ["c3"])
        assert score == 0.0


class TestCitationMetrics:
    def test_precision_all_correct(self) -> None:
        assert compute_citation_precision(["c1", "c2"], ["c1", "c2"]) == 1.0

    def test_precision_half_correct(self) -> None:
        assert compute_citation_precision(["c1", "c3"], ["c1", "c2"]) == 0.5

    def test_precision_empty_cited_returns_one(self) -> None:
        assert compute_citation_precision([], ["c1"]) == 1.0

    def test_recall_all_gold_cited(self) -> None:
        assert compute_citation_recall(["c1", "c2"], ["c1", "c2"]) == 1.0

    def test_recall_partial(self) -> None:
        assert compute_citation_recall(["c1"], ["c1", "c2"]) == 0.5

    def test_recall_no_gold_returns_one(self) -> None:
        assert compute_citation_recall(["c1"], []) == 1.0


class TestAggregateMetrics:
    def _make_metrics(self, accuracy: float, tokens: int, latency: float) -> TaskMetrics:
        return TaskMetrics(
            accuracy=accuracy,
            grounding_score=accuracy,
            unsupported_claim_rate=1.0 - accuracy,
            citation_precision=accuracy,
            citation_recall=accuracy,
            prompt_tokens=tokens // 2,
            completion_tokens=tokens // 2,
            total_tokens=tokens,
            llm_calls=1,
            retrieval_calls=1,
            latency_seconds=latency,
        )

    def test_empty_returns_zero_aggregate(self) -> None:
        agg = aggregate_metrics("test", [])
        assert agg.total_tasks == 0
        assert agg.mean_accuracy == 0.0

    def test_single_task(self) -> None:
        m = self._make_metrics(0.9, 100, 1.5)
        agg = aggregate_metrics("test", [m])
        assert agg.total_tasks == 1
        assert agg.mean_accuracy == 0.9
        assert agg.total_tokens == 100

    def test_mean_accuracy_averaged(self) -> None:
        metrics = [self._make_metrics(1.0, 100, 1.0), self._make_metrics(0.0, 100, 2.0)]
        agg = aggregate_metrics("test", metrics)
        assert agg.mean_accuracy == 0.5

    def test_latency_percentiles(self) -> None:
        metrics = [self._make_metrics(0.5, 100, float(i)) for i in range(1, 11)]
        agg = aggregate_metrics("test", metrics)
        assert agg.latency_p50 > 0
        assert agg.latency_p95 >= agg.latency_p50

    def test_cost_normalized_accuracy(self) -> None:
        m = self._make_metrics(0.8, 1000, 1.0)
        agg = aggregate_metrics("test", [m])
        assert abs(agg.cost_normalized_accuracy - 0.8) < 0.01


class TestPercentile:
    def test_empty_returns_zero(self) -> None:
        assert _percentile([], 50) == 0.0

    def test_single_value(self) -> None:
        assert _percentile([3.0], 50) == 3.0

    def test_p50_of_sorted(self) -> None:
        vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        assert _percentile(vals, 50) in vals


# ---------------------------------------------------------------------------
# 3. Ablation Tests
# ---------------------------------------------------------------------------


class TestAblationConfig:
    def test_default_config_is_default(self) -> None:
        cfg = AblationConfig()
        assert cfg.is_default()

    def test_single_flag_not_default(self) -> None:
        cfg = AblationConfig(no_profiler=True)
        assert not cfg.is_default()

    def test_active_ablations_lists_enabled_flags(self) -> None:
        cfg = AblationConfig(no_profiler=True, no_reranking=True)
        active = cfg.active_ablations()
        assert "no_profiler" in active
        assert "no_reranking" in active
        assert "no_verification" not in active

    def test_from_dict(self) -> None:
        cfg = AblationConfig.from_dict({"no_verification": True})
        assert cfg.no_verification

    def test_add_cli_arguments(self) -> None:
        parser = argparse.ArgumentParser()
        AblationConfig.add_cli_arguments(parser)
        args = parser.parse_args(["--no-profiler", "--no-reranking"])
        cfg = AblationConfig.from_parsed_args(args)
        assert cfg.no_profiler
        assert cfg.no_reranking
        assert not cfg.no_verification

    def test_all_ablation_fields_present(self) -> None:
        cfg = AblationConfig()
        fields = set(cfg.model_fields.keys())
        expected = {
            "no_profiler", "no_adaptive_routing", "no_query_rewriting",
            "no_reranking", "no_sufficiency_check", "no_iterative_retrieval",
            "no_verification", "no_replanning",
        }
        assert expected == fields


# ---------------------------------------------------------------------------
# 4. Baseline Runner Tests
# ---------------------------------------------------------------------------


class TestBaselineRunner:
    @pytest.mark.asyncio
    async def test_no_retrieval_baseline(self) -> None:
        llm = _mock_llm("The answer is 4.")
        runner = BaselineRunner(llm=llm)
        task = _task(query="What is 2+2?", expected="4")
        output = await runner.run(task, BaselineType.NO_RETRIEVAL)
        assert output.baseline == BaselineType.NO_RETRIEVAL
        assert output.answer == "The answer is 4."
        assert output.retrieval_calls == 0
        assert output.llm_calls == 1
        assert output.error is None

    @pytest.mark.asyncio
    async def test_fixed_single_rag_baseline(self) -> None:
        c1 = _chunk("c1", "Apollo 11 landed in 1969.")
        llm = _mock_llm("Apollo 11 landed in 1969 [Doc1].")
        runner = BaselineRunner(llm=llm)
        task = _task(
            query="When did Apollo 11 land?",
            expected="1969",
            category="factual",
            corpus=[c1],
            gold_chunk_ids=["c1"],
        )
        output = await runner.run(task, BaselineType.FIXED_SINGLE_RAG)
        assert output.retrieval_calls == 1
        assert "c1" in output.cited_chunk_ids

    @pytest.mark.asyncio
    async def test_error_captured_in_output(self) -> None:
        llm = MagicMock(spec=LLMGateway)
        llm.complete = AsyncMock(side_effect=RuntimeError("LLM unavailable"))
        runner = BaselineRunner(llm=llm)
        task = _task()
        output = await runner.run(task, BaselineType.NO_RETRIEVAL)
        assert output.error is not None
        assert "LLM unavailable" in output.error

    @pytest.mark.asyncio
    async def test_all_baseline_types_run(self) -> None:
        llm = _mock_llm("Answer.")
        runner = BaselineRunner(llm=llm)
        task = _task()
        for baseline in BaselineType:
            output = await runner.run(task, baseline)
            assert output.baseline == baseline
            assert output.error is None or isinstance(output.error, str)

    @pytest.mark.asyncio
    async def test_stronger_model_uses_high_tier_llm(self) -> None:
        standard_llm = _mock_llm("Standard answer.")
        high_tier_llm = _mock_llm("High-tier answer.")
        runner = BaselineRunner(llm=standard_llm, high_tier_llm=high_tier_llm)
        task = _task()
        output = await runner.run(task, BaselineType.STRONGER_MODEL_ORION)
        assert output.answer == "High-tier answer."


# ---------------------------------------------------------------------------
# 5. Benchmark Report Tests
# ---------------------------------------------------------------------------


class TestBenchmarkReport:
    @pytest.mark.asyncio
    async def test_run_benchmark_produces_report(self) -> None:
        llm = _mock_llm("The answer.")
        report = await run_benchmark(llm=llm, baselines=[BaselineType.NO_RETRIEVAL])
        assert report.task_count == len(BENCHMARK_TASKS)
        assert BaselineType.NO_RETRIEVAL in report.results

    @pytest.mark.asyncio
    async def test_format_markdown_report_contains_headers(self) -> None:
        llm = _mock_llm("Answer.")
        report = await run_benchmark(llm=llm, baselines=[BaselineType.NO_RETRIEVAL])
        md = format_markdown_report(report)
        assert "# Adaptive Reasoning" in md
        assert "## Accuracy & Grounding" in md
        assert "## Resource Efficiency" in md
        assert "## Latency" in md

    @pytest.mark.asyncio
    async def test_ablations_reflected_in_report(self) -> None:
        llm = _mock_llm("Answer.")
        ablations = AblationConfig(no_profiler=True)
        report = await run_benchmark(llm=llm, baselines=[BaselineType.NO_RETRIEVAL], ablations=ablations)
        md = format_markdown_report(report)
        assert "no_profiler" in md

    @pytest.mark.asyncio
    async def test_category_filter_reduces_task_count(self) -> None:
        llm = _mock_llm("Answer.")
        report = await run_benchmark(
            llm=llm,
            baselines=[BaselineType.NO_RETRIEVAL],
            category="factual",
        )
        factual_count = len(load_benchmark_dataset(category="factual"))
        assert report.task_count == factual_count
