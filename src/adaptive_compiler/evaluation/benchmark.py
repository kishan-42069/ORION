"""Configurable benchmark runner and Markdown report generator.

Executes evaluation datasets across the 8 PRD baselines, aggregates
quality, grounding, and resource metrics, and renders Markdown comparison
tables per PRD §14 research and evaluation plan.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from adaptive_compiler.evaluation.ablations import AblationConfig
from adaptive_compiler.evaluation.baselines import BaselineOutput, BaselineRunner, BaselineType
from adaptive_compiler.evaluation.datasets.fixtures import load_benchmark_dataset
from adaptive_compiler.evaluation.datasets.models import EvalTask
from adaptive_compiler.evaluation.metrics import (
    AggregateMetrics,
    TaskMetrics,
    aggregate_metrics,
    compute_accuracy,
    compute_citation_precision,
    compute_citation_recall,
    compute_grounding_score,
)

if TYPE_CHECKING:
    from adaptive_compiler.adapters.llm import LLMGateway


@dataclass
class BenchmarkReport:
    results: dict[BaselineType, AggregateMetrics]
    ablations: AblationConfig
    total_runtime_seconds: float
    task_count: int
    task_results: dict[BaselineType, list[BaselineOutput]] = field(default_factory=dict)


def _baseline_output_to_task_metrics(
    output: BaselineOutput,
    task: EvalTask,
) -> TaskMetrics:
    accuracy = compute_accuracy(output.answer, task.expected_answer)
    grounding = compute_grounding_score(output.answer, task.gold_chunk_ids, output.cited_chunk_ids)
    precision = compute_citation_precision(output.cited_chunk_ids, task.gold_chunk_ids)
    recall = compute_citation_recall(output.cited_chunk_ids, task.gold_chunk_ids)
    return TaskMetrics(
        accuracy=accuracy,
        grounding_score=grounding,
        unsupported_claim_rate=1.0 - grounding,
        citation_precision=precision,
        citation_recall=recall,
        prompt_tokens=output.prompt_tokens,
        completion_tokens=output.completion_tokens,
        total_tokens=output.total_tokens,
        llm_calls=output.llm_calls,
        retrieval_calls=output.retrieval_calls,
        latency_seconds=output.latency_seconds,
    )


async def run_benchmark(
    llm: LLMGateway,
    baselines: list[BaselineType] | None = None,
    ablations: AblationConfig | None = None,
    category: str | None = None,
    high_tier_llm: LLMGateway | None = None,
) -> BenchmarkReport:
    """Run benchmark dataset across all requested baselines and collect metrics."""
    if ablations is None:
        ablations = AblationConfig()
    if baselines is None:
        baselines = list(BaselineType)

    tasks = load_benchmark_dataset(category=category)
    runner = BaselineRunner(llm=llm, high_tier_llm=high_tier_llm)

    all_results: dict[BaselineType, list[BaselineOutput]] = {b: [] for b in baselines}
    t_start = time.monotonic()

    for baseline in baselines:
        for task in tasks:
            output = await runner.run(task, baseline)
            all_results[baseline].append(output)

    total_runtime = time.monotonic() - t_start

    # Aggregate metrics per baseline
    agg_results: dict[BaselineType, AggregateMetrics] = {}
    for baseline in baselines:
        outputs = all_results[baseline]
        task_map = {t.task_id: t for t in tasks}
        per_task: list[TaskMetrics] = []
        for output in outputs:
            if output.task_id in task_map:
                per_task.append(_baseline_output_to_task_metrics(output, task_map[output.task_id]))
        agg_results[baseline] = aggregate_metrics(baseline.value, per_task)

    return BenchmarkReport(
        results=agg_results,
        ablations=ablations,
        total_runtime_seconds=total_runtime,
        task_count=len(tasks),
        task_results=all_results,
    )


def format_markdown_report(report: BenchmarkReport) -> str:
    """Generate a GitHub Flavored Markdown benchmark comparison report."""
    lines: list[str] = [
        "# Adaptive Reasoning & RAG Compiler — Benchmark Report",
        "",
        f"- **Total Tasks:** {report.task_count}",
        f"- **Runtime:** {report.total_runtime_seconds:.2f}s",
    ]

    ablations = report.ablations.active_ablations()
    if ablations:
        lines.append(f"- **Active Ablations:** `{', '.join(ablations)}`")
    else:
        lines.append("- **Ablations:** None (full system comparison)")

    lines.extend([
        "",
        "## Accuracy & Grounding",
        "",
        "| Baseline | Accuracy | Grounding | Citation P | Citation R |",
        "|---|---|---|---|---|",
    ])

    for baseline_type, agg in report.results.items():
        lines.append(
            f"| {agg.baseline_name} "
            f"| {agg.mean_accuracy:.2%} "
            f"| {agg.mean_grounding_score:.2%} "
            f"| {agg.mean_citation_precision:.2%} "
            f"| {agg.mean_citation_recall:.2%} |"
        )

    lines.extend([
        "",
        "## Resource Efficiency",
        "",
        "| Baseline | Mean Tokens | LLM Calls | Retrieval Calls | Cost-Norm Accuracy |",
        "|---|---|---|---|---|",
    ])

    for baseline_type, agg in report.results.items():
        lines.append(
            f"| {agg.baseline_name} "
            f"| {agg.mean_tokens_per_task:.0f} "
            f"| {agg.total_llm_calls} "
            f"| {agg.total_retrieval_calls} "
            f"| {agg.cost_normalized_accuracy:.4f} |"
        )

    lines.extend([
        "",
        "## Latency",
        "",
        "| Baseline | p50 (s) | p95 (s) | Mean (s) |",
        "|---|---|---|---|",
    ])

    for baseline_type, agg in report.results.items():
        lines.append(
            f"| {agg.baseline_name} "
            f"| {agg.latency_p50:.3f} "
            f"| {agg.latency_p95:.3f} "
            f"| {agg.latency_mean:.3f} |"
        )

    return "\n".join(lines)
