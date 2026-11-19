"""Evaluation metrics: accuracy, grounding, citations, efficiency, latency."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass
class TaskMetrics:
    accuracy: float
    grounding_score: float
    unsupported_claim_rate: float
    citation_precision: float
    citation_recall: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    llm_calls: int
    retrieval_calls: int
    latency_seconds: float


@dataclass
class AggregateMetrics:
    baseline_name: str
    total_tasks: int
    mean_accuracy: float
    mean_grounding_score: float
    mean_citation_precision: float
    mean_citation_recall: float
    total_tokens: int
    mean_tokens_per_task: float
    total_llm_calls: int
    total_retrieval_calls: int
    latency_p50: float
    latency_p95: float
    latency_mean: float
    cost_normalized_accuracy: float


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def compute_accuracy(predicted: str, expected: str) -> float:
    """Exact-match after normalisation; falls back to substring containment."""
    pred = normalize_text(predicted)
    exp = normalize_text(expected)
    if pred == exp:
        return 1.0
    if exp in pred:
        return 0.8
    # Token overlap ratio
    pred_toks = set(pred.split())
    exp_toks = set(exp.split())
    if not exp_toks:
        return 0.0
    return len(pred_toks & exp_toks) / len(exp_toks)


def compute_grounding_score(answer: str, gold_chunk_ids: list[str], cited_chunk_ids: list[str]) -> float:
    """Fraction of gold chunks that were actually cited in the answer."""
    if not gold_chunk_ids:
        return 1.0  # no retrieval required — vacuously grounded
    cited_set = set(cited_chunk_ids)
    gold_set = set(gold_chunk_ids)
    return len(cited_set & gold_set) / len(gold_set)


def compute_citation_precision(cited_chunk_ids: list[str], gold_chunk_ids: list[str]) -> float:
    """Fraction of cited chunks that are actually in the gold set."""
    if not cited_chunk_ids:
        return 1.0
    gold_set = set(gold_chunk_ids)
    correct = sum(1 for c in cited_chunk_ids if c in gold_set)
    return correct / len(cited_chunk_ids)


def compute_citation_recall(cited_chunk_ids: list[str], gold_chunk_ids: list[str]) -> float:
    """Fraction of gold chunks that were cited."""
    if not gold_chunk_ids:
        return 1.0
    gold_set = set(gold_chunk_ids)
    cited_set = set(cited_chunk_ids)
    return len(cited_set & gold_set) / len(gold_set)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    idx = int(len(sorted_vals) * pct / 100)
    idx = min(idx, len(sorted_vals) - 1)
    return sorted_vals[idx]


def aggregate_metrics(baseline_name: str, task_metrics: Sequence[TaskMetrics]) -> AggregateMetrics:
    """Aggregate per-task metrics into a single benchmark summary."""
    n = len(task_metrics)
    if n == 0:
        return AggregateMetrics(
            baseline_name=baseline_name,
            total_tasks=0,
            mean_accuracy=0.0,
            mean_grounding_score=0.0,
            mean_citation_precision=0.0,
            mean_citation_recall=0.0,
            total_tokens=0,
            mean_tokens_per_task=0.0,
            total_llm_calls=0,
            total_retrieval_calls=0,
            latency_p50=0.0,
            latency_p95=0.0,
            latency_mean=0.0,
            cost_normalized_accuracy=0.0,
        )

    latencies = [m.latency_seconds for m in task_metrics]
    total_toks = sum(m.total_tokens for m in task_metrics)
    mean_acc = sum(m.accuracy for m in task_metrics) / n
    mean_tokens = total_toks / n

    return AggregateMetrics(
        baseline_name=baseline_name,
        total_tasks=n,
        mean_accuracy=mean_acc,
        mean_grounding_score=sum(m.grounding_score for m in task_metrics) / n,
        mean_citation_precision=sum(m.citation_precision for m in task_metrics) / n,
        mean_citation_recall=sum(m.citation_recall for m in task_metrics) / n,
        total_tokens=total_toks,
        mean_tokens_per_task=mean_tokens,
        total_llm_calls=sum(m.llm_calls for m in task_metrics),
        total_retrieval_calls=sum(m.retrieval_calls for m in task_metrics),
        latency_p50=_percentile(latencies, 50),
        latency_p95=_percentile(latencies, 95),
        latency_mean=sum(latencies) / n,
        cost_normalized_accuracy=mean_acc / (mean_tokens / 1000.0) if mean_tokens > 0 else 0.0,
    )
