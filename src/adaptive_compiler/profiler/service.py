"""Unified task profiling service.

Orchestrates fast heuristics and model-assisted classification to produce a TaskProfile.
"""

from __future__ import annotations

from typing import Any

from adaptive_compiler.adapters.llm import LLMGateway
from adaptive_compiler.domain.enums import RetrievalNeed, TaskType
from adaptive_compiler.domain.models import Budget, TaskProfile
from adaptive_compiler.profiler.classifier import TaskClassifier
from adaptive_compiler.profiler.heuristic import apply_heuristics


def allocate_budget(
    task_type: TaskType,
    complexity_score: float,
    retrieval_need: RetrievalNeed,
    user_constraints: dict[str, Any] | None = None,
) -> Budget:
    """Compute bounded resource allocation based on task profile and user constraints."""
    # Base profiles per task type
    base_budgets: dict[TaskType, dict[str, Any]] = {
        TaskType.DIRECT_QA: {
            "max_tokens": 1024,
            "max_llm_calls": 1,
            "max_retrieval_rounds": 0,
            "timeout_seconds": 15.0,
        },
        TaskType.REASONING: {
            "max_tokens": 4096,
            "max_llm_calls": 4,
            "max_retrieval_rounds": 0,
            "timeout_seconds": 60.0,
        },
        TaskType.KNOWLEDGE_RETRIEVAL: {
            "max_tokens": 4096,
            "max_llm_calls": 4,
            "max_retrieval_rounds": 2,
            "timeout_seconds": 45.0,
        },
        TaskType.MULTI_HOP: {
            "max_tokens": 8192,
            "max_llm_calls": 6,
            "max_retrieval_rounds": 3,
            "timeout_seconds": 90.0,
        },
        TaskType.CODE_MATH: {
            "max_tokens": 4096,
            "max_llm_calls": 3,
            "max_retrieval_rounds": 0,
            "timeout_seconds": 45.0,
        },
        TaskType.TOOL_ASSISTED: {
            "max_tokens": 4096,
            "max_llm_calls": 5,
            "max_retrieval_rounds": 1,
            "timeout_seconds": 60.0,
        },
    }

    config = dict(base_budgets.get(task_type, base_budgets[TaskType.DIRECT_QA]))

    # Scale tokens with complexity
    scaled_tokens = int(config["max_tokens"] * (0.8 + 0.4 * complexity_score))
    config["max_tokens"] = max(512, scaled_tokens)

    # Retrieval rounds alignment with retrieval need
    if retrieval_need == RetrievalNeed.NONE:
        config["max_retrieval_rounds"] = 0
    elif retrieval_need == RetrievalNeed.MANDATORY:
        config["max_retrieval_rounds"] = max(1, config["max_retrieval_rounds"])

    # Apply explicit user constraints overrides if provided
    if user_constraints:
        if "max_tokens" in user_constraints:
            config["max_tokens"] = int(user_constraints["max_tokens"])
        if "max_llm_calls" in user_constraints:
            config["max_llm_calls"] = int(user_constraints["max_llm_calls"])
        if "max_retrieval_rounds" in user_constraints:
            config["max_retrieval_rounds"] = int(user_constraints["max_retrieval_rounds"])
        if "timeout_seconds" in user_constraints:
            config["timeout_seconds"] = float(user_constraints["timeout_seconds"])

    return Budget(
        max_tokens=config["max_tokens"],
        max_llm_calls=config["max_llm_calls"],
        max_retrieval_rounds=config["max_retrieval_rounds"],
        timeout_seconds=config["timeout_seconds"],
    )


class TaskProfiler:
    """Unified dual-path task profiler service."""

    def __init__(
        self,
        llm_gateway: LLMGateway | None = None,
        *,
        enable_heuristic_fastpath: bool = True,
    ) -> None:
        self._classifier = TaskClassifier(llm_gateway)
        self._enable_heuristic_fastpath = enable_heuristic_fastpath

    async def profile(
        self,
        raw_task: str,
        attached_documents: list[str] | None = None,
        user_constraints: dict[str, Any] | None = None,
        enable_heuristic_fastpath: bool | None = None,
    ) -> TaskProfile:
        """Profile a task using fast heuristics with classifier fallback."""
        metadata: dict[str, Any] = {}
        use_fastpath = (
            self._enable_heuristic_fastpath
            if enable_heuristic_fastpath is None
            else enable_heuristic_fastpath
        )

        # 1. Fast heuristic check (< 5ms) when fastpath is enabled
        if use_fastpath:
            heuristic_res = apply_heuristics(
                raw_task=raw_task,
                attached_documents=attached_documents,
            )
        else:
            from adaptive_compiler.profiler.heuristic import HeuristicResult
            heuristic_res = HeuristicResult(matched=False)

        if heuristic_res.matched and heuristic_res.task_type is not None:
            task_type = heuristic_res.task_type
            complexity_score = heuristic_res.complexity_score
            uncertainty_score = heuristic_res.uncertainty_score
            freshness_needed = heuristic_res.knowledge_freshness_needed
            retrieval_need = heuristic_res.retrieval_need
            metadata["profiling_path"] = "heuristic"
            metadata["heuristic_reasons"] = heuristic_res.reasons
            if heuristic_res.route is not None:
                metadata["route"] = heuristic_res.route
        else:
            # 2. Model-assisted fallback
            cls_out = await self._classifier.classify(
                raw_task=raw_task,
                attached_documents=attached_documents,
                user_constraints=user_constraints,
            )
            task_type = cls_out.task_type
            complexity_score = cls_out.complexity_score
            uncertainty_score = cls_out.uncertainty_score
            freshness_needed = cls_out.knowledge_freshness_needed or heuristic_res.knowledge_freshness_needed
            retrieval_need = cls_out.retrieval_need
            metadata["profiling_path"] = "model_assisted"
            metadata["rationale"] = cls_out.rationale

        # 3. Dynamic budget allocation
        budget = allocate_budget(
            task_type=task_type,
            complexity_score=complexity_score,
            retrieval_need=retrieval_need,
            user_constraints=user_constraints,
        )

        metadata["complexity"] = (
            "LOW" if complexity_score < 0.3 else ("MEDIUM" if complexity_score < 0.7 else "HIGH")
        )
        if retrieval_need == RetrievalNeed.NONE:
            metadata["retrieval_strategy"] = "NO_RETRIEVAL"
        if "route" not in metadata and task_type == TaskType.DIRECT_QA and retrieval_need == RetrievalNeed.NONE and complexity_score < 0.3:
            metadata["route"] = "DIRECT"

        if attached_documents:
            metadata["attached_documents"] = attached_documents

        return TaskProfile(
            raw_task=raw_task,
            task_type=task_type,
            complexity_score=complexity_score,
            uncertainty_score=uncertainty_score,
            knowledge_freshness_needed=freshness_needed,
            retrieval_need=retrieval_need,
            budget_allocation=budget,
            metadata=metadata,
        )
