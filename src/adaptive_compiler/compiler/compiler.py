"""Reasoning Compiler: maps TaskProfile -> ExecutionGraph.

Routes each TaskProfile to one of the four concrete DAG topologies based on
task type, complexity, and retrieval need.
"""

from __future__ import annotations

from adaptive_compiler.compiler.strategies import (
    build_adaptive_rag_path,
    build_direct_path,
    build_hybrid_decomposed_path,
    build_rag_fast_path,
    build_reasoning_chain_path,
    build_reasoning_fast_path,
)
from adaptive_compiler.domain.enums import RetrievalNeed, TaskType
from adaptive_compiler.domain.models import TaskProfile
from adaptive_compiler.runtime.graph import DAG


class ReasoningCompiler:
    """Maps a TaskProfile to a concrete, fully-budgeted ExecutionGraph (DAG)."""

    def compile(self, profile: TaskProfile) -> DAG:
        """Select and build the appropriate DAG topology for this profile."""
        return _route(profile)


def _route(profile: TaskProfile) -> DAG:
    """Pure routing function: TaskProfile -> DAG topology."""
    task_type = profile.task_type
    retrieval_need = profile.retrieval_need
    complexity = profile.complexity_score

    # Strategy 1 — Direct Path
    # Low-complexity or fast-path tasks with no retrieval needed answered inline.
    if retrieval_need == RetrievalNeed.NONE and (
        profile.metadata.get("route") == "DIRECT"
        or (task_type == TaskType.DIRECT_QA and complexity < 0.3)
    ):
        return build_direct_path(profile)

    # Strategy 1b — Fast Reasoning Path (2-node SOLVE -> DETERMINISTIC_VERIFY)
    if (
        retrieval_need == RetrievalNeed.NONE
        and profile.metadata.get("route") == "REASONING_FAST"
    ):
        return build_reasoning_fast_path(profile)

    # Strategy 2 — Reasoning-Only Path
    # Complex reasoning, algorithms, or math without knowledge gaps.
    if task_type in (TaskType.REASONING, TaskType.CODE_MATH) and retrieval_need == RetrievalNeed.NONE:
        return build_reasoning_chain_path(profile)

    # Strategy 4 — Hybrid Decomposed Path (checked before pure RAG)
    # Multi-hop or tool-assisted tasks requiring parallel reasoning + retrieval branches.
    if task_type in (TaskType.MULTI_HOP, TaskType.TOOL_ASSISTED):
        return build_hybrid_decomposed_path(profile)

    # Strategy 3a — Streamlined 4-node RAG Path (document/section queries)
    if profile.metadata.get("route") == "RAG_FAST":
        return build_rag_fast_path(profile)

    # Strategy 3 — Adaptive RAG Path
    # Knowledge-intensive queries or freshness-sensitive lookups.
    if task_type == TaskType.KNOWLEDGE_RETRIEVAL or retrieval_need == RetrievalNeed.MANDATORY:
        return build_adaptive_rag_path(profile)

    # Default fallback: escalate to reasoning chain if ambiguous and complex,
    # or direct if simple and uncertain.
    if complexity >= 0.5 or retrieval_need == RetrievalNeed.OPTIONAL:
        return build_reasoning_chain_path(profile)

    return build_direct_path(profile)
