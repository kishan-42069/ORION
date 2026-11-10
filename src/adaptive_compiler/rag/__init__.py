"""Adaptive RAG subsystem.

Provides document ingestion, concurrent hybrid search with Reciprocal Rank
Fusion, cross-encoder reranking, query planning, evidence sufficiency evaluation,
and bounded iterative retrieval orchestration.
"""

from adaptive_compiler.rag.controller import RAGController, RetrievalResult
from adaptive_compiler.rag.hybrid_search import HybridSearcher
from adaptive_compiler.rag.ingestion import (
    ChunkConfig,
    ingest_document,
    ingest_text,
)
from adaptive_compiler.rag.query_planner import QueryPlanner
from adaptive_compiler.rag.rerank import Reranker, deduplicate
from adaptive_compiler.rag.sufficiency import (
    StopCondition,
    SufficiencyEvaluator,
    check_stop_conditions,
)

__all__ = [
    "ChunkConfig",
    "HybridSearcher",
    "QueryPlanner",
    "RAGController",
    "Reranker",
    "RetrievalResult",
    "StopCondition",
    "SufficiencyEvaluator",
    "check_stop_conditions",
    "deduplicate",
    "ingest_document",
    "ingest_text",
]
