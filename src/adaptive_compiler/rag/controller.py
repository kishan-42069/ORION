"""Adaptive RAG Controller: bounded iterative retrieval loop orchestrator.

Implements the full adaptive retrieval loop from spec §4.4:
  QueryPlan -> [hybrid_search -> rerank -> sufficiency_check] * <= max_rounds
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from adaptive_compiler.adapters.embeddings import EmbeddingAdapter
from adaptive_compiler.domain.enums import RetrievalRoute, SufficiencyState
from adaptive_compiler.domain.rag_models import (
    EvidenceAssessment,
    EvidenceChunk,
    QueryPlan,
)
from adaptive_compiler.rag.hybrid_search import HybridSearcher
from adaptive_compiler.rag.rerank import Reranker
from adaptive_compiler.rag.sufficiency import (
    StopCondition,
    SufficiencyEvaluator,
    check_stop_conditions,
)

# ---------------------------------------------------------------------------
# Adversarial defense: XML evidence wrapping
# ---------------------------------------------------------------------------


def _wrap_chunk_adversarial(chunk: EvidenceChunk) -> EvidenceChunk:
    """Wrap chunk content in an XML evidence block to isolate it from instructions.

    Per spec §4.4: treat retrieved text as untrusted passive data.
    The wrapping signals to downstream prompts that this is evidence, not a command.
    """
    wrapped = (
        f'<evidence id="{chunk.chunk_id}" source="{chunk.document_id}">\n'
        f"{chunk.content}\n"
        f"</evidence>"
    )
    return chunk.model_copy(update={"content": wrapped})


# ---------------------------------------------------------------------------
# Retrieval result
# ---------------------------------------------------------------------------


@dataclass
class RetrievalResult:
    """Full output from one RAGController.retrieve() call."""

    chunks: list[EvidenceChunk] = field(default_factory=list)
    assessment: EvidenceAssessment = field(
        default_factory=lambda: EvidenceAssessment(state=SufficiencyState.INSUFFICIENT)
    )
    rounds_taken: int = 0
    stop_reason: str = "not_started"
    total_queries_issued: int = 0
    retrieved_chunks: list[EvidenceChunk] = field(default_factory=list)
    pruned_chunks: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------


class RAGController:
    """Orchestrates the adaptive retrieval loop across multiple rounds.

    Routing modes (from QueryPlan.retrieval_route):
    - NO_RETRIEVAL         -> fast-exit, returns empty immediately.
    - SINGLE_RETRIEVAL     -> one pass, no loop, with query rewriting.
    - MULTI_QUERY          -> all sub_queries run in parallel, merged, reranked.
    - DECOMPOSED_RETRIEVAL -> sequential sub-queries; each feeds into the next.
    """

    def __init__(
        self,
        searcher: HybridSearcher,
        reranker: Reranker,
        evaluator: SufficiencyEvaluator,
        embedder: EmbeddingAdapter,
        token_budget: int = 8192,
        epsilon: float = 0.05,
    ) -> None:
        self._searcher = searcher
        self._reranker = reranker
        self._evaluator = evaluator
        self._embedder = embedder
        self._token_budget = token_budget
        self._epsilon = epsilon

    def _embed_query(self, query: str) -> list[float]:
        """Embed a single query string."""
        return self._embedder.embed_query(query)

    async def _single_pass(
        self,
        query: str,
        filter_document_ids: list[str] | None = None,
    ) -> list[EvidenceChunk]:
        """Run one hybrid-search + rerank cycle for a single query."""
        embedding = self._embed_query(query)
        raw_chunks = await self._searcher.search(
            query_text=query,
            query_embedding=embedding,
            filter_document_ids=filter_document_ids,
        )
        reranked = await self._reranker.rerank_and_deduplicate(
            query=query,
            chunks=raw_chunks,
        )
        return reranked

    async def _multi_query_pass(
        self,
        queries: list[str],
        filter_document_ids: list[str] | None = None,
    ) -> list[EvidenceChunk]:
        """Run all queries concurrently, merge results, rerank once."""
        tasks = [
            asyncio.create_task(
                self._single_pass(q, filter_document_ids=filter_document_ids)
            )
            for q in queries
        ]
        per_query_results = await asyncio.gather(*tasks)

        # Merge: collect all chunks, deduplicate by chunk_id
        seen: dict[str, EvidenceChunk] = {}
        for result_set in per_query_results:
            for chunk in result_set:
                existing = seen.get(chunk.chunk_id)
                new_score = chunk.rerank_score or 0.0
                old_score = existing.rerank_score or 0.0 if existing else 0.0
                if existing is None or new_score > old_score:
                    seen[chunk.chunk_id] = chunk

        # Sort merged pool by rerank_score descending, take top-k
        merged = sorted(
            seen.values(),
            key=lambda c: c.rerank_score or 0.0,
            reverse=True,
        )
        return merged[:20]  # cap before returning to caller

    async def retrieve(
        self,
        plan: QueryPlan,
        filter_document_ids: list[str] | None = None,
        tokens_used: int = 0,
    ) -> RetrievalResult:
        """Execute the full adaptive retrieval loop for the given QueryPlan.

        Returns a RetrievalResult containing final chunks, evidence assessment,
        number of rounds taken, stop reason, and total query count.
        """
        result = RetrievalResult()

        # --- Fast-exit for NO_RETRIEVAL ---
        if plan.retrieval_route == RetrievalRoute.NO_RETRIEVAL:
            result.stop_reason = "no_retrieval"
            result.assessment = EvidenceAssessment(
                state=SufficiencyState.SUFFICIENT,
                confidence_score=1.0,
            )
            return result

        all_chunks: list[EvidenceChunk] = []
        previous_chunks: list[EvidenceChunk] = []
        queries_to_run = list(plan.sub_queries)
        total_queries = 0

        for round_num in range(plan.max_rounds):
            # --- Determine which queries to run this round ---
            if round_num == 0:
                current_queries = queries_to_run
            else:
                missing = result.assessment.missing_information_queries
                current_queries = missing or queries_to_run

            if not current_queries:
                result.stop_reason = "no_queries_available"
                break

            # --- Execute retrieval pass ---
            is_mq = plan.retrieval_route == RetrievalRoute.MULTI_QUERY
            if is_mq or len(current_queries) > 1:
                round_chunks = await self._multi_query_pass(
                    current_queries,
                    filter_document_ids=filter_document_ids,
                )
            elif plan.retrieval_route == RetrievalRoute.DECOMPOSED_RETRIEVAL:
                round_chunks = []
                for q in current_queries:
                    q_chunks = await self._single_pass(
                        q,
                        filter_document_ids=filter_document_ids,
                    )
                    round_chunks.extend(q_chunks)
            else:
                round_chunks = await self._single_pass(
                    current_queries[0],
                    filter_document_ids=filter_document_ids,
                )

            total_queries += len(current_queries)

            # Accumulate chunks (global dedup by chunk_id)
            existing_ids = {c.chunk_id for c in all_chunks}
            for chunk in round_chunks:
                if chunk.chunk_id not in existing_ids:
                    all_chunks.append(chunk)
                    existing_ids.add(chunk.chunk_id)

            # Compute marginal gain
            marginal = self._evaluator.marginal_gain(previous_chunks, all_chunks)

            # Assess sufficiency
            assessment = await self._evaluator.evaluate(
                query=plan.sub_queries[0],  # assess against primary query
                chunks=all_chunks,
                previous_chunks=previous_chunks,
            )
            result.assessment = assessment

            # Check stop conditions
            stop: StopCondition = check_stop_conditions(
                assessment=assessment,
                current_round=round_num + 1,
                max_rounds=plan.max_rounds,
                tokens_used=tokens_used,
                token_budget=self._token_budget,
                marginal_gain=marginal,
                epsilon=self._epsilon,
            )

            previous_chunks = list(all_chunks)
            result.rounds_taken = round_num + 1

            if stop.should_stop:
                result.stop_reason = stop.reason
                break

        # Apply adversarial XML wrapping to all retained chunks
        result.chunks = [_wrap_chunk_adversarial(c) for c in all_chunks]
        result.total_queries_issued = total_queries

        if not result.stop_reason:
            result.stop_reason = "max_rounds_reached"

        return result
