"""RAG Query Planner: multi-query generation, rewriting, and multi-hop decomposition.

Produces QueryPlan objects consumed by the RAGController for routing decisions.
All LLM calls use complete_structured() for validated JSON output.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from adaptive_compiler.adapters.llm import LLMConfig, LLMGateway, compute_node_num_ctx
from adaptive_compiler.domain.enums import NodeType, RetrievalRoute
from adaptive_compiler.domain.rag_models import QueryPlan

# ---------------------------------------------------------------------------
# Structured LLM output schemas
# ---------------------------------------------------------------------------


class _MultiQueryOutput(BaseModel):
    """LLM output: a list of query variations."""

    queries: list[str] = Field(min_length=1)


class _RewriteOutput(BaseModel):
    """LLM output: a single rewritten query."""

    rewritten_query: str


class _DecomposeOutput(BaseModel):
    """LLM output: ordered list of sub-queries for multi-hop reasoning."""

    sub_queries: list[str] = Field(min_length=1)


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

_MULTI_QUERY_SYSTEM = (
    "You are a query diversification expert. Given a user query, generate "
    "{n} semantically diverse variations that cover different angles, phrasings, "
    "and aspects of the same information need.\n"
    'Return JSON: {{"queries": ["...", ...]}}.\n'
    "Do NOT number the queries. Each variation must be a standalone question."
)

_REWRITE_SYSTEM = (
    "You are a query rewriting assistant. Given a user query and optional context, "
    "rewrite the query to be more specific, unambiguous, and retrieval-friendly. "
    'Return JSON: {{"rewritten_query": "..."}}.'
)

_DECOMPOSE_SYSTEM = (
    "You are a multi-hop query decomposition specialist. Given a complex question "
    "that requires information from multiple sources, break it into an ordered list "
    "of simpler sub-questions. Each sub-question should be independently answerable "
    "and together they should fully address the original question. "
    'Return JSON: {{"sub_queries": ["step 1 question", "step 2 question", ...]}}.'
)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class QueryPlanner:
    """LLM-driven query planner for multi-query, rewrite, and decomposition tasks."""

    def __init__(
        self,
        gateway: LLMGateway,
        multi_query_temperature: float = 0.7,
        structured_temperature: float = 0.0,
        max_queries: int = 5,
        min_queries: int = 3,
    ) -> None:
        self._gateway = gateway
        self._mq_temp = multi_query_temperature
        self._struct_temp = structured_temperature
        self._max_queries = max_queries
        self._min_queries = min_queries

    async def generate_multi_query(
        self,
        query: str,
        n: int | None = None,
    ) -> list[str]:
        """Generate n diverse query variations for maximum recall.

        n defaults to min_queries if not specified. Clipped to range.
        """
        n = max(self._min_queries, min(self._max_queries, n or self._min_queries))
        cfg = LLMConfig(temperature=self._mq_temp, num_ctx=compute_node_num_ctx(NodeType.QUERY_REWRITE))
        system = _MULTI_QUERY_SYSTEM.format(n=n)
        result: _MultiQueryOutput = await self._gateway.complete_structured(
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": f"Query: {query}"},
            ],
            schema=_MultiQueryOutput,
            config=cfg,
        )
        queries = result.queries[: self._max_queries]
        # Always include the original query
        all_queries = [query] + [q for q in queries if q != query]
        return all_queries[: self._max_queries]

    async def rewrite_query(
        self,
        query: str,
        context: str = "",
    ) -> str:
        """Rewrite a query to be more specific and retrieval-friendly."""
        cfg = LLMConfig(temperature=self._struct_temp, num_ctx=compute_node_num_ctx(NodeType.QUERY_REWRITE))
        user_msg = f"Query: {query}"
        if context:
            user_msg += f"\nContext: {context}"
        result: _RewriteOutput = await self._gateway.complete_structured(
            messages=[
                {"role": "system", "content": _REWRITE_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            schema=_RewriteOutput,
            config=cfg,
        )
        return result.rewritten_query.strip() or query

    async def decompose_multi_hop(self, query: str) -> list[str]:
        """Break a complex multi-hop query into ordered sub-questions."""
        cfg = LLMConfig(temperature=self._struct_temp, num_ctx=compute_node_num_ctx(NodeType.QUERY_REWRITE))
        result: _DecomposeOutput = await self._gateway.complete_structured(
            messages=[
                {"role": "system", "content": _DECOMPOSE_SYSTEM},
                {"role": "user", "content": f"Question: {query}"},
            ],
            schema=_DecomposeOutput,
            config=cfg,
        )
        sub_queries = result.sub_queries
        return sub_queries if sub_queries else [query]

    async def build_plan(
        self,
        task_id: str,
        query: str,
        route: RetrievalRoute,
        max_rounds: int = 3,
        context: str = "",
    ) -> QueryPlan:
        """Build a complete QueryPlan for the given route.

        - NO_RETRIEVAL / SINGLE_RETRIEVAL: plan contains the original query.
        - MULTI_QUERY: generates n diverse query variants.
        - DECOMPOSED_RETRIEVAL: decomposes into ordered sub-queries.
        """
        if route == RetrievalRoute.NO_RETRIEVAL:
            sub_queries = [query]
        elif route == RetrievalRoute.SINGLE_RETRIEVAL:
            rewritten = await self.rewrite_query(query, context=context)
            sub_queries = [rewritten]
        elif route == RetrievalRoute.MULTI_QUERY:
            sub_queries = await self.generate_multi_query(query)
        else:  # DECOMPOSED_RETRIEVAL
            sub_queries = await self.decompose_multi_hop(query)

        return QueryPlan(
            task_id=task_id,
            retrieval_route=route,
            sub_queries=sub_queries,
            step_index=0,
            max_rounds=max_rounds,
        )
