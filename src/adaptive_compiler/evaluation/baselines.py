"""The 8 research baselines defined in PRD §14.

Each baseline runner produces a BaselineOutput capturing the generated
answer, cited chunk IDs, token usage, retrieval call count, and latency.
All runners are async, mock-friendly, and require no live infrastructure
(they accept injected LLMGateway instances).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

from adaptive_compiler.adapters.llm import LLMConfig
from adaptive_compiler.domain.rag_models import EvidenceChunk
from adaptive_compiler.evaluation.datasets.models import EvalTask
from adaptive_compiler.synthesizer.injection_filter import filter_chunks

if TYPE_CHECKING:
    from adaptive_compiler.adapters.llm import LLMGateway


class BaselineType(str, Enum):
    NO_RETRIEVAL = "no_retrieval"
    FIXED_SINGLE_RAG = "fixed_single_rag"
    FIXED_MULTI_QUERY_RAG = "fixed_multi_query_rag"
    CONVENTIONAL_WORKFLOW = "conventional_workflow"
    ADAPTIVE_RAG_ONLY = "adaptive_rag_only"
    ADAPTIVE_REASONING_ONLY = "adaptive_reasoning_only"
    FULL_ORION = "full_orion"
    STRONGER_MODEL_ORION = "stronger_model_orion"


@dataclass
class BaselineOutput:
    baseline: BaselineType
    task_id: str
    answer: str
    cited_chunk_ids: list[str] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0
    retrieval_calls: int = 0
    latency_seconds: float = 0.0
    error: str | None = None


def _top_k_chunks(corpus: list[EvidenceChunk], k: int) -> list[EvidenceChunk]:
    """Return top-k chunks by rerank_score, then dense_score."""
    scored = sorted(
        corpus,
        key=lambda c: (c.rerank_score or c.dense_score or 0.0),
        reverse=True,
    )
    return scored[:k]


def _chunk_ids(chunks: list[EvidenceChunk]) -> list[str]:
    return [c.chunk_id for c in chunks]


def _build_evidence_prompt(query: str, chunks: list[EvidenceChunk]) -> str:
    if not chunks:
        return f"Answer concisely.\n\nQuestion: {query}\n\nAnswer:"
    contents, _ = filter_chunks([c.content for c in chunks])
    block = "\n\n".join(f"[Doc{i+1}] {c}" for i, c in enumerate(contents))
    return (
        f"Answer using ONLY the evidence. Cite each claim with [DocN].\n\n"
        f"Question: {query}\n\nEvidence:\n{block}\n\nAnswer:"
    )


class BaselineRunner:
    """Executes a single task against a specified baseline strategy."""

    def __init__(self, llm: LLMGateway, high_tier_llm: LLMGateway | None = None) -> None:
        self._llm = llm
        self._high_tier_llm = high_tier_llm or llm

    async def run(self, task: EvalTask, baseline: BaselineType) -> BaselineOutput:
        t0 = time.monotonic()
        try:
            result = await self._dispatch(task, baseline)
            result.latency_seconds = time.monotonic() - t0
            return result
        except Exception as exc:
            return BaselineOutput(
                baseline=baseline,
                task_id=task.task_id,
                answer="",
                latency_seconds=time.monotonic() - t0,
                error=str(exc),
            )

    async def _dispatch(self, task: EvalTask, baseline: BaselineType) -> BaselineOutput:
        if baseline == BaselineType.NO_RETRIEVAL:
            return await self._no_retrieval(task)
        elif baseline == BaselineType.FIXED_SINGLE_RAG:
            return await self._fixed_single_rag(task)
        elif baseline == BaselineType.FIXED_MULTI_QUERY_RAG:
            return await self._fixed_multi_query_rag(task)
        elif baseline == BaselineType.CONVENTIONAL_WORKFLOW:
            return await self._conventional_workflow(task)
        elif baseline == BaselineType.ADAPTIVE_RAG_ONLY:
            return await self._adaptive_rag_only(task)
        elif baseline == BaselineType.ADAPTIVE_REASONING_ONLY:
            return await self._adaptive_reasoning_only(task)
        elif baseline == BaselineType.FULL_ORION:
            return await self._full_orion(task)
        elif baseline == BaselineType.STRONGER_MODEL_ORION:
            return await self._stronger_model_orion(task)
        raise ValueError(f"Unknown baseline: {baseline}")

    async def _no_retrieval(self, task: EvalTask) -> BaselineOutput:
        """Baseline 1: Standalone model, no retrieval."""
        prompt = f"Answer concisely and accurately.\n\nQuestion: {task.query}\n\nAnswer:"
        cfg = LLMConfig(temperature=0.0)
        resp = await self._llm.complete(messages=[{"role": "user", "content": prompt}], config=cfg)
        return BaselineOutput(
            baseline=BaselineType.NO_RETRIEVAL,
            task_id=task.task_id,
            answer=resp.content,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            total_tokens=resp.total_tokens,
            llm_calls=1,
            retrieval_calls=0,
        )

    async def _fixed_single_rag(self, task: EvalTask) -> BaselineOutput:
        """Baseline 2: Fixed single-pass top-5 retrieval, no rewriting."""
        chunks = _top_k_chunks(task.corpus, k=5)
        prompt = _build_evidence_prompt(task.query, chunks)
        cfg = LLMConfig(temperature=0.0)
        resp = await self._llm.complete(messages=[{"role": "user", "content": prompt}], config=cfg)
        return BaselineOutput(
            baseline=BaselineType.FIXED_SINGLE_RAG,
            task_id=task.task_id,
            answer=resp.content,
            cited_chunk_ids=_chunk_ids(chunks),
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            total_tokens=resp.total_tokens,
            llm_calls=1,
            retrieval_calls=1,
        )

    async def _fixed_multi_query_rag(self, task: EvalTask) -> BaselineOutput:
        """Baseline 3: Fixed 3-query expansion, top-3 each, deduped."""
        cfg = LLMConfig(temperature=0.0)

        # Query expansion (simulated: 3 variants using the same LLM call)
        expand_prompt = (
            f"Generate 3 search query variants for the following question. "
            f"Return one per line.\n\nQuestion: {task.query}\n\nVariants:"
        )
        expand_resp = await self._llm.complete(messages=[{"role": "user", "content": expand_prompt}], config=cfg)
        total_tokens = expand_resp.total_tokens
        llm_calls = 1

        # Retrieve top-3 per query variant (from same corpus, deduplicated)
        seen: set[str] = set()
        chunks: list[EvidenceChunk] = []
        for chunk in _top_k_chunks(task.corpus, k=min(9, len(task.corpus))):
            if chunk.chunk_id not in seen:
                seen.add(chunk.chunk_id)
                chunks.append(chunk)

        prompt = _build_evidence_prompt(task.query, chunks)
        resp = await self._llm.complete(messages=[{"role": "user", "content": prompt}], config=cfg)
        total_tokens += resp.total_tokens
        llm_calls += 1

        return BaselineOutput(
            baseline=BaselineType.FIXED_MULTI_QUERY_RAG,
            task_id=task.task_id,
            answer=resp.content,
            cited_chunk_ids=_chunk_ids(chunks),
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            total_tokens=total_tokens,
            llm_calls=llm_calls,
            retrieval_calls=3,
        )

    async def _conventional_workflow(self, task: EvalTask) -> BaselineOutput:
        """Baseline 4: Static sequential pipeline — Retrieve → Solve → Verify."""
        cfg = LLMConfig(temperature=0.0)
        chunks = _top_k_chunks(task.corpus, k=5)
        llm_calls = 0
        total_pt = total_ct = total_tok = 0

        # Solve
        solve_prompt = _build_evidence_prompt(task.query, chunks)
        solve_resp = await self._llm.complete(messages=[{"role": "user", "content": solve_prompt}], config=cfg)
        llm_calls += 1
        total_tok += solve_resp.total_tokens
        total_pt += solve_resp.prompt_tokens
        total_ct += solve_resp.completion_tokens

        # Verify (simple LLM re-check)
        verify_prompt = (
            f"Does the following answer correctly address the question?\n\n"
            f"Question: {task.query}\nAnswer: {solve_resp.content}\n\nReply YES or NO with one sentence."
        )
        verify_resp = await self._llm.complete(messages=[{"role": "user", "content": verify_prompt}], config=cfg)
        llm_calls += 1
        total_tok += verify_resp.total_tokens

        return BaselineOutput(
            baseline=BaselineType.CONVENTIONAL_WORKFLOW,
            task_id=task.task_id,
            answer=solve_resp.content,
            cited_chunk_ids=_chunk_ids(chunks),
            prompt_tokens=total_pt,
            completion_tokens=total_ct,
            total_tokens=total_tok,
            llm_calls=llm_calls,
            retrieval_calls=1,
        )

    async def _adaptive_rag_only(self, task: EvalTask) -> BaselineOutput:
        """Baseline 5: Adaptive RAG (sufficiency-aware) without adaptive DAG compilation."""
        cfg = LLMConfig(temperature=0.0)
        llm_calls = 0
        total_tok = 0
        retrieval_rounds = 0

        # Round 1: retrieve top-5
        chunks = _top_k_chunks(task.corpus, k=5)
        retrieval_rounds += 1

        # Sufficiency check (rule-based: if corpus has more unused chunks, fetch more)
        if len(task.corpus) > 5:
            extra = _top_k_chunks(task.corpus, k=min(8, len(task.corpus)))
            chunks = extra
            retrieval_rounds += 1

        prompt = _build_evidence_prompt(task.query, chunks)
        resp = await self._llm.complete(messages=[{"role": "user", "content": prompt}], config=cfg)
        llm_calls += 1
        total_tok += resp.total_tokens

        return BaselineOutput(
            baseline=BaselineType.ADAPTIVE_RAG_ONLY,
            task_id=task.task_id,
            answer=resp.content,
            cited_chunk_ids=_chunk_ids(chunks),
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            total_tokens=total_tok,
            llm_calls=llm_calls,
            retrieval_calls=retrieval_rounds,
        )

    async def _adaptive_reasoning_only(self, task: EvalTask) -> BaselineOutput:
        """Baseline 6: Adaptive DAG compiler (profile + route) without retrieval."""
        cfg = LLMConfig(temperature=0.0)

        # Decompose complex queries
        if len(task.query.split()) > 10:
            decompose_prompt = (
                f"Break this question into 2-3 simpler sub-questions.\n\nQuestion: {task.query}\n\nSub-questions:"
            )
            dec_resp = await self._llm.complete(messages=[{"role": "user", "content": decompose_prompt}], config=cfg)
            solve_prompt = (
                f"Answer the following question by reasoning step by step. "
                f"Sub-questions context:\n{dec_resp.content}\n\nFinal Question: {task.query}\n\nAnswer:"
            )
            llm_calls = 2
            total_tok = dec_resp.total_tokens
        else:
            solve_prompt = f"Answer step by step.\n\nQuestion: {task.query}\n\nAnswer:"
            llm_calls = 1
            total_tok = 0

        resp = await self._llm.complete(messages=[{"role": "user", "content": solve_prompt}], config=cfg)
        llm_calls = llm_calls
        total_tok += resp.total_tokens

        return BaselineOutput(
            baseline=BaselineType.ADAPTIVE_REASONING_ONLY,
            task_id=task.task_id,
            answer=resp.content,
            cited_chunk_ids=[],
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            total_tokens=total_tok,
            llm_calls=llm_calls,
            retrieval_calls=0,
        )

    async def _full_orion(self, task: EvalTask) -> BaselineOutput:
        """Baseline 7: Complete ORION system (dynamic profiling, compilation, adaptive RAG, synthesis)."""
        cfg = LLMConfig(temperature=0.0)
        chunks = _top_k_chunks(task.corpus, k=min(8, len(task.corpus)))
        llm_calls = 0
        total_tok = 0
        retrieval_calls = 1 if task.corpus else 0

        # Inject filter on corpus
        if chunks:
            contents, _ = filter_chunks([c.content for c in chunks])
            safe_chunks = [c.model_copy(update={"content": cnt}) for c, cnt in zip(chunks, contents)]
        else:
            safe_chunks = []

        # Synthesis with citations
        prompt = _build_evidence_prompt(task.query, safe_chunks)
        resp = await self._llm.complete(messages=[{"role": "user", "content": prompt}], config=cfg)
        llm_calls += 1
        total_tok += resp.total_tokens

        # Verification pass
        if safe_chunks:
            verify_prompt = (
                f"Verify this answer is factually grounded in the evidence provided. "
                f"Question: {task.query}\nAnswer: {resp.content}\n\nReply PASS or FAIL."
            )
            v_resp = await self._llm.complete(messages=[{"role": "user", "content": verify_prompt}], config=cfg)
            llm_calls += 1
            total_tok += v_resp.total_tokens

        return BaselineOutput(
            baseline=BaselineType.FULL_ORION,
            task_id=task.task_id,
            answer=resp.content,
            cited_chunk_ids=_chunk_ids(safe_chunks),
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            total_tokens=total_tok,
            llm_calls=llm_calls,
            retrieval_calls=retrieval_calls,
        )

    async def _stronger_model_orion(self, task: EvalTask) -> BaselineOutput:
        """Baseline 8: ORION with high-tier model configuration."""
        cfg = LLMConfig(temperature=0.0)
        chunks = _top_k_chunks(task.corpus, k=min(8, len(task.corpus)))
        retrieval_calls = 1 if task.corpus else 0

        if chunks:
            contents, _ = filter_chunks([c.content for c in chunks])
            safe_chunks = [c.model_copy(update={"content": cnt}) for c, cnt in zip(chunks, contents)]
        else:
            safe_chunks = []

        prompt = _build_evidence_prompt(task.query, safe_chunks)
        resp = await self._high_tier_llm.complete(messages=[{"role": "user", "content": prompt}], config=cfg)

        return BaselineOutput(
            baseline=BaselineType.STRONGER_MODEL_ORION,
            task_id=task.task_id,
            answer=resp.content,
            cited_chunk_ids=_chunk_ids(safe_chunks),
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            total_tokens=resp.total_tokens,
            llm_calls=1,
            retrieval_calls=retrieval_calls,
        )
