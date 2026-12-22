"""Thread-safe in-memory hybrid document store and RAG controller.

Provides BM25 + exact section/heading matching, relative-score pruning, and
retrieved-vs-injected tracking for uploaded/ingested documents.
"""

from __future__ import annotations

import json
import math
import re
import threading
from collections import Counter
from pathlib import Path
from typing import Any

from adaptive_compiler.domain.enums import RetrievalRoute, SufficiencyState
from adaptive_compiler.domain.rag_models import (
    EvidenceAssessment,
    EvidenceChunk,
    QueryPlan,
)
from adaptive_compiler.rag.controller import RetrievalResult
from adaptive_compiler.rag.ingestion import ingest_text

_WORD_RE = re.compile(r"[a-z0-9]+")
_SECTION_REF_RE = re.compile(
    r"\b(section|chapter|appendix|part)\s+([a-z0-9]+(?:\.[a-z0-9]+)*)\b",
    re.IGNORECASE,
)

# Filter conversational / meta-query framing words so BM25 ranks domain terms accurately.
_QUERY_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "according", "an", "and", "are", "as", "at", "attached",
        "be", "between", "by", "compare", "comparing", "comparison", "contrast",
        "describe", "did", "difference", "distinguish", "do", "doc", "docs",
        "document", "documents", "does", "explain", "file", "files", "for",
        "from", "handle", "handles", "how", "in", "ingested", "into", "is",
        "it", "its", "me", "of", "on", "or", "paper", "report", "spec",
        "specification", "tell", "that", "the", "their", "these", "this",
        "those", "to", "uploaded", "use", "using", "versus", "vs", "was",
        "were", "what", "when", "where", "which", "who", "why", "with",
    }
)


def _tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def content_tokens(text: str, *, preserve_section_terms: bool = False) -> list[str]:
    """Return meaningful non-stopword query/claim tokens."""
    raw = _tokens(text)
    filtered = [
        t
        for t in raw
        if t not in _QUERY_STOPWORDS
        or (preserve_section_terms and t in {"section", "chapter", "appendix", "part"})
    ]
    if filtered:
        return filtered
    return [t for t in raw if len(t) >= 2] or raw


def extract_section_refs(text: str) -> list[str]:
    """Return normalized section references like 'section 9', 'section 15'."""
    return [
        f"{m.group(1).lower()} {m.group(2).lower()}"
        for m in _SECTION_REF_RE.finditer(text)
    ]


class InMemoryDocumentStore:
    """Thread-safe hybrid BM25 + section-metadata document store."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._documents: dict[str, dict[str, Any]] = {}
        self._chunks: dict[str, EvidenceChunk] = {}

    def add_document(
        self,
        document_id: str,
        title: str,
        content: str,
        doc_format: str = "markdown",
    ) -> list[EvidenceChunk]:
        chunks = ingest_text(text=content, document_id=document_id, source_name=title)
        enriched = [
            c.model_copy(
                update={
                    "metadata": {
                        **c.metadata,
                        "title": title,
                        "format": doc_format,
                    }
                }
            )
            for c in chunks
        ]
        with self._lock:
            self._documents[document_id] = {
                "document_id": document_id,
                "title": title,
                "format": doc_format,
                "chunk_ids": [c.chunk_id for c in enriched],
            }
            for c in enriched:
                self._chunks[c.chunk_id] = c
        return enriched

    def add_chunks(
        self,
        document_id: str,
        title: str,
        chunks: list[EvidenceChunk],
        doc_format: str = "markdown",
    ) -> list[EvidenceChunk]:
        """Store pre-chunked EvidenceChunk objects (e.g. from PDF/MD/HTML loaders)."""
        enriched = [
            c.model_copy(
                update={
                    "metadata": {
                        **c.metadata,
                        "title": title,
                        "format": doc_format,
                    }
                }
            )
            for c in chunks
        ]
        with self._lock:
            self._documents[document_id] = {
                "document_id": document_id,
                "title": title,
                "format": doc_format,
                "chunk_ids": [c.chunk_id for c in enriched],
            }
            for c in enriched:
                self._chunks[c.chunk_id] = c
        return enriched

    def list_documents(self) -> list[dict[str, Any]]:
        """Return metadata summaries of all indexed documents."""
        with self._lock:
            return [
                {
                    "document_id": d["document_id"],
                    "title": d["title"],
                    "format": d.get("format", "unknown"),
                    "chunk_count": len(d.get("chunk_ids", [])),
                }
                for d in self._documents.values()
            ]

    def save_to_file(self, path: Path) -> None:
        """Persist document metadata and chunks as JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            payload = {
                "documents": list(self._documents.values()),
                "chunks": [c.model_dump() for c in self._chunks.values()],
            }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load_from_file(self, path: Path) -> None:
        """Load previously persisted documents and chunks if file exists."""
        if not path.is_file():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        docs = raw.get("documents", [])
        chunks = raw.get("chunks", [])
        with self._lock:
            self._documents = {
                d["document_id"]: d
                for d in docs
                if isinstance(d, dict) and "document_id" in d
            }
            self._chunks = {}
            for item in chunks:
                if isinstance(item, dict):
                    chunk = EvidenceChunk(**item)
                    self._chunks[chunk.chunk_id] = chunk

    def delete_document(self, document_id: str) -> bool:
        with self._lock:
            doc = self._documents.pop(document_id, None)
            if doc is None:
                return False
            for cid in doc["chunk_ids"]:
                self._chunks.pop(cid, None)
            return True

    def clear(self) -> None:
        with self._lock:
            self._documents.clear()
            self._chunks.clear()

    def has_documents(self) -> bool:
        with self._lock:
            return len(self._chunks) > 0

    def document_count(self) -> int:
        with self._lock:
            return len(self._documents)

    def search(
        self,
        query: str,
        top_k: int = 8,
        filter_document_ids: list[str] | None = None,
    ) -> list[EvidenceChunk]:
        """Hybrid BM25 lexical + exact section/heading boost search."""
        with self._lock:
            candidates = list(self._chunks.values())

        if filter_document_ids:
            allowed = set(filter_document_ids)
            candidates = [
                c
                for c in candidates
                if c.document_id in allowed or c.metadata.get("title") in allowed
            ]

        if not candidates:
            return []

        section_refs = extract_section_refs(query)
        q_tokens = content_tokens(query, preserve_section_terms=bool(section_refs))
        if not q_tokens and not section_refs:
            return []

        doc_tokens = [
            _tokens(f"{c.metadata.get('section_header', '')} {c.content}")
            for c in candidates
        ]
        n_docs = len(candidates)
        avg_dl = sum(len(t) for t in doc_tokens) / max(1, n_docs)

        df: Counter[str] = Counter()
        for toks in doc_tokens:
            for tok in set(toks):
                df[tok] += 1

        k1, b = 1.5, 0.75
        scored: list[tuple[float, EvidenceChunk]] = []

        for chunk, toks in zip(candidates, doc_tokens, strict=False):
            tf = Counter(toks)
            dl = len(toks)
            bm25 = 0.0
            for q in set(q_tokens):
                freq = tf.get(q, 0)
                if freq == 0:
                    continue
                idf = math.log(1.0 + (n_docs - df[q] + 0.5) / (df[q] + 0.5))
                denom = freq + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))
                bm25 += idf * (freq * (k1 + 1.0)) / max(1e-9, denom)

            header_text = str(chunk.metadata.get("section_header", "")).lower()
            full_text = f"{header_text}\n{chunk.content.lower()}"
            section_boost = 0.0
            for ref in section_refs:
                if ref in header_text:
                    section_boost += 5.0
                elif ref in full_text:
                    section_boost += 2.5

            total_score = bm25 + section_boost
            if total_score > 0.0:
                scored.append(
                    (
                        total_score,
                        chunk.model_copy(
                            update={
                                "lexical_score": round(total_score, 4),
                                "rerank_score": round(min(1.0, total_score / 6.0), 4),
                            }
                        ),
                    )
                )

        scored.sort(key=lambda item: item[0], reverse=True)
        effective_k = max(top_k, 12) if section_refs else top_k
        return [chunk for _, chunk in scored[:effective_k]]


_GLOBAL_STORE = InMemoryDocumentStore()


def get_document_store() -> InMemoryDocumentStore:
    """Return the process-wide in-memory document store."""
    return _GLOBAL_STORE


def _chunk_matches_target(chunk: EvidenceChunk, target: str) -> int:
    """Count distinct non-stopword target tokens matched in a chunk (or section exact match)."""
    header = str(chunk.metadata.get("section_header", "")).lower()
    full = f"{header}\n{chunk.content.lower()}"
    norm_target = target.strip().lower()
    if norm_target in header or norm_target in full:
        return 10 + len(norm_target.split())
    toks = set(content_tokens(target, preserve_section_terms=True))
    chunk_toks = set(_tokens(full))
    return len(toks & chunk_toks)


def _prune_chunks_for_fast_rag(
    chunks: list[EvidenceChunk],
    *,
    requested_refs: list[str],
    comparison_targets: list[str],
    min_score: float,
    relative_score_ratio: float,
    max_chunks: int,
    max_context_words: int,
) -> tuple[list[EvidenceChunk], list[dict[str, Any]]]:
    """Select high-signal chunks within relative threshold and token budget while
    preserving chunks required for multi-section or comparative targets."""
    if not chunks:
        return [], []

    top_score = chunks[0].lexical_score or 0.0
    cutoff = max(min_score, top_score * relative_score_ratio)

    # Protect best matching chunk per explicit section ref and per comparison target.
    protected_ids: set[str] = set()
    for ref in dict.fromkeys(requested_refs):
        best = next(
            (
                c
                for c in chunks
                if ref in str(c.metadata.get("section_header", "")).lower()
                or ref in c.content.lower()
            ),
            None,
        )
        if best is not None and (best.lexical_score or 0.0) >= min_score:
            protected_ids.add(best.chunk_id)

    for target in dict.fromkeys(comparison_targets):
        best_target = max(
            chunks,
            key=lambda c: (_chunk_matches_target(c, target), c.lexical_score or 0.0),
        )
        if _chunk_matches_target(best_target, target) > 0 and (
            best_target.lexical_score or 0.0
        ) >= min_score:
            protected_ids.add(best_target.chunk_id)

    effective_cap = max(max_chunks, len(protected_ids))
    selected: list[EvidenceChunk] = []
    pruned: list[dict[str, Any]] = []
    words_used = 0

    for chunk in chunks:
        score = chunk.lexical_score or 0.0
        c_words = len(chunk.content.split())
        is_protected = chunk.chunk_id in protected_ids

        if not is_protected and score < cutoff:
            pruned.append(
                {
                    "chunk_id": chunk.chunk_id[:12],
                    "section": chunk.metadata.get("section_header", ""),
                    "score": round(score, 3),
                    "reason": "below_relative_threshold",
                }
            )
            continue

        if len(selected) >= effective_cap and not is_protected:
            pruned.append(
                {
                    "chunk_id": chunk.chunk_id[:12],
                    "section": chunk.metadata.get("section_header", ""),
                    "score": round(score, 3),
                    "reason": "max_chunks_cap",
                }
            )
            continue

        if selected and not is_protected and (words_used + c_words) > max_context_words:
            pruned.append(
                {
                    "chunk_id": chunk.chunk_id[:12],
                    "section": chunk.metadata.get("section_header", ""),
                    "score": round(score, 3),
                    "reason": "token_budget_exceeded",
                }
            )
            continue

        selected.append(chunk)
        words_used += c_words

    return selected, pruned


class InMemoryRAGController:
    """Adaptive RAG controller backed by InMemoryDocumentStore."""

    def __init__(
        self,
        store: InMemoryDocumentStore | None = None,
        min_score_threshold: float = 0.25,
    ) -> None:
        self._store = store or get_document_store()
        self._min_score = min_score_threshold

    async def retrieve(
        self,
        plan: QueryPlan,
        tokens_used: int = 0,
        *,
        prune: bool = False,
        relative_score_ratio: float = 0.60,
        max_injected_chunks: int = 3,
        max_context_words: int = 700,
        comparison_targets: list[str] | None = None,
    ) -> RetrievalResult:
        del tokens_used
        if plan.retrieval_route == RetrievalRoute.NO_RETRIEVAL:
            return RetrievalResult(
                chunks=[],
                assessment=EvidenceAssessment(
                    state=SufficiencyState.INSUFFICIENT,
                    confidence_score=0.0,
                    missing_information_queries=["Retrieval disabled"],
                ),
                rounds_taken=0,
                stop_reason="no_retrieval",
                total_queries_issued=0,
            )

        collected: dict[str, EvidenceChunk] = {}
        queries = plan.sub_queries or []
        for q in queries:
            has_sections = bool(extract_section_refs(q))
            hits = self._store.search(query=q, top_k=12 if has_sections else 6)
            for chunk in hits:
                if (chunk.lexical_score or 0.0) < self._min_score:
                    continue
                prev = collected.get(chunk.chunk_id)
                if prev is None or (chunk.lexical_score or 0.0) > (prev.lexical_score or 0.0):
                    collected[chunk.chunk_id] = chunk

        retrieved_all = sorted(
            collected.values(),
            key=lambda c: c.lexical_score or 0.0,
            reverse=True,
        )

        requested_refs: list[str] = []
        for q in queries:
            requested_refs.extend(extract_section_refs(q))

        if prune and retrieved_all:
            injected, pruned = _prune_chunks_for_fast_rag(
                retrieved_all,
                requested_refs=requested_refs,
                comparison_targets=comparison_targets or [],
                min_score=self._min_score,
                relative_score_ratio=relative_score_ratio,
                max_chunks=max_injected_chunks,
                max_context_words=max_context_words,
            )
        else:
            injected = retrieved_all
            pruned = []

        missing_refs: list[str] = []
        for ref in dict.fromkeys(requested_refs):
            if not any(
                ref in str(c.metadata.get("section_header", "")).lower()
                or ref in c.content.lower()
                for c in injected
            ):
                missing_refs.append(ref)

        if not injected:
            state = SufficiencyState.INSUFFICIENT
            coverage = 0.0
            stop_reason = "no_matching_chunks"
        elif missing_refs:
            coverage = max(
                0.2, 1.0 - (len(missing_refs) / max(1, len(set(requested_refs))))
            )
            state = (
                SufficiencyState.INSUFFICIENT
                if len(missing_refs) == len(set(requested_refs))
                else SufficiencyState.SUFFICIENT
            )
            stop_reason = f"missing_sections:{','.join(missing_refs)}"
        else:
            state = SufficiencyState.SUFFICIENT
            coverage = 1.0
            stop_reason = "sufficient"

        return RetrievalResult(
            chunks=injected,
            assessment=EvidenceAssessment(
                state=state,
                confidence_score=coverage,
                missing_information_queries=missing_refs,
            ),
            rounds_taken=1,
            stop_reason=stop_reason,
            total_queries_issued=len(queries),
            retrieved_chunks=retrieved_all,
            pruned_chunks=pruned,
        )
