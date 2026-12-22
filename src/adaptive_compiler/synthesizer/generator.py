from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from adaptive_compiler.adapters.llm import LLMConfig, compute_session_num_ctx
from adaptive_compiler.domain.rag_models import EvidenceChunk
from adaptive_compiler.rag.memory_store import extract_section_refs
from adaptive_compiler.synthesizer.injection_filter import filter_chunks

if TYPE_CHECKING:
    from adaptive_compiler.adapters.llm import LLMGateway
    from adaptive_compiler.domain.models import TaskProfile
    from adaptive_compiler.verifier.service import VerificationResult

_CITATION_RE = re.compile(r"\[Doc(\d+)(?:,\s*p\.(\d+))?\]")

_STRICT_SYSTEM_PROMPT = (
    "You are a strict document-grounded assistant. Answer ONLY using facts explicitly "
    "present in the <context> blocks below. Cite each claim with [DocN]. "
    "Do NOT use outside knowledge, guess, or speculate. "
    "NEVER use hedging words like 'likely', 'might', 'could be', or 'typically'. "
    "If any requested section or fact is missing from <context>, explicitly say it is not in the documents."
)

_SYNTHESIS_PROMPT = """\
<context>
{evidence_block}
</context>

Question: {query}

Grounded Answer (cite [DocN]):"""


@dataclass
class Citation:
    doc_index: int
    page: int | None
    chunk_id: str


@dataclass
class SynthesisResult:
    answer: str
    grounded_answer: str
    citations: list[Citation]
    invalid_citations: list[int]
    tokens_used: int
    injection_removals: int


def _build_evidence_block(chunks: list[EvidenceChunk]) -> str:
    """Format chunks as numbered evidence block for synthesis."""
    lines: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        meta_parts = [f"Doc{i}"]
        if chunk.metadata and chunk.metadata.get("section_header"):
            meta_parts.append(str(chunk.metadata["section_header"]))
        if chunk.metadata and "page" in chunk.metadata:
            meta_parts.append(f"p.{chunk.metadata['page']}")
        label = ", ".join(meta_parts)
        lines.append(f"[{label}] {chunk.content.strip()}")
    return "\n\n".join(lines)


def _format_missing_topic(query: str, missing_topics: list[str] | None = None) -> str:
    if missing_topics:
        return ", ".join(t.title() if t.startswith(("section ", "chapter ", "appendix ", "part ")) else t for t in missing_topics)
    refs = extract_section_refs(query)
    if refs:
        return ", ".join(r.title() for r in dict.fromkeys(refs))
    return query.strip().rstrip("?.!")


def extract_citations(
    answer: str,
    chunks: list[EvidenceChunk],
) -> tuple[list[Citation], list[int]]:
    """Parse [DocN] tags from the answer and resolve to chunk IDs."""
    valid: list[Citation] = []
    invalid: list[int] = []
    seen: set[int] = set()

    for match in _CITATION_RE.finditer(answer):
        doc_idx = int(match.group(1))
        page = int(match.group(2)) if match.group(2) else None

        if doc_idx in seen:
            continue
        seen.add(doc_idx)

        if 1 <= doc_idx <= len(chunks):
            valid.append(
                Citation(
                    doc_index=doc_idx,
                    page=page,
                    chunk_id=chunks[doc_idx - 1].chunk_id,
                )
            )
        else:
            invalid.append(doc_idx)

    return valid, invalid


async def synthesize(
    query: str,
    chunks: list[EvidenceChunk],
    profile: TaskProfile,
    llm: LLMGateway,
    uncertainty_disclosure: str = "",
    verification_result: VerificationResult | None = None,
    *,
    strict_grounding: bool = False,
    relevance_passed: bool | None = None,
    missing_topics: list[str] | None = None,
    stream: bool = False,
    on_token: Callable[[str], None] | None = None,
) -> SynthesisResult:
    """Generate a grounded, cited answer or deterministic refusal when ungrounded."""
    del profile, verification_result

    # Hard zero-hallucination short-circuit: bypass LLM when retrieval failed relevance gate or returned empty.
    if (strict_grounding and not chunks) or (relevance_passed is False):
        topic = _format_missing_topic(query, missing_topics)
        refusal = f"I couldn't find information about {topic} in the uploaded documents."
        return SynthesisResult(
            answer=refusal,
            grounded_answer=refusal,
            citations=[],
            invalid_citations=[],
            tokens_used=0,
            injection_removals=0,
        )

    raw_contents = [c.content for c in chunks]
    clean_contents, total_removed = filter_chunks(raw_contents)

    safe_chunks = [
        c.model_copy(update={"content": clean})
        for c, clean in zip(chunks, clean_contents, strict=False)
    ]

    if safe_chunks:
        evidence_block = _build_evidence_block(safe_chunks)
        prompt = f"{_STRICT_SYSTEM_PROMPT}\n\n" + _SYNTHESIS_PROMPT.format(
            query=query,
            evidence_block=evidence_block,
        )
        messages = [{"role": "user", "content": prompt}]
    else:
        messages = [
            {
                "role": "user",
                "content": (
                    f"Answer the following question concisely and accurately.\n\n"
                    f"Question: {query}\n\nAnswer:"
                ),
            }
        ]

    synth_cfg = LLMConfig(
        temperature=0.0 if safe_chunks else 0.1,
        num_ctx=compute_session_num_ctx(has_documents=bool(safe_chunks)),
    )
    if stream and callable(on_token) and hasattr(llm, "stream_complete"):
        parts: list[str] = []
        async for delta in llm.stream_complete(messages=messages, config=synth_cfg):
            parts.append(delta)
            on_token(delta)
        answer_text = "".join(parts)
        tokens = max(
            1,
            sum(len(m["content"].split()) for m in messages) + len(answer_text.split()),
        )
    else:
        response = await llm.complete(
            messages=messages,
            config=synth_cfg,
        )
        answer_text = response.content
        tokens = response.total_tokens

    citations, invalid = extract_citations(answer_text, safe_chunks)
    grounded = answer_text + uncertainty_disclosure

    return SynthesisResult(
        answer=answer_text,
        grounded_answer=grounded,
        citations=citations,
        invalid_citations=invalid,
        tokens_used=tokens,
        injection_removals=total_removed,
    )
