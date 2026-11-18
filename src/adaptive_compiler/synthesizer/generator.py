"""Final answer synthesizer with provenance tracking.

Generates grounded answers that strictly cite retrieved chunks as
[DocX, p.Y] tags. Never fabricates citations. Applies anti-injection
filtering to all chunk content before passing it to the LLM.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from adaptive_compiler.domain.rag_models import EvidenceChunk
from adaptive_compiler.synthesizer.injection_filter import filter_chunks

if TYPE_CHECKING:
    from adaptive_compiler.adapters.llm import LLMGateway
    from adaptive_compiler.domain.models import TaskProfile
    from adaptive_compiler.verifier.service import VerificationResult


# Regex matching citation tags produced by the LLM: [Doc1, p.3] or [Doc2]
_CITATION_RE = re.compile(r"\[Doc(\d+)(?:,\s*p\.(\d+))?\]")

_SYNTHESIS_PROMPT = """\
You are a precise, citation-driven answer generator. Answer the question below
using ONLY the provided evidence chunks. Each chunk is labelled [DocN] where N
is its index (1-based).

Rules:
- Cite every factual claim with [DocN] or [DocN, p.P] immediately after the claim.
- Do NOT fabricate information not present in the chunks.
- If the evidence is insufficient to answer fully, say so explicitly.
- Be concise and factual.

Question: {query}

Evidence:
{evidence_block}

Answer:"""


@dataclass
class Citation:
    """A single citation extracted from the generated answer."""

    doc_index: int  # 1-based index into the chunks list
    page: int | None
    chunk_id: str  # resolved chunk_id from evidence


@dataclass
class SynthesisResult:
    """Final synthesized answer with provenance metadata."""

    answer: str  # Raw LLM answer text (with citation tags)
    grounded_answer: str  # Answer + uncertainty disclosure appended
    citations: list[Citation]
    invalid_citations: list[int]  # doc_index values that exceed chunk count
    tokens_used: int
    injection_removals: int


def _build_evidence_block(chunks: list[EvidenceChunk]) -> str:
    """Format chunks as numbered evidence block for the prompt."""
    lines: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        meta = f"[Doc{i}]"
        if chunk.metadata and "page" in chunk.metadata:
            meta = f"[Doc{i}, p.{chunk.metadata['page']}]"
        lines.append(f"{meta} {chunk.content.strip()}")
    return "\n\n".join(lines)


def extract_citations(
    answer: str,
    chunks: list[EvidenceChunk],
) -> tuple[list[Citation], list[int]]:
    """Parse [DocN] tags from the answer and resolve to chunk IDs.

    Returns (valid_citations, invalid_doc_indices).
    """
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
            valid.append(Citation(
                doc_index=doc_idx,
                page=page,
                chunk_id=chunks[doc_idx - 1].chunk_id,
            ))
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
) -> SynthesisResult:
    """Generate a grounded, cited answer from retrieved evidence.

    If no chunks are available, generates a direct answer without citations.
    """
    # Filter injection attempts from chunk content.
    raw_contents = [c.content for c in chunks]
    clean_contents, total_removed = filter_chunks(raw_contents)

    # Rebuild chunks with sanitised content for prompt building.
    safe_chunks = [
        c.model_copy(update={"content": clean})
        for c, clean in zip(chunks, clean_contents, strict=False)
    ]

    if safe_chunks:
        evidence_block = _build_evidence_block(safe_chunks)
        prompt = _SYNTHESIS_PROMPT.format(
            query=query,
            evidence_block=evidence_block,
        )
    else:
        # No retrieval — answer directly, no citation pressure.
        prompt = (
            f"Answer the following question concisely and accurately.\n\n"
            f"Question: {query}\n\nAnswer:"
        )

    response = await llm.complete(
        messages=[{"role": "user", "content": prompt}],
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
