from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from adaptive_compiler.adapters.llm import LLMConfig, compute_node_num_ctx
from adaptive_compiler.domain.enums import NodeType
from adaptive_compiler.domain.rag_models import EvidenceChunk
from adaptive_compiler.synthesizer.injection_filter import filter_chunks

if TYPE_CHECKING:
    from adaptive_compiler.adapters.llm import LLMGateway
    from adaptive_compiler.domain.models import TaskProfile
    from adaptive_compiler.verifier.service import VerificationResult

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
        meta = f"[Doc{i}]"
        if chunk.metadata and "page" in chunk.metadata:
            meta = f"[Doc{i}, p.{chunk.metadata['page']}]"
        lines.append(f"{meta} {chunk.content.strip()}")
    return "\n\n".join(lines)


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
) -> SynthesisResult:
    """Generate a grounded, cited answer from retrieved evidence."""
    raw_contents = [c.content for c in chunks]
    clean_contents, total_removed = filter_chunks(raw_contents)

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
        prompt = (
            f"Answer the following question concisely and accurately.\n\n"
            f"Question: {query}\n\nAnswer:"
        )

    evidence_chars = sum(len(c.content) for c in safe_chunks)
    response = await llm.complete(
        messages=[{"role": "user", "content": prompt}],
        config=LLMConfig(
            num_ctx=compute_node_num_ctx(
                NodeType.SYNTHESIZE,
                has_evidence=bool(safe_chunks),
                evidence_chars=evidence_chars,
            )
        ),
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
