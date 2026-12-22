from __future__ import annotations

import inspect
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from adaptive_compiler.adapters.llm import LLMConfig, compute_session_num_ctx
from adaptive_compiler.domain.rag_models import EvidenceChunk
from adaptive_compiler.rag.memory_store import extract_section_refs
from adaptive_compiler.synthesizer.injection_filter import filter_chunks
from adaptive_compiler.verifier.grounding import verify_answer_citations

if TYPE_CHECKING:
    from adaptive_compiler.adapters.llm import LLMGateway
    from adaptive_compiler.domain.models import TaskProfile
    from adaptive_compiler.verifier.service import VerificationResult

_CITATION_RE = re.compile(r"\[Doc(\d+)(?:,\s*p\.(\d+))?\]")
_COMPARATIVE_RE = re.compile(
    r"\b(compare|comparison|versus|vs\.?|difference\s+between|contrast|distinguish)\b",
    re.IGNORECASE,
)

_STRICT_SYSTEM_PROMPT = (
    "Answer ONLY using explicit facts from <context> below. Follow every rule strictly:\n"
    "1. Cite EVERY bullet, claim, and table row inline with ONLY the specific [DocN] that states that fact "
    "(never attribute a [Doc2] fact to [Doc1]).\n"
    "2. Only reference [DocN] in any conclusion if you already cited that exact [DocN] inline above.\n"
    "3. Keep documented timing and qualifiers exact (e.g., never call post-generation checks 'pre-execution'; "
    "preserve specific terms like AST, high-uncertainty, execution failure, retry budgets).\n"
    "4. NEVER speculate, invent examples, leak uncited concepts, overclaim guarantees (like 'ensure no hallucinations'), "
    "or use hedging ('likely', 'might', 'could be', 'typically').\n"
    "5. Quote any exact phrase at most once — no verbatim duplicate quote blocks.\n"
    "6. If a requested fact or section is missing from <context>, state clearly that it is not in the documents."
)

_COMPARATIVE_INSTRUCTION = (
    "Format: Start with concise, bulleted sections for each compared concept citing exact [DocN] tags per claim, "
    "then include one tight Markdown comparison table (`| Aspect | Concept A | Concept B | Citation |`). "
    "Do not repeat verbatim quotes."
)

_SYNTHESIS_PROMPT = """\
<context>
{evidence_block}
</context>

{format_instruction}Question: {query}

Grounded Answer:"""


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
    prompt_tokens: int = 0
    completion_tokens: int = 0
    citation_warnings: list[str] = field(default_factory=list)


def _is_comparative_query(query: str) -> bool:
    return bool(_COMPARATIVE_RE.search(query))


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
        return ", ".join(
            t.title() if t.startswith(("section ", "chapter ", "appendix ", "part ")) else t
            for t in missing_topics
        )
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
            prompt_tokens=0,
            completion_tokens=0,
            citation_warnings=[],
        )

    raw_contents = [c.content for c in chunks]
    clean_contents, total_removed = filter_chunks(raw_contents)

    safe_chunks = [
        c.model_copy(update={"content": clean})
        for c, clean in zip(chunks, clean_contents, strict=False)
    ]

    if safe_chunks:
        evidence_block = _build_evidence_block(safe_chunks)
        format_instr = f"{_COMPARATIVE_INSTRUCTION}\n\n" if _is_comparative_query(query) else ""
        prompt = f"{_STRICT_SYSTEM_PROMPT}\n\n" + _SYNTHESIS_PROMPT.format(
            evidence_block=evidence_block,
            format_instruction=format_instr,
            query=query,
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
        usage_out: dict[str, int] = {}
        sig = inspect.signature(llm.stream_complete)
        stream_kwargs: dict[str, object] = {"messages": messages, "config": synth_cfg}
        if "usage_out" in sig.parameters:
            stream_kwargs["usage_out"] = usage_out
        async for delta in llm.stream_complete(**stream_kwargs):  # type: ignore[arg-type]
            parts.append(delta)
            on_token(delta)
        answer_text = "".join(parts)
        prompt_tokens = usage_out.get("prompt_tokens") or max(
            1, sum(len(m["content"].split()) for m in messages)
        )
        completion_tokens = usage_out.get("completion_tokens") or max(
            1, len(answer_text.split())
        )
        tokens = usage_out.get("total_tokens") or (prompt_tokens + completion_tokens)
    else:
        response = await llm.complete(
            messages=messages,
            config=synth_cfg,
        )
        answer_text = response.content
        prompt_tokens = int(getattr(response, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(response, "completion_tokens", 0) or 0)
        raw_total = int(getattr(response, "total_tokens", 0) or 0)
        tokens = raw_total if raw_total > 0 else (prompt_tokens + completion_tokens)

    citations, invalid = extract_citations(answer_text, safe_chunks)
    citation_check = (
        verify_answer_citations(answer_text, safe_chunks) if safe_chunks else None
    )
    citation_warnings = citation_check.warnings if citation_check is not None else []
    grounded = answer_text + uncertainty_disclosure

    return SynthesisResult(
        answer=answer_text,
        grounded_answer=grounded,
        citations=citations,
        invalid_citations=invalid,
        tokens_used=tokens,
        injection_removals=total_removed,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        citation_warnings=citation_warnings,
    )
