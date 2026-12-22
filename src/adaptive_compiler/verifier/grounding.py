"""Tier 2: Evidence grounding verification.

Checks that every factual claim in the answer is supported by at least
one retrieved evidence chunk. Uses character n-gram Jaccard overlap —
no ML models, no external libraries.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from adaptive_compiler.domain.rag_models import EvidenceChunk

# Minimum words for a sentence to be treated as a verifiable claim.
_MIN_CLAIM_WORDS = 6
# Maximum claims extracted to bound computation.
_MAX_CLAIMS = 10
# Default n for character n-gram overlap.
_NGRAM_N = 3


@dataclass
class ClaimCheck:
    """Grounding result for a single extracted claim."""

    claim: str
    supported: bool
    best_chunk_id: str | None
    score: float


@dataclass
class GroundingResult:
    """Aggregated Tier 2 grounding outcome."""

    all_supported: bool
    claim_checks: list[ClaimCheck]
    coverage: float  # fraction of claims that are supported [0.0, 1.0]


def extract_claims(text: str) -> list[str]:
    """Split text into sentence-level claims and filter short ones."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    claims: list[str] = []
    for sent in sentences:
        sent = sent.strip().rstrip(".!?")
        if len(sent.split()) >= _MIN_CLAIM_WORDS:
            claims.append(sent)
        if len(claims) >= _MAX_CLAIMS:
            break
    return claims


def _char_ngrams(text: str, n: int = _NGRAM_N) -> set[str]:
    """Return the set of character n-grams for a string (lowercased)."""
    t = text.lower()
    return {t[i : i + n] for i in range(len(t) - n + 1)} if len(t) >= n else set()


def _ngram_overlap(a: str, b: str, n: int = _NGRAM_N) -> float:
    """Character n-gram Jaccard similarity between two strings."""
    set_a = _char_ngrams(a, n)
    set_b = _char_ngrams(b, n)
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0.0


def check_grounding(
    answer_text: str,
    chunks: list[EvidenceChunk],
    threshold: float = 0.25,
) -> GroundingResult:
    """Check whether each extracted claim is supported by retrieved chunks.

    A claim is supported when its best n-gram overlap with any chunk's
    content meets or exceeds `threshold`.
    """
    claims = extract_claims(answer_text)

    if not claims:
        # No verifiable claims found — treat as vacuously supported.
        return GroundingResult(
            all_supported=True,
            claim_checks=[],
            coverage=1.0,
        )

    if not chunks:
        # Claims exist but no evidence was retrieved.
        checks = [
            ClaimCheck(claim=c, supported=False, best_chunk_id=None, score=0.0)
            for c in claims
        ]
        return GroundingResult(
            all_supported=False,
            claim_checks=checks,
            coverage=0.0,
        )

    claim_checks: list[ClaimCheck] = []
    for claim in claims:
        best_score = 0.0
        best_id: str | None = None
        for chunk in chunks:
            score = _ngram_overlap(claim, chunk.content)
            if score > best_score:
                best_score = score
                best_id = chunk.chunk_id
        supported = best_score >= threshold
        claim_checks.append(
            ClaimCheck(
                claim=claim,
                supported=supported,
                best_chunk_id=best_id,
                score=best_score,
            )
        )

    supported_count = sum(1 for c in claim_checks if c.supported)
    coverage = supported_count / len(claim_checks)

    return GroundingResult(
        all_supported=all(c.supported for c in claim_checks),
        claim_checks=claim_checks,
        coverage=coverage,
    )


_INLINE_DOC_RE = re.compile(r"\[Doc(\d+)(?:,\s*p\.\d+)?\]")
_DOCS_GROUP_RE = re.compile(
    r"\bDocs?\s+((?:\d+)(?:\s*(?:,|&|and)\s*\d+)*)\b",
    re.IGNORECASE,
)
_QUOTE_RE = re.compile(r'"([^"]{12,})"|“([^”]{12,})”')
_CONCLUSION_HDR_RE = re.compile(
    r"^\s*(?:#{1,4}\s*)?(?:\*\*)?(?:conclusion|summary|grounded\s+in|sources?)\b",
    re.IGNORECASE,
)
_CITATION_STOPWORDS: frozenset[str] = frozenset(
    {
        "about", "after", "also", "been", "being", "between", "both", "could",
        "does", "each", "from", "have", "into", "like", "more", "only", "orion",
        "other", "over", "passed", "pass", "should", "such", "than", "that",
        "their", "them", "then", "there", "these", "they", "this", "through",
        "using", "very", "what", "when", "where", "which", "while", "with",
    }
)


@dataclass
class CitationCheckResult:
    """Deterministic provenance verification of inline/conclusion citations and quotes."""

    inline_doc_indices: list[int] = field(default_factory=list)
    conclusion_doc_indices: list[int] = field(default_factory=list)
    orphan_conclusion_citations: list[int] = field(default_factory=list)
    misattributed_claims: list[str] = field(default_factory=list)
    ungrounded_quotes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    passed: bool = True


def _distinctive_words(text: str) -> set[str]:
    clean = _INLINE_DOC_RE.sub(" ", text.lower())
    return {
        w
        for w in re.findall(r"[a-z0-9]{4,}", clean)
        if w not in _CITATION_STOPWORDS
    }


def _normalize_for_quote(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _extract_doc_nums(line: str, *, include_docs_group: bool = False) -> list[int]:
    nums = [int(m.group(1)) for m in _INLINE_DOC_RE.finditer(line)]
    if include_docs_group:
        for grp in _DOCS_GROUP_RE.finditer(line):
            nums.extend(int(n) for n in re.findall(r"\d+", grp.group(1)))
    return list(dict.fromkeys(nums))


def verify_answer_citations(
    answer_text: str,
    chunks: list[EvidenceChunk],
) -> CitationCheckResult:
    """Deterministically audit inline/conclusion citations, attribution overlap, and quotes."""
    if not answer_text.strip() or not chunks:
        return CitationCheckResult()

    lines = answer_text.splitlines()
    conclusion_start = len(lines)
    for idx, line in enumerate(lines):
        if _CONCLUSION_HDR_RE.match(line):
            conclusion_start = idx
            break

    # If no explicit heading, check whether the final short paragraph starts with "Grounded in"
    if conclusion_start == len(lines) and len(lines) >= 2:
        for idx in range(len(lines) - 1, -1, -1):
            stripped = lines[idx].strip()
            if not stripped:
                continue
            if re.match(r"^(?:grounded\s+in\b|sources\s*:)", stripped, re.IGNORECASE):
                conclusion_start = idx
            break

    body_lines = lines[:conclusion_start]
    conclusion_lines = lines[conclusion_start:]

    inline_docs: list[int] = []
    for line in body_lines:
        for n in _extract_doc_nums(line):
            if n not in inline_docs:
                inline_docs.append(n)

    conclusion_docs: list[int] = []
    for line in conclusion_lines:
        for n in _extract_doc_nums(line, include_docs_group=True):
            if n not in conclusion_docs:
                conclusion_docs.append(n)

    orphan_conclusion = [n for n in conclusion_docs if n not in inline_docs]

    chunk_word_sets = [
        _distinctive_words(f"{c.metadata.get('section_header', '')} {c.content}")
        for c in chunks
    ]
    norm_chunks = [_normalize_for_quote(c.content) for c in chunks]

    misattributed: list[str] = []
    ungrounded_quotes: list[str] = []
    warnings: list[str] = []

    if orphan_conclusion:
        tags = ", ".join(f"[Doc{n}]" for n in orphan_conclusion)
        warnings.append(
            f"Conclusion cites {tags} without inline body attribution."
        )

    for raw_line in body_lines:
        stripped = raw_line.strip()
        if not stripped or re.fullmatch(r"[|\-: ]+", stripped):
            continue

        cited = [n for n in _extract_doc_nums(stripped) if 1 <= n <= len(chunks)]

        # 1. Quote grounding check
        for q_match in _QUOTE_RE.finditer(stripped):
            quote = (q_match.group(1) or q_match.group(2) or "").strip()
            if len(quote.split()) < 4:
                continue
            norm_q = _normalize_for_quote(quote)
            if not norm_q:
                continue
            target_indices = [n - 1 for n in cited] if cited else list(range(len(chunks)))
            if not any(norm_q in norm_chunks[i] for i in target_indices):
                ungrounded_quotes.append(quote)
                warnings.append(f'Quote not found verbatim in cited chunk: "{quote[:60]}"')

        # 2. Claim-to-chunk lexical overlap check (only flag clear single-doc misattributions)
        if len(cited) == 1 and len(chunks) > 1:
            claim_words = _distinctive_words(stripped)
            if len(claim_words) < 4:
                continue
            cited_idx = cited[0] - 1
            cited_overlap = len(claim_words & chunk_word_sets[cited_idx]) / len(claim_words)

            best_other_idx = -1
            best_other_overlap = 0.0
            for idx, c_words in enumerate(chunk_word_sets):
                if idx == cited_idx:
                    continue
                overlap = len(claim_words & c_words) / len(claim_words)
                if overlap > best_other_overlap:
                    best_other_overlap = overlap
                    best_other_idx = idx

            if (
                best_other_idx >= 0
                and best_other_overlap > 0.0
                and (
                    cited_overlap == 0.0
                    or best_other_overlap >= max(cited_overlap * 1.45, cited_overlap + 0.15)
                )
            ):
                snippet = stripped[:80].rstrip()
                misattributed.append(snippet)
                warnings.append(
                    f"Likely misattribution: '{snippet}' cited [Doc{cited[0]}] "
                    f"(overlap={cited_overlap:.2f}) matches [Doc{best_other_idx + 1}] "
                    f"better (overlap={best_other_overlap:.2f})."
                )

    return CitationCheckResult(
        inline_doc_indices=inline_docs,
        conclusion_doc_indices=conclusion_docs,
        orphan_conclusion_citations=orphan_conclusion,
        misattributed_claims=misattributed,
        ungrounded_quotes=ungrounded_quotes,
        warnings=warnings,
        passed=not (orphan_conclusion or misattributed or ungrounded_quotes),
    )
