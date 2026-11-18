"""Tier 2: Evidence grounding verification.

Checks that every factual claim in the answer is supported by at least
one retrieved evidence chunk. Uses character n-gram Jaccard overlap —
no ML models, no external libraries.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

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
