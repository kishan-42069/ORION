"""Epistemic uncertainty disclosure module.

Appends honest uncertainty qualifications to answers when evidence is
inconclusive, conflicting, or absent. No LLM calls — rule-based.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from adaptive_compiler.domain.enums import SufficiencyState

if TYPE_CHECKING:
    from adaptive_compiler.verifier.service import VerificationResult


@dataclass
class UncertaintyDisclosure:
    """Structured uncertainty qualifier to append to an answer."""

    level: str  # "none" | "low" | "medium" | "high"
    disclosure: str  # Human-readable qualifier to append
    reasons: list[str]


_DISCLOSURES: dict[str, str] = {
    "none": "",
    "low": (
        "\n\n> **Note:** This answer is based on the available evidence "
        "but may not be exhaustive."
    ),
    "medium": (
        "\n\n> **Uncertainty:** The retrieved evidence is incomplete or "
        "partially conflicting. Treat this answer with appropriate caution "
        "and verify with additional sources."
    ),
    "high": (
        "\n\n> **High Uncertainty:** Insufficient or contradictory evidence "
        "was retrieved for this query. This answer is speculative and should "
        "not be relied upon without independent verification."
    ),
}


def assess_uncertainty(
    sufficiency_state: SufficiencyState | None,
    verification_result: VerificationResult | None,
    complexity_score: float,
    uncertainty_score: float,
) -> UncertaintyDisclosure:
    """Determine uncertainty level from evidence and profile signals."""
    reasons: list[str] = []
    score = 0  # 0=none, 1=low, 2=medium, 3=high

    # Evidence sufficiency signals
    if sufficiency_state == SufficiencyState.INSUFFICIENT:
        reasons.append("Evidence marked insufficient by retrieval controller.")
        score = max(score, 2)
    elif sufficiency_state == SufficiencyState.CONFLICTING:
        reasons.append("Conflicting evidence detected.")
        score = max(score, 2)
    elif sufficiency_state == SufficiencyState.INCONCLUSIVE:
        reasons.append("Evidence assessment was inconclusive.")
        score = max(score, 1)

    # Verification signals
    if verification_result is not None:
        tier2 = verification_result.tier2
        if tier2 is not None and not tier2.all_supported:
            reasons.append(
                f"Tier 2 grounding: {tier2.coverage:.0%} of claims supported."
            )
            score = max(score, 2 if tier2.coverage < 0.5 else 1)

        tier3 = verification_result.tier3
        if tier3 is not None and tier3.verdict == "uncertain":
            reasons.append("LLM critique returned 'uncertain' verdict.")
            score = max(score, 1)
        elif tier3 is not None and tier3.verdict == "fail":
            reasons.append("LLM critique failed.")
            score = max(score, 2)

    # Profile signals
    if complexity_score >= 0.8 and uncertainty_score >= 0.7:
        reasons.append("High task complexity and uncertainty.")
        score = max(score, 2)
    elif uncertainty_score >= 0.9:
        reasons.append("Very high task uncertainty score.")
        score = max(score, 3)

    level_map = {0: "none", 1: "low", 2: "medium", 3: "high"}
    level = level_map[score]

    return UncertaintyDisclosure(
        level=level,
        disclosure=_DISCLOSURES[level],
        reasons=reasons,
    )
