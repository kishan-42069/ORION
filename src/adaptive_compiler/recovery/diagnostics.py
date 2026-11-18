"""Root-cause failure classifier.

Maps raw error signals and verification results to a FailureClass enum value.
Rule-based — no LLM calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from adaptive_compiler.domain.enums import FailureClass

if TYPE_CHECKING:
    from adaptive_compiler.verifier.service import VerificationResult

# Error message substrings that map to specific failure classes.
_SCHEMA_KEYWORDS = ("validationerror", "jsondecodeerror", "schema", "validation error")
_SYNTAX_KEYWORDS = ("syntaxerror", "syntax error", "unexpected token", "invalid syntax")
_TIMEOUT_KEYWORDS = ("timeouterror", "timed out", "timeout", "deadline exceeded")


@dataclass
class DiagnosticReport:
    """Root-cause diagnosis for a single node failure."""

    node_id: str
    failure_class: FailureClass
    confidence: float  # [0.0, 1.0]
    detail: str


def classify_failure(
    node_id: str,
    error_message: str,
    verification_result: VerificationResult | None = None,
) -> DiagnosticReport:
    """Classify a node failure into a FailureClass.

    Priority order:
    1. Timeout signals in error message
    2. Schema/JSON errors in error message
    3. Syntax errors in error message
    4. Verification-based signals (Tier 2 / Tier 3)
    5. Fallback to UNKNOWN
    """
    lowered = error_message.lower()

    # 1. Timeout
    if any(kw in lowered for kw in _TIMEOUT_KEYWORDS):
        return DiagnosticReport(
            node_id=node_id,
            failure_class=FailureClass.TIMEOUT,
            confidence=0.95,
            detail=f"Timeout detected in error: {error_message[:120]}",
        )

    # 2. Schema / JSON errors
    if any(kw in lowered for kw in _SCHEMA_KEYWORDS):
        return DiagnosticReport(
            node_id=node_id,
            failure_class=FailureClass.SCHEMA_VIOLATION,
            confidence=0.90,
            detail=f"Schema/JSON error: {error_message[:120]}",
        )

    # 3. Syntax errors
    if any(kw in lowered for kw in _SYNTAX_KEYWORDS):
        return DiagnosticReport(
            node_id=node_id,
            failure_class=FailureClass.SYNTAX_ERROR,
            confidence=0.90,
            detail=f"Syntax error: {error_message[:120]}",
        )

    # 4. Verification-based signals
    if verification_result is not None:
        tier2 = verification_result.tier2
        tier3 = verification_result.tier3

        if tier2 is not None and not tier2.all_supported:
            # Check for contradictions: some claims partially match multiple chunks
            conflicting = [
                c for c in tier2.claim_checks
                if not c.supported and c.score > 0.0
            ]
            if conflicting and tier2.coverage < 0.3:
                return DiagnosticReport(
                    node_id=node_id,
                    failure_class=FailureClass.CONTRADICTORY_EVIDENCE,
                    confidence=0.70,
                    detail=(
                        f"{len(conflicting)} claim(s) have partial but insufficient "
                        "chunk overlap — possible contradiction."
                    ),
                )
            return DiagnosticReport(
                node_id=node_id,
                failure_class=FailureClass.EVIDENCE_MISSING,
                confidence=0.80,
                detail=(
                    f"Tier 2 grounding failed: coverage={tier2.coverage:.2f}, "
                    f"{sum(1 for c in tier2.claim_checks if not c.supported)} "
                    "claim(s) unsupported."
                ),
            )

        if tier3 is not None and tier3.verdict == "fail":
            return DiagnosticReport(
                node_id=node_id,
                failure_class=FailureClass.LOGICAL_FALLACY,
                confidence=0.65,
                detail=f"Tier 3 critique failed: {'; '.join(tier3.issues[:3])}",
            )

    # 5. Fallback
    return DiagnosticReport(
        node_id=node_id,
        failure_class=FailureClass.UNKNOWN,
        confidence=0.40,
        detail=f"Unclassified failure: {error_message[:120]}",
    )
