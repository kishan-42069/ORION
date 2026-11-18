"""VerifierService: orchestrates all three verification tiers.

Runs Tier 1 always, Tier 2 when RAG chunks exist, and Tier 3 only
for high-complexity + high-uncertainty tasks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from adaptive_compiler.verifier.critique import CritiqueResult, run_critique
from adaptive_compiler.verifier.deterministic import DeterministicResult, run_tier1
from adaptive_compiler.verifier.grounding import GroundingResult, check_grounding

if TYPE_CHECKING:
    from pydantic import BaseModel

    from adaptive_compiler.adapters.llm import LLMGateway
    from adaptive_compiler.domain.models import TaskProfile
    from adaptive_compiler.domain.rag_models import EvidenceChunk


@dataclass
class VerificationResult:
    """Combined output of all three verification tiers."""

    tier1: DeterministicResult
    tier2: GroundingResult | None
    tier3: CritiqueResult | None
    overall_passed: bool
    failure_summary: str


class VerifierService:
    """Runs three-tier verification and returns a consolidated result."""

    async def verify(
        self,
        answer_text: str,
        query: str,
        chunks: list[EvidenceChunk],
        profile: TaskProfile,
        llm: LLMGateway,
        schema: type[BaseModel] | None = None,
    ) -> VerificationResult:
        """Run all applicable verification tiers.

        Short-circuits to failure on hard Tier 1 failures (empty answer).
        """
        # --- Tier 1 (always) ---
        tier1 = run_tier1(answer_text, schema=schema)

        # Hard-fail on empty answer — no point running further tiers.
        if not answer_text.strip():
            return VerificationResult(
                tier1=tier1,
                tier2=None,
                tier3=None,
                overall_passed=False,
                failure_summary="Answer is empty.",
            )

        # --- Tier 2 (when chunks available) ---
        tier2: GroundingResult | None = None
        if chunks:
            tier2 = check_grounding(answer_text, chunks)

        # --- Tier 3 (high-complexity + high-uncertainty only) ---
        tier3: CritiqueResult | None = None
        tier3 = await run_critique(
            answer_text=answer_text,
            query=query,
            llm=llm,
            complexity_score=profile.complexity_score,
            uncertainty_score=profile.uncertainty_score,
        )
        # run_critique returns immediately with verdict="pass" if below threshold.
        # Treat a below-threshold instant pass as "not run" for reporting clarity.
        if tier3.tokens_used == 0 and tier3.verdict == "pass" and not tier3.issues:
            tier3 = None

        # --- Overall pass decision ---
        t1_ok = tier1.passed
        t2_ok = tier2.all_supported if tier2 is not None else True
        t3_ok = (tier3.verdict != "fail") if tier3 is not None else True

        overall_passed = t1_ok and t2_ok and t3_ok

        # Build a human-readable failure summary.
        failures: list[str] = []
        if not t1_ok:
            failures.append(f"Tier1: {'; '.join(tier1.issues)}")
        if tier2 is not None and not t2_ok:
            unsupported = [c.claim for c in tier2.claim_checks if not c.supported]
            failures.append(f"Tier2: {len(unsupported)} unsupported claim(s)")
        if tier3 is not None and not t3_ok:
            failures.append(f"Tier3: {'; '.join(tier3.issues)}")

        failure_summary = " | ".join(failures) if failures else ""

        return VerificationResult(
            tier1=tier1,
            tier2=tier2,
            tier3=tier3,
            overall_passed=overall_passed,
            failure_summary=failure_summary,
        )
