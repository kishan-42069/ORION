"""Verification package for the Adaptive Reasoning Compiler.

Exposes three-tier verification: deterministic checks (Tier 1),
evidence grounding (Tier 2), and LLM semantic critique (Tier 3).
"""

from adaptive_compiler.verifier.critique import CritiqueResult, run_critique
from adaptive_compiler.verifier.deterministic import DeterministicResult, run_tier1
from adaptive_compiler.verifier.grounding import GroundingResult, check_grounding
from adaptive_compiler.verifier.service import VerificationResult, VerifierService

__all__ = [
    "DeterministicResult",
    "run_tier1",
    "GroundingResult",
    "check_grounding",
    "CritiqueResult",
    "run_critique",
    "VerificationResult",
    "VerifierService",
]
