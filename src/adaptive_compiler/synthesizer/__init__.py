"""Final synthesizer and provenance tracking package."""

from adaptive_compiler.synthesizer.generator import (
    Citation,
    SynthesisResult,
    extract_citations,
    synthesize,
)
from adaptive_compiler.synthesizer.injection_filter import (
    filter_chunks,
    filter_injection,
)
from adaptive_compiler.synthesizer.uncertainty import (
    UncertaintyDisclosure,
    assess_uncertainty,
)

__all__ = [
    "Citation",
    "SynthesisResult",
    "extract_citations",
    "synthesize",
    "filter_chunks",
    "filter_injection",
    "UncertaintyDisclosure",
    "assess_uncertainty",
]
