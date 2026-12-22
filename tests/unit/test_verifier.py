"""Unit tests for Phase 7: Multi-Tier Verifier."""
from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from adaptive_compiler.domain.rag_models import EvidenceChunk
from adaptive_compiler.verifier.deterministic import (
    DeterministicResult,
    check_json_schema,
    check_math_assertion,
    check_python_syntax,
    run_tier1,
)
from adaptive_compiler.verifier.grounding import (
    ClaimCheck,
    GroundingResult,
    _char_ngrams,
    _ngram_overlap,
    check_grounding,
    extract_claims,
)
from adaptive_compiler.verifier.critique import CritiqueResult, run_critique
from adaptive_compiler.verifier.service import VerificationResult, VerifierService


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _chunk(chunk_id: str, content: str) -> EvidenceChunk:
    return EvidenceChunk(
        chunk_id=chunk_id,
        document_id="d1",
        content=content,
        embedding=[0.1],
    )


# ---------------------------------------------------------------------------
# Tier 1: Deterministic checks
# ---------------------------------------------------------------------------

class TestCheckJsonSchema:
    def test_valid_plain_text_no_issues(self) -> None:
        assert check_json_schema("The capital is Paris.") == []

    def test_valid_json_no_issues(self) -> None:
        assert check_json_schema('{"key": "value"}') == []

    def test_invalid_json_reports_issue(self) -> None:
        issues = check_json_schema("{bad json}")
        assert len(issues) == 1
        assert "Invalid JSON" in issues[0]

    def test_valid_json_invalid_schema_reports_issue(self) -> None:
        from pydantic import BaseModel

        class MyModel(BaseModel):
            name: str
            age: int

        issues = check_json_schema('{"name": "Alice"}', schema=MyModel)
        assert any("Schema" in i or "schema" in i or "age" in i for i in issues)

    def test_valid_json_valid_schema_no_issues(self) -> None:
        from pydantic import BaseModel

        class MyModel(BaseModel):
            name: str

        issues = check_json_schema('{"name": "Alice"}', schema=MyModel)
        assert issues == []


class TestCheckPythonSyntax:
    def test_plain_text_skipped(self) -> None:
        assert check_python_syntax("The answer is 42.") == []

    def test_valid_python_no_issues(self) -> None:
        assert check_python_syntax("def foo():\n    return 42\n") == []

    def test_invalid_python_reports_issue(self) -> None:
        issues = check_python_syntax("def foo(\n    return 42\n")
        assert len(issues) == 1
        assert "syntax error" in issues[0].lower()

    def test_import_triggers_check(self) -> None:
        # syntactically valid import — no issues
        assert check_python_syntax("import os\nprint(os.getcwd())") == []


class TestCheckMathAssertion:
    def test_no_assert_skipped(self) -> None:
        assert check_math_assertion("x equals 2") == []

    def test_passing_assert(self) -> None:
        assert check_math_assertion("assert 1 + 1 == 2") == []

    def test_failing_assert_reports_issue(self) -> None:
        issues = check_math_assertion("assert 1 + 1 == 3")
        assert len(issues) == 1
        assert "failed" in issues[0].lower()

    def test_multiple_asserts_mixed(self) -> None:
        text = "assert 2 + 2 == 4\nassert 1 == 2"
        issues = check_math_assertion(text)
        assert len(issues) == 1  # only the failing one


class TestRunTier1:
    def test_empty_answer_fails(self) -> None:
        result = run_tier1("")
        assert result.passed is False
        assert "empty" in result.issues[0].lower()

    def test_whitespace_only_fails(self) -> None:
        result = run_tier1("   ")
        assert result.passed is False

    def test_valid_plain_answer_passes(self) -> None:
        result = run_tier1("The capital of France is Paris.")
        assert result.passed is True
        assert result.issues == []

    def test_bad_json_in_answer_fails(self) -> None:
        result = run_tier1("{bad json here}")
        assert result.passed is False

    def test_bad_python_in_answer_fails(self) -> None:
        result = run_tier1("def foo(\n    return 1")
        assert result.passed is False

    def test_checks_run_recorded(self) -> None:
        result = run_tier1("hello world answer text")
        assert "json_schema" in result.checks_run
        assert "python_syntax" in result.checks_run
        assert "math_assertion" in result.checks_run


# ---------------------------------------------------------------------------
# Tier 2: Grounding
# ---------------------------------------------------------------------------

class TestExtractClaims:
    def test_short_sentences_filtered(self) -> None:
        # less than 6 words → filtered
        claims = extract_claims("Yes. No. Maybe.")
        assert claims == []

    def test_long_sentences_kept(self) -> None:
        text = "The capital of France is Paris, a beautiful city."
        claims = extract_claims(text)
        assert len(claims) == 1

    def test_multiple_sentences(self) -> None:
        text = (
            "The capital of France is Paris. "
            "The Eiffel Tower is a famous landmark in Paris. "
            "France is a country in Western Europe."
        )
        claims = extract_claims(text)
        assert len(claims) == 3

    def test_max_claims_capped(self) -> None:
        # Build 15 valid sentences
        text = " ".join(
            [f"This is sentence number {i} with enough words to count." for i in range(15)]
        )
        claims = extract_claims(text)
        assert len(claims) <= 10


class TestNgramOverlap:
    def test_identical_strings_score_one(self) -> None:
        assert _ngram_overlap("hello world", "hello world") == pytest.approx(1.0)

    def test_disjoint_strings_score_zero(self) -> None:
        # Very different strings should score near 0
        score = _ngram_overlap("aaa", "zzz")
        assert score == pytest.approx(0.0)

    def test_partial_overlap_between_zero_and_one(self) -> None:
        score = _ngram_overlap("the capital of france", "france is a country")
        assert 0.0 < score < 1.0

    def test_empty_string_returns_zero(self) -> None:
        assert _ngram_overlap("", "hello") == 0.0


class TestCheckGrounding:
    def test_no_claims_vacuously_supported(self) -> None:
        # Very short text — no verifiable claims
        result = check_grounding("Yes.", chunks=[_chunk("c1", "Some content.")])
        assert result.all_supported is True
        assert result.coverage == pytest.approx(1.0)

    def test_no_chunks_all_unsupported(self) -> None:
        result = check_grounding(
            "The capital of France is Paris and it is a beautiful city.",
            chunks=[],
        )
        assert result.all_supported is False
        assert result.coverage == pytest.approx(0.0)

    def test_matching_chunk_supports_claim(self) -> None:
        answer = "The capital of France is Paris, a well-known European capital."
        chunk = _chunk("c1", "Paris is the capital city of France in Western Europe.")
        result = check_grounding(answer, chunks=[chunk], threshold=0.1)
        assert result.coverage > 0.0
        assert any(c.supported for c in result.claim_checks)

    def test_unrelated_chunk_does_not_support(self) -> None:
        answer = "The capital of France is Paris, a beautiful and historic city."
        chunk = _chunk("c1", "Quantum mechanics describes subatomic particle behavior.")
        result = check_grounding(answer, chunks=[chunk], threshold=0.5)
        # With a high threshold and unrelated content, claim should be unsupported
        assert result.all_supported is False

    def test_coverage_fraction_correct(self) -> None:
        answer = (
            "The capital of France is Paris, a large city. "
            "Quantum mechanics is a branch of physics dealing with particles."
        )
        chunk = _chunk("c1", "Paris is the capital of France, a major European city.")
        result = check_grounding(answer, chunks=[chunk], threshold=0.15)
        # Should have 2 claims, at least 1 supported
        assert 0.0 <= result.coverage <= 1.0
        assert len(result.claim_checks) == 2


# ---------------------------------------------------------------------------
# Tier 3: Critique
# ---------------------------------------------------------------------------

class TestRunCritique:
    @pytest.mark.asyncio
    async def test_below_complexity_threshold_instant_pass(self) -> None:
        llm = AsyncMock()
        result = await run_critique(
            answer_text="Some answer.",
            query="What is the capital?",
            llm=llm,
            complexity_score=0.3,  # below 0.7
            uncertainty_score=0.8,
        )
        assert result.verdict == "pass"
        assert result.tokens_used == 0
        llm.complete_structured.assert_not_called()

    @pytest.mark.asyncio
    async def test_below_uncertainty_threshold_instant_pass(self) -> None:
        llm = AsyncMock()
        result = await run_critique(
            answer_text="Some answer.",
            query="What is the capital?",
            llm=llm,
            complexity_score=0.9,
            uncertainty_score=0.2,  # below 0.5
        )
        assert result.verdict == "pass"
        assert result.tokens_used == 0
        llm.complete_structured.assert_not_called()

    @pytest.mark.asyncio
    async def test_above_thresholds_calls_llm(self) -> None:
        expected = CritiqueResult(
            verdict="pass",
            issues=[],
            suggestions=["Good answer."],
            tokens_used=0,
        )
        llm = AsyncMock()
        llm.complete_structured = AsyncMock(return_value=expected)

        result = await run_critique(
            answer_text="A well-reasoned multi-step answer.",
            query="Explain quantum entanglement in detail.",
            llm=llm,
            complexity_score=0.9,
            uncertainty_score=0.8,
        )
        llm.complete_structured.assert_called_once()
        assert result.verdict == "pass"

    @pytest.mark.asyncio
    async def test_llm_fail_verdict_propagates(self) -> None:
        fail_result = CritiqueResult(
            verdict="fail",
            issues=["Logical contradiction in step 3."],
            suggestions=[],
            tokens_used=0,
        )
        llm = AsyncMock()
        llm.complete_structured = AsyncMock(return_value=fail_result)

        result = await run_critique(
            answer_text="Flawed answer.",
            query="Complex reasoning question.",
            llm=llm,
            complexity_score=0.95,
            uncertainty_score=0.85,
        )
        assert result.verdict == "fail"
        assert len(result.issues) > 0


# ---------------------------------------------------------------------------
# VerifierService
# ---------------------------------------------------------------------------

class TestVerifierService:
    def _make_profile(
        self, complexity: float = 0.3, uncertainty: float = 0.2
    ):  # type: ignore[return]
        from adaptive_compiler.domain.enums import RetrievalNeed, TaskType
        from adaptive_compiler.domain.models import Budget, TaskProfile
        import uuid
        return TaskProfile(
            task_id=str(uuid.uuid4()),
            raw_task="test query",
            task_type=TaskType.DIRECT_QA,
            complexity_score=complexity,
            uncertainty_score=uncertainty,
            retrieval_need=RetrievalNeed.NONE,
            budget_allocation=Budget(
                max_tokens=500, max_llm_calls=5,
                max_retrieval_rounds=2, timeout_seconds=10.0
            ),
        )

    @pytest.mark.asyncio
    async def test_empty_answer_fails_overall(self) -> None:
        svc = VerifierService()
        llm = AsyncMock()
        result = await svc.verify(
            answer_text="",
            query="q",
            chunks=[],
            profile=self._make_profile(),
            llm=llm,
        )
        assert result.overall_passed is False
        assert result.tier2 is None
        assert result.tier3 is None

    @pytest.mark.asyncio
    async def test_no_chunks_skips_tier2(self) -> None:
        svc = VerifierService()
        llm = AsyncMock()
        result = await svc.verify(
            answer_text="A good answer about multiple topics and reasons.",
            query="q",
            chunks=[],
            profile=self._make_profile(),
            llm=llm,
        )
        assert result.tier2 is None

    @pytest.mark.asyncio
    async def test_low_complexity_skips_tier3(self) -> None:
        svc = VerifierService()
        llm = AsyncMock()
        result = await svc.verify(
            answer_text="A good answer about multiple topics and reasons.",
            query="q",
            chunks=[],
            profile=self._make_profile(complexity=0.1, uncertainty=0.1),
            llm=llm,
        )
        assert result.tier3 is None

    @pytest.mark.asyncio
    async def test_valid_answer_with_matching_chunks_passes(self) -> None:
        svc = VerifierService()
        llm = AsyncMock()
        answer = "The capital of France is Paris, a renowned European city."
        chunk = _chunk("c1", "Paris is the capital of France in Western Europe.")
        result = await svc.verify(
            answer_text=answer,
            query="What is the capital of France?",
            chunks=[chunk],
            profile=self._make_profile(),
            llm=llm,
        )
        assert result.tier1.passed is True
        assert result.tier2 is not None

    @pytest.mark.asyncio
    async def test_tier3_fail_makes_overall_fail(self) -> None:
        svc = VerifierService()
        fail_critique = CritiqueResult(
            verdict="fail", issues=["Logic error."], suggestions=[], tokens_used=10
        )
        llm = AsyncMock()
        llm.complete_structured = AsyncMock(return_value=fail_critique)

        result = await svc.verify(
            answer_text="A complex multi-step answer to a research question.",
            query="complex question",
            chunks=[],
            profile=self._make_profile(complexity=0.9, uncertainty=0.9),
            llm=llm,
        )
        assert result.overall_passed is False
        assert result.tier3 is not None
        assert result.tier3.verdict == "fail"

    @pytest.mark.asyncio
    async def test_failure_summary_populated_on_failure(self) -> None:
        svc = VerifierService()
        llm = AsyncMock()
        result = await svc.verify(
            answer_text="",
            query="q",
            chunks=[],
            profile=self._make_profile(),
            llm=llm,
        )
        assert result.failure_summary != ""


class TestDeterministicEquations:
    def test_valid_equations_pass(self) -> None:
        from adaptive_compiler.verifier.deterministic import check_math_equations

        issues = check_math_equations("Ball = 5, Bat = 100 + 5 = 105, Total = 105 + 5 = 110.")
        assert issues == []

    def test_invalid_equation_detected(self) -> None:
        from adaptive_compiler.verifier.deterministic import check_math_equations

        issues = check_math_equations("If ball is 10, then 100 + 10 = 120.")
        assert len(issues) == 1
        assert "Equation mismatch" in issues[0]


class TestCitationVerification:
    def test_aligned_citations_and_conclusion_pass(self) -> None:
        from adaptive_compiler.verifier.grounding import verify_answer_citations

        chunks = [
            _chunk(
                "c1",
                "Generated outputs pass through tiered verification checks combining deterministic AST checks and citation checks.",
            ),
            _chunk(
                "c2",
                "Selective replanning recomputes only the failed node and its downstream dependents while preserving intermediate valid outputs.",
            ),
        ]
        answer = (
            "- **Verification:** Generated outputs pass through tiered verification checks using deterministic AST checks [Doc1].\n"
            "- **Selective Replanning:** Recomputes only the failed node and its downstream dependents while preserving intermediate valid outputs [Doc2].\n\n"
            "**Conclusion:** Grounded in Docs 1 & 2."
        )
        res = verify_answer_citations(answer, chunks)
        assert res.passed is True
        assert res.warnings == []
        assert res.orphan_conclusion_citations == []
        assert res.misattributed_claims == []
        assert res.ungrounded_quotes == []

    def test_detects_orphan_conclusion_citation(self) -> None:
        from adaptive_compiler.verifier.grounding import verify_answer_citations

        chunks = [
            _chunk("c1", "Tiered verification checks generated outputs using deterministic AST checks."),
            _chunk("c2", "Selective replanning recomputes only the failed node and downstream dependents."),
        ]
        answer = (
            "- Verification checks generated outputs deterministically with AST validation [Doc1].\n"
            "- Selective replanning preserves intermediate outputs [Doc1].\n\n"
            "**Conclusion:** Grounded in Docs 1 & 2."
        )
        res = verify_answer_citations(answer, chunks)
        assert res.passed is False
        assert 2 in res.orphan_conclusion_citations
        assert any("Conclusion cites [Doc2]" in w for w in res.warnings)

    def test_detects_doc1_vs_doc2_misattribution(self) -> None:
        from adaptive_compiler.verifier.grounding import verify_answer_citations

        chunks = [
            _chunk("c1", "Generated outputs pass through tiered verification checks with deterministic AST validation."),
            _chunk("c2", "Selective replanning recomputes only the failed node and downstream dependents keeping intermediate valid outputs."),
        ]
        answer = (
            "- **Selective Replanning:** Recomputes only the failed node and downstream dependents while keeping intermediate valid outputs [Doc1].\n"
        )
        res = verify_answer_citations(answer, chunks)
        assert res.passed is False
        assert len(res.misattributed_claims) == 1
        assert any("[Doc1]" in w and "[Doc2]" in w for w in res.warnings)

    def test_detects_ungrounded_verbatim_quote(self) -> None:
        from adaptive_compiler.verifier.grounding import verify_answer_citations

        chunks = [
            _chunk("c1", "Generated outputs pass through tiered verification checks combining deterministic AST checks."),
        ]
        answer = (
            '- Verification acts as a "pre-execution safety check mechanism" before running nodes [Doc1].\n'
        )
        res = verify_answer_citations(answer, chunks)
        assert res.passed is False
        assert len(res.ungrounded_quotes) == 1
        assert any("pre-execution safety check mechanism" in w for w in res.warnings)
