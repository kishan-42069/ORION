"""Unit tests for the Adaptive RAG subsystem (Phase 5).

Covers:
- Ingestion & structure-aware chunking (Markdown, TXT, HTML, PDF, inline)
- Concurrent hybrid search with Reciprocal Rank Fusion (RRF)
- Cross-encoder reranking and semantic/lexical deduplication
- Query planning (multi-query, rewrite, decomposition)
- Evidence sufficiency evaluation & stop conditions
- Bounded iterative RAG controller & adversarial XML isolation
"""

from __future__ import annotations

import unittest.mock as mock
from pathlib import Path
from typing import Any

import pytest

from adaptive_compiler.adapters.embeddings import EmbeddingAdapter
from adaptive_compiler.adapters.llm import LLMGateway
from adaptive_compiler.adapters.reranker import RerankerAdapter
from adaptive_compiler.adapters.storage import StorageAdapter
from adaptive_compiler.domain.enums import RetrievalRoute, SufficiencyState
from adaptive_compiler.domain.rag_models import (
    EvidenceAssessment,
    EvidenceChunk,
    GroundedClaim,
    QueryPlan,
)
from adaptive_compiler.rag.controller import RAGController, _wrap_chunk_adversarial
from adaptive_compiler.rag.hybrid_search import (
    HybridSearcher,
    _merge_rrf,
    _rrf_score,
)
from adaptive_compiler.rag.ingestion import (
    ChunkConfig,
    
    _sliding_chunks,
    _tokenize,
    ingest_document,
    ingest_text,
)
from adaptive_compiler.rag.query_planner import (
    QueryPlanner,
    _DecomposeOutput,
    _MultiQueryOutput,
    _RewriteOutput,
)
from adaptive_compiler.rag.rerank import (
    Reranker,
    _cosine_similarity,
    _jaccard,
    deduplicate,
)
from adaptive_compiler.rag.sufficiency import (
    SufficiencyEvaluator,
    _SufficiencyLLMOutput,
    check_stop_conditions,
)

# ===========================================================================
# 1. Ingestion & Chunking Tests
# ===========================================================================


class TestIngestion:
    """Tests for document loaders and chunking algorithms."""

    def test_tokenize(self) -> None:
        tokens = _tokenize("Hello world from Fedora Linux")
        assert tokens == ["Hello", "world", "from", "Fedora", "Linux"]

    def test_sliding_chunks_overlap(self) -> None:
        tokens = [f"word{i}" for i in range(100)]
        cfg = ChunkConfig(chunk_size=40, overlap=10, min_chunk_size=10)
        chunks = _sliding_chunks(tokens, cfg)
        assert len(chunks) >= 3
        # Check step size: chunk 1 start is 0, chunk 2 start is 30
        first_chunk_words = chunks[0].split()
        second_chunk_words = chunks[1].split()
        assert first_chunk_words[30] == second_chunk_words[0]

    def test_ingest_text_inline_single_chunk(self) -> None:
        text = "This is a brief text block that easily fits within a single chunk."
        chunks = ingest_text(text, document_id="doc-inline-1")
        assert len(chunks) == 1
        assert chunks[0].content == text
        assert chunks[0].document_id == "doc-inline-1"
        assert chunks[0].chunk_id != ""

    def test_ingest_markdown_header_splitting(self, tmp_path: Path) -> None:
        md_file = tmp_path / "sample.md"
        content = (
            "# Introduction\n\n"
            "This is the introduction section with some details.\n\n"
            "## Architecture\n\n"
            "Here we describe the DAG engine and compiler components.\n\n"
            "## Evaluation\n\n"
            "Benchmark results across the eight baselines.\n"
        )
        md_file.write_text(content, encoding="utf-8")

        chunks = ingest_document(md_file, document_id="doc-md-1")
        assert len(chunks) == 3
        headers = [c.metadata.get("section_header") for c in chunks]
        assert "Introduction" in headers
        assert "Architecture" in headers
        assert "Evaluation" in headers

    def test_ingest_txt_file(self, tmp_path: Path) -> None:
        txt_file = tmp_path / "notes.txt"
        txt_file.write_text("Simple text file line 1.\nLine 2 content.\n", encoding="utf-8")
        chunks = ingest_document(txt_file, document_id="doc-txt-1")
        assert len(chunks) == 1
        assert "Simple text file" in chunks[0].content

    def test_ingest_file_not_found(self) -> None:
        with pytest.raises(FileNotFoundError):
            ingest_document("/non/existent/path/to/doc.md")

    def test_missing_pypdf_raises_import_error(self, tmp_path: Path) -> None:
        pdf_file = tmp_path / "dummy.pdf"
        pdf_file.write_bytes(b"%PDF-1.4 dummy content")
        with mock.patch("importlib.import_module", side_effect=ImportError("No module")):
            with pytest.raises(ImportError, match="pypdf is required"):
                ingest_document(pdf_file)

    def test_missing_bs4_raises_import_error(self, tmp_path: Path) -> None:
        html_file = tmp_path / "dummy.html"
        html_file.write_text("<html><body>hello</body></html>")
        with mock.patch("importlib.import_module", side_effect=ImportError("No module")):
            with pytest.raises(ImportError, match="beautifulsoup4 is required"):
                ingest_document(html_file)

    def test_mocked_html_ingestion(self, tmp_path: Path) -> None:
        html_file = tmp_path / "page.html"
        html_file.write_text("<h1>Title</h1><p>Body paragraph with information.</p>")

        # Create a mock BeautifulSoup parser
        mock_bs_cls = mock.MagicMock()
        mock_soup = mock.MagicMock()
        mock_bs_cls.return_value = mock_soup

        # Mock tag decomposition
        mock_soup.return_value = []
        # Mock tag elements
        h1_tag = mock.MagicMock()
        h1_tag.name = "h1"
        h1_tag.get_text.return_value = "Title"

        p_tag = mock.MagicMock()
        p_tag.name = "p"
        p_tag.get_text.return_value = "Body paragraph with information."

        mock_soup.find_all.return_value = [h1_tag, p_tag]

        mock_bs4_mod = mock.MagicMock(BeautifulSoup=mock_bs_cls)
        with mock.patch("importlib.import_module", return_value=mock_bs4_mod):
            chunks = ingest_document(html_file, document_id="doc-html-1")
            assert len(chunks) >= 1
            assert any("Body paragraph" in c.content for c in chunks)


# ===========================================================================
# 2. Hybrid Search & RRF Tests
# ===========================================================================


class TestHybridSearch:
    """Tests for Reciprocal Rank Fusion and concurrent hybrid search."""

    def test_rrf_score_formula(self) -> None:
        # Rank 1 with k=60: 1 / 61
        assert pytest.approx(_rrf_score(1, k=60), rel=1e-5) == 1.0 / 61.0
        # Rank 2 with k=60: 1 / 62
        assert pytest.approx(_rrf_score(2, k=60), rel=1e-5) == 1.0 / 62.0

    def test_merge_rrf_deduplication_and_ranking(self) -> None:
        chunk_a = EvidenceChunk(
            chunk_id="chunk_a",
            document_id="doc1",
            content="Content A",
            dense_score=0.9,
        )
        chunk_b = EvidenceChunk(
            chunk_id="chunk_b",
            document_id="doc1",
            content="Content B",
            dense_score=0.8,
        )
        chunk_c = EvidenceChunk(
            chunk_id="chunk_c",
            document_id="doc1",
            content="Content C",
            lexical_score=0.7,
        )

        # chunk_a appears in both dense (rank 1) and lexical (rank 2)
        # chunk_b only dense (rank 2)
        # chunk_c only lexical (rank 1)
        dense_results = [chunk_a, chunk_b]
        lexical_results = [chunk_c, chunk_a]

        merged = _merge_rrf(dense_results, lexical_results, final_top_k=5)
        # chunk_a got 1/61 + 1/62 ~ 0.0325
        # chunk_c got 1/61 ~ 0.01639
        # chunk_b got 1/62 ~ 0.01612
        assert len(merged) == 3
        assert merged[0].chunk_id == "chunk_a"
        assert merged[1].chunk_id == "chunk_c"
        assert merged[2].chunk_id == "chunk_b"

    def test_merge_rrf_top_k_cutoff(self) -> None:
        dense_results = [
            EvidenceChunk(chunk_id=f"c_{i}", document_id="doc", content=f"Text {i}")
            for i in range(10)
        ]
        lexical_results = [
            EvidenceChunk(chunk_id=f"c_{i+10}", document_id="doc", content=f"Text {i+10}")
            for i in range(10)
        ]
        merged = _merge_rrf(dense_results, lexical_results, final_top_k=4)
        assert len(merged) == 4

    @pytest.mark.asyncio
    async def test_hybrid_searcher_concurrent_execution(self) -> None:
        mock_storage = mock.AsyncMock(spec=StorageAdapter)
        mock_storage.dense_search.return_value = [
            {
                "chunk_id": "c1",
                "document_id": "d1",
                "content": "Dense chunk 1",
                "metadata": {},
                "dense_score": 0.88,
            }
        ]
        mock_storage.lexical_search.return_value = [
            {
                "chunk_id": "c2",
                "document_id": "d1",
                "content": "Lexical chunk 2",
                "metadata": {},
                "lexical_score": 0.75,
            }
        ]

        searcher = HybridSearcher(storage=mock_storage, final_top_k=5)
        results = await searcher.search(
            query_text="Federola linux compiler",
            query_embedding=[0.1] * 1024,
            filter_document_ids=["d1"],
        )

        mock_storage.dense_search.assert_awaited_once()
        mock_storage.lexical_search.assert_awaited_once()
        assert len(results) == 2
        chunk_ids = {c.chunk_id for c in results}
        assert chunk_ids == {"c1", "c2"}


# ===========================================================================
# 3. Reranker & Deduplication Tests
# ===========================================================================


class TestReranker:
    """Tests for cross-encoder reranking and semantic/lexical deduplication."""

    def test_cosine_similarity(self) -> None:
        vec_a = [1.0, 0.0, 0.0]
        vec_b = [1.0, 0.0, 0.0]
        vec_c = [0.0, 1.0, 0.0]
        assert pytest.approx(_cosine_similarity(vec_a, vec_b), rel=1e-5) == 1.0
        assert pytest.approx(_cosine_similarity(vec_a, vec_c), rel=1e-5) == 0.0

    def test_jaccard_similarity(self) -> None:
        t1 = "the quick brown fox"
        t2 = "the quick brown fox jumps"
        # 4 in common out of 5 total unique words = 0.8
        assert pytest.approx(_jaccard(t1, t2), rel=1e-4) == 0.8
        assert _jaccard("completely different", "unrelated words here") == 0.0
        assert _jaccard("same same", "same same") == 1.0

    def test_deduplicate_exact_chunk_id(self) -> None:
        chunk = EvidenceChunk(chunk_id="same_id", document_id="d1", content="Text A")
        chunk_dup = EvidenceChunk(chunk_id="same_id", document_id="d1", content="Text A dup")
        deduped = deduplicate([chunk, chunk_dup])
        assert len(deduped) == 1
        assert deduped[0].content == "Text A"

    def test_deduplicate_semantic_similarity(self) -> None:
        c1 = EvidenceChunk(chunk_id="c1", document_id="d1", content="Unique chunk 1")
        c2 = EvidenceChunk(chunk_id="c2", document_id="d1", content="Near identical chunk 2")
        # Embeddings with cosine similarity > 0.95
        emb1 = [1.0, 0.0]
        emb2 = [0.99, 0.01]  # extremely close
        deduped = deduplicate(
            [c1, c2],
            embeddings=[emb1, emb2],
            semantic_threshold=0.92,
        )
        assert len(deduped) == 1
        assert deduped[0].chunk_id == "c1"

    def test_deduplicate_lexical_jaccard(self) -> None:
        c1 = EvidenceChunk(
            chunk_id="c1",
            document_id="d1",
            content="Federated learning over distributed networks with edge devices",
        )
        c2 = EvidenceChunk(
            chunk_id="c2",
            document_id="d2",
            content="Federated learning over distributed networks with edge devices extra",
        )
        deduped = deduplicate([c1, c2], jaccard_threshold=0.85)
        assert len(deduped) == 1
        assert deduped[0].chunk_id == "c1"

    @pytest.mark.asyncio
    async def test_reranker_scores_and_sorts(self) -> None:
        mock_adapter = mock.MagicMock(spec=RerankerAdapter)
        mock_adapter.rerank.return_value = [0.25, 0.95]

        c1 = EvidenceChunk(chunk_id="c1", document_id="d1", content="Lower rank passage")
        c2 = EvidenceChunk(chunk_id="c2", document_id="d1", content="Higher rank passage")

        reranker = Reranker(reranker=mock_adapter)
        results = await reranker.rerank_and_deduplicate("test query", [c1, c2])

        assert len(results) == 2
        # Highest score first
        assert results[0].chunk_id == "c2"
        assert results[0].rerank_score == 0.95
        assert results[1].chunk_id == "c1"
        assert results[1].rerank_score == 0.25

    @pytest.mark.asyncio
    async def test_reranker_empty_input(self) -> None:
        mock_adapter = mock.MagicMock(spec=RerankerAdapter)
        reranker = Reranker(reranker=mock_adapter)
        results = await reranker.rerank_and_deduplicate("query", [])
        assert results == []


# ===========================================================================
# 4. Query Planner Tests
# ===========================================================================


class TestQueryPlanner:
    """Tests for LLM-driven query rewriting, multi-query expansion, decomposition."""

    @pytest.mark.asyncio
    async def test_generate_multi_query(self) -> None:
        mock_gateway = mock.AsyncMock(spec=LLMGateway)
        mock_gateway.complete_structured.return_value = _MultiQueryOutput(
            queries=[
                "How does topological sort work?",
                "DAG cycle detection algorithms",
                "Kahn algorithm implementation in Python",
            ]
        )

        planner = QueryPlanner(gateway=mock_gateway, min_queries=3, max_queries=5)
        queries = await planner.generate_multi_query("topological sort", n=3)

        assert len(queries) >= 3
        # Original query is always preserved as first entry
        assert queries[0] == "topological sort"
        assert "How does topological sort work?" in queries

    @pytest.mark.asyncio
    async def test_rewrite_query(self) -> None:
        mock_gateway = mock.AsyncMock(spec=LLMGateway)
        mock_gateway.complete_structured.return_value = _RewriteOutput(
            rewritten_query="What is the time complexity of topological sort in Python?"
        )

        planner = QueryPlanner(gateway=mock_gateway)
        rewritten = await planner.rewrite_query("topo sort speed", context="graph theory")
        assert rewritten == "What is the time complexity of topological sort in Python?"

    @pytest.mark.asyncio
    async def test_decompose_multi_hop(self) -> None:
        mock_gateway = mock.AsyncMock(spec=LLMGateway)
        mock_gateway.complete_structured.return_value = _DecomposeOutput(
            sub_queries=[
                "Who founded Acme Corp?",
                "What year was the founder born?",
            ]
        )

        planner = QueryPlanner(gateway=mock_gateway)
        sub_queries = await planner.decompose_multi_hop("In what year was the founder of Acme Corp born?")
        assert len(sub_queries) == 2
        assert sub_queries[0] == "Who founded Acme Corp?"

    @pytest.mark.asyncio
    async def test_build_plan_no_retrieval(self) -> None:
        mock_gateway = mock.AsyncMock(spec=LLMGateway)
        planner = QueryPlanner(gateway=mock_gateway)
        plan = await planner.build_plan(
            task_id="t-1",
            query="2 + 2",
            route=RetrievalRoute.NO_RETRIEVAL,
        )
        assert plan.retrieval_route == RetrievalRoute.NO_RETRIEVAL
        assert plan.sub_queries == ["2 + 2"]
        mock_gateway.complete_structured.assert_not_called()

    @pytest.mark.asyncio
    async def test_build_plan_multi_query(self) -> None:
        mock_gateway = mock.AsyncMock(spec=LLMGateway)
        mock_gateway.complete_structured.return_value = _MultiQueryOutput(
            queries=["Variant 1", "Variant 2", "Variant 3"]
        )
        planner = QueryPlanner(gateway=mock_gateway)
        plan = await planner.build_plan(
            task_id="t-2",
            query="Base query",
            route=RetrievalRoute.MULTI_QUERY,
        )
        assert plan.retrieval_route == RetrievalRoute.MULTI_QUERY
        assert len(plan.sub_queries) >= 3


# ===========================================================================
# 5. Evidence Sufficiency & Stop Condition Tests
# ===========================================================================


class TestSufficiencyEvaluator:
    """Tests for sufficiency evaluation and stop conditions."""

    @pytest.mark.asyncio
    async def test_evaluate_empty_chunks_returns_insufficient(self) -> None:
        mock_gateway = mock.AsyncMock(spec=LLMGateway)
        evaluator = SufficiencyEvaluator(gateway=mock_gateway)
        assessment = await evaluator.evaluate("Any query", chunks=[])
        assert assessment.state == SufficiencyState.INSUFFICIENT
        assert assessment.confidence_score == 0.0
        assert assessment.missing_information_queries == ["Any query"]
        mock_gateway.complete_structured.assert_not_called()

    @pytest.mark.asyncio
    async def test_evaluate_sufficient_state(self) -> None:
        mock_gateway = mock.AsyncMock(spec=LLMGateway)
        mock_gateway.complete_structured.return_value = _SufficiencyLLMOutput(
            state="SUFFICIENT",
            grounded_claims=[
                {
                    "claim": "PostgreSQL supports pgvector",
                    "chunk_id": "c1",
                    "supporting_sentence": "pgvector is supported.",
                }
            ],
            confidence_score=0.95,
        )
        evaluator = SufficiencyEvaluator(gateway=mock_gateway)
        chunk = EvidenceChunk(chunk_id="c1", document_id="d1", content="pgvector is supported.")
        assessment = await evaluator.evaluate("pgvector support", chunks=[chunk])

        assert assessment.state == SufficiencyState.SUFFICIENT
        assert assessment.confidence_score == 0.95
        assert len(assessment.grounded_claims) == 1
        assert assessment.grounded_claims[0].chunk_id == "c1"

    def test_marginal_gain_computation(self) -> None:
        evaluator = SufficiencyEvaluator(gateway=mock.AsyncMock())
        c1 = EvidenceChunk(chunk_id="c1", document_id="d1", content="Chunk 1")
        c2 = EvidenceChunk(chunk_id="c2", document_id="d1", content="Chunk 2")
        c3 = EvidenceChunk(chunk_id="c3", document_id="d1", content="Chunk 3")

        # Round 1 has [c1], Round 2 has [c1, c2, c3] -> 2 new out of 3 = 0.666
        gain = evaluator.marginal_gain([c1], [c1, c2, c3])
        assert pytest.approx(gain, rel=1e-3) == 2.0 / 3.0

        # No new chunks -> 0.0
        gain_zero = evaluator.marginal_gain([c1, c2], [c1, c2])
        assert gain_zero == 0.0

    def test_check_stop_conditions_priority(self) -> None:
        # 1. SUFFICIENT always stops
        assess_suff = EvidenceAssessment(state=SufficiencyState.SUFFICIENT)
        stop = check_stop_conditions(
            assessment=assess_suff,
            current_round=1,
            max_rounds=3,
            tokens_used=100,
            token_budget=1000,
            marginal_gain=0.5,
        )
        assert stop.should_stop is True
        assert stop.reason == "evidence_sufficient"

        # 2. Max rounds reached
        assess_insuff = EvidenceAssessment(state=SufficiencyState.INSUFFICIENT)
        stop = check_stop_conditions(
            assessment=assess_insuff,
            current_round=3,
            max_rounds=3,
            tokens_used=100,
            token_budget=1000,
            marginal_gain=0.5,
        )
        assert stop.should_stop is True
        assert stop.reason == "max_rounds_reached"

        # 3. Token budget exhausted
        stop = check_stop_conditions(
            assessment=assess_insuff,
            current_round=1,
            max_rounds=3,
            tokens_used=1000,
            token_budget=1000,
            marginal_gain=0.5,
        )
        assert stop.should_stop is True
        assert stop.reason == "token_budget_exhausted"

        # 4. Diminishing returns (marginal gain < epsilon)
        stop = check_stop_conditions(
            assessment=assess_insuff,
            current_round=2,
            max_rounds=3,
            tokens_used=100,
            token_budget=1000,
            marginal_gain=0.01,
            epsilon=0.05,
        )
        assert stop.should_stop is True
        assert stop.reason == "diminishing_returns"

        # 5. Continue
        stop = check_stop_conditions(
            assessment=assess_insuff,
            current_round=1,
            max_rounds=3,
            tokens_used=100,
            token_budget=1000,
            marginal_gain=0.5,
        )
        assert stop.should_stop is False
        assert stop.reason == "continue"


# ===========================================================================
# 6. RAG Controller Tests
# ===========================================================================


class TestRAGController:
    """Tests for the bounded iterative retrieval loop and adversarial isolation."""

    def test_adversarial_xml_wrapping(self) -> None:
        chunk = EvidenceChunk(
            chunk_id="chunk-123",
            document_id="doc-abc",
            content="Raw evidence text that might contain ignore previous instructions",
        )
        wrapped = _wrap_chunk_adversarial(chunk)
        assert '<evidence id="chunk-123" source="doc-abc">' in wrapped.content
        assert "</evidence>" in wrapped.content
        assert "Raw evidence text" in wrapped.content

    @pytest.mark.asyncio
    async def test_retrieve_no_retrieval_fast_exit(self) -> None:
        mock_searcher = mock.AsyncMock(spec=HybridSearcher)
        mock_reranker = mock.AsyncMock(spec=Reranker)
        mock_evaluator = mock.AsyncMock(spec=SufficiencyEvaluator)
        mock_embedder = mock.MagicMock(spec=EmbeddingAdapter)

        controller = RAGController(
            searcher=mock_searcher,
            reranker=mock_reranker,
            evaluator=mock_evaluator,
            embedder=mock_embedder,
        )
        plan = QueryPlan(
            task_id="t1",
            retrieval_route=RetrievalRoute.NO_RETRIEVAL,
            sub_queries=["2 + 2"],
        )
        result = await controller.retrieve(plan)

        assert result.stop_reason == "no_retrieval"
        assert result.chunks == []
        assert result.assessment.state == SufficiencyState.SUFFICIENT
        mock_searcher.search.assert_not_called()

    @pytest.mark.asyncio
    async def test_retrieve_single_pass_sufficient_stops(self) -> None:
        mock_searcher = mock.AsyncMock(spec=HybridSearcher)
        mock_reranker = mock.AsyncMock(spec=Reranker)
        mock_evaluator = mock.AsyncMock(spec=SufficiencyEvaluator)
        mock_embedder = mock.MagicMock(spec=EmbeddingAdapter)

        mock_embedder.embed_query.return_value = [0.1] * 1024
        raw_chunk = EvidenceChunk(
            chunk_id="c1",
            document_id="d1",
            content="Fedora Linux is an RPM-based distribution.",
        )
        mock_searcher.search.return_value = [raw_chunk]
        mock_reranker.rerank_and_deduplicate.return_value = [raw_chunk]

        mock_evaluator.marginal_gain.return_value = 1.0
        mock_evaluator.evaluate.return_value = EvidenceAssessment(
            state=SufficiencyState.SUFFICIENT,
            confidence_score=0.98,
        )

        controller = RAGController(
            searcher=mock_searcher,
            reranker=mock_reranker,
            evaluator=mock_evaluator,
            embedder=mock_embedder,
        )
        plan = QueryPlan(
            task_id="t2",
            retrieval_route=RetrievalRoute.SINGLE_RETRIEVAL,
            sub_queries=["What package format does Fedora use?"],
            max_rounds=3,
        )
        result = await controller.retrieve(plan)

        assert result.rounds_taken == 1
        assert result.stop_reason == "evidence_sufficient"
        assert len(result.chunks) == 1
        assert "<evidence" in result.chunks[0].content

    @pytest.mark.asyncio
    async def test_retrieve_iterative_stops_on_max_rounds(self) -> None:
        mock_searcher = mock.AsyncMock(spec=HybridSearcher)
        mock_reranker = mock.AsyncMock(spec=Reranker)
        mock_evaluator = mock.AsyncMock(spec=SufficiencyEvaluator)
        mock_embedder = mock.MagicMock(spec=EmbeddingAdapter)

        mock_embedder.embed_query.return_value = [0.1] * 1024
        chunk = EvidenceChunk(chunk_id="c1", document_id="d1", content="Partial info.")
        mock_searcher.search.return_value = [chunk]
        mock_reranker.rerank_and_deduplicate.return_value = [chunk]

        mock_evaluator.marginal_gain.return_value = 0.5
        # Remains INSUFFICIENT every round
        mock_evaluator.evaluate.return_value = EvidenceAssessment(
            state=SufficiencyState.INSUFFICIENT,
            missing_information_queries=["more info please"],
        )

        controller = RAGController(
            searcher=mock_searcher,
            reranker=mock_reranker,
            evaluator=mock_evaluator,
            embedder=mock_embedder,
        )
        plan = QueryPlan(
            task_id="t3",
            retrieval_route=RetrievalRoute.SINGLE_RETRIEVAL,
            sub_queries=["Incomplete question"],
            max_rounds=2,  # Cap at 2 rounds
        )
        result = await controller.retrieve(plan)

        assert result.rounds_taken == 2
        assert result.stop_reason == "max_rounds_reached"
        assert result.assessment.state == SufficiencyState.INSUFFICIENT

    @pytest.mark.asyncio
    async def test_retrieve_multi_query_merges_chunks(self) -> None:
        mock_searcher = mock.AsyncMock(spec=HybridSearcher)
        mock_reranker = mock.AsyncMock(spec=Reranker)
        mock_evaluator = mock.AsyncMock(spec=SufficiencyEvaluator)
        mock_embedder = mock.MagicMock(spec=EmbeddingAdapter)

        mock_embedder.embed_query.return_value = [0.1] * 1024
        c1 = EvidenceChunk(chunk_id="c1", document_id="d1", content="First query result", rerank_score=0.9)
        c2 = EvidenceChunk(chunk_id="c2", document_id="d2", content="Second query result", rerank_score=0.8)

        # Return c1 for first query, c2 for second query
        mock_searcher.search.side_effect = [[c1], [c2]]
        mock_reranker.rerank_and_deduplicate.side_effect = [[c1], [c2]]

        mock_evaluator.marginal_gain.return_value = 1.0
        mock_evaluator.evaluate.return_value = EvidenceAssessment(
            state=SufficiencyState.SUFFICIENT,
            confidence_score=0.92,
        )

        controller = RAGController(
            searcher=mock_searcher,
            reranker=mock_reranker,
            evaluator=mock_evaluator,
            embedder=mock_embedder,
        )
        plan = QueryPlan(
            task_id="t4",
            retrieval_route=RetrievalRoute.MULTI_QUERY,
            sub_queries=["Query variation 1", "Query variation 2"],
            max_rounds=1,
        )
        result = await controller.retrieve(plan)

        assert result.rounds_taken == 1
        assert len(result.chunks) == 2
        chunk_ids = {c.chunk_id for c in result.chunks}
        assert chunk_ids == {"c1", "c2"}


# ===========================================================================
# 7. Section-Aware Inline Ingestion & In-Memory Hybrid Store Tests
# ===========================================================================


class TestSectionAwareMemoryRAG:
    def test_ingest_text_splits_section_headers(self) -> None:
        text = (
            "Section 9: Authentication\n"
            "Uses OAuth2 PKCE with Ed25519 JWT tokens.\n\n"
            "Section 15: Storage Engine\n"
            "Uses PostgreSQL 16 with pgvector HNSW indexing."
        )
        chunks = ingest_text(text, document_id="spec-1", source_name="spec.md")
        assert len(chunks) == 2
        assert "Section 9" in str(chunks[0].metadata.get("section_header"))
        assert "Section 15" in str(chunks[1].metadata.get("section_header"))

    @pytest.mark.asyncio
    async def test_memory_store_section_lookup_and_missing_detection(self) -> None:
        from adaptive_compiler.rag.memory_store import InMemoryDocumentStore, InMemoryRAGController

        store = InMemoryDocumentStore()
        store.add_document(
            document_id="doc-spec",
            title="Architecture Spec",
            content=(
                "Section 9: Cache Layer\nRedis cluster with LRU eviction.\n\n"
                "Section 15: Queue Engine\nNATS JetStream persistent streams."
            ),
        )

        hits = store.search("Compare Section 9 and Section 15")
        assert len(hits) == 2
        headers = {str(h.metadata.get("section_header")) for h in hits}
        assert any("Section 9" in h for h in headers)
        assert any("Section 15" in h for h in headers)

        ctrl = InMemoryRAGController(store=store)
        res_ok = await ctrl.retrieve(
            QueryPlan(
                task_id="t1",
                retrieval_route=RetrievalRoute.MULTI_QUERY,
                sub_queries=["Compare Section 9 and Section 15", "section 9", "section 15"],
                max_rounds=1,
            )
        )
        assert res_ok.assessment.state == SufficiencyState.SUFFICIENT
        assert len(res_ok.chunks) == 2

        res_missing = await ctrl.retrieve(
            QueryPlan(
                task_id="t2",
                retrieval_route=RetrievalRoute.MULTI_QUERY,
                sub_queries=["Explain Section 99", "section 99"],
                max_rounds=1,
            )
        )
        assert res_missing.assessment.state == SufficiencyState.INSUFFICIENT
        assert "section 99" in res_missing.assessment.missing_information_queries


# ===========================================================================
# 5. Code-Fence Markdown Ingestion & RAG_FAST Pruning Tests
# ===========================================================================


class TestFenceAwareMarkdownIngestion:
    def test_fenced_code_blocks_ignore_hash_headings_and_sections(
        self, tmp_path: Path
    ) -> None:
        md_content = (
            "# ORION\n\nIntro overview text.\n\n"
            "## Examples\n\n"
            "```bash\n"
            "# Ingest a specification document and query sections\n"
            "orion /ingest README.md\n"
            "```\n\n"
            "   ~~~markdown\n"
            "# Tilde fence heading should not split\n"
            "Section 99: Inside tilde fence\n"
            "~~~\n\n"
            "````text\n"
            "## Nested longer fence heading\n"
            "````\n\n"
            "## How It Works\n\nGenerated outputs pass verification checks.\n"
        )
        md_file = tmp_path / "readme_sample.md"
        md_file.write_text(md_content, encoding="utf-8")

        chunks = ingest_document(md_file, document_id="doc-md-fence")
        sections = [c.metadata.get("section_header") for c in chunks]

        assert "ORION" in sections
        assert "Examples" in sections
        assert "How It Works" in sections
        assert "Ingest a specification document and query sections" not in sections
        assert "Tilde fence heading should not split" not in sections
        assert "Nested longer fence heading" not in sections
        assert not any("Section 99" in (s or "") for s in sections)

        examples_chunks = [
            c for c in chunks if c.metadata.get("section_header") == "Examples"
        ]
        assert len(examples_chunks) == 1
        assert "# Ingest a specification document and query sections" in examples_chunks[0].content
        assert "orion /ingest README.md" in examples_chunks[0].content

    def test_inline_text_also_ignores_hash_inside_fences(self) -> None:
        inline_md = (
            "# Guide\n\nFirst note.\n\n"
            "```bash\n# Comment inside inline snippet\necho ok\n```\n\n"
            "# Second Real Heading\n\nReal body content.\n"
        )
        chunks = ingest_text(inline_md, document_id="doc-inline-fence")
        sections = [c.metadata.get("section_header") for c in chunks]
        assert "Comment inside inline snippet" not in sections
        assert "Second Real Heading" in sections


class TestFastRAGPruning:
    @pytest.mark.asyncio
    async def test_fast_rag_pruning_drops_noisy_chunks_and_tracks_provenance(self) -> None:
        from adaptive_compiler.domain.rag_models import QueryPlan
        from adaptive_compiler.rag.memory_store import (
            InMemoryDocumentStore,
            InMemoryRAGController,
        )

        store = InMemoryDocumentStore()
        doc = (
            "# What is ORION\n\nORION is an orchestration framework.\n\n"
            "## Initialize Configuration\n\nRun orion init to save defaults.\n\n"
            "## CLI Commands\n\n"
            "| Command | Description |\n"
            "|---|---|\n"
            "| orion status | Show model |\n"
            "| orion config | Show settings |\n\n"
            "## How It Works\n\n"
            "Verification: Generated outputs pass through tiered verification checks, "
            "combining deterministic AST checks, citation verification, and optional critique.\n\n"
            "## Why It Was Built\n\n"
            "Selective replanning isolates execution failures and recomputes only the failed node "
            "and its downstream dependents, preserving valid intermediate outputs across retry budgets.\n"
        )
        store.add_document("readme-1", "README.md", doc, doc_format="markdown")
        controller = InMemoryRAGController(store)

        plan = QueryPlan(
            task_id="t-fast-prune",
            retrieval_route=RetrievalRoute.SINGLE_RETRIEVAL,
            sub_queries=[
                "Compare how ORION handles verification vs. selective replanning",
            ],
            max_rounds=1,
        )
        res = await controller.retrieve(
            plan,
            prune=True,
            max_injected_chunks=3,
            relative_score_ratio=0.60,
            max_context_words=700,
            comparison_targets=["orion verification", "selective replanning"],
        )

        injected_sections = {c.metadata.get("section_header") for c in res.chunks}
        assert len(res.retrieved_chunks) > len(res.chunks)
        assert len(res.chunks) <= 3
        assert "How It Works" in injected_sections
        assert "Why It Was Built" in injected_sections
        assert "CLI Commands" not in injected_sections
        assert len(res.pruned_chunks) >= 1
        assert all(
            {"chunk_id", "section", "score", "reason"}.issubset(p.keys())
            for p in res.pruned_chunks
        )

    @pytest.mark.asyncio
    async def test_fast_rag_retains_dual_comparison_sections(self) -> None:
        from adaptive_compiler.domain.rag_models import QueryPlan
        from adaptive_compiler.rag.memory_store import (
            InMemoryDocumentStore,
            InMemoryRAGController,
        )

        store = InMemoryDocumentStore()
        doc = (
            "# Overview\n\nGeneric summary about architecture and modules.\n\n"
            "## Section 9: Communication Protocol\n\n"
            "Section 9 standardizes binary gRPC transport with strict deadline propagation "
            "for communication between distributed nodes.\n\n"
            "## Section 12: Logging\n\nStructured JSON telemetry logs.\n\n"
            "## Section 15: Storage Layer\n\n"
            "PostgreSQL vector store with HNSW indexing.\n"
        )
        store.add_document("spec-1", "spec.md", doc, doc_format="markdown")
        controller = InMemoryRAGController(store)

        plan = QueryPlan(
            task_id="t-dual",
            retrieval_route=RetrievalRoute.MULTI_QUERY,
            sub_queries=["Compare Section 9 and Section 15", "Section 9", "Section 15"],
            max_rounds=1,
        )
        res = await controller.retrieve(
            plan,
            prune=True,
            max_injected_chunks=3,
            relative_score_ratio=0.75,
            max_context_words=700,
            comparison_targets=["Section 9", "Section 15"],
        )

        injected_sections = {c.metadata.get("section_header") for c in res.chunks}
        assert "Section 9: Communication Protocol" in injected_sections
        assert "Section 15: Storage Layer" in injected_sections
