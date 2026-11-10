"""Tests for EmbeddingAdapter and RerankerAdapter (fully mocked)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from adaptive_compiler.adapters.embeddings import EmbeddingAdapter
from adaptive_compiler.adapters.reranker import RerankerAdapter


# ---------------------------------------------------------------------------
# EmbeddingAdapter tests
# ---------------------------------------------------------------------------

class TestEmbeddingAdapter:
    def _make_mock_model(self, dim: int = 1024) -> MagicMock:
        model = MagicMock()
        model.get_sentence_embedding_dimension.return_value = dim
        return model

    def test_embed_query_returns_float_list(self) -> None:
        adapter = EmbeddingAdapter()
        mock_model = self._make_mock_model()
        mock_model.encode.return_value = np.array([[0.1] * 1024])

        with patch("sentence_transformers.SentenceTransformer", return_value=mock_model):
            adapter._load()
            result = adapter.embed_query("What is RAG?")

        assert isinstance(result, list)
        assert len(result) == 1024
        assert all(isinstance(v, float) for v in result)

    def test_embed_batch_returns_one_vector_per_text(self) -> None:
        adapter = EmbeddingAdapter()
        mock_model = self._make_mock_model()
        mock_model.encode.return_value = np.array([[0.1] * 1024, [0.2] * 1024])

        with patch("sentence_transformers.SentenceTransformer", return_value=mock_model):
            adapter._load()
            results = adapter.embed_batch(["text one", "text two"])

        assert len(results) == 2
        assert len(results[0]) == 1024
        assert len(results[1]) == 1024

    def test_model_loads_lazily(self) -> None:
        adapter = EmbeddingAdapter()
        assert adapter._model is None  # Not loaded yet

    def test_dimension_property_triggers_load(self) -> None:
        adapter = EmbeddingAdapter()
        mock_model = self._make_mock_model(dim=1024)

        with patch("sentence_transformers.SentenceTransformer", return_value=mock_model):
            dim = adapter.dimension

        assert dim == 1024

    def test_embed_batch_calls_encode_with_normalize(self) -> None:
        adapter = EmbeddingAdapter()
        mock_model = self._make_mock_model()
        mock_model.encode.return_value = np.array([[0.1] * 1024])

        with patch("sentence_transformers.SentenceTransformer", return_value=mock_model):
            adapter._load()
            adapter.embed_batch(["hello"])
            call_kwargs = mock_model.encode.call_args.kwargs
            assert call_kwargs.get("normalize_embeddings") is True


# ---------------------------------------------------------------------------
# RerankerAdapter tests
# ---------------------------------------------------------------------------

class TestRerankerAdapter:
    def _make_mock_reranker(self) -> MagicMock:
        reranker = MagicMock()
        reranker.compute_score.return_value = [0.9, 0.4, 0.75]
        return reranker

    def test_rerank_returns_float_scores(self) -> None:
        adapter = RerankerAdapter()
        mock_reranker = self._make_mock_reranker()

        with patch("FlagEmbedding.FlagReranker", return_value=mock_reranker):
            adapter._load()
            scores = adapter.rerank("What is RAG?", ["passage A", "passage B", "passage C"])

        assert len(scores) == 3
        assert all(isinstance(s, float) for s in scores)

    def test_rerank_chunks_sorted_descending(self) -> None:
        adapter = RerankerAdapter()
        mock_reranker = MagicMock()
        mock_reranker.compute_score.return_value = [0.4, 0.9, 0.6]

        chunks = [
            {"chunk_id": "a", "content": "low relevance"},
            {"chunk_id": "b", "content": "high relevance"},
            {"chunk_id": "c", "content": "medium relevance"},
        ]

        with patch("FlagEmbedding.FlagReranker", return_value=mock_reranker):
            adapter._load()
            ranked = adapter.rerank_chunks("query", chunks)

        assert ranked[0]["chunk_id"] == "b"
        assert ranked[1]["chunk_id"] == "c"
        assert ranked[2]["chunk_id"] == "a"

    def test_rerank_chunks_injects_rerank_score(self) -> None:
        adapter = RerankerAdapter()
        mock_reranker = MagicMock()
        mock_reranker.compute_score.return_value = [0.85]

        chunks = [{"chunk_id": "x", "content": "some passage"}]

        with patch("FlagEmbedding.FlagReranker", return_value=mock_reranker):
            adapter._load()
            ranked = adapter.rerank_chunks("query", chunks)

        assert "rerank_score" in ranked[0]
        assert ranked[0]["rerank_score"] == 0.85

    def test_rerank_chunks_empty_input_returns_empty(self) -> None:
        adapter = RerankerAdapter()
        result = adapter.rerank_chunks("query", [])
        assert result == []

    def test_model_loads_lazily(self) -> None:
        adapter = RerankerAdapter()
        assert adapter._model is None
