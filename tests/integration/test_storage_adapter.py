"""Tests for StorageAdapter (fully mocked asyncpg — no live database needed)."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from adaptive_compiler.adapters.storage import StorageAdapter


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_pool_mock(fetch_return: list[dict[str, Any]] | None = None, fetchrow_return: object = None) -> tuple[MagicMock, AsyncMock]:
    """Build a minimal asyncpg Pool mock."""
    conn = AsyncMock()
    conn.execute = AsyncMock(return_value=None)
    conn.fetch = AsyncMock(return_value=fetch_return or [])
    conn.fetchrow = AsyncMock(return_value=fetchrow_return)
    conn.transaction = MagicMock(return_value=AsyncMock(__aenter__=AsyncMock(return_value=None), __aexit__=AsyncMock(return_value=False)))

    pool = MagicMock()
    pool.acquire = MagicMock()
    pool.acquire.return_value.__aenter__ = AsyncMock(return_value=conn)
    pool.acquire.return_value.__aexit__ = AsyncMock(return_value=False)
    pool.close = AsyncMock()
    return pool, conn


# ---------------------------------------------------------------------------
# Lifecycle tests
# ---------------------------------------------------------------------------

class TestStorageAdapterLifecycle:
    @pytest.mark.asyncio
    async def test_connect_creates_pool(self) -> None:
        adapter = StorageAdapter()
        mock_pool = MagicMock()
        with patch("adaptive_compiler.adapters.storage.asyncpg.create_pool", new=AsyncMock(return_value=mock_pool)):
            await adapter.connect()
        assert adapter._pool is mock_pool

    @pytest.mark.asyncio
    async def test_close_drains_pool(self) -> None:
        adapter = StorageAdapter()
        mock_pool = MagicMock()
        mock_pool.close = AsyncMock()
        adapter._pool = mock_pool

        await adapter.close()
        mock_pool.close.assert_awaited_once()
        assert adapter._pool is None

    @pytest.mark.asyncio
    async def test_query_before_connect_raises(self) -> None:
        adapter = StorageAdapter()
        with pytest.raises(RuntimeError, match="not connected"):
            await adapter.dense_search([0.1] * 1024)


# ---------------------------------------------------------------------------
# Schema initialization
# ---------------------------------------------------------------------------

class TestInitializeSchema:
    @pytest.mark.asyncio
    async def test_initialize_schema_executes_ddl(self) -> None:
        adapter = StorageAdapter()
        mock_pool, mock_conn = _make_pool_mock()
        adapter._pool = mock_pool

        await adapter.initialize_schema()
        assert mock_conn.execute.await_count >= 4  # extension + 2 tables + 2 indexes


# ---------------------------------------------------------------------------
# Document / chunk upsert
# ---------------------------------------------------------------------------

class TestUpsertOperations:
    @pytest.mark.asyncio
    async def test_upsert_document_calls_execute(self) -> None:
        adapter = StorageAdapter()
        mock_pool, mock_conn = _make_pool_mock()
        adapter._pool = mock_pool

        await adapter.upsert_document("doc1", "My Doc", source_path="/tmp/doc1.pdf")
        mock_conn.execute.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_upsert_chunk_calls_execute(self) -> None:
        adapter = StorageAdapter()
        mock_pool, mock_conn = _make_pool_mock()
        adapter._pool = mock_pool

        await adapter.upsert_chunk(
            chunk_id="c1",
            document_id="doc1",
            content="Some text",
            embedding=[0.1] * 1024,
        )
        mock_conn.execute.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_upsert_chunks_batch_iterates_all_chunks(self) -> None:
        adapter = StorageAdapter()
        mock_pool, mock_conn = _make_pool_mock()
        adapter._pool = mock_pool

        chunks = [
            {"chunk_id": f"c{i}", "document_id": "doc1", "content": f"text {i}", "embedding": [0.0] * 1024}
            for i in range(5)
        ]
        await adapter.upsert_chunks_batch(chunks)
        assert mock_conn.execute.await_count == 5


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

class TestSearch:
    @pytest.mark.asyncio
    async def test_dense_search_returns_parsed_rows(self) -> None:
        import json

        raw_rows = [
            {
                "chunk_id": "c1",
                "document_id": "doc1",
                "content": "text",
                "metadata": json.dumps({}),
                "dense_score": 0.95,
            }
        ]
        adapter = StorageAdapter()
        mock_pool, mock_conn = _make_pool_mock(fetch_return=raw_rows)
        adapter._pool = mock_pool

        results = await adapter.dense_search([0.1] * 1024, top_k=5)
        assert len(results) == 1
        assert results[0]["chunk_id"] == "c1"
        assert results[0]["dense_score"] == 0.95

    @pytest.mark.asyncio
    async def test_lexical_search_returns_parsed_rows(self) -> None:
        import json

        raw_rows = [
            {
                "chunk_id": "c2",
                "document_id": "doc1",
                "content": "some text",
                "metadata": json.dumps({"page": 1}),
                "lexical_score": 0.42,
            }
        ]
        adapter = StorageAdapter()
        mock_pool, mock_conn = _make_pool_mock(fetch_return=raw_rows)
        adapter._pool = mock_pool

        results = await adapter.lexical_search("some query", top_k=5)
        assert len(results) == 1
        assert results[0]["lexical_score"] == 0.42
        assert results[0]["metadata"]["page"] == 1

    @pytest.mark.asyncio
    async def test_get_chunk_returns_none_when_not_found(self) -> None:
        adapter = StorageAdapter()
        mock_pool, mock_conn = _make_pool_mock(fetchrow_return=None)
        adapter._pool = mock_pool

        result = await adapter.get_chunk("nonexistent")
        assert result is None

    @pytest.mark.asyncio
    async def test_get_chunk_returns_dict_when_found(self) -> None:
        import json

        mock_row = {
            "chunk_id": "c99",
            "document_id": "doc1",
            "content": "hello",
            "metadata": json.dumps({"page": 2}),
        }
        adapter = StorageAdapter()
        mock_pool, mock_conn = _make_pool_mock(fetchrow_return=mock_row)
        adapter._pool = mock_pool

        result = await adapter.get_chunk("c99")
        assert result is not None
        assert result["chunk_id"] == "c99"
        assert result["metadata"]["page"] == 2

    @pytest.mark.asyncio
    async def test_delete_document_calls_execute(self) -> None:
        adapter = StorageAdapter()
        mock_pool, mock_conn = _make_pool_mock()
        adapter._pool = mock_pool

        await adapter.delete_document("doc1")
        mock_conn.execute.assert_awaited_once()
