"""PostgreSQL + pgvector storage adapter.

Manages async connection pooling, schema initialization, document/chunk
persistence, dense vector (HNSW) search, and full-text search (GIN).
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import asyncpg

# Connection defaults; override via environment variables.
_DEFAULT_DSN = os.getenv(
    "ADAPTIVE_COMPILER_DB_DSN",
    "postgresql://postgres:postgres@localhost:5432/adaptive_compiler",
)
# Embedding dimension for BGE-M3
EMBEDDING_DIM = 1024


class StorageAdapter:
    """Async PostgreSQL adapter for document/chunk storage and hybrid search."""

    def __init__(self, dsn: str = _DEFAULT_DSN) -> None:
        self._dsn = dsn
        self._pool: asyncpg.Pool | None = None  # type: ignore[type-arg]

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def connect(self, min_size: int = 2, max_size: int = 10) -> None:
        """Open a connection pool. Must be called before any query methods."""
        self._pool = await asyncpg.create_pool(
            self._dsn,
            min_size=min_size,
            max_size=max_size,
        )

    async def close(self) -> None:
        """Drain and close the connection pool."""
        if self._pool:
            await self._pool.close()
            self._pool = None

    @asynccontextmanager
    async def _acquire(self) -> AsyncIterator[asyncpg.Connection]:  # type: ignore[type-arg]
        """Yield a connection from the pool."""
        if not self._pool:
            raise RuntimeError("StorageAdapter not connected. Call connect() first.")
        async with self._pool.acquire() as conn:
            yield conn  # type: ignore[misc]

    # ------------------------------------------------------------------
    # Schema initialization
    # ------------------------------------------------------------------

    async def initialize_schema(self) -> None:
        """Create extensions, tables, and indexes if they do not exist."""
        async with self._acquire() as conn:
            # Enable pgvector extension
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")

            # Documents table
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    document_id  TEXT        PRIMARY KEY,
                    name         TEXT        NOT NULL,
                    source_path  TEXT,
                    mime_type    TEXT,
                    metadata     JSONB       NOT NULL DEFAULT '{}',
                    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
                );
            """)

            # Chunks table with dense vector + FTS columns
            await conn.execute(f"""
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id     TEXT        PRIMARY KEY,
                    document_id  TEXT        NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
                    content      TEXT        NOT NULL,
                    metadata     JSONB       NOT NULL DEFAULT '{{}}',
                    embedding    vector({EMBEDDING_DIM}),
                    fts_vector   TSVECTOR    GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
                    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
                );
            """)

            # HNSW index for dense vector search (cosine distance)
            await conn.execute("""
                CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
                ON chunks USING hnsw (embedding vector_cosine_ops)
                WITH (m = 16, ef_construction = 64);
            """)

            # GIN index for full-text search
            await conn.execute("""
                CREATE INDEX IF NOT EXISTS chunks_fts_gin
                ON chunks USING gin (fts_vector);
            """)

    # ------------------------------------------------------------------
    # Document operations
    # ------------------------------------------------------------------

    async def upsert_document(
        self,
        document_id: str,
        name: str,
        source_path: str | None = None,
        mime_type: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Insert or update a document record."""
        import json

        async with self._acquire() as conn:
            await conn.execute(
                """
                INSERT INTO documents (document_id, name, source_path, mime_type, metadata)
                VALUES ($1, $2, $3, $4, $5)
                ON CONFLICT (document_id) DO UPDATE
                    SET name = EXCLUDED.name,
                        source_path = EXCLUDED.source_path,
                        mime_type = EXCLUDED.mime_type,
                        metadata = EXCLUDED.metadata;
                """,
                document_id,
                name,
                source_path,
                mime_type,
                json.dumps(metadata or {}),
            )

    # ------------------------------------------------------------------
    # Chunk operations
    # ------------------------------------------------------------------

    async def upsert_chunk(
        self,
        chunk_id: str,
        document_id: str,
        content: str,
        embedding: list[float],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Insert or update a chunk with its dense vector embedding."""
        import json

        async with self._acquire() as conn:
            await conn.execute(
                """
                INSERT INTO chunks (chunk_id, document_id, content, embedding, metadata)
                VALUES ($1, $2, $3, $4::vector, $5)
                ON CONFLICT (chunk_id) DO UPDATE
                    SET content   = EXCLUDED.content,
                        embedding = EXCLUDED.embedding,
                        metadata  = EXCLUDED.metadata;
                """,
                chunk_id,
                document_id,
                content,
                str(embedding),
                json.dumps(metadata or {}),
            )

    async def upsert_chunks_batch(
        self,
        chunks: list[dict[str, Any]],
    ) -> None:
        """Upsert multiple chunks in a single transaction.

        Each item in chunks must have keys: chunk_id, document_id, content,
        embedding (list[float]), and optionally metadata.
        """
        import json

        async with self._acquire() as conn:
            async with conn.transaction():
                for chunk in chunks:
                    await conn.execute(
                        """
                        INSERT INTO chunks (chunk_id, document_id, content, embedding, metadata)
                        VALUES ($1, $2, $3, $4::vector, $5)
                        ON CONFLICT (chunk_id) DO UPDATE
                            SET content   = EXCLUDED.content,
                                embedding = EXCLUDED.embedding,
                                metadata  = EXCLUDED.metadata;
                        """,
                        chunk["chunk_id"],
                        chunk["document_id"],
                        chunk["content"],
                        str(chunk["embedding"]),
                        json.dumps(chunk.get("metadata", {})),
                    )

    # ------------------------------------------------------------------
    # Hybrid search
    # ------------------------------------------------------------------

    async def dense_search(
        self,
        query_embedding: list[float],
        top_k: int = 20,
        document_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k chunks by cosine similarity to the query embedding."""
        import json

        filter_clause = ""
        params: list[Any] = [str(query_embedding), top_k]
        if document_ids:
            filter_clause = "AND document_id = ANY($3)"
            params.append(document_ids)

        async with self._acquire() as conn:
            rows = await conn.fetch(
                f"""
                SELECT
                    chunk_id,
                    document_id,
                    content,
                    metadata,
                    1 - (embedding <=> $1::vector) AS dense_score
                FROM chunks
                WHERE embedding IS NOT NULL
                {filter_clause}
                ORDER BY embedding <=> $1::vector
                LIMIT $2;
                """,
                *params,
            )
        return [
            {
                "chunk_id": r["chunk_id"],
                "document_id": r["document_id"],
                "content": r["content"],
                "metadata": json.loads(r["metadata"]),
                "dense_score": float(r["dense_score"]),
            }
            for r in rows
        ]

    async def lexical_search(
        self,
        query: str,
        top_k: int = 20,
        document_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k chunks by PostgreSQL full-text ts_rank score."""
        import json

        filter_clause = ""
        params: list[Any] = [query, top_k]
        if document_ids:
            filter_clause = "AND document_id = ANY($3)"
            params.append(document_ids)

        async with self._acquire() as conn:
            rows = await conn.fetch(
                f"""
                SELECT
                    chunk_id,
                    document_id,
                    content,
                    metadata,
                    ts_rank(fts_vector, plainto_tsquery('english', $1)) AS lexical_score
                FROM chunks
                WHERE fts_vector @@ plainto_tsquery('english', $1)
                {filter_clause}
                ORDER BY lexical_score DESC
                LIMIT $2;
                """,
                *params,
            )
        return [
            {
                "chunk_id": r["chunk_id"],
                "document_id": r["document_id"],
                "content": r["content"],
                "metadata": json.loads(r["metadata"]),
                "lexical_score": float(r["lexical_score"]),
            }
            for r in rows
        ]

    async def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        """Return a single chunk by ID, or None if not found."""
        import json

        async with self._acquire() as conn:
            row = await conn.fetchrow(
                "SELECT chunk_id, document_id, content, metadata FROM chunks WHERE chunk_id = $1;",
                chunk_id,
            )
        if not row:
            return None
        return {
            "chunk_id": row["chunk_id"],
            "document_id": row["document_id"],
            "content": row["content"],
            "metadata": json.loads(row["metadata"]),
        }

    async def delete_document(self, document_id: str) -> None:
        """Delete a document and cascade-delete all its chunks."""
        async with self._acquire() as conn:
            await conn.execute(
                "DELETE FROM documents WHERE document_id = $1;", document_id
            )
