-- Schema initialization for Adaptive Reasoning Compiler with Adaptive RAG

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    document_id  TEXT        PRIMARY KEY,
    name         TEXT        NOT NULL,
    source_path  TEXT,
    mime_type    TEXT,
    metadata     JSONB       NOT NULL DEFAULT '{}',
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id     TEXT        PRIMARY KEY,
    document_id  TEXT        NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    content      TEXT        NOT NULL,
    metadata     JSONB       NOT NULL DEFAULT '{}',
    embedding    vector(1024),
    fts_vector   TSVECTOR    GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
ON chunks USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS chunks_fts_gin
ON chunks USING gin (fts_vector);
