-- The database of one embedding model: a row that names the model, and its chunks with their documents.
-- The vectors table is created in code, because its columns depend on the dimensions of the model.
CREATE TABLE index_metadata (
    model_id TEXT NOT NULL,
    dimensions INTEGER NOT NULL,
    fingerprint TEXT NOT NULL
);

CREATE TABLE chunks (
    chunk_id INTEGER PRIMARY KEY,
    document_id TEXT NOT NULL,
    source TEXT NOT NULL,
    title TEXT NOT NULL,
    digest TEXT NOT NULL,
    chunk_text TEXT,
    processed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (document_id, digest)
);

-- Finds every document that holds the same chunk text.
CREATE INDEX chunks_by_digest ON chunks (digest);
