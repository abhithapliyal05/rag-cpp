CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE chunks (
    id SERIAL PRIMARY KEY,
    source TEXT NOT NULL,
    section TEXT,
    position INT,
    text TEXT NOT NULL,
    embedding vector(384)
);

ALTER TABLE chunks ADD COLUMN text_search_vector tsvector
  GENERATED ALWAYS AS (to_tsvector('english', text)) STORED;

CREATE INDEX chunks_text_search_idx ON chunks USING GIN (text_search_vector);