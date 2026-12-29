-- Run this small file in Supabase SQL Editor first.
-- Then import 01_qa_512_data.csv into public.qa_512 using Table Editor.
-- Model: BAAI/bge-small-zh-v1.5; question-only; L2-normalized.
BEGIN;
SET LOCAL standard_conforming_strings = on;
CREATE SCHEMA IF NOT EXISTS extensions;
CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA extensions;
SET LOCAL search_path = pg_catalog, public, extensions;
CREATE TABLE IF NOT EXISTS public.qa_512 (
    id bigint PRIMARY KEY,
    question text NOT NULL,
    answer text NOT NULL,
    embedding vector(512) NOT NULL
);
COMMENT ON COLUMN public.qa_512.embedding IS
    'BAAI/bge-small-zh-v1.5; question-only; 512-dimensional float32; L2-normalized';
ALTER TABLE public.qa_512 ENABLE ROW LEVEL SECURITY;
COMMIT;
