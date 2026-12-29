-- Run after importing the CSV.
-- Expected for the source IDs: 300 rows, all dimensions = 512.
BEGIN;
SET LOCAL search_path = pg_catalog, public, extensions;
SELECT
    count(*) AS imported_rows,
    min(vector_dims(embedding)) AS min_dimensions,
    max(vector_dims(embedding)) AS max_dimensions
FROM public.qa_512
WHERE id BETWEEN 1 AND 300;
COMMIT;
