-- Run as the postgres role if a backend Secret key receives HTTP 403.
-- Read access only: no anonymous grants and no changes to RLS.
BEGIN;
GRANT USAGE ON SCHEMA public TO service_role;
GRANT SELECT ON TABLE public.qa_512 TO service_role;
COMMIT;
