# Backend Phase 1: database layer and every endpoint (Monisha, Day 1 afternoon - Day 2)

Coordinate with Piyush: you need `database/scripts/migrate.py` and `database/seed/seed_mock.py` (Database Phase 1).
Until they exist, apply `database/migrations/001_init.sql` yourself and use a test-only fixture seed.

---

## B1.1 Database access layer and search service

Model: Sonnet. Expected: 30 min.

~~~
Follow CLAUDE.md. Read docs/backend/phase_1_api_core/context/01_endpoint_behaviour.md,
docs/backend/phase_1_api_core/material/search_reference.py, database/migrations/001_init.sql.
1. app/db/pool.py: psycopg_pool.ConnectionPool with a configure callback that calls register_vector(conn).
2. app/db/repo/: subjects.py, queries.py, models.py, runs.py, evals.py. Plain SQL with parameters; gallery search
   only via search_gallery / search_gallery_score / gallery_cosines; history via v_query_history.
3. app/services/search_service.py and feedback_service.py from search_reference.py (keep the explicit casts and
   as_numpy). Use the pool, not raw connections.
4. tests/conftest.py: TestClient fixture, DB fixture that runs against DATABASE_URL; if the subjects table is empty,
   load a temporary seed of 188 random unit vectors with codes s-001..s-188 (remove this once seed_mock.py exists).
5. tests/test_search.py reproducing the reference checks (top-1, probability ordering, split filter, score-level,
   rocchio reject/confirm).
Gate: B1.1 rows.
~~~

---

## B1.2 POST /api/identify

Model: Opus. Expected: 40 min.

~~~
Follow CLAUDE.md. Read docs/backend/phase_1_api_core/context/01_endpoint_behaviour.md (identify) and
docs/master_phase_0/material/contracts/fixtures/identify_response.json.
Implement the identify route exactly as the 7 steps describe, as a sync def route. tests/test_identify.py covers every
B1.2 row of docs/backend/phase_1_api_core/tests/validation.md, uses real image files generated with OpenCV in the
test, and validates responses with IdentifyResponse. Print one real response (truncated) in the gate.
Gate: B1.2 rows, p50/p95 latency of 20 identify calls with both images.
~~~

---

## B1.3 Queries, feedback, subjects

Model: Sonnet. Expected: 40 min.

~~~
Follow CLAUDE.md. Read the Queries, Feedback and Subjects sections of
docs/backend/phase_1_api_core/context/01_endpoint_behaviour.md.
Implement GET /api/queries, GET /api/queries/{id}, POST /api/queries/{id}/feedback, GET /api/subjects,
GET /api/subjects/{id}, POST /api/subjects, plus /media/gallery/{subject_code}. Tests for every B1.3 row.
Gate: B1.3 rows.
~~~

---

## B1.4 Runs, evaluation reports, demo samples

Model: Sonnet. Expected: 25 min.

~~~
Follow CLAUDE.md. Read the Runs, eval, demo section of docs/backend/phase_1_api_core/context/01_endpoint_behaviour.md
and docs/master_phase_0/material/contracts/fixtures/{runs,run_detail,run_series,run_artifacts,eval_report,demo_samples}.json.
Implement GET /api/runs, /api/runs/{run_id}, /api/runs/{run_id}/series, /api/runs/{run_id}/artifacts, /api/eval/{name},
/api/demo/samples and the /media/runs, /media/reports, /media/demo mounts. Tests run against the mock run ingested by
Piyush's database/ingest scripts (database/ingest/make_mock_run.py + ingest_runs.py); if not ready, insert one tiny run
in the test fixture. Thin step series to <= 2,000 points.
Gate: B1.4 rows.
~~~
