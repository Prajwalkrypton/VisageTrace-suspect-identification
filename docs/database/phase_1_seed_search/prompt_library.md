# Database Phase 1: seed and search (Piyush, Day 1)

---

## D1.1 Placeholder photos and mock export

Model: Sonnet. Expected: 15 min.

~~~
Follow CLAUDE.md. Read docs/database/phase_1_seed_search/context/01_seeding_and_search.md and
docs/master_phase_0/material/contracts/export_format.md.
Copy docs/database/phase_1_seed_search/material/{make_mock_export.py, seed_from_export.py, seed_mock.py} to
database/seed/ unchanged. Run make_mock_export.py. Open 3 placeholder photos with the Read tool. Validate the export
(shapes, unit norms, csv columns) with a short script you keep as database/tests/test_mock_export.py.
Gate: D1.1 rows.
~~~

---

## D1.2 Seeding, activation, purge

Model: Sonnet. Expected: 25 min.

~~~
Follow CLAUDE.md. Run seed/seed_mock.py on the dev database and show v_gallery_stats and the split counts. Then write
tests/test_seed.py (temporary database from conftest): idempotent re-seed, activation swap with a copied export
(model_version mock-0.2), and write seed/purge_model.py (--model-version, refuses the active model unless --force)
with a test. Tell Monisha the seed is ready (add a line to the Daily updates in docs/status/logs/database.md).
Gate: D1.2 rows.
~~~

---

## D1.3 Search correctness and benchmark

Model: Sonnet. Expected: 30 min.

~~~
Follow CLAUDE.md. Read the Search tests section of docs/database/phase_1_seed_search/context/01_seeding_and_search.md
and docs/backend/phase_1_api_core/material/search_reference.py.
Write tests/test_search.py (DB top-3 vs numpy brute force for 50 random queries; probability sum) and
scripts/bench_search.py exactly as described; run it; put the results table in database/README.md under "Search
performance"; make sure the bench rows are deleted.
Gate: D1.3 rows with the benchmark table.
~~~
