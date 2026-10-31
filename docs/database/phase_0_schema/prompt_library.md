# Database Phase 0: migrations and schema tests (Piyush, Day 1 morning)

Setup once: Docker Desktop, Python 3.11. Repo root: `cp .env.example .env`, `docker compose up -d db`.

---

## D0.1 Migration runner and environment

Model: Sonnet. Expected: 20 min.

~~~
Follow CLAUDE.md. Read docs/database/expectations.md, docs/database/phase_0_schema/context/01_db_design.md and
docs/database/phase_0_schema/material/migrate.py.
Work only in database/.
1. database/.venv (Python 3.11), install database/requirements.txt plus pytest.
2. Copy material/migrate.py to database/scripts/migrate.py unchanged.
3. Start the db (docker compose up -d db), wait for healthy, run --status, apply, re-run, then --reset --yes and apply
   again. Print the pgvector version (SELECT extversion FROM pg_extension WHERE extname = 'vector').
4. database/README.md: "Quick start" (compose, venv, migrate) and the ERD from context/01.
Gate: D0.1 rows.
~~~

---

## D0.2 Schema tests

Model: Sonnet. Expected: 35 min.

~~~
Follow CLAUDE.md. Read database/migrations/001_init.sql and docs/database/phase_0_schema/context/01_db_design.md
(Known pitfalls).
Write database/tests/conftest.py that creates a temporary database (visagetrace_test_<random>) via the admin
connection from DATABASE_URL, applies the migrations with scripts/migrate.py logic, yields a psycopg connection with
register_vector, and drops the database afterwards. Write tests/test_schema.py covering every D0.2 row of
docs/database/phase_0_schema/tests/validation.md, using planted unit vectors (numpy) and explicit casts.
Gate: D0.2 rows with the pytest summary.
~~~
