# Backend Phase 2: hardening, tests, handover (Monisha, Day 2 - Day 3)

---

## B2.1 Errors, logging, resilience

Model: Sonnet. Expected: 30 min.

~~~
Follow CLAUDE.md. Read docs/backend/phase_2_hardening/context/01_hardening.md.
Implement the full error map (including FastAPI validation errors mapped to invalid_input), the logging format, and
database resilience (pool reconnects; health degraded instead of exceptions). Write one test per error-map row and a
manual db-down check: stop the db container, call health and identify, start it again, call again; report outputs.
Gate: B2.1 rows.
~~~

---

## B2.2 Test suite, contract conformance, performance, OpenAPI

Model: Sonnet. Expected: 30 min.

~~~
Follow CLAUDE.md. Read docs/backend/phase_2_hardening/context/01_hardening.md (Tests and performance).
Add the contract key-set test against frontend/src/mocks/fixtures, the load script backend/scripts/bench_identify.py
(20 sequential + 5 parallel), coverage, and export backend/openapi.json. Fix anything that fails.
Gate: B2.2 rows with coverage %, p50/p95.
~~~

---

## B2.3 Handover

Model: Sonnet. Expected: 15 min.

~~~
Follow CLAUDE.md. Write backend/README.md with the sections listed in context/01_hardening.md. Remove the temporary test
seed from tests/conftest.py if Piyush's seed_mock.py exists (use it instead). Run the full test suite one last time
from a fresh shell following only the README. Update docs/status/PROGRESS.md (backend table) and add a daily update in docs/status/logs/backend.md.
Gate: B2.3 rows. Then Monisha commits backend/ and tells Pranav.
~~~
