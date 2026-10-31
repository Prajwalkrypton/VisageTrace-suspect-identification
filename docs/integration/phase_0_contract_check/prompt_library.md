# Integration Phase 0: contract conformance (Pranav, Day 4 morning)

## I0.1 Merged-repo conformance in mock mode

Model: Opus. Expected: 30-45 min.

~~~
Follow CLAUDE.md. Read docs/integration/expectations.md and docs/integration/phase_0_contract_check/context/01_conformance.md.
Execute steps 1-6. Use each area's README to start it (that also tests the READMEs). For the mock end-to-end pass, drive
the browser with Playwright (headed if available) and take a screenshot of each page into docs/status/integration/.
Copy docs/integration/phase_2_e2e_run/material/e2e_check.py to scripts/e2e_check.py (repo root) and run it against
the mock-mode backend; it must print RESULT PASS.
Produce docs/status/integration/I0_defects.md (table: id, area, page/endpoint, steps, expected, actual, fixed by, status).
Fix defects in the owning folder with minimal diffs; for anything larger, stop and tell me who should fix it.
Gate: docs/integration/phase_0_contract_check/tests/validation.md rows, defect counts (found / fixed / open).
~~~
