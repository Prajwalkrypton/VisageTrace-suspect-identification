# Integration Phase 2: end to end and one-command run (Pranav, Day 4)

---

## I2.1 End-to-end tests

Model: Sonnet. Expected: 30 min.

~~~
Follow CLAUDE.md. Read docs/integration/phase_2_e2e_run/context/01_e2e_and_run.md.
scripts/e2e_check.py already exists (I0.1 ran it in mock mode). Run it against the real-mode backend. Write
frontend/e2e/visagetrace.spec.ts as specified and run it against the real backend. Fix failures in the owning folder
with minimal diffs.
Gate: I2.1 rows.
~~~

---

## I2.2 One-command run and README

Model: Sonnet. Expected: 20 min.

~~~
Follow CLAUDE.md. Copy docs/integration/phase_2_e2e_run/material/run_dev.py to the repo root. Test it in real mode
(--backend-venv model/.venv) from a fresh terminal, stop with Ctrl+C, confirm both children exit. Update the root
README.md per context/01 (results table left as "after T0"). Add a Run log entry in docs/status/logs/coordinator.md.
Gate: I2.2 rows. Then Pranav commits the integration state.
~~~
