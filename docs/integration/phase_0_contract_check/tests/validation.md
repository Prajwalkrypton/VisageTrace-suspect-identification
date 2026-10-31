# Integration Phase 0: validation

| Check | Pass condition |
|---|---|
| contract files | check_structure.py PASS with --db |
| suites | backend, database, frontend, model test suites green |
| mock e2e | every page works against the real backend in mock mode; defect list empty or every item fixed |
| API e2e (mock) | `python scripts/e2e_check.py` RESULT PASS in mock mode |
| no agent commits | `git log` shows only human commits |
