# Integration Phase 2: validation

| Prompt | Check | Pass condition |
|---|---|---|
| I2.1 | API e2e (real mode) | `python scripts/e2e_check.py` prints RESULT PASS |
| I2.1 | UI e2e | Playwright spec green; trace and video saved under frontend/e2e/artifacts (gitignored) |
| I2.2 | run_dev.py | starts everything from a fresh terminal on the laptop; Ctrl+C stops cleanly |
| I2.2 | README | root README updated per context; links valid |
