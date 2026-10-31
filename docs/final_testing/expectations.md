# Final testing: expectations (Pranav, Day 4 afternoon)

Two phases, in this order, after Integration PASS and the model freeze (M5.3):

| Phase | Folder | Prompts | Time |
|---|---|---|---|
| 0 Frozen test-set evaluation + final report | `phase_0_frozen_test_eval` | T0.1, T0.2 | 60-90 min |
| 1 System QA, demo rehearsal, sign-off | `phase_1_system_qa_signoff` | T1.1, T1.2 | 60 min |

The test split is opened exactly once, in T0.1, with the frozen export. Whatever the numbers are, they are reported.
No retraining, re-selection or threshold change after seeing them. If a bug (not a weak result) is found in T0.1,
fix the bug, write it in DECISIONS.md, and re-run T0.1 once; say so in the report.
