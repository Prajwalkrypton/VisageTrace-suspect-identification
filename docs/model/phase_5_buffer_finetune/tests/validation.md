# Model Phase 5: validation

| Prompt | Check | Pass condition |
|---|---|---|
| M5.1 | decision recorded | branch taken (or "none needed") with numbers in DECISIONS.md |
| M5.1 | improvement or rollback | new run beats previous best on validation, otherwise previous export stays |
| M5.1 | pipeline consistency | if a generator changed, M4.1-M4.3 re-run and their gates PASS again |
| M5.2 | ablation table | all non-optional rows filled; optional rows filled or marked "not run (time)" |
| M5.2 | figures | ablations.png renders, numbers match summary.json |
| M5.3 | frozen export | manifest.json final model_version; MODEL_CARD.md; reload test passes |
| M5.3 | no test usage | grep of all scripts run so far shows no metric computed on the test split |
