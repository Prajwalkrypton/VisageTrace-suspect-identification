# Integration Phase 1: validation

| Prompt | Check | Pass condition |
|---|---|---|
| I1.1 | health | model_mode real, model_version vt-..., status ok |
| I1.1 | interface conformance | backend test suite passes in real mode except tests explicitly marked mock-only (list them) |
| I1.1 | real identify | 7 real stage images, 3 results with real gallery photos, no error |
| I1.1 | latency | p95 identify < 3 s end to end (pipeline + search + region scores + writes) |
| I1.1 | GPU memory | backend peak VRAM recorded; stays below 85% with the frontend running |
| I1.2 | gallery | v_gallery_stats: only vt-... active with 188; no s-xxx subjects left |
| I1.2 | telemetry | only real runs in train_runs; baselines/val_final in eval_reports; no MOCK rows |
| I1.2 | UI | Training and Evaluation pages show real data; Investigate shows real photos |
