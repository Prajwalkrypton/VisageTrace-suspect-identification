# Final Testing Phase 0: validation

| Prompt | Check | Pass condition |
|---|---|---|
| T0.1 | frozen inputs | export model_version equals M5.3's; calibration not refitted; git diff of model/ since M5.3 empty except new scripts |
| T0.1 | query counts | 100 sketch, 800 CCTV, 800 fused queries; detection rate per cell reported |
| T0.1 | systems | every system in the protocol evaluated on G100 and G188 |
| T0.1 | statistics | bootstrap CIs and McNemar results present |
| T0.1 | sanity | oracle check: aligned test photos as queries give rank-1 = 1.0 on G100 |
| T0.2 | report | REPORT.md, tables.md, tables.tex, all figures (PNG + PDF) present and open |
| T0.2 | ingestion | eval_reports has test_final; Evaluation page shows it |
| T0.2 | honesty | limitations section present; no claim without a number from summary.json |
