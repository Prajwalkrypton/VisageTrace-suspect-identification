# Final Testing Phase 0: frozen test evaluation (Pranav, Day 4)

---

## T0.1 Evaluate the frozen system on the test split (once)

Model: Opus. Expected: 30 min coding + 15-30 min GPU.

~~~
Follow CLAUDE.md. This prompt is the ONLY one allowed to compute metrics on the test split.
Read docs/final_testing/expectations.md, docs/final_testing/phase_0_frozen_test_eval/context/01_test_protocol.md,
docs/model/shared/metrics_and_plots.md and docs/final_testing/phase_0_frozen_test_eval/material/stats.py.
1. Verify the freeze: export model_version equals the one recorded at M5.3 in DECISIONS.md / RUNS.md; calibration.json
   unchanged. Print both.
2. Copy stats.py to visagetrace/eval/stats.py. Write model/scripts/60_test_eval.py implementing the protocol through
   RealPipeline (same code path as the demo), caching per-query outputs to model/weights/cache/test_outputs.npz so the
   report script never re-runs inference.
3. Run it. Print the main table (systems x rank-1 [CI], rank-3 [CI], AUC, F1) for G100 and G188, detection rates,
   McNemar results, and the oracle sanity check.
Do not change any model, threshold or fusion choice based on these numbers.
Gate: T0.1 rows.
~~~

---

## T0.2 Final report and figures

Model: Opus. Expected: 30 min.

~~~
Follow CLAUDE.md. Read the Outputs section of docs/final_testing/phase_0_frozen_test_eval/context/01_test_protocol.md.
Write model/scripts/61_final_report.py reading only the cached outputs and summary.json. Produce every figure (PNG 300 dpi
+ PDF), tables.md, tables.tex, REPORT.md with all sections including failure cases and limitations. Open 4 figures to
check them. Ingest with database/ingest/ingest_runs.py --reports model/reports and confirm the Evaluation page shows
test_final. Fill the results table in the root README.md.
Gate: T0.2 rows and the headline numbers with CIs.
~~~
