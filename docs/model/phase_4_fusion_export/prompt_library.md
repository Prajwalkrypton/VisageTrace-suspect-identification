# Model Phase 4: fusion, calibration, export (Pranav, Day 3)

---

## M4.1 Embedding cache and fusion comparison

Model: Opus. Expected: 30 min coding + 10 min GPU.

~~~
Follow CLAUDE.md. Read docs/model/phase_4_fusion_export/context/01_fusion_calibration.md,
docs/model/phase_4_fusion_export/material/fusion.py (already at visagetrace/nets/fusion.py) and
docs/model/shared/training_protocol.md section 8 (quality vector).
1. Write scripts/40_embed_cache.py (best EMA checkpoints from model/runs/RUNS.md, inference-path CCTV embeddings,
   quality vectors with train-only statistics saved to model/export/quality_stats.json).
2. Write visagetrace/train/train_fusion.py + scripts/41_train_fusion.py: evaluate F0a, F0b, F1, F2 (grid on train),
   F4 (grid on train), train F3, compare on validation, produce every plot listed in the context into the fusion run dir
   and model/reports/fusion/. Apply the selection rule; write fusion.json to model/export/ and record the decision in
   docs/status/DECISIONS.md with the numbers.
Gate: M4.1 rows with the method table.
~~~

---

## M4.2 Calibration and validation report

Model: Sonnet. Expected: 15 min.

~~~
Follow CLAUDE.md. Read docs/model/phase_4_fusion_export/context/01_fusion_calibration.md (Calibration) and
docs/model/shared/metrics_and_plots.md (eval report payload).
Write scripts/42_calibrate.py: temperature, ECE, reliability diagram, FAR 1% threshold with accuracy / balanced
accuracy / precision / recall / F1 / TAR; write model/export/calibration.json; build model/reports/val_final/
(summary.json in the payload format with every system, REPORT.md, multi-system CMC and ROC, per-cell heatmaps).
Gate: M4.2 rows, T, ECE, threshold, the system table.
~~~

---

## M4.3 RealPipeline, export, demo set, latency

Model: Opus. Expected: 40 min.

~~~
Follow CLAUDE.md. Read docs/model/phase_4_fusion_export/context/02_real_pipeline_export.md,
model/visagetrace/interface.py and docs/master_phase_0/material/contracts/export_format.md.
1. Write scripts/43_export.py and run it (the export must exist before RealPipeline can load from it).
2. Write visagetrace/inference.py::RealPipeline implementing the Pipeline protocol exactly (same dataclasses,
   STAGE_KEYS order, NoFaceDetected rules, region boxes, timings). Torch may only be imported inside inference.py and
   below, never from interface.py or the package __init__. Then run the export reload test from context/02.
3. tests/test_real_pipeline.py: field-by-field comparison of MockPipeline vs RealPipeline outputs on two validation
   people (types, shapes, stage keys, unit-norm embeddings, fusion method rules, NoFaceDetected on a blank CCTV-only call).
4. scripts/44_make_demo_set.py and scripts/45_bench_inference.py as specified. Run both.
5. From the repo root run docs/master_phase_0/tests/check_structure.py (interface must still import without torch)
   and docs/master_phase_0/tests/check_spec_consistency.py --repo .
Gate: M4.3 rows, model_version, latency numbers.
~~~
