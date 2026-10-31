# Model Phase 4: validation

| Prompt | Check | Pass condition |
|---|---|---|
| M4.1 | embedding cache | counts: 76 + 12 sketch rows, 1,216 + 96 CCTV rows, detected flags, gallery 88 |
| M4.1 | fusion methods | rank-1/3, AUC per method on validation; selection rule applied and written in DECISIONS.md |
| M4.1 | missing modality | F3 with one input removed equals the matching single-branch result within 1 query |
| M4.1 | plots | fusion_methods_rank1, fusion_per_cell, fusion_cmc, fusion_roc, gate_by_cell, modality_missing |
| M4.1 | fused beats both branches | shipped method val rank-1 > max(F0a, F0b) |
| M4.2 | calibration | T within bounds (flag if at a bound), ECE, threshold, reliability.png |
| M4.2 | validation report | model/reports/val_final/summary.json in payload format + REPORT.md + plots |
| M4.3 | RealPipeline conformance | same dataclasses as interface; mock vs real return the same field set; NoFaceDetected on a blank CCTV-only call |
| M4.3 | export | export_format.md layout; reload test cosine > 0.999 on 5 photos |
| M4.3 | demo set | 12 people x 3 files, demo_samples.json validates against DemoSample |
| M4.3 | latency | inference_bench.md; mean total < 2 s |
| M4.3 | interface still torch-free | `check_structure.py` interface check PASS |
