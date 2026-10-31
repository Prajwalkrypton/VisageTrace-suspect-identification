# Model export format (contract between model, database seed and backend)

Produced by Model Phase 4 (`model/scripts/40_export.py`) into `model/export/`. Consumed by
`database/seed/seed_from_export.py` (Piyush writes it against this spec, tests it with the mock export below)
and by `RealPipeline.from_export_dir()`.

```
model/export/
├── manifest.json
├── weights/
│   ├── g_sketch_ema.pth
│   ├── g_deocc_ema.pth
│   └── fusion_gate.pth            absent if fusion.json says method != "gate"
├── fusion.json                    {"method": "gate"|"quality"|"fixed"|"score", "alpha": 0.5, "w": 4.0, "w_sketch": 0.5}
├── calibration.json               {"temperature": 0.047, "threshold": 0.31, "far": 0.01, "ece": 0.04, "t_at_bound": false}
├── quality_stats.json             train mean/std used to squash quality signals into [0,1]
└── gallery/
    ├── subjects.csv               subject_code,display_name,split,photo_file,sex
    └── embeddings.npy             float32 (N, 512), row i <-> subjects.csv row i, L2-normalised
```

`manifest.json`:

```json
{
  "model_version": "vt-2026.11.03-r1",
  "mode": "real",
  "created_at": "2026-11-03T21:10:00+05:30",
  "recognizer": "arcface_w600k_r50",
  "embed_dim": 512,
  "canonical_template": "../dataset/processed/canonical_template.json",
  "pretrained_dir": "weights/pretrained",
  "runs": {"gan_sketch": "<run_id>", "gan_cctv": "<run_id>", "fusion": "<run_id>"},
  "val_metrics": {"fused_rank1": 0.0, "fused_rank3": 0.0, "fused_auc": 0.0},
  "gallery_count": 188,
  "photo_root_hint": "../dataset/processed/aligned/photos"
}
```

Mock export (for database and backend development): `database/seed/make_mock_export.py` writes the same layout
with `model_version = "mock-0.1"`, `mode = "mock"`, 188 subjects coded `s-001`..`s-188`, random unit embeddings
from `MockPipeline.embed_gallery_photo` on placeholder photos, temperature 0.05, threshold 0.30.
