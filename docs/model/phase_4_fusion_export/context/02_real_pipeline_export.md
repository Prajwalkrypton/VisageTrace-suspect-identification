# RealPipeline, export, demo set

## RealPipeline (visagetrace/inference.py)

Implements `visagetrace.interface.Pipeline` with identical signatures and dataclasses. Construct with
`RealPipeline.from_export_dir(export_dir=paths.EXPORT, device="cuda")`. Loads once: template, YuNet, Restorer
(GFPGAN), G_sketch EMA, G_deocc EMA, ArcFace ONNX, fusion.json (+ gate weights), quality_stats.json, calibration.json.
Run 2 warm-up queries at load.

`identify(sketch_bgr, cctv_bgr, fusion, alpha)`:

| Branch | Steps -> stage keys |
|---|---|
| sketch | input -> `sketch_input`; to_square 256, YuNet; if found similarity-align to the template else keep square (record fallback) -> `sketch_aligned` (grey shown as BGR); G_sketch -> `sketch_photo`; ArcFace embed_canonical (flip TTA) -> e_s; q_s per training_protocol section 8 |
| CCTV | input -> `cctv_input`; `cctv_to_canonical` -> `cctv_enhanced` (enhanced full frame); DeoccNet -> mask prob as a grey image -> `cctv_occlusion_mask`; output -> `cctv_restored`; ArcFace -> e_c; q_c |

- No face in the CCTV image: if a sketch is present, continue sketch_only and set `cctv.available = False` with
  `quality = {"error": 1.0}`; if the CCTV image was the only input, raise `NoFaceDetected("cctv")`.
  Same rule in the other direction for a sketch with no usable face (only if YuNet fails AND the image is not
  roughly square/portrait; plain CUHK-style sketches always proceed via the fallback).
- Fusion: "auto" means the shipped method from fusion.json when both branches are available, else the available one.
  Explicit methods are honoured. "score" returns `fused_embedding=None` and `score_weights`.
- `timings_ms`: per branch, fusion, total. Use `torch.inference_mode()` and AMP.

`region_scores(query_face_bgr, gallery_photo_bgr)`: both are canonical 256 images (gallery photos are the aligned
photos). Regions are boxes derived from the template points (d = inter-eye distance):

| Region | Box |
|---|---|
| eyes | x: eye_l.x - 0.35d .. eye_r.x + 0.35d, y: eye_y - 0.22d .. eye_y + 0.22d |
| brows | same x, y: eye_y - 0.55d .. eye_y - 0.18d |
| nose | x: nose.x ± 0.30d, y: eye_y + 0.10d .. nose.y + 0.15d |
| mouth | x: mouth_l.x - 0.15d .. mouth_r.x + 0.15d, y: mouth_y - 0.20d .. mouth_y + 0.25d |
| jaw | x: eye_l.x - 0.45d .. eye_r.x + 0.45d, y: mouth_y + 0.25d .. mouth_y + 0.80d |

Score = SSIM of the grey crops mapped to [0, 1] (`(ssim + 1) / 2`), rounded to 3 decimals.

`embed_gallery_photo(photo_bgr)`: if 256x256 assume canonical, else YuNet-align; ArcFace with flip TTA; return
(embedding, detector confidence or 1.0).

## Export (scripts/43_export.py)

Write `model/export/` exactly as in `docs/master_phase_0/material/contracts/export_format.md`: copy best EMA weights,
fusion.json, calibration.json, quality_stats.json, gallery/subjects.csv + embeddings.npy for ALL 188 aligned photos
(display_name "Subject <number>", sex from the key prefix, split from splits.json), manifest.json with
model_version `vt-<YYYY.MM.DD>-r<N>` and the validation metrics. Validate: reload RealPipeline from the export dir,
re-embed 5 gallery photos, cosine with the exported rows > 0.999.

## Demo set (scripts/44_make_demo_set.py) -> dataset/demo/

12 TEST identities chosen at random with seed 7 (copying files is allowed by CLAUDE.md rule 3; computing metrics is
not). Per person: the aligned sketch, the CCTV input from one easy cell (none/clean or glasses/clean) and one hard
cell (mask/degraded or both/degraded). File names `<key>_sketch.png`, `<key>_c<cell>_<occ>_<quality>.png`.
`demo_samples.json` follows the `DemoSample` contract with URLs `/media/demo/<file>` and `expected_subject_code`.

## Benchmark (scripts/45_bench_inference.py)

20 queries (validation people only), both inputs: mean and p95 ms per stage and total, peak VRAM, written to
`model/reports/inference_bench.md`. Target: total under 2 s per query.
