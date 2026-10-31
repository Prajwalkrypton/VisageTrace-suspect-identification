# Frozen test protocol

## Queries and galleries

- Test people: 100. Per person: 1 sketch query, 8 CCTV queries (one per cell), 8 fused queries (sketch + each CCTV).
- Gallery G100: ArcFace embeddings of the 100 test photos (closed set, standard CUHK protocol).
- Gallery G188: G100 plus the 88 train+val photos as distractors.
- CCTV queries go through the inference path (`cctv_to_canonical`); undetected faces are misses at every rank and the
  fused query falls back to sketch-only exactly as the deployed system does.
- Use the frozen `model/export/` via `RealPipeline`, so the reported numbers are the numbers of the system in the
  demo. Run each of the 100 sketches and 800 CCTV images through it ONCE (900 pipeline passes, about 15-30 min),
  cache e_s, e_c, q_s, q_c and stage images, then compute every fusion system from the cache with the same fusion code
  RealPipeline uses (identical results, no repeated inference).

## Systems

`raw_sketch`, `gan1_sketch`, `raw_cctv`, `gfpgan_cctv`, `gan2_cctv`, `fused_fixed`, `fused_quality`, `fused_gate`
(if trained), `fused_score`, and `shipped` (= the method in fusion.json).

## Metrics (docs/model/shared/metrics_and_plots.md)

Per system and gallery: rank-1/3/5, MRR, CMC 1-20, AUC, AP, EER, TAR@FAR 1% and 0.1%, accuracy, balanced accuracy,
precision, recall, F1 at the VALIDATION threshold from calibration.json (not refitted), ECE with the validation T.
Per-cell rank-1 for CCTV and fused systems; detection rate per cell; image quality (SSIM, PSNR, LPIPS, identity cosine)
for gan1_sketch and gan2_cctv outputs against the aligned photos; mask head IoU/F1 on test CCTV.

Uncertainty: 95% person-bootstrap CI (material/stats.py, 5,000 resamples) for rank-1 and rank-3 of every system.
Significance: exact McNemar on rank-1 hits, shipped vs gan1_sketch and shipped vs gan2_cctv (fused queries vs the
matching single-branch queries of the same people and cells).

## Outputs (model/reports/test_final/)

- `summary.json` in the eval payload format (+ `ci` and `significance` keys), ingested into `eval_reports` as
  `test_final`.
- Figures (PNG 300 dpi and PDF): multi-system CMC (G100), ROC (log x), per-cell heatmaps (shipped, gan2_cctv, gan1_sketch),
  reliability diagram, t-SNE (20 test people: gallery, sketch, CCTV, fused), qualitative grid for 8 people
  (sketch | GAN 1.0 | CCTV | GFPGAN | mask | GAN 2.0 | top-3 photos with cosines), G100 vs G188 bar chart, ablations
  (from M5.2, validation, clearly labelled).
- `tables.md` and `tables.tex`: main results (systems x metrics with CIs), per-cell, ablations.
- `REPORT.md`: protocol, results, CIs, significance, per-cell discussion, failure cases (5 worst people with images),
  limitations (viewed sketches, synthetic CCTV from the gallery photo, 100 test people, East Asian recogniser bias),
  comparison with the numbers claimed in the ICDDS paper and why the metrics differ.
