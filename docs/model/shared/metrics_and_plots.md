# Metrics and plots (definitions, so every report means the same thing)

Implementation: `docs/model/phase_2_gan_sketch/material/metrics.py` and `plots.py` (tested).

## Identification (the product metric)

- Rank-k accuracy: fraction of probes whose true identity is among the top k gallery matches. Rank-1 is
  "identification accuracy". Rank-3 matches what the UI shows.
- CMC curve: rank-k for k = 1..20.
- MRR: mean of 1 / (rank of the true identity).

## Verification (powers the confidence threshold)

Every probe x gallery pair is a trial: genuine if same identity, impostor otherwise.
- ROC curve and AUC; PR curve and AP; EER.
- TAR @ FAR 10%, 1%, 0.1%.
- Threshold = cosine at FAR 1% on validation. At that threshold: accuracy, balanced accuracy, precision, recall, F1,
  and the confusion counts. Plain accuracy is dominated by impostor pairs; always show balanced accuracy and F1 next to it.

## Generation quality

- Identity cosine: ArcFace cos(generated, own ground truth). The best single number for "did the GAN keep the person".
- SSIM, PSNR (pixel fidelity), LPIPS (perceptual distance, lower is better).
- FID: final report only, with the caveat that 100 test images make it unreliable.

## GAN health (diagnostics, not quality)

- G and D losses (each term separately), D(real) and D(fake) mean raw outputs (LSGAN targets 1 and 0), gradient norms,
  `out_std_batch` (spread of generated images across the batch; near 0 means mode collapse), loss weights over time.

## Mask head (GAN 2.0)

Pixel IoU, Dice, precision, recall, F1, pixel accuracy at probability 0.5.

## Fusion and calibration

- Rank-k, AUC, F1 per fusion method (F0 to F4) and per CCTV cell.
- Temperature T, NLL, expected calibration error (ECE), reliability diagram.

## Standard plot set per training run (`plots.render_run`)

`loss_generator.png`, `loss_discriminator.png`, `d_outputs.png`, `grad_norms.png`, `lr.png`, `rank_train_vs_val.png`,
`identity_cosine.png`, `image_quality.png`, `psnr.png`, `verification.png`, `mask_head.png` (GAN 2.0), `vram.png`,
`roc_latest.png`, `pr_latest.png`, `cmc_latest.png`, `score_hist_latest.png`, `per_cell_rank1.png` (GAN 2.0),
`progress.gif` (samples across epochs).

## Report plots (Phase 4 and T0)

Multi-system CMC, multi-system ROC (log x), per-cell heatmap per system, reliability diagram, t-SNE of test
embeddings (gallery, sketch, CCTV, fused per person), qualitative grid (sketch | GAN 1.0 | CCTV | GFPGAN | GAN 2.0 |
top-3 matches) for 8 people, ablation bar chart.

## Eval report payload (`model/reports/<name>/summary.json`, also ingested into `eval_reports`)

```json
{
  "name": "test_final", "split": "test", "model_version": "...", "gallery_size": 100,
  "systems": {
    "fused_gate": {"rank1": 0.0, "rank3": 0.0, "rank5": 0.0, "mrr": 0.0, "auc": 0.0, "ap": 0.0, "eer": 0.0,
                    "tar@far0.01": 0.0, "accuracy": 0.0, "balanced_accuracy": 0.0, "precision": 0.0, "recall": 0.0,
                    "f1": 0.0, "threshold": 0.0, "cmc": [], "roc": {"fpr": [], "tpr": []}, "pr": {"precision": [], "recall": []}}
  },
  "per_cell_rank1": {"fused_gate": {"none/clean": 0.0}},
  "detection_rate": {"none/clean": 1.0},
  "image_quality": {"sketch_photo": {"ssim": 0.0, "psnr": 0.0, "lpips": 0.0, "id_cos": 0.0}, "cctv_restored": {}},
  "mask_head": {"iou": 0.0, "dice": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0},
  "calibration": {"temperature": 0.0, "ece": 0.0, "threshold": 0.0},
  "ablations": [{"row": "A1", "description": "raw sketch -> ArcFace", "rank1": 0.0, "rank3": 0.0, "auc": 0.0}],
  "distractors": {"gallery_size": 188, "fused_gate_rank1": 0.0},
  "ci": {"fused_gate": {"rank1": [0.0, 0.0], "rank3": [0.0, 0.0]}},
  "significance": [{"a": "shipped", "b": "gan1_sketch", "a_only": 0, "b_only": 0, "p_value": 1.0}],
  "notes": ["CUHK sketches are viewed sketches; real forensic sketches are harder."]
}
```

`ci` (95% person-bootstrap intervals) and `significance` (exact McNemar) are filled in test_final only.
System names: `raw_sketch`, `gan1_sketch`, `raw_cctv`, `gfpgan_cctv`, `gan2_cctv`, `fused_fixed`, `fused_quality`,
`fused_gate`, `fused_score`. Downsample ROC/PR arrays to at most 200 points before saving.
