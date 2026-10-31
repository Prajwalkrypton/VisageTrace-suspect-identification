# VisageTrace: project specification (v1.0, 31 Oct 2026)

Read this before writing any code in this repository. It says what we are building, why, with which numbers, what
every stage must output, what gets displayed, and what counts as a good result.

Authority: this file and its machine-readable twin `docs/project_spec.yaml` are the single source of truth. If any
other document, config or code disagrees with them, the spec wins: stop, report the conflict in the gate block, and
add it to the Questions section of your area's log (`docs/status/logs/<area>.md`). Do not silently pick one. `docs/master_phase_0/tests/check_spec_consistency.py`
verifies the configs, material code and docs against `project_spec.yaml`; it must print `RESULT: PASS`.

This spec supersedes the earlier design note `VisageTrace_Final_Approach.md` where they differ (section 15).

---

## 1. Mission

Paper: "Investigating the Efficacy of Forensic Facial Reconstructions: A Dual Approach Using Sketches and CCTV
Images" (Deep Learning EL, R.V. College of Engineering; extends the authors' ICDDS paper).

An investigator has up to two pieces of evidence about one unknown person: a forensic sketch and a CCTV frame that may
be blurred, dark, or show the person in a mask and/or sunglasses. VisageTrace converts both into the same identity
representation, fuses them, searches a database of known people, and returns the 3 most likely people with photos,
calibrated confidence, a threshold decision and a per-region explanation. It shows every intermediate image and every
training and evaluation result on a dashboard.

The research question: does fusing a GAN-reconstructed sketch with a GAN-restored CCTV frame identify people better
than either source alone, especially under occlusion and degradation? Every design choice serves an honest,
measurable answer.

## 2. What the system does (inputs and outputs)

| | |
|---|---|
| Input | a sketch image and/or a CCTV image (png, jpeg, webp, up to 10 MB), a fusion choice (auto by default), top-k (3) |
| Output | 7 stage images (section 3), per-branch quality, fusion details, the top 3 gallery people each with photo, cosine, softmax probability, above/below threshold, region scores (eyes, brows, nose, mouth, jaw) |
| Follow-up | investigator marks results Likely / Unsure / Not him; the query is re-ranked (Rocchio beta 0.5, gamma 0.25, rejected people removed) and stored as a new round |
| Database | 188 known people (the CUHK gallery photos); enrolment of new people with a photo |

Terms: identity = one person; probe or query = evidence for an unknown person; gallery = the known people's photos
and embeddings; rank-k = true person among the top k.

## 3. Architecture

```
sketch ─► align (5-pt, 256) ─► GAN 1.0 sketch->photo ─► ArcFace ─► e_s (512) + q_s (4) ─┐
                                                                                        ├─► gated fusion ─► pgvector top-k ─► probabilities, threshold, regions
CCTV ───► GFPGAN v1.4 ─► detect + align ─► GAN 2.0 de-occlusion ─► ArcFace ─► e_c (512) + q_c (4) ─┘
```

| Component | Trained? | Details |
|---|---|---|
| YuNet 2023mar | frozen | 5-point face detection (eye_l, eye_r, nose, mouth_l, mouth_r), alignment and CCTV detection |
| GAN 1.0 | trained | `UNetAttn`: pix2pix U-Net, 8 levels for 256 px, upsample+conv decoder, InstanceNorm, dropout 0.5 in the 3 innermost decoder blocks, one SAGAN self-attention block at 32x32; 1 -> 3 channels; 39.5 M params. D: 70x70 PatchGAN with spectral norm on cat(sketch, photo), 4 input channels, 30x30 output, 2.8 M params |
| GFPGAN v1.4 | frozen | blind face restoration with a pretrained StyleGAN2 prior (this is the project's StyleGAN component), weight 0.5, upscale 1 |
| GAN 2.0 | trained | `DeoccNet`: mask U-Net (depth 6, 32 filters) predicts occlusion logits; gated-convolution U-Net (depth 8, 64 filters, attention at 32x32) takes RGB + mask probability; 64.4 M params. D: PatchGAN on cat(input RGB, output RGB), 6 channels |
| ArcFace w600k_r50 | frozen | buffalo_l pack via onnxruntime (no `insightface` package); 112x112 crop from the fixed canonical matrix; flip test-time augmentation; 512-d L2-normalised. Used for the gallery, search and every evaluation |
| FaceNet vggface2 | frozen | used ONLY inside training losses (identity, InfoNCE) so generators are never graded by the network they optimise against |
| VGG16 | frozen | perceptual loss |
| Fusion gate | trained | per-dimension gate g = sigmoid(MLP([e_s, e_c, q_s, q_c])), MLP 1032 -> 256 -> 512, GELU, dropout 0.3, modality dropout 0.15, 396,036 params; fused = normalise(g * e_s + (1 - g) * e_c). This is the "suppress or raise" operation; a missing input routes to the other branch |
| Calibration | fitted | temperature T in [0.01, 1.0] on validation; threshold = cosine at FAR 1% on validation |
| Search | n/a | Postgres 16 + pgvector, `vector(512)`, cosine, HNSW index, SQL functions `search_gallery`, `gallery_cosines`, `search_gallery_score` |

Stage keys (fixed order, the dashboard animates in this order): `sketch_input, sketch_aligned, sketch_photo,
cctv_input, cctv_enhanced, cctv_occlusion_mask, cctv_restored`.

Fusion methods the API accepts: `auto` (shipped method when both inputs exist, else the available one), `fixed`
(alpha), `quality` (alpha = sigmoid(w (Q_s - Q_c))), `score` (weighted sum of the two cosines), `sketch_only`,
`cctv_only`.

Quality vector, 4 values in [0, 1] per branch, statistics from train only:
sketch = [detector confidence, squashed ArcFace raw norm, edge-density closeness to train mean, flip self-consistency];
CCTV = [detector confidence, squashed ArcFace raw norm, 1 - predicted occlusion ratio, squashed log Laplacian variance].

Why only these parts are trained: 188 people cannot train GFPGAN, StyleGAN or a face recogniser. They are used
pretrained and frozen; only the two pix2pix-style generators, the 0.4 M gate and one temperature learn from our data.

## 4. Data

- CUHK student subset of CUFS: 188 people, one frontal photo and one artist sketch each.
  Kaggle: https://www.kaggle.com/datasets/arbazkhan971/cuhk-face-sketch-database-cufs
- Identity key from filenames with `(?i)([fm])\d?-(\d{3})-(\d{2})` -> e.g. `f-005-01`. 188 photo keys must equal 188
  sketch keys; never pair by sort order.
- Splits by person, seed 42, stratified by the f/m prefix: train 76, validation 12, test 100.
- Canonical frame: 256x256; template = median YuNet landmarks of all photos after square padding; each photo aligned
  by a similarity transform; each sketch aligned with its own photo's transform (CUHK sketches were traced from the
  photo), with an edge-overlap check.
- Synthetic CCTV (tested generator, about 25 s for all people): 8 cells = occlusion {none, mask, glasses, both} x
  quality {clean, degraded}. Train people 2 per cell (16), val and test people 1 per cell (8): 2,112 images.
  Every image: horizontal mirror, yaw up to ±15° (perspective), roll ±10°, scale ±8%, relighting.
  Degraded cells add Gaussian blur sigma 1-3 or motion blur 5-15 px, face downscaled to 32-64 px wide, low light with
  probability 0.5 (gamma 1.6-2.5), noise sigma 5-20, JPEG quality 20-50, upscaling back.
  Masks and sunglasses are drawn procedurally on the landmarks; every image has an exact occlusion mask, a pixel-aligned
  clean target and the full transform `H_total` back to the canonical frame.
- GFPGAN outputs are cached once. GAN 2.0 training inputs are unwarped with `H_total` plus ±3 px / ±3° jitter. The
  real inference path (detected landmarks) is also cached for every row and is what all evaluation, the GAN 2.0 train
  probe and fusion training use; undetected faces count as misses.
- Optional: CelebAMask-HQ pseudo-sketches (pencil and XDoG styles) for GAN 1.0 pretraining if the data is on disk.

## 5. Training

Order: GAN 1.0 pretrain (optional) -> GAN 1.0 fine-tune -> GAN 2.0 -> embedding cache -> fusion -> calibration.
Each stage consumes the frozen outputs of the previous one.

Epoch = one pass over the stage's training items with fresh augmentation. Iteration = one D update then one G update
on the same batch (AMP fp16, gradient clip 10, then EMA update of G with decay 0.999).

| Hyperparameter | GAN 1.0 fine-tune | GAN 1.0 pretrain | GAN 2.0 | Fusion gate |
|---|---|---|---|---|
| items per epoch | 76 pairs | up to 21,700 pairs | 1,216 pairs | 1,216 (sketch, CCTV) pairs |
| batch | 4 (largest that fits under 85% VRAM) | 8 | 8 (one per cell; 4 if needed) | 64 |
| epochs (max) | 200 | 8 | 100 | 200 |
| optimiser | Adam (0.5, 0.999) | Adam | Adam (0.5, 0.999) | AdamW, wd 1e-3 |
| learning rate | 1e-4 (2e-4 from scratch), G and D | 2e-4 | 2e-4, G and D | 1e-3 |
| LR schedule | linear decay to 0 from epoch 100 | constant | linear decay from epoch 50 | constant |
| eval every | 5 epochs | 1 epoch | 5 epochs | every epoch |
| early stopping | 8 evals without improvement | val id_cos stalls 3 epochs | 6 evals | 20 epochs |
| sampler | random | random | cell-balanced; weak cells x1.5, hard identities x2 | random, modality dropout 0.15 |

Losses:

| Term | GAN 1.0 | GAN 2.0 |
|---|---|---|
| adversarial (LSGAN) | 1 | 1 |
| L1 | 100 | 100, weight 5 inside the occlusion mask |
| VGG perceptual | 10 | 10 |
| identity (FaceNet, 1 - cos) | ramp 0 -> 5 over epochs 0-20 | ramp 0 -> 5 over epochs 0-15 |
| InfoNCE vs the 76 train identities, tau 0.07 | 1 from epoch 20 | 1 from epoch 15 |
| mask BCE + Dice | none | 1 |

DiffAugment (color, translation, cutout), probability 0.8, applied identically to the condition and image of real and
fake pairs in both the D and G steps. Raise to 1.0 if the discriminator dominates.

Augmentation, GAN 1.0: shared flip p 0.5, rotation ±5°, scale ±4%; sketch-only contrast 0.8-1.25, 1-px stroke
erode/dilate p 0.3, paper noise std 0.03. GAN 2.0: joint flip p 0.5 (the CCTV synthesis already randomises the rest).

Checkpoint selection: `val_rank1 + 0.001 * val_id_cos` on the EMA generator; always keep `last.pth` and `best_ema.pth`.

Fusion: compare F0a sketch only, F0b CCTV only, F1 fixed 0.5, F2 quality (w in {1, 2, 4, 8} tuned on train),
F3 gate, F4 score level (w_s in {0.3 ... 0.7} tuned on train) on 96 validation queries (12 people x 8 cells) against
88 gallery photos. Ship F3 only if it beats the best of F1, F2, F4 by at least 2 of the 96 queries; otherwise ship the
best parameter-free method.

Feedback loop (what the "feedback" arrows in the design mean): (1) identity and InfoNCE losses push each generator to
rank its own person first; (2) validation rank-1 every 5 epochs selects checkpoints, triggers early stopping, boosts
weak CCTV cells and hard identities; (3) investigator feedback re-ranks queries in the app. There is no recurrent network.

Overfitting controls: identity-disjoint splits, frozen recognisers, DiffAugment, dropout, EMA, early stopping on
validation, train-probe gap monitoring (12 train people evaluated like validation), small regularised gate.

Anomaly rules (checked automatically after every eval, playbook in `docs/model/shared/anomaly_playbook.md`):
NaN/inf (A1); D(real) - D(fake) > 0.85 (A2); D cannot separate after epoch 10 (A3); output spread < 0.02 (A4,
collapse); train - val rank-1 > 0.35 (A5); val rank-1 more than 0.10 below its best for 4 evals (A6).

Hardware and time: one 6 GB CUDA laptop. GAN 1.0 about 1-2 h, GAN 2.0 about 2-4 h, data prep and fusion under 1 h.
Optional pretraining 1-3 h. No new training starts after Wed 4 Nov 11:00 IST.

## 6. Evaluation

Galleries: validation 12 probes vs 88 photos (train + val); test G100 (100 test photos, standard closed set) and G188
(plus 88 distractors). Test is used once, in Final Testing T0, with the frozen export.

Systems: `raw_sketch`, `gan1_sketch`, `raw_cctv`, `gfpgan_cctv`, `gan2_cctv`, `fused_fixed`, `fused_quality`,
`fused_gate`, `fused_score`, and `shipped`.

Metrics (definitions in `docs/model/shared/metrics_and_plots.md`):
- Identification: rank-1 (identification accuracy), rank-3 (what the UI shows), rank-5, MRR, CMC 1-20.
- Verification over all probe x gallery pairs: ROC AUC, AP, EER, TAR at FAR 10%, 1%, 0.1%; at the FAR 1% validation
  threshold: accuracy, balanced accuracy, precision, recall, F1, confusion counts.
- Generation: identity cosine (ArcFace, generated vs own photo), SSIM, PSNR, LPIPS; FID only in the final report with a
  caveat.
- Mask head: IoU, Dice, precision, recall, F1, pixel accuracy.
- Per-cell rank-1 (8 CCTV conditions) and detection rate per cell.
- Calibration: T, NLL, ECE, reliability diagram.
- Test statistics: 95% person-level bootstrap CI (5,000 resamples) for rank-1 and rank-3; exact McNemar shipped vs
  each single branch.

## 7. What must be displayed

### 7.1 Console during training (every run)

A progress bar per epoch with live `g_l1`, `d_total`, iterations per second; one line per evaluation with val rank-1,
rank-3, AUC, identity cosine, SSIM, LPIPS and the best so far; anomaly lines when they fire.

### 7.2 Run folder (every run, `model/runs/<YYYYMMDD-HHMM>_<phase>_<name>/`)

`config.yaml` (all hyperparameters, written before step 1), `steps.csv` (every 10 iterations: every loss term, loss
weights, D(real)/D(fake) means, gradient norms, output spread), `epochs.csv` (every eval: all train and val metrics,
learning rates, VRAM), `eval/epoch_XXXX.json`, `samples/epoch_XXXX.png`, `checkpoints/`, `anomalies.md`,
`summary.json`, `tb/` (TensorBoard), and these plots regenerated after every eval:

| Plot | Shows |
|---|---|
| loss_generator.png | g_total, g_adv, g_l1, g_vgg, g_id, g_nce, g_mask |
| loss_discriminator.png | d_total, d_real, d_fake |
| d_outputs.png | D(x) vs D(G(x)) mean outputs |
| grad_norms.png | generator and discriminator gradient norms |
| lr.png | learning rates |
| rank_train_vs_val.png | train rank-1 vs val rank-1/3/5 (overfitting gap) |
| identity_cosine.png | train and val identity cosine |
| image_quality.png, psnr.png | SSIM, LPIPS, PSNR |
| verification.png | AUC, AP, F1, precision, recall, accuracy |
| roc_latest.png, pr_latest.png, cmc_latest.png, score_hist_latest.png | latest eval curves and genuine/impostor scores |
| mask_head.png, per_cell_rank1.png | GAN 2.0 mask metrics and the 4x2 condition heatmap |
| vram.png | peak VRAM |
| progress.gif | sample grids animated across epochs |

`scripts/watch_run.py <run>` re-renders them every 60 s for live viewing; the database ingester (`--watch 60`) feeds
the dashboard.

### 7.3 Reports (committed, `model/reports/`)

`env/`, `eda/` (11 EDA items including the sketch-photo modality gap), `data/` (alignment QC, CCTV report),
`baselines/`, `gan_sketch/`, `gan_cctv/`, `fusion/` (method bars, per-cell, CMC, ROC, gate-by-cell, missing-modality),
`val_final/`, `ablations/`, `test_final/`. Each REPORT.md has a hyperparameter table, the best-epoch metrics against the
relevant baseline, all plots, sample grids (first eval, middle, best), anomalies with actions, and 5 findings with
numbers.

### 7.4 Dashboard (frontend)

Investigate (upload, animated two-lane pipeline, fusion node with gate histogram, top 3 with probability count-up,
threshold marker, region bars, feedback, compare slider); Query detail (replay); History; Gallery (with enrolment);
Training (run picker, hyperparameter strip, KPI tiles, tabs: Overview, Generator, Discriminator, Quality, Verification,
Mask, Samples scrubber, Plots gallery, Anomalies, Config = every hyperparameter of the run); Evaluation (systems table
with CIs, CMC, ROC, per-cell heatmap, ablations, reliability); System (health, model version, threshold, temperature).

### 7.5 Final paper outputs (T0.2)

Main table (systems x rank-1/3 with CIs, AUC, F1) for G100 and G188, per-cell table, ablation table (markdown and
LaTeX); figures at 300 dpi PNG and PDF: CMC, ROC, per-cell heatmaps, reliability, t-SNE, qualitative grid,
G100 vs G188, ablations.

## 8. Expected results and acceptance

We do not promise absolute numbers before measuring. Acceptance is relative and every claim needs a run_id.

Sanity bounds (anything else means a bug):
- `oracle_photo` (aligned ground-truth photo as the query) rank-1 = 1.0.
- Chance rank-1 is 1/88 = 1.1% on validation and 1/100 on test; any trained system must be far above it.
- CCTV detection rate on synthetic CCTV of at least 90% overall; mask IoU of at least 0.70.

Acceptance for the model:
- GAN 1.0 validation rank-1 above `raw_sketch`; GAN 2.0 above `gfpgan_cctv` overall and on at least 5 of 8 cells.
- The shipped fused query above both single branches on validation, overall and on `both/degraded`.
- Train - val rank-1 gap below 0.35 at the selected checkpoint.
- Test report with CIs and McNemar; the same direction as validation or an explicit discussion if not.

What healthy training looks like: g_l1 falls for 50+ epochs then flattens; D(real) about 0.6-0.9 and D(fake) about
0.1-0.4; identity cosine rises after the identity loss ramps in; train-probe rank-1 reaches 1.0 well before validation;
validation rank-1 moves in steps of 1/12, so judge trends over 3 evals. For GAN 2.0, mask IoU passes 0.8 within about
20 epochs and clean cells improve before `both/degraded`.

Literature context for CUFS (different protocols, not targets): published sketch-to-photo recognition rates on the
CUHK subset range from about 81% to 100% rank-1 depending on the method.

System targets: real pipeline mean under 2 s per query; API identify p95 under 3 s real, under 1.5 s mock;
the reveal animation at most 4 s.

## 9. Interfaces

| Contract | Location | Key facts |
|---|---|---|
| Model interface | `model/visagetrace/interface.py` | `get_pipeline(mode)`, `Pipeline.identify/embed_gallery_photo/region_scores/info`, `NoFaceDetected`, `MockPipeline`; no torch import |
| REST | `backend/app/schemas/contract.py`, `frontend/src/api/types.ts` | 15 endpoints incl. `GET /api/runs/{run_id}` (RunDetail with the full config); snake_case; ErrorResponse |
| DB | `database/migrations/001_init.sql` | 12 tables, 4 functions (3 search + active_model_version), 2 views, `vector(512)` |
| Export | `model/export/` | manifest, weights, fusion.json, calibration.json, quality_stats.json, gallery/subjects.csv + embeddings.npy |

Ports: backend 8000, frontend 5173, Postgres 5433. Model modes: `mock` (everyone, no GPU) and `real` (coordinator laptop
from Integration). Mock model: `mock-0.1`, T 0.05, threshold 0.30.

## 10. Repository and ownership

`model/` Pranav, `backend/` Monisha, `frontend/` Prajwal, `database/` Piyush, `docs/` everyone (contracts only via
Pranav), `dataset/` local only. Phases: Master Phase 0 -> model 0-5 in parallel with backend 0-2, frontend 0-3,
database 0-2 -> integration 0-2 -> final testing 0-1. Calendar: start Sat 31 Oct, handover Tue 3 Nov 18:00 IST,
demo Wed 4 Nov.

## 11. Non-negotiables

1. No agent commits or pushes. 2. `dataset/raw/` is read-only after intake. 3. No metric on the test split before T0.
4. Contracts change only through Pranav with a DECISIONS.md entry. 5. Mock mode always works. 6. Every reported number
traces to a run_id. 7. Copy tested material instead of rewriting it. 8. Fix anomalies in the same session.

## 12. Known limitations (state them in the paper)

CUFS sketches are viewed sketches (easier than witness sketches); synthetic CCTV is derived from the same photo that
sits in the gallery; 100 test people give wide CIs; the recogniser's own benchmark is weaker on East Asian faces;
InsightFace weights are for non-commercial research only.

## 13. Glossary

cell = one of the 8 CCTV conditions; canonical frame = the shared aligned 256x256 face frame; EMA = exponential moving
average of generator weights; G100/G188 = test galleries; train probe = 12 train people evaluated like validation;
MOCK = placeholder data that must never reach a report.

## 14. Comprehension checklist (M0.0 asks the agent to answer these)

Splits; CCTV count and cells; what is trained vs frozen and why; which recogniser is used where and why; GAN 1.0 and
GAN 2.0 hyperparameters and loss weights; when identity and InfoNCE switch on; checkpoint selection score; early
stopping; fusion methods and the ship rule; calibration; galleries; every metric; every plot of a run; what the
dashboard shows; sanity bounds and acceptance; non-negotiables.

## 15. Changes relative to VisageTrace_Final_Approach.md

- Optional GAN 1.0 pretraining: at most 8 epochs (the note said 10-15), stopped when validation identity cosine stalls.
- Validation is 12 people carved from the 88 training people (76 train); the note's 88/100 is the standard protocol
  this follows.
- Fusion ship rule is stated in queries (2 of 96) rather than rank-1 points.
- GAN 1.0 has 39.5 M parameters with the upsample+conv decoder (the note quoted the classic transposed-conv pix2pix).
- The API gained `GET /api/runs/{run_id}` so the dashboard can display every hyperparameter.
- The distractor test uses the 88 train+val photos (G188) instead of 1,000 CelebA faces, so it needs no extra data.
