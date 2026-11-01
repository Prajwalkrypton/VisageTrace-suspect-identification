# Model PROJECT_UNDERSTANDING.md (M0.0)

Written by: Pranav (coordinator + model)
Source of truth verified against: `docs/project_spec.yaml` v1.0
Spec checker: `check_spec_consistency.py` — RESULT: PASS (155/155)

---

## Section 1 — Comprehension checklist answers

Every number in this section was cross-checked against `docs/project_spec.yaml`; mismatches are listed at the end.

### Splits

188 people, one frontal photo + one artist sketch each (CUHK student subset of CUFS).
Split is by **person** (identity-disjoint), seed 42, stratified by the sex prefix (`f`/`m`) in the CUHK key:

| Split | People | Role |
|---|---|---|
| train | 76 | GAN updates, fusion training, quality statistics, InfoNCE identity bank |
| val | 12 | early stopping, checkpoint selection, fusion choice, temperature, threshold |
| test | 100 | Final Testing T0 only, never touched before then |

Validation retrieval gallery = **88 photos** (all 76 train + 12 val), so rank-1 is non-trivial (12 probes, 87 distractors).
Test galleries: G100 = 100 test photos (closed set); G188 = 100 + 88 distractors (train+val photos).
Train-probe set = 12 fixed train identities, evaluated exactly like validation at every eval to monitor the overfitting gap.

### CCTV count and cells

8 cells = occlusion {none, mask, glasses, both} × quality {clean, degraded}.
Variants per person: train 2, val/test 1.
Total: 76×16 + 12×8 + 100×8 = **2,112 images**.

Each image: horizontal mirror, yaw ±15°, roll ±10°, scale ±8%, relighting.
Degraded cell extras: Gaussian blur σ 1–3 or motion blur 5–15 px, face downscaled to 32–64 px wide, low-light p=0.5 (γ 1.6–2.5), noise σ 5–20, JPEG quality 20–50, then upscaled back.
Every image has an exact occlusion mask, a pixel-aligned clean target, and the full transform `H_total` back to the canonical frame.

### What is trained vs frozen and why

| Component | Status | Why |
|---|---|---|
| GAN 1.0 (UNetAttn) | **trained** | learns sketch→photo on our 76 pairs |
| GAN 2.0 (DeoccNet) | **trained** | learns CCTV de-occlusion on our 1,216 CCTV pairs |
| Fusion gate (MLP) | **trained** | learns per-dimension weighting on our embedding pairs |
| Temperature T | **fitted** | calibrates probabilities on validation |
| YuNet 2023mar | frozen | 188 faces cannot retrain a detector |
| GFPGAN v1.4 | frozen | embeds a pretrained StyleGAN2 prior; our 188 faces cannot retrain it |
| ArcFace w600k_r50 | frozen | used for gallery indexing, search and all evaluation; must not be the same network the generator optimises against |
| FaceNet vggface2 | frozen | used only in training losses (identity + InfoNCE); keeping it separate from ArcFace means the generator cannot shortcut to memorise the evaluation metric |
| VGG16 | frozen | perceptual loss; ImageNet pretrained, no reason to fine-tune |

Core principle: 188 people cannot train GFPGAN, StyleGAN or a face recogniser from scratch. Everything frozen was pretrained at scale; only the two generators, the 0.4 M gate, and one temperature scalar learn from our data.

### Which recogniser is used where and why

**ArcFace w600k_r50** (buffalo_l, loaded via onnxruntime — no `insightface` package):
- Gallery embedding at seed time (Database Phase 1)
- Every eval during training (rank-1, AUC, identity cosine)
- All inference at serve time (the product metric)
- 112×112 crop from the fixed canonical matrix; flip test-time augmentation; 512-d L2-normalised

**FaceNet InceptionResnetV1 vggface2** (frozen):
- Identity loss (1 − cosine) and InfoNCE inside the GAN training loops ONLY
- Never used for evaluation — prevents the generator grading its own output with the same network it optimises against (Decision D-5)

### GAN 1.0 hyperparameters and loss weights

Architecture: `UNetAttn` — pix2pix U-Net, 8 levels for 256 px, upsample+conv decoder (no transposed-conv artefacts), InstanceNorm, dropout 0.5 in 3 innermost decoder blocks, one SAGAN self-attention at 32×32 resolution, 1→3 channels. **39.5 M params**. Discriminator: 70×70 PatchGAN with spectral norm, cat(sketch, photo) → 4 input channels, 30×30 output, 2.8 M params.

| Hyperparameter | Value |
|---|---|
| Batch size | 4 (largest under 85% VRAM) |
| Max epochs | 200 |
| LR (G and D, fine-tune) | 1e-4 (2e-4 from scratch) |
| Optimiser | Adam (β1=0.5, β2=0.999) |
| LR schedule | linear decay to 0 from epoch 100 |
| Eval every | 5 epochs |
| Early stopping | 8 evals without improvement |
| EMA decay | 0.999 |
| Grad clip | 10 |
| AMP | fp16 |
| DiffAugment | color,translation,cutout p=0.8 |

Loss weights:

| Term | Weight | Note |
|---|---|---|
| Adversarial (LSGAN) | 1 | |
| L1 | 100 | |
| VGG perceptual | 10 | relu1_2..relu4_3 |
| Identity (FaceNet, 1−cos) | ramp 0→5 over epochs 0–20 | |
| InfoNCE vs 76 train IDs | 1 from epoch 20 | τ=0.07 |

### GAN 2.0 hyperparameters and loss weights

Architecture: `DeoccNet` — mask U-Net (depth 6, 32 filters) predicts occlusion logits; gated-convolution U-Net (depth 8, 64 filters, attention at 32×32) takes RGB + mask probability. **64.4 M params**. Discriminator: PatchGAN on cat(input RGB, output RGB) → 6 input channels.

| Hyperparameter | Value |
|---|---|
| Batch size | 8 (one per cell; 4 if OOM) |
| Max epochs | 100 |
| LR (G and D) | 2e-4 |
| Optimiser | Adam (β1=0.5, β2=0.999) |
| LR schedule | linear decay to 0 from epoch 50 |
| Eval every | 5 epochs |
| Early stopping | 6 evals without improvement |
| Sampler | cell-balanced; weak cells ×1.5, hard identities ×2 |
| Train align jitter | ±3 px, ±3° |

Loss weights:

| Term | Weight | Note |
|---|---|---|
| Adversarial (LSGAN) | 1 | |
| L1 | 100 | weight ×5 inside the occlusion mask |
| VGG perceptual | 10 | |
| Identity (FaceNet, 1−cos) | ramp 0→5 over epochs 0–15 | |
| InfoNCE vs 76 train IDs | 1 from epoch 15 | τ=0.07 |
| Mask BCE + Dice | 1 | |

### When identity and InfoNCE switch on

| Loss | GAN 1.0 | GAN 2.0 |
|---|---|---|
| Identity (FaceNet) | ramps from 0 to 5 over **epochs 0–20** | ramps from 0 to 5 over **epochs 0–15** |
| InfoNCE | starts at weight 1 from **epoch 20** | starts at weight 1 from **epoch 15** |

Rationale: identity loss starts gently so the generator first learns pixel structure, then increasingly pressures it to preserve the person. InfoNCE (which compares against all 76 train identities) switches on only after the generator produces recognisable faces, so the contrastive signal is meaningful.

### Checkpoint selection score

`val_rank1 + 0.001 * val_id_cos`

With only 12 validation people, rank-1 changes in steps of 1/12 ≈ 0.083. The 0.001 × id_cos term is a tie-breaker that favours better-looking generated faces when rank-1 is equal.
Always save: `checkpoints/last.pth` (every epoch) and `checkpoints/best_ema.pth` (when selection score improves).

### Early stopping

| Stage | Patience |
|---|---|
| GAN 1.0 fine-tune | **8 evals** without improvement (= 40 epochs) |
| GAN 1.0 pretrain (optional) | val id_cos stalls for 3 epochs |
| GAN 2.0 | **6 evals** without improvement (= 30 epochs) |
| Fusion gate | 20 epochs without improvement |

### Fusion methods and the ship rule

5 methods are trained/evaluated on **96 validation queries** (12 people × 8 cells) against 88 gallery photos:

| Label | Method |
|---|---|
| F0a | sketch only |
| F0b | CCTV only |
| F1 | fixed α=0.5 |
| F2 | quality-weighted (sigmoid(w(Q_s − Q_c))), w ∈ {1,2,4,8} tuned on train |
| F3 | learned gate: g = sigmoid(MLP([e_s, e_c, q_s, q_c])), 1032→256→512 GELU, dropout 0.3 |
| F4 | score-level: weighted sum of cosines, w_s ∈ {0.3…0.7} tuned on train |

**Ship rule:** ship F3 (the gate) only if it beats the best of {F1, F2, F4} by **at least 2 of the 96 queries**. Otherwise ship the best parameter-free method. This prevents shipping a gate that wins by noise.

### Calibration

- Temperature T fitted on validation by minimising NLL over all probe × gallery pairs, constrained to **[0.01, 1.0]**.
- Threshold = cosine at FAR = 1% on validation.
- Stored in `model/export/calibration.json`.
- Display: T, NLL, ECE, reliability diagram (section 7.4 dashboard).

### Galleries

| Name | Probes | Gallery photos | Used when |
|---|---|---|---|
| Validation | 12 val | 88 (76 train + 12 val) | every training eval, checkpoint selection, fusion choice, calibration |
| G100 | 100 test | 100 test | Final Testing T0 only |
| G188 | 100 test | 188 (100 test + 88 distractors) | Final Testing T0 only |

### Every metric

**Identification:**
rank-1 (identification accuracy), rank-3 (what the UI shows), rank-5, MRR, CMC k=1..20

**Verification** (every probe×gallery pair):
ROC AUC, AP, EER, TAR@FAR 10%/1%/0.1%; at the FAR=1% validation threshold: accuracy, balanced accuracy, precision, recall, F1, confusion counts

**Generation quality:**
identity cosine (ArcFace, generated vs own ground-truth photo), SSIM, PSNR, LPIPS; FID in final report only with caveat

**GAN diagnostics:**
each loss term separately, D(real) and D(fake) mean outputs, gradient norms, `out_std_batch` (spread < 0.02 = collapse A4), loss weights over time

**Mask head (GAN 2.0):**
pixel IoU, Dice, precision, recall, F1, pixel accuracy at threshold 0.5

**Per-cell rank-1:** 8 CCTV conditions × all evaluated systems; detection rate per cell

**Calibration:** T, NLL, ECE, reliability diagram

**Test-only statistics:** 95% person-level bootstrap CI (5,000 resamples) for rank-1 and rank-3; exact McNemar (shipped vs each single branch)

### Every plot of a run (`plots.render_run`, regenerated after every eval)

| File | Content |
|---|---|
| `loss_generator.png` | g_total, g_adv, g_l1, g_vgg, g_id, g_nce, g_mask |
| `loss_discriminator.png` | d_total, d_real, d_fake |
| `d_outputs.png` | D(x) vs D(G(x)) mean outputs over epochs |
| `grad_norms.png` | generator and discriminator gradient norms |
| `lr.png` | learning rates |
| `rank_train_vs_val.png` | train rank-1 vs val rank-1/3/5 (overfitting gap monitor) |
| `identity_cosine.png` | train and val identity cosine over epochs |
| `image_quality.png` | SSIM and LPIPS over epochs |
| `psnr.png` | PSNR over epochs |
| `verification.png` | AUC, AP, F1, precision, recall, accuracy |
| `roc_latest.png` | ROC curve at the latest eval |
| `pr_latest.png` | PR curve at the latest eval |
| `cmc_latest.png` | CMC k=1..20 at the latest eval |
| `score_hist_latest.png` | genuine and impostor cosine score distributions |
| `mask_head.png` | mask IoU/Dice/F1 over epochs (GAN 2.0 only) |
| `per_cell_rank1.png` | 4×2 condition heatmap (GAN 2.0 only) |
| `vram.png` | peak VRAM per epoch |
| `progress.gif` | sample grids animated across all evaluated epochs |

`scripts/watch_run.py <run>` re-renders every 60 s for live viewing. Database `--watch 60` feeds the dashboard live.

### What the dashboard shows

**Investigate page:** upload sketch and/or CCTV → animated two-lane pipeline (7 stage images in fixed order) → fusion node with gate histogram → top-3 matches each with: photo, softmax probability count-up, cosine, threshold marker, per-region bars (eyes, brows, nose, mouth, jaw), feedback (Likely/Unsure/Not him), compare slider.

**Query detail:** replay any past query.

**History:** list of all queries.

**Gallery:** all 188 subjects; enrol new person with a photo (split = `enrolled`).

**Training page:** run picker → hyperparameter strip → KPI tiles → tabs: Overview, Generator losses, Discriminator losses, Quality (generation), Verification, Mask (GAN 2.0), Samples scrubber, Plots gallery, Anomalies, Config (every hyperparameter of the run).

**Evaluation page:** multi-system table with CIs, CMC, ROC, per-cell heatmap, ablations table, reliability diagram.

**System page:** health, model version, threshold, temperature.

### Sanity bounds and acceptance

**Sanity bounds (bugs if violated):**
- Oracle photo rank-1 = **1.0** exactly (aligned ground-truth photo as its own query)
- Chance rank-1 = **1.1%** on validation (1/88), **1.0%** on test (1/100) — any trained system must be far above
- CCTV detection rate ≥ **90%** overall; mask IoU ≥ **0.70**

**Acceptance criteria:**
- GAN 1.0 val rank-1 > `raw_sketch`; GAN 2.0 val rank-1 > `gfpgan_cctv` overall and on ≥ 5 of 8 cells
- Shipped fused query above both single branches on validation, overall and on `both/degraded`
- Train − val rank-1 gap < **0.35** at the selected checkpoint
- Test report with CIs and McNemar; same direction as validation or explicit discussion

**System latency targets:**
- Real pipeline mean < **2 s** per query
- API identify p95 real < **3 s**, mock < **1.5 s**
- Reveal animation ≤ **4 s**

### Non-negotiables

1. No agent commits or pushes.
2. `dataset/raw/` is read-only after intake (Model Phase 0.3).
3. No metric computed on the test split before Final Testing T0.
4. Contracts change only through Pranav + DECISIONS.md entry.
5. Mock mode (`MODEL_MODE=mock`) always works end-to-end on any laptop, no GPU, no weights.
6. Every reported number traces to a `run_id`.
7. Copy tested material from `docs/**/material/` instead of rewriting.
8. Fix every anomaly (A1–A6) in the same session.

---

## Section 2 — Model phases 0–5: prompt map

Each row is one prompt. "Gate numbers" = the specific values the checker looks for to call PASS.

| Prompt | Produces | How the gate is judged |
|---|---|---|
| **M0.0** | `model/PROJECT_UNDERSTANDING.md` | spec checker 155/155 PASS; checklist items answered (all); mismatches = 0 |
| **M0.1** | `model/.venv`, `model/weights/pretrained/` + `MANIFEST.json` | `torch.cuda.is_available()` True; ArcFace model file size matches; onnxruntime CUDAExecutionProvider active; `check_env.py` 43/43 |
| **M0.2** | `visagetrace` package editable-installed; `model/tests/` passing; `reports/env/env_report.md` | 43/43 env checks PASS; peak VRAM per batch measured and recommended batch size recorded; trainer smoke test PASS |
| **M0.3** | `dataset/raw/` (188 pairs); `dataset/raw/inventory.csv`; `reports/eda/EDA_REPORT.md` (11 items incl. sketch-photo modality gap) | exactly 188 photo keys = 188 sketch keys; f/m counts; detection rate on raw photos; cos(photo, own sketch) > cos(photo, other photo) on average |
| **M1.1** | `dataset/processed/aligned/`; `canonical_template.json`; `pairs.csv`; `dataset/splits/splits.json` + `splits.md` | 76/12/100 identities confirmed; eye landmark std after alignment measured; QC overlay sheets; fallback count reported |
| **M1.2** | `dataset/cctv/` (exactly 2,112 images + masks + targets + manifest); `reports/data/cctv_report.md` | count per split × cell = {76×2, 12×1, 100×1} × 8; `preview.jpg` generated |
| **M1.3** | `dataset/cctv_canonical/` (GFPGAN-restored, unwarped to canonical); GFPGAN cache | detection rate per cell reported; eye error after unwarp measured; 4 sample images opened |
| **M1.4** | `reports/baselines/` (CMC, ROC, per-cell heatmaps); baseline numbers | oracle rank-1 = 1.0; rank-1/3/AUC for raw_sketch, raw_cctv, gfpgan_cctv established |
| **M1.5** | `dataset/external/celeba_pseudo/` or "skipped" note | pair count or explicit "skipped" — no FAIL for skipping |
| **M2.1** | GAN 1.0 trainer code; smoke run folder (1 epoch on 4 pairs); smoke test PASS | overfit on 4 pairs rank-1 = 1.0 by epoch 10; VRAM < 6 GB; seconds-per-epoch measured |
| **M2.2** | pretrain run folder + `best_ema.pth` (optional) | best val id_cos reported; SSIM improving; stopped ≤ 8 epochs |
| **M2.3** | GAN 1.0 full run + `best_ema.pth`; all 18 standard plots + `progress.gif` | val rank-1/3/5, MRR, AUC, AP, F1, P, R, id_cos, SSIM, PSNR, LPIPS; gap < 0.35; rank-1 > raw_sketch baseline |
| **M2.4** | `reports/gan_sketch/REPORT.md` (hyperparameter table, best-epoch metrics, plots, anomalies, 5 findings) | 5 findings with numbers; every mandatory plot present; run_id cited |
| **M3.1** | GAN 2.0 trainer code; smoke run folder; forced-miss test PASS | forced-miss (CCTV branch unavailable) handled correctly; VRAM reported |
| **M3.2** | GAN 2.0 full run + `best_ema.pth`; per-cell heatmap; mask plots | per-cell rank-1 vs gfpgan_cctv baseline; mask IoU ≥ 0.70; detection rate ≥ 90%; gap < 0.35 |
| **M3.3** | `reports/gan_cctv/REPORT.md` | 5 findings with numbers; mask metrics; per-cell table |
| **M4.1** | embedding cache; fusion run + `export/fusion.json`; method comparison bar chart | rank-1/3/AUC for F0a/F0b/F1/F2/F3/F4; ship decision documented (F3 beats best param-free by ≥ 2/96 or best param-free ships) |
| **M4.2** | `export/calibration.json`; `reports/val_final/` (reliability diagram, multi-system CMC/ROC) | T in [0.01, 1.0]; ECE reported; threshold at FAR=1%; full system comparison table |
| **M4.3** | `model/visagetrace/inference.py` (RealPipeline); `model/export/` complete manifest; `dataset/demo/`; `reports/inference_bench.md` | model_version in manifest; reload-and-query cosine delta < 1e-4; mean latency < 2 s on GPU |
| **M5.1** | targeted fine-tune run(s) for any failing acceptance criteria | before/after comparison table; acceptance met or gap documented |
| **M5.2** | `reports/ablations/` | ablation table (remove each component); run_ids cited |
| **M5.3** | frozen export; `export/MODEL_CARD.md` | no further training starts; all acceptance criteria met or discussed |
| **T0.1** | `reports/test_final/` with G100 and G188 results | test rank-1/3 + 95% CI; McNemar p-values; same direction as validation or discussion |
| **T0.2** | paper figures (300 dpi PNG + PDF); LaTeX tables | all required figure files present; tables render |

---

## Section 3 — Five most likely sources of misleading results and the spec rule that prevents each

| Risk | How it produces a false result | Preventing rule |
|---|---|---|
| **1. Test set leakage** | Computing val rank-1 on the 100 test identities would inflate the reported metric (the test gallery is closed-set and our generator saw zero test faces). Any threshold or fusion choice made with test numbers would overfit the paper's final table. | Section 11 rule 3: "No metric on the test split before T0." `dataset/splits/splits.json` is the enforcement file. The trainer never loads test-split embeddings. |
| **2. Train-probe overfitting unreported** | If only the val curve is shown, the train curve can look like clean generalisation while actually collapsing to identity mapping for train people. The gap would be invisible and the checkpoint selection would keep training past the overfitting point. | Section 5: "train − val rank-1 gap < 0.35 at the selected checkpoint." The 12 train-probe identities are evaluated at every eval and plotted on `rank_train_vs_val.png`. Anomaly A5 fires at 0.35. |
| **3. Grading the generator with its own loss network** | If ArcFace were used both inside the training loss and as the evaluation metric, the generator could shortcut: produce outputs that score well on ArcFace without genuinely reconstructing the face. Val rank-1 would look good but generalise to nothing. | Section 3 table: "FaceNet for training losses, ArcFace for indexing and evaluation" (also Decision D-5). These are deliberately different networks. |
| **4. CCTV derived from the same photo as the gallery** | The synthetic CCTV frames are geometrically derived from the gallery photo. A generator that memorises the transform (rather than learning to restore a face) would score well on our synthetic benchmark without working on real CCTV. | Section 12: this is a stated limitation. The prevention inside training is the cell-balanced sampler, the occlusion mask L1 penalty ×5, and the mask head (GAN 2.0 must predict the mask independently, not just copy the input). The test report must cite this limitation explicitly. |
| **5. Temperature calibrated on the same data used for threshold** | If both T and the threshold are fitted on test, probabilities and the binary decision are both overfit to that set and neither transfers to real use. | Section 5: "temperature T fitted on validation ... threshold = cosine at FAR=1% on validation." Only validation is used; test probes never touch the calibration step. |

---

## Section 4 — Conflicts and ambiguities found

**None found.** Every number cross-checked against `docs/project_spec.yaml` was consistent across `PROJECT_SPEC.md`, `CLAUDE.md`, `training_protocol.md`, `metrics_and_plots.md`, `anomaly_playbook.md`, and the material YAML configs (verified by `check_spec_consistency.py` 155/155).

One note worth flagging (not a conflict, a potential confusion): Section 5 of the spec says GAN 1.0 fine-tune batch = 4 "largest that fits under 85% VRAM". The environment report (M0.2) will measure the actual VRAM and confirm or override this. If the laptop GPU cannot fit batch 4 with AMP, the batch is halved and the LR is kept (following anomaly B7). This is consistent with the spec.

---

## Section 5 — Number verification against project_spec.yaml

Every number stated in Sections 1–3 above was sourced from `docs/project_spec.yaml`. The table below lists each number, its yaml key, and whether it matched.

| Number | YAML key | Value in yaml | Match? |
|---|---|---|---|
| Train people: 76 | `data.splits.train` | 76 | ✓ |
| Val people: 12 | `data.splits.val` | 12 | ✓ |
| Test people: 100 | `data.splits.test` | 100 | ✓ |
| Split seed: 42 | `data.split_seed` | 42 | ✓ |
| Val gallery: 88 | `data.val_gallery` | 88 | ✓ |
| G100: 100 | `data.test_galleries.G100` | 100 | ✓ |
| G188: 188 | `data.test_galleries.G188` | 188 | ✓ |
| Train-probe ids: 12 | `data.train_probe_ids` | 12 | ✓ |
| CCTV cells: 8 | `cctv.cells` | 8 | ✓ |
| CCTV variants_train: 2 | `cctv.variants_train` | 2 | ✓ |
| CCTV variants_eval: 1 | `cctv.variants_eval` | 1 | ✓ |
| CCTV total: 2,112 | `cctv.total_images` | 2112 | ✓ |
| Yaw ±15° | `cctv.yaw_deg` | 15 | ✓ |
| Roll ±10° | `cctv.roll_deg` | 10 | ✓ |
| Scale jitter ±8% | `cctv.scale_jitter` | 0.08 | ✓ |
| Face px degraded 32–64 | `cctv.face_px_degraded` | [32, 64] | ✓ |
| Blur σ 1–3 | `cctv.gaussian_blur_sigma` | [1.0, 3.0] | ✓ |
| Motion blur 5–15 px | `cctv.motion_blur_px` | [5, 15] | ✓ |
| Noise σ 5–20 | `cctv.noise_sigma` | [5, 20] | ✓ |
| JPEG quality 20–50 | `cctv.jpeg_quality` | [20, 50] | ✓ |
| Low-light p=0.5 | `cctv.lowlight_p` | 0.5 | ✓ |
| Low-light γ 1.6–2.5 | `cctv.lowlight_gamma` | [1.6, 2.5] | ✓ |
| GFPGAN weight 0.5 | `cctv.gfpgan_weight` | 0.5 | ✓ |
| Train align jitter ±3px/±3° | `cctv.train_align_jitter` | {px:3, deg:3} | ✓ |
| GAN 1.0 params 39.5 M | `models.gan1.params_m` | 39.5 | ✓ |
| GAN 1.0 nf=64 | `models.gan1.nf` | 64 | ✓ |
| GAN 1.0 depth=8 | `models.gan1.depth` | 8 | ✓ |
| GAN 1.0 attn_res=32 | `models.gan1.attn_res` | 32 | ✓ |
| GAN 1.0 dropout=0.5 | `models.gan1.dropout` | 0.5 | ✓ |
| GAN 2.0 params 64.4 M | `models.gan2.params_m` | 64.4 | ✓ |
| GAN 2.0 gen_depth=8 | `models.gan2.gen_depth` | 8 | ✓ |
| GAN 2.0 nf=64 | `models.gan2.nf` | 64 | ✓ |
| GAN 2.0 mask_net_depth=6 | `models.gan2.mask_net_depth` | 6 | ✓ |
| GAN 2.0 mask_nf=32 | `models.gan2.mask_nf` | 32 | ✓ |
| Fusion gate params 396,036 | `models.fusion_gate.params` | 396036 | ✓ |
| Fusion gate hidden=256 | `models.fusion_gate.hidden` | 256 | ✓ |
| Fusion gate dropout=0.3 | `models.fusion_gate.dropout` | 0.3 | ✓ |
| Fusion gate modality_dropout=0.15 | `models.fusion_gate.modality_dropout` | 0.15 | ✓ |
| Embed dim 512 | `models.embed_dim` | 512 | ✓ |
| Quality dim 4 | `models.quality_dim` | 4 | ✓ |
| GAN 1.0 fine-tune epochs=200 | `training.gan1_finetune.epochs` | 200 | ✓ |
| GAN 1.0 batch=4 | `training.gan1_finetune.batch_size` | 4 | ✓ |
| GAN 1.0 lr=1e-4 | `training.gan1_finetune.lr_g` | 1.0e-4 | ✓ |
| GAN 1.0 lr_decay_start=100 | `training.gan1_finetune.lr_decay_start` | 100 | ✓ |
| GAN 1.0 ema_decay=0.999 | `training.gan1_finetune.ema_decay` | 0.999 | ✓ |
| GAN 1.0 grad_clip=10 | `training.gan1_finetune.grad_clip` | 10.0 | ✓ |
| GAN 1.0 early_stop=8 evals | `training.gan1_finetune.early_stop_patience` | 8 | ✓ |
| GAN 1.0 pretrain epochs=8 | `training.gan1_pretrain.epochs` | 8 | ✓ |
| GAN 1.0 pretrain lr=2e-4 | `training.gan1_pretrain.lr` | 2.0e-4 | ✓ |
| GAN 2.0 epochs=100 | `training.gan2_train.epochs` | 100 | ✓ |
| GAN 2.0 batch=8 | `training.gan2_train.batch_size` | 8 | ✓ |
| GAN 2.0 lr=2e-4 | `training.gan2_train.lr_g` | 2.0e-4 | ✓ |
| GAN 2.0 lr_decay_start=50 | `training.gan2_train.lr_decay_start` | 50 | ✓ |
| GAN 2.0 early_stop=6 evals | `training.gan2_train.early_stop_patience` | 6 | ✓ |
| GAN 2.0 weak_cell_boost=1.5 | `training.gan2_train.weak_cell_boost` | 1.5 | ✓ |
| GAN 2.0 hard_id_weight=2.0 | `training.gan2_train.hard_id_weight` | 2.0 | ✓ |
| w_adv=1.0 | `training.gan1_loss.w_adv` | 1.0 | ✓ |
| w_l1=100 | `training.gan1_loss.w_l1` | 100.0 | ✓ |
| w_vgg=10 | `training.gan1_loss.w_vgg` | 10.0 | ✓ |
| w_id_max=5 | `training.gan1_loss.w_id_max` | 5.0 | ✓ |
| id_ramp GAN1 epochs 0–20 | `training.gan1_loss.id_ramp_end` | 20 | ✓ |
| nce_start GAN1 epoch 20 | `training.gan1_loss.nce_start_epoch` | 20 | ✓ |
| nce_tau=0.07 | `training.gan1_loss.nce_tau` | 0.07 | ✓ |
| id_ramp GAN2 epochs 0–15 | `training.gan2_loss.id_ramp_end` | 15 | ✓ |
| nce_start GAN2 epoch 15 | `training.gan2_loss.nce_start_epoch` | 15 | ✓ |
| l1_mask_weight=5 | `training.gan2_loss.l1_mask_weight` | 5.0 | ✓ |
| DiffAugment p=0.8 | `training.diffaug.p` | 0.8 | ✓ |
| Fusion val_queries=96 | `training.fusion.val_queries` | 96 | ✓ |
| Ship gate margin=2 queries | `training.fusion.ship_gate_margin_queries` | 2 | ✓ |
| T_min=0.01 | `training.calibration.t_min` | 0.01 | ✓ |
| T_max=1.0 | `training.calibration.t_max` | 1.0 | ✓ |
| Anomaly A2 threshold 0.85 | `training.anomaly.d_gap` | 0.85 | ✓ |
| Anomaly A5 threshold 0.35 | `training.anomaly.train_val_gap` | 0.35 | ✓ |
| Anomaly A4 std_min 0.02 | `training.anomaly.out_std_min` | 0.02 | ✓ |
| Rocchio beta=0.5 | `serving.rocchio.beta` | 0.5 | ✓ |
| Rocchio gamma=0.25 | `serving.rocchio.gamma` | 0.25 | ✓ |
| Oracle rank-1=1.0 | `acceptance.oracle_rank1` | 1.0 | ✓ |
| Detection rate ≥ 90% | `acceptance.detection_rate_min` | 0.90 | ✓ |
| Mask IoU ≥ 0.70 | `acceptance.mask_iou_min` | 0.70 | ✓ |
| Max train-val gap 0.35 | `acceptance.max_train_val_gap` | 0.35 | ✓ |
| Bootstrap resamples 5,000 | `acceptance.bootstrap_resamples` | 5000 | ✓ |

**Mismatches: 0**
