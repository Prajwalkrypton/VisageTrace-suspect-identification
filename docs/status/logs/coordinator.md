# Coordinator (Pranav): Master Phase 0, integration, final testing: log

Only this area's owner (and their AI agent) edits this file, so it never causes merge conflicts.
Pranav may add answers under Questions.

## Run log

Appended by the agent at the end of every prompt (format in CLAUDE.md). Humans may add manual steps
(e.g. "committed backend phase 1").

| time (IST) | prompt | gate | who | key number or note |
|---|---|---|---|---|
| 2026-10-31 20:00 | M0-skeleton | PASS | Pranav | 5 root files identical (sha256), 22 dirs, 4 stub READMEs, RUNS.md, manifest.json, contracts copied |
| 2026-10-31 21:00 | M0-contracts | PASS | Pranav | check_structure 59/59, check_spec_consistency 155/155; pyproject.toml + requirements-model.txt added |
| 2026-10-31 22:00 | MP0.3 status board and handover | PASS | Pranav | check_structure 61/61 with --db; db schema applied; git status clean |
| 2026-10-31 23:00 | M0.0 project induction | PASS | Pranav | check_spec_consistency 155/155; PROJECT_UNDERSTANDING.md written; 0 mismatches |
| 2026-11-01 00:30 | M0.1 environment | PASS | Pranav | torch 2.11.0+cu128 CUDA True RTX4050 6GB; CUDAExecutionProvider+TensorrtExecutionProvider; download_pretrained PASS; pyproject.toml build-backend fixed |
| 2026-11-01 16:00 | M0.2 package skeleton | PASS | Pranav | 17 modules, 43/43 ref tests, 17/17 pytest, train_loop PASS (mask IoU 0.65→0.78); recommended_batch_gan1=8; D-7+D-8 recorded; 276/276 spec consistency |
| 2026-11-01 19:00 | M0.3 dataset intake + EDA | PASS | Pranav | 188/188 pairs moved to dataset/raw/ (read-only); 11 EDA figures; YuNet 100%/100%; cos(own)=0.383 vs cos(other)=0.043; D-9 key-regex fix |
| 2026-11-01 21:00 | M1.1 alignment + splits | PASS | Pranav | 188+188 aligned PNGs 256×256; eye-std 1.49 px (<2); splits 76/12/100 disjoint; f% diff max 4.0 pp; QC lowest-overlap inspected — strokes on features; no problem pairs |
| 2026-11-01 22:00 | M1.2 synthetic CCTV | PASS | Pranav | 2112 images (76×16+12×8+100×8); input/occ_mask/target each 2112; no failures; balance 0 issues; preview inspected — masks on lower face, glasses on eyes; cctv_report.md written |
| 2026-11-01 23:30 | M1.3 GFPGAN cache | PASS | Pranav | 2112/2112 cached; detection 100% all cells (train+val); eye-pos error 5.91 px (median 4.24); gfpgan_retinaface 2103 / yunet_restored 9 / none 0; 18.0 min GPU (RTX 4050) |
| 2026-11-01 23:59 | M1.4 baselines | PASS | Pranav | oracle R1=1.000 PASS; raw_sketch=0.917; raw_cctv=0.943 (det 90%); gfpgan_cctv=0.865; B6 triggered on both/degraded+glasses/degraded (weight=0.5 already applied; < 48px bypass N/A); REPORT.md+summary.json+5 plots written |
| 2026-12-11 12:30 | runnable-clone bundle | PASS | Pranav (agent) | ~64 MB of export/dataset subset/3 runs committed; 2 trained generators in Release weights-vt-2026.11.04-r1; pairs.csv paths made relative; README laptop guide |

## Daily updates

Newest at the top, by 21:00 every day.

```
### 2026-11-01
Done: <prompt ids and gate result>
Today/next: <prompt ids>
Blocked: <none | what, and the question id below>
```

## Questions

Ask here instead of guessing; tag who should answer and tell them. Answers go under the question. Never delete a
question; mark it answered.

```
### Q-C1 [open|answered] to <name>, <date>
Question: ...
Context: file path, error text, what you tried
Answer (<name>, <date>): ...
```
