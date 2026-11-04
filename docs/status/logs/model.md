# Model (Pranav): log

Only this area's owner (and their AI agent) edits this file, so it never causes merge conflicts.
Pranav may add answers under Questions.

## Run log

Appended by the agent at the end of every prompt (format in CLAUDE.md). Humans may add manual steps
(e.g. "committed backend phase 1").

| time (IST) | prompt | gate | who | key number or note |
|---|---|---|---|---|
| 2026-11-02 00:30 | M2.1 | PASS | Pranav/agent | train_id_cos=0.741 (G), g_l1 -65%, smoke2 clean, interrupt PASS, batch=8 @ 3.811 GB |
| 2026-11-02 01:30 | M2.3 | FAIL | Pranav/agent | val_rank1=0.917=raw_sketch (tied); best_epoch=89, gap=0.000, LPIPS 0.230, B9 patience fix applied |
| 2026-11-02 02:30 | M2.4 | PASS | Pranav/agent | reports/gan_sketch/REPORT.md; 19 plots; 3 sample grids (ep4/44/89); progress.gif; 5 findings |
| 2026-11-02 12:45 | M3.1 | PASS | Pranav/agent | DeoccNet G=64.4M; 11/11 tests; smoke rank1 0.18->0.26 mask_IoU->0.14; VRAM 4.509 GB @batch8; cell/hard-id feedback logged |
| 2026-11-03 02:30 | M3.2 | FAIL | Pranav/agent | gan2 val_rank1=0.719 (warm-start>scratch 0.677); underperforms gfpgan 0.865/raw 0.943 on all occluded+degraded cells; identity collapses after NCE@15; mask IoU 0.848, det 1.0; B8 ArcFace-on-CPU (onnxrt CUDA dll missing) |
| 2026-11-03 03:30 | M3.2-fix | PASS* | Pranav/agent | root cause: gen rewrote whole face (identity loss) + NCE@15 overfit. Fix: mask-composite out=cond*(1-m)+gen*m in DeoccNet.forward + w_nce 1.0->0.1. Run 20261103-0255_M3_fix: val_rank1 0.719->0.812, id_cos 0.37->0.49, no collapse (stable to early-stop ep39), mask IoU 0.910, det 1.0. Beats gfpgan on glasses/degraded 0.833>0.750; both/clean 0.25->0.667. Still < baseline overall mean (both/degraded 0.25, mask/degraded 0.75) |
| 2026-11-03 04:00 | M3.3 | PASS | Pranav/agent | reports/gan_cctv/REPORT.md; 21 plots; 3 sample grids (ep4/24/9); progress.gif; 5 findings; per-cell vs gfpgan/raw; anomaly+feedback tables |
| 2026-11-03 10:50 | M4.1 | PASS | Pranav/agent | cache: sketch=finetune_resume(ep89) cctv=M3_fix(ep9); F3 gate fused val rank-1=1.000 (F0a 0.917/F0b 0.812/F1 0.969/F2 0.969/F4 0.979); both/degraded 1.000; ships gate (+2/96); modality-missing exact (0.917/0.812); fusion.json method=gate, quality_stats.json, fusion_gate.pth exported; 6 fusion plots; D-F1 logged |
| 2026-11-03 11:30 | M4.2 | PASS | Pranav/agent | T=0.010 (lb; 96/96 correct, peaked softmax), ECE=0.0082, thr=0.2877 (FAR1%), TAR@thr=1.000, bal_acc=0.995; 9-system val_final summary.json; 10 plots (reliability, multisystem_cmc, multisystem_roc, 7 per-cell heatmaps); calibration.json+REPORT.md written |
| 2026-11-03 20:30 | M4.3 | PASS | Pranav/agent | RealPipeline (inference.py, torch only there); export model_version vt-2026.11.03-r1, reload cosine 1.000>0.999, 188 gallery; 7/7 RealPipeline tests; demo 12 test ids/24 samples/36 imgs seed7; bench mean 1291 ms p95 1546 ms <2000 (ArcFace on CPU, VRAM 1.55 GB); interface imports w/o torch PASS. Conflicts (Q-M2): check_structure line76 asserts export manifest still mock (M4.3 writes real -> expected FAIL 58/59); check_spec_consistency needs PYTHONUTF8=1 (docs 0x90) + pre-existing gan_sketch.yaml missing in_ch/out_ch from M2.1 |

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
### Q-M1 [open|answered] to <name>, <date>
Question: ...
Context: file path, error text, what you tried
Answer (<name>, <date>): ...
```

| 2026-11-04 00:10 | M5.1 | PASS | Pranav/agent | 50_diagnose->B1 first (gan1 0.9167 ties raw_sketch; B3 also applies but B1 first). Retrain from scratch w_id_max8 nce_start10 -> 20261103-2121 best ep109 val_rank1=0.917 (LR-decay bump from 0.833). 52_compare: TIES incumbent 0110 on rank1/3/5/mrr, worse AUC(0.9978<0.9982)/F1(0.667<0.706)/SSIM/LPIPS, +id_cos only. Did NOT win -> keep 20261102-0110, no generator change, M4.1-M4.3 not re-run, export vt-2026.11.03-r1 unchanged. config reverted, RUNS.md trial flagged NOT_SHIPPED, D-M5.1 logged |
| 2026-11-04 02:30 | M5.2 | PASS | Pranav/agent | 14/16 ablation rows; A2 (w_id_max=0 w_nce=0) rank1=0.917=A1=A3 (id/NCE no effect on 12-id val, run 0047 100ep); B4 (no GFPGAN) rank1=0.781<B3=0.812 (GFPGAN helps, run 0104 killed ep19 best ep9); A4/E1 skipped; reports/ablations/{md,png,summary.json}; RUNS.md updated |
| 2026-11-04 09:30 | M5.3 | PASS | Pranav/agent | export vt-2026.11.04-r1 (43_export.py re-run, reload cos 1.000 all 5 probes); MODEL_CARD.md written (export/); RUNS.md 3 shipped runs marked (0110/M3_fix/M4_fusion) + fusion run added + dup A2 fixed; test-split grep 6 files all allowed (intake/cache/gen/export/demo/split-create); model frozen |

### Q-M2 [open] to Pranav, 2026-11-03
Question: Two Master Phase 0 gate checks no longer pass after M4.3 writes the real export. Both look
like stale/pre-existing issues, not M4.3 regressions. OK to leave as-is, or should the Phase 0 tests
be updated (coordinator-owned, outside model/)?
Context:
- `docs/master_phase_0/tests/check_structure.py` line 76 asserts `export/manifest.json` is still the
  mock placeholder (`mode==mock`, `model_version==mock-0.1`). M4.3's purpose (per
  `contracts/export_format.md` and `phase_4_fusion_export/context/02`) is to write the REAL manifest
  (`mode: real`, `vt-2026.11.03-r1`). Result is 58/59; the two meaningful checks — interface.py
  identical to the contract, and "interface imports without torch, mock identify works" — both PASS.
- `docs/master_phase_0/tests/check_spec_consistency.py` reads files with the platform default encoding;
  on Windows it crashes on byte 0x90 in `docs/PROJECT_SPEC.md` (and two other docs .md). Running with
  `PYTHONUTF8=1` gets past that, then it raises `KeyError: 'in_ch'` at line 105 because
  `model/configs/gan_sketch.yaml` `model:` block has {nf, depth, attn_res, dropout, gated} but no
  `in_ch`/`out_ch` (those are hardcoded 1->3 in the UNetAttn constructor). This gap predates M4.3
  (config authored in M2.1; `gan_sketch.yaml` untouched this session per git status).
Answer (Pranav, <date>): ...
