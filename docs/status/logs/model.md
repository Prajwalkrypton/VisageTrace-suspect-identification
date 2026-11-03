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
