# History, Gallery, Training, Evaluation, System

## History (/history)

Data table (tanstack + shadcn table), server pagination 20 per page: thumbnail (40 px), time (IST, relative with exact
time in a tooltip), inputs (Pencil and Cctv icons), fusion badge, top-1 (photo 32 px + name + code), cosine, probability,
above-threshold dot, feedback count. Row click -> /queries/:id. Empty state: "No identifications yet" + link to Investigate.

## Gallery (/gallery)

Toolbar: split tabs (All, Train, Val, Test, Enrolled), search input (debounced 250 ms), count. Grid of cards
(photo 1:1, name, mono code, split badge), 6-8 per row at 1440 px, pagination 48 per page. Click -> read-only Sheet
with the large photo and an attributes table. "Enrol subject" button -> Dialog (photo dropzone, display name, optional attributes key/value rows) ->
POST /api/subjects -> toast + the new card appears.

## Training (/training, /training/:runId)

- Header: RunPicker (combobox grouped by phase: M2 GAN 1.0, M3 GAN 2.0, M4 Fusion, other), started time, best epoch,
  and a one-line hyperparameter strip from `useRun` (batch, lr_g, epochs, w_l1, w_vgg, w_id_max, diffaug p) so the key
  settings are visible on every tab.
- KPI tiles (4): best val rank-1, val rank-3, val AUC, val identity cosine; each with the delta vs the run's first eval.
- Tabs and charts (MetricChart = shadcn chart line chart; tooltip shared across series; legend toggles series; "Smooth"
  select None/0.6/0.9 EMA for step-level; "Log y" toggle for losses):

| Tab | Series (level) |
|---|---|
| Overview | train_rank1 vs val_rank1, val_rank3 (epoch); val_id_cos (epoch); g_total (step) |
| Generator | g_adv, g_l1, g_vgg, g_id, g_nce, g_mask (step), with loss weights w_id, w_nce on a secondary axis |
| Discriminator | d_total, d_real, d_fake (step); d_real_mean vs d_fake_mean (step) with a shaded 0.85 gap warning band |
| Quality | val_ssim, val_lpips (epoch); val_psnr (epoch) |
| Verification | val_auc, val_ap, val_f1, val_precision, val_recall, val_accuracy (epoch) |
| Mask (GAN 2.0 only) | val_mask_iou, val_mask_dice, val_mask_f1, precision, recall (epoch) |
| Samples | SampleScrubber over `kind=sample` artifacts sorted by epoch: slider, play/pause (2 fps), epoch label; plus `progress.gif` |
| Plots | PlotGallery of `kind=plot` PNGs (masonry), click -> lightbox dialog with download link |
| Anomalies | `anomalies.md` artifact rendered as a list (if present) |
| Config | every hyperparameter from `useRun(runId).config`, rendered as grouped key/value tables (data, model, loss, diffaug, pretrain/finetune/train, eval), values in mono; a "Copy as YAML" button; plus the `summary` block (best epoch, epochs run, stopped early, wall minutes, GPU) |

Missing series render nothing (no empty axes). Charts use `--chart-1..7` in order.

## Evaluation (/evaluation, /evaluation/:name)

ReportPicker (baselines, val_final, test_final, ablations); MOCK banner when `payload.note` mentions MOCK.
- SystemsTable: one row per system in `payload.systems`, columns rank1, rank3, rank5, MRR, AUC, AP, EER, TAR@FAR1%,
  F1, precision, recall, balanced accuracy; best value per column emphasised with font weight; sortable. When
  `payload.ci` exists, show rank-1 and rank-3 as `0.71 [0.64, 0.78]`; when `payload.significance` exists, list each
  comparison under the table (a vs b, a-only, b-only, p-value).
- CmcChart: one line per system (rank 1-20). RocChart: log-x FAR axis, one line per system.
- CellHeatmap: 4 x 2 grid (occlusion x quality) for the selected system, colour from --heat-0 to --heat-1, values in
  the cells; system selector above it. Detection-rate table next to it if present.
- AblationChart: grouped bars (rank-1, rank-3, AUC) per ablation row.
- ReliabilityChart (if `calibration` present): bars of accuracy per confidence bin with the diagonal.
- Notes list.

## System (/system)

Health card (status, DB, model mode, model version, gallery size, threshold, temperature), API base and MSW status,
links to docs (README and INSTRUCTIONS on GitHub paths), app version.
