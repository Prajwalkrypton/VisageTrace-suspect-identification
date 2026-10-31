# Model Phase 1: data preparation (Pranav, Day 1)

---

## M1.1 Canonical alignment and identity splits

Model: Opus. Expected: 20 min.

~~~
Follow CLAUDE.md. Read docs/model/phase_1_data/context/01_alignment_and_splits.md and
docs/model/shared/training_protocol.md section 1 and 3.

Write model/scripts/10_align_and_split.py implementing steps 1-7 exactly, using visagetrace.data.align and
visagetrace.paths. Run it. Then:
- print the eye-centre std after alignment, number of fallback alignments (photos and sketches), overlap percentiles
- open dataset/processed/qc/lowest_overlap.png with the Read tool and tell me if strokes sit on the facial features
- copy the QC overlay sheet and overlap histogram to model/reports/data/
Gate: the M1.1 rows of docs/model/phase_1_data/tests/validation.md.
~~~

---

## M1.2 Synthetic CCTV

Model: Sonnet. Expected: 10 min.

~~~
Follow CLAUDE.md. Read docs/model/phase_1_data/context/02_cctv_and_gfpgan.md (first section).

visagetrace/data/cctv_synth.py is already in place (from M0.2). Write model/scripts/11_make_cctv.py that calls its
main() with the arguments shown in the context, run it, then write model/scripts/11b_cctv_report.py that builds
model/reports/data/cctv_report.md (count table per split x cell, preview.jpg copy, occlusion-ratio histogram per
occluder type, histograms of face_px, blur type, noise, jpeg from the params column). Open preview.jpg and confirm the
masks and glasses sit on the right facial regions of CUHK faces. If they do not, adjust only the outline numbers in
add_face_mask / lens offsets, re-run, and state what you changed.
Gate: M1.2 rows of tests/validation.md.
~~~

---

## M1.3 GFPGAN cache and canonical unwarp

Model: Opus. Expected: 15 min coding + 10-25 min GPU.

~~~
Follow CLAUDE.md. Read docs/model/phase_1_data/context/02_cctv_and_gfpgan.md (second section) and
docs/model/phase_1_data/material/gfpgan_wrapper.py (already copied to visagetrace/restore/gfpgan.py in M0.2).

1. Write model/scripts/12_gfpgan_cache.py with --limit N and --split options. Run with --limit 20 over mixed cells.
   Open 4 results (Read tool): enhanced frame, canonical restored, unwarped mask over the aligned photo. Report the
   mean eye-position error between unwarped train images and the template (should be a few px).
   If GFPGANer attributes differ from the wrapper's assumptions, fix the wrapper (keep its API) and say what changed.
2. Run on all 2,112 rows with a progress bar. Write manifest_canonical.csv.
3. Print the detection rate per cell for train and val via the inference path (test is processed but not reported)
   and the method mix
   (gfpgan_retinaface / yunet_restored / yunet_clahe_x2 / none).
Gate: M1.3 rows. Note GPU minutes taken.
~~~

---

## M1.4 Baselines (no training) and sanity checks

Model: Opus. Expected: 15 min.

~~~
Follow CLAUDE.md. Read docs/model/phase_1_data/context/03_baselines.md and docs/model/shared/metrics_and_plots.md.

Write model/scripts/13_baselines.py using visagetrace.recog.arcface (embed_canonical with flip TTA),
visagetrace.eval.metrics and visagetrace.eval.plots. Validation probes only (plus train probe set for reference).
Produce everything listed in the context into model/reports/baselines/. oracle_photo must be rank-1 = 1.0; if not,
find and fix the bug before reporting. If gfpgan_cctv < raw_cctv on degraded cells, apply anomaly B6 from
docs/model/shared/anomaly_playbook.md, re-run M1.3 for the affected rows, and report both numbers.
Gate: table of rank-1 / rank-3 / AUC per system, per-cell heatmap paths, findings.
~~~

---

## M1.5 Optional: pseudo-sketch pretraining set

Model: Sonnet. Expected: 15 min. Skip if no CelebA data on disk (mark "skipped" in PROGRESS.md).

~~~
Follow CLAUDE.md. Read docs/model/phase_1_data/context/04_pseudo_sketch_optional.md.
Check dataset/external/ for CelebAMask-HQ images. If absent, report "skipped" with a PASS gate and stop.
Otherwise write model/scripts/14_pseudo_sketch.py, generate up to 21,700 pairs (use --limit 10000 if I say time is
short), produce the comparison sheet, open it, and tune parameters once if line weight differs from CUHK sketches.
Gate: pair count, sheet path, parameter values used.
~~~
