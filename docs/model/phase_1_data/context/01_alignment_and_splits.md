# Alignment and splits (scripts/10_align_and_split.py)

Uses `visagetrace.data.align` (material/align.py, tested: mean landmark residual under 1 px after alignment on test
faces, ArcFace crop error about 2 px in the 112 crop).

## Steps

1. For every raw photo: `to_square(img, 256)` then YuNet points. Record score. Photos where YuNet fails: list them;
   for those use the median landmarks of all other photos (CUHK framing is consistent) and flag `align_method=fallback`.
2. Template = median of all photo landmark sets (`canonical_template`). Save with `save_template()` to
   `dataset/processed/canonical_template.json` (points, ArcFace matrix, FaceNet box).
3. Photo transform M_i = similarity(points_i, template). Aligned photo = warp(square photo, M_i). Save PNG to
   `dataset/processed/aligned/photos/<key>.png`.
4. Sketch: to_square, then warp with ITS PHOTO'S M_i. QC with `edge_overlap(aligned_photo_grey, aligned_sketch)`.
   If the overlap is below the 5th percentile of all pairs AND YuNet finds the sketch face, re-align the sketch with its
   own points and keep whichever gives the higher overlap. Save greyscale PNG to `aligned/sketches/<key>.png`.
5. QC images in `dataset/processed/qc/`: overlay of sketch edges (red) on photo for 16 random pairs and for the 8
   lowest-overlap pairs; histogram of overlap values. Copy the overlay sheet and histogram to `model/reports/data/`.
6. `dataset/processed/pairs.csv`: key, sex, photo_raw, sketch_raw, photo_aligned, sketch_aligned, photo_det_score,
   sketch_det_score, align_method_photo, align_method_sketch, edge_overlap.
7. Splits: stratify by sex, seed 42, 76 / 12 / 100 (scale proportionally if not 188). Write `dataset/splits/splits.json`
   (`{"train": [...], "val": [...], "test": [...]}`) and `splits.md` (counts and sex ratio per split).

## Acceptance

- Every key has an aligned photo and sketch.
- After alignment, the eye-centre scatter of aligned photos is tight (report std in px; expect under 2 px).
- Overlap QC sheet shows strokes on top of facial features for the lowest-overlap pairs; if not, list them.
- Splits are disjoint, sizes 76/12/100, sex ratio within 5 points across splits.
