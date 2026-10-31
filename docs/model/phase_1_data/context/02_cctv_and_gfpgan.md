# Synthetic CCTV and GFPGAN cache

## Synthetic CCTV (scripts/11_make_cctv.py -> visagetrace.data.cctv_synth.main)

Tested material (`material/make_cctv.py`): balanced 8-cell design, procedural masks and sunglasses fitted to YuNet
landmarks, pose warp, relighting, degradation chain, exact occlusion masks, pixel-aligned targets, `H_total` per image.
188 people run in about 25 s on 4 CPU cores.

Run on the ALIGNED photos with the project splits:

```bash
python scripts/11_make_cctv.py --photos ../dataset/processed/aligned/photos --out ../dataset/cctv \
       --splits ../dataset/splits/splits.json --models-dir weights/pretrained --preview 8
```

Expected: 76x16 + 12x8 + 100x8 = 2,112 images, `cctv_manifest.csv`, `preview.jpg`, no `failures.csv`.
`scripts/11_make_cctv.py` must call `main()` under `if __name__ == "__main__":` (multiprocessing on Windows spawns
workers that re-import the script).
Write `model/reports/data/cctv_report.md`: count table per split x cell, preview image, occlusion-ratio histogram per
occluder, degradation parameter histograms (face_px, blur, noise, jpeg) from the manifest `params` column.

## GFPGAN cache + canonical unwarp (scripts/12_gfpgan_cache.py)

GFPGAN is frozen, so run it once over all 2,112 CCTV inputs and cache the results.

For each manifest row:
1. `r = Restorer.restore(cctv_input)` (weight 0.5, upscale 1). Save `cctv_canonical/<split>/enhanced/<name>.png`
   (full frame, CCTV geometry, used for the UI stage `cctv_enhanced`).
2. Canonical frame for TRAINING inputs: `Hinv = inv(H_total)`; warp the restored frame with `Hinv` into 256x256.
   For train rows only, add alignment jitter (shift up to ±3 px, rotation ±3°) to imitate detector error. Save to
   `cctv_canonical/<split>/restored/<name>.png`. Warp `occ_mask` with the same matrix (nearest) to
   `cctv_canonical/<split>/mask/<name>.png`. The target is the aligned photo itself
   (`processed/aligned/photos/<key>.png`), because `H_total` already contains the mirror.
3. Canonical frame through the INFERENCE path, for EVERY row (train, val and test): `cctv_to_canonical()` (detected
   landmarks, not `H_total`). Save `cctv_canonical/<split>/restored_infer/<name>.png`, warp the occlusion mask with the
   same 2x3 matrix M (nearest) to `cctv_canonical/<split>/mask_infer/<name>.png`, and record `method`, `det_conf`,
   `gfpgan_face_found` and `M`. Rows with no face found get `detected=false`; they count as misses in every evaluation
   (true rank = gallery size). Val/test rows are used for evaluation, train rows for the GAN 2.0 train probe and the
   fusion training cache (Phase 4), so fusion trains on the same distribution it sees at inference.
   Report the detection rate per cell (train and val; test counts are recorded but not looked at before T0).
4. Write `cctv_canonical/manifest_canonical.csv` (manifest columns + all paths + method + det_conf + detected + M).

Verify first: run on 20 rows (mixed cells), open 4 outputs, check the unwarped face overlays the aligned photo
(eyes within a few pixels). Only then run all rows. Expected GPU time: 10 to 25 minutes.
