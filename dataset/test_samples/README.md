# Test samples for the Investigate page

Ready-to-upload image pairs for trying VisageTrace by hand. Each subfolder is one **person**
(a validation identity that exists in the 188-face gallery, so a correct match is expected).

```
test_samples/
  f-031-01/
    sketch.png                 <- forensic sketch (upload into the SKETCH dropzone)
    cctv_c1_none_clean.png      <- CCTV frame, no occlusion, clean
    cctv_c2_none_degraded.png   <- degraded (blur/dark/noise)
    cctv_c3_mask_clean.png      <- face mask
    cctv_c4_mask_degraded.png
    cctv_c5_glasses_clean.png   <- sunglasses
    cctv_c6_glasses_degraded.png
    cctv_c7_both_clean.png      <- mask + glasses
    cctv_c8_both_degraded.png   <- hardest: mask + glasses + degraded
  f-040-01/ ...
  (12 people total)
```

## How to use

1. Open the app (Investigate page).
2. Pick **one person's folder**. Drag `sketch.png` into the **Sketch** dropzone and any one
   `cctv_*.png` from the **same folder** into the **CCTV** dropzone.
3. Leave fusion on **Auto** and click **Run**. The top match should be that person
   (e.g. `f-031-01`), with the gallery photo shown on the match card.

Tips:
- You can upload only a sketch, only a CCTV frame, or both — fusion adapts.
- Compare an easy frame (`c1_none_clean`) against the hardest (`c8_both_degraded`) for the
  same person to see the pipeline work under occlusion and degradation.

Source: validation-split identities. Sketches from `dataset/processed/aligned/sketches/`,
CCTV frames from `dataset/cctv/val/input/`. These are copies for interactive demos only; no
metrics are computed from this folder.
