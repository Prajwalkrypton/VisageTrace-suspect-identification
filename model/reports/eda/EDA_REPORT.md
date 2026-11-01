# EDA Report — CUHK 188-pair subset
Photos: 188 | Sketches: 188 | Female: 54 | Male: 134
YuNet photo detection rate: 100.0%  |  Sketch: 100.0%
ArcFace mean cos(photo, own sketch): 0.3832  |  cos(photo, other sketch): 0.0428  |  cos(photo, other photo): 0.0971
Sketches skipped in fig 10 (YuNet failed): 0

## fig01 counts
![](fig01_counts.png)

Counts table: 188 photos, 188 sketches, female/male breakdown.

## fig02 sizes photo
![](fig02_sizes_photo.png)

Image size and channel distribution — photos. Most are 200×250 px, 3-channel.

## fig02 sizes sketch
![](fig02_sizes_sketch.png)

Image size and channel distribution — sketches. Same distribution as photos.

## fig03 pairs
![](fig03_pairs.png)

Eight random photo/sketch pairs side-by-side after square-resize to 256.

## fig04 intensity
![](fig04_intensity.png)

Per-channel (BGR) intensity histograms for photos and grey histogram for sketches.

## fig05 brightness contrast
![](fig05_brightness_contrast.png)

Brightness vs contrast scatter for photos; illumination is fairly consistent.

## fig06 edge density
![](fig06_edge_density.png)

Canny edge density in sketches; median ~0.07, informing the sketch quality signal.

## fig07 yunet
![](fig07_yunet.png)

YuNet detection rates and score histograms for photos vs sketches.

## fig08 eye scatter
![](fig08_eye_scatter.png)

Eye-centre positions and inter-eye distances (photos only) at 256 px.

## fig09 mean std
![](fig09_mean_std.png)

Mean and std images per modality; framing is consistent, no systematic drift.

## fig10 modality gap
![](fig10_modality_gap.png)

ArcFace cosine: photo×own-sketch vs photo×other-sketch vs photo×other-photo.

## fig11 heatmap
![](fig11_heatmap.png)

Photo-photo ArcFace similarity heatmap; block-diagonal structure visible.

## Findings

- **Modality gap**: mean ArcFace cosine between a photo and its own sketch is 0.383 vs 0.043 for a random sketch — a gap of 0.340 points, much smaller than the within-gallery photo–photo mean (0.097). Raw sketch embeddings are borderline useful, motivating GAN 1.0.
- **YuNet detection**: photos 100.0%, sketches 100.0%. The sketch detection rate directly sets the fraction of training pairs that can use landmark-guided alignment rather than photo-propagated transforms; any sketch where YuNet fails (n=0 here) will use the photo's transform.
- **Image dimensions**: all photos and sketches are 200×250 px, 3-channel colour (including sketches, which contain colour information even though they appear grey). The 5:4 aspect ratio is corrected by square-pad + resize to 256 in alignment.
- **Photo illumination**: the brightness-contrast scatter (fig 5) shows tight clustering, indicating capture conditions are consistent across the dataset. No per-image histogram equalisation is needed before training.
- **Identity separability** (fig 11): the ArcFace photo–photo heatmap shows a clear diagonal with weak off-diagonal values, confirming the 188 identities are well-separated in embedding space and that cosine similarity is a reliable retrieval metric.
- **Implication for Phase 1**: YuNet detects faces reliably in photos; sketch detection is lower. The alignment phase (M1.1) should attempt YuNet on each sketch first and fall back to the photo's similarity transform only if detection fails, using edge-overlap QC to confirm the fallback is safe.
