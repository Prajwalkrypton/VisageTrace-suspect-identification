# Dataset intake and EDA

## Intake (scripts/03_dataset_intake.py)

Input: whatever Pranav dropped into `dataset/` (expected `dataset/photos/` and `dataset/sketches/`, but detect it:
any folder whose name contains "sketch" holds sketches; photos are either in the other image folder or loose image
files directly in `dataset/`; ignore anything already under `dataset/raw/`, `processed/`, `cctv*/`, `splits/`).

1. Inventory every image: original path, size in bytes, width, height, channels, sha256.
2. Derive the identity key from each filename. CUHK names look like `f-005-01.jpg` (photo) and `F2-005-01-sz1.jpg`
   or `f-005-01-sz1.jpg` (sketch), possibly with `m` for male. Use the regex
   `(?i)([fm])\d?-(\d{3})-(\d{2})` and build the key `f-005-01` (lower case). Print 5 example
   (photo name, sketch name, key) triples and STOP to show them if any of these hold: fewer than 188 photo keys,
   fewer than 188 sketch keys, any key without a partner, duplicate keys. Do not guess pairings by sort order.
3. Move (not copy) photos to `dataset/raw/photos/<key><ext>` and sketches to `dataset/raw/sketches/<key><ext>`.
   Write `dataset/raw/inventory.csv` with original path, new path, key, kind, width, height, channels, bytes, sha256.
4. Make `dataset/raw/` read-only for the rest of the project (rule 2 in CLAUDE.md).

## EDA (scripts/04_eda.py) -> model/reports/eda/

Every figure is a PNG; `EDA_REPORT.md` embeds them with one sentence of interpretation each, plus `eda_summary.json`.

| # | Figure / table | Why it matters |
|---|---|---|
| 1 | counts table: photos, sketches, pairs, female/male | confirms 188 pairs and the split stratification |
| 2 | image size and channel histograms per kind | decides resize/pad policy |
| 3 | 4x4 grid of random pairs (photo next to sketch) | visual sanity |
| 4 | per-channel intensity histograms (photos), grey histogram (sketches) | lighting and contrast range |
| 5 | brightness vs contrast scatter (photos) | how uniform the capture conditions are |
| 6 | sketch edge density histogram (Canny) | basis for the sketch quality signal |
| 7 | YuNet detection rate and score histogram, photos vs sketches | alignment strategy for sketches |
| 8 | eye-centre scatter and inter-eye distance histogram after square-resize to 256 | how aligned the raw data already is |
| 9 | mean and std images (photos, sketches) after square-resize | framing consistency |
| 10 | ArcFace modality gap: cosine histograms of (photo, own sketch), (photo, other sketch), (photo, other photo) | shows why GAN 1.0 is needed: raw sketches embed poorly |
| 11 | 188x188 photo-photo ArcFace similarity heatmap, sorted by split later | identity separability of the gallery |

Figure 10 needs ArcFace on raw images: use `embed_with_points` with YuNet points; skip sketches where YuNet fails and
report how many were skipped.
