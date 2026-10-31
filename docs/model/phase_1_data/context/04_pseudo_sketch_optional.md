# Optional: pretraining set for GAN 1.0 (scripts/14_pseudo_sketch.py)

Only if CelebAMask-HQ (or the 21,700 pairs from the ICDDS paper) is on disk under `dataset/external/`.
If it is not available, skip M1.5 and M2.2; GAN 1.0 fine-tunes from scratch with DiffAugment (still fine).

1. For each CelebA-HQ face: YuNet points -> align to the SAME canonical template -> 256x256 photo.
2. Two pseudo-sketch styles, chosen 50/50 per image, so the network does not memorise one filter:
   - pencil: grey -> invert -> Gaussian blur (sigma 8-15) -> colour dodge (grey / (255 - blurred)) -> gamma 1.3
   - XDoG: difference of Gaussians (sigma 0.6-0.9, k 1.6, p 20) with soft threshold, then light paper noise
3. Save pairs to `dataset/external/celeba_pseudo/{photos,sketches}/` and `pairs.csv`. Up to 21,700 pairs; 10,000 is
   enough if time is short.
4. Contact sheet of 16 pairs next to 4 real CUHK sketches: `model/reports/data/pseudo_sketch_sheet.png`.
   Judge visually that line weight and contrast are in the same range as CUHK. Adjust parameters once if not.

No CelebA identity overlaps CUHK, so there is no leakage.
