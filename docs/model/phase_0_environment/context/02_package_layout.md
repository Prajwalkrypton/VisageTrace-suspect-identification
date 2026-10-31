# visagetrace package layout and where every material file goes

All material files are tested reference code. Copy, then only change imports to package-relative ones
(`from visagetrace.train.diffaug import diff_augment_pair` etc.). Keep function names and signatures.

| Material file (docs/model/...) | Repo location | Notes |
|---|---|---|
| phase_2_gan_sketch/material/nets.py | `visagetrace/nets/unet_attn.py` (SelfAttention, GatedConv2d, Down, Up, UNetAttn, init_weights, count_params), `visagetrace/nets/patchgan.py` (PatchDiscriminator), `visagetrace/nets/deocc.py` (DeoccNet) | split by class |
| phase_2_gan_sketch/material/diffaug.py | `visagetrace/train/diffaug.py` | |
| phase_2_gan_sketch/material/losses.py | `visagetrace/losses/core.py` (+ `__init__.py` re-exporting), FaceNetEmbedder -> `visagetrace/recog/facenet.py` | |
| phase_2_gan_sketch/material/metrics.py | `visagetrace/eval/metrics.py` | |
| phase_2_gan_sketch/material/plots.py | `visagetrace/eval/plots.py` | |
| phase_2_gan_sketch/material/train_utils.py | `visagetrace/train/common.py` | |
| phase_2_gan_sketch/material/train_loop_reference.py | `visagetrace/train/loop.py` | |
| phase_2_gan_sketch/material/gan_sketch.yaml | `configs/gan_sketch.yaml` | |
| phase_1_data/material/align.py | `visagetrace/data/align.py` | |
| phase_1_data/material/arcface_onnx.py | `visagetrace/recog/arcface.py` | import ARCFACE_112, similarity from data.align |
| phase_1_data/material/make_cctv.py | `visagetrace/data/cctv_synth.py`; CLI `scripts/11_make_cctv.py` calls its `main()` | |
| phase_1_data/material/gfpgan_wrapper.py | `visagetrace/restore/gfpgan.py` | |
| phase_3_gan_cctv/material/samplers.py | `visagetrace/data/samplers.py` | |
| phase_3_gan_cctv/material/gan_cctv.yaml | `configs/gan_cctv.yaml` | |
| phase_4_fusion_export/material/fusion.py | `visagetrace/nets/fusion.py` | |
| phase_4_fusion_export/material/calibrate.py | `visagetrace/eval/calibrate.py` | |
| phase_0_environment/material/check_env.py | `scripts/00_check_env.py` | |
| phase_0_environment/material/download_pretrained.py | `scripts/01_download_pretrained.py` | |
| phase_0_environment/material/fix_basicsr.py | `scripts/02_fix_basicsr.py` | |

`visagetrace/paths.py` (write it in M0.2): one module with every path, derived from the package location so
scripts work from any working directory:

```python
from pathlib import Path
MODEL = Path(__file__).resolve().parents[1]
REPO = MODEL.parent
DATASET = REPO / "dataset"
RAW, PROCESSED, SPLITS = DATASET / "raw", DATASET / "processed", DATASET / "splits"
CCTV, CCTV_CANON, DEMO = DATASET / "cctv", DATASET / "cctv_canonical", DATASET / "demo"
PRETRAINED = MODEL / "weights" / "pretrained"
RUNS, REPORTS, EXPORT, CONFIGS = MODEL / "runs", MODEL / "reports", MODEL / "export", MODEL / "configs"
YUNET = PRETRAINED / "face_detection_yunet_2023mar.onnx"
GFPGAN = PRETRAINED / "GFPGANv1.4.pth"
ARCFACE = PRETRAINED / "buffalo_l" / "w600k_r50.onnx"
TEMPLATE = PROCESSED / "canonical_template.json"
```

`visagetrace/__init__.py` stays `__version__ = "0.1.0"` only (no torch import; the backend imports
`visagetrace.interface` in mock mode).

Script numbering (create each in the phase that needs it):
`00-04` env + data intake, `10-14` data prep, `20-21` GAN 1.0, `30-31` GAN 2.0, `40-45` fusion/export/demo,
`50-51` buffer, `60-61` final test. Plus `scripts/watch_run.py <run_dir>`: re-renders plots every 60 s so a second
terminal (or VS Code image preview) shows live graphs during training.
