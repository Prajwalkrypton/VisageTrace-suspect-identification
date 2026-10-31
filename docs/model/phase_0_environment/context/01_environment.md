# Environment (GPU laptop)

## Target

- Python 3.11 virtual environment at `model/.venv` (3.10 or 3.12 acceptable; not 3.13, several CV packages lag).
- PyTorch with CUDA matching the NVIDIA driver. 6 GB VRAM is enough: GAN 1.0 at batch 4 with AMP uses about 3-4 GB.
- All other packages from `model/requirements-model.txt` in the order given in its header.

## Install sequence (the agent runs these, adapting activation to the OS)

```bash
cd model
nvidia-smi                       # note "CUDA Version: X.Y" = highest CUDA the driver supports
python3.11 -m venv .venv         # Windows: py -3.11 -m venv .venv
. .venv/bin/activate             # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -U pip wheel setuptools

# 1. torch: pick the newest wheel tag from https://download.pytorch.org/whl/ whose CUDA version is <= the driver's.
#    Linux: plain `pip install torch torchvision` from PyPI already ships CUDA.
#    Windows: PyPI torch is CPU-only, the index URL is REQUIRED, e.g.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 2-5. the rest
pip install -r requirements-model.txt
pip install --no-deps facenet-pytorch==2.6.0
pip install --no-build-isolation basicsr==1.4.2
pip install --no-deps gfpgan==1.3.8
pip install -e .                 # the visagetrace package itself

# 6. patches and weights
python scripts/02_fix_basicsr.py
python scripts/01_download_pretrained.py
```

## Known problems and fixes

| Problem | Fix |
|---|---|
| `torch.cuda.is_available()` is False on Windows | CPU wheel installed. `pip uninstall torch torchvision` and reinstall with `--index-url` |
| `No module named 'torchvision.transforms.functional_tensor'` | run `scripts/02_fix_basicsr.py` |
| basicsr build fails with "No module named torch" | use `--no-build-isolation` (torch must be installed first) |
| pip tries to downgrade torch when installing facenet-pytorch | you forgot `--no-deps` |
| gfpgan pulls `tb-nightly` | you forgot `--no-deps` |
| onnxruntime has no CUDAExecutionProvider | `pip uninstall onnxruntime onnxruntime-gpu && pip install onnxruntime-gpu`; ArcFace then still works on CPU if CUDA libs mismatch (slower evals, acceptable) |
| numpy ABI errors from basicsr/facexlib | `pip install "numpy<2"` and reinstall opencv-python |
| GitHub download blocked or slow | re-run `01_download_pretrained.py` (idempotent); download manually into `model/weights/pretrained/` |
| YuNet .onnx is a 100-byte text file | the plain GitHub URL returns an LFS pointer; the script uses media.githubusercontent.com, keep it |

## Pretrained files (model/weights/pretrained/)

| File | Use |
|---|---|
| `face_detection_yunet_2023mar.onnx` | 5-point face detection for alignment and inference |
| `GFPGANv1.4.pth` | CCTV restoration (StyleGAN2 prior) |
| `buffalo_l/w600k_r50.onnx` | ArcFace R50 recognizer (index + evaluation) |
| `detection_Resnet50_Final.pth`, `parsing_parsenet.pth` | facexlib helpers used by GFPGANer |
| facenet vggface2 (torch hub cache) | identity loss during training only |
| VGG16 ImageNet (torch hub cache) | perceptual loss |
| LPIPS alex (torch hub cache) | evaluation |

Licences: InsightFace models non-commercial research only; GFPGAN Apache-2.0; state both in the paper.
