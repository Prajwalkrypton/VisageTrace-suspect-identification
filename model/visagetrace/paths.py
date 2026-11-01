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
