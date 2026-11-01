"""
Download every pretrained file VisageTrace needs into model/weights/pretrained/.
Idempotent: skips files that already exist with a plausible size.

    cd model && python scripts/download_pretrained.py

Writes model/weights/pretrained/MANIFEST.json with size and sha256 of each file.
Target location in repo: model/scripts/download_pretrained.py
"""

import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "weights" / "pretrained"

FILES = [
    # name, url, min_bytes, required
    ("face_detection_yunet_2023mar.onnx",
     "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
     100_000, True),
    ("GFPGANv1.4.pth",
     "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
     300_000_000, True),
    ("buffalo_l.zip",
     "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
     200_000_000, True),
    # facexlib helpers used inside GFPGANer. GFPGANer also auto-downloads them into
    # ./gfpgan/weights on first use; pre-fetching here makes the first run offline-safe.
    ("detection_Resnet50_Final.pth",
     "https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth",
     100_000_000, False),
    ("parsing_parsenet.pth",
     "https://github.com/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth",
     50_000_000, False),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name, url, min_bytes):
    dst = ROOT / name
    if dst.exists() and dst.stat().st_size >= min_bytes:
        print(f"skip  {name} ({dst.stat().st_size / 1e6:.1f} MB)")
        return dst
    print(f"get   {name}")
    tmp = dst.with_suffix(dst.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    if tmp.stat().st_size < min_bytes:
        raise RuntimeError(f"{name}: downloaded {tmp.stat().st_size} bytes, expected >= {min_bytes}")
    tmp.rename(dst)
    return dst


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest, failed = {}, []
    for name, url, min_bytes, required in FILES:
        try:
            p = fetch(name, url, min_bytes)
            manifest[name] = {"url": url, "bytes": p.stat().st_size, "sha256": sha256(p)}
        except Exception as e:
            print(f"{'FAIL' if required else 'WARN'}  {name}: {e}")
            if required:
                failed.append(name)

    z = ROOT / "buffalo_l.zip"
    onnx = ROOT / "buffalo_l" / "w600k_r50.onnx"
    if z.exists() and not onnx.exists():
        with zipfile.ZipFile(z) as zf:
            zf.extractall(ROOT / "buffalo_l")
        found = list((ROOT / "buffalo_l").rglob("w600k_r50.onnx"))
        if found and found[0] != onnx:
            found[0].rename(onnx)
    if onnx.exists():
        manifest["buffalo_l/w600k_r50.onnx"] = {"bytes": onnx.stat().st_size, "sha256": sha256(onnx)}
    else:
        failed.append("buffalo_l/w600k_r50.onnx")

    # Torch-hub style weights: trigger their own download once so later runs are offline.
    try:
        from facenet_pytorch import InceptionResnetV1
        InceptionResnetV1(pretrained="vggface2")
        manifest["facenet_vggface2"] = {"source": "facenet_pytorch auto-download"}
        print("ok    facenet vggface2")
    except Exception as e:
        print(f"FAIL  facenet vggface2: {e}"); failed.append("facenet_vggface2")
    try:
        from torchvision.models import vgg16
        vgg16(weights="IMAGENET1K_V1")
        manifest["vgg16_imagenet"] = {"source": "torchvision auto-download"}
        print("ok    vgg16")
    except Exception as e:
        print(f"FAIL  vgg16: {e}"); failed.append("vgg16")
    try:
        import lpips
        lpips.LPIPS(net="alex", verbose=False)
        manifest["lpips_alex"] = {"source": "lpips + torchvision auto-download"}
        print("ok    lpips alex")
    except Exception as e:
        print(f"WARN  lpips: {e}")

    (ROOT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    print("\nRESULT:", "PASS" if not failed else f"FAIL missing {failed}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
