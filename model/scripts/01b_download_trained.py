"""
Download the two trained generators that are too large for git (GitHub caps files at 100 MB)
from the project's GitHub Release into model/export/weights/. Idempotent: a file whose sha256
already matches is skipped.

    cd model && python scripts/01b_download_trained.py

Everything else in model/export/ (manifest, calibration, fusion gate, gallery embeddings) is in git.
Pretrained third-party weights (YuNet, GFPGAN, ArcFace) come from scripts/01_download_pretrained.py.
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

RELEASE = "https://github.com/pvjambur/VisageTrace_Project/releases/download/weights-vt-2026.11.04-r1"
DST = Path(__file__).resolve().parents[1] / "export" / "weights"

FILES = {
    "g_sketch_ema.pth": "897e05fb7ac09604122cae312d24af0f8cd4f6858d519616090d9a311ef29e9f",
    "g_deocc_ema.pth": "81ae7df14ea6dbfb4cbd925358ac0ecb249fb857c20b0e0293d00bbbe69cc2f5",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    DST.mkdir(parents=True, exist_ok=True)
    failed = []
    for name, digest in FILES.items():
        dst = DST / name
        if dst.exists() and sha256(dst) == digest:
            print(f"skip  {name} (checksum ok)")
            continue
        print(f"get   {name} ...", flush=True)
        tmp = dst.with_suffix(".pth.part")
        try:
            urllib.request.urlretrieve(f"{RELEASE}/{name}", tmp)
        except Exception as e:
            print(f"FAIL  {name}: {e}")
            failed.append(name)
            continue
        if sha256(tmp) != digest:
            print(f"FAIL  {name}: checksum mismatch (partial or corrupted download, re-run the script)")
            tmp.unlink(missing_ok=True)
            failed.append(name)
            continue
        tmp.replace(dst)
        print(f"ok    {name} ({dst.stat().st_size / 1e6:.0f} MB)")
    print("\nRESULT:", "PASS" if not failed else f"FAIL {failed}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
