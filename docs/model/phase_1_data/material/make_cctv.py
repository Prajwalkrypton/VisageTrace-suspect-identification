"""
Synthetic CCTV generator for VisageTrace.

For every identity it produces the 8-cell balanced set:
    occlusion {none, mask, glasses, both} x quality {clean, degraded}
Train identities get --variants-train copies of each cell (default 2),
val/test identities get --variants-eval copies (default 1).

For every generated image three files are written:
    input/     the CCTV-style image the model sees
    occ_mask/  binary mask of the pasted occluders (255 = occluded)
    target/    the same face, same mirror and pose, with no occluder,
               no relighting and no degradation (pixel-aligned pix2pix target)

The manifest stores, per image, "H_total": the 3x3 matrix mapping the canonical aligned
photo (input of this script) to the CCTV image (mirror included). Phase 1 uses its inverse
to bring GFPGAN-restored CCTV faces back into the canonical frame.

Run it on dataset/processed/aligned/photos (canonical 256 frame), not on raw photos.

Target location in repo: model/visagetrace/data/cctv_synth.py (+ CLI in model/scripts/)

Usage:
    python tools/make_cctv.py --photos data/raw/photos --out data/cctv --preview 6
"""

import argparse
import csv
import json
import os
import random
import urllib.request
import zlib
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

YUNET_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
             "models/face_detection_yunet/face_detection_yunet_2023mar.onnx")
YUNET_FILE = "face_detection_yunet_2023mar.onnx"

OCCLUSIONS = ["none", "mask", "glasses", "both"]
QUALITIES = ["clean", "degraded"]
CELLS = [(o, q) for o in OCCLUSIONS for q in QUALITIES]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}

_detector = None
_cfg = None


# ----------------------------------------------------------------------------
# setup
# ----------------------------------------------------------------------------

def ensure_yunet(models_dir):
    path = Path(models_dir) / YUNET_FILE
    if not path.exists() or path.stat().st_size < 100_000:
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading YuNet to {path}")
        urllib.request.urlretrieve(YUNET_URL, path)
    return str(path)


def init_worker(cfg):
    global _detector, _cfg
    cv2.setNumThreads(1)
    _cfg = cfg
    _detector = cv2.FaceDetectorYN.create(cfg["yunet"], "", (cfg["size"], cfg["size"]), 0.5)


def make_splits(ids, seed):
    rng = random.Random(seed)
    ids = sorted(ids)
    rng.shuffle(ids)
    n = len(ids)
    if n == 188:
        n_train, n_val = 76, 12
    else:
        n_train = max(1, round(n * 76 / 188))
        n_val = max(1, round(n * 12 / 188))
    return {"train": sorted(ids[:n_train]),
            "val": sorted(ids[n_train:n_train + n_val]),
            "test": sorted(ids[n_train + n_val:])}


def stable_seed(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode()) & 0x7FFFFFFF


# ----------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------

def to_square(img, size):
    h, w = img.shape[:2]
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    img = cv2.copyMakeBorder(img, top, s - h - top, left, s - w - left, cv2.BORDER_REPLICATE)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def detect_points(img):
    """Returns dict with eye_l, eye_r, nose, mouth_l, mouth_r (image-left = l) or None."""
    for thr in (0.6, 0.4, 0.25):
        _detector.setScoreThreshold(thr)
        _, faces = _detector.detect(img)
        if faces is not None and len(faces):
            f = max(faces, key=lambda r: r[2] * r[3])
            p = f[4:14].reshape(5, 2)
            eyes = sorted([p[0], p[1]], key=lambda q: q[0])
            mouth = sorted([p[3], p[4]], key=lambda q: q[0])
            return {"eye_l": eyes[0], "eye_r": eyes[1], "nose": p[2],
                    "mouth_l": mouth[0], "mouth_r": mouth[1], "box": f[:4], "score": float(f[14])}
    return None


class FaceFrame:
    """Local face coordinates: origin at eye midpoint, u to image-right along the
    eye line, v downward, both measured in units of inter-eye distance d."""

    def __init__(self, pts, shape):
        self.e = (pts["eye_l"] + pts["eye_r"]) / 2
        diff = pts["eye_r"] - pts["eye_l"]
        self.d = float(np.linalg.norm(diff))
        self.ex = diff / self.d
        self.ey = np.array([-self.ex[1], self.ex[0]])
        m = (pts["mouth_l"] + pts["mouth_r"]) / 2
        self.v_mouth = float(np.dot(m - self.e, self.ey) / self.d)
        h, w = shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        dx, dy = xx - self.e[0], yy - self.e[1]
        self.u = (dx * self.ex[0] + dy * self.ex[1]) / self.d
        self.v = (dx * self.ey[0] + dy * self.ey[1]) / self.d

    def to_px(self, uv):
        uv = np.asarray(uv, np.float32)
        return self.e + self.d * (uv[:, :1] * self.ex + uv[:, 1:] * self.ey)


def chaikin(pts, iters=2):
    for _ in range(iters):
        nxt = np.roll(pts, -1, axis=0)
        pts = np.stack([0.75 * pts + 0.25 * nxt, 0.25 * pts + 0.75 * nxt], 1).reshape(-1, 2)
    return pts


def pose_homography(size, rng):
    yaw = rng.uniform(-15, 15)
    roll = rng.uniform(-10, 10)
    scale = rng.uniform(0.92, 1.08)
    tx, ty = rng.uniform(-0.06, 0.06) * size, rng.uniform(-0.06, 0.06) * size
    s = float(size)
    shrink = np.tan(np.radians(abs(yaw))) * 0.30 * s / 2
    squeeze = s * (1 - np.cos(np.radians(yaw))) / 2
    src = np.float32([[0, 0], [s, 0], [s, s], [0, s]])
    if yaw >= 0:
        dst = np.float32([[squeeze, 0], [s - squeeze, shrink], [s - squeeze, s - shrink], [squeeze, s]])
    else:
        dst = np.float32([[squeeze, shrink], [s - squeeze, 0], [s - squeeze, s], [squeeze, s - shrink]])
    H_yaw = cv2.getPerspectiveTransform(src, dst)
    A = cv2.getRotationMatrix2D((s / 2, s / 2), roll, scale)
    A[:, 2] += (tx, ty)
    H_aff = np.vstack([A, [0, 0, 1]])
    return H_aff @ H_yaw, {"yaw": round(yaw, 2), "roll": round(roll, 2), "scale": round(scale, 3),
                           "tx": round(tx, 1), "ty": round(ty, 1)}


# ----------------------------------------------------------------------------
# occluders
# ----------------------------------------------------------------------------

def scene_light(img, pts):
    x, y, w, h = [int(v) for v in pts["box"]]
    crop = img[max(y, 0):y + h, max(x, 0):x + w]
    lum = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).mean() if crop.size else 128
    return float(np.clip(lum / 140.0, 0.55, 1.15))


def blend(img, color_layer, alpha):
    a = alpha[..., None]
    return (img.astype(np.float32) * (1 - a) + color_layer * a).clip(0, 255)


MASK_COLORS = {  # BGR
    "surgical_blue": (225, 195, 150), "white": (235, 235, 235), "black": (40, 40, 40),
    "grey": (150, 150, 150), "navy": (90, 45, 30), "beige": (175, 200, 215),
}


def add_face_mask(img, fr, light, rng):
    style = rng.choice(list(MASK_COLORS))
    vm = fr.v_mouth
    half = [(0.0, 0.24), (0.35, 0.31), (0.72, 0.45), (1.00, 0.60), (1.04, 0.95),
            (0.97, vm + 0.15), (0.78, vm + 0.50), (0.44, vm + 0.72), (0.0, vm + 0.80)]
    right = np.array(half, np.float32)
    left = right[::-1].copy()
    left[:, 0] *= -1
    outline = np.vstack([right, left[1:-1]])
    outline = chaikin(outline, 2)
    poly = fr.to_px(outline).astype(np.int32)

    h, w = img.shape[:2]
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [poly], 255)

    for side in (1, -1):  # ear loops
        for a, b in (((1.00, 0.60), (1.30, 0.40)), ((0.97, vm + 0.15), (1.30, 0.55))):
            p = fr.to_px([(side * a[0], a[1]), (side * b[0], b[1])]).astype(np.int32)
            cv2.line(m, tuple(p[0]), tuple(p[1]), 255, max(1, int(fr.d * 0.025)), cv2.LINE_AA)

    base = np.array(MASK_COLORS[style], np.float32) * light
    shade = 1 - 0.20 * np.clip(np.abs(fr.u), 0, 1.2) ** 2 - 0.06 * np.clip(fr.v - 0.3, 0, 2)
    shade = shade * (1 + rng.uniform(-0.04, 0.04))
    layer = base[None, None, :] * shade[..., None]
    layer += np.random.default_rng(rng.randrange(1 << 30)).normal(0, 4, layer.shape)

    if style == "surgical_blue" or (style == "white" and rng.random() < 0.5):
        pleat = np.zeros((h, w), np.float32)
        for vp in (0.62, 0.85, vm + 0.12):
            pts = fr.to_px([(-0.95, vp), (0.0, vp + 0.04), (0.95, vp)]).astype(np.int32)
            cv2.polylines(pleat, [pts], False, 1.0, max(1, int(fr.d * 0.02)), cv2.LINE_AA)
        layer *= (1 - 0.18 * cv2.GaussianBlur(pleat, (0, 0), 1.0))[..., None]

    alpha = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 0.8)
    out = blend(img, layer, alpha)
    return out, (m > 127).astype(np.uint8) * 255, style


def lens_shape(fr, cx, style, rw, rh):
    a = (fr.u - cx) / rw
    b = (fr.v - 0.05) / rh
    if style == "round":
        return a ** 2 + b ** 2
    if style == "wayfarer":
        return np.abs(a) ** 4 + np.abs(b) ** 4
    b = np.where(b > 0, b / 1.25, b)                      # aviator: deeper bottom
    return np.abs(a) ** 2.4 + np.abs(b) ** 2.4


def add_sunglasses(img, fr, light, rng):
    style = rng.choice(["round", "wayfarer", "aviator"])
    rw = {"round": 0.38, "wayfarer": 0.43, "aviator": 0.42}[style] * rng.uniform(0.95, 1.05)
    rh = {"round": 0.34, "wayfarer": 0.27, "aviator": 0.30}[style] * rng.uniform(0.95, 1.05)
    t = 0.045

    lens = np.zeros_like(fr.u, dtype=bool)
    rim = np.zeros_like(fr.u, dtype=bool)
    for cx in (-0.5, 0.5):
        inner = lens_shape(fr, cx, style, rw, rh) <= 1
        outer = lens_shape(fr, cx, style, rw + t, rh + t) <= 1
        lens |= inner
        rim |= outer & ~inner

    v_top = 0.05 - rh * 0.65
    bridge = (np.abs(fr.u) <= 0.5 - rw + 0.02) & (np.abs(fr.v - v_top) <= 0.03)
    arms = (np.abs(fr.u) >= 0.5 + rw) & (np.abs(fr.u) <= 1.15) & (np.abs(fr.v - v_top) <= 0.028)
    frame = rim | bridge | arms

    tint = np.array(rng.choice([(25, 25, 25), (20, 35, 50), (40, 50, 30), (60, 45, 35)]), np.float32)
    frame_col = np.array(rng.choice([(15, 15, 15), (30, 50, 80), (140, 140, 140)]), np.float32)
    opacity = rng.uniform(0.86, 0.97)

    layer = np.zeros(img.shape, np.float32)
    layer[lens] = tint * light
    layer[frame] = frame_col * light
    alpha = np.zeros(fr.u.shape, np.float32)
    alpha[lens] = opacity
    alpha[frame] = 1.0

    phase, width = rng.uniform(0.2, 0.6), rng.uniform(0.04, 0.09)
    band = (fr.u - np.round(fr.u * 2) / 2 + fr.v) % 1.0
    glint = np.clip(1 - np.abs(band - phase) / width, 0, 1) * lens
    layer += (glint * rng.uniform(50, 110) * light)[..., None]

    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.7)
    out = blend(img, layer, alpha)
    occ = ((lens | frame).astype(np.uint8)) * 255
    return out, occ, style


# ----------------------------------------------------------------------------
# photometric and degradation
# ----------------------------------------------------------------------------

def relight(img, rng):
    h, w = img.shape[:2]
    g = rng.uniform(0.8, 1.3)
    c = rng.uniform(-0.08, 0.08)
    a = rng.uniform(0.0, 0.25)
    ang = rng.uniform(0, 2 * np.pi)
    x = img.astype(np.float32) / 255
    x = x ** g
    x[..., 0] *= 1 + c
    x[..., 2] *= 1 - c
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ramp = ((xx / w - 0.5) * np.cos(ang) + (yy / h - 0.5) * np.sin(ang)) * 2 * a
    x *= (1 + ramp)[..., None]
    return (x.clip(0, 1) * 255), {"gamma": round(g, 3), "cast": round(c, 3), "shade": round(a, 3)}


def motion_kernel(length, angle):
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1
    M = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1)
    k = cv2.warpAffine(k, M, (length, length))
    return k / max(k.sum(), 1e-6)


def degrade(img, face_width_px, rng):
    p = {}
    x = img.astype(np.float32)
    h, w = x.shape[:2]

    if rng.random() < 0.5:
        s = rng.uniform(1.0, 3.0)
        x = cv2.GaussianBlur(x, (0, 0), s)
        p["blur"] = f"gauss:{s:.2f}"
    else:
        L, ang = rng.randrange(5, 16, 2), rng.uniform(0, 180)
        x = cv2.filter2D(x, -1, motion_kernel(L, ang))
        p["blur"] = f"motion:{L}:{ang:.0f}"

    target_face = rng.uniform(32, 64)
    f = float(np.clip(target_face / max(face_width_px, 1), 0.08, 1.0))
    lw, lh = max(8, int(w * f)), max(8, int(h * f))
    x = cv2.resize(x, (lw, lh), interpolation=cv2.INTER_AREA)
    p["face_px"] = round(target_face, 1)

    if rng.random() < 0.5:
        gm = rng.uniform(1.6, 2.5)
        x = 255 * (x / 255).clip(0, 1) ** gm
        gray = x.mean(axis=2, keepdims=True)
        x = 0.7 * x + 0.3 * gray
        x += np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(4, 10), x.shape)
        p["lowlight"] = round(gm, 2)

    sigma = rng.uniform(5, 20)
    nrng = np.random.default_rng(rng.randrange(1 << 30))
    if rng.random() < 0.3:
        x += nrng.normal(0, sigma, x.shape[:2])[..., None]
    else:
        x += nrng.normal(0, sigma, x.shape)
    p["noise"] = round(sigma, 1)

    q = rng.randrange(20, 51)
    ok, buf = cv2.imencode(".jpg", x.clip(0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])
    x = cv2.imdecode(buf, cv2.IMREAD_COLOR).astype(np.float32)
    p["jpeg"] = q

    interp = cv2.INTER_NEAREST if rng.random() < 0.3 else cv2.INTER_LINEAR
    x = cv2.resize(x, (w, h), interpolation=interp)
    return x, p


# ----------------------------------------------------------------------------
# per identity
# ----------------------------------------------------------------------------

def process_identity(job):
    ident, src_path, split = job
    cfg = _cfg
    size = cfg["size"]
    photo = cv2.imread(src_path, cv2.IMREAD_COLOR)
    if photo is None:
        return ident, [], "unreadable"
    base = to_square(photo, size)
    mirrored = np.ascontiguousarray(base[:, ::-1]) if cfg["mirror"] else base

    pts = detect_points(mirrored)
    if pts is None:
        return ident, [], "no_face"
    fr = FaceFrame(pts, mirrored.shape)
    light = scene_light(mirrored, pts)

    n_var = cfg["variants_train"] if split == "train" else cfg["variants_eval"]
    out_root = Path(cfg["out"]) / split
    rows = []
    for ci, (occ, qual) in enumerate(CELLS, start=1):
        for k in range(n_var):
            seed = stable_seed(cfg["seed"], ident, ci, k)
            rng = random.Random(seed)
            img = mirrored.astype(np.float32)
            occ_mask = np.zeros(mirrored.shape[:2], np.uint8)
            params = {}

            if occ in ("mask", "both"):
                img, m, params["mask_style"] = add_face_mask(img, fr, light, rng)
                occ_mask |= m
            if occ in ("glasses", "both"):
                img, m, params["glasses_style"] = add_sunglasses(img, fr, light, rng)
                occ_mask |= m

            H, params["pose"] = pose_homography(size, rng)
            mirror_m = np.array([[-1, 0, size - 1], [0, 1, 0], [0, 0, 1]], np.float64) if cfg["mirror"] else np.eye(3)
            params["H_total"] = np.round(H @ mirror_m, 6).tolist()
            warp = dict(dsize=(size, size), borderMode=cv2.BORDER_REFLECT101)
            img = cv2.warpPerspective(img, H, flags=cv2.INTER_LINEAR, **warp)
            target = cv2.warpPerspective(mirrored, H, flags=cv2.INTER_LINEAR, **warp)
            occ_mask = cv2.warpPerspective(occ_mask, H, (size, size), flags=cv2.INTER_NEAREST,
                                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)

            img, params["light"] = relight(img, rng)
            if qual == "degraded":
                face_w = fr.d * 2.2 * params["pose"]["scale"]
                img, params["degrade"] = degrade(img, face_w, rng)

            name = f"{ident}__c{ci}_{occ}_{qual}__v{k}.png"
            paths = {}
            for sub, arr in (("input", img), ("occ_mask", occ_mask), ("target", target)):
                p = out_root / sub / name
                p.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(p), np.asarray(arr).clip(0, 255).astype(np.uint8))
                paths[sub] = str(p.relative_to(cfg["out"]))

            rows.append({
                "identity": ident, "split": split, "cell": ci, "occlusion": occ, "quality": qual,
                "variant": k, "seed": seed, "input": paths["input"], "occ_mask": paths["occ_mask"],
                "target": paths["target"], "source": src_path,
                "occ_ratio": round(float((occ_mask > 0).mean()), 4),
                "params": json.dumps(params, default=float),
            })
    return ident, rows, "ok"


# ----------------------------------------------------------------------------
# preview
# ----------------------------------------------------------------------------

def contact_sheet(out_dir, rows, n_ids, path):
    by_id = {}
    for r in rows:
        if r["variant"] == 0:
            by_id.setdefault(r["identity"], {})[r["cell"]] = r
    ids = sorted(by_id)[:n_ids]
    if not ids:
        return
    t = 160
    pad = 28
    sheet = np.full((pad + len(ids) * t, (len(CELLS) + 1) * t, 3), 255, np.uint8)
    labels = ["target"] + [f"{o}/{q}" for o, q in CELLS]
    for j, lab in enumerate(labels):
        cv2.putText(sheet, lab, (j * t + 4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    for i, ident in enumerate(ids):
        cells = by_id[ident]
        first = cells[min(cells)]
        tiles = [cv2.imread(str(Path(out_dir) / first["target"]))]
        tiles += [cv2.imread(str(Path(out_dir) / cells[c]["input"])) if c in cells else None
                  for c in range(1, len(CELLS) + 1)]
        for j, tile in enumerate(tiles):
            if tile is not None:
                sheet[pad + i * t:pad + (i + 1) * t, j * t:(j + 1) * t] = cv2.resize(tile, (t, t))
    cv2.imwrite(str(path), sheet)


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Generate balanced synthetic CCTV images.")
    ap.add_argument("--photos", required=True, help="folder of ground-truth photos, one per identity")
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default=None, help="splits.json; created next to --out if missing")
    ap.add_argument("--variants-train", type=int, default=2)
    ap.add_argument("--variants-eval", type=int, default=1)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--preview", type=int, default=0, help="identities to put in a contact sheet")
    args = ap.parse_args()

    photos = sorted(p for p in Path(args.photos).rglob("*") if p.suffix.lower() in IMG_EXT)
    if not photos:
        raise SystemExit(f"no images under {args.photos}")
    id_to_path = {}
    for p in photos:
        if p.stem in id_to_path:
            raise SystemExit(f"duplicate identity stem {p.stem}: {p} and {id_to_path[p.stem]}")
        id_to_path[p.stem] = str(p)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    splits_path = Path(args.splits) if args.splits else out / "splits.json"
    if splits_path.exists():
        splits = json.loads(splits_path.read_text())
    else:
        splits = make_splits(list(id_to_path), args.seed)
        splits_path.write_text(json.dumps(splits, indent=2))
        print(f"wrote {splits_path}")

    jobs = [(i, id_to_path[i], s) for s, ids in splits.items() for i in ids if i in id_to_path]
    missing = [i for ids in splits.values() for i in ids if i not in id_to_path]
    if missing:
        print(f"warning: {len(missing)} ids in splits have no photo, e.g. {missing[:3]}")

    cfg = {"yunet": ensure_yunet(args.models_dir), "size": args.size, "seed": args.seed,
           "mirror": not args.no_mirror, "out": str(out),
           "variants_train": args.variants_train, "variants_eval": args.variants_eval}

    rows, failures = [], []
    with Pool(args.workers, initializer=init_worker, initargs=(cfg,)) as pool:
        for n, (ident, r, status) in enumerate(pool.imap_unordered(process_identity, jobs), 1):
            rows.extend(r)
            if status != "ok":
                failures.append((ident, status))
            if n % 20 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} identities, {len(rows)} images")

    rows.sort(key=lambda r: (r["split"], r["identity"], r["cell"], r["variant"]))
    with open(out / "cctv_manifest.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    if failures:
        with open(out / "failures.csv", "w", newline="") as fh:
            csv.writer(fh).writerows([("identity", "reason"), *failures])
        print(f"{len(failures)} identities failed, see failures.csv")

    counts = {}
    for r in rows:
        counts[(r["split"], r["occlusion"], r["quality"])] = counts.get((r["split"], r["occlusion"], r["quality"]), 0) + 1
    print("images per split and cell:")
    for k in sorted(counts):
        print(f"  {k[0]:5s} {k[1]:8s} {k[2]:8s} {counts[k]}")
    print(f"total {len(rows)} images")

    if args.preview:
        contact_sheet(out, rows, args.preview, out / "preview.jpg")
        print(f"wrote {out / 'preview.jpg'}")


if __name__ == "__main__":
    main()
