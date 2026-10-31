"""
Canonical alignment for VisageTrace.

Every image the networks see lives in ONE canonical 256x256 frame:
  1. Detect 5 landmarks (YuNet) on every raw photo.
  2. canonical template = median of the landmarks after a plain square-pad + resize to 256
     (CUHK photos are already roughly aligned, so this keeps their natural framing).
  3. Warp each photo with the similarity transform that maps its landmarks onto the template.
  4. Warp each sketch with ITS PHOTO'S transform (CUHK sketches were traced from the photo and
     share its geometry). If the edge-overlap QC fails, detect on the sketch instead.
  5. Save canonical_template.json with the template, the ArcFace 112 transform and the
     FaceNet crop box, so every later phase uses identical geometry.

Target location in repo: model/visagetrace/data/align.py
"""

import json
from pathlib import Path

import cv2
import numpy as np

# InsightFace ArcFace 112x112 reference points: eye_l, eye_r, nose, mouth_l, mouth_r
ARCFACE_112 = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)
POINT_ORDER = ["eye_l", "eye_r", "nose", "mouth_l", "mouth_r"]


def to_square(img, size=256):
    h, w = img.shape[:2]
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    img = cv2.copyMakeBorder(img, top, s - h - top, left, s - w - left, cv2.BORDER_REPLICATE)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA), (left, top, size / s)


class YuNet:
    def __init__(self, model_path, size=256):
        self.det = cv2.FaceDetectorYN.create(str(model_path), "", (size, size), 0.5)

    def points(self, img):
        """Returns (5,2) float32 in POINT_ORDER (image-left first) and score, or (None, 0)."""
        h, w = img.shape[:2]
        self.det.setInputSize((w, h))
        for thr in (0.6, 0.4, 0.25):
            self.det.setScoreThreshold(thr)
            _, faces = self.det.detect(img)
            if faces is not None and len(faces):
                f = max(faces, key=lambda r: r[2] * r[3])
                p = f[4:14].reshape(5, 2)
                eyes = sorted([p[0], p[1]], key=lambda q: q[0])
                mouth = sorted([p[3], p[4]], key=lambda q: q[0])
                return np.array([eyes[0], eyes[1], p[2], mouth[0], mouth[1]], np.float32), float(f[14])
        return None, 0.0


def similarity(src_pts, dst_pts):
    M, _ = cv2.estimateAffinePartial2D(np.asarray(src_pts, np.float32), np.asarray(dst_pts, np.float32),
                                       method=cv2.LMEDS)
    return M


def warp(img, M, size=256, border=cv2.BORDER_REPLICATE, interp=cv2.INTER_LINEAR):
    return cv2.warpAffine(img, M, (size, size), flags=interp, borderMode=border)


def transform_points(pts, M):
    pts = np.asarray(pts, np.float32)
    return pts @ M[:, :2].T + M[:, 2]


def canonical_template(all_pts_256):
    return np.median(np.stack(all_pts_256), axis=0).astype(np.float32)


def arcface_matrix(template_256):
    """2x3 matrix from the canonical 256 frame to the ArcFace 112 crop."""
    return similarity(template_256, ARCFACE_112)


def facenet_box(template_256, margin=0.35, size=256):
    """Square face box (x0,y0,x1,y1) around the template, used for the FaceNet identity loss."""
    xs, ys = template_256[:, 0], template_256[:, 1]
    cx, cy = xs.mean(), ys.mean()
    half = max(xs.max() - xs.min(), ys.max() - ys.min()) * (0.5 + margin) + 10
    x0, y0 = int(max(cx - half, 0)), int(max(cy - half * 0.95, 0))
    x1, y1 = int(min(cx + half, size)), int(min(cy + half * 1.05, size))
    return [x0, y0, x1, y1]


def edge_overlap(photo_gray, sketch_gray):
    """QC: IoU of dilated Canny edges. Aligned CUHK pairs typically score far above unaligned."""
    e1 = cv2.dilate(cv2.Canny(photo_gray, 50, 150), np.ones((5, 5), np.uint8)) > 0
    e2 = cv2.dilate(cv2.Canny(sketch_gray, 30, 90), np.ones((5, 5), np.uint8)) > 0
    return float((e1 & e2).sum() / max((e1 | e2).sum(), 1))


def save_template(path, template, size=256):
    data = {
        "size": size,
        "points": template.tolist(),
        "point_order": POINT_ORDER,
        "arcface_112_matrix": arcface_matrix(template).tolist(),
        "facenet_box": facenet_box(template, size=size),
    }
    Path(path).write_text(json.dumps(data, indent=2))
    return data
