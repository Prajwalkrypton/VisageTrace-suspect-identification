"""
GFPGAN v1.4 wrapper + CCTV-to-canonical alignment with a fixed fallback order.

NOT executed in the docs test environment (needs the 350 MB weights and a GPU). Written against the GFPGANer API of
gfpgan 1.3.8 / facexlib 0.3: GFPGANer(model_path, upscale, arch, channel_multiplier, bg_upsampler, device) and
enhance(img, has_aligned, only_center_face, paste_back, weight) -> (cropped_faces, restored_faces, restored_img).
M1.3 verifies it on 20 real images before the full cache run; if an attribute differs in the installed version, open
site-packages/gfpgan/utils.py and facexlib/utils/face_restoration_helper.py and adapt, keeping this module's API.

Target location in repo: model/visagetrace/restore/gfpgan.py
"""

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from align import similarity, warp      # in the repo: from visagetrace.data.align import similarity, warp


@dataclass
class Restored:
    image: np.ndarray                # BGR, same size as the input
    face_found: bool
    landmarks5: Optional[np.ndarray]  # (5,2) in input pixel coords, image-left eye first
    det_score: Optional[float]


def _order5(p):
    p = np.asarray(p, np.float32).reshape(5, 2)
    eyes = sorted([p[0], p[1]], key=lambda q: q[0])
    mouth = sorted([p[3], p[4]], key=lambda q: q[0])
    return np.array([eyes[0], eyes[1], p[2], mouth[0], mouth[1]], np.float32)


class Restorer:
    def __init__(self, model_path, device="cuda", weight=0.5):
        import torch
        from gfpgan import GFPGANer
        self.weight = weight
        self.g = GFPGANer(model_path=str(model_path), upscale=1, arch="clean", channel_multiplier=2,
                          bg_upsampler=None, device=torch.device(device))

    def restore(self, bgr: np.ndarray) -> Restored:
        _, restored_faces, out = self.g.enhance(bgr, has_aligned=False, only_center_face=True,
                                               paste_back=True, weight=self.weight)
        helper = self.g.face_helper
        found = bool(restored_faces) and out is not None
        lm, score = None, None
        if found and getattr(helper, "all_landmarks_5", None):
            lm = _order5(helper.all_landmarks_5[0])
            dets = getattr(helper, "det_faces", None)
            # facexlib 0.3 with only_center_face=True stores det_faces as a flat
            # [x1,y1,x2,y2,score] array (shape (5,)); older/multi-face layouts store a
            # list of such rows. Handle both so the confidence read never indexes a scalar.
            if dets is not None and len(dets):
                det = np.asarray(dets, np.float32)
                row = det if det.ndim == 1 else det[0]
                if row.shape[-1] >= 5:
                    score = float(row[4])
        if out is None:
            out = bgr.copy()
        if out.shape[:2] != bgr.shape[:2]:
            out = cv2.resize(out, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_AREA)
        return Restored(out, found, lm, score)


def clahe(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def cctv_to_canonical(bgr, restorer: Restorer, yunet, template_pts, size=256):
    """Inference path for a real CCTV frame. Returns dict or None when no face can be located.

    Order: (1) GFPGAN's RetinaFace landmarks, (2) YuNet on the restored frame,
           (3) YuNet on CLAHE + 2x upscaled original. Records which one worked.
    """
    dark = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).mean() < 70
    src = clahe(bgr) if dark else bgr
    r = restorer.restore(src)
    pts, conf, method = r.landmarks5, r.det_score, "gfpgan_retinaface"
    if pts is None:
        pts, conf = yunet.points(r.image)
        method = "yunet_restored"
    if pts is None:
        up = cv2.resize(clahe(bgr), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        p2, conf = yunet.points(up)
        if p2 is not None:
            pts, method = p2 / 2.0, "yunet_clahe_x2"
    if pts is None:
        return None
    M = similarity(pts, template_pts)
    return {"enhanced_full": r.image, "canonical": warp(r.image, M, size), "M": M, "method": method,
            "det_conf": float(conf) if conf is not None else 0.5, "gfpgan_face_found": r.face_found}
