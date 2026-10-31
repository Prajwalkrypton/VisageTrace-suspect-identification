"""
ArcFace embedder on onnxruntime, without the `insightface` pip package (which needs a C++
build on Windows). Loads w600k_r50.onnx from the buffalo_l pack.

Two entry points:
  embed_canonical(list_of_bgr_256)  images already in the canonical frame (fast, fixed warp)
  embed_with_points(bgr, pts5)      any image + its 5 YuNet points (used for raw inputs)

Output: (N, 512) float32, L2-normalised. Also returns the raw norm (a quality signal).

Target location in repo: model/visagetrace/recog/arcface.py
"""

import cv2
import numpy as np

from align import ARCFACE_112, similarity   # in the repo: from visagetrace.data.align import ...


class ArcFaceONNX:
    def __init__(self, onnx_path, arcface_matrix=None, providers=None):
        import onnxruntime as ort
        providers = providers or ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(onnx_path), providers=providers)
        self.input_name = self.sess.get_inputs()[0].name
        self.M = None if arcface_matrix is None else np.asarray(arcface_matrix, np.float32)

    def _run(self, crops_bgr):
        blob = cv2.dnn.blobFromImages(crops_bgr, 1.0 / 127.5, (112, 112),
                                      (127.5, 127.5, 127.5), swapRB=True)
        feats = self.sess.run(None, {self.input_name: blob})[0].astype(np.float32)
        norms = np.linalg.norm(feats, axis=1)
        return feats / norms[:, None].clip(1e-12), norms

    def embed_canonical(self, images_bgr, flip_tta=True):
        assert self.M is not None, "pass arcface_matrix from canonical_template.json"
        crops = [cv2.warpAffine(im, self.M, (112, 112), borderMode=cv2.BORDER_REPLICATE) for im in images_bgr]
        emb, norms = self._run(crops)
        if flip_tta:
            emb2, _ = self._run([c[:, ::-1].copy() for c in crops])
            emb = emb + emb2
            emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        return emb, norms

    def embed_with_points(self, img_bgr, pts5):
        M = similarity(pts5, ARCFACE_112)
        crop = cv2.warpAffine(img_bgr, M, (112, 112), borderMode=cv2.BORDER_REPLICATE)
        emb, norms = self._run([crop])
        return emb[0], float(norms[0])
