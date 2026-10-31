"""
CONTRACT: the only way the backend talks to the model.

Owner: Pranav (model). Consumer: Monisha (backend).
Location in repo after Master Phase 0: model/visagetrace/interface.py

Rules
- The backend imports ONLY `get_pipeline(mode)` and the dataclasses below.
- MODEL_MODE=mock  -> MockPipeline (works with no GPU, no weights, no dataset). Used until Integration.
- MODEL_MODE=real  -> visagetrace.inference.RealPipeline, written in Model Phase 4, same signatures.
- Images in and out are numpy uint8 BGR (OpenCV convention), HxWx3.
- Embeddings are float32, shape (512,), L2-normalised.
- Search is NOT done here. The backend sends `fused_embedding` to the database function
  search_gallery(...). The pipeline only produces the query and the stage images.
- Changing anything in this file needs Pranav's approval and an entry in docs/status/DECISIONS.md.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol

import numpy as np

EMBED_DIM = 512
MODEL_VERSION_MOCK = "mock-0.1"

# Fixed stage keys, in display order. The frontend animates through them in this order.
STAGE_KEYS = [
    ("sketch_input", "Sketch (input)"),
    ("sketch_aligned", "Sketch (aligned)"),
    ("sketch_photo", "Synthesized photo (GAN 1.0)"),
    ("cctv_input", "CCTV (input)"),
    ("cctv_enhanced", "Enhanced (GFPGAN)"),
    ("cctv_occlusion_mask", "Predicted occlusion"),
    ("cctv_restored", "Restored face (GAN 2.0)"),
]
FUSION_METHODS = ["auto", "fixed", "quality", "score", "sketch_only", "cctv_only"]
REGIONS = ["eyes", "brows", "nose", "mouth", "jaw"]


class NoFaceDetected(ValueError):
    """Raised by identify() when a provided image contains no locatable face.
    `which` is "sketch" or "cctv". The backend maps it to HTTP 422 error "no_face_detected"."""

    def __init__(self, which: str):
        super().__init__(f"no face detected in the {which} image")
        self.which = which


@dataclass
class StageImage:
    key: str
    label: str
    image: np.ndarray            # uint8 BGR
    ms: float                    # time spent producing this stage


@dataclass
class BranchResult:
    available: bool
    embedding: Optional[np.ndarray] = None        # (512,) float32 normalised
    quality: Dict[str, float] = field(default_factory=dict)   # det_conf, emb_norm, occlusion_ratio | edge_density, blur
    quality_score: float = 0.0                    # scalar in [0,1]


@dataclass
class FusionResult:
    method: str                                   # one of FUSION_METHODS (resolved, never "auto")
    alpha: Optional[float]                        # weight on sketch for fixed/quality, mean gate for "gate"
    gate_hist: List[int] = field(default_factory=list)   # 10-bin histogram of the 512 gate values (gate only)
    score_weights: Optional[Dict[str, float]] = None     # only for method == "score"


@dataclass
class IdentifyOutput:
    stages: List[StageImage]
    sketch: BranchResult
    cctv: BranchResult
    fusion: FusionResult
    fused_embedding: Optional[np.ndarray]          # None only for method == "score"
    timings_ms: Dict[str, float]
    model_version: str


class Pipeline(Protocol):
    def info(self) -> Dict[str, str]: ...
    def identify(self, sketch_bgr: Optional[np.ndarray], cctv_bgr: Optional[np.ndarray],
                 fusion: str = "auto", alpha: Optional[float] = None) -> IdentifyOutput: ...
    def embed_gallery_photo(self, photo_bgr: np.ndarray) -> tuple[np.ndarray, float]: ...
    def region_scores(self, query_face_bgr: np.ndarray, gallery_photo_bgr: np.ndarray) -> Dict[str, float]: ...


# --------------------------------------------------------------------------- mock

def _seeded(data: bytes, salt: str) -> np.random.Generator:
    h = hashlib.sha256(salt.encode() + data).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def _unit(v):
    return (v / (np.linalg.norm(v) + 1e-12)).astype(np.float32)


class MockPipeline:
    """Deterministic stand-in. Same input bytes -> same outputs. No ML dependencies.

    Stage images are simple OpenCV transforms so the UI has real pictures to animate.
    """

    def __init__(self, delay_ms: int = 120):
        self.delay = delay_ms / 1000.0

    def info(self):
        return {"model_version": MODEL_VERSION_MOCK, "mode": "mock", "embed_dim": str(EMBED_DIM)}

    def _stage(self, key, img, t0):
        import cv2  # noqa: F401
        label = dict(STAGE_KEYS)[key]
        time.sleep(self.delay)
        return StageImage(key, label, img, (time.perf_counter() - t0) * 1000)

    def identify(self, sketch_bgr=None, cctv_bgr=None, fusion="auto", alpha=None):
        import cv2
        if sketch_bgr is None and cctv_bgr is None:
            raise ValueError("at least one of sketch or cctv is required")
        if fusion not in FUSION_METHODS:
            raise ValueError(f"unknown fusion method {fusion}")
        # Test hook: a (near) uniform image has no face, like a blank frame. Lets the backend test its 422 path.
        for which, img in (("sketch", sketch_bgr), ("cctv", cctv_bgr)):
            if img is not None and float(np.asarray(img).std()) < 1.0:
                raise NoFaceDetected(which)
        t_all = time.perf_counter()
        stages, timings = [], {}
        sk = BranchResult(False); cc = BranchResult(False)

        if sketch_bgr is not None:
            t0 = time.perf_counter()
            s = cv2.resize(sketch_bgr, (256, 256))
            stages.append(self._stage("sketch_input", sketch_bgr, t0))
            stages.append(self._stage("sketch_aligned", s, t0))
            photo = cv2.applyColorMap(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY), cv2.COLORMAP_PINK)
            stages.append(self._stage("sketch_photo", photo, t0))
            rng = _seeded(s.tobytes(), "sketch")
            sk = BranchResult(True, _unit(rng.normal(size=EMBED_DIM)),
                              {"det_conf": 0.95, "emb_norm": 21.0, "edge_density": 0.12, "blur": 0.8},
                              float(rng.uniform(0.6, 0.9)))
            timings["sketch_branch"] = (time.perf_counter() - t0) * 1000

        if cctv_bgr is not None:
            t0 = time.perf_counter()
            c = cv2.resize(cctv_bgr, (256, 256))
            stages.append(self._stage("cctv_input", cctv_bgr, t0))
            enh = cv2.detailEnhance(c, sigma_s=10, sigma_r=0.15)
            stages.append(self._stage("cctv_enhanced", enh, t0))
            mask = np.zeros((256, 256), np.uint8)
            cv2.ellipse(mask, (128, 170), (70, 45), 0, 0, 360, 255, -1)
            stages.append(self._stage("cctv_occlusion_mask", cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), t0))
            restored = cv2.inpaint(enh, mask, 5, cv2.INPAINT_TELEA)
            stages.append(self._stage("cctv_restored", restored, t0))
            rng = _seeded(c.tobytes(), "cctv")
            cc = BranchResult(True, _unit(rng.normal(size=EMBED_DIM)),
                              {"det_conf": 0.8, "emb_norm": 17.5, "occlusion_ratio": 0.22, "blur": 0.4},
                              float(rng.uniform(0.3, 0.8)))
            timings["cctv_branch"] = (time.perf_counter() - t0) * 1000

        if fusion == "sketch_only" and not sk.available:
            raise ValueError("sketch_only requested without a sketch")
        if fusion == "cctv_only" and not cc.available:
            raise ValueError("cctv_only requested without a cctv image")

        method = fusion
        if fusion == "auto":
            method = "gate" if (sk.available and cc.available) else ("sketch_only" if sk.available else "cctv_only")
        if method in ("sketch_only",) or not cc.available:
            fused, fr = sk.embedding, FusionResult("sketch_only", 1.0)
        elif method in ("cctv_only",) or not sk.available:
            fused, fr = cc.embedding, FusionResult("cctv_only", 0.0)
        elif method == "fixed":
            a = 0.5 if alpha is None else float(alpha)
            fused, fr = _unit(a * sk.embedding + (1 - a) * cc.embedding), FusionResult("fixed", a)
        elif method == "quality":
            a = float(1 / (1 + np.exp(-4 * (sk.quality_score - cc.quality_score))))
            fused, fr = _unit(a * sk.embedding + (1 - a) * cc.embedding), FusionResult("quality", a)
        elif method == "score":
            fused, fr = None, FusionResult("score", None, score_weights={"sketch": 0.5, "cctv": 0.5})
        else:
            rng = _seeded(sk.embedding.tobytes() + cc.embedding.tobytes(), "gate")
            g = rng.beta(4, 3, size=EMBED_DIM).astype(np.float32)
            fused = _unit(g * sk.embedding + (1 - g) * cc.embedding)
            fr = FusionResult("gate", float(g.mean()), np.histogram(g, bins=10, range=(0, 1))[0].tolist())

        timings["total"] = (time.perf_counter() - t_all) * 1000
        return IdentifyOutput(stages, sk, cc, fr, fused, timings, MODEL_VERSION_MOCK)

    def embed_gallery_photo(self, photo_bgr):
        import cv2
        p = cv2.resize(photo_bgr, (256, 256))
        return _unit(_seeded(p.tobytes(), "gallery").normal(size=EMBED_DIM)), 0.9

    def region_scores(self, query_face_bgr, gallery_photo_bgr):
        rng = _seeded(query_face_bgr.tobytes()[:4096] + gallery_photo_bgr.tobytes()[:4096], "regions")
        return {r: float(np.round(rng.uniform(0.35, 0.95), 3)) for r in REGIONS}


def get_pipeline(mode: str = "mock") -> Pipeline:
    if mode == "mock":
        return MockPipeline()
    if mode == "real":
        from visagetrace.inference import RealPipeline   # created in Model Phase 4
        return RealPipeline.from_export_dir()
    raise ValueError(f"MODEL_MODE must be mock or real, got {mode}")
