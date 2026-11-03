"""
RealPipeline: the MODEL_MODE=real implementation of visagetrace.interface.Pipeline.

Loaded by the backend through get_pipeline("real") -> RealPipeline.from_export_dir().
torch and every ML dependency are imported HERE (and in the modules this file pulls in),
never from visagetrace/__init__.py or visagetrace/interface.py, so the backend can import
the interface and run MockPipeline with no ML packages installed.

Pipeline stages, dataclasses, stage-key order, NoFaceDetected rules and region boxes follow
docs/model/phase_4_fusion_export/context/02_real_pipeline_export.md exactly.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
import torch

from visagetrace import paths
from visagetrace.data.align import (YuNet, similarity, to_square, warp)
from visagetrace.eval.metrics import ssim as ssim_torch
from visagetrace.interface import (EMBED_DIM, FUSION_METHODS, REGIONS, STAGE_KEYS,
                                   BranchResult, FusionResult, IdentifyOutput,
                                   NoFaceDetected, StageImage)
from visagetrace.nets.deocc import DeoccNet
from visagetrace.nets.fusion import GateFusion
from visagetrace.nets.unet_attn import UNetAttn
from visagetrace.recog.arcface import ArcFaceONNX

_STAGE_LABEL = dict(STAGE_KEYS)
_DEFAULT_SKETCH_CFG = {"nf": 64, "depth": 8, "attn_res": 32, "gated": False}
_DEFAULT_DEOCC_CFG = {"nf": 64, "mask_nf": 32}


def _unit(v: np.ndarray) -> np.ndarray:
    return (v / (np.linalg.norm(v) + 1e-12)).astype(np.float32)


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def _z(x: float, mean: float, std: float) -> float:
    return (x - mean) / (std + 1e-6)


def _edge_density(gray: np.ndarray) -> float:
    return float((cv2.Canny(gray, 60, 160) > 0).mean())


def _log_lap_var(bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(np.log(cv2.Laplacian(gray, cv2.CV_64F).var() + 1e-6))


class RealPipeline:
    """Trained VisageTrace pipeline loaded from a model/export/ directory."""

    def __init__(self, export_dir: Path, device: torch.device,
                 template: dict, yunet: YuNet, restorer, arcface: ArcFaceONNX,
                 g_sketch: UNetAttn, g_deocc: DeoccNet, gate: Optional[GateFusion],
                 fusion_json: dict, quality_stats: dict, calibration: dict,
                 model_version: str):
        self.export_dir = Path(export_dir)
        self.device = device
        self.template = template
        self.template_pts = np.asarray(template["points"], np.float32)
        self.arcface_M = np.asarray(template["arcface_112_matrix"], np.float32)
        self.yunet = yunet
        self.restorer = restorer
        self.arcface = arcface
        self.g_sketch = g_sketch
        self.g_deocc = g_deocc
        self.gate = gate
        self.fusion_json = fusion_json
        self.qstats = quality_stats
        self.calibration = calibration
        self.model_version = model_version
        self._amp = device.type == "cuda"

    # ------------------------------------------------------------------ construction

    @classmethod
    def from_export_dir(cls, export_dir=None, device: str = "cuda") -> "RealPipeline":
        export_dir = Path(export_dir) if export_dir is not None else paths.EXPORT
        dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")

        manifest = json.loads((export_dir / "manifest.json").read_text(encoding="utf-8"))
        model_version = manifest["model_version"]
        template = json.loads(Path(paths.TEMPLATE).read_text(encoding="utf-8"))
        fusion_json = json.loads((export_dir / "fusion.json").read_text(encoding="utf-8"))
        quality_stats = json.loads((export_dir / "quality_stats.json").read_text(encoding="utf-8"))
        calibration = json.loads((export_dir / "calibration.json").read_text(encoding="utf-8"))

        yunet = YuNet(paths.YUNET)
        from visagetrace.restore.gfpgan import Restorer
        restorer = Restorer(paths.GFPGAN, device=str(dev),
                            weight=float(manifest.get("gfpgan_weight", 0.5)))
        arcface = ArcFaceONNX(paths.ARCFACE, arcface_matrix=template["arcface_112_matrix"])

        g_sketch = cls._load_sketch(export_dir / "weights" / "g_sketch_ema.pth", dev)
        g_deocc = cls._load_deocc(export_dir / "weights" / "g_deocc_ema.pth", dev)

        gate = None
        if fusion_json.get("method") == "gate":
            gate = GateFusion().to(dev)
            state = torch.load(export_dir / "weights" / "fusion_gate.pth",
                               map_location=dev, weights_only=False)
            gate.load_state_dict(state)
            gate.eval()

        pipe = cls(export_dir, dev, template, yunet, restorer, arcface, g_sketch, g_deocc,
                   gate, fusion_json, quality_stats, calibration, model_version)
        pipe._warmup(n=2)
        return pipe

    @staticmethod
    def _load_sketch(path: Path, device) -> UNetAttn:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        cfg = {**_DEFAULT_SKETCH_CFG, **ckpt.get("model_cfg", {})}
        g = UNetAttn(1, 3, cfg["nf"], cfg["depth"], cfg["attn_res"], gated=cfg["gated"]).to(device)
        g.load_state_dict(ckpt["G_ema"])
        g.eval()
        return g

    @staticmethod
    def _load_deocc(path: Path, device) -> DeoccNet:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        cfg = {**_DEFAULT_DEOCC_CFG, **ckpt.get("model_cfg", {})}
        g = DeoccNet(nf=cfg["nf"], mask_nf=cfg["mask_nf"]).to(device)
        g.load_state_dict(ckpt["G_ema"])
        g.eval()
        return g

    def _warmup(self, n: int = 2) -> None:
        """Run a couple of full queries so CUDA kernels and GFPGAN are compiled before serving."""
        rng = np.random.default_rng(0)
        sk = rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)
        cc = rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)
        for _ in range(n):
            try:
                self.identify(sk, cc, fusion="auto")
            except NoFaceDetected:
                pass
            except Exception:
                break

    # ------------------------------------------------------------------ info

    def info(self) -> Dict[str, str]:
        return {"model_version": self.model_version, "mode": "real", "embed_dim": str(EMBED_DIM)}

    # ------------------------------------------------------------------ branches

    def _tensor_gray(self, gray: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(gray).float().div(127.5).sub(1.0)[None, None].to(self.device)

    def _tensor_bgr(self, bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return torch.from_numpy(rgb).permute(2, 0, 1).float().div(127.5).sub(1.0)[None].to(self.device)

    def _to_bgr(self, t: torch.Tensor) -> np.ndarray:
        a = ((t.detach().float().clamp(-1, 1) + 1) * 127.5).round().byte()
        a = a[0].permute(1, 2, 0).cpu().numpy()        # HWC RGB
        return np.ascontiguousarray(a[:, :, ::-1])      # -> BGR

    def _sketch_branch(self, sketch_bgr, stages, t0):
        stages.append(StageImage("sketch_input", _STAGE_LABEL["sketch_input"],
                                  sketch_bgr, (time.perf_counter() - t0) * 1000))
        sq, _ = to_square(sketch_bgr, 256)
        pts, det = self.yunet.points(sq)
        if pts is not None:
            aligned = warp(sq, similarity(pts, self.template_pts), 256)
            det_conf = float(det)
        else:
            aligned = sq                                  # CUHK-style fallback: keep the square
            det_conf = 0.5
        gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        stages.append(StageImage("sketch_aligned", _STAGE_LABEL["sketch_aligned"],
                                  cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
                                  (time.perf_counter() - t0) * 1000))

        t = self._tensor_gray(gray)
        with torch.inference_mode(), torch.autocast("cuda", enabled=self._amp):
            gen = self.g_sketch(t).float()
            gen_flip = self.g_sketch(torch.flip(t, dims=[3])).float()
        photo_bgr = self._to_bgr(gen)
        photo_flip_bgr = self._to_bgr(gen_flip)
        stages.append(StageImage("sketch_photo", _STAGE_LABEL["sketch_photo"],
                                  photo_bgr, (time.perf_counter() - t0) * 1000))

        emb, norm = self.arcface.embed_canonical([photo_bgr], flip_tta=True)
        emb_s, _ = self.arcface.embed_canonical([photo_bgr], flip_tta=False)
        emb_f, _ = self.arcface.embed_canonical([photo_flip_bgr], flip_tta=False)
        flip_cos = float((emb_s[0] * emb_f[0]).sum())

        s = self.qstats["sketch"]
        edge = _edge_density(gray)
        q = [
            float(np.clip(det_conf, 0, 1)),
            _sigmoid(_z(float(norm[0]), s["norm_mean"], s["norm_std"])),
            float(1.0 - min(1.0, abs(edge - s["edge_mean"]) / (s["edge_mean"] + 1e-6))),
            float(np.clip(flip_cos, 0, 1)),
        ]
        branch = BranchResult(
            True, _unit(emb[0]),
            {"det_conf": q[0], "emb_norm": float(norm[0]), "edge_density": edge, "blur": q[3]},
            float(np.mean(q)),
        )
        return branch, np.asarray(q, np.float32)

    def _cctv_branch(self, cctv_bgr, stages, t0):
        from visagetrace.restore.gfpgan import cctv_to_canonical
        stages.append(StageImage("cctv_input", _STAGE_LABEL["cctv_input"],
                                  cctv_bgr, (time.perf_counter() - t0) * 1000))
        canon = cctv_to_canonical(cctv_bgr, self.restorer, self.yunet, self.template_pts, 256)
        if canon is None:
            return None, None                             # no locatable face

        stages.append(StageImage("cctv_enhanced", _STAGE_LABEL["cctv_enhanced"],
                                  canon["enhanced_full"], (time.perf_counter() - t0) * 1000))
        canon_bgr = canon["canonical"]
        t = self._tensor_bgr(canon_bgr)
        with torch.inference_mode(), torch.autocast("cuda", enabled=self._amp):
            out, mask_logits = self.g_deocc(t)
            occ_pred = float(torch.sigmoid(mask_logits).mean().item())
            mask_prob = torch.sigmoid(mask_logits)[0, 0].float().cpu().numpy()
        mask_u8 = (mask_prob * 255).round().astype(np.uint8)
        stages.append(StageImage("cctv_occlusion_mask", _STAGE_LABEL["cctv_occlusion_mask"],
                                  cv2.cvtColor(mask_u8, cv2.COLOR_GRAY2BGR),
                                  (time.perf_counter() - t0) * 1000))
        restored_bgr = self._to_bgr(out.float())
        stages.append(StageImage("cctv_restored", _STAGE_LABEL["cctv_restored"],
                                  restored_bgr, (time.perf_counter() - t0) * 1000))

        emb, norm = self.arcface.embed_canonical([restored_bgr], flip_tta=True)
        c = self.qstats["cctv"]
        q = [
            float(np.clip(canon["det_conf"], 0, 1)),
            _sigmoid(_z(float(norm[0]), c["norm_mean"], c["norm_std"])),
            float(np.clip(1.0 - occ_pred, 0, 1)),
            _sigmoid(_z(_log_lap_var(canon_bgr), c["lap_mean"], c["lap_std"])),
        ]
        branch = BranchResult(
            True, _unit(emb[0]),
            {"det_conf": q[0], "emb_norm": float(norm[0]), "occlusion_ratio": occ_pred, "blur": q[3]},
            float(np.mean(q)),
        )
        return branch, np.asarray(q, np.float32)

    # ------------------------------------------------------------------ identify

    def identify(self, sketch_bgr=None, cctv_bgr=None, fusion="auto", alpha=None) -> IdentifyOutput:
        if sketch_bgr is None and cctv_bgr is None:
            raise ValueError("at least one of sketch or cctv is required")
        if fusion not in FUSION_METHODS:
            raise ValueError(f"unknown fusion method {fusion}")

        t_all = time.perf_counter()
        stages = []
        sk = BranchResult(False)
        cc = BranchResult(False)
        q_s = q_c = None
        timings: Dict[str, float] = {}

        if sketch_bgr is not None:
            t0 = time.perf_counter()
            sk, q_s = self._sketch_branch(sketch_bgr, stages, t0)
            timings["sketch_branch"] = (time.perf_counter() - t0) * 1000

        if cctv_bgr is not None:
            t0 = time.perf_counter()
            cc_res, q_c = self._cctv_branch(cctv_bgr, stages, t0)
            if cc_res is None:
                # No face in the CCTV frame.
                if sketch_bgr is None or not sk.available:
                    raise NoFaceDetected("cctv")
                cc = BranchResult(False, quality={"error": 1.0})
                q_c = None
            else:
                cc = cc_res
            timings["cctv_branch"] = (time.perf_counter() - t0) * 1000

        if sketch_bgr is not None and not sk.available:
            # Sketch given but unusable: only an error if nothing else is available.
            if not cc.available:
                raise NoFaceDetected("sketch")

        # ---- fusion
        t_fuse = time.perf_counter()
        fused, fr = self._fuse(sk, cc, q_s, q_c, fusion, alpha)
        timings["fusion"] = (time.perf_counter() - t_fuse) * 1000
        timings["total"] = (time.perf_counter() - t_all) * 1000

        return IdentifyOutput(stages, sk, cc, fr, fused, timings, self.model_version)

    def _fuse(self, sk: BranchResult, cc: BranchResult,
              q_s, q_c, fusion: str, alpha) -> tuple[Optional[np.ndarray], FusionResult]:
        if fusion == "sketch_only" and not sk.available:
            raise ValueError("sketch_only requested without a sketch")
        if fusion == "cctv_only" and not cc.available:
            raise ValueError("cctv_only requested without a cctv image")

        method = fusion
        if fusion == "auto":
            if sk.available and cc.available:
                method = self.fusion_json.get("method", "fixed")
            else:
                method = "sketch_only" if sk.available else "cctv_only"

        if method == "sketch_only" or not cc.available:
            return sk.embedding, FusionResult("sketch_only", 1.0)
        if method == "cctv_only" or not sk.available:
            return cc.embedding, FusionResult("cctv_only", 0.0)

        if method == "fixed":
            a = float(self.fusion_json.get("alpha", 0.5)) if alpha is None else float(alpha)
            return _unit(a * sk.embedding + (1 - a) * cc.embedding), FusionResult("fixed", a)
        if method == "quality":
            w = float(self.fusion_json.get("w", 4.0))
            a = _sigmoid(w * (sk.quality_score - cc.quality_score))
            return _unit(a * sk.embedding + (1 - a) * cc.embedding), FusionResult("quality", a)
        if method == "score":
            ws = float(self.fusion_json.get("w_sketch", 0.5))
            return None, FusionResult("score", None,
                                      score_weights={"sketch": ws, "cctv": round(1 - ws, 6)})
        if method == "gate":
            es = torch.from_numpy(sk.embedding[None]).to(self.device)
            ec = torch.from_numpy(cc.embedding[None]).to(self.device)
            qs = torch.from_numpy(q_s[None]).to(self.device)
            qc = torch.from_numpy(q_c[None]).to(self.device)
            with torch.inference_mode():
                fused_t, g = self.gate(es, ec, qs, qc)
            g_np = g[0].float().cpu().numpy()
            hist = np.histogram(g_np, bins=10, range=(0, 1))[0].astype(int).tolist()
            return _unit(fused_t[0].float().cpu().numpy()), FusionResult("gate", float(g_np.mean()), hist)

        raise ValueError(f"cannot resolve fusion method {method}")

    # ------------------------------------------------------------------ gallery + regions

    def embed_gallery_photo(self, photo_bgr: np.ndarray) -> tuple[np.ndarray, float]:
        if photo_bgr.shape[:2] == (256, 256):
            emb, _ = self.arcface.embed_canonical([photo_bgr], flip_tta=True)
            return _unit(emb[0]), 1.0
        sq, _ = to_square(photo_bgr, 256)
        pts, det = self.yunet.points(sq)
        if pts is None:
            emb, _ = self.arcface.embed_canonical([sq], flip_tta=True)
            return _unit(emb[0]), 1.0
        aligned = warp(sq, similarity(pts, self.template_pts), 256)
        emb, _ = self.arcface.embed_canonical([aligned], flip_tta=True)
        return _unit(emb[0]), float(det)

    def _region_boxes(self) -> Dict[str, tuple]:
        p = self.template_pts
        eye_l, eye_r, nose, mouth_l, mouth_r = p[0], p[1], p[2], p[3], p[4]
        d = float(np.hypot(eye_r[0] - eye_l[0], eye_r[1] - eye_l[1]))
        eye_y = float((eye_l[1] + eye_r[1]) / 2)
        mouth_y = float((mouth_l[1] + mouth_r[1]) / 2)
        return {
            "eyes": (eye_l[0] - 0.35 * d, eye_y - 0.22 * d, eye_r[0] + 0.35 * d, eye_y + 0.22 * d),
            "brows": (eye_l[0] - 0.35 * d, eye_y - 0.55 * d, eye_r[0] + 0.35 * d, eye_y - 0.18 * d),
            "nose": (nose[0] - 0.30 * d, eye_y + 0.10 * d, nose[0] + 0.30 * d, nose[1] + 0.15 * d),
            "mouth": (mouth_l[0] - 0.15 * d, mouth_y - 0.20 * d, mouth_r[0] + 0.15 * d, mouth_y + 0.25 * d),
            "jaw": (eye_l[0] - 0.45 * d, mouth_y + 0.25 * d, eye_r[0] + 0.45 * d, mouth_y + 0.80 * d),
        }

    def region_scores(self, query_face_bgr: np.ndarray,
                      gallery_photo_bgr: np.ndarray) -> Dict[str, float]:
        gq = cv2.cvtColor(query_face_bgr, cv2.COLOR_BGR2GRAY)
        gg = cv2.cvtColor(gallery_photo_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gq.shape[:2]
        out: Dict[str, float] = {}
        for region, (x0, y0, x1, y1) in self._region_boxes().items():
            xi0, yi0 = max(0, int(round(x0))), max(0, int(round(y0)))
            xi1, yi1 = min(w, int(round(x1))), min(h, int(round(y1)))
            if xi1 - xi0 < 4 or yi1 - yi0 < 4:
                out[region] = 0.0
                continue
            cq = cv2.resize(gq[yi0:yi1, xi0:xi1], (48, 48), interpolation=cv2.INTER_AREA)
            cg = cv2.resize(gg[yi0:yi1, xi0:xi1], (48, 48), interpolation=cv2.INTER_AREA)
            tq = torch.from_numpy(cq).float().div(127.5).sub(1.0)[None, None]
            tg = torch.from_numpy(cg).float().div(127.5).sub(1.0)[None, None]
            s = float(ssim_torch(tq, tg).item())
            out[region] = float(np.round((s + 1) / 2, 3))
        return {r: out[r] for r in REGIONS}
