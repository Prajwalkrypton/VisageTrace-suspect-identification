"""
M4.3 tests: RealPipeline matches the MockPipeline contract field-by-field.

Compares the two implementations on two validation people: dataclass types, stage-key
order, embedding shapes and unit-norm, the fusion-method resolution rules, and the
NoFaceDetected("cctv") behaviour on a blank CCTV-only call.

Skipped automatically if the export dir or the GPU weights are absent (so it does not run
in the docs/CI environment). Run from model/ with the project venv:
    .venv/Scripts/python -m pytest tests/test_real_pipeline.py -v
"""

import numpy as np
import pytest

from visagetrace import paths
from visagetrace.interface import (FUSION_METHODS, REGIONS, STAGE_KEYS,
                                   BranchResult, FusionResult, IdentifyOutput,
                                   MockPipeline, NoFaceDetected, StageImage)

_EXPORT = paths.EXPORT
_PAIRS = paths.PROCESSED / "pairs.csv"
_SPLITS = paths.SPLITS / "splits.json"
_CCTV = paths.CCTV

pytestmark = pytest.mark.skipif(
    not (_EXPORT / "manifest.json").exists() or not (_EXPORT / "weights" / "g_sketch_ema.pth").exists()
    or not _PAIRS.exists(),
    reason="model export or dataset absent; run scripts/43_export.py first",
)


def _torch_ok() -> bool:
    try:
        import torch  # noqa: F401
        import gfpgan  # noqa: F401
        return True
    except Exception:
        return False


pytestmark = [pytestmark, pytest.mark.skipif(not _torch_ok(), reason="torch/gfpgan absent")]


# ---------------------------------------------------------------- fixtures

@pytest.fixture(scope="module")
def real_pipe():
    import torch
    from visagetrace.inference import RealPipeline
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return RealPipeline.from_export_dir(export_dir=_EXPORT, device=dev)


@pytest.fixture(scope="module")
def mock_pipe():
    return MockPipeline(delay_ms=0)


@pytest.fixture(scope="module")
def samples():
    """Two validation people: aligned sketch + an easy CCTV input frame each."""
    import csv
    import json
    import cv2

    pairs = {}
    with open(_PAIRS, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            pairs[row["key"]] = row
    val_keys = sorted(json.loads(_SPLITS.read_text())["val"])[:2]

    cctv_manifest = _CCTV / "cctv_manifest.csv"
    cc_rows = {}
    with open(cctv_manifest, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["split"] == "val" and row["cell"] == "1":   # none/clean
                cc_rows.setdefault(row["identity"], row)

    out = []
    for k in val_keys:
        sketch = cv2.imread(str(pairs[k]["sketch_aligned"]))
        cc_path = _CCTV / cc_rows[k]["input"].replace("\\", "/")
        cctv = cv2.imread(str(cc_path))
        out.append({"key": k, "sketch": sketch, "cctv": cctv})
    return out


# ---------------------------------------------------------------- structural equality

def test_info_contract(real_pipe, mock_pipe):
    ri, mi = real_pipe.info(), mock_pipe.info()
    assert set(ri) == set(mi), (ri, mi)
    assert ri["mode"] == "real"
    assert ri["embed_dim"] == mi["embed_dim"] == "512"
    assert ri["model_version"].startswith("vt-")


def test_identify_structure_both(real_pipe, mock_pipe, samples):
    for s in samples:
        r = real_pipe.identify(s["sketch"], s["cctv"], fusion="auto")
        m = mock_pipe.identify(s["sketch"], s["cctv"], fusion="auto")

        assert isinstance(r, IdentifyOutput)
        # same dataclass types on every field
        assert isinstance(r.sketch, BranchResult) and isinstance(r.cctv, BranchResult)
        assert isinstance(r.fusion, FusionResult)
        assert all(isinstance(st, StageImage) for st in r.stages)

        # stage keys: same set as the mock produced, and a subset of STAGE_KEYS in order
        r_keys = [st.key for st in r.stages]
        m_keys = [st.key for st in m.stages]
        assert r_keys == m_keys, (r_keys, m_keys)
        order = [k for k, _ in STAGE_KEYS]
        assert r_keys == [k for k in order if k in set(r_keys)]

        # every stage image is uint8 HxWx3 BGR
        for st in r.stages:
            assert st.image.dtype == np.uint8 and st.image.ndim == 3 and st.image.shape[2] == 3
            assert isinstance(st.ms, float)

        # embeddings: float32 (512,), unit norm
        for br in (r.sketch, r.cctv):
            assert br.available
            assert br.embedding.dtype == np.float32 and br.embedding.shape == (512,)
            assert abs(float(np.linalg.norm(br.embedding)) - 1.0) < 1e-4
            assert 0.0 <= br.quality_score <= 1.0

        # fused embedding unit-norm (gate ships) and resolved method is not "auto"
        assert r.fusion.method in FUSION_METHODS or r.fusion.method == "gate"
        assert r.fusion.method != "auto"
        assert r.fused_embedding is not None
        assert abs(float(np.linalg.norm(r.fused_embedding)) - 1.0) < 1e-4

        assert isinstance(r.timings_ms, dict) and "total" in r.timings_ms
        assert r.model_version.startswith("vt-")


def test_fusion_method_rules(real_pipe, samples):
    s = samples[0]
    # auto with both branches -> the shipped method (gate per fusion.json)
    r_auto = real_pipe.identify(s["sketch"], s["cctv"], fusion="auto")
    assert r_auto.fusion.method == "gate"
    assert r_auto.fusion.gate_hist and len(r_auto.fusion.gate_hist) == 10

    # explicit methods honoured
    r_fixed = real_pipe.identify(s["sketch"], s["cctv"], fusion="fixed", alpha=0.5)
    assert r_fixed.fusion.method == "fixed" and abs(r_fixed.fusion.alpha - 0.5) < 1e-6

    r_q = real_pipe.identify(s["sketch"], s["cctv"], fusion="quality")
    assert r_q.fusion.method == "quality" and r_q.fused_embedding is not None

    # score: fused_embedding is None, score_weights present
    r_score = real_pipe.identify(s["sketch"], s["cctv"], fusion="score")
    assert r_score.fusion.method == "score"
    assert r_score.fused_embedding is None
    assert set(r_score.fusion.score_weights) == {"sketch", "cctv"}

    # sketch-only: auto resolves to sketch_only when cctv absent
    r_sk = real_pipe.identify(s["sketch"], None, fusion="auto")
    assert r_sk.fusion.method == "sketch_only"
    assert not r_sk.cctv.available
    assert abs(float(np.linalg.norm(r_sk.fused_embedding)) - 1.0) < 1e-4


def test_no_face_blank_cctv_only(real_pipe):
    blank = np.full((256, 256, 3), 127, np.uint8)
    with pytest.raises(NoFaceDetected) as ei:
        real_pipe.identify(None, blank, fusion="auto")
    assert ei.value.which == "cctv"


def test_blank_cctv_with_sketch_falls_back(real_pipe, samples):
    """A blank CCTV frame alongside a real sketch -> sketch_only, cctv unavailable."""
    blank = np.full((256, 256, 3), 127, np.uint8)
    r = real_pipe.identify(samples[0]["sketch"], blank, fusion="auto")
    assert not r.cctv.available
    assert r.cctv.quality.get("error") == 1.0
    assert r.fusion.method == "sketch_only"


def test_region_scores_contract(real_pipe, samples):
    import cv2
    s = samples[0]
    import csv
    import json
    pairs = {}
    with open(_PAIRS, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            pairs[row["key"]] = row
    photo = cv2.imread(str(pairs[s["key"]]["photo_aligned"]))
    scores = real_pipe.region_scores(photo, photo)
    assert set(scores) == set(REGIONS)
    for v in scores.values():
        assert isinstance(v, float) and 0.0 <= v <= 1.0
    # identical crops -> near-perfect SSIM
    assert scores["eyes"] > 0.9


def test_embed_gallery_photo_unit_norm(real_pipe, samples):
    import cv2
    import csv
    pairs = {}
    with open(_PAIRS, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            pairs[row["key"]] = row
    photo = cv2.imread(str(pairs[samples[0]["key"]]["photo_aligned"]))
    emb, conf = real_pipe.embed_gallery_photo(photo)
    assert emb.dtype == np.float32 and emb.shape == (512,)
    assert abs(float(np.linalg.norm(emb)) - 1.0) < 1e-4
    assert 0.0 <= conf <= 1.0
