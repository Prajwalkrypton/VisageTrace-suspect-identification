import pytest
import numpy as np
from app.services.pipeline_service import pipeline_service
from app.errors import ApiError


def test_mock_pipeline_identify_both():
    rng = np.random.default_rng(42)
    sketch = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    cctv = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)

    out = pipeline_service.identify(sketch_bgr=sketch, cctv_bgr=cctv, fusion="auto")
    assert len(out.stages) == 7
    assert out.fused_embedding is not None
    assert out.fused_embedding.shape == (512,)
    # Verify unit norm
    norm = float(np.linalg.norm(out.fused_embedding))
    assert abs(norm - 1.0) < 1e-4
    assert out.sketch.available is True
    assert out.cctv.available is True


def test_mock_pipeline_no_face_detected():
    # Uniform grey image has std < 1.0 -> triggers NoFaceDetected
    blank_grey = np.ones((256, 256, 3), dtype=np.uint8) * 128
    with pytest.raises(ApiError) as exc_info:
        pipeline_service.identify(sketch_bgr=None, cctv_bgr=blank_grey)
    assert exc_info.value.status_code == 422
    assert exc_info.value.code == "no_face_detected"

