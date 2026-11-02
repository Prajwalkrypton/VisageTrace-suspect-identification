import io
import pytest
import numpy as np
from PIL import Image
from app.services.image_io import decode_image
from app.errors import ApiError


def test_decode_valid_image():
    img = Image.new("RGB", (100, 100), color=(255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    bgr = decode_image(buf.getvalue())
    assert isinstance(bgr, np.ndarray)
    assert bgr.shape == (100, 100, 3)
    # Red in RGB is (255, 0, 0) -> Blue in BGR is (0, 0, 255)
    assert bgr[0, 0, 2] == 255


def test_decode_too_small():
    img = Image.new("RGB", (32, 32), color=(255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    with pytest.raises(ApiError) as exc_info:
        decode_image(buf.getvalue())
    assert exc_info.value.status_code == 400
    assert exc_info.value.code == "invalid_input"


def test_decode_unsupported_format():
    img = Image.new("RGB", (100, 100))
    buf = io.BytesIO()
    img.save(buf, format="BMP")
    with pytest.raises(ApiError) as exc_info:
        decode_image(buf.getvalue())
    assert exc_info.value.status_code == 415
    assert exc_info.value.code == "unsupported_media_type"


def test_decode_oversized():
    data = b"0" * (2 * 1024 * 1024)
    with pytest.raises(ApiError) as exc_info:
        decode_image(data, max_mb=1)
    assert exc_info.value.status_code == 413
    assert exc_info.value.code == "file_too_large"

