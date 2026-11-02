import io
import numpy as np
from PIL import Image, ImageOps
import cv2
from app.errors import ApiError
from app.config import settings

ALLOWED_FORMATS = {"PNG", "JPEG", "WEBP"}


def decode_image(data: bytes, max_mb: int = settings.max_upload_mb) -> np.ndarray:
    if len(data) > max_mb * 1024 * 1024:
        raise ApiError(413, "file_too_large", f"File size exceeds {max_mb} MB limit")

    try:
        pil_img = Image.open(io.BytesIO(data))
    except Exception as e:
        raise ApiError(415, "unsupported_media_type", "Could not parse image file") from e

    img_format = pil_img.format
    if not img_format or img_format.upper() not in ALLOWED_FORMATS:
        raise ApiError(415, "unsupported_media_type", f"Unsupported format: {img_format}. Allowed: PNG, JPEG, WEBP")

    try:
        pil_img = ImageOps.exif_transpose(pil_img)
    except Exception:
        pass

    pil_img = pil_img.convert("RGB")
    rgb = np.array(pil_img, dtype=np.uint8)

    h, w = rgb.shape[:2]
    if h < 64 or w < 64:
        raise ApiError(400, "invalid_input", f"Image dimensions ({w}x{h}) smaller than minimum 64x64")

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return bgr

