from pathlib import Path
from typing import Union
from uuid import UUID
import cv2
import numpy as np
from app.config import settings
from app.errors import ApiError


def safe_resolve(base_dir: Union[str, Path], subpath: str) -> Path:
    base = Path(base_dir).resolve()
    target = (base / subpath).resolve()
    try:
        target.relative_to(base)
    except ValueError:
        raise ApiError(404, "not_found", "File path traversal detected")
    return target


class MediaService:
    def __init__(self, media_root: Path = settings.media_root):
        self.media_root = Path(media_root).resolve()
        self.queries_dir = self.media_root / "queries"
        self.queries_dir.mkdir(parents=True, exist_ok=True)

    def save_stage(self, query_id: Union[str, UUID], key: str, bgr: np.ndarray) -> str:
        q_dir = self.queries_dir / str(query_id)
        q_dir.mkdir(parents=True, exist_ok=True)
        file_path = q_dir / f"{key}.png"
        cv2.imwrite(str(file_path), bgr)
        return f"/media/queries/{query_id}/{key}.png"


media_service = MediaService()

