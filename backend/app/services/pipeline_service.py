import sys
import threading
from typing import Dict, Optional, Tuple
import numpy as np
from app.config import settings
from app.errors import ApiError

model_path = str(settings.model_package_path)
if model_path not in sys.path:
    sys.path.insert(0, model_path)

try:
    from visagetrace.interface import get_pipeline, NoFaceDetected, IdentifyOutput, STAGE_KEYS, FUSION_METHODS
except Exception as _import_err:
    get_pipeline = None
    NoFaceDetected = ValueError
    IdentifyOutput = None
    STAGE_KEYS = []
    FUSION_METHODS = []


class PipelineService:
    def __init__(self, mode: str = settings.model_mode):
        self.mode = mode
        self._lock = threading.Lock()
        self.pipeline = None
        self.load_error: Optional[str] = None
        self._init_pipeline()

    def _init_pipeline(self):
        if get_pipeline is None:
            self.load_error = "visagetrace.interface could not be imported"
            return
        try:
            self.pipeline = get_pipeline(self.mode)
        except Exception as e:
            self.pipeline = None
            self.load_error = str(e)

    @property
    def is_available(self) -> bool:
        return self.pipeline is not None

    def identify(
        self,
        sketch_bgr: Optional[np.ndarray],
        cctv_bgr: Optional[np.ndarray],
        fusion: str = "auto",
        alpha: Optional[float] = None,
    ) -> IdentifyOutput:
        if not self.is_available:
            raise ApiError(503, "model_unavailable", f"Model pipeline unavailable: {self.load_error}")

        with self._lock:
            try:
                return self.pipeline.identify(
                    sketch_bgr=sketch_bgr,
                    cctv_bgr=cctv_bgr,
                    fusion=fusion,
                    alpha=alpha,
                )
            except NoFaceDetected as e:
                raise ApiError(422, "no_face_detected", str(e))
            except ValueError as e:
                raise ApiError(400, "invalid_input", str(e))
            except Exception as e:
                raise ApiError(500, "internal_error", f"Model execution failed: {e}")

    def embed_gallery_photo(self, photo_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
        if not self.is_available:
            raise ApiError(503, "model_unavailable", f"Model pipeline unavailable: {self.load_error}")
        with self._lock:
            return self.pipeline.embed_gallery_photo(photo_bgr)

    def region_scores(self, query_face_bgr: np.ndarray, gallery_photo_bgr: np.ndarray) -> Dict[str, float]:
        if not self.is_available:
            return {}
        with self._lock:
            try:
                return self.pipeline.region_scores(query_face_bgr, gallery_photo_bgr)
            except Exception:
                return {}


pipeline_service = PipelineService()

