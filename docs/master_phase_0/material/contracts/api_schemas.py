"""
CONTRACT: REST API shapes (Pydantic v2). Base path /api. JSON uses snake_case.

Owner: Monisha (backend). Consumer: Prajwal (frontend, mirrors these in api_types.ts).
Location in repo after Master Phase 0: backend/app/schemas/contract.py
Any change: update api_types.ts in the same commit, add a line to docs/status/DECISIONS.md.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Generic, List, Literal, Optional, TypeVar
from uuid import UUID

from pydantic import BaseModel, Field

FusionMethodIn = Literal["auto", "fixed", "quality", "score", "sketch_only", "cctv_only"]
FusionMethodOut = Literal["gate", "fixed", "quality", "score", "sketch_only", "cctv_only"]
StageKey = Literal["sketch_input", "sketch_aligned", "sketch_photo", "cctv_input", "cctv_enhanced",
                   "cctv_occlusion_mask", "cctv_restored"]
Split = Literal["train", "val", "test", "distractor", "sanity", "enrolled"]
T = TypeVar("T")


class ErrorResponse(BaseModel):
    error: str                     # machine code, e.g. "no_face_detected", "model_unavailable"
    detail: str                    # human readable
    request_id: Optional[str] = None


class Page(BaseModel, Generic[T]):
    items: List[T]
    total: int
    limit: int
    offset: int


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_mode: Literal["mock", "real"]
    model_version: str
    db: Literal["ok", "down"]
    gallery_size: int
    threshold: float
    temperature: float


class Stage(BaseModel):
    key: StageKey
    label: str
    image_url: str                 # e.g. /media/queries/<query_id>/sketch_photo.png
    ms: float


class Branch(BaseModel):
    available: bool
    quality: Dict[str, float] = {}
    quality_score: float = 0.0


class Fusion(BaseModel):
    method: FusionMethodOut
    alpha: Optional[float] = None
    gate_hist: List[int] = []      # 10 bins over [0,1]; only for "gate"
    score_weights: Optional[Dict[str, float]] = None


class Subject(BaseModel):
    id: int
    subject_code: str
    display_name: str
    split: Split
    photo_url: str                 # /media/gallery/<subject_code>
    attributes: Dict[str, str] = {}


class Match(BaseModel):
    rank: int = Field(ge=1)
    subject: Subject
    cosine: float
    probability: float = Field(ge=0, le=1)
    above_threshold: bool
    region_scores: Dict[str, float] = {}     # eyes, brows, nose, mouth, jaw


class IdentifyResponse(BaseModel):
    query_id: UUID
    created_at: datetime
    model_version: str
    stages: List[Stage]                      # in STAGE_KEYS order, only those produced
    sketch: Branch
    cctv: Branch
    fusion: Fusion
    results: List[Match]                     # length top_k (default 3)
    threshold: float
    timings_ms: Dict[str, float]
    round: int = 0


class QueryHistoryItem(BaseModel):
    query_id: UUID
    created_at: datetime
    fusion_method: FusionMethodOut
    has_sketch: bool
    has_cctv: bool
    top1: Optional[Match] = None
    feedback_count: int = 0
    thumbnail_url: Optional[str] = None


class FeedbackRequest(BaseModel):
    subject_id: int
    label: Literal[-1, 0, 1]


class FeedbackResponse(BaseModel):
    query_id: UUID
    round: int
    results: List[Match]


class RunSummary(BaseModel):
    run_id: str
    phase: str
    title: str
    started_at: Optional[datetime] = None
    best_epoch: Optional[int] = None
    best: Dict[str, float] = {}             # e.g. {"val_rank1": 0.82, "val_auc": 0.97}


class RunDetail(RunSummary):
    config: Dict[str, Any] = {}             # full resolved config.yaml of the run (hyperparameters), nested
    summary: Dict[str, Any] = {}            # summary.json: best/final metrics, epochs_run, anomalies, wall time


class SeriesPoint(BaseModel):
    x: float                                # epoch or step
    y: Optional[float]


class RunSeries(BaseModel):
    run_id: str
    level: Literal["epoch", "step"]
    series: Dict[str, List[SeriesPoint]]   # metric name -> points


class Artifact(BaseModel):
    kind: Literal["plot", "sample", "gif", "report", "json"]
    name: str
    url: str                                # /media/runs/<run_id>/<path>


class EvalReport(BaseModel):
    name: str
    created_at: datetime
    payload: Dict                          # see docs/model/shared/metrics_and_plots.md "eval report payload"


class DemoSample(BaseModel):
    id: str
    title: str                              # e.g. "Subject 112, mask + blur"
    sketch_url: Optional[str] = None
    cctv_url: Optional[str] = None
    condition: Optional[str] = None         # e.g. "mask/degraded"
    expected_subject_code: Optional[str] = None
