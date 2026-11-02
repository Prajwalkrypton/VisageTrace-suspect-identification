import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from uuid import uuid4
import cv2
from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from app.config import settings
from app.deps import get_pipeline_service, get_pool
from app.errors import ApiError
from app.schemas.contract import (
    Branch,
    Fusion,
    IdentifyResponse,
    Match,
    Stage,
    Subject,
)
from app.services.image_io import decode_image
from app.services.media_service import media_service
from app.services.pipeline_service import PipelineService
from app.services.search_service import topk, topk_score_level
from app.db.pool import DbPoolManager
from app.db.repo.queries import insert_query, insert_query_results

router = APIRouter(tags=["identify"])

FUSION_CHOICES = ("auto", "fixed", "quality", "score", "sketch_only", "cctv_only")


@router.post("/api/identify", response_model=IdentifyResponse)
def identify(
    request: Request,
    sketch: Optional[UploadFile] = File(None),
    cctv: Optional[UploadFile] = File(None),
    fusion: str = Form("auto"),
    alpha: Optional[float] = Form(None),
    top_k: int = Form(settings.top_k_default),
    pipeline_svc: PipelineService = Depends(get_pipeline_service),
    pool: DbPoolManager = Depends(get_pool),
) -> IdentifyResponse:
    if fusion not in FUSION_CHOICES:
        raise ApiError(400, "invalid_input", f"fusion must be one of {', '.join(FUSION_CHOICES)}")
    if alpha is not None and not 0.0 <= alpha <= 1.0:
        raise ApiError(400, "invalid_input", "alpha must be within [0, 1]")
    if not 1 <= top_k <= 10:
        raise ApiError(400, "invalid_input", "top_k must be within 1..10")
    if sketch is None and cctv is None:
        raise ApiError(400, "invalid_input", "At least one of 'sketch' or 'cctv' must be provided")

    sketch_bytes = None
    cctv_bytes = None

    if sketch is not None and sketch.filename:
        sketch_bytes = sketch.file.read()
    if cctv is not None and cctv.filename:
        cctv_bytes = cctv.file.read()

    if (not sketch_bytes) and (not cctv_bytes):
        raise ApiError(400, "invalid_input", "No file data uploaded in sketch or cctv")

    sketch_bgr = decode_image(sketch_bytes) if sketch_bytes else None
    cctv_bgr = decode_image(cctv_bytes) if cctv_bytes else None

    # Step 2: Run pipeline
    out = pipeline_svc.identify(
        sketch_bgr=sketch_bgr,
        cctv_bgr=cctv_bgr,
        fusion=fusion,
        alpha=alpha,
    )

    query_id = uuid4()
    request.state.query_id = str(query_id)
    now_utc = datetime.now(timezone.utc)

    # Step 3: Save stages
    stages = []
    stage_paths = {}
    stage_images_by_key = {}

    for stg in out.stages:
        url = media_service.save_stage(query_id, stg.key, stg.image)
        stages.append(
            Stage(
                key=stg.key,
                label=stg.label,
                image_url=url,
                ms=stg.ms,
            )
        )
        stage_paths[stg.key] = url
        stage_images_by_key[stg.key] = stg.image

    # Step 4: Search gallery in DB
    search_splits = settings.search_splits_list
    t0_search = time.perf_counter()

    with pool.get_connection() as conn:
        with conn.transaction():
            if out.fusion.method == "score":
                w_sketch = 0.5
                if out.fusion.score_weights and "sketch" in out.fusion.score_weights:
                    w_sketch = float(out.fusion.score_weights["sketch"])
                hits, m_info = topk_score_level(
                    conn,
                    e_s=out.sketch.embedding,
                    e_c=out.cctv.embedding,
                    w_sketch=w_sketch,
                    k=top_k,
                    splits=search_splits,
                )
            else:
                hits, m_info = topk(
                    conn,
                    q=out.fused_embedding,
                    k=top_k,
                    splits=search_splits,
                )

            search_ms = (time.perf_counter() - t0_search) * 1000.0

            # Step 5: Region scores
            t0_region = time.perf_counter()
            query_face = stage_images_by_key.get("cctv_restored")
            if query_face is None:
                query_face = stage_images_by_key.get("sketch_photo")

            matches = []
            repo_matches = []

            attrs_by_id = {
                row[0]: (row[1] if isinstance(row[1], dict) else {})
                for row in conn.execute(
                    "SELECT id, attributes FROM subjects WHERE id = ANY(%s)", ([h.subject_id for h in hits],)
                ).fetchall()
            }

            for rank, hit in enumerate(hits, start=1):
                reg_scores = {}
                if query_face is not None and hit.photo_path:
                    photo_file = Path(settings.gallery_root) / hit.photo_path
                    if photo_file.is_file():
                        try:
                            g_photo = cv2.imread(str(photo_file))
                            if g_photo is not None:
                                if g_photo.shape[:2] != (256, 256):
                                    g_photo = cv2.resize(g_photo, (256, 256))
                                reg_scores = pipeline_svc.region_scores(query_face, g_photo)
                        except Exception:
                            reg_scores = {}

                subj = Subject(
                    id=hit.subject_id,
                    subject_code=hit.subject_code,
                    display_name=hit.display_name,
                    split=hit.split,
                    photo_url=f"/media/gallery/{hit.subject_code}",
                    attributes=attrs_by_id.get(hit.subject_id, {}),
                )
                m = Match(
                    rank=rank,
                    subject=subj,
                    cosine=hit.cosine,
                    probability=hit.probability,
                    above_threshold=hit.above_threshold,
                    region_scores=reg_scores,
                )
                matches.append(m)
                repo_matches.append({
                    "subject_id": hit.subject_id,
                    "cosine": hit.cosine,
                    "probability": hit.probability,
                    "above_threshold": hit.above_threshold,
                    "region_scores": reg_scores,
                })

            region_ms = (time.perf_counter() - t0_region) * 1000.0

            timings = dict(out.timings_ms)
            timings["search"] = search_ms
            timings["region_scores"] = region_ms

            branch_info = {
                "sketch_quality": out.sketch.quality,
                "sketch_quality_score": out.sketch.quality_score,
                "cctv_quality": out.cctv.quality,
                "cctv_quality_score": out.cctv.quality_score,
                "gate_hist": out.fusion.gate_hist,
                "score_weights": out.fusion.score_weights,
            }

            # Step 6: Insert into queries and query_results
            insert_query(
                conn=conn,
                query_id=query_id,
                model_version=out.model_version,
                fusion_method=out.fusion.method,
                alpha=out.fusion.alpha,
                has_sketch=out.sketch.available,
                has_cctv=out.cctv.available,
                e_sketch=out.sketch.embedding,
                e_cctv=out.cctv.embedding,
                e_fused=out.fused_embedding,
                stage_paths=stage_paths,
                branch_info=branch_info,
                timings_ms=timings,
                created_at=now_utc,
            )
            insert_query_results(
                conn=conn,
                query_id=query_id,
                round_num=0,
                matches=repo_matches,
            )

    sketch_branch = Branch(
        available=out.sketch.available,
        quality=out.sketch.quality,
        quality_score=out.sketch.quality_score,
    )
    cctv_branch = Branch(
        available=out.cctv.available,
        quality=out.cctv.quality,
        quality_score=out.cctv.quality_score,
    )
    fusion_obj = Fusion(
        method=out.fusion.method,
        alpha=out.fusion.alpha,
        gate_hist=out.fusion.gate_hist,
        score_weights=out.fusion.score_weights,
    )

    return IdentifyResponse(
        query_id=query_id,
        created_at=now_utc,
        model_version=out.model_version,
        stages=stages,
        sketch=sketch_branch,
        cctv=cctv_branch,
        fusion=fusion_obj,
        results=matches,
        threshold=m_info["threshold"],
        timings_ms=timings,
        round=0,
    )

