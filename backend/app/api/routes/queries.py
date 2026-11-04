from typing import List
from uuid import UUID
import numpy as np
from fastapi import APIRouter, Depends, Query
from app.config import settings
from app.deps import get_pool
from app.errors import ApiError
from app.schemas.contract import (
    Branch,
    FeedbackRequest,
    FeedbackResponse,
    Fusion,
    IdentifyResponse,
    Match,
    Page,
    QueryHistoryItem,
    Stage,
    Subject,
)
from app.services.pipeline_service import STAGE_KEYS
from app.services.feedback_service import rocchio_rerank
from app.services.search_service import _unit, as_numpy
from app.db.pool import DbPoolManager
from app.db.repo.queries import (
    get_feedback_labels,
    get_latest_round,
    get_query,
    insert_feedback,
    insert_query_results,
    list_query_history,
)

router = APIRouter(tags=["queries"])


@router.get("/api/queries", response_model=Page[QueryHistoryItem])
def get_queries(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    pool: DbPoolManager = Depends(get_pool),
) -> Page[QueryHistoryItem]:
    with pool.get_connection() as conn:
        items, total = list_query_history(conn, limit=limit, offset=offset)

    parsed_items = []
    for it in items:
        top1_match = None
        if it["top1"]:
            t1 = it["top1"]
            top1_match = Match(
                rank=t1["rank"],
                subject=Subject(**t1["subject"]),
                cosine=t1["cosine"],
                probability=t1["probability"],
                above_threshold=t1["above_threshold"],
                region_scores=t1["region_scores"],
            )

        parsed_items.append(
            QueryHistoryItem(
                query_id=it["query_id"],
                created_at=it["created_at"],
                fusion_method=it["fusion_method"],
                has_sketch=it["has_sketch"],
                has_cctv=it["has_cctv"],
                top1=top1_match,
                feedback_count=it["feedback_count"],
                thumbnail_url=it["thumbnail_url"],
            )
        )

    return Page(
        items=parsed_items,
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/api/queries/{query_id}", response_model=IdentifyResponse)
def get_query_detail(
    query_id: UUID,
    pool: DbPoolManager = Depends(get_pool),
) -> IdentifyResponse:
    with pool.get_connection() as conn:
        q = get_query(conn, query_id)
        if not q:
            raise ApiError(404, "not_found", f"Query {query_id} not found")

        active_row = conn.execute(
            "SELECT threshold FROM model_registry WHERE model_version = %s",
            (q["model_version"],),
        ).fetchone()
        threshold = float(active_row[0]) if active_row else 0.30

    stages = [
        Stage(key=k, label=label, image_url=q["stage_paths"][k], ms=0.0)
        for k, label in STAGE_KEYS
        if k in q["stage_paths"]
    ]

    b_info = q["branch_info"]
    sketch_branch = Branch(
        available=q["has_sketch"],
        quality=b_info.get("sketch_quality", {}),
        quality_score=float(b_info.get("sketch_quality_score", 0.0)),
    )
    cctv_branch = Branch(
        available=q["has_cctv"],
        quality=b_info.get("cctv_quality", {}),
        quality_score=float(b_info.get("cctv_quality_score", 0.0)),
    )
    fusion_obj = Fusion(
        method=q["fusion_method"],
        alpha=q["alpha"],
        gate_hist=b_info.get("gate_hist", []),
        score_weights=b_info.get("score_weights"),
    )

    matches = []
    for r in q["results"]:
        matches.append(
            Match(
                rank=r["rank"],
                subject=Subject(**r["subject"]),
                cosine=r["cosine"],
                probability=r["probability"],
                above_threshold=r["above_threshold"],
                region_scores=r["region_scores"],
            )
        )

    return IdentifyResponse(
        query_id=q["query_id"],
        created_at=q["created_at"],
        model_version=q["model_version"],
        stages=stages,
        sketch=sketch_branch,
        cctv=cctv_branch,
        fusion=fusion_obj,
        results=matches,
        threshold=threshold,
        timings_ms=q["timings_ms"],
        round=q["round"],
    )


@router.post("/api/queries/{query_id}/feedback", response_model=FeedbackResponse)
def submit_feedback(
    query_id: UUID,
    feedback_req: FeedbackRequest,
    pool: DbPoolManager = Depends(get_pool),
) -> FeedbackResponse:
    with pool.get_connection() as conn:
        with conn.transaction():
            q = get_query(conn, query_id)
            if not q:
                raise ApiError(404, "not_found", f"Query {query_id} not found")

            if not conn.execute("SELECT 1 FROM subjects WHERE id = %s", (feedback_req.subject_id,)).fetchone():
                raise ApiError(404, "not_found", f"Subject {feedback_req.subject_id} not found")

            # 1. Insert feedback
            insert_feedback(conn, query_id, feedback_req.subject_id, feedback_req.label)

            # 2. Get all labels for this query
            labels = get_feedback_labels(conn, query_id)

            # 3. Determine base vector
            base_q = None
            if q["e_fused"] is not None:
                base_q = as_numpy(q["e_fused"])
            elif q["e_sketch"] is not None and q["e_cctv"] is not None:
                w_s = 0.5
                b_info = q["branch_info"]
                if b_info.get("score_weights") and "sketch" in b_info["score_weights"]:
                    w_s = float(b_info["score_weights"]["sketch"])
                e_s = as_numpy(q["e_sketch"])
                e_c = as_numpy(q["e_cctv"])
                base_q = _unit(w_s * e_s + (1.0 - w_s) * e_c)
            elif q["e_sketch"] is not None:
                base_q = as_numpy(q["e_sketch"])
            elif q["e_cctv"] is not None:
                base_q = as_numpy(q["e_cctv"])

            if base_q is None:
                raise ApiError(500, "internal_error", "No embeddings available to re-rank")

            # 4. Rocchio re-rank
            search_splits = settings.search_splits_list
            hits, _ = rocchio_rerank(
                conn=conn,
                base_q=base_q,
                labels=labels,
                k=settings.top_k_default,
                splits=search_splits,
            )

            # 5. Insert new round results
            next_round = get_latest_round(conn, query_id) + 1
            matches = []
            repo_matches = []

            for rank, hit in enumerate(hits, start=1):
                subj = Subject(
                    id=hit.subject_id,
                    subject_code=hit.subject_code,
                    display_name=hit.display_name,
                    split=hit.split,
                    photo_url=f"/media/gallery/{hit.subject_code}",
                    attributes={},
                )
                m = Match(
                    rank=rank,
                    subject=subj,
                    cosine=hit.cosine,
                    probability=hit.probability,
                    above_threshold=hit.above_threshold,
                    region_scores={},
                )
                matches.append(m)
                repo_matches.append({
                    "subject_id": hit.subject_id,
                    "cosine": hit.cosine,
                    "probability": hit.probability,
                    "above_threshold": hit.above_threshold,
                    "region_scores": {},
                })

            insert_query_results(conn, query_id, next_round, repo_matches)

    return FeedbackResponse(
        query_id=query_id,
        round=next_round,
        results=matches,
    )

