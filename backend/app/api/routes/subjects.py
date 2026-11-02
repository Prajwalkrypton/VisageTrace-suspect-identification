import json
import secrets
from pathlib import Path
from typing import Optional
import cv2
from fastapi import APIRouter, Depends, Query, File, Form, UploadFile
from app.config import settings
from app.deps import get_pipeline_service, get_pool
from app.errors import ApiError
from app.schemas.contract import Page, Subject
from app.services.image_io import decode_image
from app.services.pipeline_service import PipelineService
from app.db.pool import DbPoolManager
from app.db.repo.models import get_active_model
from app.db.repo.subjects import (
    create_subject,
    get_subject,
    insert_gallery_embedding,
    list_subjects,
)

router = APIRouter(tags=["subjects"])


@router.get("/api/subjects", response_model=Page[Subject])
def get_subjects(
    split: Optional[str] = None,
    q: Optional[str] = None,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    pool: DbPoolManager = Depends(get_pool),
) -> Page[Subject]:
    with pool.get_connection() as conn:
        items, total = list_subjects(conn, split=split, q=q, limit=limit, offset=offset)

    subjects = [
        Subject(
            id=it["id"],
            subject_code=it["subject_code"],
            display_name=it["display_name"],
            split=it["split"],
            photo_url=it["photo_url"],
            attributes=it["attributes"],
        )
        for it in items
    ]

    return Page(
        items=subjects,
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/api/subjects/{subject_id}", response_model=Subject)
def get_single_subject(
    subject_id: int,
    pool: DbPoolManager = Depends(get_pool),
) -> Subject:
    with pool.get_connection() as conn:
        s = get_subject(conn, subject_id)
        if not s:
            raise ApiError(404, "not_found", f"Subject {subject_id} not found")

    return Subject(
        id=s["id"],
        subject_code=s["subject_code"],
        display_name=s["display_name"],
        split=s["split"],
        photo_url=s["photo_url"],
        attributes=s["attributes"],
    )


@router.post("/api/subjects", response_model=Subject)
def enroll_subject(
    photo: UploadFile = File(...),
    display_name: str = Form(...),
    attributes: str = Form("{}"),
    pipeline_svc: PipelineService = Depends(get_pipeline_service),
    pool: DbPoolManager = Depends(get_pool),
) -> Subject:
    photo_bytes = photo.file.read()
    if not photo_bytes:
        raise ApiError(400, "invalid_input", "Empty photo uploaded")

    bgr = decode_image(photo_bytes)

    try:
        attrs_dict = json.loads(attributes)
    except ValueError:
        raise ApiError(400, "invalid_input", "attributes must be a JSON object string")
    if not isinstance(attrs_dict, dict):
        raise ApiError(400, "invalid_input", "attributes must be a JSON object string")
    attrs_dict = {str(k): str(v) for k, v in attrs_dict.items()}

    subject_code = f"e-{secrets.token_hex(3)}"
    enrolled_dir = Path(settings.gallery_root) / "enrolled"
    enrolled_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{subject_code}.png"
    photo_file = enrolled_dir / filename
    cv2.imwrite(str(photo_file), bgr)
    rel_path = f"enrolled/{filename}"

    # Embed photo using pipeline
    emb, quality = pipeline_svc.embed_gallery_photo(bgr)

    with pool.get_connection() as conn:
        with conn.transaction():
            active_m = get_active_model(conn)
            model_ver = active_m["model_version"]
            subject_id = create_subject(
                conn=conn,
                subject_code=subject_code,
                display_name=display_name,
                split="enrolled",
                photo_path=rel_path,
                attributes=attrs_dict,
            )
            insert_gallery_embedding(
                conn=conn,
                subject_id=subject_id,
                model_version=model_ver,
                emb=emb,
                quality=quality,
            )

    return Subject(
        id=subject_id,
        subject_code=subject_code,
        display_name=display_name,
        split="enrolled",
        photo_url=f"/media/gallery/{subject_code}",
        attributes=attrs_dict,
    )

