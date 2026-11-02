from pathlib import Path
from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse
from app.config import settings
from app.deps import get_pool
from app.errors import ApiError
from app.services.media_service import safe_resolve
from app.db.pool import DbPoolManager
from app.db.repo.subjects import get_subject_by_code

router = APIRouter(tags=["media"])


@router.get("/media/gallery/{subject_code}")
def get_gallery_photo(
    subject_code: str,
    pool: DbPoolManager = Depends(get_pool),
):
    with pool.get_connection() as conn:
        subj = get_subject_by_code(conn, subject_code)
        if not subj:
            raise ApiError(404, "not_found", f"Subject '{subject_code}' not found")

    rel_path = subj["photo_path"]
    photo_file = safe_resolve(settings.gallery_root, rel_path)
    if not photo_file.is_file():
        raise ApiError(404, "not_found", f"Photo file for '{subject_code}' does not exist on disk")

    return FileResponse(str(photo_file))

