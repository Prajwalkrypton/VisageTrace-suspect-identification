from fastapi import APIRouter, Depends
from app.schemas.contract import HealthResponse
from app.config import settings
from app.deps import get_pool
from app.db.pool import DbPoolManager
from app.db.repo.models import get_active_model, get_gallery_stats

router = APIRouter(tags=["health"])


@router.get("/api/health", response_model=HealthResponse)
def get_health(pool: DbPoolManager = Depends(get_pool)) -> HealthResponse:
    db_ok = pool.is_healthy()
    status = "ok" if db_ok else "degraded"
    db_status = "ok" if db_ok else "down"

    model_version = "unknown"
    threshold = 0.30
    temperature = 0.05
    gallery_size = 0

    if db_ok:
        try:
            with pool.get_connection() as conn:
                m = get_active_model(conn)
                model_version = m["model_version"]
                threshold = m["threshold"]
                temperature = m["temperature"]
                gallery_size = get_gallery_stats(conn, model_version)
        except Exception:
            status = "degraded"
            db_status = "down"

    return HealthResponse(
        status=status,
        model_mode=settings.model_mode,
        model_version=model_version,
        db=db_status,
        gallery_size=gallery_size,
        threshold=threshold,
        temperature=temperature,
    )

