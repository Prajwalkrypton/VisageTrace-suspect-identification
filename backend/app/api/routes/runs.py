from typing import List, Optional
from fastapi import APIRouter, Depends, Query
from app.deps import get_pool
from app.errors import ApiError
from app.schemas.contract import Artifact, RunDetail, RunSeries, RunSummary
from app.db.pool import DbPoolManager
from app.db.repo.runs import (
    get_run,
    get_run_artifacts,
    get_run_series,
    run_exists,
    list_runs,
)

router = APIRouter(tags=["runs"])


@router.get("/api/runs", response_model=List[RunSummary])
def get_runs(pool: DbPoolManager = Depends(get_pool)) -> List[RunSummary]:
    with pool.get_connection() as conn:
        return list_runs(conn)


@router.get("/api/runs/{run_id}", response_model=RunDetail)
def get_single_run(
    run_id: str,
    pool: DbPoolManager = Depends(get_pool),
) -> RunDetail:
    with pool.get_connection() as conn:
        run = get_run(conn, run_id)
        if not run:
            raise ApiError(404, "not_found", f"Run {run_id} not found")
        return run


@router.get("/api/runs/{run_id}/series", response_model=RunSeries)
def get_single_run_series(
    run_id: str,
    level: str = Query("epoch", pattern="^(epoch|step)$"),
    metrics: Optional[str] = None,
    pool: DbPoolManager = Depends(get_pool),
) -> RunSeries:
    metrics_list = None
    if metrics:
        metrics_list = [m.strip() for m in metrics.split(",") if m.strip()]

    with pool.get_connection() as conn:
        if not run_exists(conn, run_id):
            raise ApiError(404, "not_found", f"Run {run_id} not found")
        return get_run_series(conn, run_id=run_id, level=level, metrics=metrics_list)


@router.get("/api/runs/{run_id}/artifacts", response_model=List[Artifact])
def get_single_run_artifacts(
    run_id: str,
    pool: DbPoolManager = Depends(get_pool),
) -> List[Artifact]:
    with pool.get_connection() as conn:
        if not run_exists(conn, run_id):
            raise ApiError(404, "not_found", f"Run {run_id} not found")
        return get_run_artifacts(conn, run_id=run_id)

