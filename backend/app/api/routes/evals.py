from fastapi import APIRouter, Depends
from app.deps import get_pool
from app.errors import ApiError
from app.schemas.contract import EvalReport
from app.db.pool import DbPoolManager
from app.db.repo.evals import get_eval_report

router = APIRouter(tags=["eval"])


@router.get("/api/eval/{name}", response_model=EvalReport)
def get_evaluation_report(
    name: str,
    pool: DbPoolManager = Depends(get_pool),
) -> EvalReport:
    with pool.get_connection() as conn:
        report = get_eval_report(conn, name)
        if not report:
            raise ApiError(404, "not_found", f"Evaluation report '{name}' not found")
        return report

