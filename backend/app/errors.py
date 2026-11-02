import logging
from typing import Optional

import psycopg
import psycopg_pool
from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.schemas.contract import ErrorResponse

logger = logging.getLogger("visagetrace.backend")


class ApiError(Exception):
    def __init__(self, status_code: int, code: str, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.code = code
        self.detail = detail


def error_response(request: Request, status_code: int, code: str, detail: str) -> JSONResponse:
    request_id: Optional[str] = getattr(request.state, "request_id", None)
    body = ErrorResponse(error=code, detail=detail, request_id=request_id)
    headers = {"X-Request-ID": request_id} if request_id else {}
    return JSONResponse(status_code=status_code, content=body.model_dump(), headers=headers)


async def api_error_handler(request: Request, exc: ApiError) -> JSONResponse:
    return error_response(request, exc.status_code, exc.code, exc.detail)


async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    detail = "; ".join(f"{'.'.join(str(loc) for loc in err['loc'])}: {err['msg']}" for err in exc.errors())
    return error_response(request, 422, "invalid_input", detail)


async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
    return error_response(request, exc.status_code, code, str(exc.detail))


async def db_error_handler(request: Request, exc: Exception) -> JSONResponse:
    # Connection-level failures only; constraint violations etc. stay 500 because they are bugs, not outages.
    logger.warning("request_id=%s db_unavailable %s", getattr(request.state, "request_id", None), type(exc).__name__)
    return error_response(request, 503, "db_unavailable", "Database is unreachable")


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("request_id=%s unhandled error", getattr(request.state, "request_id", None), exc_info=exc)
    return error_response(request, 500, "internal_error", "Internal server error")


DB_UNAVAILABLE_EXCEPTIONS = (psycopg.OperationalError, psycopg_pool.PoolTimeout, psycopg_pool.PoolClosed)
