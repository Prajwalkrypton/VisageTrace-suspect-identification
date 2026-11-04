from contextlib import asynccontextmanager
from pathlib import Path
import logging

import numpy as np
from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import settings
from app.db.pool import db_manager
from app.errors import (
    ApiError,
    api_error_handler,
    validation_error_handler,
    http_exception_handler,
    unhandled_exception_handler,
    db_error_handler,
    DB_UNAVAILABLE_EXCEPTIONS,
)
from app.logging_setup import RequestLoggingMiddleware
from app.services.pipeline_service import pipeline_service
from app.api.routes import (
    health,
    identify,
    queries,
    subjects,
    runs,
    evals,
    demo,
    media,
)


logger = logging.getLogger("visagetrace.backend")


def warm_up() -> None:
    """Pay the one-off costs (first DB connection, first OpenCV/pipeline calls) before the first real request."""
    try:
        if db_manager.is_healthy():
            logger.info("warm-up: database connection ok")
        if pipeline_service.is_available:
            rng = np.random.default_rng(0)
            img = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
            pipeline_service.identify(img, img)
            logger.info("warm-up: pipeline ok")
    except Exception as e:
        logger.warning("warm-up skipped: %s", e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    Path(settings.media_root / "queries").mkdir(parents=True, exist_ok=True)
    Path(settings.runs_root).mkdir(parents=True, exist_ok=True)
    Path(settings.reports_root).mkdir(parents=True, exist_ok=True)
    Path(settings.demo_root).mkdir(parents=True, exist_ok=True)

    db_manager.start()
    await run_in_threadpool(warm_up)
    yield
    # Shutdown
    db_manager.close()


def create_app() -> FastAPI:
    app = FastAPI(
        title="VisageTrace Backend",
        version="0.1.0",
        lifespan=lifespan,
    )

    # 1. Logging and request ID middleware
    app.add_middleware(RequestLoggingMiddleware)

    # 2. CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )

    # 3. Exception handlers
    app.add_exception_handler(ApiError, api_error_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    for exc_type in DB_UNAVAILABLE_EXCEPTIONS:
        app.add_exception_handler(exc_type, db_error_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)

    # 4. Include API routers
    app.include_router(health.router)
    app.include_router(identify.router)
    app.include_router(queries.router)
    app.include_router(subjects.router)
    app.include_router(runs.router)
    app.include_router(evals.router)
    app.include_router(demo.router)
    app.include_router(media.router)

    # 5. Static mounts for media files
    queries_dir = settings.media_root / "queries"
    queries_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/media/queries", StaticFiles(directory=str(queries_dir)), name="media_queries")

    runs_dir = Path(settings.runs_root)
    runs_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/media/runs", StaticFiles(directory=str(runs_dir)), name="media_runs")

    reports_dir = Path(settings.reports_root)
    reports_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/media/reports", StaticFiles(directory=str(reports_dir)), name="media_reports")

    demo_dir = Path(settings.demo_root)
    demo_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/media/demo", StaticFiles(directory=str(demo_dir)), name="media_demo")

    return app


app = create_app()

