from typing import Generator
from app.config import settings, Settings
from app.db.pool import db_manager, DbPoolManager
from app.services.pipeline_service import pipeline_service, PipelineService


def get_settings() -> Settings:
    return settings


def get_pool() -> DbPoolManager:
    return db_manager


def get_pipeline_service() -> PipelineService:
    return pipeline_service


def get_db_conn() -> Generator:
    with db_manager.get_connection() as conn:
        yield conn

