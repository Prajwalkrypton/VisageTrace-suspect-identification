from pathlib import Path
from typing import List, Optional
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent
ENV_FILE = REPO_ROOT / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE) if ENV_FILE.exists() else None,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database
    postgres_user: str = "visage"
    postgres_password: str = "visage"
    postgres_db: str = "visagetrace"
    postgres_port: int = 5433
    database_url: str = "postgresql://visage:visage@localhost:5433/visagetrace"

    # Backend / Model
    model_mode: str = "mock"
    model_package_path: Path = Field(default_factory=lambda: (BACKEND_DIR / "../model").resolve())
    model_export_dir: Path = Field(default_factory=lambda: (BACKEND_DIR / "../model/export").resolve())
    media_root: Path = Field(default_factory=lambda: (BACKEND_DIR / "media").resolve())
    gallery_root: Path = Field(default_factory=lambda: (BACKEND_DIR / "../database/seed/placeholder_photos").resolve())
    runs_root: Path = Field(default_factory=lambda: (BACKEND_DIR / "../model/runs").resolve())
    reports_root: Path = Field(default_factory=lambda: (BACKEND_DIR / "../model/reports").resolve())
    demo_root: Path = Field(default_factory=lambda: (BACKEND_DIR / "media/demo_mock").resolve())

    cors_origins: str = "http://localhost:5173"
    max_upload_mb: int = 10
    top_k_default: int = 3
    search_splits: Optional[str] = None

    @field_validator(
        "model_package_path",
        "model_export_dir",
        "media_root",
        "gallery_root",
        "runs_root",
        "reports_root",
        "demo_root",
        mode="before",
    )
    @classmethod
    def resolve_relative_to_backend(cls, v):
        if v is None:
            return v
        p = Path(v)
        if not p.is_absolute():
            return (BACKEND_DIR / p).resolve()
        return p.resolve()

    @property
    def cors_origins_list(self) -> List[str]:
        if not self.cors_origins:
            return ["*"]
        return [orig.strip() for orig in self.cors_origins.split(",") if orig.strip()]

    @property
    def search_splits_list(self) -> Optional[List[str]]:
        if not self.search_splits:
            return None
        splits = [s.strip() for s in self.search_splits.split(",") if s.strip()]
        return splits if splits else None


settings = Settings()
