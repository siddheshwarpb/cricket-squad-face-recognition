"""Central configuration for PAVILION AI."""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root: .../project 2.0
ROOT_DIR = Path(__file__).resolve().parents[3]
BACKEND_DIR = ROOT_DIR / "backend"
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = BACKEND_DIR / "artifacts"


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=(str(ROOT_DIR / ".env"), str(BACKEND_DIR / ".env")),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    database_url: str = f"sqlite:///{(BACKEND_DIR / 'app' / 'db' / 'pavilion.db').as_posix()}"
    admin_enrol_token: str = "pavilion-admin-dev-token-change-me"

    insightface_model: str = "buffalo_l"
    det_size: int = 640
    max_upload_bytes: int = 10 * 1024 * 1024  # 10 MB
    max_image_pixels: int = 25_000_000  # 25 MP decompression bomb guard
    max_faces_per_image: int = 25
    rate_limit_per_min: int = 60

    news_api_key: str = ""
    news_cache_ttl_seconds: int = 1800

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
