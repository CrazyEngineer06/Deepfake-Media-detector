"""Typed settings, read from DFD_* environment variables or .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL

REPO_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DFD_", env_file=REPO_ROOT / ".env")

    data_dir: Path = REPO_ROOT.parent / "dfd-data"
    model_dir: Path = REPO_ROOT.parent / "dfd-models"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    max_request_bytes: int = Field(default=100 * 1024 * 1024, gt=0)

    max_image_bytes: int = Field(default=20 * 1024 * 1024, gt=0)
    max_image_pixels: int = Field(default=50_000_000, gt=0)
    detections_per_minute: int = Field(default=30, gt=0)
    image_model: str = "image_face_generated_vit_small"
    max_text_characters: int = Field(default=50_000, gt=0)
    text_model: str = "text_generated_distilroberta"

    max_video_bytes: int = Field(default=95 * 1024 * 1024, gt=0)
    video_model: str = "video_temporal_no_joins"

    db_host: str = "127.0.0.1"
    db_port: int = 5432
    db_name: str = "deepfake"
    db_user: str = "deepfake"
    db_password: SecretStr = SecretStr("")

    @property
    def database_url(self) -> URL:
        return URL.create(
            "postgresql+psycopg",
            username=self.db_user,
            password=self.db_password.get_secret_value(),
            host=self.db_host,
            port=self.db_port,
            database=self.db_name,
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
