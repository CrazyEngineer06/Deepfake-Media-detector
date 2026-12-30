"""Typed settings, read from DFD_* environment variables or .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DFD_", env_file=REPO_ROOT / ".env")

    data_dir: Path = REPO_ROOT.parent / "dfd-data"
    model_dir: Path = REPO_ROOT.parent / "dfd-models"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    max_request_bytes: int = Field(default=100 * 1024 * 1024, gt=0)

    db_host: str = "127.0.0.1"
    db_port: int = 5432
    db_name: str = "deepfake"
    db_user: str = "deepfake"
    db_password: SecretStr = SecretStr("")


@lru_cache
def get_settings() -> Settings:
    return Settings()
