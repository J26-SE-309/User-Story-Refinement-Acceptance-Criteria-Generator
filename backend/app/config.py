"""Service settings, read from environment variables or backend/.env (see .env.example)."""

from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    service_name: str = "story-refinement"
    database_url: str
    cors_origins: list[str] = ["http://localhost:3000"]
    story_generation_mode: str = "baseline"
    story_model_device: str = "auto"
    story_data_dir: str = "../../Datasets/story-refinement"
    story_model_path: str = "models/story-refinement-model"

    @field_validator("database_url")
    @classmethod
    def use_psycopg_driver(cls, value: str) -> str:
        for scheme in ("postgres://", "postgresql://"):
            if value.startswith(scheme):
                return "postgresql+psycopg://" + value.removeprefix(scheme)
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
