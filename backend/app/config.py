"""Service settings, read from environment variables or backend/.env (see .env.example)."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(Path(__file__).resolve().parents[2] / ".env", Path(__file__).resolve().parents[1] / ".env"),
        extra="ignore",
    )

    service_name: str = "story-refinement"
    database_url: str | None = None
    db_host: str = Field(default="localhost", validation_alias="DB_HOST")
    db_port: int = Field(default=5432, validation_alias="DB_PORT")
    db_name: str = Field(default="synapse_db", validation_alias="DB_NAME")
    db_user: str = Field(default="postgres", validation_alias="DB_USER")
    db_password: str = Field(default="synapse-local", validation_alias="DB_PASSWORD")
    cors_origins: list[str] = ["http://localhost:3000"]
    story_generation_mode: str = "baseline"
    story_model_device: str = "auto"
    story_data_dir: str = "../../Datasets/story-refinement"
    story_model_path: str = "models/story-refinement-model"
    ai_engine_url: str = "http://localhost:8005"
    ai_engine_timeout_seconds: float = Field(default=180, gt=0, le=900)

    @field_validator("database_url")
    @classmethod
    def use_psycopg_driver(cls, value: str | None) -> str | None:
        if value is None:
            return None
        for scheme in ("postgres://", "postgresql://"):
            if value.startswith(scheme):
                return "postgresql+psycopg://" + value.removeprefix(scheme)
        return value

    @property
    def sqlalchemy_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        return URL.create(
            "postgresql+psycopg",
            username=self.db_user,
            password=self.db_password,
            host=self.db_host,
            port=self.db_port,
            database=self.db_name,
        ).render_as_string(hide_password=False)


@lru_cache
def get_settings() -> Settings:
    return Settings()
