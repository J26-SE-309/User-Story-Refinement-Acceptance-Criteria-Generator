"""Service settings, read from environment variables or backend/.env (see .env.example)."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    service_name: str = "story-refinement"
    db_host: str = "localhost"
    db_port: int = 5442
    db_name: str = "synapse_db"
    db_user: str = "postgres"
    db_password: str = "synapse-local"
    cors_origins: list[str] = ["http://localhost:3000"]
    story_generation_mode: str = "baseline"
    story_model_device: str = "auto"
    story_data_dir: str = "../../Datasets/story-refinement"
    story_model_path: str = "models/story-refinement-model"

    @property
    def database_url(self) -> URL:
        return URL.create(
            "postgresql+psycopg",
            username=self.db_user,
            password=self.db_password,
            host=self.db_host,
            port=self.db_port,
            database=self.db_name,
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
