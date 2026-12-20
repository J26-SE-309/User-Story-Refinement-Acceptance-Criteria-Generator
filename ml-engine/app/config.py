"""Configuration for the local SER model-serving API."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ML_ENGINE_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ML_ENGINE_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    project_context_model_path: Path = ML_ENGINE_ROOT / "models" / "project_context_model"
    project_context_base_model_path: Path | None = None
    user_story_model_path: Path = ML_ENGINE_ROOT / "models" / "flan_t5_user_story_model"
    acceptance_criteria_model_path: Path = Path("./models/acceptance-criteria-qwen")
    acceptance_criteria_base_model_path: Path = Path(
        "./models/base-models/Qwen2.5-3B-Instruct"
    )
    model_device: Literal["auto", "cpu", "cuda"] = "auto"
    model_cache_dir: Path | None = None
    max_input_tokens: int = Field(default=2048, ge=128, le=32768)
    max_context_tokens: int = Field(default=700, ge=64, le=4096)
    max_user_story_tokens: int = Field(default=700, ge=64, le=4096)
    max_acceptance_criteria_tokens: int = Field(default=900, ge=64, le=4096)
    generation_beams: int = Field(default=4, ge=1, le=8)

    def resolve_path(self, path: Path) -> Path:
        expanded = path.expanduser()
        return (expanded if expanded.is_absolute() else ML_ENGINE_ROOT / expanded).resolve()

    @property
    def project_context_path(self) -> Path:
        return self.resolve_path(self.project_context_model_path)

    @property
    def user_story_path(self) -> Path:
        return self.resolve_path(self.user_story_model_path)

    @property
    def acceptance_criteria_path(self) -> Path:
        return self.resolve_path(self.acceptance_criteria_model_path)

    @property
    def project_context_base_path(self) -> Path | None:
        return (
            self.resolve_path(self.project_context_base_model_path)
            if self.project_context_base_model_path
            else None
        )

    @property
    def acceptance_criteria_base_path(self) -> Path | None:
        return (
            self.resolve_path(self.acceptance_criteria_base_model_path)
            if self.acceptance_criteria_base_model_path
            else None
        )

    @property
    def resolved_cache_dir(self) -> Path | None:
        return self.resolve_path(self.model_cache_dir) if self.model_cache_dir else None


@lru_cache
def get_settings() -> Settings:
    return Settings()
