"""Settings loaded from FORECASTER_* environment variables (or a local .env file)."""

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FORECASTER_", env_file=".env", extra="ignore")

    ollama_url: str = "http://127.0.0.1:11434"
    models: str = "qwen3:8b"  # comma-separated allow-list of chat models
    embed_model: str = "nomic-embed-text"
    news_api_key: SecretStr | None = None  # optional; used from Phase 3
    # local Docker Postgres only (see docker-compose.yml); never reuse this password elsewhere
    database_url: str = "postgresql+pg8000://forecaster:forecaster@127.0.0.1:5432/forecaster"

    @property
    def model_list(self) -> list[str]:
        return [m.strip() for m in self.models.split(",") if m.strip()]

    @property
    def required_models(self) -> list[str]:
        return [*self.model_list, self.embed_model]
