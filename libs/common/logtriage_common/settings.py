"""Pydantic v2 settings shared by all LogTriage services.

Every service reads its configuration from environment variables via
pydantic-settings; no secrets live in the repository. Service-specific
settings subclass this and add their own fields.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class CommonSettings(BaseSettings):
    """Settings every service needs: Redis, Postgres, limits, auth."""

    model_config = SettingsConfigDict(
        env_prefix="LOGTRIAGE_",
        env_file=".env",
        extra="ignore",
    )

    redis_url: str = "redis://localhost:6379/0"
    database_url: str = (
        "postgresql+psycopg2://logtriage:logtriage@localhost:5432/logtriage"
    )

    # Ingest: batch cap and stream backpressure threshold (XLEN above this
    # makes POST /v1/logs return 429 with Retry-After).
    max_batch_lines: int = 500
    max_stream_length: int = 100_000
    backpressure_retry_after_seconds: int = 5

    # Ingest and query APIs share one static API key. In production this must
    # come from the environment/secret store, never from the repo.
    api_key: str = "dev-key"

    # Reliability: retries with exponential backoff, then dead-letter queue.
    max_attempts: int = 5
    claim_idle_seconds: int = 60  # XAUTOCLAIM takeover threshold


@lru_cache(maxsize=1)
def get_settings() -> CommonSettings:
    """Cached accessor so services parse env once per process."""
    return CommonSettings()
