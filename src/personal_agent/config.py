"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


def _env_str(name: str, default: str) -> str:
    return os.getenv(name, "").strip() or default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return default


def _env_optional_path(name: str) -> Path | None:
    raw = os.getenv(name, "").strip()
    return Path(raw) if raw else None


def _parse_int_set(raw: str | None) -> set[int]:
    if not raw:
        return set()
    values: set[int] = set()
    for part in raw.split(","):
        cleaned = part.strip()
        if cleaned:
            values.add(int(cleaned))
    return values


@dataclass(frozen=True)
class Settings:
    discord_bot_token: str
    allowed_user_ids: set[int] = field(default_factory=set)
    allowed_channel_ids: set[int] = field(default_factory=set)

    agy_bin: str = "agy"
    agy_model: str | None = None
    agy_effort: str = "low"
    agy_research_effort: str = "medium"
    agy_timeout_seconds: float = 60.0
    agy_research_timeout_seconds: float = 180.0
    agy_history_limit: int = 12

    default_region: str = "Canada"
    default_currency: str = "CAD"
    default_city: str = "Vancouver, BC"
    default_postal_code: str = "V6B 1A1"
    default_locale: str = "en-CA"
    default_timezone: str = "America/Vancouver"
    default_geolocation: str = "49.2827,-123.1207"

    browser_mcp_enabled: bool = True
    browser_mcp_bin: str = "playwright-mcp"
    browser_storage_state: Path | None = None

    database_path: Path = Path("data/agent.db")
    scheduler_poll_seconds: float = 15.0
    default_interval_minutes: int = 30
    log_level: str = "INFO"

    @classmethod
    def from_env(cls, env_path: str | Path | None = None) -> "Settings":
        load_dotenv(dotenv_path=env_path)

        token = os.getenv("DISCORD_BOT_TOKEN", "").strip()
        allowed_users = _parse_int_set(os.getenv("ALLOWED_USER_IDS"))
        allowed_channels = _parse_int_set(os.getenv("ALLOWED_CHANNEL_IDS"))
        agy_model = os.getenv("AGY_MODEL", "").strip() or None
        agy_effort = os.getenv("AGY_EFFORT", "low").strip().lower()
        agy_research_effort = os.getenv("AGY_RESEARCH_EFFORT", "medium").strip().lower()

        return cls(
            discord_bot_token=token,
            allowed_user_ids=allowed_users,
            allowed_channel_ids=allowed_channels,
            agy_bin=os.getenv("AGY_BIN", "agy").strip() or "agy",
            agy_model=agy_model,
            agy_effort=agy_effort,
            agy_research_effort=agy_research_effort,
            agy_timeout_seconds=float(_env_str("AGY_TIMEOUT_SECONDS", "60")),
            agy_research_timeout_seconds=float(_env_str("AGY_RESEARCH_TIMEOUT_SECONDS", "180")),
            agy_history_limit=max(0, int(_env_str("AGY_HISTORY_LIMIT", "12"))),
            default_region=_env_str("DEFAULT_REGION", "Canada"),
            default_currency=_env_str("DEFAULT_CURRENCY", "CAD").upper(),
            default_city=_env_str("DEFAULT_CITY", "Vancouver, BC"),
            default_postal_code=_env_str("DEFAULT_POSTAL_CODE", "V6B 1A1"),
            default_locale=_env_str("DEFAULT_LOCALE", "en-CA"),
            default_timezone=_env_str("DEFAULT_TIMEZONE", "America/Vancouver"),
            default_geolocation=_env_str("DEFAULT_GEOLOCATION", "49.2827,-123.1207"),
            browser_mcp_enabled=_env_bool("BROWSER_MCP_ENABLED", True),
            browser_mcp_bin=_env_str("BROWSER_MCP_BIN", "playwright-mcp"),
            browser_storage_state=_env_optional_path("BROWSER_STORAGE_STATE"),
            database_path=Path(_env_str("DATABASE_PATH", "data/agent.db")),
            scheduler_poll_seconds=float(_env_str("SCHEDULER_POLL_SECONDS", "15")),
            default_interval_minutes=max(5, int(_env_str("DEFAULT_INTERVAL_MINUTES", "30"))),
            log_level=_env_str("LOG_LEVEL", "INFO").upper(),
        )

    def validate_for_bot(self) -> None:
        errors: list[str] = []
        if not self.discord_bot_token:
            errors.append("DISCORD_BOT_TOKEN is required.")
        if not self.allowed_user_ids:
            errors.append("ALLOWED_USER_IDS is required (set at least your own Discord user ID).")
        if errors:
            raise ValueError("Invalid configuration:\n- " + "\n- ".join(errors))
