"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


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
    gemini_api_key: str = ""
    allowed_user_ids: set[int] = field(default_factory=set)
    allowed_channel_ids: set[int] = field(default_factory=set)

    gemini_model: str = "gemini-2.5-flash"
    gemini_timeout_seconds: float = 30.0
    gemini_history_limit: int = 12

    database_path: Path = Path("data/agent.db")
    scheduler_poll_seconds: float = 15.0
    default_interval_minutes: int = 30
    log_level: str = "INFO"

    @classmethod
    def from_env(cls, env_path: str | Path | None = None) -> "Settings":
        load_dotenv(dotenv_path=env_path)

        token = os.getenv("DISCORD_BOT_TOKEN", "").strip()
        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        allowed_users = _parse_int_set(os.getenv("ALLOWED_USER_IDS"))
        allowed_channels = _parse_int_set(os.getenv("ALLOWED_CHANNEL_IDS"))
        gemini_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"

        return cls(
            discord_bot_token=token,
            gemini_api_key=gemini_key,
            allowed_user_ids=allowed_users,
            allowed_channel_ids=allowed_channels,
            gemini_model=gemini_model,
            gemini_timeout_seconds=float(os.getenv("GEMINI_TIMEOUT_SECONDS", "30")),
            gemini_history_limit=max(0, int(os.getenv("GEMINI_HISTORY_LIMIT", "12"))),
            database_path=Path(os.getenv("DATABASE_PATH", "data/agent.db")),
            scheduler_poll_seconds=float(os.getenv("SCHEDULER_POLL_SECONDS", "15")),
            default_interval_minutes=max(5, int(os.getenv("DEFAULT_INTERVAL_MINUTES", "30"))),
            log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO",
        )

    def validate_for_bot(self) -> None:
        errors: list[str] = []
        if not self.discord_bot_token:
            errors.append("DISCORD_BOT_TOKEN is required.")
        if not self.gemini_api_key:
            errors.append("GEMINI_API_KEY is required.")
        if not self.allowed_user_ids:
            errors.append("ALLOWED_USER_IDS is required (set at least your own Discord user ID).")
        if errors:
            raise ValueError("Invalid configuration:\n- " + "\n- ".join(errors))
