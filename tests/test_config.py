"""Tests for Settings.from_env handling of blank environment variables."""

from pathlib import Path

from personal_agent.config import Settings


def test_settings_from_env_uses_defaults_for_blank_values(tmp_path, monkeypatch) -> None:
    empty_env = tmp_path / ".env"
    empty_env.write_text("")

    for key in (
        "AGY_TIMEOUT_SECONDS",
        "AGY_RESEARCH_TIMEOUT_SECONDS",
        "AGY_HISTORY_LIMIT",
        "DATABASE_PATH",
        "SCHEDULER_POLL_SECONDS",
        "DEFAULT_INTERVAL_MINUTES",
        "DEFAULT_REGION",
        "DEFAULT_CURRENCY",
        "LOG_LEVEL",
    ):
        monkeypatch.setenv(key, "   ")

    monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
    monkeypatch.setenv("ALLOWED_USER_IDS", "123")

    settings = Settings.from_env(env_path=empty_env)
    assert settings.agy_timeout_seconds == 60.0
    assert settings.agy_research_timeout_seconds == 180.0
    assert settings.agy_history_limit == 12
    assert settings.database_path == Path("data/agent.db")
    assert settings.scheduler_poll_seconds == 15.0
    assert settings.default_interval_minutes == 30
    assert settings.default_region == "Canada"
    assert settings.default_currency == "CAD"
    assert settings.log_level == "INFO"
