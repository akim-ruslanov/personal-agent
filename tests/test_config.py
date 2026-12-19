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
        "DEFAULT_CITY",
        "DEFAULT_POSTAL_CODE",
        "DEFAULT_LOCALE",
        "DEFAULT_TIMEZONE",
        "DEFAULT_GEOLOCATION",
        "BROWSER_MCP_ENABLED",
        "BROWSER_MCP_BIN",
        "BROWSER_STORAGE_STATE",
        "LOG_LEVEL",
    ):
        monkeypatch.setenv(key, "   ")

    monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
    monkeypatch.setenv("ALLOWED_USER_IDS", "123")

    settings = Settings.from_env(env_path=empty_env)
    assert settings.agy_timeout_seconds == 60.0
    assert settings.agy_research_timeout_seconds == 300.0
    assert settings.agy_research_effort == "low"
    assert settings.agy_history_limit == 12
    assert settings.database_path == Path("data/agent.db")
    assert settings.scheduler_poll_seconds == 15.0
    assert settings.default_interval_minutes == 30
    assert settings.default_region == "Canada"
    assert settings.default_currency == "CAD"
    assert settings.default_city == "Vancouver, BC"
    assert settings.default_postal_code == "V6B 1A1"
    assert settings.default_locale == "en-CA"
    assert settings.default_timezone == "America/Vancouver"
    assert settings.default_geolocation == "49.2827,-123.1207"
    assert settings.browser_mcp_enabled is True
    assert settings.browser_mcp_bin == "playwright-mcp"
    assert settings.browser_storage_state is None
    assert settings.log_level == "INFO"
