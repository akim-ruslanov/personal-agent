"""Tests for Playwright Browser MCP plugin staging and regional/shipping defaults."""

import json

from personal_agent.browser import (
    BROWSER_MCP_ALLOW_RULES,
    build_playwright_mcp_config,
    build_storage_state,
    format_location_label,
    get_browser_mcp_status,
    parse_geolocation,
    resolve_country_code,
    stage_browser_mcp_plugin,
)
from personal_agent.config import Settings


def test_region_and_location_helpers() -> None:
    assert resolve_country_code("Canada") == "CA"
    assert resolve_country_code("United States") == "US"
    assert resolve_country_code("jp") == "JP"
    assert resolve_country_code("unknown-place") == "CA"

    assert parse_geolocation("49.2827,-123.1207") == (49.2827, -123.1207)
    assert parse_geolocation("  49.28, -123.12 ") == (49.28, -123.12)
    assert parse_geolocation("999,0") is None
    assert parse_geolocation("invalid") is None
    assert parse_geolocation("") is None

    assert (
        format_location_label(region="Canada", city="Vancouver, BC", postal_code="V6B 1A1")
        == "Vancouver, BC, Canada (V6B 1A1)"
    )
    assert format_location_label(region="Canada") == "Canada"
    assert (
        format_location_label(region="Canada", city="Vancouver, Canada", postal_code="")
        == "Vancouver, Canada"
    )


def test_build_storage_state_seeds_aliexpress_and_merges_custom_file(tmp_path) -> None:
    default_state = build_storage_state(region="Canada", currency="CAD", city="Vancouver, BC")
    assert default_state["origins"] == []
    assert len(default_state["cookies"]) == 1
    ae_cookie = default_state["cookies"][0]
    assert ae_cookie["name"] == "aep_usuc_f"
    assert ae_cookie["domain"] == ".aliexpress.com"
    assert "region=CA" in ae_cookie["value"]
    assert "c_tp=CAD" in ae_cookie["value"]
    assert "province=903766670000000000" in ae_cookie["value"]
    assert "city=903766678528000000" in ae_cookie["value"]

    generic_ca = build_storage_state(region="Canada", currency="CAD", city="Toronto, ON")
    assert "region=CA" in generic_ca["cookies"][0]["value"]
    assert "province=" not in generic_ca["cookies"][0]["value"]

    # Custom storage state with extra cookies preserves them and still seeds AliExpress
    custom_path = tmp_path / "state.json"
    custom_path.write_text(
        json.dumps(
            {
                "cookies": [
                    {
                        "name": "store_pref",
                        "value": "vancouver",
                        "domain": ".bestbuy.ca",
                        "path": "/",
                    }
                ],
                "origins": [{"origin": "https://bestbuy.ca", "localStorage": []}],
            }
        )
    )
    merged = build_storage_state(region="Canada", currency="CAD", base_state_path=custom_path)
    names = {c["name"] for c in merged["cookies"]}
    assert names == {"store_pref", "aep_usuc_f"}
    assert len(merged["origins"]) == 1

    # Explicit AliExpress cookie in custom state is not overwritten
    override_path = tmp_path / "override.json"
    override_path.write_text(
        json.dumps(
            {
                "cookies": [
                    {
                        "name": "aep_usuc_f",
                        "value": "site=glo&c_tp=CAD&region=CA&custom=1",
                        "domain": ".aliexpress.com",
                        "path": "/",
                    }
                ],
                "origins": [],
            }
        )
    )
    overridden = build_storage_state(region="Canada", currency="CAD", base_state_path=override_path)
    assert len(overridden["cookies"]) == 1
    assert overridden["cookies"][0]["value"].endswith("custom=1")


def test_build_playwright_mcp_config(tmp_path) -> None:
    out_dir = tmp_path / ".playwright-mcp"
    cfg = build_playwright_mcp_config(
        locale="en-CA",
        timezone="America/Vancouver",
        geolocation=(49.2827, -123.1207),
        output_dir=out_dir,
    )
    assert cfg["browser"]["browserName"] == "chromium"
    assert cfg["browser"]["isolated"] is True
    assert cfg["browser"]["launchOptions"]["headless"] is True
    assert "--no-sandbox" in cfg["browser"]["launchOptions"]["args"]
    ctx = cfg["browser"]["contextOptions"]
    assert ctx["locale"] == "en-CA"
    assert ctx["timezoneId"] == "America/Vancouver"
    assert ctx["geolocation"] == {"latitude": 49.2827, "longitude": -123.1207}
    assert ctx["permissions"] == ["geolocation"]
    assert cfg["console"] == {"level": "error"}
    assert cfg["imageResponses"] == "omit"
    assert cfg["filePaths"] == "absolute"
    assert cfg["outputDir"] == str(out_dir)
    assert cfg["ignoreRoots"] is True


def test_stage_browser_mcp_plugin_writes_plugin_and_handles_missing_or_disabled(tmp_path) -> None:
    fake_bin = tmp_path / "playwright-mcp"
    fake_bin.write_text("#!/bin/sh\nexit 0\n")
    fake_bin.chmod(0o755)

    settings = Settings(
        discord_bot_token="tok",
        allowed_user_ids={1},
        browser_mcp_enabled=True,
        browser_mcp_bin=str(fake_bin),
    )
    status = get_browser_mcp_status(settings)
    assert status.enabled is True
    assert status.ready is True
    assert "Vancouver, BC, Canada" in status.location

    workdir = tmp_path / "run1"
    workdir.mkdir()
    allow_rules = stage_browser_mcp_plugin(workdir, settings)
    assert allow_rules == list(BROWSER_MCP_ALLOW_RULES)

    plugin_dir = workdir / ".agents" / "plugins" / "browser"
    assert json.loads((plugin_dir / "plugin.json").read_text()) == {"name": "browser"}
    mcp_cfg = json.loads((plugin_dir / "mcp_config.json").read_text())
    server = mcp_cfg["mcpServers"]["playwright"]
    assert server["command"] == str(fake_bin)
    assert "--config" in server["args"]
    assert "--storage-state" in server["args"]

    pw_cfg = json.loads((plugin_dir / "playwright-mcp.json").read_text())
    assert pw_cfg["browser"]["contextOptions"]["timezoneId"] == "America/Vancouver"
    assert pw_cfg["filePaths"] == "absolute"
    assert pw_cfg["outputDir"] == str(workdir / ".playwright-mcp")
    assert (workdir / ".playwright-mcp").is_dir()
    storage = json.loads((plugin_dir / "storage-state.json").read_text())
    assert storage["cookies"][0]["name"] == "aep_usuc_f"

    # Disabled skips staging
    disabled = Settings(
        discord_bot_token="tok",
        allowed_user_ids={1},
        browser_mcp_enabled=False,
        browser_mcp_bin=str(fake_bin),
    )
    workdir2 = tmp_path / "run2"
    workdir2.mkdir()
    assert stage_browser_mcp_plugin(workdir2, disabled) == []
    assert not (workdir2 / ".agents").exists()

    # Missing binary skips staging cleanly
    missing = Settings(
        discord_bot_token="tok",
        allowed_user_ids={1},
        browser_mcp_enabled=True,
        browser_mcp_bin="/nonexistent/playwright-mcp",
    )
    assert get_browser_mcp_status(missing).ready is False
    workdir3 = tmp_path / "run3"
    workdir3.mkdir()
    assert stage_browser_mcp_plugin(workdir3, missing) == []
    assert not (workdir3 / ".agents").exists()
