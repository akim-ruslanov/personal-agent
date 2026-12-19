"""Playwright MCP browser staging and regional/shipping defaults for sandboxed `agy` research."""

from __future__ import annotations

import json
import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from personal_agent.config import Settings

logger = logging.getLogger(__name__)

BROWSER_PLUGIN_NAME = "browser"
BROWSER_SERVER_NAME = "playwright"
BROWSER_MCP_ALLOW_RULE = f"mcp({BROWSER_PLUGIN_NAME}_{BROWSER_SERVER_NAME}/*)"
BROWSER_MCP_ALLOW_RULES: tuple[str, ...] = (BROWSER_MCP_ALLOW_RULE, "execute_url(*)")

_REGION_TO_COUNTRY_CODE: dict[str, str] = {
    "canada": "CA",
    "ca": "CA",
    "united states": "US",
    "usa": "US",
    "us": "US",
    "united kingdom": "GB",
    "uk": "GB",
    "gb": "GB",
    "australia": "AU",
    "au": "AU",
    "new zealand": "NZ",
    "nz": "NZ",
    "germany": "DE",
    "de": "DE",
    "france": "FR",
    "fr": "FR",
    "japan": "JP",
    "jp": "JP",
}


@dataclass(frozen=True)
class BrowserMCPStatus:
    enabled: bool
    ready: bool
    binary: str
    location: str
    currency: str


def resolve_country_code(region: str) -> str:
    cleaned = region.strip()
    if not cleaned:
        return "CA"
    mapped = _REGION_TO_COUNTRY_CODE.get(cleaned.lower())
    if mapped:
        return mapped
    if len(cleaned) == 2 and cleaned.isalpha():
        return cleaned.upper()
    return "CA"


def parse_geolocation(raw: str | None) -> tuple[float, float] | None:
    if not raw or not raw.strip():
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 2:
        return None
    try:
        lat = float(parts[0])
        lon = float(parts[1])
    except ValueError:
        return None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None
    return lat, lon


def format_location_label(
    *,
    region: str,
    city: str | None = None,
    postal_code: str | None = None,
) -> str:
    parts: list[str] = []
    if city and city.strip():
        parts.append(city.strip())
    if region and region.strip():
        if not parts or region.strip().lower() not in parts[0].lower():
            parts.append(region.strip())
    base = ", ".join(parts) if parts else "Canada"
    if postal_code and postal_code.strip():
        return f"{base} ({postal_code.strip()})"
    return base


def resolve_browser_mcp_binary(browser_mcp_bin: str) -> str | None:
    candidate = browser_mcp_bin.strip()
    if not candidate:
        return None
    if os.sep in candidate:
        expanded = os.path.abspath(os.path.expanduser(candidate))
        if os.path.isfile(expanded) and os.access(expanded, os.X_OK):
            return expanded
        return None
    return shutil.which(candidate)


def get_browser_mcp_status(settings: Settings) -> BrowserMCPStatus:
    location = format_location_label(
        region=settings.default_region,
        city=settings.default_city,
        postal_code=settings.default_postal_code,
    )
    if not settings.browser_mcp_enabled:
        return BrowserMCPStatus(
            enabled=False,
            ready=False,
            binary=settings.browser_mcp_bin,
            location=location,
            currency=settings.default_currency,
        )
    resolved = resolve_browser_mcp_binary(settings.browser_mcp_bin)
    return BrowserMCPStatus(
        enabled=True,
        ready=resolved is not None,
        binary=resolved or settings.browser_mcp_bin,
        location=location,
        currency=settings.default_currency,
    )


_ALIEXPRESS_CA_CITY_CODES: dict[str, tuple[str, str]] = {
    "vancouver": ("903766670000000000", "903766678528000000"),
}


def resolve_aliexpress_location_params(country_code: str, city: str | None) -> str:
    if country_code != "CA" or not city:
        return ""
    city_lower = city.strip().lower()
    for name, (province_id, city_id) in _ALIEXPRESS_CA_CITY_CODES.items():
        if city_lower == name or city_lower.startswith(f"{name},") or city_lower.startswith(f"{name} "):
            return f"&province={province_id}&city={city_id}"
    return ""


def build_storage_state(
    *,
    region: str,
    currency: str,
    city: str | None = None,
    base_state_path: Path | None = None,
) -> dict[str, Any]:
    """Build a Playwright storageState JSON seeded with regional e-commerce cookies."""
    cookies: list[dict[str, Any]] = []
    origins: list[dict[str, Any]] = []

    if base_state_path is not None and base_state_path.is_file():
        try:
            loaded = json.loads(base_state_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                if isinstance(loaded.get("cookies"), list):
                    cookies = [c for c in loaded["cookies"] if isinstance(c, dict)]
                if isinstance(loaded.get("origins"), list):
                    origins = [o for o in loaded["origins"] if isinstance(o, dict)]
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Ignoring invalid browser storage state %s: %s", base_state_path, exc)

    country_code = resolve_country_code(region)
    currency_code = currency.strip().upper() or "CAD"
    location_params = resolve_aliexpress_location_params(country_code, city)

    has_aliexpress_cookie = any(
        c.get("name") == "aep_usuc_f" and "aliexpress.com" in str(c.get("domain", "")).lower()
        for c in cookies
    )
    if not has_aliexpress_cookie:
        cookies.append(
            {
                "name": "aep_usuc_f",
                "value": (
                    f"site=glo{location_params}&c_tp={currency_code}"
                    f"&region={country_code}&b_locale=en_US&ae_u_p_s=2"
                ),
                "domain": ".aliexpress.com",
                "path": "/",
                "expires": -1,
                "httpOnly": False,
                "secure": True,
                "sameSite": "None",
            }
        )

    return {"cookies": cookies, "origins": origins}


def build_playwright_mcp_config(
    *,
    locale: str,
    timezone: str,
    geolocation: tuple[float, float] | None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Build a headless, Docker-safe, isolated `@playwright/mcp` JSON config."""
    context_options: dict[str, Any] = {
        "locale": locale or "en-CA",
        "timezoneId": timezone or "America/Vancouver",
        "viewport": {"width": 1280, "height": 800},
    }
    if geolocation is not None:
        lat, lon = geolocation
        context_options["geolocation"] = {"latitude": lat, "longitude": lon}
        context_options["permissions"] = ["geolocation"]

    config: dict[str, Any] = {
        "browser": {
            "browserName": "chromium",
            "isolated": True,
            "launchOptions": {
                "headless": True,
                "args": ["--no-sandbox", "--disable-dev-shm-usage"],
            },
            "contextOptions": context_options,
        },
        "console": {"level": "error"},
        "imageResponses": "omit",
        "filePaths": "absolute",
        "timeouts": {
            "action": 10000,
            "navigation": 30000,
        },
        "ignoreRoots": True,
        "codegen": "none",
    }
    if output_dir is not None:
        config["outputDir"] = str(output_dir)
    return config


def stage_browser_mcp_plugin(workdir: Path, settings: Settings) -> list[str]:
    """Write a workspace-scoped Playwright MCP plugin into `workdir` and return `agy` allow rules.

    Returns an empty list if browser MCP is disabled or the binary is not installed, allowing
    `agy` to fall back cleanly to `search_web` without crashing.
    """
    if not settings.browser_mcp_enabled:
        return []

    resolved_bin = resolve_browser_mcp_binary(settings.browser_mcp_bin)
    if resolved_bin is None:
        logger.warning(
            "Browser MCP binary %r not found on PATH; running research without headless browser.",
            settings.browser_mcp_bin,
        )
        return []

    plugin_dir = workdir / ".agents" / "plugins" / BROWSER_PLUGIN_NAME
    plugin_dir.mkdir(parents=True, exist_ok=True)

    storage_state_path = plugin_dir / "storage-state.json"
    storage_state = build_storage_state(
        region=settings.default_region,
        currency=settings.default_currency,
        city=settings.default_city,
        base_state_path=settings.browser_storage_state,
    )
    storage_state_path.write_text(
        json.dumps(storage_state, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    output_dir = workdir / ".playwright-mcp"
    output_dir.mkdir(parents=True, exist_ok=True)

    config_path = plugin_dir / "playwright-mcp.json"
    mcp_config = build_playwright_mcp_config(
        locale=settings.default_locale,
        timezone=settings.default_timezone,
        geolocation=parse_geolocation(settings.default_geolocation),
        output_dir=output_dir,
    )
    config_path.write_text(
        json.dumps(mcp_config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    (plugin_dir / "plugin.json").write_text(
        json.dumps({"name": BROWSER_PLUGIN_NAME}, indent=2),
        encoding="utf-8",
    )

    (plugin_dir / "mcp_config.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    BROWSER_SERVER_NAME: {
                        "command": resolved_bin,
                        "args": [
                            "--config",
                            str(config_path),
                            "--storage-state",
                            str(storage_state_path),
                        ],
                    }
                }
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return list(BROWSER_MCP_ALLOW_RULES)
