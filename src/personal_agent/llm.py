"""Antigravity CLI (`agy`) backend for fast intent routing and sandboxed web research."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

from personal_agent.browser import (
    BrowserMCPStatus,
    format_location_label,
    get_browser_mcp_status,
    stage_browser_mcp_plugin,
)
from personal_agent.config import Settings
from personal_agent.db import ChatMessage, Job, SeenItem

logger = logging.getLogger(__name__)

ActionName = Literal[
    "create_job",
    "update_job",
    "list_jobs",
    "pause_job",
    "resume_job",
    "delete_job",
    "run_now",
    "research",
    "chat",
]
VALID_ACTIONS: frozenset[str] = frozenset(get_args(ActionName))


class LLMError(RuntimeError):
    """Raised when the `agy` CLI invocation or response parsing fails."""


@dataclass(frozen=True)
class LLMStatus:
    model: str
    ready: bool
    binary: str
    browser: BrowserMCPStatus | None = None


@dataclass(frozen=True)
class AgentDecision:
    action: ActionName
    reply: str = "Done."
    provider: str | None = None
    skill: str | None = None
    name: str | None = None
    interval_minutes: int | None = None
    config: dict[str, Any] | None = None
    job_id: int | None = None
    query: str | None = None


_SAFE_ENV_EXACT = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "TMPDIR",
        "TMP",
        "TEMP",
        "LANG",
        "TERM",
        "TZ",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "NODE_EXTRA_CA_CERTS",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "no_proxy",
    }
)
_SAFE_ENV_PREFIXES = ("LC_", "XDG_", "AGY_", "PLAYWRIGHT_")


def _build_agy_env() -> dict[str, str]:
    """Return a minimal subprocess environment excluding Discord/app secrets."""
    return {
        key: value
        for key, value in os.environ.items()
        if key in _SAFE_ENV_EXACT or key.startswith(_SAFE_ENV_PREFIXES)
    }


def _format_exception(exc: Exception) -> str:
    msg = str(exc).strip()
    return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__


def _extract_cli_error(stdout: str, stderr: str) -> str:
    """Extract the most informative error detail when `agy` exits non-zero."""
    if stdout:
        decoder = json.JSONDecoder()
        pos = 0
        while True:
            idx = stdout.find("{", pos)
            if idx == -1:
                break
            try:
                parsed, _ = decoder.raw_decode(stdout, idx)
            except json.JSONDecodeError:
                pos = idx + 1
                continue
            if isinstance(parsed, dict):
                err = str(parsed.get("error") or parsed.get("message") or "").strip()
                if err:
                    return err
            pos = idx + 1
    if stderr:
        non_warning = [
            line.strip()
            for line in stderr.splitlines()
            if line.strip() and not line.strip().lower().startswith("warning:")
        ]
        if non_warning:
            return " | ".join(non_warning)
        return stderr
    return stdout


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the decision/payload JSON object from `agy --output-format json` or raw model text."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Empty LLM response")

    decoder = json.JSONDecoder()
    pos = 0
    while True:
        idx = cleaned.find("{", pos)
        if idx == -1:
            break
        try:
            parsed, _ = decoder.raw_decode(cleaned, idx)
        except json.JSONDecodeError:
            pos = idx + 1
            continue
        if isinstance(parsed, dict):
            return _unwrap_envelope(parsed)
        pos = idx + 1

    raise ValueError(f"Could not find a valid JSON object in response: {cleaned[:200]!r}")


def extract_response_text(stdout: str) -> str:
    """Extract plain markdown/text answer from `agy --output-format json` output."""
    cleaned = stdout.strip()
    if not cleaned:
        raise ValueError("Empty response from agy CLI")

    decoder = json.JSONDecoder()
    pos = 0
    while True:
        idx = cleaned.find("{", pos)
        if idx == -1:
            break
        try:
            parsed, _ = decoder.raw_decode(cleaned, idx)
        except json.JSONDecodeError:
            pos = idx + 1
            continue
        if isinstance(parsed, dict):
            _check_envelope_status(parsed)
            for field in ("response", "result"):
                val = parsed.get(field)
                if isinstance(val, str) and val.strip():
                    return val.strip()
            structured = parsed.get("structured_output")
            if isinstance(structured, dict):
                return json.dumps(structured, indent=2, ensure_ascii=False)
            _check_denied_actions(parsed)
        pos = idx + 1
    return cleaned


def _check_denied_actions(parsed: dict[str, Any]) -> None:
    denied = parsed.get("denied_actions")
    if isinstance(denied, list) and denied:
        names = [
            str(entry.get("action") or entry.get("display_name") or "unknown")
            for entry in denied
            if isinstance(entry, dict)
        ]
        detail = ", ".join(names) or "unknown"
        raise RuntimeError(f"agy denied required action(s): {detail}")


def _check_envelope_status(parsed: dict[str, Any]) -> None:
    status = str(parsed.get("status") or "").upper()
    if status and status not in {"SUCCESS", "OK"}:
        detail = parsed.get("error") or parsed.get("message") or status
        raise RuntimeError(f"agy returned status={status}: {detail}")


def _unwrap_envelope(parsed: dict[str, Any]) -> dict[str, Any]:
    """Unwrap `agy --output-format json` envelope fields (`structured_output`, `response`, `result`)."""
    if "action" in parsed or "findings" in parsed:
        return parsed

    _check_envelope_status(parsed)

    structured = parsed.get("structured_output")
    if isinstance(structured, dict):
        return structured

    for field in ("response", "result"):
        inner = parsed.get(field)
        if isinstance(inner, str) and inner.strip():
            return extract_json_object(inner)

    _check_denied_actions(parsed)
    return parsed


def _format_context_block(
    *,
    jobs: list[Job],
    thread_job_id: int | None,
    thread_items: list[SeenItem] | None,
    item_limit: int = 30,
) -> str:
    jobs_summary = [
        {
            "id": j.id,
            "name": j.name,
            "skill": j.skill,
            "enabled": j.enabled,
            "interval_minutes": j.interval_minutes,
            "config": j.config,
        }
        for j in jobs
    ]
    lines = [
        f"- current_thread_job_id: {json.dumps(thread_job_id)}",
        f"- existing_jobs: {json.dumps(jobs_summary, ensure_ascii=False)}",
    ]
    if thread_items is not None:
        ordered = sorted(thread_items, key=lambda x: x.last_seen_at, reverse=True)[:item_limit]
        items_summary = [
            {
                "title": item.title,
                "price": item.price,
                "location": item.location,
                "url": item.url,
            }
            for item in ordered
        ]
        lines.append(
            f"- current_thread_tracked_listings ({len(items_summary)} shown of {len(thread_items)}): "
            f"{json.dumps(items_summary, ensure_ascii=False)}"
        )
    return "\n".join(lines)


def _format_history_block(history: list[ChatMessage] | None) -> str:
    if not history:
        return ""
    lines = ["Recent conversation in this channel/thread:"]
    for msg in history:
        speaker = "Assistant" if msg.role == "model" else "User"
        lines.append(f"- {speaker}: {msg.content}")
    return "\n".join(lines) + "\n\n"


def build_prompt(
    *,
    user_message: str,
    skill_descriptions: str,
    jobs: list[Job],
    thread_job_id: int | None,
    default_interval_minutes: int,
    default_region: str = "Canada",
    default_currency: str = "CAD",
    default_city: str = "",
    default_postal_code: str = "",
    history: list[ChatMessage] | None = None,
    thread_items: list[SeenItem] | None = None,
) -> str:
    actions_union = " | ".join(f'"{a}"' for a in get_args(ActionName))
    context_block = _format_context_block(
        jobs=jobs,
        thread_job_id=thread_job_id,
        thread_items=thread_items,
    )
    history_block = _format_history_block(history)
    location_label = format_location_label(
        region=default_region,
        city=default_city,
        postal_code=default_postal_code,
    )

    return f"""You are a concise personal workflow agent controlled via Discord.
Interpret the user's message and reply with ONLY a single valid JSON object (no prose outside JSON).
Do NOT run shell commands, search the web, or inspect local files during this routing step; return the JSON action immediately.

Return schema:
{{
  "action": {actions_union},
  "skill": "string or null (required for create_job)",
  "name": "short human-readable thread/job title or null",
  "interval_minutes": integer or null (minimum 5, default {default_interval_minutes}),
  "config": object or null (skill-specific config for create_job, or partial fields to update for update_job),
  "job_id": integer or null (for update_job, pause_job, resume_job, delete_job, run_now),
  "query": "detailed live web research instruction or null (required for action 'research')",
  "reply": "helpful response to show the user (markdown links allowed)"
}}

Routing rules:
- Default shipping location & currency: {location_label} ({default_currency}). Unless the user explicitly specifies another country, city, or currency, default all searches, web_watch configs, and research queries to websites/retailers serving {location_label} with {default_currency} pricing and shipping to {location_label}.
- Use action "create_job" when the user wants ongoing/recurring tracking, monitoring, or alerts:
  - Prefer skill "craigslist" specifically for Craigslist area searches or craigslist.org URLs.
  - Use skill "web_watch" for ANY other recurring price tracking, multi-site deal hunting (e.g. AirPods across retailers), flight price tracking, product restocks, or general web/news alerts.
- Use action "research" when the user asks a ONE-OFF question that needs live web information right now (e.g. "find the best deal for AirPods Pro right now", "cheapest flights YVR to Tokyo in October", "compare current prices for X") without asking for ongoing monitoring. Put a clear, self-contained search brief in "query" (explicitly mentioning {location_label} / {default_currency} unless the user requested another region) and a brief status ack in "reply".
- Use action "chat" when answering from existing context (e.g. summarizing/filtering current_thread_tracked_listings) or asking one concise clarifying question if essential details are missing.
- If current_thread_job_id is set and the user says things like "pause this", "change max price to 300", "check now", or "delete", set job_id to current_thread_job_id.
- Keep "name" short (under 70 characters) because it is used as the Discord thread title.

Available skills:
{skill_descriptions}

Current context:
{context_block}

{history_block}Latest user message:
{user_message}
"""


class LLMRouter:
    """Invokes local Antigravity CLI (`agy`) for fast routing and sandboxed web research."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def close(self) -> None:
        return

    def status(self) -> LLMStatus:
        resolved = shutil.which(self.settings.agy_bin)
        return LLMStatus(
            model=self.settings.agy_model or "default",
            ready=resolved is not None,
            binary=resolved or self.settings.agy_bin,
            browser=get_browser_mcp_status(self.settings),
        )

    @property
    def provider_label(self) -> str:
        return f"agy ({self.settings.agy_model or 'default'})"

    async def decide(
        self,
        *,
        user_message: str,
        skill_descriptions: str,
        jobs: list[Job],
        thread_job_id: int | None = None,
        history: list[ChatMessage] | None = None,
        thread_items: list[SeenItem] | None = None,
    ) -> AgentDecision:
        prompt = build_prompt(
            user_message=user_message,
            skill_descriptions=skill_descriptions,
            jobs=jobs,
            thread_job_id=thread_job_id,
            default_interval_minutes=self.settings.default_interval_minutes,
            default_region=self.settings.default_region,
            default_currency=self.settings.default_currency,
            default_city=self.settings.default_city,
            default_postal_code=self.settings.default_postal_code,
            history=history,
            thread_items=thread_items,
        )

        try:
            stdout = await self._run_agy(
                prompt,
                mode="plan",
                sandbox=False,
                effort=self.settings.agy_effort,
                timeout_seconds=self.settings.agy_timeout_seconds,
                enable_browser=False,
            )
            raw = extract_json_object(stdout)
            return self._parse_decision(raw, provider=self.provider_label)
        except Exception as exc:
            detail = _format_exception(exc)
            logger.error("agy routing call failed: %s", detail, exc_info=True)
            raise LLMError(f"agy CLI failed: {detail}") from exc

    async def research(
        self,
        *,
        query: str,
        history: list[ChatMessage] | None = None,
    ) -> str:
        """Run one-off live web research in sandboxed auto mode and return markdown text."""
        history_block = _format_history_block(history)
        location_label = format_location_label(
            region=self.settings.default_region,
            city=self.settings.default_city,
            postal_code=self.settings.default_postal_code,
        )
        browser_ready = get_browser_mcp_status(self.settings).ready
        browser_guidance = (
            "You have Playwright browser MCP tools (`browser_navigate`, `browser_evaluate`, `browser_snapshot`, `browser_click`, etc.) "
            f"pre-configured with locale/timezone/geolocation and regional shipping cookies for **{location_label}** ({self.settings.default_currency}).\n"
            f"- Actually browse retailer/marketplace search and product pages in the browser (especially for AliExpress, "
            f"Amazon.ca, Best Buy, Costco, Walmart.ca, or any dynamic pricing/shipping site) instead of relying only on search snippets.\n"
            f"- Keep browsing fast and focused (aim for <= 5 browser calls total so you finish quickly): "
            f"after `browser_navigate`, prefer a single `browser_evaluate` call to extract structured titles, prices, direct product URLs, "
            f"and shipping/delivery text from the DOM instead of reading long snapshot files chunk by chunk. Open 2–3 top product pages "
            f"to verify live prices in {self.settings.default_currency}, stock status, and shipping eligibility/cost/ETA to **{location_label}**.\n"
            f"- Only interact with a site's Ship-to dropdown if the page shows a different country/currency than **{location_label}** / {self.settings.default_currency}.\n"
            "- Exclude items that say they cannot be shipped to the target location.\n"
            "- Always include direct retailer URLs from the pages you visited — NEVER return Google/Vertex redirect URLs "
            "(`vertexaisearch.cloud.google.com/...`).\n"
            "- If a website presents a CAPTCHA or anti-bot verification challenge, do NOT attempt to solve or bypass it — "
            "state honestly that the site blocked automated browsing.\n"
            if browser_ready
            else "Use web search (and fetch pages if helpful) to find accurate, up-to-date prices, deals, or facts.\n"
        )
        prompt = (
            "You are a helpful personal shopping, travel, and research assistant replying in Discord.\n"
            f"Default region & currency: **{self.settings.default_region} ({self.settings.default_currency})** | "
            f"Default shipping destination: **{location_label}**. "
            f"Unless the user explicitly asks for another country/currency, prioritize {self.settings.default_region}-based "
            f"websites/retailers (e.g. amazon.ca, bestbuy.ca, costco.ca, walmart.ca, apple.com/ca) and quote prices in "
            f"{self.settings.default_currency} — avoid US-only retailers/prices.\n"
            f"{browser_guidance}"
            "Do NOT modify any local files.\n"
            "Format your answer concisely in Discord-friendly markdown with clickable links `[Title](https://...)`, "
            "clear prices (with currency), shipping details to the target location, retailer/airline names, and a quick recommendation of the best option.\n"
            "If live exact prices or shipping cannot be verified for a site (e.g. dynamic flight calendars or bot blocks), say so honestly "
            "and share the best verifiable deals/links you found.\n\n"
            f"{history_block}Research request:\n{query}\n"
        )
        try:
            stdout = await self._run_agy(
                prompt,
                mode="auto",
                sandbox=True,
                effort=self.settings.agy_research_effort,
                timeout_seconds=self.settings.agy_research_timeout_seconds,
                enable_browser=True,
            )
            return extract_response_text(stdout)
        except Exception as exc:
            detail = _format_exception(exc)
            logger.error("agy research call failed: %s", detail, exc_info=True)
            raise LLMError(f"agy research failed: {detail}") from exc

    async def research_json(self, prompt: str) -> dict[str, Any]:
        """Run sandboxed web research and extract a structured JSON object (used by web_watch)."""
        try:
            stdout = await self._run_agy(
                prompt,
                mode="auto",
                sandbox=True,
                effort=self.settings.agy_research_effort,
                timeout_seconds=self.settings.agy_research_timeout_seconds,
                enable_browser=True,
            )
            return extract_json_object(stdout)
        except Exception as exc:
            detail = _format_exception(exc)
            logger.error("agy structured research call failed: %s", detail, exc_info=True)
            raise LLMError(f"agy web_watch failed: {detail}") from exc

    async def _run_agy(
        self,
        prompt: str,
        *,
        mode: str,
        sandbox: bool,
        effort: str,
        timeout_seconds: float,
        enable_browser: bool = False,
    ) -> str:
        timeout_secs = max(5, int(timeout_seconds))
        agy_bin = (
            os.path.abspath(self.settings.agy_bin)
            if os.sep in self.settings.agy_bin
            else self.settings.agy_bin
        )
        cmd = [
            agy_bin,
            "-p",
            prompt,
            "--output-format",
            "json",
            "--mode",
            mode,
            "--disable-slash-commands",
            "--print-timeout",
            f"{timeout_secs}s",
        ]
        if sandbox:
            cmd.append("--sandbox")
        if self.settings.agy_model:
            cmd.extend(["--model", self.settings.agy_model])
        if effort:
            cmd.extend(["--effort", effort])

        with tempfile.TemporaryDirectory(prefix="personal-agent-agy-") as workdir:
            if enable_browser:
                allow_rules = stage_browser_mcp_plugin(Path(workdir), self.settings)
                if allow_rules:
                    cmd.extend(
                        [
                            "--settings",
                            json.dumps({"permissions": {"allow": allow_rules}}),
                        ]
                    )
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=workdir,
                env=_build_agy_env(),
            )
            try:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(
                    proc.communicate(),
                    timeout=timeout_seconds + 15.0,
                )
            except asyncio.CancelledError:
                if proc.returncode is None:
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                    await proc.wait()
                raise
            except asyncio.TimeoutError as exc:
                if proc.returncode is None:
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                try:
                    partial_out, partial_err = await asyncio.wait_for(
                        proc.communicate(),
                        timeout=5.0,
                    )
                except asyncio.TimeoutError:
                    await proc.wait()
                    partial_out, partial_err = b"", b""
                detail = (
                    partial_err.decode("utf-8", errors="replace").strip()
                    or partial_out.decode("utf-8", errors="replace").strip()
                )
                suffix = f" | output: {detail[:300]}" if detail else ""
                raise TimeoutError(
                    f"agy CLI timed out after {timeout_seconds:.0f}s{suffix}"
                ) from exc

        stdout = stdout_bytes.decode("utf-8", errors="replace").strip()
        stderr = stderr_bytes.decode("utf-8", errors="replace").strip()

        if proc.returncode != 0:
            detail = _extract_cli_error(stdout, stderr) or f"exit code {proc.returncode}"
            raise RuntimeError(f"exited with {proc.returncode}: {detail[:300]}")

        return stdout

    @staticmethod
    def _coerce_optional_int(raw: Any, *, field_name: str, allow_hash: bool = False) -> int | None:
        if raw is None:
            return None
        if isinstance(raw, bool):
            raise ValueError(f"Invalid {field_name}: {raw!r}")
        if isinstance(raw, int):
            return raw
        if isinstance(raw, float):
            return int(raw)
        if isinstance(raw, str):
            cleaned = raw.strip()
            if not cleaned:
                return None
            if allow_hash:
                cleaned = cleaned.lstrip("#").strip()
            if not cleaned:
                return None
            return int(cleaned)
        raise ValueError(f"Invalid {field_name}: {raw!r}")

    def _parse_decision(self, raw: dict[str, Any], *, provider: str) -> AgentDecision:
        raw_action = str(raw.get("action", "chat")).strip()
        action: ActionName = raw_action if raw_action in VALID_ACTIONS else "chat"  # type: ignore[assignment]

        reply = str(raw.get("reply") or "").strip() or "Done."
        interval = self._coerce_optional_int(raw.get("interval_minutes"), field_name="interval_minutes")
        job_id = self._coerce_optional_int(raw.get("job_id"), field_name="job_id", allow_hash=True)
        config = raw.get("config")
        skill = raw.get("skill")
        name = raw.get("name")
        query = raw.get("query")

        return AgentDecision(
            action=action,
            reply=reply,
            provider=provider,
            skill=str(skill).strip().lower() if skill else None,
            name=str(name).strip() if name else None,
            interval_minutes=max(5, interval) if interval is not None else None,
            config=config if isinstance(config, dict) else None,
            job_id=job_id,
            query=str(query).strip() if query else None,
        )
