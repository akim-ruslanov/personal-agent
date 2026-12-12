"""Antigravity CLI (`agy`) backend for fast intent routing and sandboxed web research."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import tempfile
from dataclasses import dataclass
from typing import Any, Literal, get_args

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
_SAFE_ENV_PREFIXES = ("LC_", "XDG_", "AGY_")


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
        pos = idx + 1
    return cleaned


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
- Default region & currency: {default_region} ({default_currency}). Unless the user explicitly specifies another country or currency, default all searches, web_watch configs, and research queries to {default_region} websites/retailers and {default_currency} pricing.
- Use action "create_job" when the user wants ongoing/recurring tracking, monitoring, or alerts:
  - Prefer skill "craigslist" specifically for Craigslist area searches or craigslist.org URLs.
  - Use skill "web_watch" for ANY other recurring price tracking, multi-site deal hunting (e.g. AirPods across retailers), flight price tracking, product restocks, or general web/news alerts.
- Use action "research" when the user asks a ONE-OFF question that needs live web information right now (e.g. "find the best deal for AirPods Pro right now", "cheapest flights YVR to Tokyo in October", "compare current prices for X") without asking for ongoing monitoring. Put a clear, self-contained search brief in "query" (explicitly mentioning {default_region} / {default_currency} unless the user requested another region) and a brief status ack in "reply".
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
        prompt = (
            "You are a helpful personal shopping, travel, and research assistant replying in Discord.\n"
            f"Default region & currency: **{self.settings.default_region} ({self.settings.default_currency})**. "
            f"Unless the user explicitly asks for another country/currency, prioritize {self.settings.default_region}-based "
            f"websites/retailers (e.g. amazon.ca, bestbuy.ca, costco.ca, walmart.ca, apple.com/ca) and quote prices in "
            f"{self.settings.default_currency} — avoid US-only retailers/prices.\n"
            "Use web search (and fetch pages if helpful) to find accurate, up-to-date prices, deals, or facts.\n"
            "Do NOT modify any local files.\n"
            "Format your answer concisely in Discord-friendly markdown with clickable links `[Title](https://...)`, "
            "clear prices (with currency), retailer/airline names, and a quick recommendation of the best option.\n"
            "If live exact prices cannot be verified for a site (e.g. dynamic flight calendars), say so honestly "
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
            detail = stderr or stdout or f"exit code {proc.returncode}"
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
