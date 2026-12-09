"""Antigravity CLI (`agy`) backend using headless JSON mode + SQLite multi-turn history."""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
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


def _format_exception(exc: Exception) -> str:
    msg = str(exc).strip()
    return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the decision JSON object from `agy --output-format json` or raw model text."""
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


def _unwrap_envelope(parsed: dict[str, Any]) -> dict[str, Any]:
    """Unwrap `agy --output-format json` envelope fields (`structured_output`, `response`, `result`)."""
    if "action" in parsed:
        return parsed

    structured = parsed.get("structured_output")
    if isinstance(structured, dict):
        return structured

    for field in ("response", "result"):
        inner = parsed.get(field)
        if isinstance(inner, str) and inner.strip():
            return extract_json_object(inner)

    status = str(parsed.get("status") or "").upper()
    if status and status not in {"SUCCESS", "OK"}:
        detail = parsed.get("error") or parsed.get("message") or status
        raise RuntimeError(f"agy returned status={status}: {detail}")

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
Do NOT run shell commands, call tools, or inspect local files; answer strictly from the context below.

Return schema:
{{
  "action": {actions_union},
  "skill": "string or null (required for create_job)",
  "name": "short human-readable thread/job title or null",
  "interval_minutes": integer or null (minimum 5, default {default_interval_minutes}),
  "config": object or null (skill-specific config for create_job, or partial fields to update for update_job),
  "job_id": integer or null (for update_job, pause_job, resume_job, delete_job, run_now),
  "reply": "helpful response to show the user (markdown links allowed)"
}}

Rules:
- If the user asks to watch/track/monitor something supported by a skill, use action "create_job".
- If the user asks to show, filter, compare, or analyze listings already tracked in current_thread_tracked_listings, use action "chat" and put the formatted analysis/list directly in "reply".
- If essential details are genuinely missing (e.g. no Craigslist area/city and no URL), use action "chat" and ask one concise clarifying question.
- If current_thread_job_id is set and the user says things like "pause this", "change max price to 300", "check now", or "delete", set job_id to current_thread_job_id.
- Never invent unsupported skills. If the user asks for a workflow not yet implemented, use action "chat" and explain what skills exist.
- Keep "name" short (under 70 characters) because it is used as the Discord thread title.

Available skills:
{skill_descriptions}

Current context:
{context_block}

{history_block}Latest user message:
{user_message}
"""


class LLMRouter:
    """Invokes local Antigravity CLI (`agy`) in headless JSON print mode."""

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
            history=history,
            thread_items=thread_items,
        )

        try:
            stdout = await self._run_agy(prompt)
            raw = extract_json_object(stdout)
        except Exception as exc:
            detail = _format_exception(exc)
            logger.error("agy CLI call failed: %s", detail, exc_info=True)
            raise LLMError(f"agy CLI failed: {detail}") from exc

        model_label = self.settings.agy_model or "default"
        return self._parse_decision(raw, provider=f"agy ({model_label})")

    async def _run_agy(self, prompt: str) -> str:
        timeout_secs = max(5, int(self.settings.agy_timeout_seconds))
        cmd = [
            self.settings.agy_bin,
            "-p",
            prompt,
            "--output-format",
            "json",
            "--mode",
            "plan",
            "--disable-slash-commands",
            "--print-timeout",
            f"{timeout_secs}s",
        ]
        if self.settings.agy_model:
            cmd.extend(["--model", self.settings.agy_model])
        if self.settings.agy_effort:
            cmd.extend(["--effort", self.settings.agy_effort])

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(),
                timeout=self.settings.agy_timeout_seconds + 10.0,
            )
        except asyncio.TimeoutError as exc:
            proc.kill()
            partial_out, partial_err = await proc.communicate()
            detail = (
                partial_err.decode("utf-8", errors="replace").strip()
                or partial_out.decode("utf-8", errors="replace").strip()
            )
            suffix = f" | output: {detail[:300]}" if detail else ""
            raise TimeoutError(
                f"agy CLI timed out after {self.settings.agy_timeout_seconds:.0f}s{suffix}"
            ) from exc

        stdout = stdout_bytes.decode("utf-8", errors="replace").strip()
        stderr = stderr_bytes.decode("utf-8", errors="replace").strip()

        if proc.returncode != 0:
            detail = stderr or stdout or f"exit code {proc.returncode}"
            raise RuntimeError(f"exited with {proc.returncode}: {detail[:300]}")

        return stdout

    def _parse_decision(self, raw: dict[str, Any], *, provider: str) -> AgentDecision:
        raw_action = str(raw.get("action", "chat")).strip()
        action: ActionName = raw_action if raw_action in VALID_ACTIONS else "chat"  # type: ignore[assignment]

        reply = str(raw.get("reply") or "").strip() or "Done."
        interval = raw.get("interval_minutes")
        job_id = raw.get("job_id")
        config = raw.get("config")
        skill = raw.get("skill")
        name = raw.get("name")

        return AgentDecision(
            action=action,
            reply=reply,
            provider=provider,
            skill=str(skill).strip().lower() if skill else None,
            name=str(name).strip() if name else None,
            interval_minutes=max(5, int(interval)) if interval is not None else None,
            config=config if isinstance(config, dict) else None,
            job_id=int(job_id) if job_id is not None else None,
        )
