"""Prompt construction, JSON decision extraction, and LLMRouter over Gemini ACP."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

from personal_agent.acp import AcpStatus, AcpTransportError, GeminiAcpClient
from personal_agent.config import Settings
from personal_agent.db import Job, SeenItem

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
    """Raised when Gemini CLI ACP communication or decision parsing fails."""


@dataclass(frozen=True)
class AgentDecision:
    action: ActionName
    reply: str = "Done."
    provider: str | None = None
    session_id: str | None = None
    resumed: bool = False
    skill: str | None = None
    name: str | None = None
    interval_minutes: int | None = None
    config: dict[str, Any] | None = None
    job_id: int | None = None


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the first valid JSON object from raw text or markdown using stdlib raw_decode."""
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
            if "response" in parsed and "action" not in parsed and isinstance(parsed["response"], str):
                return extract_json_object(parsed["response"])
            return parsed
        pos = idx + 1

    raise ValueError(f"Could not find a valid JSON object in response: {cleaned[:200]!r}")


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


def build_system_prompt(
    *,
    skill_descriptions: str,
    jobs: list[Job],
    thread_job_id: int | None,
    default_interval_minutes: int,
    thread_items: list[SeenItem] | None = None,
) -> str:
    actions_union = " | ".join(f'"{a}"' for a in get_args(ActionName))
    context_block = _format_context_block(
        jobs=jobs,
        thread_job_id=thread_job_id,
        thread_items=thread_items,
    )
    return f"""You are a concise personal workflow agent controlled via Discord.
Your job is to interpret the user's message and return ONLY a single valid JSON object (no prose outside JSON).
Do NOT call external tools or inspect local files; answer strictly using the context provided below.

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
"""


def build_followup_prompt(
    *,
    jobs: list[Job],
    thread_job_id: int | None,
    user_message: str,
    thread_items: list[SeenItem] | None = None,
) -> str:
    """Compact turn prompt when continuing an active ACP session."""
    context_block = _format_context_block(
        jobs=jobs,
        thread_job_id=thread_job_id,
        thread_items=thread_items,
    )
    return (
        f"Updated live context:\n{context_block}\n\n"
        f"Remember: reply with ONLY a single valid JSON object matching the action schema (no tool calls).\n\n"
        f"User message:\n{user_message}"
    )


class LLMRouter:
    """Routes Discord messages through a persistent Gemini CLI ACP server."""

    def __init__(self, settings: Settings, cwd: str | Path | None = None) -> None:
        self.settings = settings
        self._acp = GeminiAcpClient(settings, cwd=cwd)

    async def close(self) -> None:
        await self._acp.close()

    async def close_session(self, session_id: str) -> None:
        await self._acp.close_session(session_id)

    def status(self) -> AcpStatus:
        return self._acp.status()

    async def decide(
        self,
        *,
        user_message: str,
        skill_descriptions: str,
        jobs: list[Job],
        thread_job_id: int | None = None,
        session_id: str | None = None,
        thread_items: list[SeenItem] | None = None,
    ) -> AgentDecision:
        model_label = self.settings.gemini_cli_model or "auto"
        provider = f"gemini-acp ({model_label})"

        last_exc: Exception | None = None
        current_session_id = session_id

        for attempt in range(2):
            gen_used = self._acp.generation
            try:
                active_sid, resumed = await self._acp.ensure_session(current_session_id)
                gen_used = self._acp.generation
                if resumed:
                    prompt_text = build_followup_prompt(
                        jobs=jobs,
                        thread_job_id=thread_job_id,
                        user_message=user_message,
                        thread_items=thread_items,
                    )
                else:
                    system_prompt = build_system_prompt(
                        skill_descriptions=skill_descriptions,
                        jobs=jobs,
                        thread_job_id=thread_job_id,
                        default_interval_minutes=self.settings.default_interval_minutes,
                        thread_items=thread_items,
                    )
                    prompt_text = f"{system_prompt}\n\nUser message:\n{user_message}"

                response_text = await self._acp.prompt(active_sid, prompt_text)
                raw = extract_json_object(response_text)
                return self._parse_decision(
                    raw,
                    provider=provider,
                    session_id=active_sid,
                    resumed=resumed,
                )
            except Exception as exc:
                last_exc = exc
                is_transport_crash = isinstance(
                    exc, (AcpTransportError, BrokenPipeError, ConnectionResetError)
                ) or (
                    not self._acp.is_running
                    and not isinstance(exc, (FileNotFoundError, PermissionError))
                )
                if attempt == 0 and is_transport_crash:
                    logger.warning(
                        "Gemini ACP process crashed/disconnected (%s); restarting and retrying once.",
                        exc,
                    )
                    await self._acp.restart_if_generation(gen_used)
                    current_session_id = None
                    continue
                break

        logger.error("Gemini ACP failed: %s", last_exc)
        raise LLMError(f"Gemini CLI failed: {last_exc}") from last_exc

    def _parse_decision(
        self,
        raw: dict[str, Any],
        *,
        provider: str,
        session_id: str | None,
        resumed: bool,
    ) -> AgentDecision:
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
            session_id=session_id,
            resumed=resumed,
            skill=str(skill).strip().lower() if skill else None,
            name=str(name).strip() if name else None,
            interval_minutes=max(5, int(interval)) if interval is not None else None,
            config=config if isinstance(config, dict) else None,
            job_id=int(job_id) if job_id is not None else None,
        )
