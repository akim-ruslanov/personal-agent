"""Direct Gemini REST API client (via httpx) with native JSON mode and multi-turn history."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Literal, get_args

import httpx

from personal_agent.config import Settings
from personal_agent.db import ChatMessage, Job, SeenItem

logger = logging.getLogger(__name__)

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"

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
    """Raised when the Gemini API request or response parsing fails."""


@dataclass(frozen=True)
class LLMStatus:
    model: str
    ready: bool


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


def _extract_gemini_text(body: dict[str, Any]) -> str:
    candidates = body.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        block_reason = (body.get("promptFeedback") or {}).get("blockReason")
        raise ValueError(f"Gemini returned no candidates (blockReason={block_reason!r})")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    texts = [str(p["text"]) for p in parts if isinstance(p, dict) and isinstance(p.get("text"), str)]
    combined = "".join(texts).strip()
    if not combined:
        raise ValueError("Gemini returned an empty response")
    return combined


class LLMRouter:
    """Calls the Gemini REST API directly using httpx."""

    def __init__(
        self,
        settings: Settings,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings
        self._external_client = http_client is not None
        self._client = http_client or httpx.AsyncClient(timeout=settings.gemini_timeout_seconds)

    async def close(self) -> None:
        if not self._external_client:
            await self._client.aclose()

    def status(self) -> LLMStatus:
        return LLMStatus(
            model=self.settings.gemini_model,
            ready=bool(self.settings.gemini_api_key),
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
        if not self.settings.gemini_api_key:
            raise LLMError("GEMINI_API_KEY is not configured.")

        system_prompt = build_system_prompt(
            skill_descriptions=skill_descriptions,
            jobs=jobs,
            thread_job_id=thread_job_id,
            default_interval_minutes=self.settings.default_interval_minutes,
            thread_items=thread_items,
        )

        contents: list[dict[str, Any]] = [
            {
                "role": "model" if msg.role == "model" else "user",
                "parts": [{"text": msg.content}],
            }
            for msg in (history or [])
        ]
        contents.append({"role": "user", "parts": [{"text": user_message}]})

        url = f"{GEMINI_API_BASE}/models/{self.settings.gemini_model}:generateContent"
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }

        try:
            response = await self._client.post(
                url,
                headers={
                    "x-goog-api-key": self.settings.gemini_api_key,
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=self.settings.gemini_timeout_seconds,
            )
            if response.is_error:
                detail = self._extract_error_detail(response)
                raise RuntimeError(f"HTTP {response.status_code}: {detail}")
            text = _extract_gemini_text(response.json())
            raw = extract_json_object(text)
        except Exception as exc:
            logger.error("Gemini API call failed: %s", exc)
            raise LLMError(f"Gemini API failed: {exc}") from exc

        return self._parse_decision(raw, provider=self.settings.gemini_model)

    @staticmethod
    def _extract_error_detail(response: httpx.Response) -> str:
        try:
            body = response.json()
            err = body.get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"])
        except Exception:
            pass
        return response.text[:300].strip() or "unknown error"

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
