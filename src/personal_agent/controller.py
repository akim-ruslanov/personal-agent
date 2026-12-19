"""Discord-agnostic workflow command parsing, action execution, and message formatting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from personal_agent.db import Database, Job, utc_now
from personal_agent.llm import ActionName, AgentDecision, LLMStatus
from personal_agent.skills import Skill, SkillRegistry

HELP_TEXT = (
    "**Personal Agent Commands**\n"
    "Just write in plain English! Examples:\n"
    "- *\"Find the best deal for AirPods Pro 2 in Canada right now\"* *(one-off live research)*\n"
    "- *\"Track AirPods Pro 2 across Best Buy, Amazon, and Costco every 6 hours under $250\"* *(web watcher)*\n"
    "- *\"Track YVR to Tokyo round-trip flights in October and alert me under $900\"* *(web watcher)*\n"
    "- *\"Watch Craigslist bikes in Seattle under $400 for new posts or price drops\"* *(Craigslist watcher)*\n\n"
    "**Quick commands (no LLM needed):**\n"
    "- `!status` — bot health, `agy` CLI status, and next scheduled run\n"
    "- `!jobs` — list all workflows\n"
    "- `!check [id]` — run a workflow now (defaults to this thread)\n"
    "- `!pause [id]` / `!resume [id]` — pause or resume a workflow\n"
    "- `!delete [id]` — delete a workflow and its tracked items\n"
    "- `!reset` — clear recent chat memory for this channel/thread"
)

_BANG_TO_ACTION: dict[str, ActionName] = {
    "!jobs": "list_jobs",
    "!check": "run_now",
    "!pause": "pause_job",
    "!resume": "resume_job",
    "!delete": "delete_job",
}

_LOCAL_COMMANDS = frozenset({"!help", "!status", "!reset"})


@dataclass(frozen=True)
class CreateJobSpec:
    skill: Skill
    name: str
    interval_minutes: int
    config: dict[str, Any]
    reply: str
    provider_note: str


@dataclass(frozen=True)
class ThreadAction:
    thread_id: int
    mode: Literal["archive", "archive_lock", "unarchive"]


@dataclass(frozen=True)
class ActionOutcome:
    reply: str
    run_job_id: int | None = None
    create_spec: CreateJobSpec | None = None
    research_query: str | None = None
    thread_action: ThreadAction | None = None


def chunk_text(text: str, limit: int = 1950) -> list[str]:
    """Split long replies cleanly on line boundaries under Discord's message limit."""
    if len(text) <= limit:
        return [text]

    chunks: list[str] = []
    current = ""
    for line in text.splitlines(keepends=True):
        if len(current) + len(line) > limit:
            if current:
                chunks.append(current)
                current = ""
            while len(line) > limit:
                chunks.append(line[:limit])
                line = line[limit:]
        current += line
    if current:
        chunks.append(current)
    return chunks


def format_provider_note(decision: AgentDecision) -> str:
    if not decision.provider:
        return ""
    return f"\n-# via {decision.provider}"


def parse_bang_command(
    content: str,
    thread_job_id: int | None,
) -> tuple[str | None, AgentDecision | None]:
    """Parse a `!` command into either a local meta-command or a canonical AgentDecision."""
    parts = content.split()
    cmd = parts[0].lower()
    arg = parts[1] if len(parts) > 1 else None

    if cmd in _LOCAL_COMMANDS:
        return cmd, None

    action = _BANG_TO_ACTION.get(cmd)
    if action is None:
        return None, AgentDecision(action="chat", reply="Unknown command. Try `!help`.")

    if action == "list_jobs":
        return None, AgentDecision(action="list_jobs")

    if arg is not None:
        cleaned_arg = arg.lstrip("#")
        if not cleaned_arg.isdigit() or int(cleaned_arg) <= 0:
            return None, AgentDecision(
                action="chat",
                reply=(
                    f"Invalid job ID `{arg}`. Use a positive numeric ID like `{cmd} 1` "
                    "or omit the ID inside a workflow thread."
                ),
            )
        target_id: int | None = int(cleaned_arg)
    else:
        target_id = thread_job_id

    if target_id is None:
        return None, AgentDecision(
            action="chat",
            reply="Specify a job ID (e.g. `!check 1`) or run this inside a workflow thread.",
        )

    return None, AgentDecision(action=action, job_id=target_id)


def format_jobs_list(db: Database, registry: SkillRegistry) -> str:
    jobs = db.list_jobs()
    if not jobs:
        return "No workflows yet. Tell me what you want to watch!"

    lines = ["**Active & Paused Workflows:**"]
    for job in jobs:
        status = "Active" if job.enabled else "Paused"
        skill = registry.get(job.skill)
        cfg = skill.format_config(job.config) if skill else str(job.config)
        thread_ref = f" — <#{job.thread_id}>" if job.thread_id else ""
        err_note = (
            f" (errors: {job.consecutive_failures}, last: `{job.last_error[:60]}`)"
            if job.last_error
            else ""
        )
        lines.append(
            f"- **#{job.id} {job.name}** [{status}, every {job.interval_minutes}m]{thread_ref}\n"
            f"  {cfg}{err_note}"
        )
    return "\n".join(lines)


def format_status(db: Database, llm_status: LLMStatus) -> str:
    llm_state = (
        f"ready (`{llm_status.model}`, `{llm_status.binary}`)"
        if llm_status.ready
        else f"binary not found (`{llm_status.binary}`)"
    )
    jobs = db.list_jobs()
    active_jobs = [j for j in jobs if j.enabled]
    paused_jobs = [j for j in jobs if not j.enabled]
    failing_jobs = [j for j in jobs if j.consecutive_failures > 0]

    next_run_text = "none scheduled"
    if active_jobs:
        soonest = min(active_jobs, key=lambda j: j.next_run_at)
        delta_secs = int((soonest.next_run_at - utc_now()).total_seconds())
        if delta_secs <= 0:
            rel = "due now"
        elif delta_secs < 60:
            rel = f"in {delta_secs}s"
        else:
            rel = f"in {delta_secs // 60}m"
        next_run_text = f"**#{soonest.id} {soonest.name}** {rel} (`{soonest.next_run_at.strftime('%H:%M UTC')}`)"

    lines = [
        "**Personal Agent Status**",
        f"- Antigravity CLI (`agy`): {llm_state}",
    ]
    if llm_status.browser is not None:
        browser = llm_status.browser
        if not browser.enabled:
            browser_state = "disabled"
        elif browser.ready:
            browser_state = f"ready (`{browser.binary}`, {browser.location}, {browser.currency})"
        else:
            browser_state = f"binary not found (`{browser.binary}`; falling back to web search)"
        lines.append(f"- Browser MCP (Playwright): {browser_state}")
    lines.extend(
        [
            f"- Workflows: **{len(active_jobs)}** active, **{len(paused_jobs)}** paused, **{len(failing_jobs)}** with errors",
            f"- Next run: {next_run_text}",
        ]
    )
    if failing_jobs:
        err_lines = [
            f"  - `#{j.id}` {j.name}: {j.consecutive_failures} failure(s) — `{(j.last_error or '')[:80]}`"
            for j in failing_jobs[:5]
        ]
        lines.append("- Recent errors:\n" + "\n".join(err_lines))
    return "\n".join(lines)


class WorkflowController:
    """Executes validated workflow decisions (from either `!` commands or the LLM)."""

    def __init__(
        self,
        *,
        db: Database,
        registry: SkillRegistry,
        default_interval_minutes: int,
    ) -> None:
        self.db = db
        self.registry = registry
        self.default_interval_minutes = default_interval_minutes

    def handle_decision(
        self,
        decision: AgentDecision,
        thread_job: Job | None,
    ) -> ActionOutcome:
        note = format_provider_note(decision)

        if decision.action == "chat":
            return ActionOutcome(reply=f"{decision.reply}{note}")

        if decision.action == "research":
            query = (decision.query or "").strip()
            if not query:
                return ActionOutcome(reply=f"{decision.reply}{note}")
            return ActionOutcome(reply=f"{decision.reply}{note}", research_query=query)

        if decision.action == "list_jobs":
            return ActionOutcome(reply=f"{format_jobs_list(self.db, self.registry)}{note}")

        if decision.action == "create_job":
            return self._prepare_create_job(decision, note)

        job_id = decision.job_id if decision.job_id is not None else (thread_job.id if thread_job else None)
        if job_id is None:
            return ActionOutcome(
                reply=(
                    "I wasn't sure which workflow you meant. Here are your current workflows:\n"
                    f"{format_jobs_list(self.db, self.registry)}{note}"
                )
            )

        job = self.db.get_job(job_id)
        if job is None:
            return ActionOutcome(reply=f"Couldn't find workflow `#{job_id}`.{note}")

        if decision.action == "pause_job":
            self.db.update_job(job.id, enabled=False)
            thread_action = (
                ThreadAction(thread_id=job.thread_id, mode="archive")
                if job.thread_id is not None
                else None
            )
            return ActionOutcome(
                reply=f"Paused **#{job.id} {job.name}**.{note}",
                thread_action=thread_action,
            )

        if decision.action == "resume_job":
            self.db.update_job(job.id, enabled=True)
            thread_action = (
                ThreadAction(thread_id=job.thread_id, mode="unarchive")
                if job.thread_id is not None
                else None
            )
            return ActionOutcome(
                reply=f"Resumed **#{job.id} {job.name}**.{note}",
                thread_action=thread_action,
            )

        if decision.action == "delete_job":
            self.db.delete_job(job.id)
            thread_action = None
            if job.thread_id is not None:
                self.db.clear_chat_history(job.thread_id)
                thread_action = ThreadAction(thread_id=job.thread_id, mode="archive_lock")
            return ActionOutcome(
                reply=f"Deleted **#{job.id} {job.name}** (and cleared its tracked data).{note}",
                thread_action=thread_action,
            )

        if decision.action == "run_now":
            return ActionOutcome(
                reply=f"Checking **#{job.id} {job.name}** now...{note}",
                run_job_id=job.id,
            )

        if decision.action == "update_job":
            return self._apply_update_job(job, decision, note)

        return ActionOutcome(reply=f"{decision.reply}{note}")

    def _prepare_create_job(self, decision: AgentDecision, note: str) -> ActionOutcome:
        if not decision.skill:
            return ActionOutcome(reply=f"{decision.reply}{note}")

        skill = self.registry.get(decision.skill)
        if skill is None:
            available = ", ".join(f"`{s.name}`" for s in self.registry.all_skills())
            return ActionOutcome(
                reply=f"Skill `{decision.skill}` isn't implemented yet. Available skills: {available}.{note}"
            )

        try:
            validated_config = skill.validate_config(decision.config or {})
        except ValueError as exc:
            return ActionOutcome(
                reply=f"I need a bit more detail to create that workflow: {exc}{note}"
            )

        job_name = (decision.name or f"{skill.name.title()} Watch").strip()[:80]
        interval = decision.interval_minutes or self.default_interval_minutes
        return ActionOutcome(
            reply="",
            create_spec=CreateJobSpec(
                skill=skill,
                name=job_name,
                interval_minutes=interval,
                config=validated_config,
                reply=decision.reply,
                provider_note=note,
            ),
        )

    def _apply_update_job(self, job: Job, decision: AgentDecision, note: str) -> ActionOutcome:
        skill = self.registry.get(job.skill)
        if skill is None:
            return ActionOutcome(reply=f"Skill `{job.skill}` is no longer available.{note}")

        merged = dict(job.config)
        if decision.config:
            for key, val in decision.config.items():
                if val is None:
                    merged.pop(key, None)
                else:
                    merged[key] = val

        try:
            validated = skill.validate_config(merged)
        except ValueError as exc:
            return ActionOutcome(reply=f"Invalid update: {exc}{note}")

        updated = self.db.update_job(
            job.id,
            name=decision.name or job.name,
            config=validated,
            interval_minutes=decision.interval_minutes,
        )
        assert updated is not None
        return ActionOutcome(
            reply=(
                f"Updated **#{updated.id} {updated.name}** (every {updated.interval_minutes} min).\n"
                f"{skill.format_config(updated.config)}{note}"
            )
        )

    def cleanup_deleted_thread(self, thread_id: int) -> Job | None:
        """Remove any workflow job and chat history bound to a deleted Discord thread."""
        job = self.db.get_job_by_thread(thread_id)
        if job is not None:
            self.db.delete_job(job.id)
        self.db.clear_chat_history(thread_id)
        return job
