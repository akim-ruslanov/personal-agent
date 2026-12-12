"""Thin Discord transport adapter: one thread per workflow, delegating logic to WorkflowController."""

from __future__ import annotations

import asyncio
import logging
from typing import Any
from urllib.parse import urlparse

import discord

from personal_agent.config import Settings
from personal_agent.controller import (
    HELP_TEXT,
    CreateJobSpec,
    ThreadAction,
    WorkflowController,
    chunk_text,
    format_status,
    parse_bang_command,
)
from personal_agent.db import Database, Job
from personal_agent.llm import AgentDecision, LLMError, LLMRouter
from personal_agent.scheduler import JobScheduler
from personal_agent.skills import Notification, SkillRegistry, SkillRunResult

logger = logging.getLogger(__name__)

MAX_NOTIFICATIONS_PER_RUN = 15
MAX_EMBEDS_PER_MESSAGE = 10
MAX_EMBED_CHARS_PER_MESSAGE = 5800

KIND_COLORS = {
    "new": discord.Color.green(),
    "price_change": discord.Color.orange(),
    "summary": discord.Color.blurple(),
    "info": discord.Color.light_grey(),
}

KIND_LABELS = {
    "new": "New Listing",
    "price_change": "Price Change",
    "summary": "Watcher Baseline",
    "info": "Update",
}


def _safe_embed_url(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = raw.strip()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        return None
    parsed = urlparse(cleaned)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return cleaned
    return None


def build_notification_embed(notification: Notification) -> discord.Embed:
    embed = discord.Embed(
        title=notification.title[:256],
        url=_safe_embed_url(notification.url),
        description=notification.description[:4000],
        color=KIND_COLORS.get(notification.kind, discord.Color.blurple()),
    )
    embed.set_author(name=KIND_LABELS.get(notification.kind, "Update"))
    return embed


def batch_notification_embeds(
    notifications: list[Notification],
    *,
    max_embeds: int = MAX_EMBEDS_PER_MESSAGE,
    max_total_chars: int = MAX_EMBED_CHARS_PER_MESSAGE,
) -> list[list[discord.Embed]]:
    """Group embeds so each Discord message stays within embed count and 6,000-char limits."""
    batches: list[list[discord.Embed]] = []
    current: list[discord.Embed] = []
    current_chars = 0
    for item in notifications:
        embed = build_notification_embed(item)
        embed_chars = len(embed)
        if current and (len(current) >= max_embeds or current_chars + embed_chars > max_total_chars):
            batches.append(current)
            current = []
            current_chars = 0
        current.append(embed)
        current_chars += embed_chars
    if current:
        batches.append(current)
    return batches


class PersonalAgentBot(discord.Client):
    def __init__(
        self,
        *,
        settings: Settings,
        db: Database,
        llm: LLMRouter,
        registry: SkillRegistry,
    ) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        super().__init__(intents=intents)

        self.settings = settings
        self.db = db
        self.llm = llm
        self.registry = registry
        self.controller = WorkflowController(
            db=db,
            registry=registry,
            default_interval_minutes=settings.default_interval_minutes,
        )
        self._channel_locks: dict[int, asyncio.Lock] = {}
        self.scheduler = JobScheduler(
            db=db,
            registry=registry,
            on_result=self._handle_job_result,
            on_error=self._handle_job_error,
            on_recovery=self._handle_job_recovery,
            poll_seconds=settings.scheduler_poll_seconds,
        )

    async def setup_hook(self) -> None:
        self.scheduler.start()

    async def close(self) -> None:
        await self.scheduler.stop()
        await self.llm.close()
        self.db.close()
        await super().close()

    async def on_ready(self) -> None:
        guild_names = [f"{g.name} ({g.id})" for g in self.guilds]
        logger.info(
            "Logged in to Discord as %s (id=%s) | guilds=%s | allowed_users=%s | allowed_channels=%s",
            self.user,
            getattr(self.user, "id", None),
            guild_names,
            sorted(self.settings.allowed_user_ids),
            sorted(self.settings.allowed_channel_ids) or "any",
        )

    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot:
            return
        if message.author.id not in self.settings.allowed_user_ids:
            logger.info(
                "Ignoring message from user %s (id=%s) — not in ALLOWED_USER_IDS=%s",
                message.author,
                message.author.id,
                sorted(self.settings.allowed_user_ids),
            )
            return

        content = self._extract_content(message)
        if not content:
            return

        thread_job = (
            self.db.get_job_by_thread(message.channel.id)
            if isinstance(message.channel, discord.Thread)
            else None
        )
        if not self._is_channel_allowed(message, thread_job):
            return

        logger.info("Received message from %s in channel %s: %r", message.author, message.channel.id, content[:120])

        if content.startswith("!"):
            local_cmd, decision = parse_bang_command(content, thread_job.id if thread_job else None)
            if local_cmd is not None:
                await self._handle_local_command(message, local_cmd)
                return
            assert decision is not None
            await self._dispatch_decision(message, decision, thread_job)
            return

        lock = self._channel_locks.setdefault(message.channel.id, asyncio.Lock())
        async with lock:
            async with message.channel.typing():
                decision = await self._ask_llm(message, content, thread_job)
                if decision is None:
                    return
                await self._dispatch_decision(message, decision, thread_job, user_text=content)

    def _extract_content(self, message: discord.Message) -> str:
        content = (message.content or "").strip()
        if not content:
            logger.info(
                "Ignoring empty message from %s in channel %s (check Message Content Intent).",
                message.author,
                message.channel.id,
            )
            return ""
        if self.user is not None:
            for mention in (f"<@{self.user.id}>", f"<@!{self.user.id}>"):
                if content.startswith(mention):
                    content = content[len(mention) :].strip()
                    break
        if not content:
            logger.info("Ignoring bare bot mention with no text from %s.", message.author)
        return content

    def _is_channel_allowed(self, message: discord.Message, thread_job: Job | None) -> bool:
        if thread_job is not None or not self.settings.allowed_channel_ids:
            return True
        parent_id = (
            message.channel.parent_id
            if isinstance(message.channel, discord.Thread)
            else message.channel.id
        )
        mentioned = self.user is not None and self.user in message.mentions
        if parent_id not in self.settings.allowed_channel_ids and not mentioned:
            logger.info(
                "Ignoring message in channel %s (not in ALLOWED_CHANNEL_IDS=%s).",
                parent_id,
                sorted(self.settings.allowed_channel_ids),
            )
            return False
        return True

    async def _handle_local_command(self, message: discord.Message, cmd: str) -> None:
        if cmd == "!help":
            await message.reply(HELP_TEXT)
            return
        if cmd == "!status":
            await message.reply(format_status(self.db, self.llm.status()))
            return
        if cmd == "!reset":
            cleared = self.db.clear_chat_history(message.channel.id)
            await message.reply(
                "Cleared chat history for this channel/thread. Your next message starts fresh."
                if cleared
                else "No chat history here yet — your next message starts fresh."
            )

    async def _ask_llm(
        self,
        message: discord.Message,
        content: str,
        thread_job: Job | None,
    ) -> AgentDecision | None:
        history = self.db.get_chat_history(
            message.channel.id,
            limit=self.settings.agy_history_limit,
        )
        thread_items = (
            list(self.db.get_seen_items(thread_job.id).values())
            if thread_job is not None
            else None
        )
        try:
            decision = await self.llm.decide(
                user_message=content,
                skill_descriptions=self.registry.build_prompt_descriptions(),
                jobs=self.db.list_jobs(),
                thread_job_id=thread_job.id if thread_job else None,
                history=history,
                thread_items=thread_items,
            )
        except LLMError as exc:
            await message.reply(f"I couldn't reach `agy` CLI right now:\n`{exc}`")
            return None

        return decision

    def _record_chat_turn(self, channel_id: int, user_text: str | None, model_text: str) -> None:
        if self.settings.agy_history_limit <= 0 or not user_text or not model_text.strip():
            return
        self.db.append_chat_turn(
            channel_id,
            user_text=user_text,
            model_text=model_text.strip(),
            max_messages=self.settings.agy_history_limit * 2,
        )

    async def _dispatch_decision(
        self,
        message: discord.Message,
        decision: AgentDecision,
        thread_job: Job | None,
        *,
        user_text: str | None = None,
    ) -> None:
        outcome = self.controller.handle_decision(decision, thread_job)

        if outcome.create_spec is not None:
            job = await self._create_job(message, outcome.create_spec)
            self._record_chat_turn(
                message.channel.id,
                user_text,
                f"Created workflow #{job.id} ({job.name}).",
            )
            return

        if outcome.thread_action is not None and outcome.thread_action.mode == "unarchive":
            await self._apply_thread_action(outcome.thread_action)

        if outcome.reply:
            await self._reply_chunked(message, outcome.reply)

        if outcome.thread_action is not None and outcome.thread_action.mode in {"archive", "archive_lock"}:
            await self._apply_thread_action(outcome.thread_action)

        if outcome.research_query is not None:
            await self._run_live_research(message, outcome.research_query, user_text=user_text)
            return

        deleted_current_thread = (
            decision.action == "delete_job"
            and outcome.thread_action is not None
            and outcome.thread_action.thread_id == message.channel.id
        )
        if not deleted_current_thread:
            self._record_chat_turn(message.channel.id, user_text, outcome.reply)

        if outcome.run_job_id is not None:
            if self.scheduler.is_job_running(outcome.run_job_id):
                await message.reply(f"Workflow `#{outcome.run_job_id}` is already running a check.")
                return
            result = await self.scheduler.run_job(outcome.run_job_id, force_notify_error=True)
            if result is not None and not result.notifications:
                await message.reply(f"No new alerts. ({result.summary})")

    async def _run_live_research(
        self,
        message: discord.Message,
        query: str,
        *,
        user_text: str | None,
    ) -> None:
        history = self.db.get_chat_history(
            message.channel.id,
            limit=self.settings.agy_history_limit,
        )
        try:
            answer = await self.llm.research(query=query, history=history)
        except LLMError as exc:
            await message.reply(f"Live research failed:\n`{exc}`")
            return

        if self.settings.agy_history_limit > 0:
            self.db.append_chat_turn(
                message.channel.id,
                user_text=user_text or query,
                model_text=answer,
                max_messages=self.settings.agy_history_limit * 2,
            )

        await self._reply_chunked(
            message,
            f"{answer}\n-# via {self.llm.provider_label} • live web research",
        )

    async def _create_job(self, message: discord.Message, spec: CreateJobSpec) -> Job:
        thread: discord.Thread | None = None
        parent_channel_id = message.channel.id

        if isinstance(message.channel, discord.TextChannel):
            thread = await self._create_workflow_thread(message, spec.name)
            parent_channel_id = message.channel.id
        elif isinstance(message.channel, discord.Thread) and isinstance(
            message.channel.parent, discord.TextChannel
        ):
            parent_channel_id = message.channel.parent.id
            thread = await self._create_workflow_thread(message.channel.parent, spec.name)

        job = self.db.create_job(
            name=spec.name,
            skill=spec.skill.name,
            config=spec.config,
            interval_minutes=spec.interval_minutes,
            channel_id=parent_channel_id,
            thread_id=thread.id if thread else None,
            run_immediately=False,
        )

        details = (
            f"{spec.reply}\n\n"
            f"**Workflow `#{job.id}` — {job.name}**\n"
            f"{spec.skill.format_config(job.config)}\n"
            f"Schedule: every **{job.interval_minutes} min** | "
            f"Reply in this thread anytime to pause, edit, check now, or delete.{spec.provider_note}"
        )

        if thread is not None:
            for chunk in chunk_text(details):
                await thread.send(chunk)
            if isinstance(message.channel, discord.Thread):
                await message.reply(f"Created new workflow thread: <#{thread.id}>")
        else:
            await self._reply_chunked(
                message,
                details + "\n-# Tip: run this in a server text channel to get a dedicated thread per workflow.",
            )

        # Trigger baseline scan in background so the channel lock & typing indicator release immediately.
        self.scheduler.trigger_job(job.id)
        return job

    async def on_raw_thread_delete(self, payload: discord.RawThreadDeleteEvent) -> None:
        deleted = self.controller.cleanup_deleted_thread(payload.thread_id)
        if deleted is not None:
            logger.info(
                "Discord thread %s was deleted; removed workflow #%s (%s) and its SQLite data.",
                payload.thread_id,
                deleted.id,
                deleted.name,
            )

    async def _apply_thread_action(self, action: ThreadAction) -> None:
        channel: Any = self.get_channel(action.thread_id)
        if channel is None:
            try:
                channel = await self.fetch_channel(action.thread_id)
            except discord.HTTPException:
                logger.warning("Could not fetch thread %s for action %s", action.thread_id, action.mode)
                return

        if not isinstance(channel, discord.Thread):
            return

        try:
            if action.mode == "unarchive":
                if channel.archived or channel.locked:
                    await channel.edit(archived=False, locked=False)
            elif action.mode == "archive":
                if not channel.archived:
                    await channel.edit(archived=True)
            elif action.mode == "archive_lock":
                if channel.archived and not channel.locked:
                    await channel.edit(archived=False)
                await channel.edit(locked=True, archived=True)
        except discord.HTTPException:
            logger.warning("Failed to %s thread %s", action.mode, action.thread_id, exc_info=True)

    async def _create_workflow_thread(
        self,
        target: discord.Message | discord.TextChannel,
        job_name: str,
    ) -> discord.Thread | None:
        thread_title = f"Watch: {job_name}"[:100]
        base_kwargs: dict[str, Any] = {"name": thread_title}
        if isinstance(target, discord.TextChannel):
            base_kwargs["type"] = discord.ChannelType.public_thread

        for kwargs in ({**base_kwargs, "auto_archive_duration": 10080}, base_kwargs):
            try:
                return await target.create_thread(**kwargs)
            except discord.HTTPException:
                continue

        logger.warning("Could not create thread on %s %s", type(target).__name__, target.id)
        return None

    async def _resolve_target_channel(self, job: Job) -> discord.abc.Messageable | None:
        target_id = job.thread_id or job.channel_id
        channel: Any = self.get_channel(target_id)
        if channel is None:
            try:
                channel = await self.fetch_channel(target_id)
            except discord.HTTPException:
                logger.warning("Could not fetch Discord channel/thread %s for job #%s", target_id, job.id)
                return None

        if isinstance(channel, discord.Thread) and channel.archived:
            try:
                await channel.edit(archived=False)
            except discord.HTTPException:
                logger.warning("Could not unarchive thread %s", channel.id)

        return channel if isinstance(channel, discord.abc.Messageable) else None

    async def _handle_job_result(self, job: Job, result: SkillRunResult) -> None:
        if not result.notifications:
            logger.info("Job #%s finished with no alerts (%s).", job.id, result.summary)
            return

        target = await self._resolve_target_channel(job)
        if target is None:
            logger.error("No reachable Discord destination for job #%s.", job.id)
            return

        to_send = result.notifications[:MAX_NOTIFICATIONS_PER_RUN]
        overflow = len(result.notifications) - len(to_send)

        for idx, embeds in enumerate(batch_notification_embeds(to_send)):
            content = (
                f"**{len(result.notifications)} update(s)** for **{job.name}**:"
                if idx == 0 and not result.baseline
                else None
            )
            await target.send(content=content, embeds=embeds)

        if overflow > 0:
            await target.send(f"...and **{overflow}** more matching update(s) (truncated to avoid spam).")

    async def _handle_job_error(self, job: Job, error: Exception, auto_paused: bool) -> None:
        target = await self._resolve_target_channel(job)
        if target is None:
            return
        if auto_paused:
            await target.send(
                f"Auto-paused **#{job.id} {job.name}** after **{job.consecutive_failures}** consecutive failures.\n"
                f"Last error: `{error}`\n"
                "Fix the issue or send `!resume` in this thread when ready to retry."
            )
        else:
            await target.send(
                f"Check failed for **#{job.id} {job.name}**: `{error}`\n"
                "-# Retrying with exponential backoff; I'll stay quiet until it recovers or auto-pauses."
            )

    async def _handle_job_recovery(self, job: Job, previous_failures: int) -> None:
        target = await self._resolve_target_channel(job)
        if target is not None:
            await target.send(
                f"Recovered **#{job.id} {job.name}** after {previous_failures} consecutive failure(s)."
            )

    async def _reply_chunked(self, message: discord.Message, text: str) -> None:
        for idx, chunk in enumerate(chunk_text(text)):
            if idx == 0:
                await message.reply(chunk)
            else:
                await message.channel.send(chunk)
