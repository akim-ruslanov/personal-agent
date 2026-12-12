"""Tests for chunked replies during workflow creation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from personal_agent.bot import PersonalAgentBot
from personal_agent.config import Settings
from personal_agent.controller import CreateJobSpec
from personal_agent.db import Database
from personal_agent.llm import LLMRouter
from personal_agent.skills import create_default_registry


@dataclass
class _FakeChannel:
    id: int
    sent: list[str] = field(default_factory=list)

    async def send(self, content: str = "", **_: Any) -> None:
        assert len(content) <= 2000
        self.sent.append(content)


@dataclass
class _FakeMessage:
    channel: _FakeChannel
    replies: list[str] = field(default_factory=list)

    async def reply(self, content: str = "", **_: Any) -> None:
        assert len(content) <= 2000
        self.replies.append(content)


@pytest.mark.asyncio
async def test_create_job_chunks_long_intro_reply_and_triggers_baseline() -> None:
    db = Database(":memory:")
    try:
        settings = Settings(discord_bot_token="test", allowed_user_ids={1})
        bot = PersonalAgentBot(
            settings=settings,
            db=db,
            llm=LLMRouter(settings),
            registry=create_default_registry(),
        )
        triggered: list[int] = []
        bot.scheduler.trigger_job = lambda job_id: (triggered.append(job_id) or True)  # type: ignore[method-assign]

        skill = bot.registry.get("craigslist")
        assert skill is not None
        spec = CreateJobSpec(
            skill=skill,
            name="Long Reply Watch",
            interval_minutes=30,
            config=skill.validate_config({"subdomain": "seattle", "category": "bia"}),
            reply="x" * 2500,
            provider_note="",
        )
        msg = _FakeMessage(channel=_FakeChannel(id=700))

        await bot._create_job(msg, spec)  # type: ignore[arg-type]

        assert len(msg.replies) == 1
        assert len(msg.channel.sent) >= 1
        assert all(len(c) <= 1950 for c in msg.replies + msg.channel.sent)
        assert len(triggered) == 1
    finally:
        db.close()
