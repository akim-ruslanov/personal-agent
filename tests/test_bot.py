"""Tests for Discord bot dispatch behavior and chat history recording."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from personal_agent.bot import PersonalAgentBot
from personal_agent.config import Settings
from personal_agent.db import Database
from personal_agent.llm import AgentDecision, LLMRouter
from personal_agent.skills import create_default_registry


@dataclass
class _FakeChannel:
    id: int
    sent: list[str] = field(default_factory=list)

    async def send(self, content: str = "", **_: Any) -> None:
        self.sent.append(content)


@dataclass
class _FakeMessage:
    channel: _FakeChannel
    replies: list[str] = field(default_factory=list)

    async def reply(self, content: str = "", **_: Any) -> None:
        self.replies.append(content)


def _make_bot(db: Database) -> PersonalAgentBot:
    settings = Settings(discord_bot_token="test", allowed_user_ids={1}, agy_history_limit=12)
    llm = LLMRouter(settings)
    registry = create_default_registry()
    return PersonalAgentBot(settings=settings, db=db, llm=llm, registry=registry)


@pytest.mark.asyncio
async def test_dispatch_records_actual_validation_error_in_chat_history() -> None:
    db = Database(":memory:")
    try:
        bot = _make_bot(db)
        msg = _FakeMessage(channel=_FakeChannel(id=500))

        # LLM optimistically claims it created a job, but config is missing subdomain/url
        decision = AgentDecision(
            action="create_job",
            skill="craigslist",
            config={"max_price": 400},
            reply="Created your bike watcher!",
        )
        await bot._dispatch_decision(msg, decision, thread_job=None, user_text="watch bikes under $400")  # type: ignore[arg-type]

        assert len(msg.replies) == 1
        assert "I need a bit more detail" in msg.replies[0]

        history = db.get_chat_history(500)
        assert len(history) == 2
        assert history[0].role == "user" and history[0].content == "watch bikes under $400"
        assert history[1].role == "model"
        assert "I need a bit more detail" in history[1].content
        assert "Created your bike watcher!" not in history[1].content
    finally:
        db.close()


@pytest.mark.asyncio
async def test_dispatch_delete_job_in_thread_does_not_repopulate_cleared_chat_history() -> None:
    db = Database(":memory:")
    try:
        bot = _make_bot(db)
        job = db.create_job(
            name="Seattle Bikes",
            skill="craigslist",
            config={"subdomain": "seattle", "category": "bia"},
            interval_minutes=30,
            channel_id=100,
            thread_id=600,
        )
        db.append_chat_turn(600, "earlier", "response")

        async def noop_thread_action(_action: Any) -> None:
            return

        bot._apply_thread_action = noop_thread_action  # type: ignore[method-assign]
        msg = _FakeMessage(channel=_FakeChannel(id=600))
        decision = AgentDecision(action="delete_job", job_id=job.id, reply="Deleting.")

        await bot._dispatch_decision(msg, decision, thread_job=job, user_text="delete this")  # type: ignore[arg-type]

        assert db.get_job(job.id) is None
        assert db.get_chat_history(600) == []
    finally:
        db.close()
