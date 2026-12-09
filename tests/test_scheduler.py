"""Tests for the SQLite-backed job scheduler, backoff/auto-pause, and recovery."""

import pytest

from personal_agent.bot import build_notification_embed
from personal_agent.db import Database, Job
from personal_agent.scheduler import JobScheduler, compute_backoff_minutes
from personal_agent.skills import Notification, SkillRegistry, SkillRunResult


class _DummySkill:
    name = "dummy"
    prompt_spec = "Dummy skill"

    def __init__(self) -> None:
        self.should_fail = False

    def validate_config(self, config: dict) -> dict:
        return config

    def format_config(self, config: dict) -> str:
        return "dummy"

    async def run(self, job: Job, db: Database) -> SkillRunResult:
        if self.should_fail:
            raise RuntimeError("transient network error")
        return SkillRunResult(
            notifications=[Notification(title="Ping", description="Updated", kind="new")],
            summary="1 ping",
            total_checked=1,
        )


def test_compute_backoff_minutes_grows_and_caps() -> None:
    b1 = compute_backoff_minutes(30, 1)
    b2 = compute_backoff_minutes(30, 2)
    b5 = compute_backoff_minutes(30, 5)
    assert 30 <= b1 <= 36
    assert 60 <= b2 <= 72
    assert 480 <= b5 <= 576
    assert compute_backoff_minutes(1000, 10) == 24 * 60


@pytest.mark.asyncio
async def test_scheduler_runs_job_and_marks_initialized() -> None:
    db = Database(":memory:")
    try:
        registry = SkillRegistry()
        registry.register(_DummySkill())
        delivered: list[tuple[int, int]] = []

        async def on_result(job: Job, result: SkillRunResult) -> None:
            delivered.append((job.id, len(result.notifications)))

        job = db.create_job(
            name="Test Job",
            skill="dummy",
            config={},
            interval_minutes=15,
            channel_id=10,
            thread_id=20,
            run_immediately=True,
        )

        scheduler = JobScheduler(db=db, registry=registry, on_result=on_result)
        res = await scheduler.run_job(job.id)
        assert res is not None
        assert delivered == [(job.id, 1)]

        refreshed = db.get_job(job.id)
        assert refreshed is not None
        assert refreshed.initialized is True
        assert refreshed.last_error is None
        assert refreshed.consecutive_failures == 0

        embed = build_notification_embed(res.notifications[0])
        assert embed.title == "Ping"
    finally:
        db.close()


@pytest.mark.asyncio
async def test_scheduler_state_change_alerts_autopause_and_recovery() -> None:
    db = Database(":memory:")
    try:
        skill = _DummySkill()
        skill.should_fail = True
        registry = SkillRegistry()
        registry.register(skill)

        results: list[int] = []
        errors: list[tuple[int, bool]] = []
        recoveries: list[tuple[int, int]] = []

        async def on_result(job: Job, result: SkillRunResult) -> None:
            results.append(job.id)

        async def on_error(job: Job, exc: Exception, auto_paused: bool) -> None:
            errors.append((job.consecutive_failures, auto_paused))

        async def on_recovery(job: Job, prev_failures: int) -> None:
            recoveries.append((job.id, prev_failures))

        job = db.create_job(
            name="Flaky Watch",
            skill="dummy",
            config={},
            interval_minutes=15,
            channel_id=10,
            thread_id=20,
            run_immediately=True,
        )

        scheduler = JobScheduler(
            db=db,
            registry=registry,
            on_result=on_result,
            on_error=on_error,
            on_recovery=on_recovery,
            max_consecutive_failures=3,
        )

        # Failure 1 -> alerts (entering error state)
        await scheduler.run_job(job.id)
        assert errors == [(1, False)]

        # Failure 2 -> suppressed (already in error state)
        await scheduler.run_job(job.id)
        assert errors == [(1, False)]
        mid = db.get_job(job.id)
        assert mid is not None and mid.enabled is True and mid.consecutive_failures == 2

        # Failure 3 -> alerts AND auto-pauses
        await scheduler.run_job(job.id)
        assert errors == [(1, False), (3, True)]
        paused = db.get_job(job.id)
        assert paused is not None and paused.enabled is False and paused.consecutive_failures == 3

        # Recovery after 2 failures (before auto-pause): re-enable resets counter, so test recovery directly
        job2 = db.create_job(
            name="Recovering Watch",
            skill="dummy",
            config={},
            interval_minutes=15,
            channel_id=10,
            thread_id=21,
            run_immediately=True,
        )
        await scheduler.run_job(job2.id)
        skill.should_fail = False
        await scheduler.run_job(job2.id)
        assert recoveries == [(job2.id, 1)]
        recovered = db.get_job(job2.id)
        assert recovered is not None and recovered.consecutive_failures == 0 and recovered.last_error is None

        # Non-blocking trigger_job schedules background task and deduplicates concurrent triggers
        assert scheduler.trigger_job(job2.id) is True
        assert scheduler.trigger_job(job2.id) is False
        await scheduler.stop()
    finally:
        db.close()
