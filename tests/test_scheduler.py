"""Tests for the SQLite-backed job scheduler, backoff/auto-pause, and recovery."""

import pytest

from personal_agent.bot import batch_notification_embeds, build_notification_embed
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
        assert scheduler.is_job_running(job2.id) is True
        assert scheduler.trigger_job(job2.id) is False
        await scheduler.stop()
        assert scheduler.is_job_running(job2.id) is False
    finally:
        db.close()


@pytest.mark.asyncio
async def test_manual_check_always_notifies_on_repeat_failures() -> None:
    db = Database(":memory:")
    try:
        skill = _DummySkill()
        skill.should_fail = True
        registry = SkillRegistry()
        registry.register(skill)
        errors: list[int] = []

        async def on_result(job: Job, result: SkillRunResult) -> None:
            return

        async def on_error(job: Job, exc: Exception, auto_paused: bool) -> None:
            errors.append(job.consecutive_failures)

        job = db.create_job(
            name="Manual Check Error",
            skill="dummy",
            config={},
            interval_minutes=15,
            channel_id=10,
            thread_id=22,
        )
        scheduler = JobScheduler(
            db=db,
            registry=registry,
            on_result=on_result,
            on_error=on_error,
            max_consecutive_failures=5,
        )

        # Scheduled failure 1 notifies; scheduled failure 2 is suppressed
        await scheduler.run_job(job.id)
        await scheduler.run_job(job.id)
        assert errors == [1]

        # Manual check (force_notify_error=True) still notifies on failure 3
        await scheduler.run_job(job.id, force_notify_error=True)
        assert errors == [1, 3]
    finally:
        db.close()


@pytest.mark.asyncio
async def test_scheduler_skips_notifications_when_deleted_or_paused_mid_run() -> None:
    class _MutatingSkill(_DummySkill):
        def __init__(self, action: str) -> None:
            super().__init__()
            self.action = action

        async def run(self, job: Job, db: Database) -> SkillRunResult:
            if self.action == "delete":
                db.delete_job(job.id)
            elif self.action == "pause":
                db.update_job(job.id, enabled=False)
            return await super().run(job, db)

    db = Database(":memory:")
    try:
        delivered: list[int] = []

        async def on_result(job: Job, result: SkillRunResult) -> None:
            delivered.append(job.id)

        # Deleted mid-run -> returns None and does not call on_result
        del_registry = SkillRegistry()
        del_registry.register(_MutatingSkill("delete"))
        del_job = db.create_job(
            name="Deleted Mid-Run",
            skill="dummy",
            config={},
            interval_minutes=15,
            channel_id=10,
            thread_id=30,
        )
        del_scheduler = JobScheduler(db=db, registry=del_registry, on_result=on_result)
        assert await del_scheduler.run_job(del_job.id) is None
        assert delivered == []

        # Paused mid-run -> does not call on_result (avoids unarchiving thread)
        pause_registry = SkillRegistry()
        pause_registry.register(_MutatingSkill("pause"))
        pause_job = db.create_job(
            name="Paused Mid-Run",
            skill="dummy",
            config={},
            interval_minutes=15,
            channel_id=10,
            thread_id=31,
        )
        pause_scheduler = JobScheduler(db=db, registry=pause_registry, on_result=on_result)
        assert await pause_scheduler.run_job(pause_job.id) is not None
        assert delivered == []
    finally:
        db.close()


@pytest.mark.asyncio
async def test_scheduler_isolates_delivery_errors_from_job_failure_state() -> None:
    db = Database(":memory:")
    try:
        skill = _DummySkill()
        registry = SkillRegistry()
        registry.register(skill)
        error_calls: list[int] = []

        async def failing_on_result(job: Job, result: SkillRunResult) -> None:
            raise RuntimeError("discord 502")

        async def failing_on_error(job: Job, exc: Exception, auto_paused: bool) -> None:
            error_calls.append(job.id)
            raise RuntimeError("discord still down")

        job = db.create_job(
            name="Delivery Error Test",
            skill="dummy",
            config={},
            interval_minutes=15,
            channel_id=10,
            thread_id=40,
        )
        scheduler = JobScheduler(
            db=db,
            registry=registry,
            on_result=failing_on_result,
            on_error=failing_on_error,
        )

        # Delivery failure after successful skill run must NOT mark job as failing
        res = await scheduler.run_job(job.id)
        assert res is not None
        refreshed = db.get_job(job.id)
        assert refreshed is not None
        assert refreshed.initialized is True
        assert refreshed.consecutive_failures == 0
        assert error_calls == []

        # Delivery failure inside on_error must not crash run_job
        skill.should_fail = True
        assert await scheduler.run_job(job.id) is None
        assert error_calls == [job.id]
    finally:
        db.close()


def test_batch_notification_embeds_respects_char_and_url_limits() -> None:
    notifications = [
        Notification(
            title=f"Deal {i}",
            description="x" * 2500,
            kind="new",
            url="javascript:alert(1)" if i == 0 else f"https://example.com/{i}",
        )
        for i in range(4)
    ]
    batches = batch_notification_embeds(notifications)
    assert len(batches) == 2
    assert all(len(batch) <= 10 for batch in batches)
    assert all(sum(len(e) for e in batch) <= 6000 for batch in batches)
    assert batches[0][0].url is None
    assert batches[0][1].url == "https://example.com/1"
