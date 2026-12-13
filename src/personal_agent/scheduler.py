"""Lightweight SQLite-backed asyncio scheduler with backoff and state-change alerts."""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable
from datetime import timedelta
from typing import Any

from personal_agent.db import Database, Job, utc_now
from personal_agent.skills import SkillRegistry, SkillRunResult

logger = logging.getLogger(__name__)

ResultHandler = Callable[[Job, SkillRunResult], Awaitable[None]]
ErrorHandler = Callable[[Job, Exception, bool], Awaitable[None]]
RecoveryHandler = Callable[[Job, int], Awaitable[None]]

MAX_BACKOFF_MINUTES = 24 * 60


def compute_backoff_minutes(interval_minutes: int, consecutive_failures: int) -> float:
    """Jittered exponential backoff capped at 24h."""
    exponent = max(0, min(consecutive_failures - 1, 4))
    base = min(interval_minutes * (2**exponent), MAX_BACKOFF_MINUTES)
    jitter = random.uniform(0.0, 0.2) * base
    return min(base + jitter, MAX_BACKOFF_MINUTES)


class JobScheduler:
    """Polls SQLite for due jobs and runs them without overlapping executions."""

    def __init__(
        self,
        *,
        db: Database,
        registry: SkillRegistry,
        on_result: ResultHandler,
        on_error: ErrorHandler | None = None,
        on_recovery: RecoveryHandler | None = None,
        poll_seconds: float = 15.0,
        max_consecutive_failures: int = 5,
    ) -> None:
        self.db = db
        self.registry = registry
        self.on_result = on_result
        self.on_error = on_error
        self.on_recovery = on_recovery
        self.poll_seconds = max(2.0, poll_seconds)
        self.max_consecutive_failures = max(1, max_consecutive_failures)

        self._loop_task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._running_jobs: set[int] = set()
        self._job_tasks: set[asyncio.Task[Any]] = set()

    def start(self) -> None:
        if self._loop_task is not None and not self._loop_task.done():
            return
        self._stop_event.clear()
        self._loop_task = asyncio.create_task(self._loop(), name="job-scheduler")
        logger.info("Job scheduler started (poll interval %.1fs).", self.poll_seconds)

    async def stop(self) -> None:
        self._stop_event.set()
        tasks_to_cancel: list[asyncio.Task[Any]] = []
        if self._loop_task is not None:
            tasks_to_cancel.append(self._loop_task)
            self._loop_task = None
        tasks_to_cancel.extend(self._job_tasks)

        for task in tasks_to_cancel:
            if not task.done():
                task.cancel()
        if tasks_to_cancel:
            await asyncio.gather(*tasks_to_cancel, return_exceptions=True)

        self._job_tasks.clear()
        self._running_jobs.clear()
        logger.info("Job scheduler stopped.")

    def trigger_job(self, job_id: int) -> bool:
        """Schedule a job run in the background without blocking the caller."""
        if job_id in self._running_jobs:
            return False
        self._running_jobs.add(job_id)
        task = asyncio.create_task(
            self._run_reserved_job(job_id),
            name=f"job-run-{job_id}",
        )
        self._job_tasks.add(task)
        task.add_done_callback(self._job_tasks.discard)
        return True

    async def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                for job in self.db.get_due_jobs():
                    self.trigger_job(job.id)
            except Exception:
                logger.exception("Error polling due jobs.")

            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.poll_seconds)
            except asyncio.TimeoutError:
                continue

    def is_job_running(self, job_id: int) -> bool:
        return job_id in self._running_jobs

    async def run_job(
        self,
        job_id: int,
        *,
        force_notify_error: bool = False,
    ) -> SkillRunResult | None:
        if job_id in self._running_jobs:
            logger.info("Job %s is already running; skipping duplicate trigger.", job_id)
            return None
        self._running_jobs.add(job_id)
        return await self._run_reserved_job(job_id, force_notify_error=force_notify_error)

    async def _run_reserved_job(
        self,
        job_id: int,
        *,
        force_notify_error: bool = False,
    ) -> SkillRunResult | None:
        try:
            job = self.db.get_job(job_id)
            if job is None:
                return None

            prev_failures = job.consecutive_failures
            was_enabled = job.enabled
            skill = self.registry.get(job.skill)
            if skill is None:
                await self._record_failure(
                    job,
                    RuntimeError(f"Unknown skill: {job.skill}"),
                    force_notify_error=force_notify_error,
                )
                return None

            logger.info("Running job #%s (%s) via skill '%s'.", job.id, job.name, job.skill)
            result = await skill.run(job, self.db)
            updated = self.db.mark_job_run(
                job.id,
                error=None,
                mark_initialized=True,
            )
            if updated is None:
                logger.info("Job #%s was deleted while running; skipping notifications.", job.id)
                return None
            if was_enabled and not updated.enabled:
                logger.info("Job #%s was paused while running; skipping notifications.", job.id)
                return result

            try:
                if prev_failures > 0 and self.on_recovery is not None:
                    await self.on_recovery(updated, prev_failures)
                await self.on_result(updated, result)
            except Exception:
                logger.exception("Failed to deliver notifications for job #%s.", updated.id)
            return result
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Job #%s failed.", job_id)
            current = self.db.get_job(job_id)
            if current is not None:
                await self._record_failure(current, exc, force_notify_error=force_notify_error)
            return None
        finally:
            self._running_jobs.discard(job_id)

    async def _record_failure(
        self,
        job: Job,
        exc: Exception,
        *,
        force_notify_error: bool = False,
    ) -> None:
        new_failures = job.consecutive_failures + 1
        auto_paused = new_failures >= self.max_consecutive_failures
        now = utc_now()
        backoff_mins = compute_backoff_minutes(job.interval_minutes, new_failures)
        next_run = now + timedelta(minutes=backoff_mins)

        updated = self.db.mark_job_run(
            job.id,
            error=str(exc),
            ran_at=now,
            next_run_at=next_run,
            disable=auto_paused,
        )
        final_job = updated or job

        # Alert on state transitions (first failure / auto-pause) or explicit manual checks.
        should_notify = force_notify_error or new_failures == 1 or auto_paused
        if should_notify and self.on_error is not None:
            try:
                await self.on_error(final_job, exc, auto_paused)
            except Exception:
                logger.exception("Failed to deliver error notification for job #%s.", final_job.id)
        else:
            logger.info(
                "Suppressing repeat error alert for job #%s (failure %s/%s; next retry in %.1f min).",
                final_job.id,
                new_failures,
                self.max_consecutive_failures,
                backoff_mins,
            )
