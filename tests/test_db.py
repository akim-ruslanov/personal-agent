"""Tests for SQLite persistence, schema migration, and batched upserts."""

import sqlite3
from datetime import timedelta

from personal_agent.db import Database, SeenItemInput, utc_now


def test_job_lifecycle_and_thread_lookup() -> None:
    db = Database(":memory:")
    try:
        job = db.create_job(
            name="Seattle Bikes",
            skill="craigslist",
            config={"subdomain": "seattle", "category": "bia", "max_price": 400},
            interval_minutes=30,
            channel_id=111,
            thread_id=222,
            run_immediately=True,
        )
        assert job.id == 1
        assert job.enabled is True
        assert job.initialized is False
        assert job.consecutive_failures == 0
        assert db.get_job_by_thread(222) == job

        due = db.get_due_jobs(now=utc_now() + timedelta(seconds=1))
        assert [j.id for j in due] == [job.id]

        ran = db.mark_job_run(job.id, mark_initialized=True)
        assert ran is not None
        assert ran.initialized is True
        assert ran.last_run_at is not None
        assert db.get_due_jobs(now=utc_now()) == []

        # Simulate auto-pause with errors, then resume + change interval together
        failed = db.mark_job_run(job.id, error="503", disable=True)
        assert failed is not None and failed.enabled is False and failed.consecutive_failures == 1

        resumed = db.update_job(job.id, enabled=True, interval_minutes=15)
        assert resumed is not None
        assert resumed.enabled is True
        assert resumed.interval_minutes == 15
        assert resumed.consecutive_failures == 0
        assert resumed.last_error is None

        # Simulate failing job whose config is fixed -> clears failure state
        failing = db.mark_job_run(job.id, error="404")
        assert failing is not None and failing.consecutive_failures == 1
        fixed = db.update_job(job.id, config={"subdomain": "seattle", "category": "sss"})
        assert fixed is not None and fixed.consecutive_failures == 0 and fixed.last_error is None

        count = db.upsert_seen_items(
            job_id=job.id,
            items=[
                SeenItemInput(
                    item_key="cl:12345678",
                    title="Road Bike",
                    url="https://seattle.craigslist.org/see/bik/d/road-bike/12345678.html",
                    price=350.0,
                    location="Capitol Hill",
                ),
                SeenItemInput(
                    item_key="cl:87654321",
                    title="Gravel Bike",
                    url="https://seattle.craigslist.org/see/bik/d/gravel-bike/87654321.html",
                    price=390.0,
                    location="Ballard",
                ),
            ],
        )
        assert count == 2
        seen = db.get_seen_items(job.id)
        assert set(seen.keys()) == {"cl:12345678", "cl:87654321"}
        assert seen["cl:12345678"].price == 350.0

        assert db.delete_job(job.id) is True
        assert db.get_job(job.id) is None
        assert db.get_seen_items(job.id) == {}

        assert db.get_chat_history(999) == []
        db.append_chat_turn(999, "hello", "hi there", max_messages=4)
        db.append_chat_turn(999, "second", "reply 2", max_messages=4)
        db.append_chat_turn(999, "third", "reply 3", max_messages=4)
        history = db.get_chat_history(999, limit=10)
        assert [(m.role, m.content) for m in history] == [
            ("user", "second"),
            ("model", "reply 2"),
            ("user", "third"),
            ("model", "reply 3"),
        ]
        assert db.clear_chat_history(999) is True
        assert db.get_chat_history(999) == []
    finally:
        db.close()


def test_schema_migration_adds_consecutive_failures(tmp_path) -> None:
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            skill TEXT NOT NULL,
            config_json TEXT NOT NULL,
            interval_minutes INTEGER NOT NULL DEFAULT 30,
            channel_id INTEGER NOT NULL,
            thread_id INTEGER,
            enabled INTEGER NOT NULL DEFAULT 1,
            initialized INTEGER NOT NULL DEFAULT 0,
            next_run_at TEXT NOT NULL,
            last_run_at TEXT,
            last_error TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        INSERT INTO jobs (name, skill, config_json, interval_minutes, channel_id, next_run_at, created_at, updated_at)
        VALUES ('Legacy', 'craigslist', '{}', 30, 1, '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00');
        """
    )
    conn.commit()
    conn.close()

    db = Database(db_path)
    try:
        job = db.get_job(1)
        assert job is not None
        assert job.consecutive_failures == 0
    finally:
        db.close()
