"""SQLite persistence for scheduled workflow jobs, tracked items, and chat sessions."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def isoformat_utc(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return dt.astimezone(timezone.utc).isoformat()


def parse_utc(raw: str | None) -> datetime | None:
    if not raw:
        return None
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


@dataclass
class Job:
    id: int
    name: str
    skill: str
    config: dict[str, Any]
    interval_minutes: int
    channel_id: int
    thread_id: int | None
    enabled: bool
    initialized: bool
    next_run_at: datetime
    last_run_at: datetime | None
    last_error: str | None
    created_at: datetime
    updated_at: datetime
    consecutive_failures: int = 0


@dataclass(frozen=True)
class SeenItemInput:
    item_key: str
    title: str
    url: str
    price: float | None
    location: str | None = None
    extra: dict[str, Any] | None = None


@dataclass(frozen=True)
class ChatMessage:
    role: str  # "user" | "model"
    content: str


@dataclass
class SeenItem:
    job_id: int
    item_key: str
    title: str
    url: str
    price: float | None
    location: str | None
    first_seen_at: datetime
    last_seen_at: datetime
    extra: dict[str, Any]


class Database:
    """Simple synchronous SQLite store (fast enough for single-user personal agent)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._conn.execute("PRAGMA journal_mode = WAL;")
        self._init_schema()

    def close(self) -> None:
        self._conn.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS jobs (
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
                consecutive_failures INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_jobs_due
                ON jobs (enabled, next_run_at);

            CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_thread
                ON jobs (thread_id)
                WHERE thread_id IS NOT NULL;

            CREATE TABLE IF NOT EXISTS seen_items (
                job_id INTEGER NOT NULL,
                item_key TEXT NOT NULL,
                title TEXT NOT NULL,
                url TEXT NOT NULL,
                price REAL,
                location TEXT,
                extra_json TEXT NOT NULL DEFAULT '{}',
                first_seen_at TEXT NOT NULL,
                last_seen_at TEXT NOT NULL,
                PRIMARY KEY (job_id, item_key),
                FOREIGN KEY (job_id) REFERENCES jobs (id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                channel_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_chat_messages_channel
                ON chat_messages (channel_id, id DESC);
            """
        )
        self._conn.commit()
        self._migrate_schema()

    def _migrate_schema(self) -> None:
        cols = {
            str(row["name"])
            for row in self._conn.execute("PRAGMA table_info(jobs)").fetchall()
        }
        if "consecutive_failures" not in cols:
            self._conn.execute(
                "ALTER TABLE jobs ADD COLUMN consecutive_failures INTEGER NOT NULL DEFAULT 0"
            )
            self._conn.commit()

    def _row_to_job(self, row: sqlite3.Row) -> Job:
        return Job(
            id=int(row["id"]),
            name=str(row["name"]),
            skill=str(row["skill"]),
            config=json.loads(row["config_json"]),
            interval_minutes=int(row["interval_minutes"]),
            channel_id=int(row["channel_id"]),
            thread_id=int(row["thread_id"]) if row["thread_id"] is not None else None,
            enabled=bool(row["enabled"]),
            initialized=bool(row["initialized"]),
            next_run_at=parse_utc(row["next_run_at"]) or utc_now(),
            last_run_at=parse_utc(row["last_run_at"]),
            last_error=row["last_error"],
            created_at=parse_utc(row["created_at"]) or utc_now(),
            updated_at=parse_utc(row["updated_at"]) or utc_now(),
            consecutive_failures=int(row["consecutive_failures"]),
        )

    def _row_to_seen_item(self, row: sqlite3.Row) -> SeenItem:
        return SeenItem(
            job_id=int(row["job_id"]),
            item_key=str(row["item_key"]),
            title=str(row["title"]),
            url=str(row["url"]),
            price=float(row["price"]) if row["price"] is not None else None,
            location=row["location"],
            first_seen_at=parse_utc(row["first_seen_at"]) or utc_now(),
            last_seen_at=parse_utc(row["last_seen_at"]) or utc_now(),
            extra=json.loads(row["extra_json"] or "{}"),
        )

    def create_job(
        self,
        *,
        name: str,
        skill: str,
        config: dict[str, Any],
        interval_minutes: int,
        channel_id: int,
        thread_id: int | None = None,
        run_immediately: bool = False,
    ) -> Job:
        now = utc_now()
        interval = max(5, int(interval_minutes))
        next_run = now if run_immediately else now + timedelta(minutes=interval)

        cursor = self._conn.execute(
            """
            INSERT INTO jobs (
                name, skill, config_json, interval_minutes,
                channel_id, thread_id, enabled, initialized,
                next_run_at, last_run_at, last_error, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, 1, 0, ?, NULL, NULL, ?, ?)
            """,
            (
                name,
                skill,
                json.dumps(config, sort_keys=True),
                interval,
                channel_id,
                thread_id,
                isoformat_utc(next_run),
                isoformat_utc(now),
                isoformat_utc(now),
            ),
        )
        self._conn.commit()
        job = self.get_job(int(cursor.lastrowid))
        assert job is not None
        return job

    def get_job(self, job_id: int) -> Job | None:
        row = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._row_to_job(row) if row else None

    def get_job_by_thread(self, thread_id: int) -> Job | None:
        row = self._conn.execute("SELECT * FROM jobs WHERE thread_id = ?", (thread_id,)).fetchone()
        return self._row_to_job(row) if row else None

    def list_jobs(self, *, only_enabled: bool = False) -> list[Job]:
        if only_enabled:
            rows = self._conn.execute(
                "SELECT * FROM jobs WHERE enabled = 1 ORDER BY id ASC"
            ).fetchall()
        else:
            rows = self._conn.execute("SELECT * FROM jobs ORDER BY id ASC").fetchall()
        return [self._row_to_job(r) for r in rows]

    def get_due_jobs(self, now: datetime | None = None) -> list[Job]:
        cutoff = isoformat_utc(now or utc_now())
        rows = self._conn.execute(
            """
            SELECT * FROM jobs
            WHERE enabled = 1 AND next_run_at <= ?
            ORDER BY next_run_at ASC
            """,
            (cutoff,),
        ).fetchall()
        return [self._row_to_job(r) for r in rows]

    def update_job(
        self,
        job_id: int,
        *,
        name: str | None = None,
        config: dict[str, Any] | None = None,
        interval_minutes: int | None = None,
        thread_id: int | None = None,
        enabled: bool | None = None,
    ) -> Job | None:
        current = self.get_job(job_id)
        if current is None:
            return None

        new_name = name if name is not None else current.name
        new_config = config if config is not None else current.config
        new_interval = max(5, int(interval_minutes)) if interval_minutes is not None else current.interval_minutes
        new_thread_id = thread_id if thread_id is not None else current.thread_id
        new_enabled = enabled if enabled is not None else current.enabled

        now = utc_now()
        next_run = current.next_run_at
        consecutive_failures = current.consecutive_failures
        last_error = current.last_error

        resuming = enabled is True and not current.enabled
        fixing_failing_config = config is not None and current.consecutive_failures > 0
        if resuming or fixing_failing_config:
            consecutive_failures = 0
            last_error = None
            next_run = now

        if interval_minutes is not None and not resuming:
            next_run = now + timedelta(minutes=new_interval)

        self._conn.execute(
            """
            UPDATE jobs
            SET name = ?, config_json = ?, interval_minutes = ?,
                thread_id = ?, enabled = ?, next_run_at = ?,
                consecutive_failures = ?, last_error = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                new_name,
                json.dumps(new_config, sort_keys=True),
                new_interval,
                new_thread_id,
                1 if new_enabled else 0,
                isoformat_utc(next_run),
                consecutive_failures,
                last_error,
                isoformat_utc(now),
                job_id,
            ),
        )
        self._conn.commit()
        return self.get_job(job_id)

    def mark_job_run(
        self,
        job_id: int,
        *,
        error: str | None = None,
        mark_initialized: bool = False,
        ran_at: datetime | None = None,
        next_run_at: datetime | None = None,
        disable: bool = False,
    ) -> Job | None:
        job = self.get_job(job_id)
        if job is None:
            return None

        now = ran_at or utc_now()
        scheduled_next = next_run_at or (now + timedelta(minutes=job.interval_minutes))
        initialized = 1 if (job.initialized or mark_initialized) else 0
        consecutive_failures = 0 if error is None else job.consecutive_failures + 1
        enabled = 0 if disable else (1 if job.enabled else 0)

        self._conn.execute(
            """
            UPDATE jobs
            SET last_run_at = ?, next_run_at = ?, last_error = ?,
                consecutive_failures = ?, enabled = ?,
                initialized = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                isoformat_utc(now),
                isoformat_utc(scheduled_next),
                error,
                consecutive_failures,
                enabled,
                initialized,
                isoformat_utc(now),
                job_id,
            ),
        )
        self._conn.commit()
        return self.get_job(job_id)

    def delete_job(self, job_id: int) -> bool:
        cursor = self._conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
        self._conn.commit()
        return cursor.rowcount > 0

    def get_seen_items(self, job_id: int) -> dict[str, SeenItem]:
        rows = self._conn.execute(
            "SELECT * FROM seen_items WHERE job_id = ?",
            (job_id,),
        ).fetchall()
        return {str(r["item_key"]): self._row_to_seen_item(r) for r in rows}

    def upsert_seen_items(
        self,
        *,
        job_id: int,
        items: Iterable[SeenItemInput],
        seen_at: datetime | None = None,
    ) -> int:
        ts = isoformat_utc(seen_at or utc_now())
        rows = [
            (
                job_id,
                item.item_key,
                item.title,
                item.url,
                item.price,
                item.location,
                json.dumps(item.extra or {}, sort_keys=True),
                ts,
                ts,
            )
            for item in items
        ]
        if not rows:
            return 0
        self._conn.executemany(
            """
            INSERT INTO seen_items (
                job_id, item_key, title, url, price, location, extra_json,
                first_seen_at, last_seen_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(job_id, item_key) DO UPDATE SET
                title = excluded.title,
                url = excluded.url,
                price = excluded.price,
                location = excluded.location,
                extra_json = excluded.extra_json,
                last_seen_at = excluded.last_seen_at
            """,
            rows,
        )
        self._conn.commit()
        return len(rows)

    def get_chat_history(self, channel_id: int, limit: int = 12) -> list[ChatMessage]:
        if limit <= 0:
            return []
        rows = self._conn.execute(
            """
            SELECT role, content FROM chat_messages
            WHERE channel_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (channel_id, limit),
        ).fetchall()
        return [ChatMessage(role=str(r["role"]), content=str(r["content"])) for r in reversed(rows)]

    def append_chat_turn(
        self,
        channel_id: int,
        user_text: str,
        model_text: str,
        *,
        max_messages: int = 24,
    ) -> None:
        ts = isoformat_utc(utc_now())
        self._conn.executemany(
            """
            INSERT INTO chat_messages (channel_id, role, content, created_at)
            VALUES (?, ?, ?, ?)
            """,
            [
                (channel_id, "user", user_text, ts),
                (channel_id, "model", model_text, ts),
            ],
        )
        if max_messages > 0:
            self._conn.execute(
                """
                DELETE FROM chat_messages
                WHERE channel_id = ?
                  AND id NOT IN (
                      SELECT id FROM chat_messages
                      WHERE channel_id = ?
                      ORDER BY id DESC
                      LIMIT ?
                  )
                """,
                (channel_id, channel_id, max_messages),
            )
        self._conn.commit()

    def clear_chat_history(self, channel_id: int) -> bool:
        cursor = self._conn.execute(
            "DELETE FROM chat_messages WHERE channel_id = ?",
            (channel_id,),
        )
        self._conn.commit()
        return cursor.rowcount > 0
