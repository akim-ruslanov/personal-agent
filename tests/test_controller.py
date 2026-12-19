"""Tests for WorkflowController, unified bang-command parsing, formatting, and chunking."""

from personal_agent.controller import (
    ThreadAction,
    WorkflowController,
    chunk_text,
    format_status,
    parse_bang_command,
)
from personal_agent.db import Database, SeenItemInput
from personal_agent.llm import AgentDecision, LLMStatus
from personal_agent.skills import create_default_registry


def test_parse_bang_command_maps_to_local_or_decision() -> None:
    assert parse_bang_command("!help", None) == ("!help", None)
    assert parse_bang_command("!status", None) == ("!status", None)
    assert parse_bang_command("!reset", 5) == ("!reset", None)

    cmd, decision = parse_bang_command("!jobs", None)
    assert cmd is None and decision is not None and decision.action == "list_jobs"

    cmd, decision = parse_bang_command("!pause 7", None)
    assert cmd is None and decision is not None
    assert decision.action == "pause_job" and decision.job_id == 7

    cmd, decision = parse_bang_command("!check", thread_job_id=3)
    assert cmd is None and decision is not None
    assert decision.action == "run_now" and decision.job_id == 3

    cmd, decision = parse_bang_command("!pause", thread_job_id=None)
    assert cmd is None and decision is not None
    assert decision.action == "chat" and "Specify a job ID" in decision.reply

    # `#`-prefixed job IDs target the specified job, not the current thread's job
    cmd, decision = parse_bang_command("!delete #5", thread_job_id=3)
    assert cmd is None and decision is not None
    assert decision.action == "delete_job" and decision.job_id == 5

    # Invalid arguments inside a workflow thread must not fall back to deleting/mutating the thread's job
    cmd, decision = parse_bang_command("!delete foo", thread_job_id=3)
    assert cmd is None and decision is not None
    assert decision.action == "chat" and "Invalid job ID" in decision.reply

    cmd, decision = parse_bang_command("!pause 0", thread_job_id=3)
    assert cmd is None and decision is not None
    assert decision.action == "chat" and "Invalid job ID" in decision.reply


def test_controller_unified_workflow_actions_and_formatting() -> None:
    db = Database(":memory:")
    try:
        registry = create_default_registry()
        controller = WorkflowController(db=db, registry=registry, default_interval_minutes=30)

        # Create job spec validation
        create_outcome = controller.handle_decision(
            AgentDecision(
                action="create_job",
                skill="craigslist",
                name="Vancouver Rentals",
                interval_minutes=20,
                config={"subdomain": "vancouver", "category": "apa", "max_price": 2600},
                reply="Created watcher.",
                provider="agy (default)",
            ),
            thread_job=None,
        )
        assert create_outcome.create_spec is not None
        assert create_outcome.create_spec.interval_minutes == 20
        assert create_outcome.create_spec.config["subdomain"] == "vancouver"

        job = db.create_job(
            name=create_outcome.create_spec.name,
            skill=create_outcome.create_spec.skill.name,
            config=create_outcome.create_spec.config,
            interval_minutes=create_outcome.create_spec.interval_minutes,
            channel_id=100,
            thread_id=200,
        )

        # Update config inside thread
        update_outcome = controller.handle_decision(
            AgentDecision(
                action="update_job",
                config={"max_price": 2400},
                interval_minutes=15,
            ),
            thread_job=job,
        )
        assert "Updated" in update_outcome.reply
        updated = db.get_job(job.id)
        assert updated is not None and updated.config["max_price"] == 2400 and updated.interval_minutes == 15

        # Pause, Resume, Run Now, Status, Delete via same path
        pause_out = controller.handle_decision(AgentDecision(action="pause_job"), thread_job=updated)
        assert "Paused" in pause_out.reply
        assert pause_out.thread_action == ThreadAction(thread_id=200, mode="archive")
        assert db.get_job(job.id).enabled is False  # type: ignore[union-attr]

        resume_out = controller.handle_decision(AgentDecision(action="resume_job"), thread_job=updated)
        assert "Resumed" in resume_out.reply
        assert resume_out.thread_action == ThreadAction(thread_id=200, mode="unarchive")
        assert db.get_job(job.id).enabled is True  # type: ignore[union-attr]

        run_out = controller.handle_decision(AgentDecision(action="run_now"), thread_job=updated)
        assert run_out.run_job_id == job.id

        from personal_agent.browser import BrowserMCPStatus

        status_text = format_status(
            db,
            LLMStatus(
                model="flash",
                ready=True,
                binary="/usr/local/bin/agy",
                browser=BrowserMCPStatus(
                    enabled=True,
                    ready=True,
                    binary="/usr/local/bin/playwright-mcp",
                    location="Vancouver, BC, Canada (V6B 1A1)",
                    currency="CAD",
                ),
            ),
        )
        assert "Antigravity CLI" in status_text
        assert "Browser MCP (Playwright): ready" in status_text
        assert "Vancouver, BC, Canada (V6B 1A1)" in status_text
        assert "flash" in status_text
        assert "**1** active" in status_text

        db.upsert_seen_items(
            job_id=job.id,
            items=[SeenItemInput(item_key="cl:1", title="Test", url="https://vancouver.craigslist.org/1.html", price=2000.0)],
        )
        db.append_chat_turn(200, "hi", "hello")

        del_out = controller.handle_decision(AgentDecision(action="delete_job"), thread_job=updated)
        assert "Deleted" in del_out.reply
        assert del_out.thread_action == ThreadAction(thread_id=200, mode="archive_lock")
        assert db.get_job(job.id) is None
        assert db.get_seen_items(job.id) == {}
        assert db.get_chat_history(200) == []

        # Manual Discord thread deletion cleans up job, seen_items, and chat_messages
        job2 = db.create_job(
            name="Manual Thread Delete Test",
            skill="craigslist",
            config={"subdomain": "vancouver", "category": "apa"},
            interval_minutes=30,
            channel_id=100,
            thread_id=300,
        )
        db.upsert_seen_items(
            job_id=job2.id,
            items=[SeenItemInput(item_key="cl:2", title="Test 2", url="https://vancouver.craigslist.org/2.html", price=2100.0)],
        )
        db.append_chat_turn(300, "hello", "world")
        removed = controller.cleanup_deleted_thread(300)
        assert removed is not None and removed.id == job2.id
        assert db.get_job(job2.id) is None
        assert db.get_seen_items(job2.id) == {}
        assert db.get_chat_history(300) == []

        # One-off research action forwards research_query
        research_out = controller.handle_decision(
            AgentDecision(
                action="research",
                query="best deal for AirPods Pro 2 in Canada",
                reply="Searching across retailers...",
                provider="agy (default)",
            ),
            thread_job=None,
        )
        assert research_out.research_query == "best deal for AirPods Pro 2 in Canada"
        assert "Searching across retailers" in research_out.reply
    finally:
        db.close()


def test_chunk_text_splits_on_lines_and_long_lines() -> None:
    short = "hello"
    assert chunk_text(short, limit=10) == ["hello"]

    multi = "line1\nline2\nline3\n"
    chunks = chunk_text(multi, limit=12)
    assert "".join(chunks) == multi
    assert all(len(c) <= 12 for c in chunks)

    giant = "x" * 25
    giant_chunks = chunk_text(giant, limit=10)
    assert giant_chunks == ["x" * 10, "x" * 10, "x" * 5]
