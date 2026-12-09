"""Persistent JSON-RPC (NDJSON) client for `gemini --acp`."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from personal_agent.config import Settings

logger = logging.getLogger(__name__)


class AcpTransportError(RuntimeError):
    """Raised when the persistent Gemini ACP subprocess disconnects or stops."""


@dataclass(frozen=True)
class AcpStatus:
    running: bool
    pid: int | None
    active_sessions: int


class GeminiAcpClient:
    """Manages one long-lived `gemini --acp` subprocess with per-channel sessions."""

    def __init__(self, settings: Settings, cwd: str | Path | None = None) -> None:
        self.settings = settings
        self.cwd = str(Path(cwd or os.getcwd()).resolve())

        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._start_lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()
        self._generation = 0
        self._next_id = 1
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._chunk_buffers: dict[str, list[str]] = {}
        self._active_sessions: set[str] = set()

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    @property
    def generation(self) -> int:
        return self._generation

    def status(self) -> AcpStatus:
        return AcpStatus(
            running=self.is_running,
            pid=self._proc.pid if self.is_running and self._proc is not None else None,
            active_sessions=len(self._active_sessions),
        )

    async def ensure_started(self) -> None:
        async with self._start_lock:
            if self.is_running:
                return
            await self._start_unlocked()

    async def restart_if_generation(self, expected_generation: int) -> None:
        """Restart only if another coroutine hasn't already restarted the process."""
        async with self._start_lock:
            if self._generation != expected_generation and self.is_running:
                return
            await self._cleanup_process()

    async def close(self) -> None:
        async with self._start_lock:
            await self._cleanup_process()

    async def _start_unlocked(self) -> None:
        await self._cleanup_process()

        cmd = [
            self.settings.gemini_cli_bin,
            "--acp",
            "--skip-trust",
            "--approval-mode",
            "plan",
        ]
        if self.settings.gemini_cli_model:
            cmd.extend(["-m", self.settings.gemini_cli_model])

        logger.info("Starting persistent Gemini ACP server: %s", " ".join(cmd))
        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=self.cwd,
            limit=10 * 1024 * 1024,
        )
        self._generation += 1
        self._reader_task = asyncio.create_task(self._read_stdout_loop(), name="gemini-acp-stdout")
        self._stderr_task = asyncio.create_task(self._read_stderr_loop(), name="gemini-acp-stderr")

        try:
            await self._request(
                "initialize",
                {
                    "protocolVersion": 1,
                    "clientCapabilities": {},
                    "clientInfo": {"name": "personal-agent", "version": "0.1.0"},
                },
                timeout=self.settings.gemini_cli_timeout_seconds,
            )
        except Exception:
            await self._cleanup_process()
            raise

        logger.info("Gemini ACP server initialized (pid=%s).", self._proc.pid)

    async def _cleanup_process(self) -> None:
        proc = self._proc
        self._proc = None
        self._active_sessions.clear()
        self._chunk_buffers.clear()

        for fut in list(self._pending.values()):
            if not fut.done():
                fut.set_exception(AcpTransportError("Gemini ACP server stopped."))
        self._pending.clear()

        for task in (self._reader_task, self._stderr_task):
            if task is not None and not task.done():
                task.cancel()
        self._reader_task = None
        self._stderr_task = None

        if proc is not None and proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()

    async def _send_json(self, payload: dict[str, Any]) -> None:
        if not self.is_running or self._proc is None or self._proc.stdin is None:
            raise AcpTransportError("Gemini ACP process is not running.")
        data = (json.dumps(payload) + "\n").encode("utf-8")
        async with self._write_lock:
            self._proc.stdin.write(data)
            await self._proc.stdin.drain()

    async def _request(self, method: str, params: dict[str, Any], *, timeout: float) -> Any:
        req_id = self._next_id
        self._next_id += 1
        fut: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._pending[req_id] = fut

        try:
            await self._send_json({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
            return await asyncio.wait_for(fut, timeout=timeout)
        except asyncio.TimeoutError as exc:
            raise TimeoutError(f"Gemini ACP `{method}` timed out after {timeout}s") from exc
        finally:
            self._pending.pop(req_id, None)

    async def _read_stdout_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            while raw_line := await self._proc.stdout.readline():
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    logger.debug("Ignoring non-JSON line from Gemini ACP stdout: %s", line[:200])
                    continue
                await self._handle_incoming(msg)
        except asyncio.CancelledError:
            return
        except Exception:
            logger.exception("Error reading Gemini ACP stdout.")
        finally:
            for fut in list(self._pending.values()):
                if not fut.done():
                    fut.set_exception(AcpTransportError("Gemini ACP process exited unexpectedly."))
            self._pending.clear()
            self._active_sessions.clear()

    async def _read_stderr_loop(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        try:
            while raw_line := await self._proc.stderr.readline():
                line = raw_line.decode("utf-8", errors="replace").strip()
                if line:
                    logger.debug("[gemini-acp stderr] %s", line)
        except asyncio.CancelledError:
            return

    async def _handle_incoming(self, msg: dict[str, Any]) -> None:
        if "id" in msg and "method" not in msg:
            fut = self._pending.pop(msg["id"], None)
            if fut is not None and not fut.done():
                err = msg.get("error")
                if err is not None:
                    err_msg = err.get("message") if isinstance(err, dict) else str(err)
                    fut.set_exception(RuntimeError(f"ACP error: {err_msg}"))
                else:
                    fut.set_result(msg.get("result"))
            return

        method = msg.get("method")
        params = msg.get("params") or {}

        if method == "session/update" and isinstance(params, dict):
            self._record_session_update(params)
            return

        if "id" in msg and method:
            req_id = msg["id"]
            if method == "session/request_permission":
                await self._send_json(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"outcome": {"outcome": "cancelled"}},
                    }
                )
            else:
                await self._send_json(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32601, "message": f"Unsupported client method: {method}"},
                    }
                )

    def _record_session_update(self, params: dict[str, Any]) -> None:
        sid = params.get("sessionId")
        update = params.get("update")
        if not isinstance(sid, str) or not isinstance(update, dict):
            return
        if update.get("sessionUpdate") != "agent_message_chunk":
            return
        meta = update.get("_meta")
        if isinstance(meta, dict) and meta.get("reset"):
            self._chunk_buffers[sid] = []
        content = update.get("content")
        if isinstance(content, dict) and content.get("type") == "text":
            text = content.get("text")
            if isinstance(text, str):
                self._chunk_buffers.setdefault(sid, []).append(text)

    async def ensure_session(self, saved_session_id: str | None) -> tuple[str, bool]:
        """Return (session_id, is_existing_session) for an active ACP session."""
        await self.ensure_started()

        if saved_session_id and saved_session_id in self._active_sessions:
            return saved_session_id, True

        if saved_session_id:
            try:
                await self._request(
                    "session/load",
                    {"sessionId": saved_session_id, "cwd": self.cwd, "mcpServers": []},
                    timeout=self.settings.gemini_cli_timeout_seconds,
                )
                self._active_sessions.add(saved_session_id)
                return saved_session_id, True
            except Exception as exc:
                logger.info(
                    "Saved ACP session %s not found on disk (%s); creating a fresh session.",
                    saved_session_id,
                    exc,
                )

        result = await self._request(
            "session/new",
            {"cwd": self.cwd, "mcpServers": []},
            timeout=self.settings.gemini_cli_timeout_seconds,
        )
        session_id = str(result["sessionId"])
        self._active_sessions.add(session_id)
        return session_id, False

    async def cancel_session(self, session_id: str) -> None:
        if not self.is_running:
            return
        try:
            await self._send_json(
                {
                    "jsonrpc": "2.0",
                    "method": "session/cancel",
                    "params": {"sessionId": session_id},
                }
            )
        except Exception as exc:
            logger.debug("Ignoring error cancelling ACP session %s: %s", session_id, exc)

    async def prompt(self, session_id: str, text: str) -> str:
        await self.ensure_started()
        self._chunk_buffers[session_id] = []
        try:
            await self._request(
                "session/prompt",
                {
                    "sessionId": session_id,
                    "prompt": [{"type": "text", "text": text}],
                },
                timeout=self.settings.gemini_cli_timeout_seconds,
            )
        except TimeoutError:
            await self.cancel_session(session_id)
            self._chunk_buffers.pop(session_id, None)
            raise
        chunks = self._chunk_buffers.pop(session_id, [])
        return "".join(chunks).strip()

    async def close_session(self, session_id: str) -> None:
        self._active_sessions.discard(session_id)
        self._chunk_buffers.pop(session_id, None)
        if not self.is_running:
            return
        try:
            await self._request("session/close", {"sessionId": session_id}, timeout=10.0)
        except Exception as exc:
            logger.debug("Ignoring error closing ACP session %s: %s", session_id, exc)
