"""Tests for LLM JSON parsing and persistent Gemini ACP sessions."""

import asyncio
import json
import sys

import pytest

from personal_agent.config import Settings
from personal_agent.llm import LLMError, LLMRouter, extract_json_object


def test_extract_json_object_variants() -> None:
    raw = '{"action": "list_jobs", "reply": "Here they are."}'
    assert extract_json_object(raw)["action"] == "list_jobs"

    fenced = 'Sure!\n```json\n{"action": "pause_job", "job_id": 2, "reply": "Paused."}\n```'
    assert extract_json_object(fenced)["job_id"] == 2

    gemini_envelope = json.dumps(
        {
            "response": '```json\n{"action": "create_job", "skill": "craigslist", "reply": "Created"}\n```',
            "stats": {"tokens": 42},
        }
    )
    parsed = extract_json_object(gemini_envelope)
    assert parsed["action"] == "create_job"
    assert parsed["skill"] == "craigslist"

    # Regression: JSON reply containing braces and triple backticks inside a markdown fence
    tricky = 'Here you go:\n```json\n{"action": "chat", "reply": "Example:\\n```\\n{a: 1}\\n```"}\n```'
    parsed_tricky = extract_json_object(tricky)
    assert parsed_tricky["action"] == "chat"
    assert "{a: 1}" in parsed_tricky["reply"]


@pytest.mark.asyncio
async def test_gemini_acp_error_raises_llm_error() -> None:
    settings = Settings(
        discord_bot_token="test",
        allowed_user_ids={1},
        gemini_cli_bin="/nonexistent/gemini-binary",
    )
    router = LLMRouter(settings)
    with pytest.raises(LLMError):
        await router.decide(
            user_message="watch bikes in seattle under $400",
            skill_descriptions="craigslist skill",
            jobs=[],
        )


@pytest.mark.asyncio
async def test_gemini_acp_persistent_session_reuse_and_recovery(tmp_path) -> None:
    events_log = tmp_path / "acp_methods.jsonl"
    fake_acp = tmp_path / "fake_gemini_acp.py"
    fake_acp.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        f"log_path = Path({str(events_log)!r})\n"
        "counter = 0\n"
        "def send(obj):\n"
        "    sys.stdout.write(json.dumps(obj) + '\\n')\n"
        "    sys.stdout.flush()\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    method = msg.get('method')\n"
        "    req_id = msg.get('id')\n"
        "    params = msg.get('params') or {}\n"
        "    with log_path.open('a') as f:\n"
        "        f.write(json.dumps(method) + '\\n')\n"
        "    if method == 'initialize':\n"
        "        send({'jsonrpc': '2.0', 'id': req_id, 'result': {'protocolVersion': 1}})\n"
        "    elif method == 'session/load':\n"
        "        send({'jsonrpc': '2.0', 'id': req_id, 'error': {'code': -32002, 'message': 'Not found'}})\n"
        "    elif method == 'session/new':\n"
        "        counter += 1\n"
        "        send({'jsonrpc': '2.0', 'id': req_id, 'result': {'sessionId': f'acp-sess-{counter}'}})\n"
        "    elif method == 'session/prompt':\n"
        "        sid = params['sessionId']\n"
        "        text = params['prompt'][0]['text']\n"
        "        if 'follow up' in text:\n"
        "            payload = {'action': 'chat', 'reply': 'Remembered previous turn!'}\n"
        "        else:\n"
        "            payload = {\n"
        "                'action': 'create_job',\n"
        "                'skill': 'craigslist',\n"
        "                'name': 'Seattle Bikes',\n"
        "                'interval_minutes': 30,\n"
        "                'config': {'subdomain': 'seattle', 'category': 'bia', 'max_price': 400},\n"
        "                'reply': 'Watching Seattle bikes under $400.',\n"
        "            }\n"
        "        body = json.dumps(payload)\n"
        "        send({\n"
        "            'jsonrpc': '2.0',\n"
        "            'method': 'session/update',\n"
        "            'params': {\n"
        "                'sessionId': sid,\n"
        "                'update': {\n"
        "                    'sessionUpdate': 'agent_message_chunk',\n"
        "                    'content': {'type': 'text', 'text': body[:20]},\n"
        "                },\n"
        "            },\n"
        "        })\n"
        "        send({\n"
        "            'jsonrpc': '2.0',\n"
        "            'method': 'session/update',\n"
        "            'params': {\n"
        "                'sessionId': sid,\n"
        "                'update': {\n"
        "                    'sessionUpdate': 'agent_message_chunk',\n"
        "                    'content': {'type': 'text', 'text': body[20:]},\n"
        "                },\n"
        "            },\n"
        "        })\n"
        "        send({'jsonrpc': '2.0', 'id': req_id, 'result': {'stopReason': 'end_turn'}})\n"
        "    elif method == 'session/close':\n"
        "        send({'jsonrpc': '2.0', 'id': req_id, 'result': {}})\n"
    )
    fake_acp.chmod(0o755)

    wrapper = tmp_path / "fake_gemini"
    wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} {fake_acp} \"$@\"\n")
    wrapper.chmod(0o755)

    settings = Settings(
        discord_bot_token="test",
        allowed_user_ids={1},
        gemini_cli_bin=str(wrapper),
    )
    router = LLMRouter(settings, cwd=tmp_path)
    try:
        # 1. First turn: starts ACP server once + creates session
        first = await router.decide(
            user_message="watch bikes in seattle under $400",
            skill_descriptions="craigslist skill",
            jobs=[],
        )
        assert first.action == "create_job"
        assert first.resumed is False
        assert first.session_id == "acp-sess-1"

        # 2. Second turn: reuses live in-memory session (no session/new or session/load!)
        second = await router.decide(
            user_message="follow up question",
            skill_descriptions="craigslist skill",
            jobs=[],
            session_id=first.session_id,
        )
        assert second.action == "chat"
        assert second.resumed is True
        assert second.session_id == "acp-sess-1"

        # 3. Unknown saved session (e.g. after bot restart): tries session/load, falls back to session/new
        recovered = await router.decide(
            user_message="watch bikes in seattle under $400",
            skill_descriptions="craigslist skill",
            jobs=[],
            session_id="old-stale-id",
        )
        assert recovered.resumed is False
        assert recovered.session_id == "acp-sess-2"

        await router.close_session("acp-sess-1")
    finally:
        await router.close()

    methods = [json.loads(line) for line in events_log.read_text().splitlines()]
    assert methods == [
        "initialize",
        "session/new",
        "session/prompt",
        "session/prompt",
        "session/load",
        "session/new",
        "session/prompt",
        "session/close",
    ]


@pytest.mark.asyncio
async def test_gemini_acp_crash_auto_restarts_and_timeout_cancels(tmp_path) -> None:
    events_log = tmp_path / "acp_resilience.jsonl"
    crash_marker = tmp_path / "crashed_once"
    fake_acp = tmp_path / "fake_gemini_acp_resilience.py"
    fake_acp.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys, time\n"
        "from pathlib import Path\n"
        f"log_path = Path({str(events_log)!r})\n"
        f"marker = Path({str(crash_marker)!r})\n"
        "def send(obj):\n"
        "    sys.stdout.write(json.dumps(obj) + '\\n')\n"
        "    sys.stdout.flush()\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    method = msg.get('method')\n"
        "    req_id = msg.get('id')\n"
        "    params = msg.get('params') or {}\n"
        "    with log_path.open('a') as f:\n"
        "        f.write(json.dumps(method) + '\\n')\n"
        "    if method == 'initialize':\n"
        "        send({'jsonrpc': '2.0', 'id': req_id, 'result': {'protocolVersion': 1}})\n"
        "    elif method == 'session/new':\n"
        "        send({'jsonrpc': '2.0', 'id': req_id, 'result': {'sessionId': 'sess-1'}})\n"
        "    elif method == 'session/prompt':\n"
        "        text = params['prompt'][0]['text']\n"
        "        if 'crash me' in text and not marker.exists():\n"
        "            marker.write_text('1')\n"
        "            sys.exit(1)\n"
        "        if 'slow request' in text:\n"
        "            continue\n"
        "        body = json.dumps({'action': 'chat', 'reply': 'Recovered after restart!'})\n"
        "        send({\n"
        "            'jsonrpc': '2.0',\n"
        "            'method': 'session/update',\n"
        "            'params': {\n"
        "                'sessionId': params['sessionId'],\n"
        "                'update': {\n"
        "                    'sessionUpdate': 'agent_message_chunk',\n"
        "                    'content': {'type': 'text', 'text': body},\n"
        "                },\n"
        "            },\n"
        "        })\n"
        "        send({'jsonrpc': '2.0', 'id': req_id, 'result': {'stopReason': 'end_turn'}})\n"
    )
    fake_acp.chmod(0o755)

    wrapper = tmp_path / "fake_gemini_resilience"
    wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} {fake_acp} \"$@\"\n")
    wrapper.chmod(0o755)

    settings = Settings(
        discord_bot_token="test",
        allowed_user_ids={1},
        gemini_cli_bin=str(wrapper),
        gemini_cli_timeout_seconds=0.5,
    )
    router = LLMRouter(settings, cwd=tmp_path)
    try:
        # First attempt crashes the ACP process -> router auto-restarts and succeeds on retry!
        recovered = await router.decide(
            user_message="crash me",
            skill_descriptions="craigslist skill",
            jobs=[],
        )
        assert recovered.reply == "Recovered after restart!"
        assert router.status().running is True

        # Timeout triggers session/cancel notification before raising LLMError
        with pytest.raises(LLMError):
            await router.decide(
                user_message="slow request",
                skill_descriptions="craigslist skill",
                jobs=[],
                session_id=recovered.session_id,
            )
        await asyncio.sleep(0.05)
    finally:
        await router.close()

    methods = [json.loads(line) for line in events_log.read_text().splitlines()]
    assert methods.count("initialize") == 2
    assert "session/cancel" in methods
