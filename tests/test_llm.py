"""Tests for Antigravity CLI (`agy`) backend, JSON extraction, and multi-turn prompt building."""

import json
import sys

import pytest

from personal_agent.config import Settings
from personal_agent.db import ChatMessage
from personal_agent.llm import LLMError, LLMRouter, extract_json_object, extract_response_text


def test_extract_json_object_variants() -> None:
    raw = '{"action": "list_jobs", "reply": "Here they are."}'
    assert extract_json_object(raw)["action"] == "list_jobs"

    fenced = 'Sure!\n```json\n{"action": "pause_job", "job_id": 2, "reply": "Paused."}\n```'
    assert extract_json_object(fenced)["job_id"] == 2

    agy_response_envelope = json.dumps(
        {
            "conversation_id": "conv-123",
            "status": "SUCCESS",
            "response": '```json\n{"action": "create_job", "skill": "craigslist", "reply": "Created"}\n```',
        }
    )
    parsed = extract_json_object(agy_response_envelope)
    assert parsed["action"] == "create_job"
    assert parsed["skill"] == "craigslist"

    agy_structured_envelope = json.dumps(
        {
            "conversation_id": "conv-456",
            "status": "SUCCESS",
            "structured_output": {"action": "list_jobs", "reply": "Listing."},
        }
    )
    assert extract_json_object(agy_structured_envelope)["action"] == "list_jobs"

    tricky = 'Here you go:\n```json\n{"action": "chat", "reply": "Example:\\n```\\n{a: 1}\\n```"}\n```'
    parsed_tricky = extract_json_object(tricky)
    assert parsed_tricky["action"] == "chat"
    assert "{a: 1}" in parsed_tricky["reply"]


def test_extract_response_text_skips_leading_non_json_braces() -> None:
    stdout = (
        "[info] loaded config {mode: auto}\n"
        '{"status": "SUCCESS", "response": "Best price is $249 CAD."}'
    )
    assert extract_response_text(stdout) == "Best price is $249 CAD."

    denied_stdout = json.dumps(
        {
            "status": "SUCCESS",
            "response": "",
            "denied_actions": [{"action": "execute_url", "display_name": "McpTool"}],
        }
    )
    with pytest.raises(RuntimeError, match="execute_url"):
        extract_response_text(denied_stdout)
    with pytest.raises(RuntimeError, match="execute_url"):
        extract_json_object(denied_stdout)


@pytest.mark.asyncio
async def test_agy_missing_binary_raises_llm_error() -> None:
    settings = Settings(
        discord_bot_token="test",
        allowed_user_ids={1},
        agy_bin="/nonexistent/agy-binary",
    )
    router = LLMRouter(settings)
    assert router.status().ready is False
    with pytest.raises(LLMError, match="FileNotFoundError"):
        await router.decide(
            user_message="watch bikes in seattle under $400",
            skill_descriptions="craigslist skill",
            jobs=[],
        )


@pytest.mark.asyncio
async def test_agy_cli_passes_flags_history_and_parses_json_envelope(tmp_path) -> None:
    captured_args = tmp_path / "args.json"
    fake_agy = tmp_path / "fake_agy.py"
    fake_agy.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        f"Path({str(captured_args)!r}).write_text(json.dumps(sys.argv[1:]))\n"
        "payload = {\n"
        "    'conversation_id': 'conv-abc',\n"
        "    'status': 'SUCCESS',\n"
        "    'response': json.dumps({\n"
        "        'action': 'create_job',\n"
        "        'skill': 'craigslist',\n"
        "        'name': 'Seattle Bikes',\n"
        "        'interval_minutes': 30,\n"
        "        'config': {'subdomain': 'seattle', 'category': 'bia', 'max_price': 400},\n"
        "        'reply': 'Watching Seattle bikes under $400.',\n"
        "    }),\n"
        "}\n"
        "print(json.dumps(payload))\n"
    )
    fake_agy.chmod(0o755)

    wrapper = tmp_path / "fake_agy"
    wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} {fake_agy} \"$@\"\n")
    wrapper.chmod(0o755)

    settings = Settings(
        discord_bot_token="test",
        allowed_user_ids={1},
        agy_bin=str(wrapper),
        agy_model="flash",
        agy_effort="low",
        agy_timeout_seconds=45.0,
    )
    router = LLMRouter(settings)
    assert router.status().ready is True
    assert router.status().model == "flash"

    decision = await router.decide(
        user_message="Seattle, under $400",
        skill_descriptions="craigslist skill",
        jobs=[],
        history=[
            ChatMessage(role="user", content="watch bikes"),
            ChatMessage(role="model", content="Which city?"),
        ],
    )

    assert decision.action == "create_job"
    assert decision.skill == "craigslist"
    assert decision.provider == "agy (flash)"
    assert decision.config == {"subdomain": "seattle", "category": "bia", "max_price": 400}

    args = json.loads(captured_args.read_text())
    assert "--output-format" in args and args[args.index("--output-format") + 1] == "json"
    assert "--mode" in args and args[args.index("--mode") + 1] == "plan"
    assert "--disable-slash-commands" in args
    assert "--model" in args and args[args.index("--model") + 1] == "flash"
    assert "--effort" in args and args[args.index("--effort") + 1] == "low"
    assert "--print-timeout" in args and args[args.index("--print-timeout") + 1] == "45s"
    prompt_arg = args[args.index("-p") + 1]
    assert "watch bikes" in prompt_arg
    assert "Which city?" in prompt_arg
    assert "Seattle, under $400" in prompt_arg


@pytest.mark.asyncio
async def test_agy_nonzero_exit_raises_llm_error(tmp_path) -> None:
    fake_agy = tmp_path / "fail_agy"
    fake_agy.write_text("#!/bin/sh\necho 'quota exceeded' >&2\nexit 1\n")
    fake_agy.chmod(0o755)

    settings = Settings(
        discord_bot_token="test",
        allowed_user_ids={1},
        agy_bin=str(fake_agy),
    )
    router = LLMRouter(settings)
    with pytest.raises(LLMError, match="quota exceeded"):
        await router.decide(user_message="hello", skill_descriptions="s", jobs=[])

    # Non-zero exit with stdout JSON error skips benign stderr warnings
    warn_agy = tmp_path / "warn_agy"
    warn_agy.write_text(
        "#!/bin/sh\n"
        "echo 'warning: --mode auto is not available' >&2\n"
        "echo '{\"status\":\"ERROR\",\"error\":\"print timeout after 5m0s\"}'\n"
        "exit 3\n"
    )
    warn_agy.chmod(0o755)
    router2 = LLMRouter(
        Settings(discord_bot_token="test", allowed_user_ids={1}, agy_bin=str(warn_agy))
    )
    with pytest.raises(LLMError, match="print timeout after 5m0s"):
        await router2.decide(user_message="hello", skill_descriptions="s", jobs=[])


@pytest.mark.asyncio
async def test_agy_research_uses_sandboxed_auto_mode(tmp_path) -> None:
    captured_args = tmp_path / "research_args.json"
    captured_plugin = tmp_path / "plugin_exists.json"
    fake_pw = tmp_path / "fake-playwright-mcp"
    fake_pw.write_text("#!/bin/sh\nexit 0\n")
    fake_pw.chmod(0o755)

    fake_agy = tmp_path / "fake_agy_research.py"
    fake_agy.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        f"Path({str(captured_args)!r}).write_text(json.dumps(sys.argv[1:]))\n"
        "plugin = Path(os.getcwd()) / '.agents' / 'plugins' / 'browser' / 'mcp_config.json'\n"
        f"Path({str(captured_plugin)!r}).write_text(json.dumps({{'exists': plugin.is_file()}}))\n"
        "print(json.dumps({'status': 'SUCCESS', 'response': 'Best deal: [Best Buy](https://bestbuy.ca) $249 CAD'}))\n"
    )
    fake_agy.chmod(0o755)

    wrapper = tmp_path / "fake_agy_research"
    wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} {fake_agy} \"$@\"\n")
    wrapper.chmod(0o755)

    settings = Settings(
        discord_bot_token="test",
        allowed_user_ids={1},
        agy_bin=str(wrapper),
        agy_research_effort="medium",
        agy_research_timeout_seconds=120.0,
        browser_mcp_enabled=True,
        browser_mcp_bin=str(fake_pw),
    )
    router = LLMRouter(settings)
    answer = await router.research(query="best deal for AirPods Pro 2 in Canada")
    assert "Best Buy" in answer and "$249 CAD" in answer

    args = json.loads(captured_args.read_text())
    assert "--mode" in args and args[args.index("--mode") + 1] == "auto"
    assert "--sandbox" in args
    assert "--disable-slash-commands" in args
    assert "--effort" in args and args[args.index("--effort") + 1] == "medium"
    assert "--print-timeout" in args and args[args.index("--print-timeout") + 1] == "120s"
    assert "--settings" in args
    settings_arg = json.loads(args[args.index("--settings") + 1])
    assert settings_arg == {
        "permissions": {"allow": ["mcp(browser_playwright/*)", "execute_url(*)"]}
    }
    assert json.loads(captured_plugin.read_text()) == {"exists": True}
    research_prompt = args[args.index("-p") + 1]
    assert "Canada (CAD)" in research_prompt
    assert "Vancouver, BC, Canada (V6B 1A1)" in research_prompt
    assert "amazon.ca" in research_prompt
    assert "Playwright browser MCP tools" in research_prompt


@pytest.mark.asyncio
async def test_agy_decide_does_not_stage_browser_mcp(tmp_path) -> None:
    captured = tmp_path / "decide_info.json"
    fake_pw = tmp_path / "fake-playwright-mcp"
    fake_pw.write_text("#!/bin/sh\nexit 0\n")
    fake_pw.chmod(0o755)

    fake_agy = tmp_path / "fake_agy_decide.py"
    fake_agy.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "plugin = Path(os.getcwd()) / '.agents' / 'plugins' / 'browser' / 'mcp_config.json'\n"
        f"Path({str(captured)!r}).write_text(json.dumps({{'args': sys.argv[1:], 'plugin': plugin.is_file()}}))\n"
        "print(json.dumps({'status': 'SUCCESS', 'response': '{\"action\": \"chat\", \"reply\": \"ok\"}'}))\n"
    )
    fake_agy.chmod(0o755)
    wrapper = tmp_path / "fake_agy_decide"
    wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} {fake_agy} \"$@\"\n")
    wrapper.chmod(0o755)

    settings = Settings(
        discord_bot_token="test",
        allowed_user_ids={1},
        agy_bin=str(wrapper),
        browser_mcp_enabled=True,
        browser_mcp_bin=str(fake_pw),
    )
    router = LLMRouter(settings)
    decision = await router.decide(user_message="hi", skill_descriptions="s", jobs=[])
    assert decision.reply == "ok"
    info = json.loads(captured.read_text())
    assert info["plugin"] is False
    assert "--settings" not in info["args"]


@pytest.mark.asyncio
async def test_agy_subprocess_isolates_cwd_and_strips_secrets(tmp_path, monkeypatch) -> None:
    import os
    from pathlib import Path

    captured = tmp_path / "env_and_cwd.json"
    fake_agy = tmp_path / "fake_agy_iso.py"
    fake_agy.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os\n"
        "from pathlib import Path\n"
        f"Path({str(captured)!r}).write_text(json.dumps({{'cwd': os.getcwd(), 'env': dict(os.environ)}}))\n"
        "print(json.dumps({'status': 'SUCCESS', 'response': '{\"action\": \"chat\", \"reply\": \"ok\"}'}))\n"
    )
    fake_agy.chmod(0o755)

    wrapper = tmp_path / "fake_agy_iso"
    wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} {fake_agy} \"$@\"\n")
    wrapper.chmod(0o755)

    monkeypatch.setenv("DISCORD_BOT_TOKEN", "super-secret-discord-token")
    monkeypatch.setenv("COOLIFY_API_TOKEN", "super-secret-coolify-token")
    monkeypatch.setenv("AGY_CUSTOM_FLAG", "keep-me")

    settings = Settings(
        discord_bot_token="super-secret-discord-token",
        allowed_user_ids={1},
        agy_bin=str(wrapper),
    )
    router = LLMRouter(settings)
    decision = await router.decide(user_message="hi", skill_descriptions="s", jobs=[])
    assert decision.reply == "ok"

    info = json.loads(captured.read_text())
    assert "DISCORD_BOT_TOKEN" not in info["env"]
    assert "COOLIFY_API_TOKEN" not in info["env"]
    assert info["env"].get("AGY_CUSTOM_FLAG") == "keep-me"
    assert info["cwd"] != os.getcwd()
    assert not Path(info["cwd"]).exists()


@pytest.mark.asyncio
async def test_decide_wraps_malformed_decision_fields_in_llm_error_and_parses_hash_ids(tmp_path) -> None:
    response_file = tmp_path / "resp.json"
    fake_agy = tmp_path / "fake_agy_parse.py"
    fake_agy.write_text(
        "#!/usr/bin/env python3\n"
        "from pathlib import Path\n"
        f"print(Path({str(response_file)!r}).read_text())\n"
    )
    fake_agy.chmod(0o755)
    wrapper = tmp_path / "fake_agy_parse"
    wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} {fake_agy} \"$@\"\n")
    wrapper.chmod(0o755)

    router = LLMRouter(
        Settings(discord_bot_token="test", allowed_user_ids={1}, agy_bin=str(wrapper))
    )

    # `#`-prefixed job_id and empty interval_minutes parse cleanly
    response_file.write_text(
        json.dumps(
            {
                "status": "SUCCESS",
                "response": json.dumps(
                    {
                        "action": "pause_job",
                        "job_id": "#3",
                        "interval_minutes": "",
                        "reply": "Pausing.",
                    }
                ),
            }
        )
    )
    decision = await router.decide(user_message="pause #3", skill_descriptions="s", jobs=[])
    assert decision.action == "pause_job"
    assert decision.job_id == 3
    assert decision.interval_minutes is None

    # Unparseable job_id raises LLMError (not raw ValueError)
    response_file.write_text(
        json.dumps(
            {
                "status": "SUCCESS",
                "response": json.dumps(
                    {
                        "action": "pause_job",
                        "job_id": "not-a-number",
                        "reply": "Pausing.",
                    }
                ),
            }
        )
    )
    with pytest.raises(LLMError, match="ValueError"):
        await router.decide(user_message="pause it", skill_descriptions="s", jobs=[])


@pytest.mark.asyncio
async def test_agy_subprocess_is_killed_on_task_cancellation(tmp_path) -> None:
    import asyncio
    import os

    pid_file = tmp_path / "child.pid"
    fake_agy = tmp_path / "slow_agy.py"
    fake_agy.write_text(
        "#!/usr/bin/env python3\n"
        "import os, time\n"
        "from pathlib import Path\n"
        f"Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
        "time.sleep(30)\n"
    )
    fake_agy.chmod(0o755)

    wrapper = tmp_path / "slow_agy"
    wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} {fake_agy} \"$@\"\n")
    wrapper.chmod(0o755)

    router = LLMRouter(
        Settings(discord_bot_token="test", allowed_user_ids={1}, agy_bin=str(wrapper))
    )
    task = asyncio.create_task(
        router.decide(user_message="hi", skill_descriptions="s", jobs=[])
    )
    for _ in range(100):
        if pid_file.exists():
            break
        await asyncio.sleep(0.02)
    assert pid_file.exists()
    pid = int(pid_file.read_text().strip())

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
