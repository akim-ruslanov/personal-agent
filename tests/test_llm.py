"""Tests for direct Gemini REST API client, JSON extraction, and multi-turn history."""

import json

import httpx
import pytest

from personal_agent.config import Settings
from personal_agent.db import ChatMessage
from personal_agent.llm import LLMError, LLMRouter, extract_json_object


def test_extract_json_object_variants() -> None:
    raw = '{"action": "list_jobs", "reply": "Here they are."}'
    assert extract_json_object(raw)["action"] == "list_jobs"

    fenced = 'Sure!\n```json\n{"action": "pause_job", "job_id": 2, "reply": "Paused."}\n```'
    assert extract_json_object(fenced)["job_id"] == 2

    tricky = 'Here you go:\n```json\n{"action": "chat", "reply": "Example:\\n```\\n{a: 1}\\n```"}\n```'
    parsed_tricky = extract_json_object(tricky)
    assert parsed_tricky["action"] == "chat"
    assert "{a: 1}" in parsed_tricky["reply"]


@pytest.mark.asyncio
async def test_gemini_api_missing_key_raises_llm_error() -> None:
    settings = Settings(
        discord_bot_token="test",
        gemini_api_key="",
        allowed_user_ids={1},
    )
    router = LLMRouter(settings)
    try:
        assert router.status().ready is False
        with pytest.raises(LLMError, match="GEMINI_API_KEY"):
            await router.decide(
                user_message="watch bikes in seattle under $400",
                skill_descriptions="craigslist skill",
                jobs=[],
            )
    finally:
        await router.close()


@pytest.mark.asyncio
async def test_gemini_api_sends_history_and_parses_decision() -> None:
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-goog-api-key"] == "test-key"
        assert request.url.path.endswith("/models/gemini-2.5-flash:generateContent")
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "action": "create_job",
                                            "skill": "craigslist",
                                            "name": "Seattle Bikes",
                                            "interval_minutes": 30,
                                            "config": {
                                                "subdomain": "seattle",
                                                "category": "bia",
                                                "max_price": 400,
                                            },
                                            "reply": "Watching Seattle bikes under $400.",
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        settings = Settings(
            discord_bot_token="test",
            gemini_api_key="test-key",
            allowed_user_ids={1},
            gemini_model="gemini-2.5-flash",
        )
        router = LLMRouter(settings, http_client=client)
        assert router.status().ready is True
        assert router.status().model == "gemini-2.5-flash"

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
    assert decision.provider == "gemini-2.5-flash"
    assert decision.config == {"subdomain": "seattle", "category": "bia", "max_price": 400}

    assert len(captured) == 1
    contents = captured[0]["contents"]
    assert [c["role"] for c in contents] == ["user", "model", "user"]
    assert contents[-1]["parts"][0]["text"] == "Seattle, under $400"
    assert captured[0]["generationConfig"]["responseMimeType"] == "application/json"


@pytest.mark.asyncio
async def test_gemini_api_http_error_raises_llm_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "Quota exceeded"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        settings = Settings(
            discord_bot_token="test",
            gemini_api_key="test-key",
            allowed_user_ids={1},
        )
        router = LLMRouter(settings, http_client=client)
        with pytest.raises(LLMError, match="Quota exceeded"):
            await router.decide(
                user_message="hello",
                skill_descriptions="craigslist skill",
                jobs=[],
            )
