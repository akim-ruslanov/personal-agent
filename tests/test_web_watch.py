"""Tests for the generic AI WebWatchSkill (deals across sites, flights, target prices)."""

from typing import Any

import pytest

from personal_agent.db import Database
from personal_agent.skills.web_watch import WebWatchConfig, WebWatchSkill


class _FakeResearcher:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []

    async def research_json(self, prompt: str) -> dict[str, Any]:
        self.prompts.append(prompt)
        return self.responses.pop(0)


def test_web_watch_config_validation_and_formatting() -> None:
    default_cfg = WebWatchConfig.from_dict({"query": "Apple AirPods Pro 2"})
    assert default_cfg.region == "Canada"
    assert default_cfg.currency == "CAD"

    cfg = WebWatchConfig.from_dict(
        {
            "query": "Apple AirPods Pro 2 USB-C",
            "target_price": "$250",
            "currency": "cad",
            "city": "Vancouver, BC",
            "postal_code": "V6B 1A1",
            "sites": ["Best Buy", "Amazon", "Costco"],
            "price_drop_only": True,
        }
    )
    assert cfg.region == "Canada"
    assert cfg.city == "Vancouver, BC"
    assert cfg.postal_code == "V6B 1A1"
    assert cfg.target_price == 250.0
    assert cfg.currency == "CAD"
    assert cfg.sites == ("Best Buy", "Amazon", "Costco")
    summary = cfg.format_summary()
    assert "Apple AirPods Pro 2 USB-C" in summary
    assert "Vancouver, BC, Canada (V6B 1A1)" in summary
    assert "$250 CAD" in summary
    assert "(drops only)" in summary

    with pytest.raises(ValueError, match="query"):
        WebWatchConfig.from_dict({})


@pytest.mark.asyncio
async def test_web_watch_baseline_target_filtering_and_price_drop() -> None:
    researcher = _FakeResearcher(
        [
            # Run 1 (baseline): Best Buy is $289 (above $250 target), Amazon is $269
            {
                "summary": "Checked 3 retailers; lowest is $269 CAD.",
                "findings": [
                    {
                        "item_key": "bestbuy-airpods-pro-2",
                        "title": "AirPods Pro 2 (Best Buy)",
                        "url": "https://www.bestbuy.ca/en-ca/product/airpods-pro-2",
                        "price": 289.99,
                        "source": "Best Buy",
                        "note": "In stock",
                    },
                    {
                        "item_key": "amazon-airpods-pro-2",
                        "title": "AirPods Pro 2 (Amazon)",
                        "url": "https://www.amazon.ca/dp/B0CHWRXH8B",
                        "price": 269.00,
                        "source": "Amazon",
                    },
                    # Invalid URL should be silently skipped
                    {
                        "item_key": "bad-entry",
                        "title": "Broken",
                        "url": "not-a-url",
                        "price": 100.0,
                    },
                ],
            },
            # Run 2: Best Buy drops to $239 (below $250 target!), new Costco deal at $245, Walmart at $299 (ignored)
            {
                "summary": "Sale live at Best Buy and Costco.",
                "findings": [
                    {
                        "item_key": "bestbuy-airpods-pro-2",
                        "title": "AirPods Pro 2 (Best Buy)",
                        "url": "https://www.bestbuy.ca/en-ca/product/airpods-pro-2",
                        "price": 239.99,
                        "source": "Best Buy",
                        "note": "Flash sale",
                    },
                    {
                        "item_key": "costco-airpods-pro-2",
                        "title": "AirPods Pro 2 (Costco)",
                        "url": "https://www.costco.ca/airpods-pro-2.html",
                        "price": 245.00,
                        "source": "Costco",
                    },
                    {
                        "item_key": "walmart-airpods-pro-2",
                        "title": "AirPods Pro 2 (Walmart)",
                        "url": "https://www.walmart.ca/ip/airpods-pro-2",
                        "price": 299.00,
                        "source": "Walmart",
                    },
                ],
            },
        ]
    )

    db = Database(":memory:")
    try:
        skill = WebWatchSkill(researcher)
        job = db.create_job(
            name="AirPods Pro 2 <= $250 CAD",
            skill="web_watch",
            config=skill.validate_config(
                {
                    "query": "Apple AirPods Pro 2 USB-C in Canada",
                    "target_price": 250,
                    "currency": "CAD",
                    "sites": ["Best Buy", "Amazon", "Costco"],
                    "price_drop_only": True,
                }
            ),
            interval_minutes=360,
            channel_id=1,
            thread_id=2,
        )

        # Baseline indexes 2 valid items without flooding alerts
        res1 = await skill.run(job, db)
        assert res1.baseline is True
        assert res1.total_checked == 2
        assert len(res1.notifications) == 1
        assert res1.notifications[0].kind == "summary"

        job = db.mark_job_run(job.id, mark_initialized=True)
        assert job is not None

        # Second run passes unprefixed prior item_keys to researcher and alerts on Best Buy drop + Costco new match (skips Walmart $299)
        res2 = await skill.run(job, db)
        assert '"item_key": "bestbuy-airpods-pro-2"' in researcher.prompts[1]
        assert '"item_key": "web:bestbuy-airpods-pro-2"' not in researcher.prompts[1]
        assert res2.baseline is False
        assert len(res2.notifications) == 2

        by_kind = {n.kind: n for n in res2.notifications}
        assert set(by_kind.keys()) == {"price_change", "new"}
        assert by_kind["price_change"].old_price == 289.99
        assert by_kind["price_change"].price == 239.99
        assert "CAD" in by_kind["price_change"].description
        assert by_kind["new"].title == "AirPods Pro 2 (Costco)"
        assert by_kind["new"].price == 245.0
    finally:
        db.close()


@pytest.mark.asyncio
async def test_web_watch_reused_prefixed_item_key_does_not_double_prefix() -> None:
    researcher = _FakeResearcher(
        [
            {
                "summary": "Initial check.",
                "findings": [
                    {
                        "item_key": "bestbuy-airpods-pro-2",
                        "title": "AirPods Pro 2 (Best Buy)",
                        "url": "https://www.bestbuy.ca/en-ca/product/airpods-pro-2",
                        "price": 289.99,
                        "source": "Best Buy",
                    },
                ],
            },
            {
                "summary": "Price dropped.",
                "findings": [
                    {
                        "item_key": "web:bestbuy-airpods-pro-2",
                        "title": "AirPods Pro 2 (Best Buy)",
                        "url": "https://www.bestbuy.ca/en-ca/product/airpods-pro-2",
                        "price": 239.99,
                        "source": "Best Buy",
                    },
                ],
            },
        ]
    )

    db = Database(":memory:")
    try:
        skill = WebWatchSkill(researcher)
        job = db.create_job(
            name="AirPods Watch",
            skill="web_watch",
            config=skill.validate_config({"query": "AirPods Pro 2", "target_price": 250}),
            interval_minutes=360,
            channel_id=1,
            thread_id=2,
        )
        await skill.run(job, db)
        job = db.mark_job_run(job.id, mark_initialized=True)
        assert job is not None

        res2 = await skill.run(job, db)
        assert len(res2.notifications) == 1
        assert res2.notifications[0].kind == "price_change"
        assert res2.notifications[0].old_price == 289.99
        assert res2.notifications[0].price == 239.99
        assert list(db.get_seen_items(job.id).keys()) == ["web:bestbuy-airpods-pro-2"]
    finally:
        db.close()
