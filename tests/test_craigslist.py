"""Tests for Craigslist HTML parsing, baseline indexing, and price-change detection."""

import httpx
import pytest

from personal_agent.db import Database
from personal_agent.skills.craigslist import (
    CraigslistConfig,
    CraigslistSkill,
    build_search_url,
    parse_craigslist_html,
    parse_price,
)

STATIC_HTML_RUN_1 = """
<html><body>
<ol>
  <li class="cl-static-search-result" title="Trek Road Bike">
    <a href="https://seattle.craigslist.org/see/bik/d/trek-road-bike/7700000001.html">
      <div class="title">Trek Road Bike</div>
      <div class="details">
        <div class="price">$350</div>
        <div class="location">Capitol Hill</div>
      </div>
    </a>
  </li>
  <li class="cl-static-search-result" title="Expensive Carbon Bike">
    <a href="https://seattle.craigslist.org/see/bik/d/carbon-bike/7700000002.html">
      <div class="title">Expensive Carbon Bike</div>
      <div class="details">
        <div class="price">$1,200</div>
        <div class="location">Ballard</div>
      </div>
    </a>
  </li>
</ol>
</body></html>
"""

STATIC_HTML_RUN_2 = """
<html><body>
<ol>
  <li class="cl-static-search-result" title="Trek Road Bike">
    <a href="https://seattle.craigslist.org/see/bik/d/trek-road-bike/7700000001.html">
      <div class="title">Trek Road Bike</div>
      <div class="details">
        <div class="price">$290</div>
        <div class="location">Capitol Hill</div>
      </div>
    </a>
  </li>
  <li class="cl-static-search-result" title="Specialized Gravel Bike">
    <a href="https://seattle.craigslist.org/see/bik/d/gravel-bike/7700000003.html">
      <div class="title">Specialized Gravel Bike</div>
      <div class="details">
        <div class="price">$380</div>
        <div class="location">Fremont</div>
      </div>
    </a>
  </li>
</ol>
</body></html>
"""

JSON_LD_HTML = """
<html><head>
<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "ItemList",
  "itemListElement": [
    {
      "@type": "ListItem",
      "position": 1,
      "item": {
        "@type": "Product",
        "name": "Standing Desk",
        "url": "https://austin.craigslist.org/fuo/d/standing-desk/7799999999.html",
        "offers": {
          "price": "180",
          "availableAtOrFrom": {"address": {"addressLocality": "Austin"}}
        }
      }
    }
  ]
}
</script>
</head><body></body></html>
"""


def test_build_search_url_and_parsers() -> None:
    url = build_search_url(
        {"subdomain": "Seattle.craigslist.org", "category": "bia", "query": "road bike", "max_price": 400}
    )
    assert url.startswith("https://seattle.craigslist.org/search/bia?")
    assert "max_price=400" in url
    assert "query=road+bike" in url

    listings = parse_craigslist_html(STATIC_HTML_RUN_1, "https://seattle.craigslist.org/search/bia")
    assert len(listings) == 2
    assert listings[0].item_key == "cl:7700000001"
    assert listings[0].price == 350.0
    assert listings[0].location == "Capitol Hill"

    json_ld_listings = parse_craigslist_html(JSON_LD_HTML, "https://austin.craigslist.org/search/fua")
    assert len(json_ld_listings) == 1
    assert json_ld_listings[0].title == "Standing Desk"
    assert json_ld_listings[0].price == 180.0
    assert json_ld_listings[0].location == "Austin"


@pytest.mark.asyncio
async def test_craigslist_baseline_new_listing_and_price_drop() -> None:
    pages = [STATIC_HTML_RUN_1, STATIC_HTML_RUN_2]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=pages.pop(0))

    db = Database(":memory:")
    try:
        job = db.create_job(
            name="Seattle Bikes <= $400",
            skill="craigslist",
            config={
                "subdomain": "seattle",
                "category": "bia",
                "max_price": 400,
                "notify_on": "both",
                "price_drop_only": True,
            },
            interval_minutes=30,
            channel_id=1,
            thread_id=2,
        )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            skill = CraigslistSkill(http_client=client)

            # First run: baseline only (filters out $1,200 listing)
            res1 = await skill.run(job, db)
            assert res1.baseline is True
            assert res1.total_checked == 1
            assert len(res1.notifications) == 1
            assert res1.notifications[0].kind == "summary"

            job = db.mark_job_run(job.id, mark_initialized=True)
            assert job is not None

            # Second run: detects price drop ($350 -> $290) AND new listing ($380)
            res2 = await skill.run(job, db)
            assert res2.baseline is False
            kinds = {n.kind for n in res2.notifications}
            assert kinds == {"price_change", "new"}

            price_alert = next(n for n in res2.notifications if n.kind == "price_change")
            assert price_alert.old_price == 350.0
            assert price_alert.price == 290.0

            new_alert = next(n for n in res2.notifications if n.kind == "new")
            assert new_alert.title == "Specialized Gravel Bike"
            assert new_alert.price == 380.0
    finally:
        db.close()


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://craigslist.org@169.254.169.254/latest/meta-data/",
        "http://craigslist.org@127.0.0.1:8000/admin",
        "https://craigslist.org.attacker.com/search/sss",
        "https://evilcraigslist.org/search/sss",
        "https://user:pass@seattle.craigslist.org/search/sss",
        "file:///etc/passwd",
    ],
)
def test_craigslist_url_rejects_ssrf_bypasses(bad_url: str) -> None:
    with pytest.raises(ValueError, match="craigslist.org"):
        CraigslistConfig.from_dict({"url": bad_url})


@pytest.mark.asyncio
async def test_craigslist_fetch_blocks_off_domain_redirect_and_allows_craigslist_redirect() -> None:
    requested_hosts: list[str] = []

    def bad_redirect_handler(request: httpx.Request) -> httpx.Response:
        requested_hosts.append(request.url.host)
        return httpx.Response(302, headers={"Location": "http://127.0.0.1:8080/internal"})

    cfg = CraigslistConfig.from_dict({"url": "https://seattle.craigslist.org/search/bia"})
    async with httpx.AsyncClient(transport=httpx.MockTransport(bad_redirect_handler)) as client:
        skill = CraigslistSkill(http_client=client)
        with pytest.raises(ValueError, match="non-craigslist.org"):
            await skill.fetch_listings(cfg)
    assert requested_hosts == ["seattle.craigslist.org"]

    def good_redirect_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "craigslist.org":
            return httpx.Response(302, headers={"Location": "https://seattle.craigslist.org/search/bia"})
        return httpx.Response(200, text=STATIC_HTML_RUN_1)

    cfg2 = CraigslistConfig.from_dict({"url": "https://craigslist.org/search/bia"})
    async with httpx.AsyncClient(transport=httpx.MockTransport(good_redirect_handler)) as client:
        skill = CraigslistSkill(http_client=client)
        _, listings = await skill.fetch_listings(cfg2)
    assert len(listings) == 2


def test_parse_json_ld_preserves_multiple_urlless_listings() -> None:
    html = """
    <html><head>
    <script type="application/ld+json">
    {
      "@context": "https://schema.org",
      "@type": "ItemList",
      "itemListElement": [
        {"@type": "ListItem", "position": 1, "item": {"name": "Trek Domane", "offers": {"price": "350"}}},
        {"@type": "ListItem", "position": 2, "item": {"name": "Giant Defy", "offers": {"price": "320"}}},
        {"@type": "ListItem", "position": 3, "item": {"name": "Cannondale Synapse", "offers": {"price": "390"}}}
      ]
    }
    </script>
    </head><body></body></html>
    """
    listings = parse_craigslist_html(html, "https://seattle.craigslist.org/search/bia")
    assert len(listings) == 3
    assert len({item.item_key for item in listings}) == 3
    assert [item.title for item in listings] == ["Trek Domane", "Giant Defy", "Cannondale Synapse"]


def test_parse_price_handles_international_currencies_booleans_and_prose() -> None:
    assert parse_price("€199") == 199.0
    assert parse_price("£150.50") == 150.5
    assert parse_price("249.99 CAD") == 249.99
    assert parse_price("CAD 1,299") == 1299.0
    assert parse_price("CA$329.00") == 329.0
    assert parse_price("-50") == -50.0
    assert parse_price(True) is None
    assert parse_price(False) is None
    assert parse_price("Trek 2024 Road Bike") is None
