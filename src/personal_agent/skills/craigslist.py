"""Craigslist listing & price-change watcher skill (lightweight HTTP + BeautifulSoup)."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urlencode, urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from personal_agent.db import Database, Job, SeenItemInput
from personal_agent.skills import Notification, SkillRunResult

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

POST_ID_RE = re.compile(r"/(\d{7,12})\.html")
PRICE_RE = re.compile(
    r"(?:(?:(?:CA|US|AU|NZ)\$|[$€£¥])\s*|\b(?:CAD|USD|EUR|GBP|AUD|JPY)\s+)([\d,]+(?:\.\d{1,2})?)",
    re.IGNORECASE,
)
PRICE_SUFFIX_RE = re.compile(
    r"^\s*([+-]?[\d,]+(?:\.\d{1,2})?)\s*(?:CAD|USD|EUR|GBP|AUD|JPY)\s*$",
    re.IGNORECASE,
)
PLAIN_NUMBER_RE = re.compile(r"^[+-]?[\d,]+(?:\.\d+)?$")

NotifyMode = Literal["both", "new", "price_change"]


def is_valid_craigslist_url(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    host = (parsed.hostname or "").lower().rstrip(".")
    return host == "craigslist.org" or host.endswith(".craigslist.org")


@dataclass(frozen=True)
class CraigslistConfig:
    subdomain: str | None = None
    url: str | None = None
    category: str = "sss"
    query: str | None = None
    min_price: float | None = None
    max_price: float | None = None
    postal: str | None = None
    search_distance: int | None = None
    notify_on: NotifyMode = "both"
    price_drop_only: bool = False

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CraigslistConfig":
        raw_url = raw.get("url")
        raw_subdomain = raw.get("subdomain")
        url: str | None = None
        subdomain: str | None = None

        if raw_url:
            candidate = str(raw_url).strip()
            if not is_valid_craigslist_url(candidate):
                raise ValueError("Craigslist URL must be a valid craigslist.org link.")
            url = candidate
        elif raw_subdomain:
            subdomain = normalize_subdomain(str(raw_subdomain))
        else:
            raise ValueError(
                "Provide either a Craigslist area/subdomain (e.g. 'seattle') or a Craigslist search URL."
            )

        category = str(raw.get("category") or "sss").strip().lower()
        if not re.fullmatch(r"[a-z]{3}", category):
            category = "sss"

        query = str(raw["query"]).strip() if raw.get("query") else None
        min_price = parse_price(raw.get("min_price"))
        max_price = parse_price(raw.get("max_price"))
        if min_price is not None and max_price is not None and min_price > max_price:
            raise ValueError("min_price cannot be greater than max_price.")

        postal = str(raw["postal"]).strip() if raw.get("postal") else None
        search_distance = (
            max(1, int(float(raw["search_distance"])))
            if raw.get("search_distance") is not None
            else None
        )

        raw_notify = str(raw.get("notify_on") or "both").strip().lower()
        notify_on: NotifyMode = (
            raw_notify if raw_notify in {"both", "new", "price_change"} else "both"  # type: ignore[assignment]
        )

        return cls(
            subdomain=subdomain,
            url=url,
            category=category,
            query=query,
            min_price=min_price,
            max_price=max_price,
            postal=postal,
            search_distance=search_distance,
            notify_on=notify_on,
            price_drop_only=bool(raw.get("price_drop_only", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "category": self.category,
            "notify_on": self.notify_on,
            "price_drop_only": self.price_drop_only,
        }
        if self.url is not None:
            out["url"] = self.url
        if self.subdomain is not None:
            out["subdomain"] = self.subdomain
        if self.query is not None:
            out["query"] = self.query
        if self.min_price is not None:
            out["min_price"] = self.min_price
        if self.max_price is not None:
            out["max_price"] = self.max_price
        if self.postal is not None:
            out["postal"] = self.postal
        if self.search_distance is not None:
            out["search_distance"] = self.search_distance
        return out

    def search_url(self) -> str:
        if self.url:
            return self.url
        assert self.subdomain is not None
        base_url = f"https://{self.subdomain}.craigslist.org/search/{self.category}"
        params: dict[str, Any] = {}
        if self.query:
            params["query"] = self.query
        if self.min_price is not None:
            params["min_price"] = int(self.min_price)
        if self.max_price is not None:
            params["max_price"] = int(self.max_price)
        if self.postal:
            params["postal"] = self.postal
        if self.search_distance is not None:
            params["search_distance"] = self.search_distance
        return f"{base_url}?{urlencode(params)}" if params else base_url

    def format_summary(self) -> str:
        parts: list[str] = []
        if self.url:
            parts.append(f"URL: {self.url}")
        else:
            parts.append(f"Area: `{self.subdomain}` (`{self.category}`)")
        if self.query:
            parts.append(f"Query: `{self.query}`")
        if self.min_price is not None or self.max_price is not None:
            lo = format_price(self.min_price) if self.min_price is not None else "$0"
            hi = format_price(self.max_price) if self.max_price is not None else "any"
            parts.append(f"Price: {lo} - {hi}")
        if self.postal:
            dist = f" ({self.search_distance} mi)" if self.search_distance else ""
            parts.append(f"Near: `{self.postal}`{dist}")
        drop_note = " (drops only)" if self.price_drop_only else ""
        parts.append(f"Alerts: `{self.notify_on}`{drop_note}")
        return " | ".join(parts)

    def matches_price(self, price: float | None) -> bool:
        if self.min_price is None and self.max_price is None:
            return True
        if price is None:
            return False
        if self.min_price is not None and price < self.min_price:
            return False
        if self.max_price is not None and price > self.max_price:
            return False
        return True


def parse_price(raw: str | int | float | None) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    text = str(raw).strip()
    if not text:
        return None
    match = PRICE_RE.search(text)
    if match:
        return float(match.group(1).replace(",", ""))
    suffix_match = PRICE_SUFFIX_RE.match(text)
    if suffix_match:
        return float(suffix_match.group(1).replace(",", ""))
    if PLAIN_NUMBER_RE.match(text):
        return float(text.replace(",", ""))
    return None


def format_price(price: float | None) -> str:
    if price is None:
        return "N/A"
    if price.is_integer():
        return f"${int(price):,}"
    return f"${price:,.2f}"


def extract_item_key(url: str) -> str:
    match = POST_ID_RE.search(url)
    if match:
        return f"cl:{match.group(1)}"
    parsed = urlparse(url)
    base = f"url:{parsed.netloc}{parsed.path}"
    return f"{base}#{parsed.fragment}" if parsed.fragment else base


def normalize_subdomain(raw: str) -> str:
    cleaned = raw.strip().lower()
    cleaned = re.sub(r"^https?://", "", cleaned)
    cleaned = cleaned.split("/")[0]
    cleaned = cleaned.replace(".craigslist.org", "")
    cleaned = re.sub(r"[^a-z0-9-]", "", cleaned)
    if not cleaned:
        raise ValueError("Invalid Craigslist subdomain.")
    return cleaned


def build_search_url(config: CraigslistConfig | dict[str, Any]) -> str:
    cfg = config if isinstance(config, CraigslistConfig) else CraigslistConfig.from_dict(config)
    return cfg.search_url()


def _make_listing(
    *,
    title: str,
    url: str,
    price: float | None,
    location: str | None = None,
) -> SeenItemInput:
    return SeenItemInput(
        item_key=extract_item_key(url),
        title=title.strip() or "Untitled",
        url=url,
        price=price,
        location=location.strip() if location and location.strip() else None,
    )


def _dedupe_listings(items: Iterable[SeenItemInput]) -> list[SeenItemInput]:
    unique: dict[str, SeenItemInput] = {}
    for item in items:
        unique.setdefault(item.item_key, item)
    return list(unique.values())


def _parse_static_html(soup: BeautifulSoup, base_url: str) -> list[SeenItemInput]:
    items: list[SeenItemInput] = []
    for li in soup.select("li.cl-static-search-result"):
        anchor = li.find("a", href=True)
        if not anchor:
            continue
        url = urljoin(base_url, str(anchor["href"]).strip())
        title_el = li.select_one(".title")
        title = (
            title_el.get_text(" ", strip=True)
            if title_el
            else str(li.get("title") or anchor.get_text(" ", strip=True) or "Untitled")
        )
        price_el = li.select_one(".price")
        loc_el = li.select_one(".location")
        items.append(
            _make_listing(
                title=title,
                url=url,
                price=parse_price(price_el.get_text(" ", strip=True) if price_el else None),
                location=loc_el.get_text(" ", strip=True) if loc_el else None,
            )
        )
    return items


def _parse_json_ld(soup: BeautifulSoup, base_url: str) -> list[SeenItemInput]:
    items: list[SeenItemInput] = []
    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw_json = (script.string or script.get_text() or "").strip()
        if not raw_json:
            continue
        try:
            data = json.loads(raw_json)
        except json.JSONDecodeError:
            continue

        for entry in data if isinstance(data, list) else [data]:
            item_list = entry.get("itemListElement") if isinstance(entry, dict) else None
            if not isinstance(item_list, list):
                continue
            for idx, elem in enumerate(item_list):
                if not isinstance(elem, dict):
                    continue
                item = elem.get("item") if isinstance(elem.get("item"), dict) else elem
                title = str(item.get("name") or "").strip()
                if not title:
                    continue
                raw_url = str(item.get("url") or elem.get("url") or "").strip()
                offers = item.get("offers") if isinstance(item.get("offers"), dict) else {}
                avail_at = offers.get("availableAtOrFrom")
                addr = avail_at.get("address") if isinstance(avail_at, dict) else None
                loc = addr.get("addressLocality") if isinstance(addr, dict) else None
                if raw_url:
                    url = urljoin(base_url, raw_url)
                else:
                    slug_src = f"{title}-{loc}" if loc else title
                    slug = re.sub(r"[^a-z0-9]+", "-", slug_src.lower()).strip("-")[:64]
                    url = f"{base_url}#{slug or f'item-{idx}'}"
                items.append(
                    _make_listing(
                        title=title,
                        url=url,
                        price=parse_price(offers.get("price")),
                        location=str(loc) if loc else None,
                    )
                )
    return items


def _parse_legacy_html(soup: BeautifulSoup, base_url: str) -> list[SeenItemInput]:
    items: list[SeenItemInput] = []
    for li in soup.select("li.result-row"):
        anchor = li.select_one("a.result-title[href]") or li.find("a", href=True)
        if not anchor:
            continue
        url = urljoin(base_url, str(anchor["href"]).strip())
        price_el = li.select_one(".result-price")
        hood_el = li.select_one(".result-hood")
        items.append(
            _make_listing(
                title=anchor.get_text(" ", strip=True),
                url=url,
                price=parse_price(price_el.get_text(" ", strip=True) if price_el else None),
                location=hood_el.get_text(" ", strip=True).strip("() ") if hood_el else None,
            )
        )
    return items


def _parse_rss(soup: BeautifulSoup, _base_url: str) -> list[SeenItemInput]:
    items: list[SeenItemInput] = []
    for entry in soup.find_all("item"):
        title_el = entry.find("title")
        link_el = entry.find("link")
        if not title_el or not link_el:
            continue
        raw_title = title_el.get_text(" ", strip=True)
        url = link_el.get_text(" ", strip=True)
        items.append(_make_listing(title=raw_title, url=url, price=parse_price(raw_title)))
    return items


_HTML_PARSERS = (_parse_static_html, _parse_json_ld, _parse_legacy_html, _parse_rss)


def parse_craigslist_html(html: str, base_url: str) -> list[SeenItemInput]:
    """Parse Craigslist search results using a 4-tier fallback strategy."""
    soup = BeautifulSoup(html, "html.parser")
    for parser in _HTML_PARSERS:
        if parsed := parser(soup, base_url):
            return _dedupe_listings(parsed)
    return []


class CraigslistSkill:
    name = "craigslist"
    prompt_spec = """
Skill: "craigslist"
Purpose: Monitor Craigslist search listings in an area and notify on new listings and/or price changes.
Config JSON fields:
- "subdomain": Craigslist city/area subdomain (e.g. "seattle", "sfbay", "austin", "newyork", "denver", "portland"). Required unless "url" is provided.
- "url": Optional direct Craigslist search URL if the user pasted one.
- "category": Craigslist search category code (default "sss" for all for-sale; common codes: "bia" bikes, "cta" cars+trucks, "apa" apartments, "ela" electronics, "fua" furniture, "mca" motorcycles, "zip" free stuff).
- "query": Optional search keywords (e.g. "road bike", "standing desk").
- "min_price": Optional minimum price number (or null).
- "max_price": Optional maximum price number (or null).
- "postal": Optional ZIP/postal code string (or null).
- "search_distance": Optional radius in miles integer (or null).
- "notify_on": "both" (default), "new", or "price_change".
- "price_drop_only": boolean (default false). Set true if the user only wants alerts when a price drops.
""".strip()

    def __init__(self, http_client: httpx.AsyncClient | None = None) -> None:
        self._http_client = http_client

    def validate_config(self, config: dict[str, Any]) -> dict[str, Any]:
        return CraigslistConfig.from_dict(config).to_dict()

    def format_config(self, config: dict[str, Any]) -> str:
        return CraigslistConfig.from_dict(config).format_summary()

    async def _get_with_validated_redirects(
        self,
        client: httpx.AsyncClient,
        url: str,
        *,
        max_redirects: int = 5,
    ) -> httpx.Response:
        current_url = url
        for _ in range(max_redirects + 1):
            if not is_valid_craigslist_url(current_url):
                raise ValueError("Refusing to follow redirect to a non-craigslist.org URL.")
            response = await client.get(
                current_url,
                headers=DEFAULT_HEADERS,
                follow_redirects=False,
                timeout=20.0,
            )
            if response.is_redirect and "location" in response.headers:
                current_url = urljoin(str(response.url), response.headers["location"].strip())
                continue
            return response
        raise ValueError("Too many redirects while fetching Craigslist search.")

    async def fetch_listings(self, cfg: CraigslistConfig) -> tuple[str, list[SeenItemInput]]:
        search_url = cfg.search_url()
        if self._http_client is not None:
            response = await self._get_with_validated_redirects(self._http_client, search_url)
        else:
            async with httpx.AsyncClient(
                headers=DEFAULT_HEADERS,
                follow_redirects=False,
                timeout=20.0,
            ) as client:
                response = await self._get_with_validated_redirects(client, search_url)

        response.raise_for_status()
        listings = parse_craigslist_html(response.text, str(response.url))
        return search_url, [item for item in listings if cfg.matches_price(item.price)]

    async def run(self, job: Job, db: Database) -> SkillRunResult:
        cfg = CraigslistConfig.from_dict(job.config)
        search_url, listings = await self.fetch_listings(cfg)
        seen = db.get_seen_items(job.id) if job.initialized else {}

        # Always persist the latest snapshot in one batched transaction.
        db.upsert_seen_items(job_id=job.id, items=listings)

        if not job.initialized:
            return self._build_baseline_result(job, search_url, listings)

        return self._diff_listings(cfg, listings, seen)

    def _build_baseline_result(
        self,
        job: Job,
        search_url: str,
        listings: list[SeenItemInput],
    ) -> SkillRunResult:
        sample = listings[:10]
        sample_lines = [
            f"- [{item.title}]({item.url}) — **{format_price(item.price)}**"
            + (f" ({item.location})" if item.location else "")
            for item in sample
        ]
        desc = (
            f"Tracking **{len(listings)}** current listings from [Craigslist search]({search_url}).\n"
            "I'll post alerts here whenever new matches or price changes appear.\n"
            "Ask me in this thread anytime to list more results or compare prices."
        )
        if sample_lines:
            desc += (
                f"\n\n**Sample current matches (showing {len(sample)} of {len(listings)}):**\n"
                + "\n".join(sample_lines)
            )
        return SkillRunResult(
            notifications=[
                Notification(
                    title=f"Baseline ready: {job.name}",
                    description=desc,
                    kind="summary",
                    url=search_url,
                )
            ],
            summary=f"Indexed {len(listings)} baseline listings.",
            total_checked=len(listings),
            baseline=True,
        )

    def _diff_listings(
        self,
        cfg: CraigslistConfig,
        listings: list[SeenItemInput],
        seen: dict[str, Any],
    ) -> SkillRunResult:
        notifications: list[Notification] = []
        new_count = 0
        price_change_count = 0

        for item in listings:
            prev = seen.get(item.item_key)
            loc_line = f"Location: {item.location}\n" if item.location else ""

            if prev is None:
                new_count += 1
                if cfg.notify_on in {"both", "new"}:
                    notifications.append(
                        Notification(
                            title=item.title,
                            description=f"{loc_line}Price: **{format_price(item.price)}**",
                            kind="new",
                            url=item.url,
                            price=item.price,
                            location=item.location,
                        )
                    )
                continue

            if item.price is None or prev.price is None or item.price == prev.price:
                continue

            delta = item.price - prev.price
            if cfg.notify_on in {"both", "price_change"} and (not cfg.price_drop_only or delta < 0):
                price_change_count += 1
                direction = "dropped" if delta < 0 else "increased"
                notifications.append(
                    Notification(
                        title=item.title,
                        description=(
                            f"{loc_line}"
                            f"Price {direction}: ~~{format_price(prev.price)}~~ -> "
                            f"**{format_price(item.price)}** ({delta:+,.0f})"
                        ),
                        kind="price_change",
                        url=item.url,
                        price=item.price,
                        old_price=prev.price,
                        location=item.location,
                    )
                )

        return SkillRunResult(
            notifications=notifications,
            summary=(
                f"Checked {len(listings)} listings: "
                f"{new_count} new, {price_change_count} price changes."
            ),
            total_checked=len(listings),
            baseline=False,
        )
