"""General-purpose AI web watcher skill (multi-site deals, flight tracking, restocks, news)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Literal, Protocol
from urllib.parse import urlparse

from personal_agent.browser import format_location_label
from personal_agent.db import Database, Job, SeenItem, SeenItemInput
from personal_agent.skills import Notification, SkillRunResult
from personal_agent.skills.craigslist import format_price, parse_price

NotifyMode = Literal["both", "new", "price_change"]
SLUG_RE = re.compile(r"[^a-z0-9]+")


class StructuredResearcher(Protocol):
    async def research_json(self, prompt: str) -> dict[str, Any]: ...


def _strip_web_prefix(key: str) -> str:
    cleaned = key.strip()
    while cleaned.lower().startswith("web:"):
        cleaned = cleaned[4:].strip()
    return cleaned


def _slugify(text: str) -> str:
    slug = SLUG_RE.sub("-", text.lower()).strip("-")
    return slug[:64] or "item"


def _format_money(price: float | None, currency: str) -> str:
    if price is None:
        return "N/A"
    formatted = format_price(price)
    return f"{formatted} {currency}" if currency else formatted


def _clean_url(raw: Any) -> str | None:
    if not raw:
        return None
    url = str(raw).strip()
    parsed = urlparse(url)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return url
    return None


@dataclass(frozen=True)
class WebWatchConfig:
    query: str
    target_price: float | None = None
    region: str = "Canada"
    city: str | None = None
    postal_code: str | None = None
    currency: str = "CAD"
    sites: tuple[str, ...] = ()
    notify_on: NotifyMode = "both"
    price_drop_only: bool = False

    @classmethod
    def from_dict(
        cls,
        raw: dict[str, Any],
        *,
        default_region: str = "Canada",
        default_currency: str = "CAD",
        default_city: str | None = None,
        default_postal_code: str | None = None,
    ) -> "WebWatchConfig":
        query = str(raw.get("query") or "").strip()
        if not query:
            raise ValueError("Provide a 'query' describing what product, deal, flight, or topic to watch.")

        target_price = parse_price(raw.get("target_price"))
        if target_price is not None and target_price < 0:
            raise ValueError("target_price cannot be negative.")

        region = str(raw.get("region") or default_region).strip() or default_region
        raw_city = raw.get("city")
        city = (
            str(raw_city).strip() or None
            if raw_city is not None
            else (default_city.strip() if default_city and default_city.strip() else None)
        )
        raw_postal = raw.get("postal_code")
        postal_code = (
            str(raw_postal).strip() or None
            if raw_postal is not None
            else (
                default_postal_code.strip()
                if default_postal_code and default_postal_code.strip()
                else None
            )
        )

        currency = str(raw.get("currency") or default_currency).strip().upper()
        if not re.fullmatch(r"[A-Z]{3}", currency):
            currency = default_currency

        raw_sites = raw.get("sites")
        sites: list[str] = []
        if isinstance(raw_sites, str):
            sites = [s.strip() for s in raw_sites.split(",") if s.strip()]
        elif isinstance(raw_sites, list):
            sites = [str(s).strip() for s in raw_sites if str(s).strip()]

        raw_notify = str(raw.get("notify_on") or "both").strip().lower()
        notify_on: NotifyMode = (
            raw_notify if raw_notify in {"both", "new", "price_change"} else "both"  # type: ignore[assignment]
        )

        return cls(
            query=query,
            target_price=target_price,
            region=region,
            city=city,
            postal_code=postal_code,
            currency=currency,
            sites=tuple(sites[:10]),
            notify_on=notify_on,
            price_drop_only=bool(raw.get("price_drop_only", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "query": self.query,
            "region": self.region,
            "currency": self.currency,
            "notify_on": self.notify_on,
            "price_drop_only": self.price_drop_only,
        }
        if self.city is not None:
            out["city"] = self.city
        if self.postal_code is not None:
            out["postal_code"] = self.postal_code
        if self.target_price is not None:
            out["target_price"] = self.target_price
        if self.sites:
            out["sites"] = list(self.sites)
        return out

    def location_label(self) -> str:
        return format_location_label(
            region=self.region,
            city=self.city,
            postal_code=self.postal_code,
        )

    def format_summary(self) -> str:
        parts = [f"Watch: `{self.query}`", f"Region: `{self.location_label()}`"]
        if self.target_price is not None:
            parts.append(f"Target: <= {_format_money(self.target_price, self.currency)}")
        else:
            parts.append(f"Currency: `{self.currency}`")
        if self.sites:
            parts.append("Sites: " + ", ".join(f"`{s}`" for s in self.sites))
        drop_note = " (drops only)" if self.price_drop_only else ""
        parts.append(f"Alerts: `{self.notify_on}`{drop_note}")
        return " | ".join(parts)

    def meets_target(self, price: float | None) -> bool:
        if self.target_price is None:
            return True
        if price is None:
            return False
        return price <= self.target_price


def _build_watch_prompt(cfg: WebWatchConfig, seen: dict[str, SeenItem]) -> str:
    sites_line = (
        f"- Focus especially on these sites/retailers: {', '.join(cfg.sites)}\n"
        if cfg.sites
        else ""
    )
    target_line = (
        f"- User target price threshold: <= {_format_money(cfg.target_price, cfg.currency)}\n"
        if cfg.target_price is not None
        else ""
    )
    prior_items = [
        {
            "item_key": _strip_web_prefix(item.item_key),
            "title": item.title,
            "price": item.price,
            "source": item.location,
            "url": item.url,
        }
        for item in sorted(seen.values(), key=lambda x: x.last_seen_at, reverse=True)[:25]
    ]
    prior_block = (
        f"Previously tracked items (REUSE the exact same `item_key` when reporting the same retailer/product/route so price changes are detected accurately):\n"
        f"{json.dumps(prior_items, ensure_ascii=False)}\n\n"
        if prior_items
        else ""
    )

    location_label = cfg.location_label()

    return (
        "You are running a scheduled web deal & price watcher. Use Playwright browser MCP tools "
        "(`browser_navigate`, `browser_snapshot`, `browser_click`, etc.) when available — plus web search — "
        "to browse real retailer pages and find current, verifiable listings/prices matching the criteria below. "
        "Do NOT modify any local files.\n\n"
        f"Criteria:\n"
        f"- Query: {cfg.query}\n"
        f"- Shipping destination / region: {location_label} (prioritize retailers/websites serving {cfg.region}, "
        f"e.g. local domains like .ca when region is Canada; avoid US-only sites unless requested; verify that physical items actually ship to {location_label})\n"
        f"- Preferred currency: {cfg.currency}\n"
        f"{target_line}"
        f"{sites_line}\n"
        f"{prior_block}"
        "Return ONLY a single valid JSON object with this exact schema:\n"
        "{\n"
        '  "summary": "1-sentence summary of what you found right now",\n'
        '  "findings": [\n'
        "    {\n"
        '      "item_key": "stable-lowercase-slug (e.g. bestbuy-airpods-pro-2 or aircanada-yvr-nrt-oct)",\n'
        '      "title": "Concise listing/deal title",\n'
        '      "url": "https://... (direct retailer/source URL, required)",\n'
        '      "price": 249.99,\n'
        '      "source": "Retailer, airline, or website name",\n'
        '      "note": "Short context (e.g. shipping to Vancouver/Canada, free shipping/Choice, in stock, dates, or caveats)"\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "Rules:\n"
        "- Include up to 10 best/most relevant verified options sorted from best value / lowest price first.\n"
        f"- The browser is pre-seeded with locale/shipping cookies for {location_label} ({cfg.currency}); keep browsing fast "
        f"(<= 5 browser calls total: after `browser_navigate`, prefer a single `browser_evaluate` call to extract structured "
        f"titles, prices, direct URLs, and shipping text instead of paging through long snapshot files, and verify 2–3 top "
        f"product pages for live price & shipping to {location_label}) and exclude items that cannot ship there.\n"
        "- Use numeric `price` (in the requested currency when possible) or null if no clear price is listed.\n"
        "- Only include direct retailer/source URLs you actually verified — NEVER fabricate links/prices and NEVER "
        "return Google/Vertex redirect URLs (`vertexaisearch.cloud.google.com/...`) when you can visit the page.\n"
        "- If a site shows a CAPTCHA or anti-bot verification challenge, do NOT attempt to bypass it — note it in `summary`.\n"
    )


def _parse_findings(raw_payload: dict[str, Any]) -> tuple[str, list[SeenItemInput]]:
    summary = str(raw_payload.get("summary") or "").strip()
    raw_findings = raw_payload.get("findings")
    if not isinstance(raw_findings, list):
        return summary, []

    deduped: dict[str, SeenItemInput] = {}
    for entry in raw_findings:
        if not isinstance(entry, dict):
            continue
        title = str(entry.get("title") or "").strip()
        url = _clean_url(entry.get("url"))
        if not title or not url:
            continue
        source = str(entry.get("source") or "").strip() or urlparse(url).netloc
        raw_key = _strip_web_prefix(str(entry.get("item_key") or ""))
        item_key = f"web:{_slugify(raw_key or f'{source}-{title}')}"
        price = parse_price(entry.get("price"))
        note = str(entry.get("note") or "").strip() or None
        deduped.setdefault(
            item_key,
            SeenItemInput(
                item_key=item_key,
                title=title,
                url=url,
                price=price,
                location=source,
                extra={"note": note} if note else None,
            ),
        )
    return summary, list(deduped.values())


class WebWatchSkill:
    name = "web_watch"
    prompt_spec = """
Skill: "web_watch"
Purpose: General-purpose AI web watcher for tracking deals across multiple retailers (e.g. AirPods, laptops), flight prices, product restocks, or any web-searchable alerts.
Recommended interval_minutes: 180 to 720 (3-12 hours) for retail/flight price tracking unless the user specifies another interval.
Config JSON fields:
- "query": Required clear description of what to watch (e.g. "Apple AirPods Pro 2 USB-C lowest price", "Round-trip flights from YVR to Tokyo in October").
- "region": Optional country/region (default "Canada"; e.g. "Canada", "US").
- "city": Optional shipping city/province (e.g. "Vancouver, BC").
- "postal_code": Optional shipping postal/ZIP code (e.g. "V6B 1A1").
- "target_price": Optional maximum/target price threshold number (or null). When set, alerts only fire for deals at or below target_price.
- "currency": Optional 3-letter currency code (default "CAD", e.g. "CAD", "USD", "EUR").
- "sites": Optional array of preferred retailer/site names (e.g. ["Amazon.ca", "Best Buy Canada", "Costco.ca"]).
- "notify_on": "both" (default), "new", or "price_change".
- "price_drop_only": boolean (default false). Set true if the user only wants alerts when a price drops.
""".strip()

    def __init__(
        self,
        researcher: StructuredResearcher,
        *,
        default_region: str = "Canada",
        default_currency: str = "CAD",
        default_city: str | None = None,
        default_postal_code: str | None = None,
    ) -> None:
        self._researcher = researcher
        self._default_region = default_region
        self._default_currency = default_currency
        self._default_city = default_city
        self._default_postal_code = default_postal_code

    def validate_config(self, config: dict[str, Any]) -> dict[str, Any]:
        return WebWatchConfig.from_dict(
            config,
            default_region=self._default_region,
            default_currency=self._default_currency,
            default_city=self._default_city,
            default_postal_code=self._default_postal_code,
        ).to_dict()

    def format_config(self, config: dict[str, Any]) -> str:
        return WebWatchConfig.from_dict(
            config,
            default_region=self._default_region,
            default_currency=self._default_currency,
            default_city=self._default_city,
            default_postal_code=self._default_postal_code,
        ).format_summary()

    async def run(self, job: Job, db: Database) -> SkillRunResult:
        cfg = WebWatchConfig.from_dict(
            job.config,
            default_region=self._default_region,
            default_currency=self._default_currency,
            default_city=self._default_city,
            default_postal_code=self._default_postal_code,
        )
        seen = db.get_seen_items(job.id) if job.initialized else {}

        prompt = _build_watch_prompt(cfg, seen)
        raw_payload = await self._researcher.research_json(prompt)
        ai_summary, findings = _parse_findings(raw_payload)

        db.upsert_seen_items(job_id=job.id, items=findings)

        if not job.initialized:
            return self._build_baseline_result(job, cfg, ai_summary, findings)

        return self._diff_findings(cfg, ai_summary, findings, seen)

    def _build_baseline_result(
        self,
        job: Job,
        cfg: WebWatchConfig,
        ai_summary: str,
        findings: list[SeenItemInput],
    ) -> SkillRunResult:
        lines: list[str] = []
        for item in findings[:10]:
            note = (item.extra or {}).get("note")
            source = f" ({item.location})" if item.location else ""
            note_suffix = f" — {note}" if note else ""
            hit = " **[MATCH]**" if (cfg.target_price is not None and cfg.meets_target(item.price)) else ""
            lines.append(
                f"- [{item.title}]({item.url}) — **{_format_money(item.price, cfg.currency)}**"
                f"{source}{hit}{note_suffix}"
            )

        header = ai_summary or f"Indexed **{len(findings)}** current option(s)."
        desc = (
            f"{header}\n"
            "I'll post alerts here whenever matching new deals or price changes appear."
        )
        if lines:
            desc += f"\n\n**Current snapshot ({len(lines)} of {len(findings)}):**\n" + "\n".join(lines)

        return SkillRunResult(
            notifications=[
                Notification(
                    title=f"Baseline ready: {job.name}",
                    description=desc,
                    kind="summary",
                )
            ],
            summary=f"Indexed {len(findings)} baseline finding(s).",
            total_checked=len(findings),
            baseline=True,
        )

    def _diff_findings(
        self,
        cfg: WebWatchConfig,
        ai_summary: str,
        findings: list[SeenItemInput],
        seen: dict[str, SeenItem],
    ) -> SkillRunResult:
        notifications: list[Notification] = []
        new_count = 0
        price_change_count = 0

        for item in findings:
            prev = seen.get(item.item_key)
            note = (item.extra or {}).get("note")
            source_line = f"Source: {item.location}\n" if item.location else ""
            note_line = f"\n{note}" if note else ""

            if prev is None:
                if not cfg.meets_target(item.price):
                    continue
                new_count += 1
                if cfg.notify_on in {"both", "new"}:
                    notifications.append(
                        Notification(
                            title=item.title,
                            description=(
                                f"{source_line}Price: **{_format_money(item.price, cfg.currency)}**{note_line}"
                            ),
                            kind="new",
                            url=item.url,
                            price=item.price,
                            location=item.location,
                        )
                    )
                continue

            if item.price is None or prev.price is None or item.price == prev.price:
                continue

            if not cfg.meets_target(item.price):
                continue

            delta = item.price - prev.price
            if cfg.notify_on in {"both", "price_change"} and (not cfg.price_drop_only or delta < 0):
                price_change_count += 1
                direction = "dropped" if delta < 0 else "increased"
                notifications.append(
                    Notification(
                        title=item.title,
                        description=(
                            f"{source_line}"
                            f"Price {direction}: ~~{_format_money(prev.price, cfg.currency)}~~ -> "
                            f"**{_format_money(item.price, cfg.currency)}** ({delta:+,.2f}){note_line}"
                        ),
                        kind="price_change",
                        url=item.url,
                        price=item.price,
                        old_price=prev.price,
                        location=item.location,
                    )
                )

        summary = (
            f"Checked {len(findings)} finding(s): {new_count} new, {price_change_count} price changes."
        )
        if ai_summary:
            summary = f"{summary} {ai_summary}"

        return SkillRunResult(
            notifications=notifications,
            summary=summary,
            total_checked=len(findings),
            baseline=False,
        )
