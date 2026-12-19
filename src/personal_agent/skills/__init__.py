"""Modular workflow skill registry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from personal_agent.db import Database, Job


@dataclass
class Notification:
    title: str
    description: str
    kind: str = "info"  # "new" | "price_change" | "summary" | "info"
    url: str | None = None
    price: float | None = None
    old_price: float | None = None
    location: str | None = None


@dataclass
class SkillRunResult:
    notifications: list[Notification] = field(default_factory=list)
    summary: str = ""
    total_checked: int = 0
    baseline: bool = False


class Skill(Protocol):
    name: str
    prompt_spec: str

    def validate_config(self, config: dict[str, Any]) -> dict[str, Any]: ...

    def format_config(self, config: dict[str, Any]) -> str: ...

    async def run(self, job: Job, db: Database) -> SkillRunResult: ...


class SkillRegistry:
    def __init__(self) -> None:
        self._skills: dict[str, Skill] = {}

    def register(self, skill: Skill) -> None:
        self._skills[skill.name.lower()] = skill

    def get(self, name: str) -> Skill | None:
        return self._skills.get(name.lower())

    def all_skills(self) -> list[Skill]:
        return list(self._skills.values())

    def build_prompt_descriptions(self) -> str:
        return "\n\n".join(skill.prompt_spec.strip() for skill in self._skills.values())


def create_default_registry(
    researcher: Any | None = None,
    *,
    default_region: str = "Canada",
    default_currency: str = "CAD",
    default_city: str | None = None,
    default_postal_code: str | None = None,
) -> SkillRegistry:
    from personal_agent.skills.craigslist import CraigslistSkill
    from personal_agent.skills.web_watch import WebWatchSkill

    registry = SkillRegistry()
    registry.register(CraigslistSkill())
    if researcher is not None:
        registry.register(
            WebWatchSkill(
                researcher,
                default_region=default_region,
                default_currency=default_currency,
                default_city=default_city,
                default_postal_code=default_postal_code,
            )
        )
    return registry
