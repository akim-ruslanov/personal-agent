"""CLI entrypoint for running the personal agent."""

from __future__ import annotations

import logging
import sys

from personal_agent.bot import PersonalAgentBot
from personal_agent.config import Settings
from personal_agent.db import Database
from personal_agent.llm import LLMRouter
from personal_agent.skills import create_default_registry


def main() -> None:
    settings = Settings.from_env()
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    try:
        settings.validate_for_bot()
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        print("Copy .env.example to .env and fill in the required values.", file=sys.stderr)
        sys.exit(1)

    db = Database(settings.database_path)
    llm = LLMRouter(settings)
    registry = create_default_registry(
        researcher=llm,
        default_region=settings.default_region,
        default_currency=settings.default_currency,
        default_city=settings.default_city,
        default_postal_code=settings.default_postal_code,
    )

    bot = PersonalAgentBot(
        settings=settings,
        db=db,
        llm=llm,
        registry=registry,
    )
    bot.run(settings.discord_bot_token, log_handler=None)


if __name__ == "__main__":
    main()
