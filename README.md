# Personal Agent (v1)

A minimal, single-process personal workflow agent you talk to over **Discord**.

- **One Discord thread per workflow** (reply right inside a thread to pause, tweak filters, ask about tracked listings, check now, or delete).
- **LLM:** Direct **Gemini REST API** via `httpx` (native JSON mode, `gemini-2.5-flash` default) with persistent multi-turn chat history per Discord channel/thread stored in SQLite — zero Node.js or CLI subprocess overhead.
- **SQLite + in-process async scheduler:** Batched WAL-mode SQLite writes, jittered exponential backoff on fetch errors, state-change-only error alerts, and auto-pause after 5 consecutive failures.
- **Modular skills (`src/personal_agent/skills/`):** Ships with a lightweight **Craigslist Watcher** (`httpx` + `beautifulsoup4`) that tracks new listings and price changes.

## Setup

### 1. Install dependencies (local dev)
```bash
uv sync --extra dev
```

### 2. Get a Gemini API Key
Create an API key in [Google AI Studio](https://aistudio.google.com/).

### 3. Create a Discord Bot
1. Go to the [Discord Developer Portal](https://discord.com/developers/applications) and create a **New Application**.
2. Open the **Bot** tab:
   - Copy the **Bot Token**.
   - Enable **Message Content Intent** under *Privileged Gateway Intents*.
3. Open **OAuth2 -> URL Generator**:
   - Scopes: `bot`
   - Permissions: `View Channels`, `Send Messages`, `Send Messages in Threads`, `Create Public Threads`, `Manage Threads`, `Embed Links`, `Read Message History`
   - Invite the bot to your personal Discord server.
4. Enable **Developer Mode** in Discord settings, right-click your username -> **Copy User ID**.

### 4. Configure `.env` (for local runs)
```bash
cp .env.example .env
```
Fill in:
- `DISCORD_BOT_TOKEN`
- `GEMINI_API_KEY`
- `ALLOWED_USER_IDS`

### 5. Run locally
```bash
uv run python -m personal_agent
```

### 6. Deploy with Coolify (Recommended)
This repo includes a minimal Python-only [Dockerfile](Dockerfile) (`python:3.12-slim` + `uv`).

1. **Create Resource in Coolify:** New Resource → Application → Git Repository (`personal-agent`, branch `main`).
2. **Build Pack:** `Dockerfile`.
3. **Domains / Ports:** Leave **empty** (Discord bots connect outbound over WebSocket).
4. **Healthcheck:** **Disable** HTTP healthchecks (nothing listens on an HTTP port).
5. **Environment Variables** (*Available at Runtime*):
   - `DISCORD_BOT_TOKEN`
   - `GEMINI_API_KEY`
   - `ALLOWED_USER_IDS`
   - `ALLOWED_CHANNEL_IDS` *(optional)*
   - `GEMINI_MODEL` *(optional, defaults to `gemini-2.5-flash`)*
   - `DATABASE_PATH=/app/data/agent.db`
6. **Persistent Storage** (*Storages* tab):
   - **SQLite data** (Volume or Bind Mount): `/app/data`
7. **Deploy** (stop any local copy first so two instances don't share the same Discord bot token).

### 7. CI/CD Auto-Deploy (GitHub Actions → Tailscale → Coolify)
[.github/workflows/deploy.yml](.github/workflows/deploy.yml) runs `uv lock --check`, `pytest`, `docker build`, and a container smoke test on every PR/push, then triggers Coolify over Tailscale on pushes to `main`.

Configure the GitHub repository secrets/variables:
- **Secrets:** `TS_OAUTH_CLIENT_ID`, `TS_OAUTH_SECRET`, `COOLIFY_API_TOKEN`, `COOLIFY_BASE_URL` *(or `COOLIFY_WEBHOOK_URL`)*
- **Variable:** `COOLIFY_APP_UUID`

*(You can also test the container locally with `docker compose up --build -d`, or run directly on a host with [deploy/personal-agent.service](deploy/personal-agent.service).)*

## Example Discord Prompts
In a server text channel:
- *"Keep track of all craigslist bike listings in seattle under $400 and notify me on new posts or price drops"*
- *"Watch https://sfbay.craigslist.org/search/ela?query=mac+mini every 15 minutes and alert me on price changes"*

Inside a workflow's thread:
- *"Lower the max price to $320"*
- *"Show all tracked listings and highlight any below average price"*
- *"Check every 10 minutes"*
- *"Check now"* / *"Pause this"* / *"Delete this"*

Quick commands (no LLM needed): `!help`, `!status`, `!jobs`, `!check [id]`, `!pause [id]`, `!resume [id]`, `!delete [id]`, `!reset` (clears recent chat memory for that channel/thread).

## Tests
```bash
uv run pytest -v
```
