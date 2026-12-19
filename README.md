# Personal Agent (v1)

A minimal, single-process personal workflow agent you talk to over **Discord**.

- **One Discord thread per workflow** (reply right inside a thread to pause, tweak filters, ask about tracked listings, check now, or delete).
- **LLM:** Local **Antigravity CLI (`agy`)** in headless JSON mode (`--mode plan --disable-slash-commands`) using your **Google AI Pro** subscription, with persistent multi-turn chat history per Discord channel/thread stored in SQLite.
- **SQLite + in-process async scheduler:** Batched WAL-mode SQLite writes, jittered exponential backoff on fetch errors, state-change-only error alerts, and auto-pause after 5 consecutive failures.
- **Modular skills (`src/personal_agent/skills/`):**
  - **General AI Web Watcher (`web_watch`)** — powered by `agy --mode auto --sandbox` with a workspace-scoped **Playwright Browser MCP** (`@playwright/mcp`), tracks live deals across retailers (AliExpress, Amazon.ca, Best Buy, Costco, etc.), flight prices, restocks, or any web-searchable criteria with target-price & price-drop alerts.
  - **One-Off Live Research (`research`)** — browses live websites with Playwright MCP pre-configured for your region/shipping city (default: **Vancouver, BC, Canada / CAD**) to verify real prices, direct product URLs, and shipping eligibility.
  - **Craigslist Watcher (`craigslist`)** — fast, zero-LLM HTTP + BeautifulSoup watcher for Craigslist areas/URLs.

## Setup

### 1. Install dependencies (local dev)
```bash
uv sync --extra dev
```

### 2. Sign in to Antigravity CLI (`agy`) & install Playwright MCP (for live browsing)
Make sure `agy` is installed and signed into your Google AI Pro account (`agy --help` / `agy usage`).

For live website browsing (verifying real prices & Canada/Vancouver shipping on dynamic stores like AliExpress, Amazon.ca, Best Buy, etc.), install `@playwright/mcp` and Chromium (Node >= 20; already bundled in the Docker image):
```bash
npm install -g @playwright/mcp
npx --prefix "$(npm root -g)/@playwright/mcp" playwright install chromium
```
*(If `playwright-mcp` is not on `PATH` or `BROWSER_MCP_ENABLED=false`, research gracefully falls back to `search_web`.)*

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
- `ALLOWED_USER_IDS`

### 5. Run locally
```bash
uv run python -m personal_agent
```

### 6. Deploy with Coolify (Docker)
This repo includes a [Dockerfile](Dockerfile) (`python:3.12-slim` + `uv` + Node 22 + `@playwright/mcp` + headless Chromium).

1. **Create Resource in Coolify:** New Resource → Application → Git Repository (`personal-agent`, branch `main`).
2. **Build Pack:** `Dockerfile`.
3. **Domains / Ports:** Leave **empty** (Discord bots connect outbound over WebSocket).
4. **Healthcheck:** **Disable** HTTP healthchecks (nothing listens on an HTTP port).
5. **Environment Variables** (*Available at Runtime*):
   - `DISCORD_BOT_TOKEN`
   - `ALLOWED_USER_IDS`
   - `ALLOWED_CHANNEL_IDS` *(optional)*
   - `AGY_MODEL` *(optional — leave blank for default, or pick from `agy models`)*
   - `AGY_EFFORT` *(optional, defaults to `low`)*
   - `DATABASE_PATH=/app/data/agent.db`
6. **Persistent Storages** (*Storages* tab — add all 3):
   - **SQLite data** (Volume or Bind Mount): `/app/data`
   - **`agy` binary** (Bind Mount, read-only): `/home/mika/.local/bin/agy` → `/usr/local/bin/agy`
   - **`agy` auth & runtime** (Bind Mount, read-write): `/home/mika/.gemini/antigravity-cli` → `/root/.gemini/antigravity-cli`
7. **Deploy** (stop any local copy first so two instances don't share the same Discord bot token).

*(Tip: If `agy` ever has issues sharing its daemon socket inside Docker, run it natively on the host with [deploy/personal-agent.service](deploy/personal-agent.service) — zero bind mounts needed.)*

### 7. CI/CD Auto-Deploy (GitHub Actions → Tailscale → Coolify)
[.github/workflows/deploy.yml](.github/workflows/deploy.yml) runs `uv lock --check`, `pytest`, `docker build`, and a container smoke test on every PR/push, then triggers Coolify over Tailscale on pushes to `main`.

Configure the GitHub repository secrets/variables:
- **Secrets:** `TS_OAUTH_CLIENT_ID`, `TS_OAUTH_SECRET`, `COOLIFY_API_TOKEN`, `COOLIFY_BASE_URL` *(or `COOLIFY_WEBHOOK_URL`)*
- **Variable:** `COOLIFY_APP_UUID`

## Example Discord Prompts
In a server text channel:
- *"Find the best deal for AirPods Pro 2 across Canadian retailers right now"* *(one-off live research)*
- *"Track AirPods Pro 2 across Best Buy, Amazon, and Costco every 6 hours and alert me if they drop under $250 CAD"* *(AI web watcher)*
- *"Track round-trip flights from YVR to Tokyo in October and notify me if anything appears under $900 CAD"* *(AI web watcher)*
- *"Keep track of all craigslist bike listings in seattle under $400 and notify me on new posts or price drops"* *(Craigslist watcher)*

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
