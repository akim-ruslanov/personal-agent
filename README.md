# Personal Agent (v1)

A minimal, single-process personal workflow agent you talk to over **Discord**.

- **One Discord thread per workflow** (reply right inside a thread to pause, tweak filters, ask about tracked listings, check now, or delete).
- **LLM:** Persistent local **Gemini CLI (`gemini --acp`)** process over JSON-RPC using your Google AI Pro login — live multi-turn sessions per Discord channel/thread, timeout cancellation (`session/cancel`), and automatic restart on crash.
- **SQLite + in-process async scheduler:** Batched WAL-mode SQLite writes, jittered exponential backoff on fetch errors, state-change-only error alerts, and auto-pause after 5 consecutive failures.
- **Modular skills (`src/personal_agent/skills/`):** Ships with a lightweight **Craigslist Watcher** (`httpx` + `beautifulsoup4`) that tracks new listings and price changes.

## Setup

### 1. Install dependencies
```bash
uv sync --extra dev
```

### 2. Set up Gemini CLI (Google AI Pro)
```bash
npm install -g @google/gemini-cli
gemini
```
Sign in with your Google AI Pro account once, then exit (`Ctrl+C`). The bot launches one persistent `gemini --acp --skip-trust --approval-mode plan` subprocess and reuses live sessions per channel/thread. Leave `GEMINI_CLI_MODEL` blank in `.env` to use Auto routing, or set it to a Flash model from `/model`.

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

### 4. Configure `.env`
```bash
cp .env.example .env
```
Fill in:
- `DISCORD_BOT_TOKEN`
- `ALLOWED_USER_IDS`
- *(Optional, recommended for `systemd`)* `GEMINI_CLI_BIN` set to the full path from `which gemini` (especially if installed via `nvm`).

### 5. Run
```bash
uv run python -m personal_agent
```

### 6. Deploy with Coolify (Recommended)
This repo includes a [Dockerfile](Dockerfile) that bundles Python 3.12 (`uv`), Node.js 22, and `@google/gemini-cli`.

1. **Create Resource in Coolify:** New Resource → Application → Git Repository (`personal-agent`, branch `main`).
2. **Build Pack:** `Dockerfile`.
3. **Domains / Ports:** Leave **empty** (Discord bots connect outbound over WebSocket).
4. **Healthcheck:** **Disable** HTTP healthchecks (nothing listens on an HTTP port).
5. **Environment Variables:**
   - `DISCORD_BOT_TOKEN`
   - `ALLOWED_USER_IDS`
   - `ALLOWED_CHANNEL_IDS` *(optional)*
   - `GEMINI_CLI_MODEL` *(optional — leave blank for Auto)*
   - `DATABASE_PATH=/app/data/agent.db`
   - `GEMINI_CLI_BIN=gemini`
6. **Persistent Storages** (*Storages* tab — add both):
   - **SQLite data** (Volume or Bind Mount): `/app/data`
   - **Gemini CLI OAuth credentials** (Bind Mount, read-write):
     - Source Path (host): `/home/mika/.gemini`
     - Destination Path (container): `/root/.gemini`
7. **Deploy** (stop any local copy first so two instances don't share the same Discord bot token).

### 7. CI/CD Auto-Deploy (GitHub Actions → Tailscale → Coolify)
[.github/workflows/deploy.yml](.github/workflows/deploy.yml) runs `uv lock --check`, `pytest`, `docker build`, and a container smoke test on every PR/push, then triggers Coolify over Tailscale on pushes to `main`.

Configure the same GitHub repository secrets/variables used in `daily-report`:
- **Secrets:** `TS_OAUTH_CLIENT_ID`, `TS_OAUTH_SECRET`, `COOLIFY_API_TOKEN`, `COOLIFY_BASE_URL` *(or `COOLIFY_WEBHOOK_URL`)*
- **Variable:** `COOLIFY_APP_UUID` *(from your new Coolify application)*

*(You can also test the exact same container locally with `docker compose up --build -d`.)*

### Optional Alternative: Host `systemd` user service
If you prefer running outside Docker directly on the host, see [deploy/personal-agent.service](deploy/personal-agent.service).

## Example Discord Prompts
In a server text channel:
- *"Keep track of all craigslist bike listings in seattle under $400 and notify me on new posts or price drops"*
- *"Watch https://sfbay.craigslist.org/search/ela?query=mac+mini every 15 minutes and alert me on price changes"*

Inside a workflow's thread:
- *"Lower the max price to $320"*
- *"Show all tracked listings and highlight any below average price"*
- *"Check every 10 minutes"*
- *"Check now"* / *"Pause this"* / *"Delete this"*

Quick commands (no LLM needed): `!help`, `!status`, `!jobs`, `!check [id]`, `!pause [id]`, `!resume [id]`, `!delete [id]`, `!reset` (clears the channel/thread's Gemini session).

## Tests
```bash
uv run pytest -v
```
