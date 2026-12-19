FROM node:22-slim AS node-runtime

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    DATABASE_PATH=/app/data/agent.db \
    AGY_BIN=agy \
    BROWSER_MCP_BIN=playwright-mcp \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright \
    PATH="/app/.venv/bin:/usr/local/bin:${PATH}"

# Install Node.js 22 runtime, @playwright/mcp, and headless Chromium for live browser MCP research
COPY --from=node-runtime /usr/local/bin/node /usr/local/bin/node
COPY --from=node-runtime /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -sf /usr/local/lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && ln -sf /usr/local/lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx \
    && npm install -g @playwright/mcp \
    && /usr/local/lib/node_modules/@playwright/mcp/node_modules/.bin/playwright install --with-deps chromium \
    && rm -rf /var/lib/apt/lists/* /root/.npm

RUN pip install --no-cache-dir uv

WORKDIR /app

# Install third-party dependencies first for fast Docker layer caching
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# Copy application source and install project into .venv
COPY src ./src
RUN uv sync --frozen --no-dev \
    && mkdir -p /app/data

CMD ["python", "-m", "personal_agent"]
