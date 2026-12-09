FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    DATABASE_PATH=/app/data/agent.db \
    GEMINI_CLI_BIN=gemini \
    PATH="/app/.venv/bin:${PATH}"

# Install Node.js 22 (required by @google/gemini-cli) and uv
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates gnupg \
    && curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && npm install -g @google/gemini-cli \
    && pip install --no-cache-dir uv \
    && apt-get purge -y --auto-remove gnupg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install third-party dependencies first for better Docker layer caching
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# Copy application source and install project into .venv
COPY src ./src
RUN uv sync --frozen --no-dev \
    && mkdir -p /app/data

CMD ["python", "-m", "personal_agent"]
