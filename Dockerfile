FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    DATABASE_PATH=/app/data/agent.db \
    AGY_BIN=agy \
    PATH="/app/.venv/bin:${PATH}"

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
