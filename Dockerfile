# Python with uv
FROM python:3.13-slim-bookworm
COPY --from=docker.io/astral/uv:latest /uv /uvx /bin/

ENV UV_PYTHON_INSTALL_DIR=/opt/uv/python \
    UV_PYTHON_PREFERENCE=only-system \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Create user and give ownership of the empty /app directory
RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid appgroup --shell /usr/sbin/nologin --create-home --home-dir /home/appuser appuser \
    && chown appuser:appgroup /app

# Switch to non-root user BEFORE creating .venv
USER appuser

# Copy dependency files and install libs (now owned by appuser from the start)
COPY --chown=appuser:appgroup pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev

# Copy project files and install the project itself
COPY --chown=appuser:appgroup . /app
RUN uv sync --frozen --no-dev

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=30s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthy', timeout=3)"]

CMD ["uvicorn", "telecomchurnclassification.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2", "--proxy-headers", "--forwarded-allow-ips=*"]
