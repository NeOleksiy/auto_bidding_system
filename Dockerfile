FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.10.11 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_PYTHON_DOWNLOADS=never \
    PCONV_MODEL_PATH=/models/logistic.npz \
    BIDDING_DB_PATH=/state/campaigns.sqlite3 \
    PYTHONUNBUFFERED=1
COPY pyproject.toml uv.lock README.md .python-version ./
RUN uv sync --frozen --no-dev && useradd --uid 10001 --create-home app \
    && mkdir /state && chown app:app /state
COPY autobidding ./autobidding
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=2s --start-period=10s --retries=3 \
    CMD ["/app/.venv/bin/python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=1)"]
CMD ["/app/.venv/bin/uvicorn", "autobidding.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
