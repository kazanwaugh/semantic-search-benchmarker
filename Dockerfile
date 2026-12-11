FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /uvx /bin/
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy SEARCH_MODEL_DIR=/app/.model-cache
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --python /usr/local/bin/python3.12 --no-install-project
COPY src ./src
COPY corpus ./corpus
COPY data ./data
COPY tests ./tests
EXPOSE 8501
CMD ["uv", "run", "--locked", "streamlit", "run", "src/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
