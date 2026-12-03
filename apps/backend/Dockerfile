# API web app (vicap.api.app). Build từ gốc repo: docker compose build backend
FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[api]" \
 && useradd --system --uid 10001 vicap
USER vicap

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --retries=10 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["uvicorn", "vicap.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
