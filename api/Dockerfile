# Production Dockerfile for Alertify / HazardWatch AI FastAPI backend
# Works for local Docker Compose, Render free web service, and Hugging Face Spaces (set PORT=7860).
# Build context should be the repository root (hazard-ai/):
#   docker build -f api/Dockerfile -t alertify-api .

FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

# LightGBM requires OpenMP runtime (libgomp1)
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY api/requirements.txt /app/api/requirements.txt
RUN pip install --no-cache-dir -r /app/api/requirements.txt

COPY shared /app/shared
COPY api /app/api

WORKDIR /app/api
ENV PYTHONPATH=/app/api:/app/shared

# Non-root user (required by Hugging Face Spaces & security best practices)
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000 7860

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
