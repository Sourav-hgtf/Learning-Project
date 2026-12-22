FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

# Install runtime dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Create dedicated non-root runtime user
RUN groupadd --gid 10001 appuser && \
    useradd --uid 10001 --gid appuser --shell /usr/sbin/nologin --create-home appuser

# Copy application source and Alembic migration config (never bake mutable data/ or .env)
COPY backend/ ./backend/
COPY ml_engine/ ./ml_engine/
COPY business_engine/ ./business_engine/
COPY alembic/ ./alembic/
COPY alembic.ini ./alembic.ini

# Prepare runtime data directories with least-privilege ownership (mounted via volume at runtime)
RUN mkdir -p /app/data/models /app/data/raw /app/data/processed /app/data/database && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/live', timeout=3)" || exit 1

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
