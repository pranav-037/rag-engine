FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000 \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed \
    HF_HOME=/app/.cache/hf

WORKDIR /app

# Install system libraries needed by PyMuPDF / ONNX runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --upgrade pip && pip install .

# Create non-root user and writable data/cache directories (compatible with HF Spaces arbitrary UIDs)
RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/data/qdrant /app/data/audit /app/.cache/fastembed /app/.cache/hf \
    && chown -R appuser:appuser /app \
    && chmod -R a+rwX /app/data /app/.cache

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3)" || exit 1

CMD ["sh", "-c", "uvicorn rag_engine.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
