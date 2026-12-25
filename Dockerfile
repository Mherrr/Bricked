# One image for the website and the worker; docker-compose.yml starts one of each.

FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
# OpenMP, for the engine's parallel loops
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app/backend
COPY backend/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

ENV BRICKED_MODELS_DIR=/app/models \
    BRICKED_WEB_DIR=/app/web \
    BRICKED_DATA_DIR=/data \
    BRICKED_INLINE_WORKER=0 \
    NUMBA_CACHE_DIR=/data/numba \
    PYTHONUNBUFFERED=1

# The cut-out model changes rarely, so it gets a layer of its own (170 MB).
COPY backend/bricked/__init__.py bricked/__init__.py
COPY backend/bricked/engine/__init__.py backend/bricked/engine/weights.py bricked/engine/
RUN python -m bricked.engine.weights

COPY backend/ ./
COPY --from=web /web/dist /app/web
RUN useradd --create-home --uid 1000 bricked && mkdir -p /data && chown bricked /data
USER bricked
VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"
CMD ["uvicorn", "bricked.server.app:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*"]
