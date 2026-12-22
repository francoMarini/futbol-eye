# syntax=docker/dockerfile:1
# One CPU-only image for the API and the worker; only the command differs.
# Stages: builder + wheel -> runtime (the default target); test = runtime + dev group + tests/.

FROM ghcr.io/astral-sh/uv:0.14.0 AS uv

FROM python:3.12-slim AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy
WORKDIR /build
# Dependencies only: this layer is rebuilt when the lock changes, not when the source does.
# opencv-python (pulled in by ultralytics and trackers) is skipped: it unpacks into the same cv2/
# folder as opencv-python-headless, so which build wins depends on install order, and it needs
# X11/GL system libraries. The headless build provides everything used here.
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra ml --no-install-project --no-install-package opencv-python

# The project as a wheel, in its own stage so that the runtime adds it as a small layer.
FROM builder AS wheel
COPY README.md LICENSE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv build --wheel --out-dir /dist

FROM python:3.12-slim AS runtime
LABEL org.opencontainers.image.source="https://github.com/francoMarini/futbol-eye" \
      org.opencontainers.image.description="FutbolEye API and worker (CPU)" \
      org.opencontainers.image.licenses="AGPL-3.0-only"
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*
# /data and /models are owned by app because a new named volume copies the ownership of the
# image directory it is mounted on.
RUN groupadd --gid 1000 app \
    && useradd --uid 1000 --gid app --create-home app \
    && install -d -o app -g app /app /data /models /home/app/.config
COPY --from=builder /opt/venv /opt/venv
RUN --mount=type=bind,from=uv,source=/uv,target=/usr/local/bin/uv \
    --mount=type=bind,from=wheel,source=/dist,target=/dist \
    uv pip install --no-cache --compile-bytecode --python /opt/venv/bin/python --no-deps /dist/*.whl
# NUMBA_CACHE_DIR: numba (used by UMAP) compiles on first use, which takes the better part of a
# minute. The default cache is inside the container, so each new one would compile again; on the
# models volume the workers share it.
# YOLO_AUTOINSTALL: Ultralytics must never pip-install packages into a running container.
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    FUTBOL_EYE_STORAGE__ROOT=/data \
    FUTBOL_EYE_MODELS__CACHE_DIR=/models \
    HF_HOME=/models/huggingface \
    NUMBA_CACHE_DIR=/models/numba \
    YOLO_CONFIG_DIR=/home/app/.config \
    YOLO_AUTOINSTALL=false
WORKDIR /app
USER app
EXPOSE 8000
# Liveness only: /readyz also depends on Redis. The slim image has no curl.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --start-interval=2s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4)"]
# 0.0.0.0 is inside the container; publish the port on the host loopback only (ADR 0011).
CMD ["futbol-eye", "api", "--host", "0.0.0.0"]

# Integration tests: docker build --target test. /app is writable, so tests can download weights.
FROM runtime AS test
USER root
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=bind,from=uv,source=/uv,target=/usr/local/bin/uv \
    UV_PROJECT_ENVIRONMENT=/opt/venv UV_PYTHON_DOWNLOADS=never \
    uv sync --no-cache --locked --inexact --extra ml --no-install-project \
        --no-install-package opencv-python
COPY tests ./tests
USER app
# Everything the integration tests need is in this image, so a skipped test is a failure.
ENV FUTBOL_EYE_FAIL_ON_SKIP=1
HEALTHCHECK NONE
CMD ["pytest", "-m", "integration", "tests/integration"]

# The last stage is what a build without --target produces.
FROM runtime
