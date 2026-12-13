# syntax=docker/dockerfile:1
# ---- builder: install dependencies into a venv ----
FROM python:3.12-slim AS builder

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt requirements-api.txt ./
RUN pip install --upgrade pip "setuptools>=78.1.1" \
    && pip install -r requirements.txt -r requirements-api.txt

# ---- runtime: slim image, non-root, only the venv + app code ----
FROM python:3.12-slim AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000

# The python:3.12-slim tag lags Debian security updates; upgrade the
# base OS packages so fixed HIGH CVEs do not ship, keep setuptools
# past CVE-2025-47273, and drop ensurepip (bundled old setuptools).
RUN apt-get update \
    && apt-get upgrade -y \
    && rm -rf /var/lib/apt/lists/* \
    && /usr/local/bin/python -m pip install --no-cache-dir --upgrade "setuptools>=78.1.1" \
    && rm -rf /usr/local/lib/python3.12/ensurepip \
    && groupadd --system app && useradd --system --gid app --home /srv app
WORKDIR /srv

COPY --from=builder /opt/venv /opt/venv
COPY --chown=app:app src/ ./src/

# pip is a build-time tool; removing it also drops its vendored
# pkg_resources pin of setuptools 70.3.0 (CVE-2025-47273).
RUN rm -rf /opt/venv/lib/python3.12/site-packages/pip \
        /opt/venv/lib/python3.12/site-packages/pip-*.dist-info \
        /usr/local/lib/python3.12/site-packages/pip \
        /usr/local/lib/python3.12/site-packages/pip-*.dist-info

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["sh", "-c", "uvicorn src.serving.main:app --host 0.0.0.0 --port ${PORT}"]
