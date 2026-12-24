# The pg-retrieve-agent service image (docs/spec.md 16).
#
#   podman build -t pg-retrieve-agent .
#   podman run --rm -p 8080:8080 -e PGHOST=... -v ./config:/config:ro \
#       -e PG_RETRIEVE_AGENT_CONFIG=/config/config.yaml pg-retrieve-agent
#
# Two stages, as in the core: uv installs the locked dependencies and the package into
# /app/.venv; the runtime stage holds only that environment. Nothing site-specific.

ARG PYTHON_VERSION=3.14

FROM docker.io/library/python:${PYTHON_VERSION}-slim AS build

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /src
# dependencies first, in a layer of their own
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-editable --no-install-project
COPY LICENSE NOTICE ./
COPY src ./src
RUN uv sync --locked --no-dev --no-editable


FROM docker.io/library/python:${PYTHON_VERSION}-slim

ARG VERSION=unknown
ARG REVISION=unknown
LABEL org.opencontainers.image.title="pg-retrieve-agent" \
      org.opencontainers.image.description="Agent service on top of pg-retrieve, with an OpenAI-compatible API" \
      org.opencontainers.image.source="https://github.com/mbi-ai-dev/pg-retrieve-agent" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${REVISION}"

RUN useradd --uid 10001 --gid 0 --home-dir /app --no-create-home \
        --shell /usr/sbin/nologin pg-retrieve-agent

# owned by root, readable by everyone, writable by no one
COPY --from=build /app/.venv /app/.venv

ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt

WORKDIR /app
USER 10001:0
EXPOSE 8080
ENTRYPOINT ["pg-retrieve-agent"]
CMD ["serve"]
