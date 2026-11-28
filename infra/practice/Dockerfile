FROM python:3.11-slim-bookworm
COPY --from=docker:cli /usr/local/bin/docker /usr/local/bin/docker
COPY --from=ghcr.io/astral-sh/uv:0.8 /uv /usr/local/bin/uv
RUN apt-get update && apt-get install --no-install-recommends -y git && rm -rf /var/lib/apt/lists/*
WORKDIR /pack
COPY checks/rc_checks checks/rc_checks
COPY runner/pyproject.toml runner/uv.lock runner/
RUN cd runner && uv sync --frozen --no-dev --group practice
COPY runner/rc_runner runner/rc_runner
COPY practice practice
COPY runtime runtime
ENTRYPOINT ["/pack/runner/.venv/bin/python", "-m", "practice", "run"]
