FROM python:3.12-slim-bookworm AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install -r requirements.txt \
    && python -m compileall -q /opt/venv/lib

COPY agent_server.py .
RUN python -m py_compile /app/agent_server.py

FROM python:3.12-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    XDG_CACHE_HOME=/tmp/.cache \
    PATH="/opt/venv/bin:$PATH"

RUN groupadd --gid 10001 beeai \
    && useradd --uid 10001 --gid 10001 --shell /usr/sbin/nologin --no-create-home --home-dir /tmp beeai

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /app/agent_server.py /app/agent_server.py
COPY --from=builder /app/__pycache__ /app/__pycache__

USER 10001:10001
EXPOSE 9999

ENTRYPOINT ["python", "agent_server.py"]
