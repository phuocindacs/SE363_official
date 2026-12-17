# Application container for export worker (ffmpeg + rclone), ingest (replay/live/ASR), and Streamlit dashboard
FROM python:3.12.10-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        rclone \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /tmp/requirements.txt
COPY docker/requirements-stream.txt /tmp/requirements-stream.txt

RUN pip install --upgrade pip==25.0.1 && \
    pip install -r /tmp/requirements.txt -r /tmp/requirements-stream.txt

CMD ["sleep", "infinity"]
