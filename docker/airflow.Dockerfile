# Airflow for the LiveClip DAG (airflow/dags, 8/12). Airflow keeps its own Python; the repo scripts the tasks run
# (stream/replay.py, stream/session_report.py, stream/llm_cost.py)
# run in a separate venv with the same pins as the app image, so the two never conflict.
# Tasks call it as $LC_PY. PhoBERT training itself runs on Kaggle (GPU); nothing here needs torch.
FROM apache/airflow:2.10.4-python3.12

USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        rclone \
        libgomp1 \
        git \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
COPY docker/requirements-stream.txt /tmp/requirements-stream.txt
RUN python -m venv /opt/liveclip \
    && /opt/liveclip/bin/pip install --no-cache-dir --upgrade pip==25.0.1 \
    && /opt/liveclip/bin/pip install --no-cache-dir -r /tmp/requirements.txt -r /tmp/requirements-stream.txt \
    && chown -R airflow:0 /opt/liveclip

ENV LC_PY=/opt/liveclip/bin/python \
    PYTHONIOENCODING=utf-8
USER airflow
