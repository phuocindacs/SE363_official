# Spark Structured Streaming container (J1-J4) with Python 3.12, Java 17, PySpark 3.5.4, torch 2.15 CPU (same as .venv), repo deps
FROM python:3.12.10-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64 \
    PYSPARK_PYTHON=python3 \
    PYSPARK_DRIVER_PYTHON=python3 \
    PYTHONPATH=/app/src

RUN apt-get update && apt-get install -y --no-install-recommends \
        openjdk-17-jre-headless \
        curl \
        ca-certificates \
        procps \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /tmp/requirements.txt
COPY docker/requirements-stream.txt /tmp/requirements-stream.txt

RUN pip install --upgrade pip==25.0.1 && \
    pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu && \
    pip install transformers==5.21.0 pyspark==3.5.4 && \
    pip install -r /tmp/requirements.txt -r /tmp/requirements-stream.txt

# LightGBM (model/stack.py) needs OpenMP; kept as its own layer so the pip layer above stays cached
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

CMD ["bash", "/app/src/stream/run_spark_jobs.sh"]
