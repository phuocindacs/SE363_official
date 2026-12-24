#!/usr/bin/env bash
# Launch all 4 PySpark Structured Streaming jobs (J1-J4) inside the spark container.
set -euo pipefail

# pip pyspark 3.5.4 is built with Scala 2.12, so the Kafka connector must be _2.12
PKG="org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.4"
BOOTSTRAP="${KAFKA_BOOTSTRAP:-kafka:29092}"
PG_DSN="${POSTGRES_DSN:-postgresql://liveclip:liveclip@postgres:5432/liveclip}"
DRIVER_MEM="${SPARK_DRIVER_MEMORY:-6g}"

echo "[spark] Initializing Kafka topics on ${BOOTSTRAP}..."
python3 /app/src/stream/init_topics.py --bootstrap "${BOOTSTRAP}" --wait 60

# Resolve the Kafka connector once, then give the 4 jobs the downloaded jars. Four spark-submit --packages
# running at the same time write the same ivy cache files and corrupt them.
echo "[spark] Resolving ${PKG}..."
echo "pass" > /tmp/noop.py
spark-submit --master "local[1]" --packages "${PKG}" /tmp/noop.py >/tmp/ivy_resolve.log 2>&1 || { cat /tmp/ivy_resolve.log; exit 1; }
JARS=$(ls "${HOME}"/.ivy2/jars/*.jar | paste -sd, -)
echo "[spark] Jars: ${JARS}"

echo "[spark] Starting J1 (phase), J2 (segment), J3 (product), J4 (stats)..."
# J1: PhoBERT (5 models, ~2.7 GB fp32) lives in the Python driver process, loaded once; the JVM heap stays small.
spark-submit --master "local[1]" --driver-memory 1g --jars "${JARS}" \
  --conf spark.python.worker.reuse=true \
  /app/src/stream/jobs/j1_phase.py --bootstrap "${BOOTSTRAP}" --pg-dsn "${PG_DSN}" --starting-offsets earliest \
  --partitions 1 --threads "${J1_THREADS:-8}" --max-offsets "${J1_MAX_OFFSETS:-120}" &
PID1=$!

spark-submit --master "local[1]" --driver-memory 1g --jars "${JARS}" \
  /app/src/stream/jobs/j2_segment.py --bootstrap "${BOOTSTRAP}" --pg-dsn "${PG_DSN}" --starting-offsets earliest --cache &
PID2=$!

spark-submit --master "local[1]" --driver-memory 1g --jars "${JARS}" \
  /app/src/stream/jobs/j3_product.py --bootstrap "${BOOTSTRAP}" --pg-dsn "${PG_DSN}" --starting-offsets earliest --cache \
  --workers "${J3_WORKERS:-4}" &
PID3=$!

spark-submit --master "local[1]" --driver-memory 1g --jars "${JARS}" \
  /app/src/stream/jobs/j4_stats.py --bootstrap "${BOOTSTRAP}" --pg-dsn "${PG_DSN}" --starting-offsets earliest &
PID4=$!

trap 'echo "[spark] Stopping jobs..."; kill $PID1 $PID2 $PID3 $PID4 2>/dev/null || true; wait' INT TERM
wait -n $PID1 $PID2 $PID3 $PID4
