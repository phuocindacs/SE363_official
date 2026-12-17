"""Spark Structured Streaming Job J4: event-time windowed room statistics (1-min tumbling, 5-min sliding).

Reads `live.comments`, `live.viewers`, `live.engagement`, and `live.phase` from Kafka.
Computes per-stream statistics over:
  - 1-minute tumbling windows (window_len = 60)
  - 5-minute sliding windows, 1-minute slide (window_len = 300)
Metrics: comments, unique commenters, avg/max viewers, likes, gifts, and 3-group phase shares.
Writes results to Postgres table `room_stats` (for dashboard & reporting only; not used for clip selection).

No watermark (2/12). Event time is `t`, seconds since each room opened, but Spark keeps one watermark for the whole
query, not one per room: after a 6-hour room the watermark sat near t = 6 h, so every event of a room opened later
(t from 0) counted as late and was dropped; its per-minute comments and viewers stayed empty on the web page (Tân,
29-30/11), and the watermark lived on in the checkpoint across restarts. Without a watermark Spark keeps every
(room, window) row in state: about 6 rows per room-minute, a few KB, cleared by stream/reset.sh. The checkpoints were
renamed (`*_v2`) because the old ones carry the stuck watermark.

Run inside Spark container:
    spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.13:3.5.4 /app/src/stream/jobs/j4_stats.py
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "stream"))
import common  # noqa: E402


def compute_window_stats(events: list[tuple[str, dict[str, Any]]],
                         window_len: int = 60, slide: int = 60) -> list[dict[str, Any]]:
    """Pure-Python reference implementation of J4 event-time window aggregation (for offline unit tests).

    `events` is a list of `(topic, msg)` tuples. Returns rows matching Postgres `room_stats` schema.
    """
    buckets: dict[tuple[str, float], dict[str, Any]] = {}

    def _windows_for(t: float) -> list[float]:
        # Standard Spark sliding window alignment: w_start = k * slide such that w_start <= t < w_start + window_len
        first_k = math.floor((t - window_len) / slide) + 1
        last_k = math.floor(t / slide)
        return [float(k * slide) for k in range(first_k, last_k + 1) if k * slide >= 0]

    for topic, msg in events:
        sid = msg.get("stream_id")
        t_val = msg.get("t")
        if not sid or t_val is None:
            continue
        t = float(t_val)
        for ws in _windows_for(t):
            key = (sid, ws)
            b = buckets.get(key)
            if b is None:
                b = {
                    "comments": 0, "commenters": set(), "viewers": [],
                    "likes": 0, "gifts": 0, "phases": collections.Counter(),
                }
                buckets[key] = b
            if topic == common.TOPIC_COMMENTS:
                b["comments"] += 1
                if msg.get("user_hash"):
                    b["commenters"].add(msg["user_hash"])
            elif topic == common.TOPIC_VIEWERS and msg.get("viewers") is not None:
                b["viewers"].append(int(msg["viewers"]))
            elif topic == common.TOPIC_ENGAGEMENT:
                kind = msg.get("type")
                cnt = int(msg.get("count") or 0)
                if kind == "like":
                    b["likes"] += cnt
                elif kind == "gift":
                    b["gifts"] += cnt
            elif topic == common.TOPIC_PHASE and msg.get("label"):
                b["phases"][msg["label"]] += 1

    out: list[dict[str, Any]] = []
    for (sid, ws), b in sorted(buckets.items()):
        v = b["viewers"]
        p_tot = sum(b["phases"].values())
        out.append({
            "stream_id": sid,
            "window_start": ws,
            "window_len": int(window_len),
            "comments": b["comments"],
            "commenters": len(b["commenters"]),
            "viewers_avg": round(sum(v) / len(v), 2) if v else None,
            "viewers_max": max(v) if v else None,
            "likes": b["likes"],
            "gifts": b["gifts"],
            "share_ban": round(b["phases"]["BAN"] / p_tot, 4) if p_tot else None,
            "share_gia_chot": round(b["phases"]["GIA_CHOT"] / p_tot, 4) if p_tot else None,
            "share_khac": round(b["phases"]["KHAC"] / p_tot, 4) if p_tot else None,
        })
    return out


def upsert_stats_pg(rows: list[dict[str, Any]], dsn: str | None = None) -> None:
    if not rows:
        return
    with common.get_pg_conn_retry(dsn, label="J4") as conn:
        with conn.cursor() as cur:
            for r in rows:
                cur.execute(
                    "INSERT INTO room_stats (stream_id, window_start, window_len, comments, commenters, "
                    "viewers_avg, viewers_max, likes, gifts, share_ban, share_gia_chot, share_khac, updated_at) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW()) "
                    "ON CONFLICT (stream_id, window_start, window_len) DO UPDATE SET "
                    "comments=EXCLUDED.comments, commenters=EXCLUDED.commenters, viewers_avg=EXCLUDED.viewers_avg, "
                    "viewers_max=EXCLUDED.viewers_max, likes=EXCLUDED.likes, gifts=EXCLUDED.gifts, "
                    "share_ban=EXCLUDED.share_ban, share_gia_chot=EXCLUDED.share_gia_chot, "
                    "share_khac=EXCLUDED.share_khac, updated_at=NOW()",
                    (r["stream_id"], float(r["window_start"]), int(r["window_len"]),
                     int(r["comments"]), int(r["commenters"]), r["viewers_avg"], r["viewers_max"],
                     int(r["likes"]), int(r["gifts"]), r["share_ban"], r["share_gia_chot"], r["share_khac"]),
                )


def parse_events(df):
    """Kafka rows (`topic`, `value` JSON) -> one row per event with `event_ts` = the room's own t."""
    from pyspark.sql import functions as F
    from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

    msg_schema = StructType([
        StructField("stream_id", StringType(), True),
        StructField("t", DoubleType(), True),
        StructField("user_hash", StringType(), True),
        StructField("viewers", IntegerType(), True),
        StructField("type", StringType(), True),
        StructField("count", IntegerType(), True),
        StructField("label", StringType(), True),
    ])
    return (
        df.select(
            F.col("topic").cast("string").alias("topic"),
            F.from_json(F.col("value").cast("string"), msg_schema).alias("d"),
        )
        .select(
            "topic",
            F.col("d.stream_id").alias("stream_id"),
            F.col("d.t").alias("t"),
            F.col("d.user_hash").alias("user_hash"),
            F.col("d.viewers").alias("viewers"),
            F.col("d.type").alias("eng_type"),
            F.col("d.count").alias("eng_count"),
            F.col("d.label").alias("phase_label"),
        )
        .filter(F.col("stream_id").isNotNull() & F.col("t").isNotNull())
        .withColumn("event_ts", F.timestamp_seconds(F.col("t")))  # no watermark: see the module docstring
    )


def agg_window(df, win_spec: str, slide_spec: str | None, win_len_s: int):
    """Per-room window counts over parse_events() rows (1 minute tumbling, or 5 minutes sliding by 1)."""
    from pyspark.sql import functions as F

    w_col = F.window("event_ts", win_spec, slide_spec) if slide_spec else F.window("event_ts", win_spec)
    return (
        df.groupBy("stream_id", w_col.alias("w"))
        .agg(
            F.sum(F.when(F.col("topic") == common.TOPIC_COMMENTS, 1).otherwise(0)).alias("comments"),
            F.approx_count_distinct(
                F.when(F.col("topic") == common.TOPIC_COMMENTS, F.col("user_hash"))
            ).alias("commenters"),
            F.avg(F.when(F.col("topic") == common.TOPIC_VIEWERS, F.col("viewers"))).alias("viewers_avg"),
            F.max(F.when(F.col("topic") == common.TOPIC_VIEWERS, F.col("viewers"))).alias("viewers_max"),
            F.sum(F.when((F.col("topic") == common.TOPIC_ENGAGEMENT) & (F.col("eng_type") == "like"),
                         F.coalesce(F.col("eng_count"), F.lit(0))).otherwise(0)).alias("likes"),
            F.sum(F.when((F.col("topic") == common.TOPIC_ENGAGEMENT) & (F.col("eng_type") == "gift"),
                         F.coalesce(F.col("eng_count"), F.lit(0))).otherwise(0)).alias("gifts"),
            F.sum(F.when((F.col("topic") == common.TOPIC_PHASE) & (F.col("phase_label") == "BAN"), 1).otherwise(0)).alias("n_ban"),
            F.sum(F.when((F.col("topic") == common.TOPIC_PHASE) & (F.col("phase_label") == "GIA_CHOT"), 1).otherwise(0)).alias("n_gia"),
            F.sum(F.when((F.col("topic") == common.TOPIC_PHASE) & (F.col("phase_label") == "KHAC"), 1).otherwise(0)).alias("n_khac"),
        )
        .withColumn("window_start", F.unix_timestamp(F.col("w.start")).cast("double"))
        .withColumn("window_len", F.lit(win_len_s))
    )


def run_spark(args) -> None:
    """Start Spark Structured Streaming job J4 with 1-min tumbling + 5-min sliding windows."""
    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder
        .appName("liveclip-j4-stats")
        .master(args.master)
        .config("spark.sql.shuffle.partitions", str(args.partitions))
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    raw = parse_events(
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", args.bootstrap)
        .option("subscribe", ",".join([
            common.TOPIC_COMMENTS, common.TOPIC_VIEWERS, common.TOPIC_ENGAGEMENT, common.TOPIC_PHASE,
        ]))
        .option("startingOffsets", args.starting_offsets)
        .option("failOnDataLoss", "false")
        .load()
    )

    def _make_writer(tag: str):
        def _write(batch_df, batch_id: int) -> None:
            collected = batch_df.collect()
            if not collected:
                return
            out = []
            for r in collected:
                p_tot = int(r.n_ban or 0) + int(r.n_gia or 0) + int(r.n_khac or 0)
                out.append({
                    "stream_id": r.stream_id,
                    "window_start": float(r.window_start),
                    "window_len": int(r.window_len),
                    "comments": int(r.comments or 0),
                    "commenters": int(r.commenters or 0),
                    "viewers_avg": round(float(r.viewers_avg), 2) if r.viewers_avg is not None else None,
                    "viewers_max": int(r.viewers_max) if r.viewers_max is not None else None,
                    "likes": int(r.likes or 0),
                    "gifts": int(r.gifts or 0),
                    "share_ban": round(int(r.n_ban or 0) / p_tot, 4) if p_tot else None,
                    "share_gia_chot": round(int(r.n_gia or 0) / p_tot, 4) if p_tot else None,
                    "share_khac": round(int(r.n_khac or 0) / p_tot, 4) if p_tot else None,
                })
            upsert_stats_pg(out, args.pg_dsn)
            print(f"[J4:{tag}] batch={batch_id} rows={len(out)}", flush=True)
        return _write

    q1 = (
        agg_window(raw, "1 minute", None, 60).writeStream
        .outputMode("update")
        .foreachBatch(_make_writer("1m"))
        .option("checkpointLocation", str(common.CHECKPOINTS_DIR / "j4_stats_1m_v2"))
        .trigger(processingTime=f"{args.trigger_seconds} seconds")
        .start()
    )
    q5 = (
        agg_window(raw, "5 minutes", "1 minute", 300).writeStream
        .outputMode("update")
        .foreachBatch(_make_writer("5m"))
        .option("checkpointLocation", str(common.CHECKPOINTS_DIR / "j4_stats_5m_v2"))
        .trigger(processingTime=f"{args.trigger_seconds} seconds")
        .start()
    )
    print(f"[J4] Started room_stats job (1m tumbling + 5m sliding, bootstrap={args.bootstrap})", flush=True)
    spark.streams.awaitAnyTermination()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", default=common.KAFKA_BOOTSTRAP)
    ap.add_argument("--pg-dsn", default=common.POSTGRES_DSN)
    ap.add_argument("--master", default="local[*]")
    ap.add_argument("--partitions", type=int, default=common.TOPIC_PARTITIONS)
    ap.add_argument("--trigger-seconds", type=int, default=10)
    ap.add_argument("--starting-offsets", default="latest", choices=["earliest", "latest"])
    args = ap.parse_args()
    run_spark(args)


if __name__ == "__main__":
    main()
