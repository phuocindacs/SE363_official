"""J4 with two rooms on real Spark: a room opened after a long one must still get its per-minute stats (2/12).

Event time in J4 is `t`, seconds since each room opened, and Spark keeps one watermark per query. Tân 29-30/11: after
a 6.4-hour offline room the web page showed no comments-per-minute and no viewers line for the next room. This runs
J4's own `parse_events` + `agg_window` on a file stream (instead of Kafka) in two micro-batches:
  1. room A comments at t = 6 h (the long room)
  2. room B comments + viewers at t = 0..150 s (opened later)
and checks room B's 1-minute rows, once with the old 2-minute watermark (they must be dropped, or the test does not
reproduce the bug) and once as J4 runs now (they must all be there).

Needs pyspark + Java; no Kafka, no Postgres. Run in the Spark container:
    docker exec liveclip-spark python3 /app/src/stream/test_j4_rooms.py
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
sys.path.insert(0, str(ROOT / "stream" / "jobs"))
import common  # noqa: E402
import j4_stats  # noqa: E402


def write_batch(src: Path, name: str, events: list[tuple[str, dict]]) -> None:
    tmp = src.parent / f"{name}.tmp"
    tmp.write_text("".join(json.dumps({"topic": topic, "value": json.dumps(msg)}) + "\n" for topic, msg in events),
                   encoding="utf-8")
    tmp.rename(src / f"{name}.json")  # the file source must see whole files


def run(spark, old_watermark: bool) -> dict[tuple[str, float], tuple[int, int | None]]:
    from pyspark.sql.types import StringType, StructField, StructType

    work = Path(tempfile.mkdtemp(prefix="j4_rooms_"))
    src = work / "in"
    src.mkdir()
    schema = StructType([StructField("topic", StringType()), StructField("value", StringType())])
    ev = j4_stats.parse_events(spark.readStream.schema(schema).json(str(src)))
    if old_watermark:
        ev = ev.withWatermark("event_ts", "2 minutes")  # what J4 had before 2/12
    rows: dict[tuple[str, float], tuple[int, int | None]] = {}

    def collect(batch_df, _batch_id):
        for r in batch_df.collect():
            rows[(r.stream_id, float(r.window_start))] = (int(r.comments or 0), r.viewers_max)

    q = (j4_stats.agg_window(ev, "1 minute", None, 60).writeStream.outputMode("update").foreachBatch(collect)
         .option("checkpointLocation", str(work / "ck")).start())
    try:
        long_t = 6 * 3600
        write_batch(src, "a", [(common.TOPIC_COMMENTS, {"stream_id": "roomA", "t": long_t + i, "user_hash": f"u{i}"})
                               for i in range(0, 100, 5)])
        q.processAllAvailable()
        write_batch(src, "b", [(common.TOPIC_COMMENTS, {"stream_id": "roomB", "t": t, "user_hash": f"v{t}"})
                               for t in range(10, 150, 10)]
                    + [(common.TOPIC_VIEWERS, {"stream_id": "roomB", "t": t, "viewers": 40 + t // 10})
                       for t in range(5, 150, 15)])
        q.processAllAvailable()
    finally:
        q.stop()
        shutil.rmtree(work, ignore_errors=True)
    return rows


def main() -> None:
    from pyspark.sql import SparkSession

    spark = (SparkSession.builder.master("local[2]").appName("test-j4-rooms")
             .config("spark.sql.shuffle.partitions", "2").config("spark.ui.enabled", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    try:
        old = run(spark, old_watermark=True)
        new = run(spark, old_watermark=False)
    finally:
        spark.stop()
    old_b = sorted(k for k in old if k[0] == "roomB")
    new_b = {k[1]: v for k, v in new.items() if k[0] == "roomB"}
    assert ("roomA", 21600.0) in old, f"old watermark run lost room A too: {sorted(old)}"
    assert not old_b, f"old watermark kept room B {old_b}: test no longer reproduces the bug"
    print(f"  [PASS] with the old 2-minute watermark room B's rows are dropped (room A rows: {len(old)})")
    want = {0.0: 5, 60.0: 6, 120.0: 3}  # comments at t = 10..50, 60..110, 120..140
    got = {ws: c for ws, (c, _v) in new_b.items()}
    assert got == want, (got, want)
    assert new_b[120.0][1] == 54, new_b  # viewers at t = 125, 140 -> 52, 54
    assert ("roomA", 21600.0) in new
    print(f"  [PASS] J4 as it runs now keeps room B: comments per minute {got}, viewers max {new_b[120.0][1]}")
    print("ALL J4 ROOM TESTS PASSED")


if __name__ == "__main__":
    try:
        import pyspark  # noqa: F401
    except ImportError:
        print("SKIPPED: no pyspark here; run it in the Spark container (see the docstring)")
        sys.exit(0)
    main()
