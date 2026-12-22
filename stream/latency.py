"""End-to-end latency of one room, from `ts_wall` (22/12): Kafka time of each message minus when it really happened.

    python stream/latency.py --stream-id <room>        # run after (or during) a room; reads the topics, changes nothing

`live.sentences` = the host stops talking -> the sentence is in Kafka (VAD, ASR, commit rule).
`live.phase`     = the host stops talking -> the phase is in Kafka (all of the above + J1).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
import common  # noqa: E402

TOPICS = [common.TOPIC_SENTENCES, common.TOPIC_PHASE, common.TOPIC_COMMENTS, common.TOPIC_VIEWERS]


def summarize(lags: list[float]) -> dict:
    if not lags:
        return {"n": 0, "p50": None, "p95": None, "max": None}
    s = sorted(lags)
    return {"n": len(s), "p50": round(statistics.median(s), 2), "p95": round(s[min(len(s) - 1, int(0.95 * len(s)))], 2),
            "max": round(s[-1], 2)}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stream-id", required=True)
    ap.add_argument("--bootstrap", default=common.KAFKA_BOOTSTRAP)
    args = ap.parse_args()
    from kafka import KafkaConsumer  # type: ignore
    consumer = KafkaConsumer(*TOPICS, bootstrap_servers=args.bootstrap, auto_offset_reset="earliest",
                             enable_auto_commit=False, consumer_timeout_ms=8000)
    lags: dict[str, list[float]] = {t: [] for t in TOPICS}
    missing = 0
    for rec in consumer:
        if (rec.key or b"").decode() != args.stream_id:
            continue
        wall = json.loads(rec.value).get("ts_wall")
        if wall is None:
            missing += 1
        else:
            lags[rec.topic].append(rec.timestamp / 1000 - float(wall))
    consumer.close()
    print(f"{args.stream_id}: seconds from the event to Kafka ({missing} messages without ts_wall)")
    for t in TOPICS:
        print(f"  {t:16s} {summarize(lags[t])}")


if __name__ == "__main__":
    main()
