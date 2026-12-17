"""Create Kafka topics for LiveClip-VN idempotently (6 partitions, 7-day retention).

Run:
    .venv/Scripts/python.exe stream/init_topics.py --bootstrap localhost:9092
    .venv/Scripts/python.exe stream/init_topics.py --dry-run
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def create_topics(bootstrap: str, partitions: int = common.TOPIC_PARTITIONS,
                  retention_ms: int = common.TOPIC_RETENTION_MS, replication: int = 1,
                  wait_seconds: int = 30) -> list[str]:
    """Create missing topics via kafka-python AdminClient (or confluent-kafka). Returns created topic names."""
    try:
        from kafka.admin import KafkaAdminClient, NewTopic  # type: ignore
        from kafka.errors import TopicAlreadyExistsError  # type: ignore
    except ImportError as ex:
        raise RuntimeError("Missing kafka client library. Install kafka-python-ng==2.2.3") from ex

    deadline = time.time() + wait_seconds
    admin = None
    last_err = None
    while time.time() < deadline:
        try:
            admin = KafkaAdminClient(bootstrap_servers=bootstrap, client_id="liveclip-init")
            break
        except Exception as ex:  # noqa: BLE001
            last_err = ex
            time.sleep(2)
    if admin is None:
        raise RuntimeError(f"Could not connect to Kafka at {bootstrap}: {last_err}")

    try:
        existing = set(admin.list_topics())
        todo = [
            NewTopic(
                name=t,
                num_partitions=partitions,
                replication_factor=replication,
                topic_configs={"retention.ms": str(retention_ms)},
            )
            for t in common.TOPICS
            if t not in existing
        ]
        if not todo:
            print(f"All {len(common.TOPICS)} topics already exist on {bootstrap}", flush=True)
            return []
        try:
            admin.create_topics(new_topics=todo, validate_only=False)
        except TopicAlreadyExistsError:
            pass
        created = [t.name for t in todo]
        print(f"Created {len(created)} topics on {bootstrap}: {', '.join(created)}", flush=True)
        return created
    finally:
        admin.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", default=common.KAFKA_BOOTSTRAP, help="Kafka bootstrap servers")
    ap.add_argument("--partitions", type=int, default=common.TOPIC_PARTITIONS)
    ap.add_argument("--retention-days", type=float, default=7.0)
    ap.add_argument("--replication", type=int, default=1)
    ap.add_argument("--wait", type=int, default=30, help="Seconds to wait for broker readiness")
    ap.add_argument("--dry-run", action="store_true", help="Print topics without connecting to Kafka")
    args = ap.parse_args()

    retention_ms = int(args.retention_days * 24 * 3600 * 1000)
    if args.dry_run:
        for t in common.TOPICS:
            print(f"[DRY-RUN] topic={t} partitions={args.partitions} retention_ms={retention_ms}")
        return
    create_topics(args.bootstrap, args.partitions, retention_ms, args.replication, args.wait)


if __name__ == "__main__":
    main()
