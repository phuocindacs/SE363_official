"""Shared parts of the v2 live services (timeline, comment_intel, live_coach): room clock, Kafka loop, alert output.

No committed offsets. At start a service reads the last `lookback` hours again without acting, rebuilds its rooms in
memory, then starts ticking. A room counts only if its "start" event was read, so a half-read room does nothing.
"""
from __future__ import annotations

import collections
import json
import signal
import time
from typing import Any, Callable

import alerts
import common

IDLE_S = 120.0         # no event for this long: the room clock stops (a room that died without an "end")
AFTER_END_S = 1800.0   # keep a finished room this long: J2 names its last products after the end
MAX_T = 48 * 3600.0    # a broken `t` must not create millions of frames
STALE_S = 300.0        # after a restart, a warning older than this (room seconds) is not raised any more


class RoomClock:
    """What second of the room it is now. `recv` is the Kafka timestamp, so catching up keeps the right clock.
    The event that arrived with the least delay sets the clock: a sentence that comes 10 s late never moves it back."""

    def __init__(self, stream_id: str):
        self.stream_id = stream_id
        self.start_t: float | None = None
        self.speed = 1.0
        self.ended_t: float | None = None
        self.max_t = 0.0
        self.last_recv = 0.0
        self.ahead = float("-inf")                                   # largest t - recv * speed
        self.recent: collections.deque = collections.deque(maxlen=50)

    def tick(self, topic: str, msg: dict[str, Any], recv: float) -> float | None:
        """Move the clock; returns the event's t, or None for a room event or a broken t."""
        t = float(msg.get("t") or 0.0)
        if not 0.0 <= t <= MAX_T:
            return None
        self.last_recv = max(self.last_recv, recv)
        if topic == common.TOPIC_SESSIONS:
            if msg.get("event") == "start":
                self.start_t, self.ended_t = t, None
                self.speed = float(msg.get("speed") or 0.0)
                # events of other topics may be read before the start, when the speed was not known
                self.ahead = max((x - y * self.speed for x, y in self.recent), default=float("-inf"))
            elif msg.get("event") == "end":
                self.ended_t = t
            return None
        self.max_t = max(self.max_t, t)
        self.recent.append((t, recv))
        self.ahead = max(self.ahead, t - recv * self.speed)
        return t

    def now_t(self, now: float) -> float:
        if self.ended_t is not None:
            return max(self.ended_t, self.max_t)
        return min(max(self.ahead + now * self.speed, self.max_t), self.max_t + IDLE_S * self.speed, MAX_T)

    def wall_of(self, t: float, now: float) -> float | None:
        """Wall clock at which the room reached second `t` (for `alerts.ts_wall`); None at replay speed 0."""
        return round(now - (self.now_t(now) - t) / self.speed, 3) if self.speed > 0 else None


class Rooms(dict):
    """stream_id -> room; `cls(stream_id)` must be a RoomClock with `add(topic, msg, recv)`."""

    def __init__(self, cls: Callable[[str], RoomClock]):
        super().__init__()
        self.cls = cls

    def add(self, topic: str, msg: dict[str, Any], recv: float) -> None:
        sid = msg.get("stream_id")
        if sid:
            if sid not in self:
                self[sid] = self.cls(sid)
            self[sid].add(topic, msg, recv)

    def active(self, now: float) -> list:
        for sid in [s for s, r in self.items() if now - r.last_recv > AFTER_END_S]:
            del self[sid]
        return [r for r in self.values() if r.start_t is not None]


def run(name: str, topics: list[str], on_msg: Callable[[str, dict, float], None], on_tick: Callable[[Any, float], str],
        bootstrap: str, pg_dsn: str, lookback_h: float = 12.0, every_s: float = 2.0) -> None:
    """Read `topics` from `lookback_h` hours ago, then call `on_tick(conn, now)` every `every_s` seconds. A tick that
    raises (Postgres down) is tried again: it must only forget its pending work after writing it."""
    from kafka import KafkaConsumer, TopicPartition  # type: ignore
    consumer = KafkaConsumer(bootstrap_servers=bootstrap, enable_auto_commit=False)
    parts: list = []
    while not parts:
        known = {t: consumer.partitions_for_topic(t) for t in topics}
        if all(known.values()):
            parts = [TopicPartition(t, p) for t, ps in known.items() for p in sorted(ps)]
        else:
            print(f"[{name}] waiting for topics {[t for t, p in known.items() if not p]}", flush=True)
            time.sleep(5)
    consumer.assign(parts)
    ends = consumer.end_offsets(parts)
    found = consumer.offsets_for_times({p: int((time.time() - lookback_h * 3600) * 1000) for p in parts})
    for p in parts:
        consumer.seek(p, found[p].offset if found.get(p) else ends[p])
    print(f"[{name}] reading {len(parts)} partitions from {lookback_h:g} h ago", flush=True)

    stopping = {"flag": False}

    def on_signal(*_):
        stopping["flag"] = True

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    caught_up, last = False, 0.0
    while not stopping["flag"]:
        for records in consumer.poll(timeout_ms=500).values():
            for rec in records:
                try:
                    on_msg(rec.topic, json.loads(rec.value.decode("utf-8")), rec.timestamp / 1000)
                except (TypeError, ValueError, AttributeError, KeyError) as ex:
                    print(f"[{name}] bad message {rec.topic}@{rec.offset}: {type(ex).__name__}: {ex}", flush=True)
        if not caught_up:
            caught_up = all(consumer.position(p) >= ends[p] for p in parts)
            if not caught_up:
                continue
            print(f"[{name}] caught up", flush=True)
        if time.time() - last < every_s:
            continue
        last = time.time()
        try:
            with common.get_pg_conn(pg_dsn) as conn:
                common.ensure_schema_updates(conn)
                said = on_tick(conn, time.time())
            if said:
                print(f"[{name}] {said}", flush=True)
        except Exception as ex:  # noqa: BLE001
            print(f"[{name}] tick failed, will retry: {type(ex).__name__}: {ex}", flush=True)
            time.sleep(3)
    consumer.close()


class AlertOut:
    """Alerts waiting to be written: Postgres first (the page reads it there), then `live.alerts`."""

    def __init__(self, producer=None):
        self.pending: list[dict[str, Any]] = []
        self.producer = producer
        self.seq = 0

    def put(self, alert: dict[str, Any]) -> None:
        self.pending.append(alert)

    def flush(self, conn) -> int:
        rows, n = self.pending, len(self.pending)
        if not rows:
            return 0
        alerts.upsert_alerts(conn, rows)
        self.pending = []
        if self.producer is not None:
            for a in rows:
                self.seq += 1
                self.producer.send(common.TOPIC_ALERTS, key=a["stream_id"], value={**a, "seq": self.seq})
        return n


def alert_producer(bootstrap: str):
    from kafka import KafkaProducer  # type: ignore
    return KafkaProducer(bootstrap_servers=bootstrap, key_serializer=lambda k: k.encode("utf-8"),
                         value_serializer=common.encode_json, linger_ms=5)


def cli(doc: str | None):
    import argparse
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", default=common.KAFKA_BOOTSTRAP)
    ap.add_argument("--pg-dsn", default=common.POSTGRES_DSN)
    ap.add_argument("--lookback-hours", type=float, default=12.0)
    return ap
