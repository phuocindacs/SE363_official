"""v2 timeline (22/12): one `timeline_10s` row per room and 10-second frame, for the live page and later insight.

Two sources:
  - Kafka, seconds old: live.sessions, live.comments, live.viewers, live.engagement, live.shop_events
  - Postgres, slower: phase and product of each sentence (`sentences`, J1 ~20 s, J2 minutes) and `comment_labels`
A frame is first written when it closes, then again whenever a slower value arrives. Only changed rows are written.

No committed offsets. At start the service reads the last LOOKBACK_H hours again and rebuilds its rooms; a room is
written only if its "start" event is in that range, so a half-read room never overwrites good rows. Events are
de-duplicated by (topic, seq), like `raw_events`.

    python stream/timeline.py                 # Docker: service `timeline`, profile v2
"""
from __future__ import annotations

import argparse
import bisect
import collections
import json
import signal
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
import common  # noqa: E402

FRAME_S = 10
GRACE_S = 2.0            # wall seconds to wait for late messages before a frame closes
IDLE_S = 120.0           # no event for this long: the room clock stops (a room that died without an "end")
AFTER_END_S = 1800.0     # keep following a finished room this long: J2 names its last products after the end
SLOW_OVERLAP_S = 30.0    # re-read window of the Postgres poll: J1 and J2 commit out of order
MAX_T = 48 * 3600.0      # a broken `t` must not create millions of empty frames
TOPICS = [common.TOPIC_SESSIONS, common.TOPIC_COMMENTS, common.TOPIC_VIEWERS, common.TOPIC_ENGAGEMENT,
          common.TOPIC_SHOP_EVENTS]
INTENTS = ("hoi_gia", "hoi_tt", "chot", "che", "chao", "spam")
PHASE_COL = {"BAN": "n_ban", "GIA_CHOT": "n_gia_chot", "KHAC": "n_khac"}
COLS = ["viewers_avg", "viewers_first", "viewers_last", "viewers_max", "viewers_n", "comments", "commenters",
        *(f"c_{x}" for x in INTENTS), "likes", "gifts", "n_ban", "n_gia_chot", "n_khac", "pinned_id", "product"]


def frame_of(t: float) -> int:
    return int(t // FRAME_S) * FRAME_S


class Room:
    """Everything known about one room; `rows(now)` gives the frames closed by wall time `now`."""

    def __init__(self, stream_id: str):
        self.stream_id = stream_id
        self.start_t: float | None = None
        self.speed = 1.0
        self.ended_t: float | None = None
        self.max_t = 0.0
        self.last_recv = 0.0
        self.seen: set[tuple[str, int]] = set()
        self.comments: dict[int, tuple[int, str | None]] = {}                # seq -> (frame, user_hash)
        self.viewers: dict[int, list[tuple[float, int, int]]] = collections.defaultdict(list)  # (t, seq, viewers)
        self.likes: collections.Counter = collections.Counter()
        self.gifts: collections.Counter = collections.Counter()
        self.pins: list[tuple[float, int, str]] = []
        self.labels: dict[int, str] = {}
        self.sents: dict[str, tuple[float, float, str | None, str | None]] = {}  # utt_id -> start, end, phase, product
        self.written: dict[int, tuple] = {}

    def add(self, topic: str, msg: dict[str, Any], recv: float) -> None:
        """One Kafka message; `recv` = its Kafka timestamp (epoch s), so catching up keeps the right clock."""
        t = float(msg.get("t") or 0.0)
        if not 0.0 <= t <= MAX_T:
            return
        self.last_recv = max(self.last_recv, recv)
        if topic == common.TOPIC_SESSIONS:
            if msg.get("event") == "start":
                self.start_t, self.ended_t = t, None
                self.speed = float(msg.get("speed") or 0.0)
            elif msg.get("event") == "end":
                self.ended_t = t
            return
        seq = int(msg.get("seq") or 0)
        if (topic, seq) in self.seen:
            return
        self.seen.add((topic, seq))
        self.max_t = max(self.max_t, t)
        f = frame_of(t)
        if topic == common.TOPIC_COMMENTS:
            self.comments[seq] = (f, msg.get("user_hash"))
        elif topic == common.TOPIC_VIEWERS and msg.get("viewers") is not None:
            self.viewers[f].append((t, seq, int(msg["viewers"])))
        elif topic == common.TOPIC_ENGAGEMENT:
            n = int(msg.get("count") or 0)
            if msg.get("type") == "like":
                self.likes[f] += n
            elif msg.get("type") == "gift":
                self.gifts[f] += n
        elif topic == common.TOPIC_SHOP_EVENTS and msg.get("pop_product_id"):
            bisect.insort(self.pins, (t, seq, str(msg["pop_product_id"])))

    def closed_until(self, now: float) -> int:
        """End (seconds, exclusive) of the last closed frame."""
        if self.ended_t is not None:
            return frame_of(max(self.ended_t, self.max_t)) + FRAME_S
        idle = max(0.0, now - self.last_recv)
        t = self.max_t + (min(idle, IDLE_S) - GRACE_S) * self.speed if self.speed > 0 else self.max_t
        return frame_of(max(0.0, min(t, MAX_T)))

    def rows(self, now: float) -> dict[int, tuple]:
        if self.start_t is None:
            return {}
        first, end = frame_of(self.start_t), self.closed_until(now)
        n_cmt: collections.Counter = collections.Counter()
        users: dict[int, set] = collections.defaultdict(set)
        intents: collections.Counter = collections.Counter()
        for seq, (f, user) in self.comments.items():
            n_cmt[f] += 1
            if user:
                users[f].add(user)
            if seq in self.labels:
                intents[f, self.labels[seq]] += 1
        phases: collections.Counter = collections.Counter()
        cover: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
        for s0, s1, phase, product in self.sents.values():
            if phase in PHASE_COL:
                phases[frame_of(s1), phase] += 1  # J4 places a sentence by the `t` of live.phase = its end
            if product:
                f = frame_of(s0)
                while f < s1:
                    cover[f][product] += min(s1, f + FRAME_S) - max(s0, f)
                    f += FRAME_S
        out: dict[int, tuple] = {}
        pin_i, pinned = 0, None
        for f in range(first, end, FRAME_S):
            while pin_i < len(self.pins) and self.pins[pin_i][0] < f + FRAME_S:
                pinned = self.pins[pin_i][2]
                pin_i += 1
            v = [x for _, _, x in sorted(self.viewers.get(f, ()))]
            c = cover.get(f)
            out[f] = (
                round(sum(v) / len(v), 2) if v else None, v[0] if v else None, v[-1] if v else None,
                max(v) if v else None, len(v), n_cmt[f], len(users.get(f, ())),
                *(intents[f, x] for x in INTENTS), self.likes[f], self.gifts[f],
                *(phases[f, p] for p in PHASE_COL), pinned,
                min(c, key=lambda p: (-c[p], p)) if c else None,
            )
        return out

    def changed(self, now: float) -> dict[int, tuple]:
        return {f: r for f, r in self.rows(now).items() if self.written.get(f) != r}


class Timeline:
    def __init__(self) -> None:
        self.rooms: dict[str, Room] = {}
        self.slow_since = 0.0

    def add(self, topic: str, msg: dict[str, Any], recv: float) -> None:
        sid = msg.get("stream_id")
        if sid:
            self.rooms.setdefault(sid, Room(sid)).add(topic, msg, recv)

    def active(self, now: float) -> list[Room]:
        """Rooms to write. A finished or silent room is forgotten after AFTER_END_S."""
        for sid in [s for s, r in self.rooms.items() if now - r.last_recv > AFTER_END_S]:
            del self.rooms[sid]
        return [r for r in self.rooms.values() if r.start_t is not None]

    def flush(self, conn, now: float) -> int:
        """Read the slow values, write the changed rows. `written` moves only after the rows are committed."""
        rooms = self.active(now)
        if not rooms:
            return 0
        by_id = {r.stream_id: r for r in rooms}
        fresh = any(not r.written for r in rooms)  # a room just appeared: read all of its sentences and labels
        since = 0.0 if fresh else self.slow_since - SLOW_OVERLAP_S
        with conn.cursor() as cur:
            cur.execute("SELECT EXTRACT(EPOCH FROM NOW())")
            db_now = float(cur.fetchone()[0])
            cur.execute('SELECT stream_id, utt_id, "start", "end", phase, product FROM sentences '
                        "WHERE stream_id = ANY(%s) AND updated_at > to_timestamp(%s)", (list(by_id), since))
            for sid, utt, s0, s1, phase, product in cur.fetchall():
                by_id[sid].sents[utt] = (float(s0), float(s1), phase, product)
            cur.execute("SELECT stream_id, seq, label FROM comment_labels "
                        "WHERE stream_id = ANY(%s) AND updated_at > to_timestamp(%s)", (list(by_id), since))
            for sid, seq, label in cur.fetchall():
                by_id[sid].labels[int(seq)] = label
            todo = {r.stream_id: r.changed(now) for r in rooms}
            params = [(sid, f, *row) for sid, rows in todo.items() for f, row in rows.items()]
            if params:
                cur.executemany(UPSERT, params)
        self.slow_since = db_now
        for sid, rows in todo.items():
            by_id[sid].written.update(rows)
        return len(params)


UPSERT = (
    f"INSERT INTO timeline_10s (stream_id, t0, {', '.join(COLS)}) VALUES (%s, %s, {', '.join(['%s'] * len(COLS))}) "
    f"ON CONFLICT (stream_id, t0) DO UPDATE SET {', '.join(f'{c} = EXCLUDED.{c}' for c in COLS)}, updated_at = NOW() "
    f"WHERE ({', '.join(f'timeline_10s.{c}' for c in COLS)}) IS DISTINCT FROM "
    f"({', '.join(f'EXCLUDED.{c}' for c in COLS)})"
)


def seek_back(consumer, partitions: list, lookback_s: float) -> dict:
    """Assign `partitions`, start `lookback_s` ago; returns the end offsets the service must reach before writing."""
    consumer.assign(partitions)
    ends = consumer.end_offsets(partitions)
    found = consumer.offsets_for_times({p: int((time.time() - lookback_s) * 1000) for p in partitions})
    for p in partitions:
        consumer.seek(p, found[p].offset if found.get(p) else ends[p])
    return ends


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", default=common.KAFKA_BOOTSTRAP)
    ap.add_argument("--pg-dsn", default=common.POSTGRES_DSN)
    ap.add_argument("--lookback-hours", type=float, default=12.0)
    ap.add_argument("--every", type=float, default=2.0, help="seconds between two writes")
    args = ap.parse_args()

    from kafka import KafkaConsumer, TopicPartition  # type: ignore
    consumer = KafkaConsumer(bootstrap_servers=args.bootstrap, enable_auto_commit=False,
                             value_deserializer=lambda b: json.loads(b.decode("utf-8")))
    parts: list = []
    while not parts:
        known = {t: consumer.partitions_for_topic(t) for t in TOPICS}
        if all(known.values()):
            parts = [TopicPartition(t, p) for t, ps in known.items() for p in sorted(ps)]
        else:
            print(f"[timeline] waiting for topics {[t for t, p in known.items() if not p]}", flush=True)
            time.sleep(5)
    ends = seek_back(consumer, parts, args.lookback_hours * 3600)
    print(f"[timeline] reading {len(parts)} partitions from {args.lookback_hours:g} h ago", flush=True)

    stopping = {"flag": False}

    def on_signal(*_):
        stopping["flag"] = True

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    tl, caught_up, last = Timeline(), False, 0.0
    while not stopping["flag"]:
        for records in consumer.poll(timeout_ms=500).values():
            for rec in records:
                try:
                    tl.add(rec.topic, rec.value or {}, rec.timestamp / 1000)
                except (TypeError, ValueError, AttributeError) as ex:
                    print(f"[timeline] bad message {rec.topic}@{rec.offset}: {ex}", flush=True)
        if not caught_up:
            caught_up = all(consumer.position(p) >= ends[p] for p in parts)
            if not caught_up:
                continue
            print(f"[timeline] caught up, {len(tl.rooms)} rooms in range", flush=True)
        if time.time() - last < args.every:
            continue
        last = time.time()
        try:
            with common.get_pg_conn(args.pg_dsn) as conn:
                common.ensure_schema_updates(conn)
                n = tl.flush(conn, time.time())
            if n:
                print(f"[timeline] wrote {n} rows, {len(tl.rooms)} rooms", flush=True)
        except Exception as ex:  # noqa: BLE001  Postgres down: rows stay "changed" and go out on the next round
            print(f"[timeline] write failed, will retry: {type(ex).__name__}: {ex}", flush=True)
            time.sleep(3)
    consumer.close()


if __name__ == "__main__":
    main()
