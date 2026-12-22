"""v2 timeline (22/12): one `timeline_10s` row per room and 10-second frame, for the live page and later insight.

Two sources:
  - Kafka, seconds old: live.sessions, live.comments, live.viewers, live.engagement, live.shop_events
  - Postgres, slower: phase and product of each sentence (`sentences`, J1 ~20 s, J2 minutes) and `comment_labels`
A frame is first written when it closes, then again whenever a slower value arrives. Only changed rows are written.

Restarts: see v2_loop.py. Events are de-duplicated by (topic, seq), like `raw_events`.

    python stream/timeline.py                 # Docker: service `timeline`, profile v2
"""
from __future__ import annotations

import bisect
import collections
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
import common  # noqa: E402
import v2_loop  # noqa: E402
from v2_loop import AFTER_END_S, MAX_T  # noqa: E402,F401

FRAME_S = 10
GRACE_S = 2.0            # wall seconds to wait for late messages before a frame closes
SLOW_OVERLAP_S = 30.0    # re-read window of the Postgres poll: J1 and J2 commit out of order
TOPICS = [common.TOPIC_SESSIONS, common.TOPIC_COMMENTS, common.TOPIC_VIEWERS, common.TOPIC_ENGAGEMENT,
          common.TOPIC_SHOP_EVENTS]
INTENTS = ("hoi_gia", "hoi_tt", "chot", "che", "chao", "spam")
PHASE_COL = {"BAN": "n_ban", "GIA_CHOT": "n_gia_chot", "KHAC": "n_khac"}
COLS = ["viewers_avg", "viewers_first", "viewers_last", "viewers_max", "viewers_n", "comments", "commenters",
        *(f"c_{x}" for x in INTENTS), "likes", "gifts", "n_ban", "n_gia_chot", "n_khac", "pinned_id", "product"]


def frame_of(t: float) -> int:
    return int(t // FRAME_S) * FRAME_S


class Room(v2_loop.RoomClock):
    """Everything known about one room; `rows(now)` gives the frames closed by wall time `now`."""

    def __init__(self, stream_id: str):
        super().__init__(stream_id)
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
        t = self.tick(topic, msg, recv)
        seq = int(msg.get("seq") or 0)
        if t is None or (topic, seq) in self.seen:
            return
        self.seen.add((topic, seq))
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
        t = self.now_t(now) - GRACE_S * self.speed
        return frame_of(max(0.0, t))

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
        self.rooms = v2_loop.Rooms(Room)
        self.slow_since = 0.0

    def add(self, topic: str, msg: dict[str, Any], recv: float) -> None:
        self.rooms.add(topic, msg, recv)

    def active(self, now: float) -> list[Room]:
        return self.rooms.active(now)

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


def main() -> None:
    args = v2_loop.cli(__doc__).parse_args()
    tl = Timeline()

    def tick(conn, now: float) -> str:
        n = tl.flush(conn, now)
        return f"wrote {n} rows, {len(tl.rooms)} rooms" if n else ""

    v2_loop.run("timeline", TOPICS, tl.add, tick, args.bootstrap, args.pg_dsn, args.lookback_hours)


if __name__ == "__main__":
    main()
