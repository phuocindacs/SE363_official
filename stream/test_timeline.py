"""Offline tests for the v2 timeline, alerts and their API (22/12). No Kafka, no Postgres.

Run:
    .venv/Scripts/python.exe stream/test_timeline.py
SQL itself is only checked against a real Postgres with TEST_PG_DSN set (an empty test database, never the live one).
"""
from __future__ import annotations

import collections
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "stream"), str(ROOT / "stream" / "jobs")]
import alerts  # noqa: E402
import common  # noqa: E402
import j4_stats  # noqa: E402
import replay  # noqa: E402
import timeline  # noqa: E402

W = 1000.0  # wall clock of t = 0


def room(speed: float = 1.0, start: float = 0.0) -> timeline.Room:
    r = timeline.Room("r")
    r.add(common.TOPIC_SESSIONS, {"t": start, "event": "start", "speed": speed}, W)
    return r


def col(row: tuple, name: str):
    return row[timeline.COLS.index(name)]


def test_close_and_empty_frames() -> None:
    r = room()
    r.add(common.TOPIC_COMMENTS, {"t": 3.0, "seq": 1, "user_hash": "a"}, W + 3)
    assert r.rows(W + 11.9) == {}, "frame 0 closes at 10 s + 2 s grace"
    r.add(common.TOPIC_VIEWERS, {"t": 34.0, "seq": 2, "viewers": 50}, W + 34)
    rows = r.rows(W + 34)
    assert sorted(rows) == [0, 10, 20], rows
    assert col(rows[0], "comments") == 1 and col(rows[0], "viewers_avg") is None and col(rows[0], "viewers_n") == 0
    assert col(rows[10], "comments") == 0 and col(rows[10], "viewers_last") is None
    assert max(r.rows(W + 9999)) <= 160, "a room that died without an end must not grow empty frames forever"
    r.add(common.TOPIC_SESSIONS, {"t": 47.0, "event": "end"}, W + 47)
    assert max(r.rows(W + 47)) == 40, "the end closes the last frame at once"
    print("  [PASS] frames close after the grace, empty ones exist, dead rooms stop, end flushes")


def test_replay_speed_and_duplicates() -> None:
    r = room(speed=5.0)
    r.add(common.TOPIC_COMMENTS, {"t": 5.0, "seq": 1}, W + 1)
    assert sorted(r.rows(W + 5)) == [0], "x5: 4 wall seconds later the room is at t = 25, minus 2 s x5 grace"
    r.add(common.TOPIC_COMMENTS, {"t": 5.0, "seq": 1}, W + 1)
    assert col(r.rows(W + 5)[0], "comments") == 1, "a message read twice counts once"
    r.add(common.TOPIC_COMMENTS, {"t": 1e12, "seq": 2}, W + 1)
    assert len(r.rows(W + 5)) == 1, "broken t ignored"
    print("  [PASS] replay speed, duplicates, broken t")


def test_slow_values_change_only_their_rows() -> None:
    r = room()
    r.add(common.TOPIC_SHOP_EVENTS, {"t": 12.0, "seq": 1, "pop_product_id": "P1"}, W + 12)
    r.add(common.TOPIC_SHOP_EVENTS, {"t": 14.0, "seq": 2, "pop_product_id": None}, W + 14)
    r.add(common.TOPIC_COMMENTS, {"t": 31.0, "seq": 3, "user_hash": "a"}, W + 31)
    r.add(common.TOPIC_SESSIONS, {"t": 40.0, "event": "end"}, W + 40)
    now = W + 40
    r.written.update(r.changed(now))
    assert [col(r.written[f], "pinned_id") for f in (0, 10, 20, 30)] == [None, "P1", "P1", "P1"]
    assert r.changed(now) == {}
    r.sents["s1"] = (8.0, 13.0, "BAN", "m01")      # 2 s in frame 0, 3 s in frame 10; ends in frame 10
    r.sents["s2"] = (13.0, 20.0, "GIA_CHOT", "m02")  # 7 s in frame 10; ends exactly at 20 -> frame 20, like J4
    r.labels[3] = "chot"
    ch = r.changed(now)
    assert sorted(ch) == [0, 10, 20, 30], ch
    assert [col(ch[f], "product") for f in (0, 10, 20, 30)] == ["m01", "m02", None, None]
    assert (col(ch[10], "n_ban"), col(ch[20], "n_gia_chot"), col(ch[30], "c_chot")) == (1, 1, 1)
    print("  [PASS] phase, product, label and pin land in the right frames; unchanged rows are not rewritten")


def test_room_without_start_is_not_written() -> None:
    tl = timeline.Timeline()
    tl.add(common.TOPIC_COMMENTS, {"stream_id": "half", "t": 500.0, "seq": 9}, W)
    assert tl.active(W + 1) == []
    tl.add(common.TOPIC_SESSIONS, {"stream_id": "half", "t": 0.0, "event": "start", "speed": 1}, W - 500)
    assert [r.stream_id for r in tl.active(W + 1)] == ["half"], "events may be read before the start (other topic)"
    assert tl.active(W + timeline.AFTER_END_S + 1) == [] and not tl.rooms
    print("  [PASS] half-read rooms are skipped, old rooms forgotten")


class FakeCursor:
    def __init__(self, conn):
        self.conn, self.out = conn, []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def execute(self, sql, params=None):
        self.out = [(W,)] if "EXTRACT" in sql else self.conn.sents if "FROM sentences" in sql else []

    def fetchone(self):
        return self.out[0]

    def fetchall(self):
        return self.out

    def executemany(self, sql, params):
        if self.conn.fail:
            raise ConnectionError("down")
        assert all(sql.count("%s") == len(p) for p in params)
        self.conn.wrote.append(params)


class FakeConn:
    def __init__(self):
        self.sents, self.wrote, self.fail = [], [], False

    def cursor(self):
        return FakeCursor(self)


def test_flush_retries_after_postgres_error() -> None:
    tl, conn = timeline.Timeline(), FakeConn()
    tl.add(common.TOPIC_SESSIONS, {"stream_id": "r", "t": 0.0, "event": "start", "speed": 1}, W)
    tl.add(common.TOPIC_COMMENTS, {"stream_id": "r", "t": 1.0, "seq": 1}, W + 1)
    conn.fail = True
    try:
        tl.flush(conn, W + 15)
        raise AssertionError("must raise")
    except ConnectionError:
        pass
    conn.fail = False
    assert tl.flush(conn, W + 15) == 1 and tl.flush(conn, W + 15) == 0
    conn.sents = [("r", "s1", 1.0, 4.0, "KHAC", "m01")]
    assert tl.flush(conn, W + 15) == 1, "a phase that arrives later rewrites its frame"
    print("  [PASS] failed write is retried, then only changes are written")


def test_real_room_matches_j4() -> None:
    sid = "tt_prettyskin.vietnam_20261027_0922"
    if not (common.RAW_DIR / sid / "viewers.jsonl").exists():
        print("  [SKIP] prettyskin raw cache not present")
        return
    _, events = replay.load_session_events(sid, common.RAW_DIR, speed=60.0)
    r = timeline.Room(sid)
    j4 = []
    for t, topic, m in events:
        r.add(topic, m, W + t / 60)
        if topic == common.TOPIC_SENTENCES:
            label = ("BAN", "GIA_CHOT", "KHAC")[int(m["seq"]) % 3]  # made-up phases: only the counting is tested
            r.sents[m["utt_id"]] = (m["start"], m["end"], label, None)
            j4.append((common.TOPIC_PHASE, {**m, "label": label}))
        else:
            j4.append((topic, m))
    rows = r.rows(W + 1e6)
    per_min = {x["window_start"]: x for x in j4_stats.compute_window_stats(j4, 60, 60)}
    n = 0
    for w, m in per_min.items():
        fs = [rows[f] for f in range(int(w), int(w) + 60, 10) if f in rows]
        tot = {c: sum(col(x, c) for x in fs) for c in ("comments", "likes", "gifts", "viewers_n", "n_ban", "n_gia_chot", "n_khac")}
        assert all(tot[c] == m[c] for c in ("comments", "likes", "gifts")), (w, tot, m)
        if m["viewers_avg"] is not None:
            avg = sum((col(x, "viewers_avg") or 0) * col(x, "viewers_n") for x in fs) / tot["viewers_n"]
            assert abs(avg - m["viewers_avg"]) < 0.02, (w, avg, m)
            assert max(col(x, "viewers_max") or 0 for x in fs) == m["viewers_max"]
        s = tot["n_ban"] + tot["n_gia_chot"] + tot["n_khac"]
        assert (round(tot["n_ban"] / s, 4) if s else None) == m["share_ban"], w
        n += 1
    print(f"  [PASS] prettyskin: {len(rows)} frames add up to J4 on {n} minutes (comments, viewers, phases)")


def test_alerts() -> None:
    a = alerts.make_alert("r", "tu_cam", "s0012", 61.4, "Nói tuyệt đối", "speech_moderator@1", evidence={"text": "trị"})
    assert a["alert_id"] == "tu_cam:s0012:61"
    conn = FakeConn()
    alerts.upsert_alerts(conn, [a])
    assert json.loads(conn.wrote[0][0][alerts.COLS.index("evidence")]) == {"text": "trị"}
    assert "emitted_at" not in alerts.UPSERT and "ts_wall = " not in alerts.UPSERT
    for bad in ({"kind": "x"}, {"state": "x"}, {"severity": 4}):
        args = {"kind": "nhip", **bad}
        try:
            alerts.make_alert("r", args.pop("kind"), "k", 1.0, "t", "s", **args)
            raise AssertionError(bad)
        except ValueError:
            pass
    print("  [PASS] alert ids are stable, bad kinds are refused, first emitted_at and ts_wall are kept")


def test_schema_matches_code() -> None:
    sql = (ROOT / "stream" / "sql" / "v2.sql").read_text(encoding="utf-8")
    tabs = {n: set(re.findall(r"^    ([a-z]\w*) ", b, re.M))
            for n, b in re.findall(r"CREATE TABLE IF NOT EXISTS (\w+) \((.*?)\n\);", sql, re.S)}
    assert set(tabs) == {"timeline_10s", "comment_labels", "alerts", "alert_feedback"}
    assert tabs["timeline_10s"] == {"stream_id", "t0", "updated_at", *timeline.COLS}
    assert tabs["alerts"] == {*alerts.COLS, "emitted_at", "updated_at"}
    for name in (*alerts.KINDS, *alerts.STATES, *timeline.INTENTS):
        assert f"'{name}'" in sql, name
    assert sql in common.SCHEMA_UPDATES and common.TOPIC_ALERTS in common.TOPICS
    print("  [PASS] v2.sql, timeline.COLS and alerts.COLS agree")


def test_api() -> None:
    try:
        from fastapi.testclient import TestClient
        from stream.api import server
    except (ImportError, RuntimeError) as ex:  # RuntimeError: starlette without httpx (app image)
        print(f"  [SKIP] API: {ex}")
        return
    at = datetime.fromtimestamp(W, timezone.utc)
    log: list[tuple[str, tuple]] = []
    data = {"FROM timeline_10s": [{"t0": 10, "comments": 2, "updated_at": at}],
            "FROM alerts a": [{"alert_id": "a1", "verdict": None, "updated_at": at}],
            "FROM comment_labels": [{"seq": 5, "label": "chot", "score": None, "updated_at": at}],
            "SELECT 1 AS x": [{"x": 1}]}

    def fake_q(sql: str, params: tuple = ()) -> list[dict]:
        log.append((sql, params))
        return next(([dict(r) for r in rows] for k, rows in data.items() if k in sql), [])

    old, server.q = server.q, fake_q
    try:
        cur = dict.fromkeys(server.V2_EVENTS, 0.0)
        got = dict(server.v2_changes("r", cur))
        assert set(got) == {"timeline", "alerts", "labels"} and set(cur.values()) == {W}
        assert got["labels"] == [{"seq": 5, "label": "chot", "score": None}]
        c = TestClient(server.app)  # not entered: the startup hook would launch the room launcher
        body = {"stream_id": "r", "alert_id": "a1", "verdict": "dung"}
        assert c.post("/api/alerts/feedback", json=body).json() == {"ok": True}
        assert "INSERT INTO alert_feedback" in log[-1][0] and log[-1][1] == ("r", "a1", "dung")
        assert c.post("/api/alerts/feedback", json={**body, "verdict": "bi_phat"}).json() == {"ok": True}
        c.post("/api/alerts/feedback", json={**body, "verdict": ""})
        assert log[-1][0].startswith("DELETE FROM alert_feedback")
        assert c.post("/api/alerts/feedback", json={**body, "verdict": "x"}).status_code == 400
        data["SELECT 1 AS x"] = []
        assert c.post("/api/alerts/feedback", json=body).status_code == 404
    finally:
        server.q = old
    print("  [PASS] API: changed rows, cursors, feedback set / clear / refuse")


def test_postgres() -> None:
    """Every statement of v2 on a real, throw-away Postgres database."""
    dsn = os.environ.get("TEST_PG_DSN", "")
    if not dsn:
        print("  [SKIP] TEST_PG_DSN not set: SQL not run on Postgres")
        return
    from stream.api import server
    with common.get_pg_conn(dsn) as conn, conn.cursor() as cur:
        cur.execute("SELECT to_regclass('sessions') IS NOT NULL")
        if cur.fetchone()[0]:
            cur.execute("SELECT COUNT(*) FROM sessions")
            assert cur.fetchone()[0] == 0, "TEST_PG_DSN has rooms in it: use an empty test database"
        cur.execute((ROOT / "stream" / "sql" / "schema.sql").read_text(encoding="utf-8"))
        cur.execute("""CREATE TABLE IF NOT EXISTS alert_feedback (stream_id TEXT NOT NULL, alert_id TEXT NOT NULL,
                       verdict TEXT NOT NULL CHECK (verdict IN ('dung', 'bao_nham')),
                       updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), PRIMARY KEY (stream_id, alert_id))""")  # as on 22/12
        common._SCHEMA_DONE.clear()
        common.ensure_schema_updates(conn)
        common._SCHEMA_DONE.clear()
        common.ensure_schema_updates(conn)  # a second service starting later
        try:
            tl = timeline.Timeline()
            tl.add(common.TOPIC_SESSIONS, {"stream_id": "tst", "t": 0.0, "event": "start", "speed": 1}, W)
            tl.add(common.TOPIC_COMMENTS, {"stream_id": "tst", "t": 1.0, "seq": 1, "user_hash": "a"}, W + 1)
            assert tl.flush(conn, W + 15) == 1
            cur.execute("""INSERT INTO sentences (stream_id, utt_id, "start", "end", phase, product)
                           VALUES ('tst', 's1', 1, 4, 'BAN', 'm01')""")
            cur.execute("INSERT INTO comment_labels (stream_id, seq, label, model) VALUES ('tst', 1, 'chot', 'x')")
            cur.execute("INSERT INTO raw_events VALUES ('tst', 'comment', 1, 1.0, '{\"text\": \"chốt\"}')")
            assert tl.flush(conn, W + 15) == 1
            a = alerts.make_alert("tst", "nhip", "im_lang", 5.0, "Im lặng", "live_coach@1", ts_wall=W)
            alerts.upsert_alerts(conn, [a])
            alerts.upsert_alerts(conn, [{**a, "state": "xong", "ts_wall": None}])
            old, common.POSTGRES_DSN = common.POSTGRES_DSN, dsn
            try:
                row = server.timeline_since("tst", 0)[0]
                assert (row["comments"], row["c_chot"], row["n_ban"], row["product"]) == (1, 1, 1, "m01"), row
                al = server.alerts_since("tst", 0)[0]
                assert (al["state"], al["ts_wall"], al["verdict"]) == ("xong", W, None), al
                assert server.comments_since("tst", 0)[0]["label"] == "chot"
                assert len(server.labels_since("tst", 0)) == 1
                assert server.timeline_since("tst", row["updated_at"].timestamp() + 1) == []
                # a sentence TikTok punished is learned for the shop; the report reads the alerts of the live
                import asyncio
                import insight
                import speech_moderator as sm
                room = sm.Room("tst")
                room.found = [{"start": 5.0, "end": 9.0, "text": "qua dép lào nha", "utt_id": None, "ts_wall": W, "fast": True,
                               "group": "dieu_huong", "hit": "dép lào", "by": "tu_dien", "cancel": False, "said": 1}]
                b, = room.due(W + 10)
                alerts.upsert_alerts(conn, [b])
                svc = sm.Service()
                svc.learn(conn, W)
                assert svc.fined == []
                asyncio.run(server.api_alert_feedback(server.Feedback(stream_id="tst", alert_id=b["alert_id"], verdict="bi_phat")))
                svc.rooms["tst"] = room
                svc.learn(conn, W + sm.FINED_EVERY_S)
                assert room.fined == {"dép lào": "dieu_huong"}, svc.fined
                w, = insight.warned_pg(conn, "tst")
                assert (w["evidence"]["level"], w["evidence"]["points"]) == (2, 20), w
            finally:
                common.POSTGRES_DSN = old
        finally:
            for t in ("sentences", "comment_labels", "raw_events", "alerts", "alert_feedback", "timeline_10s"):
                cur.execute(f"DELETE FROM {t} WHERE stream_id = 'tst'")
    print("  [PASS] v2 SQL on Postgres")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    assert collections.Counter(timeline.COLS).most_common(1)[0][1] == 1
    test_close_and_empty_frames()
    test_replay_speed_and_duplicates()
    test_slow_values_change_only_their_rows()
    test_room_without_start_is_not_written()
    test_flush_retries_after_postgres_error()
    test_real_room_matches_j4()
    test_alerts()
    test_schema_matches_code()
    test_api()
    test_postgres()
    print("ALL TIMELINE TESTS PASSED")
