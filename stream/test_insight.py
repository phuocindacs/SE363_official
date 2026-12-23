"""Offline tests for the after-session insights (22/12): planted effects are found, noise is not, numbers match the text.

Run:
    .venv/Scripts/python.exe stream/test_insight.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
import common  # noqa: E402
import insight as ins  # noqa: E402

C, S, V, P = common.TOPIC_COMMENTS, common.TOPIC_SENTENCES, common.TOPIC_VIEWERS, common.TOPIC_SHOP_EVENTS


def fake(sid: str, seed: int, drop: float = 0.0, minutes: int = 90, users: str = "u") -> ins.Session:
    """A session whose host changes product every ~5 minutes; viewers then lose `drop` for 3 minutes."""
    rng, ev, end = np.random.default_rng(seed), [], minutes * 60
    pins = np.cumsum(rng.uniform(200, 400, end // 300))
    pins = [float(t) for t in pins if t < end - 200]
    noise = 0.0
    for t in range(0, end, 5):
        noise = 0.9 * noise + rng.normal(0, 3)
        low = drop if any(0 <= t - p < 180 for p in pins) else 0.0
        ev.append((float(t), V, {"t": float(t), "viewers": int(200 * (1 - low) + noise)}))
    for i, p in enumerate(pins):
        ev.append((p, P, {"t": p, "pop_product_id": f"sp{i % 6}"}))
    words = "áo quần váy đầm mũ dép vải len lụa nơ cổ tay dài ngắn rộng hẹp mềm dày mỏng nhẹ".split()
    for t in np.arange(5, end, 9.0):
        ev.append((t + 8, S, {"t": t + 8, "start": t, "end": t + 8, "text": " ".join(rng.choice(words, 12))}))
    for i, t in enumerate(np.sort(rng.uniform(0, end, 200))):
        ev.append((float(t), C, {"t": float(t), "text": "chốt đơn" if i % 10 == 0 else "đẹp quá", "user_hash": f"{users}{i % 40}"}))
    ev.sort(key=lambda e: e[0])
    return ins.Session(sid, [(t, k, {**m, "seq": i}) for i, (t, k, m) in enumerate(ev, 1)])


def numbers_in(x) -> set[str]:
    if isinstance(x, dict):
        return set().union(set(), *(numbers_in(v) for v in x.values()))
    if isinstance(x, list):
        return set().union(set(), *(numbers_in(v) for v in x))
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return {ins.num(abs(x)), str(abs(round(x)))}
    return set(re.findall(r"\d+(?:,\d+)?", str(x)))


def test_effect() -> None:
    r = ins.report([fake("tt_a_20261201_0800", 1, 0.2), fake("tt_a_20261202_0800", 2, 0.2)])
    e = [x for x in r["insights"] if x["kind"] == "effect"]
    assert [(x["numbers"]["what"], x["numbers"]["on"]) for x in e] == [("doi_mon", "viewers")], [x["title"] for x in e]
    assert -25 < e[0]["numbers"]["change"] < -8 and "giảm" in e[0]["title"] and "Báo trước" in e[0]["suggest"]
    false = sum(t["kept"] for k in range(30) for t in ins.report([fake("tt_a_20261201_0800", 50 + k)])["tests"])
    assert false <= 5, f"{false} effects in 30 sessions without any"
    few = ins.effects([fake("tt_a_20261201_0800", 3, 0.3, minutes=20)])
    assert not [t for t in few if t["what"] == "doi_mon"], "under 8 moments: not tested"
    print(f"  [PASS] a planted drop is found, {false} false effects in 30 quiet sessions, few moments are not tested")


def test_numbers() -> None:
    a, b = fake("tt_a_20261201_0800", 1, 0.2), fake("tt_a_20261202_0800", 2, 0.2)
    ev = [*b.ev, (3000.0, S, {"t": 3000.0, "start": 2996.0, "end": 3000.0, "text": "kem này trị mụn nha", "seq": 90001}),
          (2000.0, C, {"t": 2000.0, "text": "áo này có size 45kg không shop", "user_hash": "x", "seq": 90002})]
    b = ins.Session(b.sid, sorted(ev, key=lambda e: e[0]))
    r = ins.report([b, a])                                               # given in the wrong order
    assert [s["stream_id"] for s in r["sessions"]] == [a.sid, b.sid]
    kinds = {x["kind"] for x in r["insights"]}
    assert {"effect", "cau_hoi", "tu_cam", "khach_quen"} <= kinds, kinds
    for x in r["insights"]:
        free = {"2", "1"} if x["kind"] == "effect" else set()            # "trong 2 phút sau"
        bad = set(re.findall(r"\d+(?:,\d+)?", x["title"])) - numbers_in(x["numbers"]) - free
        assert not bad, (x["title"], bad)
        assert x["suggest"] and x["check"]
    md = ins.markdown(json.loads(json.dumps(r)))
    assert all(x["title"] in md for x in r["insights"]) and "chưa phải nguyên nhân" in md
    assert "Chưa có điều gì" in ins.markdown({**r, "insights": []})
    print(f"  [PASS] {len(r['insights'])} insights of {len(kinds)} kinds; every number in the text is in its row")


def test_counts() -> None:
    say = lambda a, b, x: (b, S, {"t": b, "start": a, "end": b, "text": x})  # noqa: E731
    line = "mẫu này chất cotton co giãn bốn chiều mặc rất mát nha mọi người"
    ev = [say(0, 5, line), say(25, 30, "ok"), say(31, 36, line), say(300, 310, "chào cả nhà"),
          (10.0, P, {"t": 10.0, "pop_product_id": "A"}), (20.0, P, {"t": 20.0, "pop_product_id": "A"}),
          (40.0, P, {"t": 40.0, "pop_product_id": "B"}), (50.0, P, {"t": 50.0, "pop_product_id": None}),
          (45.0, C, {"t": 45.0, "text": "chốt đơn", "user_hash": "u"}), (46.0, V, {"t": 46.0, "viewers": 10}),
          (12.0, V, {"t": 12.0, "viewers": 30})]
    s = ins.Session("x", sorted(ev, key=lambda e: e[0]))
    assert s.silences() == [(5.0, 20.0)] and len(s.parts) == 2, "a hole in the transcript is not a silence"
    assert [p for _, p in s.pins] == ["A", "B"]
    p = {x["product_id"]: x for x in ins.products(s)}
    assert (p["B"]["chot"], p["A"]["chot"], p["B"]["viewers_vs_session_pct"], p["A"]["viewers_vs_session_pct"]) == (1, 0, -50, 50)
    assert ins.repeated(s)["repeated"] == 1 and ins.repeated(s)["sentences"] == 2
    empty = ins.report([ins.Session("tt_x_20261201_0800", [])])
    assert empty["insights"] == [] and empty["sessions"][0]["viewers_median"] is None
    print("  [PASS] silences, pinned products, repeated script, empty session")


def test_keep_viewers() -> None:
    a = fake("tt_a_20261201_0800", 1)
    assert ins.invites(a) == 0 and ins.peaks(a) is None, "comments spread evenly: no peak"
    row = {x["kind"]: x for x in ins.report([a])["insights"]}["giu_khach"]
    assert row["numbers"]["times"] == 0 and "khung chat của TikTok Shop" in row["suggest"]
    say = lambda t, x: (t + 4, S, {"t": t + 4, "start": t, "end": t + 4, "text": x})  # noqa: E731
    extra = [say(300.0 * k + 1, "cả nhà bấm follow kênh giúp em nha") for k in range(1, 15)]
    extra += [say(301.0 + 20, "nhớ follow kênh nha"), say(620.0, "đồng hồ này theo dõi nhịp tim nha")]
    extra += [say(2000.0, "mẫu này mặc lên eo nhỏ liền nha mấy chị")]
    extra += [(2010.0 + k, C, {"t": 2010.0 + k, "text": "chốt đơn", "user_hash": f"b{k}"}) for k in range(12)]
    b = ins.Session(a.sid, sorted([*a.ev, *extra], key=lambda e: e[0]))
    assert ins.invites(b) == 14, "once per minute, and watching a heart rate is no invitation"
    r = ins.report([b])
    rows = {x["kind"]: x for x in r["insights"]}
    m = rows["doan_hay"]["numbers"]["moments"]
    assert "giu_khach" not in rows and len(m) == 1 and m[0]["comments"] >= 12 and "eo nhỏ" in m[0]["said"], m
    assert "eo nhỏ" in ins.markdown(r) and "kênh riêng của shop" in rows["doan_hay"]["suggest"]
    bad = [(t, k, {**x, "text": x["text"] + " add da lô em"} if "eo nhỏ" in str(x.get("text")) else x) for t, k, x in b.ev]
    assert ins.peaks(ins.Session(b.sid, bad)) is None, "a sentence with a violation is not something to say again"
    told = [{"title": "", "suggest": "", "evidence": {"match": "eo nhỏ liền"}}]
    assert ins.peaks(ins.Session(b.sid, b.ev, told)) is None, "nor one that only the LLM found"
    left = ins.Session(b.sid, [(t, k, {**x, "viewers": 100} if k == V and t > 2000 else x) for t, k, x in b.ev])
    assert ins.peaks(left) is None, "not a good minute when viewers are leaving"

    ev = lambda level: {"group": "dieu_huong", "text": "x", "rule": "r", "level": level, "points": 20}  # noqa: E731
    w = [{"title": "Kéo khách", "suggest": "Mời", "evidence": ev(k)} for k in (3, 2, 3)]
    x = {x["kind"]: x for x in ins.report([ins.Session(a.sid, a.ev, w)])["insights"]}["tu_cam"]
    assert "3 lần" in x["title"] and "1 tiếng lóng, 2 nói vòng" in x["title"] and "tối đa 20 điểm" in x["suggest"], x
    print("  [PASS] invitations to follow, minutes with many buying comments, alerts kept from the live with their level")


def test_postgres_rows() -> None:
    class Cur:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        n = 2
        def execute(self, q, args): self.q = q
        def fetchall(self):
            if "FROM alerts" in self.q:
                return [("Kéo khách", "Mời", '{"level": 3}', False), ("Giá", "Bỏ", {"level": 1}, True)][:self.n]
            if "FROM sentences" in self.q:
                return [("s0001", 1.0, 5.0, "chào cả nhà")]
            return [("viewer", 3.0, {"viewers": 12, "seq": 4}), ("comment", 2.0, json.dumps({"text": "hi", "user_hash": "u"})),
                    ("shop_event", 4.0, {"pop_product_id": 7}), ("other", 1.0, {})]

    conn = type("Conn", (), {"cursor": lambda self: Cur()})()
    s = ins.Session("r", ins.from_pg(conn, "r"))
    assert (s.comments, s.viewers, s.pins, s.sents) == ([(2.0, "hi", "u")], [(3.0, 12)], [(4.0, "7")], [(1.0, 5.0, "chào cả nhà")])
    assert ins.warned_pg(conn, "r") == [{"title": "Kéo khách", "suggest": "Mời", "evidence": {"level": 3}}]
    Cur.n = 0
    assert ins.warned_pg(conn, "r") is None
    a = fake("tt_a_20261201_0800", 1)
    ev = sorted([*a.ev, (50.0, S, {"t": 50.0, "start": 46.0, "end": 50.0, "text": "qua dép lào nha"})], key=lambda e: e[0])
    kinds = lambda w: {x["kind"] for x in ins.report([ins.Session(a.sid, ev, w)])["insights"]}  # noqa: E731
    assert "tu_cam" in kinds(None) and "tu_cam" not in kinds([]), "what the LLM refused live stays out of the report"
    print("  [PASS] rows as Postgres gives them (fake connection)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("Testing insights...")
    for fn in (test_effect, test_numbers, test_counts, test_keep_viewers, test_postgres_rows):
        fn()
    print("ALL INSIGHT TESTS PASSED")
