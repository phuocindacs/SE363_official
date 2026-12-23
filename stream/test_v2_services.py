"""Offline tests for the v2 services: comment intents, unanswered questions, live coach, frame check, speech (22/12).
No Kafka, no Postgres. The frame test also decodes a small video when ffmpeg is there.

Run:
    .venv/Scripts/python.exe stream/test_v2_services.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "stream"), str(ROOT / "video")]
import comment_intel as ci  # noqa: E402
import common  # noqa: E402
import frame_check as fc  # noqa: E402
import intent  # noqa: E402
import live_coach as lc  # noqa: E402
import speech_moderator as sm  # noqa: E402
import v2_loop  # noqa: E402

W = 1000.0  # wall clock of t = 0
C, S, V, P = common.TOPIC_COMMENTS, common.TOPIC_SENTENCES, common.TOPIC_VIEWERS, common.TOPIC_SHOP_EVENTS


class Feed:
    """Sends events to one room at speed 1, arriving `late` seconds after they happened."""

    def __init__(self, cls):
        self.room, self.seq = cls("r"), 0
        self.room.add(common.TOPIC_SESSIONS, {"t": 0.0, "event": "start", "speed": 1.0}, W)

    def __call__(self, topic: str, t: float, late: float = 0.0, **msg):
        self.seq += 1
        self.room.add(topic, {"t": t, "seq": self.seq, **msg}, W + t + late)
        return self.seq

    def say(self, t: float, text: str, late: float = 0.0):
        return self(S, t, late, start=t - 4, end=t, text=text)


def test_intent() -> None:
    cases = {
        "hoi_gia": ["áo này giá bao nhiêu shop", "bn tiền v ạ", "Có voucher không c", "ship bao nhiêu tiền ạ", "gia bao nhieu"],
        "hoi_tt": ["có size L k ạ", "Lên mã 41", "1m65 68kg size", "da dầu dùng đc ko", "1 thùng được nhiêu hộp vậy chị",
                   "Chảo này có chống dính không", "co size M khong shop", "Hi em, có cáp 2m ko e"],
        "chot": ["Chốt đơn", "đã đặt r ạ", "cho e 2 hộp", "em lấy 3 cái", "da mua"],
        "che": ["Em đặt nhầm rồi", "Đơn giao chậm quá", "hàng bị lỗi", "đắt quá"],
        "chao": ["Chào shop", "@Lan Chào mom Lan nha", "🥰", ":)))", "cảm ơn em"],
        "spam": ["0912 345 678", "ib zalo nha", "vào https://abc.xyz nhận quà"],
        None: ["", "???", "k chị ạ", "chảo chống dính", "6tr", "đánh giá cao"],
    }
    wrong = [(x, want, intent.classify(x)) for want, xs in cases.items() for x in xs if intent.classify(x) != want]
    assert not wrong, wrong
    long = "Đừng quên áp hết các mã giảm giá trước khi thanh toán để được giá hời nhất nha cả nhà mình ơi, không bỏ lỡ ưu đãi hôm nay"
    assert intent.classify(long) is None, "the shop's own announcement is not a question"
    print("  [PASS] intents, with and without marks; unsure comments stay unlabelled")


def test_questions() -> None:
    f = Feed(ci.Room)
    f.say(5, "chào cả nhà hôm nay shop lên áo khoác gió")
    a = f(C, 10, text="áo khoác có size XL không shop", user_hash="a")
    b = f(C, 40, text="ao khoac co size XL k a", user_hash="b")
    f(C, 41, text="Mã 14 còn không", user_hash="c")
    f(C, 42, text="mã 41 còn không", user_hash="c")
    f.say(60, "cả nhà thả tim giúp em với nha")
    assert not f.room.due(W + 99), "90 s are not over"
    f(V, 100, viewers=5)
    got = f.room.due(W + 100)
    assert [x["evidence"]["seqs"] for x in got] == [[a, b]], got
    assert got[0]["severity"] == 2 and got[0]["evidence"]["n_users"] == 2 and got[0]["ts_wall"] == W + 100
    assert got[0]["alert_id"] == f"cau_hoi:{a}:10" and not f.room.due(W + 101), "raised once"
    f.say(125, "áo khoác này có size XL cho bạn nào người to nhé")
    late = f.room.due(W + 126)
    assert [(x["state"], x["alert_id"]) for x in late] == [("xong", got[0]["alert_id"])], late
    f(C, 131, text="hi", user_hash="z")
    nums = f.room.due(W + 133)
    assert len(nums) == 2 and all(len(x["evidence"]["seqs"]) == 1 for x in nums), "mã 14 and mã 41 are two questions"

    g = Feed(ci.Room)                         # answered in time, also when the sentence arrives before the comment
    g.say(20, "sữa A2 này cho bé từ hai tuổi nha")
    g(C, 15, text="sữa A2 cho bé mấy tuổi ạ", user_hash="a")
    g(C, 120, text="hi", user_hash="b")
    g.say(120, "cảm ơn cả nhà")
    assert g.room.due(W + 121) == []

    h = Feed(ci.Room)                         # the host cannot be heard: nothing is claimed
    h(C, 10, text="áo khoác có size XL không shop", user_hash="a")
    h(C, 200, text="hi", user_hash="b")
    assert h.room.due(W + 200) == []

    k = Feed(ci.Room)                         # the shop's greeting bot asks nothing
    k.say(1, "chào cả nhà")
    for i in range(ci.BOT_GREETINGS):
        k(C, 2 + i, text=f"@Khách {i} Chào mom nha", user_hash="bot")
    k(C, 20, text="Cả nhà cần tư vấn sữa nào ạ?", user_hash="bot")
    k.say(100, "dạ em đây")
    k(C, 115, text="hi", user_hash="b")
    assert k.room.due(W + 116) == [] and len(k.room.labels) >= ci.BOT_GREETINGS
    print("  [PASS] questions: grouping, 90 s, late answer, numbers, no ASR, shop bot")


def test_clock() -> None:
    f = Feed(lc.Room)
    f(V, 50, viewers=5)
    f.say(48, "dạ", late=12)
    assert f.room.now_t(W + 60) == 60, "a late sentence does not move the clock back"
    assert f.room.now_t(W + 9999) == 50 + v2_loop.IDLE_S, "a dead room stops"
    r = lc.Room("x")                          # events read before the room's start: speed was not known yet
    r.add(V, {"t": 50.0, "seq": 1, "viewers": 5}, W + 10)
    r.add(common.TOPIC_SESSIONS, {"t": 0.0, "event": "start", "speed": 5.0}, W)
    assert r.now_t(W + 12) == 60 and r.wall_of(40.0, W + 12) == W + 8
    print("  [PASS] room clock: late events, dead room, replay speed")


def test_restart() -> None:
    """After a restart the same alert_id comes back; one that is long over does not."""
    f = Feed(ci.Room)
    f.say(5, "chào cả nhà")
    f(C, 10, text="áo khoác có size XL không shop", user_hash="a")
    f.say(100, "cả nhà thả tim nha")
    ids = [x["alert_id"] for x in f.room.due(W + 101)]
    g = Feed(ci.Room)
    g.say(5, "chào cả nhà")
    g(C, 10, text="áo khoác có size XL không shop", user_hash="a")
    g.say(100, "cả nhà thả tim nha")
    g.say(130, "tiếp nha")
    assert ids and [x["alert_id"] for x in g.room.due(W + 131)] == ids
    g = Feed(ci.Room)
    g.say(5, "chào cả nhà")
    g(C, 10, text="áo khoác có size XL không shop", user_hash="a")
    g.say(2000, "tiếp nha")
    assert g.room.due(W + 2000) == []
    print("  [PASS] restart: same ids, old questions stay quiet")


class Conn:
    """Stands in for Postgres; `down` makes the next statements fail."""

    def __init__(self):
        self.rows, self.down, self.fined = [], False, []

    def cursor(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def executemany(self, sql, rows):
        if self.down:
            raise OSError("down")
        self.rows += [(sql.split()[2], r) for r in rows]

    def execute(self, sql, args=()):                                    # phrases the shop marked "bi_phat"
        assert "bi_phat" in sql, sql

    def fetchall(self):
        return self.fined


def test_write() -> None:
    svc, conn, sent = ci.Service(), Conn(), []
    svc.out.producer = type("K", (), {"send": lambda self, topic, key, value: sent.append((topic, key, value))})()
    svc.rooms.add(common.TOPIC_SESSIONS, {"stream_id": "r", "t": 0.0, "event": "start", "speed": 1.0}, W)
    svc.rooms.add(S, {"stream_id": "r", "t": 95.0, "seq": 1, "start": 90.0, "end": 95.0, "text": "thả tim nha"}, W + 95)
    svc.rooms.add(C, {"stream_id": "r", "t": 10.0, "seq": 1, "text": "có size XL không", "user_hash": "a"}, W + 95)
    svc.rooms.add(C, {"stream_id": "half", "t": 10.0, "seq": 1, "text": "có size XL không"}, W + 95)
    conn.down = True
    for _ in range(2):
        try:
            svc.flush(conn, W + 101)
            raise AssertionError("should fail")
        except OSError:
            pass
    conn.down = False
    svc.flush(conn, W + 102)
    svc.flush(conn, W + 103)
    assert [t for t, _ in conn.rows] == ["comment_labels", "alerts"], conn.rows
    assert conn.rows[0][1] == ("r", 1, "hoi_tt", intent.MODEL)
    assert len(sent) == 1 and sent[0][0] == common.TOPIC_ALERTS and sent[0][2]["seq"] == 1
    print("  [PASS] writes: kept while Postgres is down, then once; half-read rooms are skipped")


def test_coach_silence() -> None:
    f = Feed(lc.Room)
    for t in range(5, 60, 5):
        f(V, t, viewers=5)
        f.say(t, "giá hôm nay tốt lắm", late=8)
    assert f.room.due(W + 90) == [], "sentences arrive 8 s late, so 35 s without one is 27 s of silence"
    got = f.room.due(W + 95)
    assert [x["evidence"]["rule"] for x in got] == ["im_lang"] and got[0]["t"] == 55 and got[0]["ts_wall"] == W + 85, got
    f.say(100, "dạ em đây", late=8)
    assert [x["state"] for x in f.room.due(W + 108)] == ["xong"]
    assert f.room.due(W + 180) == [], "nothing at all arrives: the connection is down, the host may be talking"
    f(V, 100 + lc.HOST_GONE_S + 20, viewers=5)
    assert f.room.due(W + 100 + lc.HOST_GONE_S + 20) == [], "a long break, or ASR stopped"
    print("  [PASS] coach: silence allows for late sentences, clears, ignores breaks")


def test_coach_price() -> None:
    f = Feed(lc.Room)
    f(P, 10, pop_product_id=7)
    for t in range(12, 200, 10):
        f.say(t, "chất vải mềm giảm nhạy cảm cho da")
        f(P, t, pop_product_id=7)
        got = f.room.due(W + t)
        assert [x["evidence"]["rule"] for x in got] == (["chua_bao_gia"] if t == 192 else []), (t, got)
    f.say(205, "hôm nay chỉ còn hai trăm nghìn")
    assert [x["state"] for x in f.room.due(W + 205)] == ["xong"]
    f(P, 210, pop_product_id=8)
    f.say(212, "giá một trăm chín chín")
    f.say(400, "áo này đẹp lắm")
    assert f.room.due(W + 400) == [], "price was said for this product"
    print("  [PASS] coach: price reminder once per pinned product, cleared by a price")


def test_coach_viewers() -> None:
    f = Feed(lc.Room)
    for t in range(0, 300, 5):
        f(V, t, viewers=100)
        assert f.room.due(W + t) == []
    kinds = []
    for t in range(300, 700, 5):
        f(V, t, viewers=60 if t < 500 else 95)
        kinds += [(t, x["state"], x["evidence"]["from"], x["evidence"]["pct"]) for x in f.room.due(W + t)]
    assert [k[1:] for k in kinds] == [("xac_nhan", 100, -40), ("xong", 100, -40)], kinds
    assert 310 <= kinds[0][0] <= 320 and 510 <= kinds[1][0] <= 520, kinds
    small = Feed(lc.Room)
    for t in range(0, 400, 5):
        small(V, t, viewers=10 if t < 300 else 4)
        assert small.room.due(W + t) == [], "a room of 10 viewers moves by chance"
    print("  [PASS] coach: viewers drop and come back, small rooms are left alone")


def test_coach_limit() -> None:
    f, n = Feed(lc.Room), 0
    for i in range(8):
        t0 = 60.0 * i
        f.say(t0 + 5, "giá tốt")
        n += sum(x["state"] == "xac_nhan" for x in f.room.due(W + t0 + 59.9))
    assert n == lc.MAX_NUDGES, n
    print("  [PASS] coach: at most 4 reminders in 10 minutes")


def test_banned_words() -> None:
    w = sm.Words()
    for name, g in w.groups.items():
        assert g["title"] and g["suggest"] and g["severity"] in (1, 2, 3) and g["sources"], name
        assert all(x in w.sources and w.sources[x]["url"].startswith("https://") for x in g["sources"]), name
    cases = {
        "dieu_huong": ["chị kết bạn da lô với em nha", "qua dép lào em gửi mẫu", "bên sốp pi em cũng có", "ở sàn cam bán đắt hơn"],
        "so_dien_thoai": ["gọi em không chín tám bảy sáu năm bốn ba hai một nha", "số em là 0912345678"],
        "nhu_thuoc": ["kem này trị mụn dứt điểm nha", "Uống vô là khỏi hẳn viêm luôn"],
        "tuyet_doi": ["hiệu quả một trăm phần trăm luôn", "máy này tốt nhất phân khúc", "không có đối thủ luôn"],
        "cap_toc": ["trắng bật ba tông", "hết mụn chỉ sau bảy ngày"],
        "giam_can": ["uống cái này giảm năm ký", "tan mỡ bụng nhanh lắm"],
        "gia": ["giá rẻ nhất thị trường luôn"],
        "qua_tuong_tac": ["thả tim để nhận quà nha"],
        "che_ben_khac": ["hàng ngoài kia toàn hàng giả thôi, bên khác bán hàng nhái"],
        "hang_nhai": ["túi này y chang gucci luôn", "giày rep một một nha", "hàng cắt mác nên giá mềm"],
        None: ["em không dám nói trị mụn dứt điểm đâu", "son này không có trị thâm môi nha", "một trăm phần trăm cốt tông",
               "không một không hai không ba không bốn đều có", "khỏi mua dây nha", "mã số một nha", "giảm năm mươi phần trăm trong ba ngày",
               "bảo hành hai năm đổi trả bảy ngày", "a lô a lô", "bị đổ nước nên hơi lo lắng", "giá trị cao", "đẹp trai nhất thế giới",
               "bên em không bán hàng nhái", "ốp này gắn vừa máy iphone", "còn nguyên tem mác mới đổi trả nha",
               "shop không hề che giấu hay cắt nhãn mác gì"],
    }
    wrong = [(x, want, w.search(x)) for want, xs in cases.items() for x in xs
             if (want is None and w.search(x)) or (want and want not in dict(w.search(x)))]
    assert not wrong, wrong
    far = "không trị được gì đâu " + "rồi mình nói qua cái áo này trước cho mọi người nghe nha " + "còn chai này trị mụn"
    assert "nhu_thuoc" in dict(w.search(far)), "a 'not' far away does not cancel"
    assert w.search("thâm nha", before="kem này trị") and not w.search("nha chị", before="kem này trị mụn"), "cut sentences"
    w.allow = {"tiemthuoc": ["trị mụn"]}
    assert not w.search("kem trị mụn", stream_id="tt_tiemthuoc_1") and w.search("kem trị mụn", stream_id="tt_x_1")
    level = lambda x: [w.level(g, h) for g, h in w.search(x) if g == "dieu_huong"]  # noqa: E731
    assert (level("add da lô em"), level("qua dép lào nha"), level("dép lào hay da lô đều được")) == ([1], [2], [1])
    for name, g in w.groups.items():
        assert (g.get("points") in (10, 20, 40)) == bool(g.get("points_row")), name
        for k in (1, 2, 3):
            risk = w.risk(name, k)
            assert str(g.get("points") or "chưa thấy số điểm") in risk and "an toàn" not in risk, risk
    print(f"  [PASS] {len(w.groups)} groups of phrases, each with a source; negation, cut sentences, allow list, slang, points")


def test_speech() -> None:
    E = common.TOPIC_WORDS
    f = Feed(sm.Room)
    f(S, 20.0, 12.0, start=15.0, end=20.0, text="kem này trị mụn nha", utt_id="s1", ts_wall=W + 20)
    a, = f.room.due(W + 32)
    assert (a["kind"], a["state"], a["t"], a["ts_wall"]) == ("tu_cam", "nghi_ngo", 15.0, W + 20)
    assert a["evidence"]["utt_id"] == "s1" and a["evidence"]["match"] == "trị mụn" and a["suggest"] and a["evidence"]["rule"]
    f(S, 60.0, 12.0, start=55.0, end=60.0, text="trị mụn luôn", utt_id="s2")
    f(S, 60.0, 12.0, start=55.0, end=60.0, text="trị mụn luôn", utt_id="s2")
    assert f.room.due(W + 72) == [], "same group within 5 minutes"
    f(S, 400.0, 12.0, start=395.0, end=400.0, text="trị nám nữa, add da lô em", utt_id="s3")
    assert sorted((x["evidence"]["group"], x["state"]) for x in f.room.due(W + 412)) == [
        ("dieu_huong", "xac_nhan"), ("nhu_thuoc", "nghi_ngo")]
    f(S, 800.0, start=795.0, end=800.0, text="kem trị mụn")
    f(S, 801.0, start=799.0, end=801.0, text="chào cả nhà")
    assert [x["state"] for x in f.room.due(W + 802)] == ["nghi_ngo"], "only an early segment can be cancelled"

    f = Feed(sm.Room)                                                   # raised from the segment, before the sentence
    f(E, 10.0, 0.5, start=8.0, end=10.0, text="trị mụn dứt điểm")
    a, = f.room.due(W + 11)
    assert a["state"] == "nghi_ngo" and a["evidence"]["utt_id"] is None and abs(a["ts_wall"] - (W + 10)) < 1
    f(S, 14.0, 10.0, start=5.0, end=14.0, text="em không dám nói là trị mụn dứt điểm đâu", utt_id="s1")
    b, = f.room.due(W + 24)
    assert (b["alert_id"], b["state"]) == (a["alert_id"], "huy"), "the full sentence says the opposite"
    f(E, 40.0, 0.5, start=38.0, end=40.0, text="kem trị mụn nha")
    a, = f.room.due(W + 41)
    f(S, 39.0, 13.0, start=30.0, end=39.0, text="tới chai này nè kem", utt_id="s2")
    assert f.room.due(W + 52) == [], "the words may be in the next sentence"
    f(S, 42.0, 13.0, start=39.0, end=42.0, text="trị mụn nha mọi người", utt_id="s3")
    b, = f.room.due(W + 55)
    assert (b["alert_id"], b["state"], b["evidence"]["utt_id"]) == (a["alert_id"], "nghi_ngo", "s3") and not f.room.early

    f = Feed(sm.Room)                                                   # a service that restarts says nothing about old speech
    f(S, 20.0, 12.0, start=15.0, end=20.0, text="kem này trị mụn nha", utt_id="s1")
    f(V, 900.0, viewers=10)
    assert f.room.due(W + 900) == []
    print("  [PASS] speech alerts: once per 5 minutes, early from a segment, kept or cancelled by the full sentence")


def test_speech_llm() -> None:
    import json
    import time as clock

    class Gate:
        """Answers what the test puts in `reply`; an Exception is raised."""
        reply, asked = "{}", []

        def call(self, args, key, body, *, job, stream_id):
            self.asked.append((job, stream_id, body["messages"][1]["content"]))
            if isinstance(self.reply, Exception):
                raise self.reply
            return {"choices": [{"message": {"content": self.reply}}]}

    gate = Gate()
    svc, conn = sm.Service(reader=sm.Reader("kaggle", "m", gate=gate)), Conn()
    sent: list[dict] = []
    svc.out.flush = lambda conn: (sent.extend(svc.out.pending), svc.out.pending.clear())[0] or 0  # no Postgres here
    say = lambda t, text, topic=common.TOPIC_WORDS, **k: svc.rooms.add(  # noqa: E731
        topic, {"stream_id": "r", "t": t, "start": t - 4, "end": t, "text": text, **k}, W + t)

    def tick(t: float) -> str:
        said = svc.flush(conn, W + t)
        for _ in range(200):
            if all(j.done() for *_, j in svc.reader.jobs):
                break
            clock.sleep(0.01)
        return said + svc.flush(conn, W + t)

    svc.rooms.add(common.TOPIC_SESSIONS, {"stream_id": "r", "t": 0.0, "event": "start", "speed": 1.0}, W)
    say(10.0, "em lên áo này cho mọi người coi nha")
    tick(11.0)
    assert not gate.asked, "waits until there are READ_S of speech"
    say(20.0, "ai comment số chín năm lần em cho cái ví")
    gate.reply = "```json\n" + json.dumps({"loi": [
        {"cau": 2, "nhom": "qua_tuong_tac", "trich": "comment số chín năm lần em cho cái ví"},
        {"cau": 1, "nhom": "nhu_thuoc", "trich": "câu này host không hề nói"}, {"cau": 9, "nhom": "gia", "trich": "áo"},
        {"cau": 1, "nhom": "khong_co", "trich": "áo này"}, {"cau": "x"}]}, ensure_ascii=False) + "\n```"
    said = tick(36.0)
    assert gate.asked == [("speech", "r", "1. em lên áo này cho mọi người coi nha\n2. ai comment số chín năm lần em cho cái ví")]
    a, = sent
    assert (a["evidence"]["group"], a["state"], a["evidence"]["by"]) == ("qua_tuong_tac", "nghi_ngo", "llm")
    assert "4 LLM findings dropped" in said, said
    sent.clear()
    say(22.0, "áo này em lên áo này cho mọi người coi nha ai comment số chín năm lần em cho cái ví", S, utt_id="s1")
    tick(38.0)
    assert [(x["alert_id"], x["evidence"]["utt_id"], x["state"]) for x in sent] == [(a["alert_id"], "s1", "nghi_ngo")], (
        "the full sentence gives its number; the dictionary does not cancel what the LLM found")
    sent.clear()

    gate.reply = json.dumps({"loi": [{"cau": 1, "nhom": "nhu_thuoc", "trich": "trị mụn"}]})
    say(60.0, "kem này trị mụn nha")
    svc.flush(conn, W + 60)
    assert [x["state"] for x in sent] == ["nghi_ngo"], "the dictionary does not wait for the LLM"
    tick(87.0)
    assert (sent[-1]["state"], sent[-1]["evidence"]["by"], sent[-1]["alert_id"]) == ("xac_nhan", "ca_hai", sent[0]["alert_id"])
    sent.clear()

    # seen on a real room (22/12): "go outside and fetch one" is not "buy outside TikTok", and only the LLM thought so
    gate.reply = json.dumps({"loi": [{"cau": 1, "nhom": "dieu_huong", "trich": "đi ra ngoài lấy cho anh"}]})
    say(200.0, "trứng đi ra ngoài lấy cho anh một con hàng")
    tick(231.0)
    assert [x["state"] for x in sent] == ["nghi_ngo"], "the LLM alone never confirms, even in a clear group"
    sent.clear()

    # slang: a guess until the LLM has read it; its "no" cancels the alert and the later sentence does not bring it back
    look = lambda: [(x["state"], x["severity"], x["evidence"]["level"], x["evidence"]["by"]) for x in sent]  # noqa: E731
    gate.reply = '{"loi": []}'
    say(1000.0, "mẫu này là dép lào quai ngang")
    svc.flush(conn, W + 1000)
    assert look() == [("nghi_ngo", 2, 2, "tu_dien")]
    tick(1027.0)
    say(1001.0, "mẫu này là dép lào quai ngang đi êm chân", S, utt_id="s9")
    tick(1028.0)
    assert {x[0] for x in look()[1:]} == {"huy"}, look()
    sent.clear()
    gate.reply = json.dumps({"loi": [{"cau": 1, "nhom": "dieu_huong", "muc": 2, "trich": "qua dép lào nhắn em"}]})
    say(1100.0, "cần tư vấn thì qua dép lào nhắn em")
    tick(1131.0)
    assert look()[-1] == ("xac_nhan", 2, 2, "ca_hai") and sent[-1]["evidence"]["match"] == "dép lào", look()
    sent.clear()
    gate.reply = json.dumps({"loi": [{"cau": 1, "nhom": "dieu_huong", "muc": 3, "trich": "chỗ có chữ z"}]})
    say(1500.0, "mấy chị qua chỗ có chữ z nha")
    tick(1531.0)
    assert look() == [("nghi_ngo", 1, 3, "llm")], look()
    sent.clear()

    # TikTok punished this shop for it: from now on it is level 1 at once, for this shop only
    conn.fined = [("r", "dieu_huong", "chỗ có chữ z"), ("other_shop", "gia", "nha")]
    svc.flush(conn, W + 1890)
    say(1900.0, "qua chỗ có chữ z tìm em nha")
    svc.flush(conn, W + 1900)
    assert look() == [("xac_nhan", 3, 1, "tu_dien")] and "đã bị phạt" in sent[0]["evidence"]["risk"], look()
    assert sm.shop_of("tt_a.b_20261201_0800_p2") == sm.shop_of("tt_a.b_20261202_0900") == "tt_a.b"
    sent.clear()
    tick(1931.0)
    sent.clear()

    gate.reply, n = RuntimeError("proxy down"), len(gate.asked)
    say(2400.0, "trị nám nha")
    said = tick(2431.0)
    assert "LLM failed" in said and [x["evidence"]["by"] for x in sent] == ["tu_dien"], (said, sent)
    say(2700.0, "chào cả nhà")
    svc.rooms.add(V, {"stream_id": "r", "t": 2900.0, "viewers": 5}, W + 2900)
    tick(2900.0)
    assert len(gate.asked) == n + 1 and not svc.rooms["r"].unread, "old speech is not sent"
    print("  [PASS] LLM reader: made-up quotes dropped, both readers = confirmed, a dead LLM changes nothing")


def test_frames() -> None:
    rng = np.random.default_rng(0)

    def noisy(base):
        return np.clip(base + rng.normal(0, 2, (fc.H, fc.W)), 0, 255).astype(np.uint8)

    scene = rng.integers(60, 200, (fc.H, fc.W)).astype(float)
    w, got = fc.Watch("r"), []
    for t in range(0, 60, 5):                 # a fixed camera with a host moving in a few cells
        frame = scene.copy()
        frame[100:240, 40 + t % 40:120] = rng.integers(0, 255)
        got += w.add(float(t), noisy(frame), None)
    assert got == [], "a still background is not a still picture"
    for t in range(60, 120, 5):
        got += w.add(float(t), noisy(scene), W + t)
    assert [(x["kind"], x["t"], x["ts_wall"]) for x in got] == [("hinh_tinh", 60.0, W + 90)], got
    got = w.add(120.0, noisy(255 - scene), None)
    assert [(x["state"], x["t_end"]) for x in got] == [("xong", 120.0)]
    got = []
    for t in range(200, 240, 5):              # gap: starts over
        got += w.add(float(t), noisy(rng.integers(0, 40, (fc.H, fc.W)).astype(float)), None)
    assert [x["kind"] for x in got] == ["thieu_sang"] and got[0]["evidence"]["brightness"] < fc.DARK
    assert [x["state"] for x in w.close(240.0)] == ["xong"]
    print("  [PASS] frames: still picture, moving host, dark room, gaps")


def test_hls() -> None:
    import frames
    try:
        ffmpeg = frames.find_ffmpeg()
    except Exception:  # noqa: BLE001
        print("  [SKIP] no ffmpeg: segment reading not run")
        return
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "r"
        d.mkdir()
        svc = fc.Service(hls_dir=Path(tmp))
        svc.rooms.add(common.TOPIC_SESSIONS, {"stream_id": "r", "t": 0.0, "event": "start", "speed": 1.0}, W)
        r = svc.rooms["r"]
        assert svc.look(r, W + 1) == [] and not r.watch.frames, "no HLS copy: replayed room"
        subprocess.run([ffmpeg, "-loglevel", "error", "-f", "lavfi", "-i", "color=gray:size=360x640:rate=5:duration=1",
                        "-c:v", "mpeg2video", str(d / "seg_00000.ts")], check=True)
        (d / "index.m3u8").write_text("#EXTM3U\n#EXTINF:1,\nseg_00000.ts\n", encoding="utf-8")
        svc.look(r, W + 2)
        assert len(r.watch.frames) == 1 and abs(r.watch.frames[0][1].mean() - 126) < 6, r.watch.frames
        svc.look(r, W + 7)
        assert len(r.watch.frames) == 1, "same segment is not read twice"
        (d / "seg_00001.ts").write_bytes(b"broken")
        (d / "index.m3u8").write_text("#EXTM3U\nseg_00000.ts\nseg_00001.ts\n", encoding="utf-8")
        assert svc.look(r, W + 12) == [] and r.segment == "seg_00000.ts", "a broken segment is skipped, tried again"
    print("  [PASS] HLS: newest segment, once each, broken ones skipped")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("Testing v2 services...")
    for fn in (test_clock, test_intent, test_questions, test_restart, test_write, test_coach_silence, test_coach_price,
               test_coach_viewers, test_coach_limit, test_banned_words, test_speech, test_speech_llm, test_frames,
               test_hls):
        fn()
    print("ALL V2 SERVICE TESTS PASSED")
