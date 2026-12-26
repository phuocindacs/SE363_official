"""Tests for clip_j5 (25/12): the same question and answer as clip_j4, scored as one number out of 100. Off by default.

Uses the made-up room of test_clip_j4: 0 API calls, no Postgres.

    python stream/test_clip_j5.py      # last line must be OK
"""
from __future__ import annotations

import test_clip_j4 as t4
from test_clip_j4 import ANSWER, cc, chon_hl, common, report_html, room, run_j3

CLIP = {"a": 0, "b": 8, "name": "Kem dưỡng mã 1"}


def score(**change) -> dict:
    u = room()
    u["khac"] = cc.off_topic_ids(t4.UTTS, t4.PROBS)
    cc.PROMPT_VERSION = "clip_j5"
    try:
        return cc.derive({**ANSWER, **change}, u, CLIP)
    finally:
        cc.PROMPT_VERSION = "clip_j2"


def test_points() -> None:
    chon_hl.use_groups("3")
    assert cc.JUDGES["clip_j5"] is cc.JUDGE4  # not a single word of the question changes
    p = score()["points"]  # 2 benefits, name in the first sentence, whole, 4.8 s off topic
    assert [m["diem"] for m in p["muc"]] == [20, 20, 20, 10] and p["tong"] == 70 and p["gia"] and p["thieu"] == ""
    assert [m["vi"] for m in p["muc"]] == ["2 công dụng", "nói tên ngay đầu clip", "mở và kết trọn ý", "5 giây ngoài lề"]
    assert sum(m["toi_da"] for m in p["muc"]) == 100
    p = score(thu="s0003", cong_dung=[{"cau": f"s000{i}"} for i in range(1, 8)])["points"]
    assert p["ly_do"] == 40 and p["muc"][0]["vi"] == "7 công dụng, có thử món"  # capped


def test_levels() -> None:
    lv = lambda **k: (lambda s: (chon_hl.clip_status(cc.levels(s)), s["points"]))(score(**k))  # noqa: E731
    assert lv()[0] == "dat"
    st, p = lv(cong_dung=["s0002"], lac_de=[])
    assert st == "tam" and p["tong"] == 70 and "2 lý do" in p["thieu"]  # enough points, only one reason to buy
    st, p = lv(ket_tron=False, mo_tron=False)
    assert st == "tam" and p["tong"] == 50 and p["thieu"] == "cần thêm 10 điểm"
    st, p = lv(ten="", ma="")
    assert st == "khong" and "món gì" in p["thieu"]
    old = {"c1": 2, "c2": 2, "c3": 2, "c4": 2, "c5": 0}
    assert cc.levels(old)["intro"] == "dat" and "points" not in cc.levels(old)  # the 0-2 rubric is untouched


def test_order() -> None:
    clip = lambda rank, seg, pts, st: {"rank": rank, "seg": seg, "lv": {"intro": st, "deal": "", "points": pts}}  # noqa: E731
    got = chon_hl.shop_clips([clip(1, 0, 55, "tam"), clip(2, 0, 20, "khong"), clip(3, 1, 90, "dat"), clip(4, 1, 55, "tam"),
                              {"rank": 5, "seg": 0, "lv": {}}])
    assert [c["rank"] for c in got] == [3, 1, 4]  # by score over the whole product, ties by the formula
    got = chon_hl.shop_clips([clip(1, 0, 68, "tam"), clip(2, 1, 61, "dat"), clip(3, 2, 72, "dat"), clip(4, 3, 66, "tam")])
    assert [c["rank"] for c in got] == [3, 2, 1, 4]  # CeraVe 26/12: a Đạt clip never ranks below a Tạm one
    assert [c["rank"] for c in chon_hl.shop_clips([clip(1, 0, 10, "khong"), clip(2, 0, 25, "khong")])] == [2]
    old = [{"rank": 1, "seg": 1, "lv": {"intro": "dat"}}, {"rank": 2, "seg": 0, "lv": {"intro": "tam"}}]
    assert [c["rank"] for c in chon_hl.shop_clips(old)] == [2, 1]  # other versions: still by segment


def test_note_ids() -> None:
    utts = [{"utt_id": "s0131", "start": 750.2}, {"utt_id": "s0132", "start": 777.9}]
    assert cc.plain_ids("cắt dở ở câu s0132, sau s0131-s0132", utts) == "cắt dở ở câu 12:57, sau 12:30-12:57"
    assert cc.plain_ids("mã s9999 lạ", utts) == "mã s9999 lạ"


def test_silence() -> None:
    """CeraVe 26/12: 13 s of small talk, 19 s of silence, then the product."""
    at = [(331, 333), (334, 344), (363, 365), (366, 371), (371, 390), (390, 417), (430, 432)]
    u = {"utts": [{"utt_id": f"s{i:04d}", "start": float(s), "end": float(e)} for i, (s, e) in enumerate(at, 52)]}
    ans = {"ten": "s0055", "ma": "s0055", "cong_dung": ["s0056", "s0057"], "thu": "", "lac_de": ["s0052", "s0054"],
           "mo_tron": True, "ket_tron": True, "gia": "", "uu_dai": "", "canh_thu": []}

    def cut(**change) -> tuple:
        sc = cc.derive_j2({**ans, **change}, u, {"a": 0, "b": 6})
        a, b, new = cc.trim_silence({**sc, "points": cc.points(sc)}, u, 0, 6)
        return a, b, sc, new
    a, b, old, new = cut()
    assert (a, b) == (3, 5)  # starts at the product, past the thank-you; the lone sentence after 13 s of silence goes too
    assert old["evidence"]["ten_s"] == 35 and new["evidence"]["ten_s"] == 0 and new["evidence"]["lac_de"] == []
    assert new["points"]["tong"] == 80 and cc.points(old)["tong"] == 62
    assert cut(canh_thu=["s0053"])[:2] == (0, 5)  # silent while trying the product on: kept
    assert cut(ma="s0052", gia="s0058")[:2] == (0, 6)
    clip = lambda a, b, cut_: {"a": a, "b": b, "trimmed": cut_}  # noqa: E731
    two = lambda *c: [(x["a"], x["b"]) for x in chon_hl.drop_repeats(list(c), u["utts"])]  # noqa: E731
    assert two(clip(3, 5, True), clip(4, 5, False)) == [(3, 5)]  # nearly the same clip once the silence is gone
    assert two(clip(3, 5, False), clip(4, 5, False)) == [(3, 5), (4, 5)]  # nothing was cut: left alone
    assert two(clip(3, 3, True), clip(3, 6, False)) == [(3, 3)]  # same first second, so the same clip id
    for x in u["utts"]:  # what is left would be shorter than 15 s
        x["start"], x["end"] = (x["start"], x["end"]) if x["start"] < 366 else (366.0, 370.0)
    assert cut()[:2] == (0, 6)


def test_j3() -> None:
    (j4, txt4), (j5, txt5) = run_j3("clip_j4"), run_j3("clip_j5")
    assert txt4 == txt5  # same calls, same text
    a, b = j4["clip_meta"][0], j5["clip_meta"][0]
    assert "points" not in a["scores"] and b["scores"]["points"]["muc"] and b["deal"] == ""
    tong = [c["scores"]["points"]["tong"] for c in j5["clip_meta"]]
    assert tong == sorted(tong, reverse=True)
    cc.PROMPT_VERSION = "clip_j2"


def test_report() -> None:
    clip = {"product": "m01", "version": 1, "seg_no": 1, "rank": 1, "status": "dat", "start": 0.0, "end": 45.0, "why": "",
            "flags": [], "file": "", "export_error": "", "shop_choice": "", "viewers_avg": None, "try_on": False}
    prod = {"product": "m01", "name": "Kem", "seg_name": "", "brand": "", "category": "", "sale_price": None,
            "list_price": None, "sale_quote": "", "sale_quote_ok": None, "sale_quote_t": None, "price_hint": "",
            "claims": [], "claim_sources": [], "runs": [[0.0, 45.0]], "sold_s": 45.0, "first_t": 0.0,
            "viewers_avg": None, "prices": None}
    for pts in (score()["points"], None):  # None: another version
        page = report_html.render({"sid": t4.SID, "session": {"channel": "shop", "source": "replay"}, "sentences": [],
                                   "products": [{**prod, "clips": [{**clip, "points": pts}]}], "comments": [],
                                   "viewers": [], "llm": []}, lambda _f: "", thumbs=False)
        assert ("hạng 1 · 70/100 điểm" in page and "Lý do để mua 20/40 (2 công dụng)" in page) == bool(pts)


def test_steady() -> None:
    """Only clip_j5 on Gemini sends temperature 0; every other call keeps the body it was measured with."""
    def body(version: str, model: str) -> dict:
        cc.PROMPT_VERSION = version
        try:
            return cc.providers.make_body(cc.steady(cc.llm_hl.llm_args("kaggle", model)), [])
        finally:
            cc.PROMPT_VERSION = "clip_j2"
    assert body("clip_j5", cc.MODEL)["temperature"] == 0
    for version, model in (("clip_j2", cc.MODEL), ("clip_j4", cc.MODEL), ("clip_j5", "anthropic/claude-sonnet-5@default")):
        assert "temperature" not in body(version, model), (version, model)


def test_default() -> None:
    assert cc.PROMPT_VERSION == "clip_j2"
    assert common.DEFAULT_REGISTRY["prompt", "clip_judge"]["params"]["prompt"] == "clip_j2"


if __name__ == "__main__":
    for t in (test_points, test_levels, test_order, test_note_ids, test_silence, test_j3, test_report, test_steady, test_default):
        t()
        print(f"  [PASS] {t.__name__}")
    print("OK")
