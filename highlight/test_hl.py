"""
Kiểm phần không cần dữ liệu thật của highlight/chon_hl.py trên một phiên giả.

    python highlight/test_hl.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chon_hl as h  # noqa: E402


def one_hot(ph):
    return [1.0 if p == ph else 0.0 for p in h.PHASES]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    # 20 câu, mỗi câu 10 giây: 0–4 INTRO, 5–9 FILLER, 10–14 DEMO, 15 PRICE_DEAL, 16–19 CTA
    phases = ["INTRO"] * 5 + ["FILLER"] * 5 + ["DEMO"] * 5 + ["PRICE_DEAL"] + ["CTA"] * 4
    utts = [{"utt_id": f"s{i:04d}", "start": 10.0 * i, "end": 10.0 * i + 9.5, "phase": p} for i, p in enumerate(phases)]
    probs = [one_hot(p) for p in phases]
    assert h.runs_of(["p1", "p1", None, "p1", "p2"], "p1") == [(0, 1), (3, 3)]
    cands = list(h.candidates(utts, [(0, 19)]))
    assert all(30 <= utts[b]["end"] - utts[a]["start"] <= 90 for a, b, _, _ in cands)
    assert list(h.candidates(utts, [(3, 4)])) == [(3, 4, (3, 4), True)]  # đoạn < 30 giây: cả đoạn
    w = {**{k: 0.0 for k in h.FEATS}, "demo": 1.0, "price": 20.0}
    best = h.pick(utts, probs, [], [(0, 19)], w)
    assert best["a"] <= 10 and best["b"] >= 15, best  # gồm cả đoạn demo lẫn câu báo giá
    assert not h.weak(best["f"])
    flat = h.pick(utts, [one_hot("CTA")] * 20, [], [(0, 19)], h.DEFAULT_W)
    assert h.weak(flat["f"])
    r = h.reason(utts, probs, [100.0], {u["utt_id"]: "thoa thử nè" for u in utts}, best["a"], best["b"], False)
    assert "có thử/demo" in r and "báo giá" in r, r
    assert h.first60(utts, [(0, 19)]) == (0, 5)
    # giá, công dụng từ thẻ món
    assert h.vnd(199000) == "199k" and h.vnd(1290000) == "1,29tr" and h.vnd(1500) == "1,5k" and h.vnd(None) == ""
    assert h.parse_time("[01:05]") == 65 and h.parse_time("1:00:10") == 3610 and h.parse_time("") is None
    ci = {"sale_price": 329000, "list_price": 599000, "price_time": "02:30", "claims": ["mờ thâm", "sáng da", "x"]}
    r = h.reason(utts, probs, [], {}, 0, 19, False, ci)
    assert "giá 329k (gốc 599k), báo lúc 02:30 trong clip" in r and "công dụng chính: mờ thâm; sáng da" in r, r
    r = h.reason(utts, probs, [], {}, 0, 5, False, ci)
    assert "(báo lúc 02:30, ngoài clip)" in r, r
    assert "giá chưa rõ: khoảng 300k" in h.reason(utts, probs, [], {}, 0, 5, False, {"price_hint": "khoảng 300k"})
    print("OK")


if __name__ == "__main__":
    main()
