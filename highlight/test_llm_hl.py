"""Test phần không gọi API của highlight/llm_hl.py: đọc JSON trả về, sửa độ dài clip, lùi về công thức.

    python highlight/test_llm_hl.py      # dòng cuối phải là OK
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_hl as L  # noqa: E402


def unit(n: int = 40, step: float = 5.0) -> dict:
    return {"utts": [{"utt_id": f"s{i:04d}", "start": i * step, "end": i * step + step - 0.5} for i in range(n)]}


def test_parse() -> None:
    assert L.parse('```json\n{"reason": "a"}\n```') == {"reason": "a"}
    assert "raw" in L.parse("không có json")


def test_fit() -> None:
    u = unit()
    segs = [(0, 19), (25, 39)]
    a, b = L.fit_clip(u, segs, 2, 3)                      # 10 giây → nới tới ≥ 30 giây
    assert 30 <= u["utts"][b]["end"] - u["utts"][a]["start"] <= 90 and b <= 19
    a, b = L.fit_clip(u, segs, 0, 19)                     # 99,5 giây → cắt cuối về ≤ 90
    assert u["utts"][b]["end"] - u["utts"][a]["start"] <= 90 and a == 0
    a, b = L.fit_clip(u, [(10, 12)], 10, 12)              # cả đoạn món < 30 giây → lấy cả đoạn
    assert (a, b) == (10, 12)
    a, b = L.fit_clip(u, segs, 18, 30)                    # vắt qua hai đoạn → cắt trong đoạn đầu, nới về trước
    assert b <= 19 and u["utts"][b]["end"] - u["utts"][a]["start"] >= 30


def test_apply_pick() -> None:
    u = unit()
    segs = [(0, 19), (25, 39)]
    assert L.apply_pick(u, segs, {"start_id": "s0099", "end_id": "s0100"}, (1, 8)) == (1, 8, True)
    assert L.apply_pick(u, segs, {"start_id": "s0022", "end_id": "s0024"}, (1, 8)) == (1, 8, True)  # ngoài món
    a, b, fb = L.apply_pick(u, segs, {"start_id": "s0030", "end_id": "s0026"}, (1, 8))           # ngược thứ tự
    assert not fb and 25 <= a <= b <= 39


if __name__ == "__main__":
    test_parse()
    test_fit()
    test_apply_pick()
    print("OK")
