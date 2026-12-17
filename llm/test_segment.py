"""Test phần không gọi API của lượt soát tách (segment.py resplit). Chạy: .venv/Scripts/python llm/test_segment.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import segment as s  # noqa: E402


def utts(n, step=20.0):
    return [{"utt_id": f"s{i:04d}", "start": i * step, "end": i * step + step - 1} for i in range(n)]


def test_long_runs():
    u = utts(20)
    lab = [None] * 2 + [1] * 10 + [2] * 3 + [None] * 5
    assert s.long_runs(lab, u, 180) == [(2, 11)]  # 10 câu × 20s ≈ 199s
    assert s.long_runs(lab, u, 30) == [(2, 11), (12, 14)]  # đoạn None không tính
    assert s.long_runs([None] * 20, u, 10) == []


def test_parse_split():
    u = {"utts": utts(6)}
    content = "```json\n" + json.dumps({"new_products": [{"id": 3, "name": "combo đầy đủ", "code": "28"}],
                                        "labels": {"s0001": 1, "s0002": 3, "s0003": 0, "s0004": "x"}}) + "\n```"
    labels, new = s.parse_split(content, 1, 5, u, 1)
    assert new == {3: "combo đầy đủ (mã 28)"}
    # s0003 ngoài lề → None; s0004 số lạ và s0005 bị bỏ sót → giữ món 1
    assert labels == {1: 1, 2: 3, 3: None, 4: 1, 5: 1}
    assert s.parse_split("không phải json", 1, 5, u, 1) is None


if __name__ == "__main__":
    test_long_runs()
    test_parse_split()
    print("OK")
