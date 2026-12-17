"""Test nhỏ cho model/stack.py (không cần dữ liệu thật, không cần LightGBM).

    python model/test_stack.py
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stack  # noqa: E402


def test_seg_info() -> None:
    utts = [{"utt_id": f"s{i}", "start": 10.0 * i, "end": 10.0 * i + 8} for i in range(7)]
    labels = [None, 1, 1, 2, 1, 1, None]  # món 1 hai đoạn, món 2 một đoạn
    sg = stack.seg_info(utts, labels)
    assert sg["s1"] == (1, 10.0, 28.0, 1, 18.0 + 18.0), sg["s1"]
    assert sg["s4"][3] == 2 and sg["s4"][1] == 40.0, sg["s4"]  # đoạn thứ hai của món 1
    assert sg["s3"] == (2, 30.0, 38.0, 1, 8.0), sg["s3"]
    assert sg["s0"][0] is None and sg["s6"][0] is None


def test_unit_features() -> None:
    rs = [{"id": f"x/s{i}", "utt_id": f"s{i}", "start": 10.0 * i, "end": 10.0 * i + 5,
           "text": "giá 199k chốt nha" if i == 1 else "chị ơi hỏi gì ạ?"} for i in range(4)]
    probs = {r["id"]: [0.6, 0.3, 0.1] for r in rs}
    comments = [(4.0, "còn size M không?"), (12.0, "ok")]
    pins = [0.0, 25.0]
    sg = stack.seg_info(rs, [1, 1, None, 2])
    fs = stack.unit_features(rs, probs, comments, pins, sg)
    keys = [k for k in fs[0] if k != "id"]
    assert len(keys) == 47 and all(k[0] in stack.SETS for k in keys), keys
    assert math.isnan(fs[0]["B_p0_-1"]) and fs[1]["B_p0_-1"] == 0.6 and math.isnan(fs[0]["B_mean0"])
    assert fs[1]["C_num"] == 1 and fs[1]["C_price"] >= 1 and fs[1]["C_cta"] >= 1 and fs[0]["C_q"] == 1
    assert fs[1]["D_c30"] == 1 and fs[1]["D_in"] == 1 and fs[1]["D_q30"] == 1  # comment 4s trước, 12s trong câu
    assert fs[3]["E_since"] == 5.0 and fs[3]["E_n120"] == 2
    assert fs[0]["F_in"] == 1 and fs[2]["F_in"] == 0 and fs[3]["F_nth"] == 1
    model = HERE / "stack_g3.json"
    if model.exists():  # bộ đặc trưng của model đã lưu phải là tên có trong unit_features
        meta = json.loads(model.read_text(encoding="utf-8"))
        assert set(meta["features"]) <= set(keys), set(meta["features"]) - set(keys)


def test_sign_p() -> None:
    assert abs(stack.sign_p(10, 2) - 0.0386) < 1e-3 and stack.sign_p(0, 0) == 1.0


if __name__ == "__main__":
    test_seg_info()
    test_unit_features()
    test_sign_p()
    print("OK")
