"""
Kiểm llm/claim_source.py không cần dữ liệu: đổi số bằng chữ, chuẩn hoá chữ, tìm câu nguồn cho claim.

    python llm/test_claim_source.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import claim_source as cs  # noqa: E402


def test_numbers() -> None:
    cases = {"một trăm bốn mươi": 140, "hai mươi nghìn": 20000, "một trăm chín chín": 199, "ba triệu rưỡi": 3500000,
             "hai bảy nghìn": 27000, "năm mươi hai": 52, "bảy mươi": 70, "một trăm tám mươi": 180, "một trăm hai": 120,
             "một trăm lẻ năm": 105, "bốn": 4, "hai mươi lăm": 25, "mười lăm": 15, "ba trăm sáu mươi": 360,
             "hai triệu bảy": 2700000, "một trăm năm mươi nghìn": 150000, "hai trăm rưỡi": 250, "mười": 10,
             "hai trăm chín mươi chín nghìn": 299000, "một triệu hai trăm nghìn": 1200000, "ba mươi mốt": 31,
             "hai mươi tư": 24, "hai chục": 20}
    bad = {t: (cs._num_value(t.split()), v) for t, v in cases.items() if cs._num_value(t.split()) != v}
    assert not bad, bad


def test_normalize() -> None:
    n = cs.normalize
    assert n("nó có bốn cổng, ba cổng tay si") == "nó có 4 cổng 3 cổng typec"
    assert n("4 cổng sạc (3 cổng Type-C, 1 cổng USB-A)") == "4 cổng sạc 3 cổng typec 1 cổng usb a"
    assert n("hỗ trợ một trăm bốn mươi oát") == n("hỗ trợ 140W") == "hỗ trợ 140 w"
    assert n("dung lượng 20.000mAh") == n("dung lượng hai mươi nghìn mi li ampe") == "dung lượng 20000 mah"
    assert n("bảo hành hai năm") == n("bảo hành 2 năm") == "bảo hành 2 năm"
    assert n("giá lẻ một trăm") == "giá lẻ 100"
    assert n("1.290.000đ") == "1290000 đ"
    assert n("có cả đèn u vê") == "có cả đèn uv"
    assert n("mười lăm, hai chục phút") == "15 20 phút"


def test_sources() -> None:
    lines = ["[00:05] chào cả nhà nha", "[00:10] cái sạc này có bốn cổng, ba cổng tay si",
             "[00:15] một cổng usb nha mọi người", "[00:20] công suất một trăm bốn mươi oát",
             "[00:30] chốt đơn đi cả nhà ơi"]
    out = cs.claim_sources(lines, ["4 cổng sạc (3 cổng Type-C, 1 cổng USB-A)", "công suất 140W",
                                   "chống nước chuẩn IP68"])
    assert [o["ok"] for o in out] == [True, True, False], out
    assert out[0]["time"] == "00:10" and "tay si" in out[0]["text"], out[0]
    assert out[1]["time"] == "00:20", out[1]
    assert out[2]["text"] == "" and out[2]["score"] < cs.THR
    assert cs.claim_sources([], ["làm sạch"])[0]["ok"] is False
    assert cs.claim_sources(lines, [""])[0]["ok"] is False


def test_auc() -> None:
    assert cs.auc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert cs.auc([0.5], [0.5]) == 0.5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
