"""
Kiểm tra phần không cần GPU của asr/resegment.py: cắt câu từ chuỗi từ + dấu câu, chuyển nhãn theo thời gian.

    python asr/test_resegment.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import resegment as rs  # noqa: E402


def words(spec):
    """spec: list (từ, start, end)."""
    return [{"w": w, "start": a, "end": b} for w, a, b in spec]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    # 2 ý trong một dòng VAD cũ (0–8s): báo giá rồi trả lời comment; dấu chấm sau "nha"
    ws = words([("giá", 0, 0.5), ("129k", 0.5, 1.2), ("thôi", 1.2, 1.6), ("nha", 1.6, 2.0),
                ("bạn", 2.1, 2.4), ("lan", 2.4, 2.8), ("hỏi", 2.8, 3.1), ("da", 3.1, 3.4), ("dầu", 3.4, 3.8),
                ("được", 3.8, 4.2), ("không", 4.2, 8.0),
                ("ừ", 8.2, 8.5),                      # mảnh ngắn, nhập vào câu trước
                ("rồi", 10.0, 10.4), ("qua", 10.4, 10.8), ("em", 10.8, 11.1), ("son", 11.1, 12.0)])  # sau lặng 1,5s
    marks = [""] * len(ws)
    marks[3] = "."   # "nha."
    marks[10] = "?"  # "không?"
    sents = rs.make_sentences(ws, marks)
    assert [s["text"] for s in sents] == ["giá 129k thôi nha.", "bạn lan hỏi da dầu được không? ừ", "rồi qua em son"], sents
    assert sents[0]["start"] == 0 and sents[1]["end"] == 8.5

    # PhoWhisper thêm "." cuối mỗi đoạn VAD: bỏ, chỉ giữ dấu model đoán (không ra "nha.." / "không.?")
    ws2 = words([("nha.", 0, 2.0), ("không.", 2.1, 4.0), ("ừ.", 4.1, 6.0)])
    assert [s["text"] for s in rs.make_sentences(ws2, [".", "?", ""])] == ["nha.", "không?", "ừ"]

    # câu quá dài, không dấu phẩy: cắt ở chỗ lặng dài nhất (sau w4)
    nocomma = words([(f"w{i}", i * 2.0 + (0.4 if i > 4 else 0), i * 2.0 + 1.9 + (0.4 if i > 4 else 0))
                     for i in range(15)])
    parts = rs.make_sentences(nocomma, [""] * 15)
    assert [p["text"].split()[-1] for p in parts] == ["w4", "w14"], parts

    # câu quá dài không có dấu kết: cắt ở dấu phẩy gần giữa
    long = words([(f"w{i}", i * 2.0, i * 2.0 + 1.9) for i in range(15)])  # 0–29,9s, lặng 0,1s
    m = [""] * 15
    m[3], m[7] = ",", ","
    parts = rs.make_sentences(long, m)
    assert len(parts) == 2 and parts[0]["text"].endswith("w7,"), parts
    # không dấu phẩy, các chỗ lặng dài ngang nhau: cắt gần giữa, không lột từng từ ở đầu câu
    parts = rs.make_sentences(long, [""] * 15)
    assert [p["text"].split()[-1] for p in parts] == ["w7", "w14"], parts

    # chép lời: lô lỗi (hết bộ nhớ GPU) → làm từng đoạn; đoạn lỗi mốc giờ → chữ không mốc giờ; lỗi hẳn → bỏ đoạn
    def fake_asr(x, return_timestamps=None, batch_size=None, generate_kwargs=None):
        if isinstance(x, list):
            if len(x) > 1:
                raise RuntimeError("CUDA out of memory")
            if x[0] in ("mất mốc giờ", "hỏng hẳn"):
                raise RuntimeError("CUDA out of memory")
            return [{"text": x[0], "chunks": [{"text": x[0], "timestamp": (0.0, 1.0)}]}]
        if x == "hỏng hẳn":
            raise RuntimeError("CUDA out of memory")
        return {"text": x}

    errors, freed = [], []
    res = rs.recognize(fake_asr, ["một", "mất mốc giờ", "hỏng hẳn"], {}, errors, lambda: freed.append(1))
    assert [r.get("text") for r in res] == ["một", "mất mốc giờ", ""], res
    assert "chunks" in res[0] and "chunks" not in res[1] and res[2].get("failed"), res
    assert len(errors) == 4 and len(freed) == 4, (errors, freed)  # lô, đoạn 2, đoạn 3 có mốc giờ, đoạn 3 không mốc
    assert rs.recognize(fake_asr, ["một"], {}, [], lambda: None)[0]["chunks"]
    # hết bộ nhớ thì lô sau nhỏ đi một nửa; lỗi khác thì giữ nguyên
    assert rs.smaller_batch(4, errors) == 2 and rs.smaller_batch(1, errors) == 1
    assert rs.smaller_batch(4, ["ValueError: x"]) == 4 and rs.smaller_batch(4, []) == 4

    # đoạn bịa: 0,5 giây ra 20 từ thì bỏ cả đoạn; lời nói thật (4 từ/giây) và đoạn ngắn ít từ thì giữ
    real = words([("giá", 0, 0.25), ("chỉ", 0.25, 0.5), ("hai", 0.5, 0.75), ("trăm", 0.75, 1.0)])
    fake = words([(f"x{i}", 5.1, 5.1) for i in range(20)])
    short = words([("ờ", 7.0, 7.1), ("dạ", 7.1, 7.2), ("ừ", 7.2, 7.3)])
    keep, bad = rs.drop_invented(real + fake + short, [[0, 1.0], [5.0, 5.5], [7.0, 7.3]])
    assert keep == [True] * 4 + [False] * 20 + [True] * 3 and len(bad) == 1 and bad[0]["start"] == 5.0, bad

    assert [w["w"] for w in rs.spread("a bb ccc", 0, 6)] == ["a", "bb", "ccc"]
    assert rs.spread("a bb ccc", 0, 6)[1] == {"w": "bb", "start": 1.0, "end": 3.0}

    # chuyển nhãn: dòng cũ u1 (0–8,5s) gộp 2 ý, nhãn PRICE_DEAL; u2 (10–12s) INTRO món p02
    doc = {"window": [0, 12], "utterances": [
        {"utt_id": "u1", "start": 0, "end": 8.5, "phase": "PRICE_DEAL", "product_id": "p01"},
        {"utt_id": "u2", "start": 10, "end": 12, "phase": "INTRO", "product_id": "p02"}]}
    res = rs.transfer(sents, doc)
    # u1 bị tách thành 2 câu: mảnh cuối giáp u2 khác nhãn thì xem lại (câu 2 thật ra là QA), mảnh đầu giữ;
    # u2 nguyên vẹn thì giữ
    assert [r["status"] for r in res] == ["giữ", "xem lại", "giữ"], [r["status"] for r in res]
    assert res[1]["guess"]["phase"] == "PRICE_DEAL"
    # dòng bị tách nằm giữa 2 dòng cùng nhãn: giữ cả 2 mảnh
    same = {"window": [0, 12], "utterances": [{**u, "phase": "INTRO", "product_id": "p01"}
                                              for u in doc["utterances"]]}
    assert [r["status"] for r in rs.transfer(sents, same)] == ["giữ", "giữ", "giữ"]
    straddle = [{"utt_id": "s9", "start": 7.0, "end": 11.0, "text": "x"}]  # vắt qua 2 dòng khác nhãn
    assert rs.transfer(straddle, doc)[0]["status"] == "gán lại"
    print("OK: cắt câu và chuyển nhãn chạy đúng")


if __name__ == "__main__":
    main()
