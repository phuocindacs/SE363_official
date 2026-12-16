"""
Kiểm phần không cần khoá API của llm/card.py: đọc câu trả lời, đổi giá, chấm, và gọi API qua một máy chủ giả chạy
trên máy (lần đầu trả nội dung rỗng như chế độ json của DeepSeek, lần sau trả json).

    python llm/test_card.py
"""

import http.server
import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import card  # noqa: E402


def test_parse() -> None:
    assert card.to_int_price("199k") == 199000 and card.to_int_price("1.290.000đ") == 1290000
    assert card.to_int_price(279000) == 279000 and card.to_int_price("1tr29") == 1290000
    assert card.to_int_price(None) is None and card.to_int_price("") is None and card.to_int_price(0) is None
    c = card.parse_card('```json\n{"name": "son", "brand": "", "category": "lạ", "sale_price": "99k", '
                        '"claims": "mềm môi; lâu trôi"}\n```')
    assert c["sale_price"] == 99000 and c["category"] == "khac" and c["claims"] == ["mềm môi", "lâu trôi"], c
    assert "raw" in card.parse_card("không có json")
    assert card.channel_of("tt_cocoon.vietnam_20261025_0636") == "cocoon.vietnam"
    assert card.channel_of("tt_anker.vietnam.official_20261027_1002_p2") == "anker.vietnam.official"
    lines = ["[00:01] chào cả nhà", "[00:09] hôm nay giá chỉ còn", "[00:12] một trăm chín chín k thôi nha"]
    assert card.quote_line(lines, "giá chỉ còn một trăm chín chín k") == 1  # câu trích nối 2 câu: câu đầu
    assert card.quote_line(lines, "[00:12] một trăm chín chín k thôi") == 2
    assert card.quote_line(lines, "giảm còn tám mươi chín nghìn") is None and card.quote_line(lines, "") is None
    assert card.quote_grounded(lines, "một trăm chín chín k") and not card.quote_grounded(lines, "abc xyz")


def test_score() -> None:
    assert card.token_f1("nước tẩy trang bí đao combo 2 chai (mã 1)", "nước tẩy trang bí đao combo 2 chai") == 1.0
    assert card.match_claims(["làm sạch makeup", "dưỡng ẩm"], ["làm sạch makeup bụi bẩn", "giảm mụn"]) == 1
    gold = {"name": "áo gió hai lớp", "brand": "YODY", "category": "thoi_trang", "list_price": 599000,
            "sale_price": 399000, "claims": ["cản gió", "trượt nước"]}
    items = [{"key": "a__p01", "side": "test", "shop": "yody", "gold": gold},
             {"key": "a__p02", "side": "test", "shop": "yody", "gold": {**gold, "sale_price": None, "brand": ""}}]
    cards = {"a__p01": {"name": "áo gió 2 lớp", "brand": "Yody", "category": "thoi_trang", "list_price": 599000,
                        "sale_price": 399000, "claims": ["cản gió tốt"]},
             "a__p02": {"name": "áo gió hai lớp", "brand": "", "category": "thoi_trang", "list_price": None,
                        "sale_price": 300000, "claims": []}}
    c, rows = card.score(items, cards)
    assert c["n"] == 2 and c["brand_ok"] == 2 and c["sale_price_hit"] == 1 and c["sale_price_invented"] == 1, c
    assert c["claim_tp"] == 1 and c["claim_gold"] == 4 and len(rows) == 2


def test_call_api() -> None:
    calls = []

    class Fake(http.server.BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, self.headers["Authorization"], body["response_format"]))
            content = "   " if len(calls) == 1 else '{"name": "son", "sale_price": 99000}'
            out = json.dumps({"model": "gia", "choices": [{"message": {"content": content}}],
                              "usage": {"prompt_tokens": 10, "completion_tokens": 5}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    card.time.sleep = lambda s: None  # bỏ chờ khi thử lại
    data = card.call_api(f"http://127.0.0.1:{server.server_port}", "khoa-gia",
                         {"model": "x", "response_format": {"type": "json_object"}, "messages": []})
    server.shutdown()
    assert len(calls) == 2 and calls[0][0] == "/chat/completions" and calls[0][1] == "Bearer khoa-gia", calls
    assert card.parse_card(data["choices"][0]["message"]["content"])["sale_price"] == 99000


def test_providers() -> None:
    import argparse
    import providers
    ap = argparse.ArgumentParser()
    providers.add_args(ap)
    args = ap.parse_args(["--provider", "uit-qwen"])
    providers.resolve(args)
    assert args.model == "qwen3.8-27b" and args.base_url == "https://llm.uit.edu.vn/qwen/v1"
    body = providers.make_body(args, [])
    assert body["chat_template_kwargs"] == {"enable_thinking": True} and "response_format" not in body, body
    assert providers.no_thinking(args, body)["chat_template_kwargs"] == {"enable_thinking": False}
    args = ap.parse_args([])
    providers.resolve(args)
    assert "chat_template_kwargs" not in providers.make_body(args, []) and args.model == "deepseek-flash"
    # Qwen3 không tách suy nghĩ: chỉ có thẻ đóng </think>
    m = providers.split_think({"content": "để xem... {nháp}\n</think>\n\n{\"gia\": 199000}"})
    assert m["content"] == '{"gia": 199000}' and "nháp" in m["reasoning_content"], m
    m = providers.split_think({"content": '{"a": 1}', "reasoning": "nghĩ"})
    assert m["reasoning_content"] == "nghĩ" and "reasoning" not in m
    assert providers.fit_context({"messages": [{"content": "x" * 20000}], "max_tokens": 32768}, 32768)[
        "max_tokens"] < 32768 - 10000

    calls = []

    class Fake(http.server.BaseHTTPRequestHandler):  # lần đầu báo vượt ngữ cảnh như vLLM, lần sau trả lời
        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(body["max_tokens"])
            if len(calls) == 1:
                out, code = json.dumps({"error": {"message": "This model's maximum context length is 32768 tokens. "
                                        "However, you requested 40000 tokens (9000 in the messages, 31000 in the "
                                        "completion)."}}).encode(), 400
            else:
                out, code = json.dumps({"choices": [{"message": {"content": '{"a": 1}', "reasoning_content": "r"}}]}
                                       ).encode(), 200
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    data = providers.call_api(f"http://127.0.0.1:{server.server_port}", "k",
                              {"messages": [], "max_tokens": 31000}, context=32768)
    server.shutdown()
    assert calls == [31000, 32768 - 9000 - 16] and data["choices"][0]["message"]["reasoning_content"] == "r", calls


def test_segment() -> None:
    import segment
    utts = [{"utt_id": f"s{i:04d}", "start": 10.0 * i, "end": 10.0 * i + 8} for i in range(1, 11)]
    content = ('{"products": [{"name": "áo", "segments": [["s0002", "s0004"], ["s0008", "s0009"]]}, '
               '{"name": "quần", "segments": [{"from": "s0005", "to": "s0007"}, ["s0099", "s0100"], ["s0007", "s0006"]]}]}')
    prods = segment.parse_segments(content, utts)
    assert prods == [{"name": "áo", "segments": [[1, 3], [7, 8]]}, {"name": "quần", "segments": [[4, 6]]}], prods
    assert segment.parse_segments("không json", utts) is None
    lab = segment.assign(prods, len(utts))
    assert lab == [None, 0, 0, 0, 1, 1, 1, 0, 0, None], lab
    gold = [None, "p01", "p01", "p02", "p02", "p02", "p02", "p01", "p01", None]
    assert segment.mapping(gold, lab) == {0: "p01", 1: "p02"}
    u = {"doc": {"window": [0.0, 200.0]}, "utts": [dict(x, product_id=g) for x, g in zip(utts, gold)]}
    assert segment.gold_starts(u) == [20.0, 40.0, 80.0] and segment.pred_starts(u, prods) == [20.0, 50.0, 80.0]
    # câu 20s một: đoạn 0 (câu 1–3) và đoạn 1 (câu 4–6) dài 58s, đoạn cuối của món 0 (câu 7–8) dài 38s
    long_utts = [{"utt_id": f"s{i:04d}", "start": 20.0 * i, "end": 20.0 * i + 18} for i in range(10)]
    assert segment.merge_short(lab, long_utts, 40) == [None, 0, 0, 0, 1, 1, 1, 1, 1, None]
    assert segment.merge_short(lab, long_utts, 30) == lab
    # bám ghim: biên món 1 ở câu 4 (80s); đổi ghim lúc 100s → dời về câu 5; ghim lúc 200s thì quá xa, giữ nguyên
    assert segment.snap_to_pins(lab, long_utts, [(100.0, "G2")], 30) == [None, 0, 0, 0, 0, 1, 1, 0, 0, None]
    assert segment.snap_to_pins(lab, long_utts, [(200.0, "G2")], 30) == lab
    # theo khúc: gán từng câu → đoạn, câu thiếu nhãn lấy món câu trước
    assert segment.labels_to_products([None, 2, 2, None, 1, 1, 2], {1: "a", 2: "b"}) == [
        {"name": "a", "segments": [[4, 5]]}, {"name": "b", "segments": [[1, 2], [6, 6]]}]
    uu = {"utts": long_utts}
    parsed = segment.parse_chunk('{"new_products": [{"id": 1, "name": "áo"}], "labels": {"s0001": 1, "s0002": "1", '
                                 '"s0003": 0, "s0005": 7}}', [1, 2, 3, 4, 5], uu, {})
    assert parsed == ({1: 1, 2: 1, 3: 0, 4: None, 5: 7}, {1: "áo", 7: ""}), parsed
    assert [len(c) for c in segment.chunks_of(uu, 60)] == [3, 3, 3, 1]
    # biểu quyết: 3 lần chạy đánh số món khác nhau; lần 2 gộp món, lần 3 lệch biên một câu
    r1 = [None, 0, 0, 0, 1, 1, 1, 0, 0, None]
    r2 = [None, 5, 5, 5, 5, 5, 5, 5, 5, None]
    r3 = [None, None, 2, 2, 2, 3, 3, 2, 2, None]
    lab, ref = segment.vote_labels([r1, r2, r3])
    # câu 4: lần 1 món 1, lần 2 và 3 đều ghép về món 0 → món 0 (2/3); câu 1: lần 3 để ngoài, thua 2/3
    assert ref == 0 and lab == [None, 0, 0, 0, 0, 1, 1, 0, 0, None], (lab, ref)
    # lần gốc là lần khớp các lần khác nhiều nhất (ở đây lần 2 tách 2 món, lần 3 cũng thế)
    assert segment.vote_labels([[0, 0, 0, 0], [7, 7, 8, 8], [3, 3, 4, 4]]) == ([7, 7, 8, 8], 1)
    # món lần gốc không có: phiếu của các lần khác không gộp với nhau, nên đa số để ngoài vẫn thắng
    assert segment.vote_labels([[0, 0, None, None], [0, 0, 1, 1], [5, 5, 6, 6], [2, 2, None, None]]) == (
        [0, 0, None, None], 0)
    assert segment.vote_labels([r1]) == (r1, 0)
    assert segment.with_seed({"a": 1}, 0) == {"a": 1} and segment.with_seed({"a": 1}, 2)["seed"] == 2


def test_thong_ke() -> None:
    import thong_ke as tk
    m = tk.RE_SEG.match("seg_v1_think-disabled_json-on_t0.7_p0.8_r2")
    assert m and (m["method"], m["think"], m["call"], m["run"]) == ("v1", "disabled", "_json-on_t0.7_p0.8", "2")
    m = tk.RE_SEG.match("seg_v1b_think-disabled")
    assert m and m["method"] == "v1b" and m["call"] == "" and m["run"] is None
    m = tk.RE_CARD.match("v2_think-disabled")
    assert m and m["prompt"] == "2" and m["think"] == "disabled"
    assert not tk.RE_CARD.match("seg_v1") and not tk.RE_SEG.match("v3")
    e = tk.RE_E2E.match("cards_v3_min30_card-think-default")
    assert e and e["min"] == "30" and e["cthink"] == "default"
    assert tk.call_label("", "qwen3.8-27b") == "không ép json, t0.6, p0.95"
    assert tk.call_label("_json-off_t0.6", "deepseek-flash") == "không ép json, t0.6"
    assert tk.call_label("", "deepseek-flash") == "ép json, t0"
    assert "| 12% |" in tk.md([{"a %": 0.12}]) and "1,234" in tk.md([{"n": 1234}])


def test_judge() -> None:
    import judge
    v = judge.parse_judge('```json\n{"name": "gần đúng", "name_why": "sai hãng", "claims_pred": [true, "false", 1],'
                          ' "claims_gold": [true]}\n```', 2, 3)
    assert v == {"name": "gan_dung", "name_why": "sai hãng", "claims_pred": [True, False],
                 "claims_gold": [True, False, False]}, v
    assert judge.parse_judge('{"name": "Đúng", "claims_pred": [], "claims_gold": []}', 0, 0)["name"] == "dung"
    assert judge.parse_judge('{"name": "có lẽ"}', 0, 0) is None and judge.parse_judge("không json", 0, 0) is None
    msg = judge.judge_message({"name": "toner B3 (mã 12)", "claims": ["sáng da"]}, {"name": "nước hoa hồng B3",
                                                                                   "claims": []})
    assert "1. sáng da" in msg and "(không có)" in msg and "nước hoa hồng B3" in msg


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    test_segment()
    test_parse()
    test_score()
    test_call_api()
    test_providers()
    test_thong_ke()
    test_judge()
    assert "json" in card.SYSTEM.format(categories="x").lower()  # DeepSeek bắt prompt có chữ json
    print("OK")


if __name__ == "__main__":
    main()
