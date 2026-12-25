"""Tests for llm/hoi_dap.py, stream/viewer_questions.py and the report section (26/12). No LLM call, no Postgres.

    python stream/test_viewer_questions.py      # last line must be OK
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

common.ensure_repo_paths()
import hoi_dap as H  # noqa: E402
import report_html as R  # noqa: E402
import viewer_questions as V  # noqa: E402

LINES = [(float(t), t + 4.0, f"câu host {t}") for t in range(0, 900, 5)]
COMMENTS = [(10.0, "nam mặc được không", "u1"), (20.0, "con trai mặc đc k", "u2"), (30.0, "đẹp quá", "u3"),
            (320.0, "mã 5 giá bao nhiêu", "u1"), (890.0, "còn hàng không", "u4")]


def answer(obj) -> dict:
    return {"choices": [{"message": {"content": obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)}}]}


def test_blocks() -> None:
    bs = H.blocks(COMMENTS, LINES)
    assert [[c[0] for c in b["c"]] for b in bs] == [[0, 1, 2], [3], [4]]
    first = bs[0]["h"]
    assert first[0][2] > 10 - H.BEFORE_S and first[-1][1] < 30 + H.AFTER_S
    msg = H.user_message(bs[0])
    assert "u1" not in msg and "(khách 1)" in msg, "the viewer's hash must not reach the LLM"
    many = [(100.0 + i, "hỏi", f"u{i}") for i in range(130)]
    assert [len(b["c"]) for b in H.blocks(many, LINES)] == [60, 60, 10]
    assert not H.blocks([(5.0, "a", "u")], [(4.0, 9.0, "")])[0]["h"], "a sentence with no text is not the host speaking"
    print("  [PASS] comments go in blocks of 5 minutes and at most 60, with what the host said until 4 minutes later")


def test_parse() -> None:
    b = H.blocks(COMMENTS, LINES)[0]
    rs = H.parse('{"kq": [{"c": 0, "y": "nam mặc được không", "loai": "tu_van", "h": 1}, {"c": "C1", "y": "x", "loai": "la", "h": "H8"}, '
                 '{"c": 99, "y": "không có thật", "loai": "gia", "h": null}]}', b)
    assert [(r["c"], r["host"], r["kind"]) for r in rs] == [(0, None, "tu_van"), (1, 8, "khac")], rs
    bad = H.parse('```json\n{"kq": [{"c": 1, "y": "hỏi "mã 5" còn không", "loai": "san_pham", "h": null}]}\n```', b)
    assert bad[0]["ask"] == "hỏi mã 5 còn không" and bad[0]["host"] is None
    end = H.blocks(COMMENTS, LINES)[2]
    assert H.parse('{"kq": [{"c": 4, "y": "còn hàng không", "loai": "san_pham", "h": null}]}', end) == [], \
        "the room ended right after the question: the host had no time to answer"
    try:
        H.parse("xin lỗi", b)
        raise AssertionError("must raise")
    except ValueError:
        pass
    print("  [PASS] an answer said before the question, a made-up comment and a question at the very end are dropped")


def test_read_and_group() -> None:
    calls = []

    def call(args, key, body):
        text = body["messages"][1]["content"]
        calls.append(text)
        if text.startswith("Câu hỏi:"):
            return answer({"nhom": [{"ten": "Nam mặc được không", "c": [0, 1, 0]}]})
        if len(calls) == 1:
            return answer("not json")          # asked again
        c = [i for i in range(5) if f"] C{i} " in text]
        return answer({"kq": [{"c": i, "y": COMMENTS[i][1], "loai": "tu_van", "h": 70 if i == 3 else None} for i in c if i != 2]})

    old = os.environ.pop("LIVECLIP_QUESTIONS_THINKING", None)

    class Gate:
        def call(self, args, key, body, *, job, stream_id):
            assert job == "questions" and stream_id == "room"
            return call(args, key, body)

    real_workers, H.ThreadPoolExecutor = H.ThreadPoolExecutor, lambda n: real_workers(1)
    try:
        data = V.read_room(COMMENTS, LINES, Gate(), "room")
    finally:
        H.ThreadPoolExecutor = real_workers
        if old is not None:
            os.environ["LIVECLIP_QUESTIONS_THINKING"] = old
    assert (data["questions"], data["missed"]) == (3, 2), data
    g = data["groups"]
    assert (g[0]["name"], g[0]["n"], g[0]["users"], g[0]["missed"]) == ("Nam mặc được không", 2, 2, 2)
    assert g[1]["n"] == 1 and g[1]["missed"] == 0, "a question the grouping forgot stays on its own"
    assert "user" not in data["groups"][0]["rows"][0] and "u1" not in json.dumps(data, ensure_ascii=False)
    print("  [PASS] a bad answer is asked again, repeated questions are counted once per viewer, no viewer id is stored")
    return data


def test_report(data: dict) -> None:
    page = R.asked_html(data)
    assert "Nam mặc được không" in page and "0:10, 0:20" in page and "mã 5" not in page, page
    assert R.asked_html({}) == "" and R.asked_html(None) == ""
    evil = {"questions": 1, "missed": 1, "groups": [{"name": "<b>x", "n": 1, "users": 1, "missed": 1,
                                                    "rows": [{"t": 1.0, "text": "<script>", "host_t": None}]}]}
    assert "<script>" not in R.asked_html(evil) and "<b>x" not in R.asked_html(evil)
    d = {"sid": "r", "session": {"channel": "s", "source": "replay"}, "products": [], "sentences": [], "comments": [], "viewers": [],
         "llm": []}
    assert "Khách hỏi gì" not in R.render(d, lambda f: "", thumbs=False)
    assert "Khách hỏi gì" in R.render({**d, "asked": data}, lambda f: "", thumbs=False)
    print("  [PASS] the report has the section only when the room was read, and escapes what viewers typed")


def test_switch_and_due() -> None:
    old = os.environ.pop("LIVECLIP_QUESTIONS", None)
    try:
        assert not V.enabled() and V.start(None) is None
    finally:
        if old is not None:
            os.environ["LIVECLIP_QUESTIONS"] = old

    class Cur:
        rows: list = []
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def execute(self, *a): pass
        def fetchall(self): return Cur.rows

    class Conn:
        def cursor(self): return Cur()

    seen: dict = {}
    Cur.rows = [("a", 10)]
    assert V.due_rooms(Conn(), seen) == []
    Cur.rows = [("a", 12)]
    assert V.due_rooms(Conn(), seen) == [], "sentences still arriving"
    assert V.due_rooms(Conn(), seen) == ["a"]
    print("  [PASS] off by default; a room is read once its last sentences are in")


if __name__ == "__main__":
    test_blocks()
    test_parse()
    test_report(test_read_and_group())
    test_switch_and_due()
    print("OK")
