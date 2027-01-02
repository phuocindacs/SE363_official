"""Tests for the shop product list (26/12, two steps since 2/1): stream/shop_catalog.py, llm/danh_muc.py, their use in J3
and on the page.

A made-up shop, 0 API calls, no Postgres.

    python stream/test_shop_catalog.py      # last line must be OK
"""
from __future__ import annotations

import inspect
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
sys.path.insert(0, str(ROOT / "stream" / "jobs"))
sys.path.insert(0, str(ROOT / "stream" / "api"))
import common  # noqa: E402
import shop_catalog as S  # noqa: E402

common.ensure_repo_paths()
import card  # noqa: E402
import danh_muc as D  # noqa: E402

FAILS: list[str] = []


def check(ok, what: str) -> None:
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


class FakeConn:
    """Keeps shop_products in memory; understands only the statements shop_catalog.py sends."""

    def __init__(self):
        self.rows: dict[tuple[str, str], dict] = {}
        self.out: list[tuple] = []

    def cursor(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, args=()):
        if sql.startswith("INSERT INTO shop_products"):
            k = ("channel", "product_id", "title", "brand", "price", "list_price", "url", "source")
            self.rows[args[:2]] = dict(zip(k, args), active=True)
        elif sql.startswith("UPDATE shop_products"):
            for (ch, pid), r in self.rows.items():
                if ch == args[0] and pid not in args[1]:
                    r["active"] = False
        elif sql.startswith("SELECT product_id"):
            self.out = [tuple(r[c] for c in ("product_id", "title", "brand", "price", "list_price"))
                        for (ch, _), r in sorted(self.rows.items()) if ch == args[0] and r["active"]]

    def fetchall(self):
        return self.out


def test_store() -> None:
    raw = [{"product_id": "11", "title": " Áo gió  hai lớp ", "price": 299000, "original_price": 399000, "brand": "Gió"},
           {"product_id": 12, "title": "Áo khoác dù", "price": "259.000 đ"}, {"product_id": "13", "title": ""},
           {"name": "Nón vải"}]
    rows = S.clean(raw, "shop.csv")
    check([r["title"] for r in rows] == ["Áo gió hai lớp", "Áo khoác dù", "Nón vải"], "rows without a title are left out")
    check(rows[0]["price"] == 299000 and rows[0]["list_price"] == 399000, "both shop prices are kept apart")
    check(rows[1]["price"] == 259000 and rows[1]["list_price"] is None, "price written as text is read")
    check(rows[2]["product_id"].startswith("x") and rows[2] == S.clean([{"name": "Nón vải"}], "shop.csv")[0],
          "a product with no id gets the same made-up id every time")
    c = FakeConn()
    S.save(c, "shopthu", rows)
    S.save(c, "shopkhac", rows[:1])
    check(len(S.load(c, "shopthu")) == 3 and len(S.load(c, "shopkhac")) == 1, "each channel has its own list")
    S.save(c, "shopthu", rows[:2])
    check(len(S.load(c, "shopthu")) == 2 and len(c.rows) == 4, "a new list hides old products without deleting them")
    S.save(c, "shopthu", rows[2:], add=True)
    check(len(S.load(c, "shopthu")) == 3, "--add keeps the current products")
    try:
        S.save(c, "shopthu", [])
        check(False, "an empty list is refused")
    except ValueError:
        check(len(S.load(c, "shopthu")) == 3, "an empty list is refused and changes nothing")


def test_channel() -> None:
    ch = "cerave.vietnam_official"
    check(all(S.channel_of(s) == ch for s in (f"tt_{ch}_20261225_1423", f"tt_{ch}_20261225_1423__run_1", ch)),
          "two rooms of one channel share one list")
    check(S.pinned_ids([{"pop_product_id": "7"}, {"pop_product_id": 0}, {}, {"pop_product_id": 7}]) == ["7"], "pinned ids")


def test_files() -> None:
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "a.csv"
        f.write_text("product_id,title,price\n1,Áo gió,299000\n", encoding="utf-8-sig")
        check(S.clean(S.read_file(f), "a")[0]["title"] == "Áo gió", "CSV saved by Excel (BOM) is read")


ROWS = [{"product_id": "11", "title": "Áo gió hai lớp", "price": 299000, "list_price": 399000},
        {"product_id": "12", "title": "Áo khoác dù"}]
CARD = {"name": "áo gió", "claims": ["chống gió", "nhẹ"]}


def ask_with(*answers):
    """A fake LLM that gives these answers in order and keeps what it was asked."""
    seen, left = [], list(answers)

    def ask(messages):
        seen.append(messages)
        a = left.pop(0)
        if isinstance(a, Exception):
            raise a
        return a
    return ask, seen


def test_card_never_sees_the_list() -> None:
    item = {"stream_id": "tt_shopthu_20261226_0900", "shop": "", "lines": ["[00:01] áo gió mã một nha"]}
    check(card.user_message({**item, "danh_muc": D.groups(ROWS)}) == card.user_message(item)
          and "ma_dm" not in card.parse_card('{"name": "áo gió", "ma_dm": 1}'), "the card is made without the list")


def test_question() -> None:
    gs = D.groups(ROWS)
    (sys_msg, user) = D.messages(D.PICK, CARD, gs, ["[00:01] áo gió mã một nha"])
    check(sys_msg == {"role": "system", "content": D.PICK}
          and user["content"] == "Tên món ghi theo lời host: áo gió\nCông dụng host nói: chống gió; nhẹ\n\nDanh mục của shop:\n"
          "1. Áo gió hai lớp\n2. Áo khoác dù\n\nLời host khi bán món này:\n[00:01] áo gió mã một nha\n\nTrả lời bằng json.",
          "the question is word for word the one that was measured")
    check("299" not in str(user) and "399" not in str(user), "shop prices are not shown to the LLM")
    long = D.messages(D.PICK, CARD, gs, ["a" * card.MAX_CHARS, "cuối"])[1]["content"]
    check("\n[...]\n" in long and "cuối" in long and len(long) < card.MAX_CHARS + 500, "very long talk: first and last half")


def test_match() -> None:
    ask, seen = ask_with('{"rieng": "hai lớp", "ma_dm": 1, "name_dm": "Áo gió hai lớp, tặng nón"}')
    got = D.match(CARD, ["áo gió"], ROWS, ask)
    check(got == {"title": "Áo gió hai lớp", "name": "Áo gió hai lớp, tặng nón", "host_name": "áo gió", "reason": "hai lớp",
                  "product_id": "11", "price": 299000, "list_price": 399000} and len(seen) == 1,
          "found: name, reason, product id and shop prices are kept; one question is enough")
    ask, seen = ask_with('{"rieng": "", "ma_dm": null, "name_dm": "Áo khoác dù"}',
                         '{"ket_luan": "phan_van", "dong": [2, 1, 2, 9, "x", true], "ten": ""}')
    got = D.match(CARD, ["áo gió"], ROWS, ask)
    check(got == {"host_name": "áo gió", "suggest": ["Áo khoác dù", "Áo gió hai lớp"]} and seen[1][0]["content"] == D.SUGGEST,
          "not found: a second question only suggests, and there is no name to put on the card")
    for x in ("0", "3", '"abc"', "true", '""', "-1", "1.5"):
        ask, _ = ask_with('{"ma_dm": %s, "name_dm": "x"}' % x, "{}")
        check(D.match(CARD, [], ROWS, ask) == {}, f"wrong row number {x} changes nothing")
    for bad in ("", "không có", "[1]", '{"ma_dm": 1', '{"dong": 1}'):
        ask, _ = ask_with(bad, bad)
        check(D.match(CARD, [], ROWS, ask) == {}, f"unreadable answer {bad!r} changes nothing")
    ask, _ = ask_with("{}", RuntimeError("timeout"))
    check(D.match(CARD, [], ROWS, ask) == {}, "the suggestion fails: no suggestion, the card stays")
    try:
        D.match(CARD, [], ROWS, ask_with(RuntimeError("timeout"))[0])
        check(False, "the first question fails: the caller is told")
    except RuntimeError:
        check(True, "the first question fails: the caller is told")
    ask, seen = ask_with()
    check(D.match({"name": ""}, [], ROWS, ask) == {} == D.match(CARD, [], [], ask) and not seen, "no name or no list: nothing is asked")
    many = D.suggest([{"title": str(i), "rows": []} for i in range(9)], {"dong": list(range(1, 9))})
    check(len(many) == D.MAX_SUGGEST, "at most three suggestions")


def test_rows() -> None:
    dup = [{"product_id": "1", "title": "[FlashSale] Dầu gội bưởi thảo dược ABC 500g. Gội êm, thơm_Chăm sóc tóc", "price": 90000},
           {"product_id": "2", "title": "|ĐỘC QUYỀN| [KOL] Dầu gội bưởi thảo dược abc 500G, giao nhanh"},
           {"product_id": "3", "title": "Dầu gội bưởi thảo dược ABC 200g"}, {"product_id": "4", "title": "Dầu xả ABC"}]
    check(D.short(dup[0]["title"]) == "Dầu gội bưởi thảo dược ABC 500g", "promotion tags and the description are cut")
    gs = D.groups(D.distinct(dup))
    check([[r["product_id"] for r in g["rows"]] for g in gs] == [["1", "3"], ["4"]], "same product posted twice: one post; sizes: one line")
    check([D.line(g) for g in gs] == ["Dầu gội bưởi thảo dược ABC (200g, 500g)", "Dầu xả ABC"]
          or [D.line(g) for g in gs] == ["Dầu gội bưởi thảo dược ABC (500g, 200g)", "Dầu xả ABC"], "sizes are listed on the line")
    check([r["product_id"] for r in D.groups(D.distinct(dup, ["2"]))[0]["rows"]] == ["2", "3"], "the pinned post is the one kept")
    one = {"ma_dm": 1}
    check(D.apply("dầu gội", gs, {**one, "name_dm": "Dầu gội bưởi ABC 500 g"})["product_id"] == "1", "the size in the name tells which post")
    check(D.apply("dầu gội 1l", gs, {**one, "name_dm": "Dầu gội bưởi ABC 1l"}) == {}, "a size this product does not come in: not a match")
    c = {**one, "name_dm": "Dầu gội bưởi ABC"}
    check("product_id" not in D.apply("x", gs, c) and D.apply("x", gs, c, ["3"])["product_id"] == "3", "size unknown: no id, unless one is pinned")
    combo = D.groups([{"product_id": "1", "title": "Dầu gội bưởi ABC 500g"}, {"product_id": "2", "title": "Combo 2 chai Dầu gội bưởi ABC 500g"},
                      {"product_id": "3", "title": "[KOL] Bộ Dầu gội bưởi ABC 500g & Dầu xả ABC 200g"}])
    check([g["title"] for g in combo] == ["Dầu gội bưởi ABC", "Combo 2 chai Dầu gội bưởi ABC 500g", "Bộ Dầu gội bưởi ABC 500g & Dầu xả ABC 200g"],
          "a combo is its own line and keeps every size")
    got = D.apply("bộ gội xả", combo, {"ma_dm": 3, "name_dm": "Bộ gội xả bưởi ABC 500g + 200g"})
    check(got["product_id"] == "3" and got["name"].startswith("Bộ gội xả"), "a combo can be matched")


def test_search() -> None:
    gs = D.groups([{"product_id": str(i), "title": f"Áo thun cotton mẫu {i}"} for i in range(60)]
                  + [{"product_id": "99", "title": "Áo khoác gió chống nước"}, {"product_id": "98", "title": "Nón lưỡi trai thêu"}])
    old, asked = D._ENCODER[:], []
    try:
        D._ENCODER[:] = [None]  # e5 is not on this machine
        D._INDEX.clear()
        got = [g["rows"][0]["product_id"] for g in D.find(gs, "áo gió chông nuoc", 10)]
        check(len(got) == 10 and got[0] == "99", "long list: the closest lines, found without e5 and with a misspelt name")
        check(D.find(gs[:40], "nón") == gs[:40], "a list of 40 lines or fewer is sent whole, in its order")
        check(D.query("Áo gió 2 lớp tặng kèm nón lưỡi trai thêu") == "Áo gió 2 lớp" and D.query("Áo gió (tặng nón)") == "Áo gió"
              and D.query("Quà tặng nón") == "Quà tặng nón" and D.query("Áo gió") == "Áo gió", "gifts are left out of the search")
        got = [g["rows"][0]["product_id"] for g in D.find(gs, "Áo khoác gió tặng nón lưỡi trai thêu", 2)]
        check(got[0] == "99" and "98" not in got, "the gift does not pull its own line up")

        import numpy as np

        def fake(texts):
            asked.append(len(texts))
            return np.array([[1.0, 0.0] if "98" in t or "Nón" in t or "mũ" in t else [0.0, 1.0] for t in texts])
        D._ENCODER[:] = [fake]
        D._INDEX.clear()
        got = [D.find(gs, "mũ che nắng", 5)[0]["rows"][0]["product_id"] for _ in range(2)]
        check(got == ["98", "98"] and asked == [62, 1, 1], "a name sharing no word is found by meaning; the list is encoded once")
        check(all(len(D.find(gs, x, 5)) == 5 for x in ("zzz", "???")), "a name like nothing in the list still gives a full page")
    finally:
        D._ENCODER[:] = old
        D._INDEX.clear()


def test_pins() -> None:
    ev = [{"t": 10, "action_type": 1, "pop_product_id": "11"}, {"t": 40, "action_type": 2, "pop_product_id": None},
          {"t": 50, "action_type": 1, "pop_product_id": "12"}, {"t": 55, "action_type": 1, "pop_product_id": "11"},
          {"t": 70, "action_type": 9}, {"t": 90, "action_type": 1, "pop_product_id": 0}]
    sp = S.pin_spans(ev)
    check(sp == [(10.0, 40.0, "11"), (50.0, 55.0, "12"), (55.0, float("inf"), "11")], "a pin lasts until the next pin or unpin")
    check(S.pinned_during(sp, [(0, 60)]) == "11" and S.pinned_during(sp, [(49, 54)]) is None and S.pinned_during([], [(0, 9)]) is None,
          "the one pinned longest while selling; a few seconds do not count")
    old = [(0.0, 300.0, "11"), (300.0, 320.0, "12")]
    again = [{"t": t, "pop_product_id": p, "action_type": 7} for t, p in ((0, "11"), (11, "11"), (22, "11"), (33, "12"), (44, "12"))]
    check(S.pin_spans(again) == [(0.0, 33.0, "11"), (33.0, float("inf"), "12")], "the same pin sent again is still one pin")
    check(S.pinned_during(old, [(200, 320)]) is None and S.pinned_during(old, [(50, 200)]) == "11"
          and S.pinned_during(old, [(0, 60), (250, 290)]) == "11", "a pin left up from an earlier product says nothing")
    note = D.pin_note({"title": "Áo gió hai lớp"}, ROWS, "11")
    check(note == {"title": "Áo gió hai lớp", "product_id": "11", "same": True} and not D.pin_note({}, ROWS, "12")["same"]
          and D.pin_note({}, ROWS, "77") == {} == D.pin_note({}, ROWS, None), "the pinned product is only compared")


def test_page_names() -> None:
    import server
    check(server.catalog_names({"title": "A", "suggest": ["B"], "pinned": {"title": "C"}}) == ["A", "B", "C"]
          and server.catalog_names({}) == [] == server.catalog_names(None), "the page can only pick a name that was offered")
    import report_html as R
    check(R.catalog_line({"name": "x"}) == "" == R.catalog_line({"catalog": {}}), "no list: the report has no extra line")
    check("áo gió" in R.catalog_line({"catalog": {"title": "Áo gió hai lớp", "host_name": "áo gió"}})
          and "có thể là: A; B" in R.catalog_line({"catalog": {"host_name": "x", "suggest": ["A", "B"]}})
          and "có thể là" not in R.catalog_line({"name_choice": "pick", "catalog": {"host_name": "x", "suggest": ["A"]}}),
          "the report says where the name comes from")


def test_j3() -> None:
    import j3_product as J
    old = os.environ.pop("LIVECLIP_CATALOG", None)
    try:
        check(not S.enabled(), "off by default")
        sid, c = "tt_shopthu_20261226_0900__run1", FakeConn()
        S.save(c, "shopthu", S.clean([{"product_id": "11", "title": "Áo gió"}], "a"))
        check(S.for_room(c, sid) == [] and S.for_room(None, sid) == [], "off: the list is not even read")
        os.environ["LIVECLIP_CATALOG"] = "1"
        check(S.enabled() and [r["title"] for r in S.for_room(c, sid)] == ["Áo gió"], "on with LIVECLIP_CATALOG=1")
        check(S.for_room(object(), sid) == [], "list cannot be read: the card is made without it")
    finally:
        os.environ.pop("LIVECLIP_CATALOG", None)
        if old is not None:
            os.environ["LIVECLIP_CATALOG"] = old
    src = inspect.getsource(J.persist_product_result_pg)
    ins = src[src.index("INSERT INTO cards"):src.index("ON CONFLICT (stream_id, product, version)")]
    cols = ins[ins.index("(") + 1:ins.index("VALUES")].count(",") + 1
    check(ins[ins.index("VALUES"):].count("%s") == cols and "catalog" in ins,
          "INSERT INTO cards has one value per column")
    compose = (ROOT / "docker" / "compose.yml").read_text(encoding="utf-8")
    check("LIVECLIP_CATALOG: ${LIVECLIP_CATALOG:-0}" in compose, "compose.yml passes the switch, off by default")
    schema = (ROOT / "stream" / "sql" / "schema.sql").read_text(encoding="utf-8")
    check("shop_products" in schema and any("shop_products" in s for s in common.SCHEMA_UPDATES), "new and old databases get the table")
    check("name_choices" in schema and any("name_choices" in s for s in common.SCHEMA_UPDATES)
          and "name_choices" in (ROOT / "stream" / "reset.sh").read_text(encoding="utf-8"), "names chosen on the page have their table")


if __name__ == "__main__":
    for t in (test_store, test_channel, test_files, test_card_never_sees_the_list, test_question, test_match, test_rows,
              test_search, test_pins, test_page_names, test_j3):
        t()
    print("OK" if not FAILS else f"FAILED: {len(FAILS)}")
    sys.exit(bool(FAILS))
