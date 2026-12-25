"""Tests for the shop product list (26/12): stream/shop_catalog.py, llm/danh_muc.py and their use in J3.

A made-up shop, 0 API calls, no Postgres and no request to TikTok or Apify.

    python stream/test_shop_catalog.py      # last line must be OK
"""
from __future__ import annotations

import inspect
import io
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
sys.path.insert(0, str(ROOT / "stream" / "jobs"))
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


def test_files_and_fetch() -> None:
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "a.csv"
        f.write_text("product_id,title,price\n1,Áo gió,299000\n", encoding="utf-8-sig")
        check(S.clean(S.read_file(f), "a")[0]["title"] == "Áo gió", "CSV saved by Excel (BOM) is read")
    seen = {}

    class R(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def opener(req, timeout):
        seen.update(url=req.full_url, auth=req.get_header("Authorization"), body=json.loads(req.data))
        return R(json.dumps([{"product_id": "1", "title": "Áo gió"}]).encode())

    old = os.environ.get("APIFY_TOKEN")
    os.environ["APIFY_TOKEN"] = "thu"
    try:
        got = S.fetch("https://shop.tiktok.com/vn/store/shop-thu/8600000000000000001", 50, opener)
        check(got[0]["title"] == "Áo gió" and seen["body"]["maxProductsPerShop"] == 50, "fetch asks for one store, capped")
        check(seen["auth"] == "Bearer thu" and "thu" not in seen["url"].split("?")[1], "the token is not in the address")
        try:
            S.fetch("https://example.com/vn/store/x/1", 5, opener)
            check(False, "a link outside TikTok Shop is refused")
        except SystemExit:
            check(True, "a link outside TikTok Shop is refused")
    finally:
        os.environ.pop("APIFY_TOKEN") if old is None else os.environ.__setitem__("APIFY_TOKEN", old)


def test_prompt() -> None:
    item = {"stream_id": "tt_shopthu_20261226_0900", "shop": "", "lines": ["[00:01] áo gió mã một nha"]}
    plain = card.user_message(item)
    check(card.user_message({**item, "danh_muc": []}) == plain and D.note([]) == "", "no list: the message is unchanged")
    rows = [{"product_id": "11", "title": "Áo gió hai lớp", "price": 299000, "list_price": 399000},
            {"product_id": "12", "title": "Áo khoác dù"}]
    gs = D.shortlist(rows, item["lines"])
    msg = card.user_message({**item, "danh_muc": gs})
    check("1. Áo gió hai lớp\n2. Áo khoác dù" in msg and msg.endswith(plain.split("\n", 1)[1]), "the list comes before the host's words")
    check("299" not in msg and "399" not in msg, "shop prices are not shown to the LLM")
    c = card.parse_card('{"name": "áo gió", "ma_dm": 1, "name_dm": "Áo gió hai lớp, tặng nón"}')
    got = D.apply(c, gs)
    check(c["name"] == "Áo gió hai lớp, tặng nón" and "ma_dm" not in c and "name_dm" not in c, "matched: the catalogue name is used")
    check(got == {"title": "Áo gió hai lớp", "host_name": "áo gió", "product_id": "11", "price": 299000, "list_price": 399000},
          "matched: product id, shop prices and the host's name are kept")
    c = card.parse_card('{"name": "áo len", "ma_dm": null, "name_dm": "Áo khoác dù"}')
    check(D.apply(c, gs) == {} and c["name"] == "áo len", "not matched: the name from the host's words stays, whatever name_dm says")
    for x in ("0", "3", '"abc"', "true", '""'):
        c = card.parse_card('{"name": "áo len", "ma_dm": %s, "name_dm": "x"}' % x)
        check(D.apply(c, gs) == {} and c["name"] == "áo len", f"wrong row number {x} changes nothing")
    c = card.parse_card('{"name": "áo len"}')
    check("ma_dm" not in c and D.apply(c, []) == {} and c["name"] == "áo len", "a card made without a list is untouched")


def test_shortlist() -> None:
    rows = [{"product_id": str(i), "title": f"Áo thun mẫu {i}"} for i in range(60)] + [{"product_id": "99", "title": "Áo gió chống nước"}]
    got = [g["rows"][0]["product_id"] for g in D.shortlist(rows, ["áo gió này chống nước nha"], ["58"], 10)]
    check(len(got) == 10 and got[:2] == ["58", "99"], "long list: pinned, then closest")
    dup = [{"product_id": "1", "title": "[FlashSale] Dầu gội bưởi thảo dược ABC 500g. Gội êm, thơm_Chăm sóc tóc", "price": 90000},
           {"product_id": "2", "title": "|ĐỘC QUYỀN| [KOL] Dầu gội bưởi thảo dược abc 500G, giao nhanh"},
           {"product_id": "3", "title": "Dầu gội bưởi thảo dược ABC 200g"}, {"product_id": "4", "title": "Dầu xả ABC"}]
    check(D.short(dup[0]["title"]) == "Dầu gội bưởi thảo dược ABC 500g", "promotion tags and the description are cut")
    gs = D.shortlist(dup, ["dầu gội"])
    check([[r["product_id"] for r in g["rows"]] for g in gs] == [["1", "3"], ["4"]], "same product posted twice: one post; sizes: one line")
    check("1. Dầu gội bưởi thảo dược ABC (500g, 200g)\n2. Dầu xả ABC\n" in D.note(gs), "sizes are listed on the line")
    check([r["product_id"] for r in D.shortlist(dup, ["dầu"], ["2"])[0]["rows"]] == ["2", "3"], "the pinned post is the one kept")
    c = {"name": "dầu gội", "ma_dm": 1, "name_dm": "Dầu gội bưởi ABC 500 g"}
    check(D.apply(c, gs)["product_id"] == "1", "the size in the name tells which post")
    c = {"name": "dầu gội 1l", "ma_dm": 1, "name_dm": "Dầu gội bưởi ABC 1l"}
    check(D.apply(c, gs) == {} and c["name"] == "dầu gội 1l", "a size this product does not come in: not a match")
    c = {"name": "dầu gội", "ma_dm": 1, "name_dm": "Dầu gội bưởi ABC"}
    check("product_id" not in D.apply(dict(c), gs) and D.apply(dict(c), gs, ["3"])["product_id"] == "3", "size unknown: no id, unless one is pinned")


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


if __name__ == "__main__":
    for t in (test_store, test_channel, test_files_and_fetch, test_prompt, test_shortlist, test_j3):
        t()
    print("OK" if not FAILS else f"FAILED: {len(FAILS)}")
    sys.exit(bool(FAILS))
