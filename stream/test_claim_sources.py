"""Claim sources on the live path (2/12): J3 adds, for each claim of a card, the host sentence that says it.

Checks, without Kafka, Postgres or LLM calls:
  - j3_product.with_claim_sources: a claim the host said gets ok + the second of its sentence; one he never said is
    flagged (ok = False, no time); a card without claims is unchanged
  - cards.claim_sources is in schema.sql and in common.SCHEMA_UPDATES (old volumes get it on first use, once)
  - persist_product_result_pg writes claim_sources into the cards row
  - 8/12, price quote: product_result.check_card finds the host sentence the card quotes for its price (ok + second),
    flags a quote that is not in the host's words, and leaves cards without a price or without sale_quote unflagged;
    sale_quote / sale_quote_ok / sale_quote_t / prices are in schema.sql, SCHEMA_UPDATES and the cards row

Run:
    .venv/Scripts/python.exe stream/test_claim_sources.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
sys.path.insert(0, str(ROOT / "stream" / "jobs"))
import common  # noqa: E402
import j3_product  # noqa: E402
import product_result  # noqa: E402


def test_with_claim_sources() -> None:
    lines = ["[00:05] chào cả nhà nha",
             "[00:12] sạc nhanh 20 oát cổng tai si",
             "[00:20] pin hai mươi nghìn mi li am pe dùng cả tuần"]
    starts = [5.0, 12.0, 20.0]
    card = {"name": "sạc dự phòng", "claims": ["Sạc nhanh 20W cổng Type-C", "Pin 20.000mAh", "Chống nước IP68"]}
    out = j3_product.with_claim_sources(card, lines, starts)
    src = out["claim_sources"]
    assert [c["claim"] for c in src] == card["claims"], src
    assert src[0]["ok"] and src[0]["t"] == 12.0, src[0]
    assert src[1]["ok"] and src[1]["t"] == 20.0, src[1]
    assert src[2]["ok"] is False and src[2]["t"] is None and src[2]["text"] == "", src[2]
    assert "line" not in src[0]
    assert card.get("claim_sources") is None, "input card was changed in place"
    assert j3_product.with_claim_sources({"name": "x"}, lines, starts) == {"name": "x"}
    print(f"  [PASS] with_claim_sources: 2 claims found at {src[0]['t']}s / {src[1]['t']}s, IP68 flagged")


def test_quote_check() -> None:
    lines = ["[00:05] chào cả nhà nha",
             "[00:12] hôm nay em để giá một trăm chín chín k thôi",
             "[00:20] chốt đơn nhanh nha cả nhà"]
    starts = [5.0, 12.0, 20.0]
    found = product_result.check_card({"name": "son", "sale_price": 199000,
                                        "sale_quote": "hôm nay em để giá một trăm chín chín k"}, lines, starts)
    assert found["sale_quote_ok"] is True and found["sale_quote_t"] == 12.0, found
    with_time = product_result.check_card({"sale_price": 199000, "sale_quote": "[00:12] giá một trăm chín chín k"},
                                          lines, starts)
    assert with_time["sale_quote_ok"] is True and with_time["sale_quote_t"] == 12.0, with_time
    missing = product_result.check_card({"sale_price": 99000, "sale_quote": "flash sale còn chín mươi chín nghìn"},
                                        lines, starts)
    assert missing["sale_quote_ok"] is False and missing["sale_quote_t"] is None, missing
    assert missing["sale_price"] == 99000, "price must be kept, only flagged"
    empty = product_result.check_card({"sale_price": 99000, "sale_quote": ""}, lines, starts)
    assert empty["sale_quote_ok"] is False, empty
    no_price = product_result.check_card({"sale_price": None, "sale_quote": ""}, lines, starts)
    assert no_price["sale_quote_ok"] is None, no_price
    old_prompt = product_result.check_card({"sale_price": 199000}, lines, starts)
    assert old_prompt["sale_quote_ok"] is None, "cards without sale_quote (prompt < v7) are not flagged"
    assert product_result.check_card({}, lines, starts) == {}
    print("  [PASS] check_card: price quote found at 12.0s, quote not in host words flagged, price kept")


class FakeCursor:
    def __init__(self, log):
        self.log = log

    def execute(self, sql, params=None):
        self.log.append((" ".join(sql.split()), params))

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeConn:
    def __init__(self):
        self.log = []

    def cursor(self):
        return FakeCursor(self.log)


def test_schema_and_persist() -> None:
    schema = (ROOT / "stream" / "sql" / "schema.sql").read_text(encoding="utf-8")
    assert "claim_sources   JSONB" in schema
    assert any("claim_sources" in s and "IF NOT EXISTS" in s for s in common.SCHEMA_UPDATES)
    conn = FakeConn()
    common._SCHEMA_DONE.clear()
    common.ensure_schema_updates(conn)
    common.ensure_schema_updates(conn)
    n_cards = sum("ALTER TABLE cards" in u for u in common.SCHEMA_UPDATES)
    assert sum("ALTER TABLE cards" in sql for sql, _ in conn.log) == n_cards, "schema update ran twice"
    src = [{"claim": "a", "score": 1.0, "ok": True, "time": "00:12", "text": "a", "t": 12.0}]
    result = {"stream_id": "s", "product": "m01", "version": 2, "card": {"name": "n", "claims": ["a"],
                                                                          "claim_sources": src}}
    j3_product.persist_product_result_pg(conn, result)
    ins = [(sql, p) for sql, p in conn.log if sql.startswith("INSERT INTO cards")]
    assert len(ins) == 1 and "claim_sources" in ins[0][0], ins
    assert json.loads(ins[0][1][9]) == src, ins[0][1]
    print("  [PASS] cards.claim_sources in schema + added once on old volumes; persisted with the card")


def test_quote_schema_and_persist() -> None:
    schema = (ROOT / "stream" / "sql" / "schema.sql").read_text(encoding="utf-8")
    for col in ("sale_quote", "sale_quote_ok", "sale_quote_t", "prices"):
        assert f"    {col} " in schema, col
        assert any(f"ADD COLUMN IF NOT EXISTS {col} " in s for s in common.SCHEMA_UPDATES), col
    conn = FakeConn()
    common._SCHEMA_DONE.clear()
    prices = [{"value": 199000, "what": "giá live"}]
    result = {"stream_id": "s", "product": "m01", "version": 1,
              "card": {"name": "son", "sale_price": 199000, "sale_quote": "giá một trăm chín chín k",
                       "sale_quote_ok": True, "sale_quote_t": 12.0, "prices": prices}}
    j3_product.persist_product_result_pg(conn, result)
    sql, params = [(q, p) for q, p in conn.log if q.startswith("INSERT INTO cards")][0]
    assert "sale_quote_ok" in sql and "prices" in sql, sql
    assert params[12:15] == ("giá một trăm chín chín k", True, 12.0), params
    assert json.loads(params[15]) == prices, params
    print("  [PASS] cards.sale_quote / sale_quote_ok / sale_quote_t / prices in schema, updates and the cards row")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    test_with_claim_sources()
    test_quote_check()
    test_schema_and_persist()
    test_quote_schema_and_persist()
    print("ALL CLAIM SOURCE TESTS PASSED")
