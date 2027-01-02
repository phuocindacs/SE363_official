"""Tests for the itemize pass (18/12): J3 lists every item the host sold in a product's segment (`llm/khai_mon.py`,
prompt khai_v6, job `itemize`), stores it in `cards.items`, and the HTML report and the room page show it under the card.

A made-up room (no real host words) and LLM answers written in advance: 0 API calls, no Postgres.

    python stream/test_khai_mon.py      # last line must be OK
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
sys.path.insert(0, str(ROOT / "stream" / "jobs"))
import common  # noqa: E402
import j3_product  # noqa: E402
import llm_gate  # noqa: E402
import report_html as R  # noqa: E402

common.ensure_repo_paths()
import card  # noqa: E402
import khai_mon  # noqa: E402

# sha256 of the prompt measured on 18/12 (docs: dev 12/19, held-out test 4/5 merged products named in place)
V6_SHA256 = "e4cccbd4a2ce5d1709b84721938bc7581621ec5c55d264511ac92efafdf85aa8"

SID = "tt_shopthu_20261218_0900"
TEXTS = [
    "chào cả nhà, hôm nay em lên áo gió mã một nha",
    "áo gió hai lớp chống nước, mặc đi mưa thoải mái",
    "áo gió mã một giá ba trăm chín chín cả nhà ơi",
    "chốt đơn áo gió mã một nha",
    "rồi giờ em lên áo khoác dù mã hai cho các chị",
    "áo khoác dù mã hai có mũ tháo rời được",
    "mã hai hôm nay còn hai trăm năm chín thôi",
    "anh nào hỏi quần jeans thì em lên luôn quần jeans mã năm",
    "quần jeans mã năm màu xanh, ống suông, size từ hai tám tới ba hai",
    "quần jeans mã năm giá hai trăm chín chín",
    "quay lại áo khoác dù mã hai, size m với size l còn nhiều",
    "chốt áo khoác dù mã hai nha",
]
UTTS = [{"utt_id": f"s{i + 1:04d}", "start": 10.0 * i, "end": 10.0 * i + 9.0} for i in range(len(TEXTS))]
LABELS = ["m01"] * 4 + ["m02"] * 8
NAMES = {"m01": "Áo gió mã 1", "m02": "Áo khoác dù mã 2"}

ITEMIZE_ANSWER = "```json\n" + json.dumps({"items": [
    {"ten": "Áo khoác dù mã 2", "loai": "mon_chinh", "ban": "gia", "cau_dau": "s0005",
     "trich": "giờ em lên áo khoác dù mã hai"},
    {"ten": "Quần jeans mã 5 màu xanh", "loai": "mon_rieng", "ban": "gia", "cau_dau": "s9999",
     "trich": "quần jeans mã năm màu xanh, ống suông"},
    {"ten": "Áo khoác dù size M, L", "loai": "bien_the", "ban": "gioi_thieu", "cau_dau": "",
     "trich": "câu này host không hề nói"},
    {"loai": "qua_tang", "cau_dau": "s0006"},
]}, ensure_ascii=False) + "\n```"
CARD_ANSWER = json.dumps({"name": "Áo khoác dù mã 2", "brand": "", "category": "thoi_trang", "list_price": None,
                          "sale_price": 259000, "claims": ["có mũ tháo rời được"], "price_hint": "",
                          "price_time": "01:00", "sale_quote": "[01:00] mã hai hôm nay còn hai trăm năm chín thôi",
                          "prices": [{"gia": 259000, "loai": "chot",
                                      "cau": "[01:00] mã hai hôm nay còn hai trăm năm chín thôi"}]},
                         ensure_ascii=False)
CARD_CFG = {"provider": "kaggle", "model": "google/gemini-3-flash-preview", "prompt": "v7", "max_tokens": 32768}
CLIP_CFG = {"provider": "kaggle", "model": "google/gemini-3-flash-preview", "prompt": "clip_j2", "thinking": "minimal"}
ITEMIZE_CFG = dict(common.DEFAULT_REGISTRY[("prompt", "itemize")]["params"])


def check(cond, msg):
    assert cond, msg


def make_gate(fail_itemize=False):
    bodies = []

    def mock_call(_args, _key, body):
        bodies.append(body)
        system = body["messages"][0]["content"] if body["messages"][0]["role"] == "system" else ""
        if system == khai_mon.SYSTEM:
            if fail_itemize:
                raise RuntimeError("proxy down")
            content = ITEMIZE_ANSWER
        elif "Lời host khi bán món này" in body["messages"][-1]["content"]:  # card.user_message
            content = CARD_ANSWER
        else:
            content = "{}"
        return {"choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20}}

    return llm_gate.LLMGate(call_fn=mock_call, key_fn=lambda _a: "dummy", fallbacks={}), bodies


def run_j3(flag, fail_itemize=False):
    os.environ["LIVECLIP_ITEMIZE"] = flag
    gate, bodies = make_gate(fail_itemize)
    ctx = {"shop": "shopthu", "utts": UTTS, "text": {u["utt_id"]: t for u, t in zip(UTTS, TEXTS)}, "pb_probs": {},
           "prod_labels": LABELS, "comments_tv": [], "pin_times": [], "viewers": [], "prod_names": NAMES}
    ev = {"stream_id": SID, "event": "final", "product": "m02", "version": 1, "name": NAMES["m02"],
          "segments": [["s0005", "s0012"]]}
    res = j3_product.process_product_event(ev, ctx, gate=gate, card_cfg=CARD_CFG, clip_cfg=CLIP_CFG,
                                           itemize_cfg=ITEMIZE_CFG)
    return res, gate, bodies


class FakeCursor:
    def __init__(self, log, rows=None):
        self.log, self.rows, self._last = log, rows or {}, ""

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        self.log.append((sql, params))
        self._last = sql

    def _pick(self):
        for key, val in self.rows.items():
            if key in self._last:
                return val
        return []

    def fetchall(self):
        return list(self._pick())

    def fetchone(self):
        rows = self._pick()
        return rows[0] if rows else None


class FakeConn:
    def __init__(self, rows=None):
        self.log, self.rows = [], rows or {}

    def cursor(self):
        return FakeCursor(self.log, self.rows)

    def commit(self):
        pass


def test_prompt_and_message():
    check(hashlib.sha256(khai_mon.SYSTEM.encode()).hexdigest() == V6_SHA256, "prompt must stay the measured v6")
    check(khai_mon.PROMPT_VERSION == "khai_v6" and khai_mon.THINKING == "minimal" and khai_mon.MAX_TOKENS == 8192,
          "v6: thinking minimal, 8192 tokens")
    lines = [khai_mon.line("s0005", 40.0, "rồi giờ em lên áo khoác"), khai_mon.line("s0006", 3725.0, "có mũ")]
    check(lines == [f"s0005 [{card.mmss(40.0)}] rồi giờ em lên áo khoác", f"s0006 [{card.mmss(3725.0)}] có mũ"], lines)
    msg = khai_mon.user_message(lines, ["Áo gió mã 1", "Quần short"])
    check(msg == ("Các món đã bán ở các đoạn trước trong buổi (host quay lại món nào thì ghi đúng tên đó):\n"
                  "- Áo gió mã 1\n- Quần short\n\nLời host trong đoạn (mã câu, mốc giờ, lời):\n" + "\n".join(lines)),
          msg)
    check(khai_mon.user_message(lines, []) == "Lời host trong đoạn (mã câu, mốc giờ, lời):\n" + "\n".join(lines),
          "no earlier products: no list")
    many = [f"món {i}" for i in range(30)]
    check(khai_mon.user_message(lines, many).count("\n- ") == khai_mon.MAX_PREV and "món 29" in
          khai_mon.user_message(lines, many) and "- món 9\n" not in khai_mon.user_message(lines, many),
          "only the last MAX_PREV names")
    labels = ["m01", "m01", None, "m02", "m03", "m02"]
    names = {"m01": "một", "m02": "hai", "m03": "ba"}
    check(khai_mon.prev_names(labels, "m03", names) == ["một", "hai"], "products first seen before, in order")
    check(khai_mon.prev_names(labels, "m01", names) == [] and khai_mon.prev_names(labels, "m09", names) == [],
          "first product or unknown code: none")
    print("  [PASS] prompt is the measured v6 (sha256), message: earlier product names then 'id [time] words'")


def test_itemize_provider_follows_card():
    """21/12: LIVECLIP_ITEMIZE_PROVIDER empty -> the card's account (a live room failed auth on the default "kaggle")."""
    import importlib
    keep = {k: os.environ.get(k) for k in ("LIVECLIP_ITEMIZE_PROVIDER", "LIVECLIP_CARD_PROVIDER")}
    try:
        for item, card_p, want in (("", "kaggle2", "kaggle2"), ("kaggle3", "kaggle2", "kaggle3"), ("", "", "kaggle")):
            os.environ["LIVECLIP_ITEMIZE_PROVIDER"], os.environ["LIVECLIP_CARD_PROVIDER"] = item, card_p
            got = importlib.reload(common).DEFAULT_REGISTRY[("prompt", "itemize")]["params"]["provider"]
            check(got == want, (item, card_p, got))
            # 23/12: a new database has a row that says "kaggle"; the account must still follow the env
            row = {"params": {"provider": "kaggle", "model": "m"}}
            got = common._apply_env("prompt", "itemize", row)["params"]["provider"]
            check(got == want, ("registry row", item, card_p, got))
    finally:
        for k, v in keep.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v
        importlib.reload(common)
    print("  [PASS] itemize provider: own env, else the card's account, else kaggle")


def test_parse_and_ground():
    items = khai_mon.parse_items(ITEMIZE_ANSWER)
    check(items is not None and len(items) == 3, items)
    check(khai_mon.parse_items("không có json") is None and khai_mon.parse_items('{"x": []}') is None
          and khai_mon.parse_items('{"items": [') is None, "unreadable answers give None")
    texts = {u["utt_id"]: t for u, t in zip(UTTS, TEXTS)}
    mine = list(range(4, 12))
    g = khai_mon.ground(items, UTTS, texts, mine)
    check([x["utt_id"] for x in g] == ["s0005", "s0009", None], g)
    check([x["t"] for x in g] == [40.0, 80.0, None], g)
    check([x["trich_ok"] for x in g] == [True, True, False], g)
    check([x["loai"] for x in g] == ["mon_chinh", "mon_rieng", "bien_the"], g)
    check(khai_mon.ground([{"ten": "x", "loai": "so_sanh"}], UTTS, texts, mine)[0]["loai"] == "khac"
          and khai_mon.ground([{"ten": "x"}], UTTS, texts, mine)[0]["trich_ok"] is None, "unknown kind, no quote")
    check(khai_mon.worth_showing(g) and khai_mon.worth_showing([{"loai": "mon_rieng"}])
          and not khai_mon.worth_showing([{"loai": "mon_chinh"}]) and not khai_mon.worth_showing([]),
          "show 2+ items or a separate product")
    print("  [PASS] answer parsed (fenced json, nameless item dropped); sentence by id, else by quote; quote checked")


def test_j3_itemize():
    res, gate, bodies = run_j3("1")
    items = res["items"]
    check([x["ten"] for x in items] == ["Áo khoác dù mã 2", "Quần jeans mã 5 màu xanh", "Áo khoác dù size M, L"],
          items)
    check(res["card"].get("name") == "Áo khoác dù mã 2" and res["items_model"] == ITEMIZE_CFG["model"], res["card"])
    it_bodies = [b for b in bodies if b["messages"][0]["content"] == khai_mon.SYSTEM]
    check(len(it_bodies) == 1, f"{len(it_bodies)} itemize calls")
    user = it_bodies[0]["messages"][1]["content"]
    check("- Áo gió mã 1\n" in user and "- Áo khoác dù mã 2" not in user, "earlier product names only")
    check(f"s0009 [{card.mmss(80.0)}] {TEXTS[8]}" in user and "s0004" not in user, "only this product's sentences")
    check(it_bodies[0]["max_tokens"] == 8192, it_bodies[0]["max_tokens"])
    check(any(r["job"] == "itemize" and not r.get("error") for r in gate.records), gate.records)
    print("  [PASS] LIVECLIP_ITEMIZE=1: one itemize call (job itemize, earlier names, this product's lines), "
          "items grounded")

    res0, gate0, bodies0 = run_j3("0")
    check(res0["items"] == [] and not any(b["messages"][0]["content"] == khai_mon.SYSTEM for b in bodies0),
          "off: no call")
    check(res0["card"] == res["card"] and res0["clips"] == res["clips"], "the card and clips do not depend on it")
    os.environ.pop("LIVECLIP_ITEMIZE", None)
    check(not j3_product.itemize_enabled(), "off by default")
    print("  [PASS] LIVECLIP_ITEMIZE=0 or unset: no itemize call, same card and clips")

    resf, _, _ = run_j3("1", fail_itemize=True)
    check(resf["items"] == [] and resf["card"] == res["card"] and resf["clips"] == res["clips"], resf["items"])
    print("  [PASS] itemize call fails: no items, card and clips unchanged")
    os.environ.pop("LIVECLIP_ITEMIZE", None)
    return res


def test_persist_and_load(res):
    check(any("cards ADD COLUMN IF NOT EXISTS items JSONB" in s for s in common.SCHEMA_UPDATES), "ALTER for items")
    schema = (ROOT / "stream" / "sql" / "schema.sql").read_text(encoding="utf-8")
    check("items           JSONB NOT NULL DEFAULT '[]'::jsonb" in schema and "'itemize', 'khai_v6_minimal'" in schema,
          "schema.sql has the column and the registry row")
    check(common.DEFAULT_REGISTRY[("prompt", "itemize")]["params"]["prompt"] == "khai_v6"
          and ("prompt", "itemize") in common.ENV_OVERRIDES, "registry default and env override")
    conn = FakeConn()
    j3_product.persist_product_result_pg(conn, res)
    ins = [(s, p) for s, p in conn.log if s.startswith("INSERT INTO cards")]
    check(len(ins) == 1, ins)
    sql, params = ins[0]
    check("items" in sql and "items=EXCLUDED.items" in sql and sql.count("%s") == len(params), sql)
    check(json.loads(params[-3]) == res["items"], params[-3])
    rows = {"FROM sessions": [("shopthu", None)], "FROM sentences": [],
            "FROM products": [("m01", "Áo gió mã 1", "closed"), ("m02", "", "open"), ("m03", "bỏ", "dropped")],
            "FROM raw_events": []}
    ctx = j3_product.load_session_ctx_pg(FakeConn(rows), SID)
    check(ctx["prod_names"] == {"m01": "Áo gió mã 1", "m02": ""}, ctx["prod_names"])
    print("  [PASS] cards.items written with the card; schema, registry row; room product names read for the prompt")


def product(code, **kw):
    p = {"product": code, "name": f"món {code}", "seg_name": "", "brand": "", "category": "", "sale_price": None,
         "list_price": None, "sale_quote": "", "sale_quote_ok": None, "sale_quote_t": None, "price_hint": "",
         "claims": [], "claim_sources": [], "clips": [], "runs": [[10.0, 100.0]], "sold_s": 90.0, "first_t": 10.0,
         "viewers_avg": None, "prices": None, "items": None}
    p.update(kw)
    return p


def section(page, code):
    return page.split(f"<section class='prod' id='{code}'>", 1)[1].split("</section>", 1)[0]


def test_report(res):
    check("c.items" in inspect.getsource(R.load) and R.JOB_VN.get("itemize"), "load() reads items, job named")
    mixed = [dict(x, trich="<b>đậm</b> " + x["trich"]) if x["loai"] == "mon_rieng" else x for x in res["items"]]
    prods = [product("m01", sale_price=259000, items=list(reversed(mixed))),
             product("m02", items=[{"ten": "Áo gió", "loai": "mon_chinh", "t": 5.0, "trich": "áo gió"}]),
             product("m03"),
             product("m04", items=json.dumps([{"ten": "Quần jeans mã 5", "loai": "mon_rieng", "t": 1530.0,
                                               "trich": "quần jeans mã năm", "trich_ok": True}, "x", {"loai": "combo"}],
                                              ensure_ascii=False))]
    d = {"sid": "room", "session": {"channel": "shop", "source": "replay"}, "products": prods, "sentences": [],
         "comments": [], "viewers": [], "llm": [{"job": "itemize", "calls": 4, "usd": 0.006, "errors": 0}]}
    page = R.render(d, lambda f: "", thumbs=False)
    s1 = section(page, "m01")
    check("Đoạn này host còn bán / nhắc" in s1 and s1.count("<li>") == 3, s1)
    check(s1.index("Áo khoác dù mã 2") < s1.index("Quần jeans mã 5 màu xanh") < s1.index("Áo khoác dù size M, L"),
          "items in the order the host started them, the one with no time last")
    for txt in ("món chính", "món riêng", "biến thể", "0:40", "1:20", "nghe lại", "&lt;b&gt;đậm&lt;/b&gt;"):
        check(txt in s1, txt)
    check("<b>đậm</b>" not in s1 and s1.count("nghe lại") == 1, "host words escaped; only the unfound quote flagged")
    check(s1.index("class='price'") < s1.index("Đoạn này host còn bán"), "under the card")
    check("Đoạn này host còn bán" not in section(page, "m02") and "Đoạn này host còn bán" not in section(page, "m03"),
          "a lone main item or no items: nothing shown")
    s4 = section(page, "m04")
    check("Quần jeans mã 5" in s4 and "25:30" in s4 and s4.count("<li>") == 1, s4)
    check("Khai món trong đoạn" in page and "Đoạn này host còn bán / nhắc: LLM đọc lại" in page, "appendix")
    page2 = R.render(dict(d, products=[product("m01")], llm=[]), lambda f: "", thumbs=False)
    check("Đoạn này host còn bán" not in page2, "no items anywhere: no appendix line")
    print("  [PASS] report: list under the card (2+ items or a separate product), time, kind, words escaped, "
          "JSON string; appendix line only when shown")


def test_page(res):
    """25/12: the room page gets the same list as the report, and nothing when there is nothing to add."""
    try:
        sys.path.insert(0, str(ROOT / "stream" / "api"))
        import server
    except ImportError as ex:
        print(f"  [SKIP] room page: {ex}")
        return
    row = {"version": 1, "status": "closed", "opened_t": 1.0}
    rows = [{**row, "product": "m01", "items": list(reversed(res["items"]))}, {**row, "product": "m02", "items": None},
            {**row, "product": "m03", "items": [{"ten": "Áo gió", "loai": "mon_chinh", "t": 5.0}]}]
    sqls, real = [], server.q
    server.q = lambda sql, *_a: sqls.append(sql) or (rows if "FROM products p" in sql else [])
    try:
        got = {p["product"]: p["items"] for p in server.products("room")}
    finally:
        server.q = real
    check("c.items" in sqls[0], "the page query reads items")
    check([x["ten"] for x in got["m01"]] == [x["ten"] for x in R.segment_items({"items": res["items"]})], got["m01"])
    check(len(got["m01"]) == 3 and got["m02"] == [] and got["m03"] == [], got)
    js = (ROOT / "stream" / "web" / "app.js").read_text(encoding="utf-8")
    kinds = js.split("const ITEM_KIND = {", 1)[1].split("}", 1)[0]
    check(all(k in kinds for k in khai_mon.KINDS if k not in ("mon_chinh", "mon_rieng")), "every kind has a name")
    print("  [PASS] room page: same items as the report, empty for a lone main item or no items")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    test_prompt_and_message()
    test_itemize_provider_follows_card()
    test_parse_and_ground()
    res = test_j3_itemize()
    test_persist_and_load(res)
    test_report(res)
    test_page(res)
    print("OK")


if __name__ == "__main__":
    main()
