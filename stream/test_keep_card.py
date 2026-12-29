"""Tests for keeping a product's card when the room ends (29/12). 0 API calls, no Postgres, no Kafka.

    python stream/test_keep_card.py      # last line must be OK
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "stream"), str(ROOT / "stream" / "jobs")]
import j3_product as j3  # noqa: E402

TEXT = {i: f"kem dưỡng này cấp ẩm cho da khô rất tốt nha mọi người câu {c}" for i, c in enumerate("abcdefghijklmnop")}
CFG = {"prompt": "v7", "provider": "kaggle", "model": "google/gemini-3-flash-preview"}


class Gate:
    """Answers the card with `card` and counts the calls of each job."""
    def __init__(self, card: dict):
        self.card, self.jobs = card, []

    def call(self, _args, _key, _body, *, job="", stream_id=""):
        self.jobs.append(job)
        return {"choices": [{"message": {"content": json.dumps(self.card if job == "card" else {}, ensure_ascii=False)}}]}


def run(gate: Gate, event: str, a: int, b: int, version: int = 1, text: dict | None = None, **ctx) -> dict:
    t = {**TEXT, **(text or {})}
    utts = [{"utt_id": f"s{i:04d}", "start": i * 5.0, "end": i * 5.0 + 5} for i in t]
    ev = {"stream_id": "room", "product": "m01", "version": version, "event": event, "name": "kem dưỡng",
          "segments": [[f"s{a:04d}", f"s{b:04d}"]]}
    c = {"utts": utts, "text": {f"s{i:04d}": x for i, x in t.items()}, "pb_probs": {}, "shop": "x", **ctx}
    return j3.process_product_event(ev, c, gate=gate, card_cfg=CFG, clip_cfg={"prompt": "clip_j2"})


def cards(gate: Gate) -> int:
    return gate.jobs.count("card")


CARD = {"name": "kem dưỡng ẩm", "brand": "", "category": "my_pham", "sale_price": None, "claims": ["cấp ẩm cho da khô"]}
PRICED = {**CARD, "sale_price": 199000, "sale_quote": "chốt một chín chín cho em nha"}
LISTED = {**CARD, "prices": [{"gia": 350000, "loai": "goc", "cau": "giá ngoài là ba trăm rưỡi"}]}


def test_small_change_keeps_card() -> None:
    j3._LAST_CARDS.clear()
    g = Gate(CARD)
    first = run(g, "close", 0, 9)
    last = run(g, "final", 0, 11)
    assert cards(g) == 1 and last["card"]["name"] == first["card"]["name"] == "kem dưỡng ẩm"
    assert last["card"]["claim_sources"] and not j3._LAST_CARDS  # checks by code ran again, nothing left in memory


def test_asks_again() -> None:
    price = {8: "chốt một chín chín cho em nha"}
    for why, card, close, final, text in (
            ("less than 2/3 in common", CARD, (0, 5), (0, 9), {}),
            ("an added sentence says a price", CARD, (0, 9), (0, 10), {10: "còn một tám tám thôi nha"}),
            ("the quoted price is gone", PRICED, (0, 8), (0, 7), price),
            ("a listed price left with its sentence", LISTED, (0, 9), (0, 8), {9: "giá ngoài là ba trăm rưỡi"})):
        j3._LAST_CARDS.clear()
        g = Gate(card)
        run(g, "close", *close, text=text)
        run(g, "final", *final, text=text)
        assert cards(g) == 2, why
    j3._LAST_CARDS.clear()  # the price sentence is still there: kept, and the quote is found again
    g = Gate(PRICED)
    run(g, "close", 0, 9, text=price)
    assert run(g, "final", 0, 8, text=price)["card"]["sale_quote_ok"] is True and cards(g) == 1


def test_only_at_the_end_of_the_same_version() -> None:
    j3._LAST_CARDS.clear()
    g = Gate(CARD)
    run(g, "close", 0, 9)
    run(g, "close", 0, 10, version=2)  # the host came back to the product during the live: new card as before
    assert cards(g) == 2
    run(g, "final", 0, 10, version=3)  # still open when the room ended, never had a card for this version
    assert cards(g) == 3
    j3._LAST_CARDS.clear()  # J3 restarted
    run(g, "final", 0, 10, version=2)
    assert cards(g) == 4


def test_catalog_row_of_the_kept_card() -> None:
    """The card points at a row number of the list it was asked with, so that list is kept with it."""
    j3._LAST_CARDS.clear()
    rows = [{"product_id": "1", "title": "Kem dưỡng ẩm A"}, {"product_id": "2", "title": "Kem dưỡng ẩm B"}]
    g = Gate({**CARD, "ma_dm": 2, "name_dm": "Kem dưỡng ẩm B"})
    first = run(g, "close", 0, 9, catalog=rows)
    last = run(g, "final", 0, 10, catalog=rows[::-1])
    assert cards(g) == 1 and first["catalog"] == last["catalog"] and last["card"]["name"] == "Kem dưỡng ẩm B"


def test_money() -> None:
    for x in ("còn một tám tám", "chị mua bốn lẻ năm", "hai củ rưỡi", "chín mươi chín ca", "199k", "voucher nè"):
        assert j3.MONEY.search(x), x
    for x in ("mẫu số bảy có che tên sản phẩm nha", "da dầu mụn chọn mã sáu"):
        assert not j3.MONEY.search(x), x


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"  [PASS] {name}")
    print("OK")
