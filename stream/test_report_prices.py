"""Tests for the price levels in stream/report_html (17/12): under the sale price, each product lists every price the
host said (card v7 `prices`), as what the host said, not as more final prices; a product with no such list, or with
only its sale price in it, shows its price as before.

    python stream/test_report_prices.py      # last line must be OK
"""
import inspect
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_html as R  # noqa: E402

B3 = [{"gia": 2000000, "loai": "goc", "cau": "[23:28] các bác sĩ da liễu đang định giá em này là hai triệu đồng"},
      {"gia": 990000, "loai": "chot", "cau": "[24:16] combo số ba là chín trăm chín mươi nghìn"},
      {"gia": 742000, "loai": "voucher", "cau": "[24:23] chị mà săn về mức giá là bảy trăm bốn hai"},
      {"gia": 742000, "loai": "voucher", "cau": "[24:23] chị mà săn về mức giá là bảy trăm bốn hai"}]


def product(code, **kw):
    p = {"product": code, "name": f"món {code}", "seg_name": "", "brand": "", "category": "", "sale_price": None,
         "list_price": None, "sale_quote": "", "sale_quote_ok": None, "sale_quote_t": None, "price_hint": "",
         "claims": [], "claim_sources": [], "clips": [], "runs": [[10.0, 100.0]], "sold_s": 90.0, "first_t": 10.0,
         "viewers_avg": None, "prices": None}
    p.update(kw)
    return p


def section(page, code):
    part = page.split(f"<section class='prod' id='{code}'>", 1)[1]
    return part.split("</section>", 1)[0]


def main():
    assert "c.prices" in inspect.getsource(R.load)
    print("  [PASS] load() reads the card's prices")

    prods = [product("m01", sale_price=990000, list_price=2000000, prices=B3,
                     sale_quote="[24:16] combo số ba là chín trăm chín mươi nghìn", sale_quote_ok=True,
                     sale_quote_t=1456.0),
             product("m02", sale_price=125000, prices=[{"gia": 125000, "loai": "chot", "cau": "[49:55] còn 125k"}]),
             product("m03", sale_price=199000),
             product("m04", price_hint="khoảng ba trăm mấy",
                     prices=[{"gia": None, "loai": "uoc_chung", "cau": "[05:10] tầm ba trăm mấy <b>thôi</b>"}])]
    d = {"sid": "room", "session": {"channel": "shop", "source": "replay"}, "products": prods, "sentences": [],
         "comments": [], "viewers": [], "llm": []}
    page = R.render(d, lambda f: "", thumbs=False)

    s1 = section(page, "m01")
    assert "Các mức giá host nói" in s1 and "giá bán ở trên" in s1, s1
    assert s1.count("<li>") == 3, s1  # the repeated 742k line is listed once
    for txt in ("2.000.000đ", "990.000đ", "742.000đ", "giá gốc", "giá chốt", "sau voucher / tùy tài khoản", "24:23",
                "chị mà săn về mức giá là bảy trăm bốn hai"):
        assert txt in s1, txt
    assert "[24:23]" not in s1, "the time goes in its own span, not inside the quote"
    assert s1.index("class='price'") < s1.index("Các mức giá host nói"), "sale price first, then the levels"
    print("  [PASS] sale price first, then every price the host said, kind and words, repeats listed once")

    assert "Các mức giá host nói" not in section(page, "m02")
    assert "Các mức giá host nói" not in section(page, "m03") and "199.000đ" in section(page, "m03")
    print("  [PASS] no list when it adds nothing (only the sale price) or the card has none: price shown as before")

    s4 = section(page, "m04")
    assert "Chưa có giá chắc" in s4 and "không rõ số" in s4 and "ước chừng" in s4, s4
    assert "giá bán ở trên" not in s4, "no sale price: the note does not point at one"
    assert "<b>thôi</b>" not in s4 and "&lt;b&gt;thôi&lt;/b&gt;" in s4, s4
    print("  [PASS] no sale price: the hint and the levels, host words escaped")

    assert R.price_levels({"prices": '[{"gia": "742000", "loai": "voucher", "cau": ""}, "x", {"loai": "khac"}]',
                           "sale_price": 990000}) == [{"gia": "742000", "loai": "voucher", "cau": ""}]
    print("  [PASS] prices as a JSON string, malformed entries skipped")
    print("OK")


if __name__ == "__main__":
    main()
