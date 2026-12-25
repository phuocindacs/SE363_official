"""Danh mục sản phẩm của shop, đưa kèm khi LLM làm thẻ món để tên món đúng hơn (26/12, mặc định tắt).

Chữ ASR hay méo tên hãng, tên dòng, nên LLM phải đoán tên. Có danh mục của kênh thì LLM chọn trong đó; món không có trong
danh mục vẫn đặt tên theo lời host. Danh mục nằm ở bảng `shop_products` theo kênh (stream/shop_catalog.py nạp vào), nên
phiên sau của cùng kênh dùng lại được.

Giá trong danh mục không đưa cho LLM: giá trên trang shop khác giá chốt trong live, đưa vào thì LLM dễ chép nhầm.
"""
from __future__ import annotations

import re
import unicodedata

LIMIT = 40  # danh mục dài hơn thì chỉ gửi các món gần lời host nhất

NOTE = """\
Danh mục sản phẩm của shop (tên chính thức, chỉ để nhận đúng tên món; đây không phải lời host):
{rows}
Danh mục có thể thiếu món mới hay combo, nên món không có trong danh mục là chuyện bình thường. Chỉ chọn một dòng khi đúng \
loại hàng VÀ host có nói ít nhất một đặc điểm riêng của dòng đó (tên dòng, thành phần, đối tượng dùng, kiểu dáng), và host \
không nói điều gì trái với dòng đó. Chỉ giống công dụng thì chưa đủ. Khi chọn được: name viết theo tên trong danh mục (gọn \
lại, bỏ chữ quảng cáo), thêm dung tích, combo hay quà mà host có nói, và thêm trường "ma_dm": số dòng đó. Không chọn được: \
đặt tên theo lời host như bình thường và "ma_dm": null. Số dòng ở đây không phải mã giỏ hàng host đọc. Không lấy giá hay \
công dụng từ danh mục.

"""


def fold(s: str) -> str:
    s = unicodedata.normalize("NFD", (s or "").lower().replace("đ", "d"))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", s).split())


def short(title: str) -> str:
    """Tên món trên shop bỏ nhãn chạy khuyến mãi ([FlashSale], |ĐỘC QUYỀN|) và phần mô tả nối sau dung tích."""
    t = " ".join(re.sub(r"\[[^\]]*\]|\|[^|]*\|", " ", title or "").split())
    m = re.search(r"(?<=\d)\s?(?:ml|gr?|kg|l)(?=[.,;_])|(?<=\S{2})(?=[.;_]\s?\D)", t, re.I)
    if m and m.end() >= 25:
        t = t[:m.end()]
    return t[:130].strip(" .,;-_") or " ".join((title or "").split())[:130]


def distinct(rows: list[dict], pinned: list[str] | None = None) -> list[dict]:
    """Shop hay đăng một món nhiều lần để chạy khuyến mãi: mỗi tên giữ một tin, ưu tiên tin đang ghim trong phiên."""
    pins, out = {str(p) for p in pinned or []}, {}
    for r in rows:
        k = fold(short(r["title"]))
        if k not in out or (str(r.get("product_id")) in pins and str(out[k].get("product_id")) not in pins):
            out[k] = r
    return list(out.values())


def shortlist(rows: list[dict], lines: list[str], pinned: list[str] | None = None, limit: int = LIMIT) -> list[dict]:
    """Bỏ tin trùng tên. Danh mục ngắn thì giữ nguyên. Dài hơn `limit` thì lấy món đang ghim trước, rồi tới các món có nhiều chữ hiếm trùng
    lời host nhất (chữ có trong nhiều tên món thì ít điểm)."""
    rows = distinct(rows, pinned)
    if len(rows) <= limit:
        return rows
    names = [set(fold(short(r["title"])).split()) for r in rows]
    freq: dict[str, int] = {}
    for ws in names:
        for w in ws:
            freq[w] = freq.get(w, 0) + 1
    said = set(fold(" ".join(lines)).split())
    pins = {str(p) for p in pinned or []}
    order = sorted(range(len(rows)), key=lambda i: (str(rows[i].get("product_id")) not in pins,
                                                    -sum(1 / freq[w] for w in names[i] & said), i))
    return [rows[i] for i in order[:limit]]


def note(rows: list[dict]) -> str:
    """Đoạn chèn vào lời nhắn của thẻ món; không có danh mục thì rỗng (lời nhắn giữ nguyên từng chữ)."""
    if not rows:
        return ""
    return NOTE.format(rows="\n".join(f"{i}. {short(r['title'])}" for i, r in enumerate(rows, 1)))


def matched(ma_dm, rows: list[dict]) -> dict:
    """Số dòng LLM trả về -> {product_id, title, price, list_price}; số lạ hay trống thì {}."""
    try:
        i = int(ma_dm)
    except (TypeError, ValueError):
        return {}
    if isinstance(ma_dm, bool) or not 1 <= i <= len(rows):
        return {}
    r = rows[i - 1]
    return {k: r.get(k) for k in ("product_id", "title", "price", "list_price")}
