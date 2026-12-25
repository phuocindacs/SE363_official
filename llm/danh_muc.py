"""Danh mục sản phẩm của shop, đưa kèm khi LLM làm thẻ món để tên món đúng hơn (26/12, mặc định tắt).

Chữ ASR hay méo tên hãng, tên dòng, nên LLM phải đoán tên. Có danh mục của kênh thì LLM ghi tên theo lời host trước, rồi mới
chọn dòng khớp; không khớp dòng nào thì thẻ giữ tên theo lời host, nên danh mục thiếu món cũng không làm sai tên. Danh mục nằm ở bảng `shop_products` theo kênh (stream/shop_catalog.py nạp vào), nên
phiên sau của cùng kênh dùng lại được.

Giá trong danh mục không đưa cho LLM: giá trên trang shop khác giá chốt trong live, đưa vào thì LLM dễ chép nhầm.
"""
from __future__ import annotations

import re
import unicodedata

LIMIT = 40  # danh mục dài hơn thì chỉ gửi các món gần lời host nhất

NOTE = """\
Danh mục sản phẩm của shop (tên chính thức; đây không phải lời host, và có thể thiếu món):
{rows}
Cách dùng danh mục: trước hết ghi "name" theo lời host, đúng như khi không có danh mục. Sau đó thêm hai trường vào cuối json:
- "ma_dm": số dòng của đúng sản phẩm host đang bán, hoặc null. Chỉ ghi số khi cùng loại hàng, host có nói một đặc điểm riêng \
của dòng đó (tên dòng, thành phần, đối tượng dùng, kiểu dáng), và không điều gì host nói trái với dòng đó (khác nồng độ, khác \
thành phần chính, khác loại da là trái). Chỉ giống công dụng thì chưa đủ. Phân vân giữa hai dòng, hoặc chỉ "gần giống", thì null. \
Dòng combo, bộ chỉ chọn khi host bán gộp các thứ đó với một giá; bán món lẻ có quà tặng kèm thì chọn dòng món lẻ. \
Không rõ dung tích thì vẫn chọn được. Số dòng không phải mã giỏ hàng host đọc.
- "name_dm": khi có ma_dm thì ghi tên theo danh mục, gọn lại, thêm dung tích, combo hay quà mà host có nói; không thì "".
Không lấy giá hay công dụng từ danh mục.

"""
SIZE = re.compile(r"\(?\b\d+(?:[.,]\d+)?\s?(?:ml|gr?|kg|l)\b\)?", re.I)


COMBO = re.compile(r"^(?:combo|bộ|set|cặp)\b|\bcombo\b", re.I)  # shop bán nhiều thứ thành một món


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


def size(title: str) -> str:
    """Dung tích trong tên món; combo thì "" vì dung tích là của từng thứ bên trong."""
    m = None if COMBO.search(short(title)) else SIZE.search(short(title))
    return re.sub(r"[()\s]", "", m[0]).lower() if m else ""


def groups(rows: list[dict]) -> list[dict]:
    """Các dung tích của một sản phẩm thành một dòng: [{title (bỏ dung tích), rows}], giữ thứ tự gặp đầu tiên. Combo
    luôn là một dòng riêng, tên giữ nguyên."""
    out: dict[str, dict] = {}
    for r in rows:
        t = short(r["title"])
        if not COMBO.search(t):
            t = " ".join(SIZE.sub(" ", t).split()).strip(" .,;-_") or t
        out.setdefault(fold(t), {"title": t, "rows": []})["rows"].append(r)
    return list(out.values())


def shortlist(rows: list[dict], lines: list[str], pinned: list[str] | None = None, limit: int = LIMIT) -> list[dict]:
    """Danh mục -> các dòng gửi cho LLM (groups). Dài hơn `limit` thì lấy sản phẩm đang ghim trước, rồi tới các sản phẩm có
    nhiều chữ hiếm trùng lời host nhất (chữ có trong nhiều tên thì ít điểm)."""
    gs = groups(distinct(rows, pinned))
    if len(gs) <= limit:
        return gs
    names = [set(fold(g["title"]).split()) for g in gs]
    freq: dict[str, int] = {}
    for ws in names:
        for w in ws:
            freq[w] = freq.get(w, 0) + 1
    said = set(fold(" ".join(lines)).split())
    pins = {str(p) for p in pinned or []}
    order = sorted(range(len(gs)), key=lambda i: (not any(str(r.get("product_id")) in pins for r in gs[i]["rows"]),
                                                  -sum(1 / freq[w] for w in names[i] & said), i))
    return [gs[i] for i in order[:limit]]


def note(gs: list[dict]) -> str:
    """Đoạn chèn vào lời nhắn của thẻ món; không có danh mục thì rỗng (lời nhắn giữ nguyên từng chữ)."""
    def line(g):
        s = [x for x in dict.fromkeys(size(r["title"]) for r in g["rows"]) if x]
        return g["title"] + (f" ({', '.join(s)})" if s else "")
    return NOTE.format(rows="\n".join(f"{i}. {line(g)}" for i, g in enumerate(gs, 1))) if gs else ""


def apply(card: dict, gs: list[dict], pinned: list[str] | None = None) -> dict:
    """Đổi card["name"] sang tên theo danh mục khi LLM khớp được một dòng; không khớp thì giữ tên theo lời host. Trả về
    phần lưu ở cards.catalog: {title, host_name, và product_id, price, list_price nếu biết đúng dung tích} hoặc {}."""
    no, name = card.pop("ma_dm", None), " ".join(str(card.pop("name_dm", None) or "").split())
    if isinstance(no, bool) or not str(no).strip().isdigit() or not 1 <= int(no) <= len(gs):
        return {}
    g, pins = gs[int(no) - 1], {str(p) for p in pinned or []}
    said = {re.sub(r"[()\s]", "", m).lower() for m in SIZE.findall(name)}
    known = {size(r["title"]) for r in g["rows"]} - {""}
    if said and known and not said & known:  # host bán chai 400ml mà dòng này chỉ có 295ml: không phải món đó
        return {}
    rows = g["rows"] if len(g["rows"]) == 1 else (
        [r for r in g["rows"] if size(r["title"]) and size(r["title"]) in re.sub(r"\s", "", name.lower())]
        or [r for r in g["rows"] if str(r.get("product_id")) in pins])
    out = {"title": g["title"], "host_name": card.get("name") or ""}
    if len(rows) == 1:
        out.update({k: rows[0].get(k) for k in ("product_id", "price", "list_price")})
    card["name"] = name or g["title"]
    return out
