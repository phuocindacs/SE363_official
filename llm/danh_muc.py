"""Ghép món host đang bán với danh mục sản phẩm của shop, để thẻ món có tên đúng (26/12, hai bước từ 2/1, mặc định tắt).

Chữ ASR hay méo tên hãng, tên dòng nên LLM làm thẻ phải đoán tên. Danh mục của kênh nằm ở bảng `shop_products`
(stream/shop_catalog.py nạp vào), phiên sau của cùng kênh dùng lại được. LLM làm thẻ KHÔNG thấy danh mục; sau khi có thẻ:
  1. `find`: danh mục dài hơn LIMIT dòng thì lấy các dòng gần tên trên thẻ nhất (BM25 + cụm ký tự + e5, trộn RRF);
  2. `PICK`: hỏi riêng một câu, trong các dòng đó có món này không. Không chắc thì null, thẻ giữ tên theo lời host;
  3. `SUGGEST`: chỉ khi câu trên trả null, hỏi dòng nào có thể là món đó, để chủ shop tự bấm chọn;
  4. `apply`, `suggest`: code kiểm số dòng và dung tích.
Hỏi riêng như vậy thì danh mục thiếu món ít làm sai tên hơn là đưa danh mục vào câu hỏi làm thẻ.

Giá trong danh mục không đưa cho LLM: giá trên trang shop khác giá chốt trong live, đưa vào thì LLM dễ chép nhầm.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Callable

import card

LIMIT = 40  # danh mục dài hơn thì chỉ gửi các dòng gần tên món nhất
MAX_SUGGEST = 3
THINKING = "minimal"
E5 = "intfloat/multilingual-e5-small"

PICK = """\
Bạn đối chiếu một món host đang bán trong livestream với danh mục sản phẩm của shop.
Danh mục thường THIẾU món: rất có thể món này không có trong danh mục. Khi đó trả lời null là đúng, chọn một dòng na ná là sai nặng.
Lời host do máy chép nên tên tiếng Anh hay bị méo thành âm tiếng Việt (ví dụ "mắc ét một" là "Max-S1").
Chỉ chọn một dòng khi đủ cả ba điều: cùng loại hàng; có một đặc điểm RIÊNG của dòng đó (tên dòng, thành phần, chất liệu, kiểu dáng) mà host có nói; không điều gì host nói trái với dòng đó (khác nồng độ, khác thành phần chính, khác chất liệu, khác đối tượng dùng).
Chỉ giống công dụng hay chỉ cùng loại hàng thì chưa đủ. Phân vân thì null. Dòng combo chỉ chọn khi host bán gộp các thứ đó. Khác dung tích hay số lượng trong combo thì vẫn là cùng sản phẩm. Số dòng không phải mã giỏ hàng host đọc.
Trả về json: {"rieng": "đặc điểm riêng host có nói, trích ngắn; không có thì để trống", "ma_dm": số dòng hoặc null, "name_dm": "tên theo danh mục, gọn lại, thêm dung tích, combo hay quà mà host có nói; không khớp thì để trống"}"""

SUGGEST = """\
Bạn đối chiếu một món host đang bán trong livestream với danh mục sản phẩm của shop.
Danh mục thường THIẾU món: rất có thể món này không có trong danh mục. Khi đó trả lời "khong" là đúng, ghép với một dòng na ná là sai nặng.
Lời host do máy chép nên tên tiếng Anh hay bị méo thành âm tiếng Việt (ví dụ "mắc ét một" là "Max-S1").
Làm theo thứ tự:
1. Bỏ các dòng khác loại hàng, và các dòng trái với điều host nói (khác hãng, khác tên dòng, khác nồng độ hay thành phần chính, khác chất liệu, khác công suất, khác đối tượng dùng).
2. Trong các dòng còn lại, tìm dòng có đặc điểm RIÊNG mà host có nói: tên hãng kèm tên dòng, thành phần, chất liệu, kiểu dáng, thông số. Chỉ giống công dụng hay chỉ cùng loại hàng thì chưa phải đặc điểm riêng.
3. Kết luận một trong bốn:
- "mot": đúng một dòng có đặc điểm riêng đó.
- "nhieu_ban": từ hai dòng trở lên cùng có đặc điểm riêng đó và chỉ khác nhau ở màu, mùi vị, size, dung tích, số lượng, túi refill hay cách đăng tin. Đó là các bản của cùng một sản phẩm, không phải phân vân: ghi hết các dòng đó, dòng giống lời host nhất đứng đầu.
- "phan_van": có dòng cùng loại hàng và không trái, nhưng host không nói điều gì đủ riêng để biết là sản phẩm nào. Ghi tối đa 3 dòng giống nhất.
- "khong": không dòng nào vừa cùng loại hàng vừa không trái.
Khác dung tích hay số lượng trong combo thì vẫn là cùng sản phẩm. Dòng combo gồm nhiều thứ khác nhau chỉ chọn khi host bán gộp các thứ đó. Số dòng không phải mã giỏ hàng host đọc.
Trả về json: {"rieng": "đặc điểm riêng host có nói, trích ngắn; không có thì để trống", "ket_luan": "mot" hoặc "nhieu_ban" hoặc "phan_van" hoặc "khong", "dong": [số dòng], "ten": "tên theo danh mục, gọn lại, phần chung của các bản nếu nhiều bản, thêm dung tích, combo hay quà mà host có nói; phan_van và khong thì để trống"}"""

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


# ---------------------------------------------------------------- tìm trong danh mục dài

GIFT = re.compile(r"[\s,(+\-–]*(?:\b(?:được |có )?tặng\b|\bkèm (?:theo )?quà\b|\+\s*quà\b).*$", re.I)


def query(name: str) -> str:
    """Câu tìm: tên trên thẻ bỏ phần quà tặng, vì tên món quà kéo các dòng của món quà lên đầu."""
    x = GIFT.sub("", name).strip(" ,(+-–")
    return x if len(x.split()) >= 2 else name


def _grams(text: str) -> Counter:
    """Cụm 2-4 ký tự trong từng chữ, có khoảng trắng hai đầu chữ (như analyzer="char_wb" của scikit-learn)."""
    out: Counter = Counter()
    for w in text.split():
        w = f" {w} "
        for n in range(2, 5):
            out.update(w[i:i + n] for i in range(max(1, len(w) - n + 1)))
            if len(w) <= n:
                break
    return out


class _Encoder:
    """e5-small đọc nghĩa của tên món. Chỉ nạp khi có danh mục dài hơn LIMIT dòng (khoảng 0,9 GB RAM)."""

    def __init__(self, path: str):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True).eval()

    def __call__(self, texts: list[str]):
        import numpy as np
        out = []
        for i in range(0, len(texts), 64):
            b = self.tok(texts[i:i + 64], padding=True, truncation=True, max_length=64, return_tensors="pt")
            with self.torch.no_grad():
                h = self.model(**b).last_hidden_state
            m = b["attention_mask"][..., None]
            v = (h * m).sum(1) / m.sum(1)
            out.append((v / v.norm(dim=1, keepdim=True)).numpy())
        return np.concatenate(out)


_LOCK = threading.Lock()  # J3 làm nhiều món cùng lúc: nạp model, dựng chỉ mục một lần
_ENCODER: list = []  # [] chưa nạp, [None] không nạp được, [_Encoder]
_INDEX: dict[tuple, "Index"] = {}


def encoder():
    """e5-small từ LIVECLIP_E5_DIR, LIVECLIP_DATA/models/multilingual-e5-small, hoặc cache Hugging Face trên máy (không tải
    về). Không có thì None: tìm bằng hai bảng còn lại."""
    if not _ENCODER:
        local = Path(os.environ.get("LIVECLIP_DATA") or "data") / "models" / E5.split("/")[1]
        path = os.environ.get("LIVECLIP_E5_DIR", "").strip() or (str(local) if local.is_dir() else E5)
        try:
            _ENCODER.append(_Encoder(path))
            print(f"[danh_muc] loaded {path}", flush=True)
        except Exception as ex:  # noqa: BLE001
            _ENCODER.append(None)
            print(f"[danh_muc] e5 not loaded, searching by words only: {type(ex).__name__}: {str(ex)[:150]}", flush=True)
    return _ENCODER[0]


class Index:
    """Ba bảng điểm của một danh mục: BM25 (k1 1,2, b 0,75), cụm ký tự TF-IDF, e5."""

    def __init__(self, titles: list[str], enc=None):
        names = [fold(t) for t in titles]
        self.n, self.enc = len(names), enc
        words = [Counter(x.split()) for x in names]
        size_, df = [sum(w.values()) for w in words], Counter(x for w in words for x in w)
        mean = sum(size_) / max(1, self.n) or 1
        self.words: dict[str, dict[int, float]] = {}
        for i, w in enumerate(words):
            for x, tf in w.items():
                idf = math.log(1 + (self.n - df[x] + .5) / (df[x] + .5))
                self.words.setdefault(x, {})[i] = idf * tf * 2.2 / (tf + 1.2 * (.25 + .75 * size_[i] / mean))
        grams = [_grams(x) for x in names]
        gdf = Counter(x for g in grams for x in g)
        self.idf = {x: math.log((1 + self.n) / (1 + d)) + 1 for x, d in gdf.items()}
        self.grams: dict[str, dict[int, float]] = {}
        for i, g in enumerate(grams):
            for x, v in self._unit(g).items():
                self.grams.setdefault(x, {})[i] = v
        self.vec = enc([f"passage: {t}" for t in titles]) if enc else None

    def _unit(self, g: Counter) -> dict[str, float]:
        v = {x: tf * self.idf[x] for x, tf in g.items() if x in self.idf}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1
        return {x: y / norm for x, y in v.items()}

    def _sum(self, table: dict[str, dict[int, float]], weights: dict[str, float]) -> list[float]:
        out = [0.0] * self.n
        for x, w in weights.items():
            for i, v in table.get(x, {}).items():
                out[i] += w * v
        return out

    def search(self, q: str, k: int) -> list[int]:
        """Trộn RRF: mỗi bảng cho một dòng 1 / (60 + hạng); dòng không có điểm ở một bảng thì bảng đó không cộng."""
        f = fold(q)
        tables = [self._sum(self.words, dict.fromkeys(f.split(), 1.0)), self._sum(self.grams, self._unit(_grams(f)))]
        if self.vec is not None:
            tables.append((self.vec @ self.enc([f"query: {q}"])[0]).tolist())
        total = [0.0] * self.n
        for s in tables:
            found = [i for i in range(self.n) if s[i] > 1e-9]
            for rank, i in enumerate(sorted(found, key=lambda i: -s[i]), 1):
                total[i] += 1 / (60 + rank)
        return sorted(range(self.n), key=lambda i: -total[i])[:k]


def find(gs: list[dict], name: str, limit: int = LIMIT) -> list[dict]:
    """Các dòng gửi cho LLM: danh mục từ `limit` dòng trở xuống thì gửi hết, dài hơn thì các dòng gần tên trên thẻ nhất."""
    if len(gs) <= limit:
        return gs
    titles = tuple(g["title"] for g in gs)
    with _LOCK:
        if titles not in _INDEX:
            if len(_INDEX) >= 8:
                _INDEX.pop(next(iter(_INDEX)))
            _INDEX[titles] = Index(list(titles), encoder())
        return [gs[i] for i in _INDEX[titles].search(query(name), limit)]


# ---------------------------------------------------------------- hỏi và đọc trả lời

def line(g: dict) -> str:
    """Một dòng danh mục: tên, rồi các dung tích shop có bán."""
    s = [x for x in dict.fromkeys(size(t) for t in sorted(r["title"] for r in g["rows"])) if x]
    return g["title"] + (f" ({', '.join(s)})" if s else "")


def messages(system: str, info: dict, gs: list[dict], lines: list[str]) -> list[dict]:
    """Lời nhắn của hai câu hỏi PICK, SUGGEST: tên và công dụng trên thẻ, các dòng danh mục, lời host."""
    text, half = "\n".join(lines), card.MAX_CHARS // 2
    if len(text) > card.MAX_CHARS:
        text = text[:half] + "\n[...]\n" + text[-half:]
    rows = "\n".join(f"{i}. {line(g)}" for i, g in enumerate(gs, 1))
    return [{"role": "system", "content": system},
            {"role": "user", "content": f"Tên món ghi theo lời host: {info.get('name') or ''}\n"
                                        f"Công dụng host nói: {'; '.join(map(str, info.get('claims') or []))}\n\n"
                                        f"Danh mục của shop:\n{rows}\n\nLời host khi bán món này:\n{text}\n\n"
                                        "Trả lời bằng json."}]


def read(content: str) -> dict:
    """Câu trả lời json; không đọc được thì {} (coi như không có món này)."""
    m = re.search(r"\{.*\}", content or "", re.S)
    try:
        d = json.loads(m[0]) if m else {}
    except ValueError:
        d = {}
    return d if isinstance(d, dict) else {}


def _row(v, gs: list[dict]) -> dict | None:
    """Số dòng LLM ghi -> dòng danh mục; không phải số, hay ngoài các dòng đã gửi thì None."""
    ok = not isinstance(v, bool) and str(v).strip().isdigit() and 1 <= int(v) <= len(gs)
    return gs[int(v) - 1] if ok else None


def apply(host_name: str, gs: list[dict], answer: dict, pinned: list[str] | None = None) -> dict:
    """Trả lời của PICK -> {title, name (tên ghi lên thẻ), host_name, reason (đặc điểm host nói), và product_id, price,
    list_price nếu biết đúng dung tích}. {} khi không khớp dòng nào."""
    g = _row(answer.get("ma_dm"), gs)
    if g is None:
        return {}
    name = " ".join(str(answer.get("name_dm") or "").split())
    said = {re.sub(r"[()\s]", "", m).lower() for m in SIZE.findall(name)}
    known = {size(r["title"]) for r in g["rows"]} - {""}
    if said and known and not said & known:  # host bán chai 400ml mà dòng này chỉ có 295ml: không phải món đó
        return {}
    pins = {str(p) for p in pinned or []}
    rows = g["rows"] if len(g["rows"]) == 1 else (
        [r for r in g["rows"] if size(r["title"]) and size(r["title"]) in re.sub(r"\s", "", name.lower())]
        or [r for r in g["rows"] if str(r.get("product_id")) in pins])
    out = {"title": g["title"], "name": name or g["title"], "host_name": host_name,
           "reason": " ".join(str(answer.get("rieng") or "").split())[:200]}
    if len(rows) == 1:
        out.update({k: rows[0].get(k) for k in ("product_id", "price", "list_price")})
    return out


def suggest(gs: list[dict], answer: dict) -> list[str]:
    """Trả lời của SUGGEST -> tối đa MAX_SUGGEST tên dòng, chỉ để chủ shop bấm chọn."""
    rows = answer.get("dong") if isinstance(answer.get("dong"), list) else []
    found = [g["title"] for g in (_row(v, gs) for v in rows) if g]
    return list(dict.fromkeys(found))[:MAX_SUGGEST]


def match(info: dict, lines: list[str], rows: list[dict], ask: Callable[[list[dict]], str],
          pinned: list[str] | None = None) -> dict:
    """Ghép một thẻ với danh mục. `ask(messages)` gọi LLM. Trả về phần lưu ở cards.catalog: như `apply` khi khớp,
    {host_name, suggest} khi chỉ có gợi ý, {} khi không có gì. Lỗi ở câu chọn thì báo ra ngoài; lỗi ở câu gợi ý thì bỏ qua."""
    name = info.get("name") or ""
    if not name or not rows:
        return {}
    gs = find(groups(distinct(rows, pinned)), name)
    out = apply(name, gs, read(ask(messages(PICK, info, gs, lines))), pinned)
    if out:
        return out
    try:
        near = suggest(gs, read(ask(messages(SUGGEST, info, gs, lines))))
    except Exception as ex:  # noqa: BLE001
        print(f"[danh_muc] no suggestion for {name!r}: {type(ex).__name__}: {str(ex)[:150]}", flush=True)
        near = []
    return {"host_name": name, "suggest": near} if near else {}


def pin_note(found: dict, rows: list[dict], product_id: str | None) -> dict:
    """Món TikTok ghim lúc host bán, đối chiếu với dòng đã ghép: {title, product_id, same}. Chỉ để báo cho chủ shop, không đổi
    tên. {} khi lúc đó không ghim món nào, hay danh mục không có mã đó."""
    r = next((r for r in rows if product_id and str(r.get("product_id")) == str(product_id)), None)
    if r is None:
        return {}
    title = groups([r])[0]["title"]
    return {"title": title, "product_id": str(product_id), "same": fold(title) == fold(found.get("title") or "")}
