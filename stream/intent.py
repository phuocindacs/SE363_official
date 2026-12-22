"""v2 comment intent by rules (22/12): the baseline that needs no labels, and later the weak labels for a small model.

`classify(text)` gives one of six labels, or None when no rule is sure. None is a real answer: the comment stays
counted as "not classified" instead of being pushed into the nearest class.

    hoi_gia  price, discount, voucher, gift, shipping fee       hoi_tt  anything else asked about a product
    chot     buying, or says it has bought                      che     complaint, or an order that went wrong
    chao     greeting, thanks, hearts, laughter                 spam    ads, links, phone numbers

Patterns are written with Vietnamese marks. They are also matched without marks, but only on a comment that has none
at all: "chao shop" is a greeting, "chảo chống dính" is a frying pan.

    python stream/intent.py "có size L không shop"
"""
from __future__ import annotations

import re
import sys
import unicodedata

MODEL = "regex_v1"
QUESTIONS = ("hoi_gia", "hoi_tt")

# chat spelling -> plain word, applied to whole words. "k" is handled by the question rules: it also means "nghìn".
SPELL = {
    "ko": "không", "kh": "không", "khong": "không", "hông": "không", "hong": "không", "hok": "không", "hem": "không",
    "khum": "không", "hcm": "không", "đc": "được", "dc": "được", "đk": "được", "đg": "đang", "dg": "đang", "bn": "bao nhiêu",
    "bnhiu": "bao nhiêu", "bnhieu": "bao nhiêu", "nhiu": "nhiêu", "chx": "chưa", "ch": "chưa", "r": "rồi", "rùi": "rồi",
    "sz": "size", "sp": "sản phẩm", "sốp": "shop", "sop": "shop", "sh": "shop", "ad": "shop", "mn": "mọi người",
    "z": "vậy", "v": "vậy", "zị": "vậy", "dị": "vậy", "vs": "với", "j": "gì", "ntn": "như thế nào", "dùm": "giùm", "gim": "ghim",
    "sdp": "giá sập", "vc": "voucher", "tks": "cảm ơn", "thanks": "cảm ơn", "hello": "chào", "hi": "chào", "alo": "chào",
}
CALLS = ("shop chị anh em bạn mình ạ ah a c e b ơi à nhé nha nhỉ ta vậy thế hả dạ mom ad với luôn đó á ak nè").split()

_WORD = re.compile(r"[^\W_]+(?:[.,]\d+)?", re.UNICODE)
_LINK = re.compile(r"https?://|www\.|\b[\w-]+\.(?:com|vn|net|shop)\b", re.I)
_PHONE = re.compile(r"(?<!\d)(?:\+?84|0)(?:[ .-]?\d){9}(?!\d)")
_MENTION = re.compile(r"^\s*@\s*")


def strip_marks(s: str) -> str:
    s = unicodedata.normalize("NFD", s.replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in s if not unicodedata.combining(c))


def words(text: str) -> list[str]:
    out: list[str] = []
    for w in _WORD.findall(unicodedata.normalize("NFC", text or "").lower()):
        out += SPELL.get(w, w).split()
    return out


def _rx(*alts: str) -> tuple[re.Pattern, re.Pattern]:
    body = r"(?<!\S)(?:" + "|".join(alts) + r")(?!\S)"
    return re.compile(body), re.compile(strip_marks(body))


NUM = r"\d+(?:[.,]\d+)?"
MONEY = rf"{NUM} ?(?:k|nghìn|ngàn|triệu|tr|đồng|đ|%)"
SPAM = _rx("zalo", "telegram", "follow chéo", "theo dõi chéo", "tương tác chéo", "tuyển ctv", "tuyển cộng tác viên",
           "vay tiền", "kiếm tiền online", "nhận order")
COMPLAINT = _rx("huỷ đơn", "hủy đơn", "muốn hủy", "muốn huỷ", "đặt nhầm", "giao nhầm", "giao sai", "giao thiếu", "thiếu hàng",
                "chưa giao", "không giao", "chưa nhận được", "không nhận được", "giao (?:hàng )?(?:chậm|lâu)", "lâu quá",
                "bị lỗi", "bị hỏng", "bị hư", "bị móp", "bị vỡ", "bị rách", "hư rồi", "hỏng rồi", "vỡ hết",
                "hàng giả", "hàng fake", "lừa đảo", "treo đầu dê", "thất vọng", "quá tệ", "tệ quá", "dở quá", "kém chất lượng",
                "không giống (?:hình|ảnh|mô tả)", "không trả lời", "không rep", "dùng bị", "xài bị", "dính lắm", "nóng lắm",
                "không hiệu quả", "không như quảng cáo", "đổi trả kiểu gì", "đắt quá", "mắc quá", "đắt thế", "mắc thế")
BUY = _rx("chốt", "chốt đơn", "đã (?:săn|đặt|mua|chốt|lên đơn|thanh toán|ck|chuyển khoản)", "(?:vừa|mới) (?:săn|đặt|mua|chốt)",
          "(?:đặt|mua|săn|chốt) (?:được )?rồi", "lên đơn", "(?:em|mình|chị|anh|e|c|a|b|cho) (?:lấy|đặt|mua) \\d+",
          "cho (?:em|e|mình|chị|c|anh|a) (?:đặt )?\\d+ (?:cái|bộ|hộp|thùng|chai|tuýp|lọ|bịch|gói|combo|set|em|con)",
          "lấy \\d+ (?:cái|bộ|hộp|thùng|chai|tuýp|lọ|bịch|gói|combo|set|em|con)", "ship (?:mã|m\\d+|cho)", "lấy nhé", "lấy nha")
NOT_BOUGHT = _rx("chưa (?:chốt|đặt|mua|săn)", "không (?:chốt|đặt|mua|săn) được", "đã (?:đặt|mua) (?:mà|nhưng).*")
PRICE = _rx("giá", "bao nhiêu tiền", "nhiêu tiền", "mấy tiền", "bao tiền", "sale", "giảm", "giảm giá", "mã giảm", "voucher",
            "deal", "freeship", "miễn ship", "miễn phí ship", "phí ship", "tiền ship", "khuyến mãi", "ưu đãi", "quà", "tặng",
            "hạt dẻ", "flash sale")
# only a price question together with a question word: "6tr", "đắt á" are remarks
PRICE_WEAK = _rx("đắt", "rẻ", MONEY)
NOT_PRICE = _rx("đánh giá", "giá đỡ", "giá treo", "giá phơi", "vô giá", "quà tặng cho", "giảm (?:cân|mụn|thâm|nhờn|đau|ồn|mỡ)")
HOW_MUCH = _rx("bao nhiêu", "nhiêu")
# "bao nhiêu" + one of these asks for a quantity, not for a price
UNIT = _rx("(?:bao )?nhiêu (?:hộp|cái|chiếc|bộ|chai|gói|miếng|viên|lần|lâu|ngày|tháng|tuổi|kg|kí|ký|cân|ml|lít|l|w|watt|inch|cm|m2|"
           "size|màu|loại|mã|gam|gram|g|phút|giờ|độ|lớp|ngăn|chế độ)")
_CALL = "(?:" + "|".join(CALLS) + ")"
ASK = _rx(f"(?:không|chưa) {_CALL}", "(?:có|được|còn|đúng|phải) không", "gì", "nào", "sao", "đâu", "mấy", "bao lâu", "bao giờ", "khi nào", "hay là", "hả", "thế nào",
          "như thế nào", "muốn hỏi", "khác (?:gì|nhau)", "còn (?:hàng|size|mã|màu).*")
# a request the host must act on: pin a product, show it, name its number
SHOW = _rx("(?:lên|ghim|xem|mang|cho xem|xin|thử|test|mở|giới thiệu|review) (?:lại |thử |giùm |cho .{1,6} )?(?:mã|m|số|con|em|bộ|combo|"
           "nồi|chảo|bếp|quạt|áo|quần|tai|cáp|sạc|sữa|bỉm|tã|mẫu|chất|màu|size|máy|link)(?: .*)?", "mã (?:số )?\\d+", "m\\d+",
           "số \\d+", ".* đi (?:ạ|shop|em|e|chị|c|anh|a|bạn|b|ad)", "(?:cho|xin) .{0,8}(?:mã|link)(?: .*)?", "tư vấn .*")
BODY = _rx(rf"\d+ ?m ?\d+.*", rf"(?:cao |nặng ){NUM}.*", rf"{NUM} ?(?:kg|kí|ký)", "size", "da (?:dầu|khô|nhạy cảm|hỗn hợp|mụn)")
GREET = _rx("chào", "xin chào", "chào .*", "cảm ơn", "cám ơn", "chúc .*", "yêu shop", "tim", "thả tim", "đẹp quá", "xinh quá",
            "dễ thương", "tuyệt vời", "ha(?:ha)+", "hi(?:hi)+", "he(?:he)+", "kk+", "hay quá")


def _hit(rx: tuple[re.Pattern, re.Pattern], s: str, plain: bool) -> bool:
    return bool(rx[1 if plain else 0].search(s))


def _ends_asking(ws: list[str]) -> bool:
    """"có size L k ạ": the asking word, then only words of address. A leading "k chị ạ" is an answer, not a question."""
    i = len(ws)
    while i > 0 and ws[i - 1] in CALLS:
        i -= 1
    return i > 1 and ws[i - 1] in ("k", "không", "khong", "chưa", "chua", "hả", "nhỉ")


def classify(text: str) -> str | None:
    text = unicodedata.normalize("NFC", text or "").strip()
    named = bool(_MENTION.match(text))
    raw = _MENTION.sub("", text)
    ws = words(raw)
    if not ws:
        return "chao" if text and "?" not in text else None   # emoji, ":))" : a reaction
    s = " ".join(ws)
    plain = strip_marks(raw) == raw
    def hit(rx):
        return _hit(rx, s, plain)

    if _LINK.search(raw) or _PHONE.search(raw) or hit(SPAM):
        return "spam"
    if named and re.search(r"(?<!\S)(?:chào|chao)(?!\S)", s):
        return "chao"                             # the shop's own greeting bot: "@Name Chào mom Name nha"
    # long text without a question mark is the shop's own announcement, not a viewer asking
    asking = "?" in raw or (len(ws) <= 25 and (_ends_asking(ws) or hit(ASK) or hit(HOW_MUCH)))
    if hit(COMPLAINT):
        return "che"
    if len(ws) <= 25 and hit(BUY) and not hit(NOT_BOUGHT) and not asking:
        return "chot"
    price = (hit(PRICE) and not hit(NOT_PRICE)) or (hit(HOW_MUCH) and not hit(UNIT))
    if (price and (asking or len(ws) <= 4)) or (asking and hit(PRICE_WEAK) and not hit(NOT_PRICE)):
        return "hoi_gia"
    if asking and len(ws) >= 2:
        return "hoi_tt"
    if len(ws) <= 25 and (hit(SHOW) or hit(BODY)):
        return "hoi_tt"
    if hit(GREET) and len(ws) <= 12:
        return "chao"
    return None


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for line in sys.argv[1:]:
        print(classify(line), "|", line)
