"""
Trích thẻ món (tên, brand, ngành, giá gốc, giá bán, claims) từ lời host bằng LLM qua API dạng OpenAI, rồi chấm so
với nhãn người. Mặc định DeepSeek `deepseek-flash` (tra tài liệu 15/11: base https://api.deepseek.com, có chế độ
trả JSON). Chỉ dùng thư viện chuẩn.

    python llm/card.py show tt_cocoon.vietnam_20261025_0636 p02     # in prompt + đầu vào của một món, không gọi API
    python llm/card.py run --side train --limit 40                   # thử prompt trên một phần train
    python llm/card.py run --side test                               # 71 món test
    python llm/card.py eval --side test                              # chấm, ghi báo cáo + CSV từng món

Đầu vào mỗi món: lời host (sentences.json) trong các đoạn `segments` của món theo nhãn cuối (bộ processed, link ở
README). Tức là tách món "đúng" lấy từ nhãn: số đo ở đây là riêng khâu trích thông tin. Kèm tên
kênh (luật brand kênh một hãng). Không gửi comment của người xem.

Nhà cung cấp: `--provider deepseek` (mặc định) hoặc `--provider uit-qwen` (LLM trường, Qwen3.8-27B bật suy nghĩ),
xem llm/providers.py. Khoá API: DEEPSEEK_API_KEY / ~/.deepseek/api_key, UIT_LLM_API_KEY / ~/.uit_llm/api_key (ngoài repo). Không
in, không ghi khoá ra đâu cả. Câu trả lời lưu ở data/llm/<model>/<prompt>/<đơn vị>__<món>.json; chạy lại chỉ gọi
món chưa có (đổi PROMPT thì đổi PROMPT_VERSION để khỏi lẫn).
"""

import argparse
import collections
import concurrent.futures
import csv
import difflib
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import danh_muc  # noqa: E402
import providers  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RAW = ROOT / "data" / ".cache" / "gdrive_LiveClip_raw"
OUT = ROOT / "data" / "llm"
CATEGORIES = ["my_pham", "thoi_trang", "gia_dung", "me_be", "dien_tu", "thuc_pham", "khac"]
MAX_CHARS = 30000  # đoạn bán món dài nhất vài chục phút; cắt bớt giữa nếu quá dài

# Kênh của chính một hãng (thông tin của shop, không phải đoán): đầu vào ghi "kênh chính hãng X" để LLM điền brand.
# Bảng ở pipeline/tien_ich.py; từ 17/11 nhãn cũng điền brand theo kênh, nên thẻ và nhãn khớp nhau.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from tien_ich import SHOP_BRAND  # noqa: E402

# v1 (15/11, 40 món train): tên F1 0,69; brand đúng 57% (để trống brand kênh một hãng vì đoạn món không nhắc hãng);
# giá bán đúng 9/10 nhưng bịa giá ở 5/30 món nhãn trống (đọc "mã 46" thành 46k, giá ước chừng); tên hay chung
# chung, mất tên dòng (LinkBuds Clip, Lineabon). v2: thêm thông tin kênh, luật mã số / giá ước chừng, giữ tên dòng.
# v2 (40 món train): brand 72%, bịa giá 3%, giá đúng 7/10. Luật "giá ước chừng thì null" làm mất giá như "khoảng tầm
# đầu sáu" mà shop vẫn muốn thấy. v3: thêm price_hint (chữ tự do) cho giá không rõ một con số; sale_price giữ như v2.
PROMPT_VERSION = "v3"
SYSTEM = """\
Bạn đọc lời host của một buổi livestream bán hàng trên TikTok bằng tiếng Việt. Chữ do máy nghe chép lại nên có thể \
sai chính tả, nghe méo tên hãng, số viết bằng chữ. Đoạn được đưa là phần host bán MỘT món hàng (có thể gồm vài đoạn \
rời nhau nếu host quay lại món đó). Hãy điền thẻ sản phẩm cho món đó và trả lời bằng đúng một đối tượng json, không \
viết gì thêm.

Các khoá và luật điền:
- name: tên món ngắn theo lời host: loại hàng, tên dòng hay model nếu host nói, và đặc điểm chính (vd "serum \
vitamin C 10%", "tai nghe LinkBuds Clip", "tã Huggies Skin Perfect size NB", "nồi chiên không dầu 6 lít"). Tên dòng \
nghe méo mà rõ là gì thì sửa lại. Không ghi giá, mã số, lời khen. Món chỉ bán theo combo nhiều cái cùng loại thì \
thêm "combo 2 chai".
- brand: tên hãng của món. Nếu đầu vào ghi "Kênh chính hãng của X" thì brand là X, trừ khi host nói rõ món này là \
hãng khác. Nếu đầu vào ghi kênh bán nhiều hãng thì chỉ ghi khi host nói tên hãng của chính món này (chữ nghe méo mà \
rõ là hãng nào thì sửa lại, vd "hết ghi" là Huggies, "santa clau" là Cetaphil); không lấy tên shop hay tên chuỗi \
cửa hàng làm brand; không chắc thì để "".
- category: một trong {categories}.
- list_price: giá gốc host nói (số nguyên, đơn vị đồng), không có thì null.
- sale_price: giá cuối cùng host chốt trong live (số nguyên, đơn vị đồng). Đổi "199k", "một trăm chín mươi chín \
nghìn", "một trăm chín chín" thành 199000. Món có biến thể khác giá thì lấy giá thấp nhất. Chỉ bán theo combo, host \
chỉ nói giá combo thì ghi giá combo. Nhiều bậc số lượng mà không có giá một cái thì ghi bậc nhỏ nhất. Mỗi tài khoản \
một giá thì ghi giá cuối cùng host nói; giá host nói rõ là chưa tốt (tài khoản chưa có voucher) thì không tính. \
Mã số sản phẩm, số giỏ hàng, size, cân nặng, số lượng ("mã 46", "số 132", "size 40") không phải giá. Giá ước chừng \
không ra một con số ("khoảng tầm đầu sáu", "chưa tới một triệu", "rẻ lắm") thì null. Không có giá rõ ràng thì null; \
không tự đoán giá.
- claims: danh sách 1–3 công dụng, lợi ích chính của món, chép ngắn gần đúng lời host. Không ghi thông số, thành \
phần, chất liệu, lời khen chung ("dễ dùng", "đẹp lắm"). Không có thì [].
- price_hint: khi giá không ra một con số chắc chắn, hay host nói nhiều giá mà không rõ giá nào là giá chốt, thì ghi ngắn bằng chữ những gì host nói về giá, kèm mốc [mm:ss] (vd "khoảng 300–399k (05:10); có nhắc 450k chưa rõ là giá gì (05:20)", số bịa để xem dạng). Đã có sale_price rõ ràng và không có gì thêm thì "".
- price_time: mốc [mm:ss] của câu host báo sale_price, không có thì "".

Ví dụ một câu trả lời (món bịa, chỉ để xem dạng): {{"name": "bình giữ nhiệt 500ml", "brand": "Elmich", \
"category": "gia_dung", "list_price": 350000, "sale_price": 199000, "claims": ["giữ nóng, giữ lạnh lâu", "nắp chống \
tràn khi bỏ túi"], "price_hint": "", "price_time": "12:05"}}"""
# v4 (27/11): Sonnet v3 viết tên chung chung, bỏ dung tích / vị / mã (tên đúng 42% so với DeepSeek 56%, giám khảo
# Gemini j2). v4 chỉ đổi luật name: giữ mọi chi tiết phân biệt món, ví dụ lấy từ lỗi thật. Chọn trên 40 món train.
_V3_NAME = SYSTEM[SYSTEM.index("- name:"):SYSTEM.index("- brand:")]
_V4_NAME = """\
- name: tên món theo lời host, đủ chi tiết để phân biệt với các món cùng loại khác trong buổi live: loại hàng, tên \
dòng hay model, rồi MỌI đặc điểm phân biệt host có nói: dung tích / khối lượng, vị / mùi / màu, size, công suất / \
dung lượng / số cổng, quy cách (hộp 20 cái, combo 2 chai), đối tượng dùng (cho bé, cho da dầu) (vd "serum vitamin C \
10% 30ml", "kẹo mút Yuukit vị kiwi / việt quất hộp 20 cái", "tã Huggies Skin Perfect size NB", "củ sạc 4 cổng 100W \
kèm dây C to C 1,5m"). Tên chung chung ("kem dưỡng", "kẹo cho bé") là thiếu nếu host có nói chi tiết hơn. Tên dòng \
nghe méo mà rõ là gì thì sửa lại. Không ghi giá, mã số giỏ hàng, lời khen.
"""
PROMPTS = {"v3": SYSTEM, "v4": SYSTEM.replace(_V3_NAME, _V4_NAME)}
assert PROMPTS["v4"] != SYSTEM
# v5 (27/11): v4 + luật giá chặt hơn. Gemini v4 trên toàn train (285 món): giá đúng 57/76, bịa 17/209. Lỗi chính đọc
# trên train: (1) nhiều bậc số lượng (mua 2 giá X/bịch, mua 4 giá Y/bịch) thì lấy bậc rẻ nhất thay vì bậc mua ít nhất
# (4 món Con Cưng); (2) giá ước chừng ("khoảng tầm bốn trăm", "đầu hai", "một trăm mấy", "dưới 2,7 triệu") vẫn ghi
# thành số (~8 món); (3) có giá lẻ một cái mà lấy giá combo. Lỗi giá nói ngoài đoạn món (C27) prompt không sửa được.
_V3_SALE = SYSTEM[SYSTEM.index("- sale_price:"):SYSTEM.index("- claims:")]
_V5_SALE = """\
- sale_price: giá cuối cùng host chốt trong live cho MỘT đơn vị bán (số nguyên, đơn vị đồng). Đổi "199k", "một trăm \
chín mươi chín nghìn", "một trăm chín chín" thành 199000. Món có biến thể khác giá thì lấy giá thấp nhất. Có giá mua \
lẻ một cái thì ghi giá lẻ, không ghi giá combo hay giá khi mua nhiều. Chỉ bán theo combo, host chỉ nói giá combo thì \
ghi giá combo. Nhiều bậc số lượng (vd "mua 2 bịch 267k một bịch, mua 4 bịch 203k một bịch") mà không có giá một cái \
thì ghi giá của bậc mua ÍT nhất (ở ví dụ là 267000), KHÔNG lấy bậc rẻ nhất. Mỗi tài khoản một giá thì ghi giá cuối \
cùng host nói; giá host nói rõ là chưa tốt (tài khoản chưa có voucher) thì không tính. Mã số sản phẩm, số giỏ hàng, \
size, cân nặng, số lượng, dung tích ("mã 46", "số 132", "size 40", "chín mươi lít") không phải giá.
  Giá ƯỚC CHỪNG thì sale_price là null và ghi vào price_hint: mọi câu có "khoảng", "tầm", "loanh quanh", "cỡ", \
"hơn", "dưới", "chưa tới", "đầu hai / đầu ba", "một trăm mấy", "mấy trăm", "rẻ lắm" đi kèm con số (vd "khoảng tầm \
bốn trăm", "giá đầu hai", "dưới 2,7 triệu", "tầm 3 triệu 200") đều là ước chừng, kể cả khi có con số cụ thể. Chỉ \
ghi sale_price khi host nói một con số chắc chắn. Không có giá rõ ràng thì null; không tự đoán giá.
"""
PROMPTS["v5"] = PROMPTS["v4"].replace(_V3_SALE, _V5_SALE)
assert PROMPTS["v5"] != PROMPTS["v4"]
# v6 (27/11): v5 trên train bịa giá 17 → 6 nhưng giá đúng 57 → 52: khắt khe quá ở món vừa có câu ước chừng vừa có một
# con số chắc ("giá về độ 400k... khách mua được 405k", "khoảng 710k" rồi báo 710k). v6 thêm: có con số chắc thì ghi.
_V6_EXTRA = (" Nhưng nếu ngoài các câu ước chừng host còn nói một con số chắc chắn là giá khách mua được (vd \"giá về "
             "độ 400k... chị nào chốt là 405k\"), thì ghi con số chắc chắn đó.")
_V6_AT = "Chỉ ghi sale_price khi host nói một con số chắc chắn."
assert PROMPTS["v5"].count(_V6_AT) == 1
PROMPTS["v6"] = PROMPTS["v5"].replace(_V6_AT, _V6_AT + _V6_EXTRA)
# v7 (27/11, ý Daniel): (1) "khoảng / tầm" + con số cụ thể thì ghi số (nhãn ghi theo C18: "tầm bảy trăm mốt" → 710k,
# ~7 món train v6 để trống), chỉ mức làm tròn để ước lượng mới để trống; (2) LLM trích dẫn nguyên văn câu báo giá
# (`sale_quote`) và liệt kê mọi mức giá host nói kèm câu trích (`prices`), để người xem kiểm được và code kiểm câu trích
# có thật trong lời host (`quote_grounded`). Viết chữ "con số cụ thể", tránh chữ "số lẻ" (LLM dễ hiểu thành chẵn / lẻ).
_V7_APPROX_OLD = _V5_SALE[_V5_SALE.index("  Giá ƯỚC CHỪNG"):]
_V7_APPROX = """\
  Giá ước chừng: host nói "khoảng", "tầm", "loanh quanh" kèm một CON SỐ CỤ THỂ (vd "tầm bảy trăm mốt", "khoảng \
251k một gói", "tầm 3 triệu 200", "giá về độ 405k") thì vẫn ghi con số đó. Chỉ để null khi host nói một mức làm \
tròn để ước lượng mà không chốt con số ("khoảng tầm bốn trăm", "tầm ba triệu", "giá đầu hai", "dưới 3 triệu", "hơn \
hai triệu", "một trăm mấy", "mấy trăm", "rẻ lắm"); khi đó ghi lời host vào price_hint. Không có giá rõ ràng thì \
null; không tự đoán giá.
"""
_V7_TAIL_OLD = PROMPTS["v4"][PROMPTS["v4"].index("- price_time:"):]
_V7_TAIL = """\
- price_time: mốc [mm:ss] của câu host báo sale_price, không có thì "".
- sale_quote: chép NGUYÊN VĂN câu trong lời host mà bạn lấy sale_price, kèm mốc ở đầu (vd "[12:05] còn một trăm \
chín chín thôi cả nhà"); sale_price null thì "". Không viết lại, không tóm tắt.
- prices: mọi mức giá host nói cho món này, mỗi mức {{"gia": số nguyên đồng hoặc null, "loai": một trong \
"chot" (giá chốt trong live), "goc" (giá gốc / giá niêm yết), "voucher" (giá sau voucher / tùy tài khoản), "bac" \
(giá theo số lượng mua), "bien_the" (giá của một size / màu / phiên bản), "uoc_chung", "khac"; "cau": câu trích nguyên \
văn kèm mốc [mm:ss]}}. Không có thì [].

Ví dụ một câu trả lời (món bịa, chỉ để xem dạng): {{"name": "bình giữ nhiệt 500ml", "brand": "Elmich", \
"category": "gia_dung", "list_price": 350000, "sale_price": 199000, "claims": ["giữ nóng, giữ lạnh lâu", "nắp chống \
tràn khi bỏ túi"], "price_hint": "", "price_time": "12:05", "sale_quote": "[12:05] còn một trăm chín chín thôi cả \
nhà", "prices": [{{"gia": 350000, "loai": "goc", "cau": "[11:40] giá ngoài là ba trăm rưỡi"}}, {{"gia": 199000, \
"loai": "chot", "cau": "[12:05] còn một trăm chín chín thôi cả nhà"}}]}}"""
assert PROMPTS["v6"].count(_V7_APPROX_OLD.split("\n")[0][:40]) == 1
PROMPTS["v7"] = (PROMPTS["v6"][:PROMPTS["v6"].index("  Giá ƯỚC CHỪNG")] + _V7_APPROX
                 + PROMPTS["v6"][PROMPTS["v6"].index("- claims:"):].replace(_V7_TAIL_OLD, _V7_TAIL))
assert "sale_quote" in PROMPTS["v7"] and "Giá ƯỚC CHỪNG" not in PROMPTS["v7"]


# ---------------------------------------------------------------- dữ liệu

def channel_of(stream_id: str) -> str:
    m = re.match(r"tt_(.+)_\d{8}_\d{4}(?:_p\d+)?$", stream_id)
    return m.group(1) if m else stream_id


# 21/11: bộ chữ. "" = PhoWhisper (sentences.json); "gip" = Gipformer (sentences_gip.json, asr/gipformer_vad.py):
# cùng câu, cùng utt_id, chỉ khác chữ. Thư mục kết quả của bộ chữ khác thêm hậu tố "_<bộ chữ>".
TEXT = ""
TEXTS = {"": "sentences.json", "gip": "sentences_gip.json", "both": "sentences_gip.json"}
# 22/11: "both" = mỗi câu cả hai bản "gip: … | pw: …" (Gipformer nghe tiếng Việt thường và số đúng hơn, PhoWhisper
# nghe tên hãng tiếng Anh khá hơn); LLM tự chọn. Câu nào gip chưa chạy (text null) thì coi như thiếu chữ.
BOTH_NOTE = ("Mỗi câu có 2 bản chép lời của 2 model nhận dạng giọng nói: 'gip:' (thường đúng hơn với tiếng Việt và "
             "con số) và 'pw:' (thường đúng hơn với tên hãng, tên món tiếng Anh). Hai bản có thể sai khác nhau, hãy "
             "đọc cả hai để hiểu host nói gì.")


def read_sentences(sid: str) -> dict:
    """sentences.json (hay sentences_gip.json) của phiên; TEXT = both thì ghép chữ hai bản theo utt_id."""
    data = json.loads(sentences_path(sid).read_text(encoding="utf-8"))
    if TEXT == "both":
        pw = {u["utt_id"]: (u.get("text") or "").strip()
              for u in json.loads((RAW / sid / "sentences.json").read_text(encoding="utf-8"))["utterances"]}
        data = {**data, "utterances": [{**u, "text": None if u.get("text") is None else
                                        f"gip: {u['text'].strip()} | pw: {pw.get(u['utt_id'], '')}"}
                                       for u in data["utterances"]]}
    return data


def both_note() -> str:
    return BOTH_NOTE + "\n" if TEXT == "both" else ""


def text_tag() -> str:
    return f"_{TEXT}" if TEXT else ""


def sentences_path(sid: str) -> Path:
    return RAW / sid / TEXTS[TEXT]


def add_text_arg(p) -> None:
    p.add_argument("--text", default="", choices=list(TEXTS),
                   help="bộ chữ: '' = PhoWhisper (sentences.json), gip = Gipformer (sentences_gip.json)")


def mmss(t: float) -> str:
    t = int(round(t))
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60:02d}:{t % 60:02d}"


def load_items(side: str) -> list[dict]:
    """Mỗi món một mục: {key, stream_id, unit, side, gold, text}. side: train / test / all (bỏ phía `bo`)."""
    items = []
    sentence_cache = {}
    with (PROCESSED / "split.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["side"] != "bo" and (side == "all" or r["side"] == side)]
    for r in rows:
        doc = json.loads((PROCESSED / r["file"]).read_text(encoding="utf-8"))
        sid = r["stream_id"]
        if sid not in sentence_cache:
            path = sentences_path(sid)
            if not path.exists():
                sys.exit(f"Thiếu {path.relative_to(ROOT)}: chạy model/phase.py prepare (kéo cache từ Drive) trước")
            data = read_sentences(sid)
            sentence_cache[sid] = sorted(data["utterances"] if isinstance(data, dict) else data,
                                         key=lambda u: u["start"])
        sents = sentence_cache[sid]
        unit = Path(r["file"]).stem
        for p in doc["products"]:
            segs = p.get("segments") or []
            lines = [f"[{mmss(u['start'])}] {u['text'].strip()}" for u in sents
                     if u.get("text") and any(s <= (u["start"] + u["end"]) / 2 <= e for s, e in segs)]
            items.append({"key": f"{unit}__{p['product_id']}", "stream_id": sid, "unit": unit, "side": r["side"],
                          "shop": r["shop_group"], "gold": p, "lines": lines})
    return items


def user_message(item: dict) -> str:
    text = "\n".join(item["lines"])
    if len(text) > MAX_CHARS:  # giữ đầu và cuối: tên món thường ở đầu, giá chốt thường ở cuối
        half = MAX_CHARS // 2
        text = text[:half] + "\n[...lược bớt đoạn giữa...]\n" + text[-half:]
    brand = SHOP_BRAND.get(item["shop"])
    shop = (f"Kênh chính hãng của {brand}." if brand
            else "Kênh bán nhiều hãng (chuỗi cửa hàng hoặc KOL): chỉ ghi brand khi host nói.")
    # 26/12: item["danh_muc"] = các món của shop (llm/danh_muc.py); không có thì lời nhắn giữ nguyên
    return (f"Kênh: {channel_of(item['stream_id'])}. {shop}\n{danh_muc.note(item.get('danh_muc') or [])}"
            f"{both_note()}Lời host khi bán món này:\n{text}\n\n"
            "Trả lời bằng json.")


# ---------------------------------------------------------------- gọi API

def api_key(path: str) -> str:  # giữ cho code cũ; khoá theo nhà cung cấp ở providers.api_key
    return providers.api_key(argparse.Namespace(key_file=path, cfg=providers.PROVIDERS["deepseek"]))


call_api = providers.call_api  # chuyển sang llm/providers.py (17/11)


def to_int_price(v) -> int | None:
    """199000, "199000", "199k", "1.290.000đ", "1tr29" → số nguyên; còn lại None."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return int(v) if v > 0 else None
    s = str(v).lower().replace(" ", "")
    m = re.search(r"(\d+)(?:tr|triệu)(\d{1,3})?", s)
    if m:
        return int(m.group(1)) * 1_000_000 + (int(m.group(2).ljust(3, "0")) * 1000 if m.group(2) else 0)
    m = re.search(r"(\d{1,3}(?:[.,]\d{3})+|\d+)(k|nghìn|ngàn)?", s)
    if not m:
        return None
    n = int(re.sub(r"[.,]", "", m.group(1)))
    return n * 1000 if m.group(2) or n < 1000 else n


def parse_card(content: str) -> dict:
    m = re.search(r"\{.*\}", content, re.S)
    try:
        d = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        d = None
    if not isinstance(d, dict):
        return {"raw": content.strip()[:500]}
    claims = d.get("claims") or []
    if isinstance(claims, str):
        claims = [c for c in re.split(r"[;\n]", claims)]
    cat = str(d.get("category") or "").strip()
    return {"name": str(d.get("name") or "").strip(), "brand": str(d.get("brand") or "").strip(),
            "category": cat if cat in CATEGORIES else "khac",
            "list_price": to_int_price(d.get("list_price")), "sale_price": to_int_price(d.get("sale_price")),
            "claims": [str(c).strip() for c in claims if str(c).strip()][:5],
            "price_hint": str(d.get("price_hint") or "").strip(),
            "price_time": str(d.get("price_time") or "").strip(),
            **({"sale_quote": str(d.get("sale_quote") or "").strip()} if "sale_quote" in d else {}),
            **({"prices": [{"gia": to_int_price(x.get("gia")), "loai": str(x.get("loai") or "").strip(),
                            "cau": str(x.get("cau") or "").strip()}
                           for x in (d.get("prices") or []) if isinstance(x, dict)][:12]} if "prices" in d else {}),
            **({"ma_dm": d.get("ma_dm"), "name_dm": str(d.get("name_dm") or "")} if "ma_dm" in d else {})}


def _fold_text(s: str) -> str:
    s = unicodedata.normalize("NFC", (s or "").lower())
    return " ".join(re.sub(r"[^\w ]+", " ", s).split())


def quote_line(lines: list[str], quote: str, min_ratio: float = 0.7) -> int | None:
    """Vị trí câu trong `lines` chứa câu trích (xem quote_grounded), None nếu không thấy. 8/12: J3 và
    pipeline/run_session.py dùng để gắn mốc giờ cho câu báo giá trên trang web.
    Xét mọi câu đơn trước, rồi mới ghép 2, 3 câu liền nhau (cùng tập cửa sổ như bản 27/11, nên thấy/không thấy không
    đổi); trong cửa sổ khớp tốt nhất, trả câu chứa đoạn khớp đầu tiên, để mốc giờ không lùi về câu đứng trước."""
    q = _fold_text(re.sub(r"^\s*\[[\d:]+\]\s*", "", quote or ""))
    if len(q) < 4:
        return None
    texts = [_fold_text(ln.split("] ", 1)[-1]) for ln in lines]
    for width in (1, 2, 3):
        best = None
        for i in range(len(texts) - width + 1):
            hay = " ".join(texts[i:i + width])
            blocks = difflib.SequenceMatcher(None, q, hay, autojunk=False).get_matching_blocks()
            ratio = sum(b.size for b in blocks) / len(q)
            if ratio >= min_ratio and (best is None or ratio > best[0]):
                best = (ratio, i, blocks)
        if best:
            _, i, blocks = best
            pos = next((b.b for b in blocks if b.size >= 4), blocks[0].b)
            for k in range(width):  # câu trong cửa sổ chứa ký tự thứ pos của chuỗi ghép
                pos -= len(texts[i + k]) + 1
                if pos < 0:
                    return i + k
            return i + width - 1
    return None


def quote_grounded(lines: list[str], quote: str, min_ratio: float = 0.7) -> bool:
    """27/11 (v7): câu trích của LLM có thật trong lời host không. Bỏ mốc [mm:ss] ở đầu câu trích, rồi tìm câu (hoặc
    2 câu liền nhau) trong đoạn món chứa gần nguyên văn câu trích: tỉ lệ chữ khớp ≥ min_ratio (chữ ASR, LLM có thể sửa
    dấu). Không dựa vào mốc giờ LLM ghi, vì LLM hay ghi lệch vài giây."""
    return quote_line(lines, quote, min_ratio) is not None


def out_dir(model: str, thinking: str = "default", variant: str = "") -> Path:
    """data/llm/<model>/<prompt>[_<thinking>][<variant>]: mỗi chế độ một thư mục, so được với nhau."""
    sub = (PROMPT_VERSION if thinking == "default" else f"{PROMPT_VERSION}_think-{thinking}") + variant + text_tag()
    return OUT / re.sub(r"[^a-zA-Z0-9.-]+", "-", model) / sub


def body_for(item: dict, args) -> dict:
    return providers.make_body(args, [{"role": "system", "content": SYSTEM.format(categories=", ".join(CATEGORIES))},
                                      {"role": "user", "content": user_message(item)}])


def cmd_run(args) -> None:
    items = [it for it in load_items(args.side) if it["lines"]]
    if args.sessions:
        want = set(args.sessions.split(","))
        items = [it for it in items if it["stream_id"] in want or it["unit"] in want]
    if args.sample:  # rút ngẫu nhiên, seed cố định: trải đều các phiên thay vì lấy món đầu file (toàn anker)
        import random
        items = sorted(random.Random(args.seed).sample(items, min(args.sample, len(items))), key=lambda x: x["key"])
    items = items[:args.limit or None]
    folder = out_dir(args.model, args.thinking, providers.variant(args))
    folder.mkdir(parents=True, exist_ok=True)
    todo = []
    for it in items:
        body = body_for(it, args)
        # mã cache theo những gì đổi câu trả lời (model, prompt, thinking); max_tokens chỉ là trần, không tính
        same = {k: v for k, v in body.items() if k != "max_tokens"}
        digest = hashlib.sha256(json.dumps(same, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
        path = folder / f"{it['key']}.json"
        if path.exists() and json.loads(path.read_text(encoding="utf-8")).get("input_hash") == digest:
            continue
        todo.append((it, body, digest, path))
    print(f"{len(items)} món ({args.side}), {len(items) - len(todo)} đã có câu trả lời, gọi {len(todo)} món "
          f"bằng {args.model} ({folder.relative_to(ROOT)})", flush=True)
    if not todo:
        return
    key = providers.api_key(args)
    usage, failed, began = collections.Counter(), [], time.time()

    def one(job):
        it, body, digest, path = job
        t0 = time.time()
        data = providers.call(args, key, body)
        msg = data["choices"][0]["message"]
        rec = {"key": it["key"], "model": data.get("model", args.model), "prompt": PROMPT_VERSION,
               "input_hash": digest, "seconds": round(time.time() - t0, 1), "usage": data.get("usage", {}),
               "content": msg.get("content", ""), "card": parse_card(msg.get("content", "")),
               "reasoning": msg.get("reasoning_content", "")}
        path.write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        return rec

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(one, job): job[0]["key"] for job in todo}
        for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            try:
                rec = fut.result()
                for k in ("prompt_tokens", "completion_tokens"):
                    usage[k] += rec["usage"].get(k, 0) or 0
                bad = " (không ra json)" if "raw" in rec["card"] else ""
                print(f"  [{i}/{len(todo)}] {futures[fut]} {rec['seconds']}s{bad}", flush=True)
            except Exception as ex:  # noqa: BLE001 - ghi lại rồi chạy tiếp món khác
                failed.append(futures[fut])
                print(f"  [{i}/{len(todo)}] {futures[fut]} LỖI: {ex}", flush=True)
    print(f"Xong {len(todo) - len(failed)}/{len(todo)} món trong {(time.time() - began) / 60:.1f} phút; "
          f"token vào {usage['prompt_tokens']:,}, ra {usage['completion_tokens']:,}"
          + (f"; lỗi {len(failed)}: chạy lại lệnh để thử lại" if failed else ""))


def cmd_show(args) -> None:
    items = [it for it in load_items("all") if it["stream_id"] == args.session or it["unit"] == args.session]
    it = next((x for x in items if x["gold"]["product_id"] == args.product), None)
    if not it:
        sys.exit(f"Không thấy {args.session} {args.product} (phía bo thì không có)")
    print("=== system\n" + SYSTEM.format(categories=", ".join(CATEGORIES)))
    print("\n=== user\n" + user_message(it))
    g = it["gold"]
    print("\n=== nhãn\n" + json.dumps({k: g.get(k) for k in ("name", "brand", "category", "list_price", "sale_price",
                                                           "claims")}, ensure_ascii=False))


# ---------------------------------------------------------------- chấm

def norm(s: str, accents: bool = True) -> str:
    s = unicodedata.normalize("NFC", (s or "").lower())
    s = re.sub(r"\([^)]*\)", " ", s)  # nhãn hay ghi mã trong ngoặc: "(mã 1)"
    if not accents:
        s = "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn").replace("đ", "d")
    return " ".join(re.findall(r"\w+", s))


def token_f1(a: str, b: str) -> float:
    ta, tb = norm(a).split(), norm(b).split()
    if not ta and not tb:
        return 1.0
    common = sum((collections.Counter(ta) & collections.Counter(tb)).values())
    if not common:
        return 0.0
    p, r = common / len(ta), common / len(tb)
    return 2 * p * r / (p + r)


def match_claims(pred: list[str], gold: list[str], thr: float = 0.5) -> int:
    """Ghép một-một claim đoán với claim nhãn theo F1 từ cao xuống, tính cặp ≥ thr."""
    pairs = sorted(((token_f1(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gold)), reverse=True)
    used_p, used_g, n = set(), set(), 0
    for f, i, j in pairs:
        if f >= thr and i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            n += 1
    return n


def score(items: list[dict], cards: dict[str, dict]) -> tuple[dict, list[dict]]:
    c = collections.Counter()
    name_f1, rows = [], []
    for it in items:
        card = cards.get(it["key"])
        if card is None:
            continue
        g = it["gold"]
        c["n"] += 1
        if "raw" in card:
            c["raw"] += 1
            card = {"name": "", "brand": "", "category": "", "list_price": None, "sale_price": None, "claims": []}
        f = token_f1(card["name"], g.get("name") or "")
        name_f1.append(f)
        c["name_ok"] += f >= 0.5
        gb, pb = norm(g.get("brand") or "", False).replace(" ", ""), norm(card["brand"], False).replace(" ", "")
        c["brand_ok"] += gb == pb
        c["brand_gold"] += bool(gb)
        c["brand_pred"] += bool(pb)
        c["brand_tp"] += bool(gb) and gb == pb
        grp = "single" if it["shop"] in SHOP_BRAND else "multi"
        c[f"brand_{grp}_n"] += 1
        c[f"brand_{grp}_ok"] += gb == pb
        c["cat_ok"] += card["category"] == g.get("category")
        for k in ("sale_price", "list_price"):
            gv, pv = g.get(k), card[k]
            c[f"{k}_ok"] += gv == pv
            if gv is not None:
                c[f"{k}_gold"] += 1
                c[f"{k}_hit"] += pv == gv
            elif pv is not None:
                c[f"{k}_invented"] += 1
            c[f"{k}_pred"] += pv is not None
        gc, pc = g.get("claims") or [], card["claims"]
        m = match_claims(pc, gc)
        c["claim_tp"] += m
        c["claim_pred"] += len(pc)
        c["claim_gold"] += len(gc)
        rows.append({"key": it["key"], "side": it["side"], "shop": it["shop"], "category": g.get("category"),
                     "name_gold": g.get("name"), "name_pred": card["name"], "name_f1": round(f, 2),
                     "brand_gold": g.get("brand") or "", "brand_pred": card["brand"],
                     "list_gold": g.get("list_price"), "list_pred": card["list_price"],
                     "sale_gold": g.get("sale_price"), "sale_pred": card["sale_price"],
                     "price_hint": card.get("price_hint", ""),
                     "claims_gold": "; ".join(gc), "claims_pred": "; ".join(pc), "claims_match": m,
                     "note_gold": g.get("note") or ""})
    c["name_f1_mean"] = sum(name_f1) / len(name_f1) if name_f1 else 0
    return c, rows


def ratio(a: int, b: int) -> str:
    return f"{a}/{b} ({a / b:.0%})" if b else "–"


def prf(tp: int, n_pred: int, n_gold: int) -> str:
    p = tp / n_pred if n_pred else 0
    r = tp / n_gold if n_gold else 0
    return f"P {p:.2f} R {r:.2f} F1 {2 * p * r / (p + r) if p + r else 0:.2f}"


# 27/11: mốc dưới cho giá, không dùng LLM: lấy con số tiền viết bằng chữ số cuối cùng host nói trong đoạn món
# ("199k", "1,2 triệu", "250 nghìn"). ASR hay viết số bằng chữ ("hai trăm năm mươi nghìn") nên mốc này bỏ sót nhiều.
_RX_PRICE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(k|nghìn|ngàn|triệu|tr)", re.I)


def regex_price(lines: list[str]) -> int | None:
    last = None
    for ln in lines:
        for num, unit in _RX_PRICE.findall(ln.split("] ", 1)[-1]):
            v = float(num.replace(",", "."))
            last = int(round(v * (1_000_000 if unit.lower() in ("triệu", "tr") else 1000)))
    return last


def cmd_baseline(args) -> None:
    items = [it for it in load_items(args.side) if it["lines"]]
    c = collections.Counter()
    for it in items:
        g, p = it["gold"].get("sale_price"), regex_price(it["lines"])
        c["ok"] += g == p
        if g is not None:
            c["gold"] += 1
            c["hit"] += p == g
        elif p is not None:
            c["inv"] += 1
    n = len(items)
    print(f"== regex baseline (last digit price in product segment), side {args.side}: {n} products")
    print(f"sale_price right (incl. both empty) {c['ok']}/{n} ({c['ok'] / n:.0%}); labeled price {c['hit']}/{c['gold']}; "
          f"invented {c['inv']}/{n - c['gold']}")


def cmd_eval(args) -> None:
    items = load_items(args.side)
    folder = out_dir(args.model, args.thinking, providers.variant(args))
    cards = {}
    for it in items:
        path = folder / f"{it['key']}.json"
        if path.exists():
            cards[it["key"]] = json.loads(path.read_text(encoding="utf-8"))["card"]
    if not cards:
        sys.exit(f"Chưa có câu trả lời nào ở {folder.relative_to(ROOT)}: chạy `run --side {args.side}` trước")
    c, rows = score(items, cards)
    n = c["n"]
    lines = [f"== {args.model}, prompt {PROMPT_VERSION}, phía {args.side}: {n}/{len(items)} món có câu trả lời"
             + (f", {c['raw']} không ra json" if c["raw"] else ""),
             "Đầu vào: lời host trong các đoạn món theo nhãn người (tách món đúng); so với thẻ trong nhãn.",
             "",
             f"tên        F1 từ trung bình {c['name_f1_mean']:.2f}; F1 ≥ 0,5: {ratio(c['name_ok'], n)}",
             f"brand      đúng (kể cả cùng trống) {ratio(c['brand_ok'], n)}; khi có ghi: "
             f"{prf(c['brand_tp'], c['brand_pred'], c['brand_gold'])} (nhãn có brand {c['brand_gold']} món)",
             f"           kênh một hãng {ratio(c['brand_single_ok'], c['brand_single_n'])}; kênh nhiều hãng {ratio(c['brand_multi_ok'], c['brand_multi_n'])}",
             f"ngành      đúng {ratio(c['cat_ok'], n)}"]
    for k, label in (("sale_price", "giá bán"), ("list_price", "giá gốc")):
        lines.append(f"{label:<10} đúng (kể cả cùng trống) {ratio(c[k + '_ok'], n)}; nhãn có giá {c[k + '_gold']} món, "
                     f"đoán đúng {ratio(c[k + '_hit'], c[k + '_gold'])}; nhãn trống mà đoán ra giá "
                     f"{ratio(c[k + '_invented'], n - c[k + '_gold'])}")
    lines.append(f"claims     ghép một-một F1 từ ≥ 0,5: {prf(c['claim_tp'], c['claim_pred'], c['claim_gold'])} "
                 f"({c['claim_tp']} cặp; đoán {c['claim_pred']}, nhãn {c['claim_gold']})")
    # 27/11: giá nhãn có nằm đâu đó trong thẻ không (ô giá, giá gốc, danh sách prices của v7, hay con số trong
    # price_hint): shop đọc thẻ vẫn thấy được giá đúng dù ô sale_price trống / chọn giá khác.
    byk = {it["key"]: it for it in items}

    def seen(cd: dict) -> set:
        hint_nums = {to_int_price(m) for m in re.findall(r"\d[\d.,]*\s*(?:k|nghìn|ngàn|triệu|tr|đ)?",
                                                         cd.get("price_hint") or "")}
        return ({cd.get("sale_price"), cd.get("list_price")} | {x.get("gia") for x in cd.get("prices") or []}
                | hint_nums) - {None}

    gold_has = [k for k in cards if byk[k]["gold"].get("sale_price") is not None]
    lines.append("giá nhãn có trong thẻ (ô giá, giá gốc, prices hay price_hint): "
                 + ratio(sum(byk[k]["gold"]["sale_price"] in seen(cards[k]) for k in gold_has), len(gold_has)))
    quoted = [k for k in cards if "sale_quote" in cards[k]]
    if quoted:  # v7: LLM trích nguyên văn câu báo giá
        with_p = [k for k in quoted if cards[k].get("sale_price") is not None]
        ok = {k for k in with_p if quote_grounded(byk[k]["lines"], cards[k]["sale_quote"])}
        gold = {k: byk[k]["gold"].get("sale_price") for k in quoted}
        kept = {k: (cards[k]["sale_price"] if k in ok else None) for k in quoted}
        lines.append(f"sale_quote: {len(with_p)} món có giá, câu trích khớp lời host {ratio(len(ok), len(with_p))}; "
                     "chỉ giữ giá có câu trích khớp: nhãn có giá đúng "
                     + ratio(sum(kept[k] == gold[k] for k in quoted if gold[k] is not None),
                             sum(gold[k] is not None for k in quoted))
                     + ", bịa " + ratio(sum(kept[k] is not None for k in quoted if gold[k] is None),
                                       sum(gold[k] is None for k in quoted)))
        for k in sorted(set(with_p) - ok):
            lines.append(f"  quote not found | {k[3:48]:<45} | {cards[k]['sale_price']} | {cards[k]['sale_quote'][:90]}")
    hints = [r for r in rows if r.get("price_hint")]
    if hints:  # không chấm tự động được (nhãn chỉ có chữ trong note): in ra để người đọc
        lines.append(f"\nprice_hint: {len(hints)} món có ({sum(r['sale_gold'] is None for r in hints)} món nhãn trống "
                     "giá). Đọc tay, so với note của nhãn:")
        for r in hints:
            lines.append(f"  {r['key'][3:48]:<45} nhãn {r['sale_gold']} | đoán {r['sale_pred']} | {r['price_hint']}")
            lines.append(f"  {'':<45} note: {r['note_gold'][:160]}")
    by = collections.defaultdict(list)
    for r in rows:
        by[r["category"]].append(r)
    lines.append("\nTheo ngành: món | tên F1 | giá bán đúng (nhãn có giá) | brand đúng")
    for cat, rs in sorted(by.items()):
        has = [r for r in rs if r["sale_gold"] is not None]
        lines.append(f"  {cat:<11}{len(rs):>4} | {sum(r['name_f1'] for r in rs) / len(rs):.2f} | "
                     f"{ratio(sum(r['sale_pred'] == r['sale_gold'] for r in has), len(has))} | "
                     f"{ratio(sum(norm(r['brand_gold'], False) == norm(r['brand_pred'], False) for r in rs), len(rs))}")
    text = "\n".join(lines)
    print(text)
    (folder / f"eval_{args.side}.txt").write_text(text + "\n", encoding="utf-8")
    with (folder / f"eval_{args.side}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nTừng món: {(folder / f'eval_{args.side}.csv').relative_to(ROOT)} (mở bằng Excel)")


def main() -> None:
    global TEXT, PROMPT_VERSION, SYSTEM
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("show", help="in prompt + đầu vào của một món")
    p.add_argument("session")
    p.add_argument("product")
    p = sub.add_parser("baseline", help="mốc dưới cho giá bằng regex, không gọi LLM")
    p.add_argument("--side", default="test", choices=["train", "test", "all"])
    for name in ("run", "eval"):
        p = sub.add_parser(name)
        p.add_argument("--side", default="test", choices=["train", "test", "all"])
        # --provider deepseek | uit-qwen | uit-gemma, kèm --model, --thinking (và phần gọi API cho run)
        # 15/11: max_tokens 4096 thì 9/40 món hết chỗ giữa lúc suy nghĩ (finish_reason length, nội dung rỗng)
        providers.add_args(p, call=name == "run", max_tokens=16384)
        if name == "run":
            p.add_argument("--limit", type=int, default=0, help="chỉ chạy chừng này món đầu")
            p.add_argument("--sample", type=int, default=0, help="rút ngẫu nhiên chừng này món (seed --seed)")
            p.add_argument("--seed", type=int, default=363)
            p.add_argument("--sessions", default="", help="chỉ các phiên này, cách nhau dấu phẩy")
    for p in sub.choices.values():
        add_text_arg(p)
        p.add_argument("--prompt", default=PROMPT_VERSION, choices=list(PROMPTS), help="bản prompt thẻ món (27/11: v4)")
    args = ap.parse_args()
    TEXT = args.text
    PROMPT_VERSION = getattr(args, "prompt", PROMPT_VERSION)
    SYSTEM = PROMPTS[PROMPT_VERSION]
    if args.cmd not in ("show", "baseline"):
        providers.resolve(args)
    {"show": cmd_show, "run": cmd_run, "eval": cmd_eval, "baseline": cmd_baseline}[args.cmd](args)


if __name__ == "__main__":
    main()
