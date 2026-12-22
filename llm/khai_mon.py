"""Khai món trong đoạn (18/12): một lượt LLM cho mỗi món đoán, liệt kê những thứ host bán trong đoạn của món đó
(món chính, món riêng, biến thể, combo, quà tặng), mỗi thứ kèm câu bắt đầu và câu trích.

Tách món còn gộp hai món vào một đoạn (tập phát triển: 19/229 món nhãn không có món đoán riêng; tập kiểm tra giữ riêng:
5/71). Lượt này không sửa lỗi gộp (F1 tách món giữ nguyên), nó làm lỗi gộp lộ ra: món bị gộp vẫn có tên và mốc giờ
trên báo cáo để shop thấy.

Prompt `khai_v6` (suy nghĩ minimal, kèm tên các món đoán trước trong buổi), chọn trên tập phát triển trong 6 biến thể,
rồi chạy một lần trên tập kiểm tra giữ riêng, cấu hình tách món chốt (Gemini 3 Flash v2c), Sonnet 5 chấm tên:
  - món bị gộp được khai đúng tên, mốc trong quãng thật ±30 giây: phát triển 12/19 (chỉ tên đoạn: 2/19),
    kiểm tra 4/5 (chỉ tên đoạn: 1/5; thêm thẻ v7 vẫn 1/5);
  - kiểm tra: 2,33 mục mỗi món đoán, 7% mục không ứng với món nhãn nào (phát triển 2,21 mục, 17%);
  - khoảng 0,0013–0,0018 USD mỗi món đoán (Gemini 3 Flash qua Kaggle; phát triển, kiểm tra).
Món mà câu không thuộc món đoán nào thì lượt này không thấy (phát triển 4/19, kiểm tra 1/5).
"""
from __future__ import annotations

import json
import re

import card

PROMPT_VERSION = "khai_v6"
THINKING = "minimal"
MAX_TOKENS = 8192
MAX_PREV = 20  # số tên món đoán trước đưa vào prompt (gần nhất)
KINDS = ("mon_chinh", "mon_rieng", "bien_the", "combo", "qua_tang")

SYSTEM = """\
Bạn đọc lời host trong MỘT đoạn của buổi livestream bán hàng tiếng Việt. Chữ do máy nghe chép lại nên tên hãng có thể \
méo. Máy tách món đã gom đoạn này thành một món, nhưng đoạn có thể chứa nhiều thứ host BÁN: hai món cùng loại (khác \
dòng, khác công suất, khác size), biến thể, combo, quà tặng. Hãy liệt kê những thứ host ĐANG BÁN trong đoạn, mỗi thứ \
một mục, theo thứ tự host bắt đầu bán:
- "ten": tên ngắn đủ nhận ra (hãng, loại hàng, dòng, size, màu nếu host có nói).
- "loai": "mon_chinh" (món host bán nhiều nhất trong đoạn, đúng một mục), "mon_rieng" (một món khác host bán ngay \
trong đoạn), "bien_the" (phiên bản khác của cùng món: size, màu, mùi, dung tích), "combo" (gói nhiều món bán chung), \
"qua_tang" (đồ tặng kèm).
- "ban": bằng chứng host bán mục đó trong đoạn: "gia" (nói giá), "ma" (nói mã giỏ, số ghim), "chot" (kêu khách mua, \
chốt đơn), "gioi_thieu" (giới thiệu kỹ món nhưng chưa thấy giá, mã hay lời chốt).
- "cau_dau": mã câu (dạng s0123) nơi host bắt đầu bán mục đó.
- "trich": trích nguyên văn ngắn (dưới 20 chữ) từ câu đó, cho thấy mục đó.
KHÔNG liệt kê: món host chỉ nhắc qua khi trả lời comment, tư vấn dùng kèm, so sánh với món khác, hay hẹn bán sau mà \
trong đoạn không giới thiệu và bán. Không bịa. Host nhắc lại món cũ thì không tạo mục mới. Đoạn chỉ bán một món thì \
trả một mục. Trả lời đúng một đối tượng json, không viết gì thêm:
{"items": [{"ten": "...", "loai": "mon_chinh", "ban": "gia", "cau_dau": "s0001", "trich": "..."}]}"""
PROMPTS = {PROMPT_VERSION: SYSTEM}


def line(utt_id: str, start: float, text: str) -> str:
    """Một dòng lời host như prompt cần: mã câu, mốc giờ, lời."""
    return f"{utt_id} [{card.mmss(start)}] {text}"


def user_message(lines: list[str], prev_names: list[str]) -> str:
    """Tên các món đoán trước (nếu có, tối đa MAX_PREV tên gần nhất) rồi lời host trong đoạn."""
    before = list(prev_names)[-MAX_PREV:]
    msg = ("Các món đã bán ở các đoạn trước trong buổi (host quay lại món nào thì ghi đúng tên đó):\n"
           + "\n".join(f"- {x}" for x in before) + "\n\n") if before else ""
    return msg + "Lời host trong đoạn (mã câu, mốc giờ, lời):\n" + "\n".join(lines)


def messages(lines: list[str], prev_names: list[str], prompt: str = PROMPT_VERSION) -> list[dict]:
    return [{"role": "system", "content": PROMPTS.get(prompt, SYSTEM)},
            {"role": "user", "content": user_message(lines, prev_names)}]


def parse_items(content: str) -> list[dict] | None:
    """Danh sách mục trong câu trả lời; None khi không đọc được (json hỏng, thiếu "items")."""
    m = re.search(r"\{.*\}", content or "", re.S)
    try:
        d = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None
    if not isinstance(d, dict) or not isinstance(d.get("items"), list):
        return None
    return [x for x in d["items"] if isinstance(x, dict) and x.get("ten")]


def ground(items: list[dict], utts: list[dict], texts: dict[str, str], mine: list[int]) -> list[dict]:
    """Gắn mỗi mục vào câu của host: mã câu LLM trả (`cau_dau`), không có thì tìm câu trích trong lời của món.

    `utts`: mọi câu của buổi ({utt_id, start, ...}); `mine`: chỉ số các câu của món. Mỗi mục ra
    {ten, loai, ban, utt_id, t, trich, trich_ok}; `t` là None khi không định vị được câu nào, `trich_ok` là câu trích có
    thật trong lời host của món hay không (None khi không có câu trích)."""
    idx = {u["utt_id"]: u for u in utts}
    own = [utts[i] for i in mine]
    lines = [texts.get(u["utt_id"], "") for u in own]
    out = []
    for it in items:
        quote = str(it.get("trich") or "").strip()
        x = idx.get(str(it.get("cau_dau") or "").strip())
        if x is None and own and quote:
            j = card.quote_line(lines, quote)
            x = own[j] if j is not None else None
        loai = str(it.get("loai") or "").strip().lower()
        out.append({"ten": str(it["ten"]).strip(), "loai": loai if loai in KINDS else "khac",
                    "ban": str(it.get("ban") or "").strip(), "utt_id": x["utt_id"] if x else None,
                    "t": round(float(x["start"]), 3) if x else None, "trich": quote[:200],
                    "trich_ok": card.quote_grounded(lines, quote) if quote else None})
    return out


def prev_names(labels: list, code, names: dict) -> list[str]:
    """Tên các món đoán xuất hiện lần đầu trước món `code`, theo thứ tự xuất hiện (`labels`: món của từng câu)."""
    first: dict = {}
    for i, c in enumerate(labels):
        if c is not None and c not in first:
            first[c] = i
    me = first.get(code)
    if me is None:
        return []
    return [names.get(c) or "" for c, i in sorted(first.items(), key=lambda kv: kv[1]) if i < me]


def worth_showing(items: list[dict]) -> bool:
    """Báo cáo chỉ hiện danh sách khi nó nói thêm điều gì: từ 2 mục trở lên, hoặc có một món riêng."""
    return len(items) >= 2 or any(x.get("loai") == "mon_rieng" for x in items)
