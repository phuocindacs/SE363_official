"""Chấm clip highlight theo thang điểm (highlight/thang_diem_clip_v1.md): LLM chấm mọi clip, người chấm một mẫu nhỏ
để kiểm LLM (25/11, Daniel chọn cách 2).

    python highlight/cham_clip.py clips --side train        # mọi clip không trùng nhau của từng món nhãn
                                                             # → data/highlight/clips_train.json
    python highlight/cham_clip.py judge --side train [--sample 10]   # Gemini 3 Flash (proxy Kaggle) chấm 5 tiêu chí
    python highlight/cham_clip.py trang --n 25              # rút 25 clip train → handoff/cham_clip.html (chấm offline)
    python highlight/cham_clip.py tinh data/labels/kiem/cham_clip_ratings_Daniel.json [file người khác ...]
                                                             # người với LLM (từng tiêu chí, mức đạt), người với người
    python highlight/cham_clip.py show --side train         # LLM: % clip đạt theo hạng, theo shop

Clip: như `chon_hl.py topk` nhưng không giới hạn số clip (k = 99): xếp ứng viên 30–90 giây theo điểm công thức 3 nhóm
(`weights_g3.json`), bỏ clip chồng ≥ 30% (tIoU) với clip điểm cao hơn. Phía train dùng pha nhãn, phía test dùng pha
PhoBERT + LightGBM như pipeline.

Mức của một clip tính từ 5 tiêu chí bằng luật cố định (`levels`), giống bảng "Điểm và ngưỡng" của thang điểm; LLM và
người chỉ chấm tiêu chí (người chấm thêm cảm nhận chung "đăng được / tạm / không" để kiểm ngưỡng). Đổi ngưỡng sau này
không phải chấm lại.
"""
import argparse
import collections
import concurrent.futures as cf
import csv
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for sub in ("llm", "pipeline", "highlight"):
    sys.path.insert(0, str(ROOT / sub))
import card  # noqa: E402
import chon_hl as hl  # noqa: E402
import llm_hl  # noqa: E402
import providers  # noqa: E402
from tien_ich import tiou  # noqa: E402

OUT = ROOT / "data" / "highlight"
KIEM = ROOT / "data" / "labels" / "kiem"
TEMPLATE = HERE / "cham_clip_template.html"
PAGE = ROOT / "handoff" / "cham_clip.html"
MANIFEST = ROOT / "data" / "manifest.csv"
MODEL = "google/gemini-3-flash-preview"
PROMPT_VERSION = "clip_j2"  # 26/11: j2 thành mặc định (bắt trích câu làm bằng chứng, code tự ra điểm); j1, j3 qua --prompt
PROMPTS = ("clip_j1", "clip_j2", "clip_j3", "clip_j4", "clip_j5")
EVIDENCE_PROMPTS = PROMPTS[1:]  # LLM chỉ ra câu làm bằng chứng, code tính điểm (derive)
PHASE_CHECKED = ("clip_j4", "clip_j5")  # câu lạc đề phải được model pha đồng ý, cần u["khac"] (off_topic_ids)
# --thinking. 27/11: mặc định minimal (Gemini 3 Flash gần như không suy nghĩ), rẻ hơn ~4,5 lần, khớp Tân ngang bản
# suy nghĩ (highlight/README.md); kết quả bản suy nghĩ cũ ở thư mục clip_judge_clip_j2 (--thinking default)
THINKING = "minimal"
# --names: tên món đưa LLM (tiêu chí 1 "nhận ra món"). "" = tên trong nhãn; <thư mục thẻ> (vd
# google-gemini-3-flash-preview/v4) = tên thẻ LLM đặt. 27/11: thẻ v4 đặt tên rất dài làm LLM chấm khắt khe hơn.
NAMES = ""
REP = 1  # --rep N: chấm lại lần N vào thư mục riêng (đo độ lệch giữa hai lần chấm cùng đầu vào)
CRIT = ["c1", "c2", "c3", "c4", "c5"]

JUDGE = """\
Bạn chấm một clip highlight cắt từ livestream bán hàng tiếng Việt (chữ do máy nghe chép lại, có thể méo). Shop sẽ đăng \
clip này cho người KHÔNG xem live. Dưới đây là lời host trong lúc bán món "{name}"; các câu trong clip có dấu "»", \
vài câu ngay trước và sau clip để bạn biết clip mở và kết ở đâu.

{lines}

Chấm 5 tiêu chí, mỗi tiêu chí 0, 1 hoặc 2:
- "c1" Nhận ra món: 2 = tên món (hoặc tên + mã) được nói trong khoảng 10 giây đầu clip; 1 = có nói tên nhưng muộn, \
hoặc chỉ "món này", "mã 34"; 0 = cả clip không nhắc tên hay mã món.
- "c2" Lý do để mua: 2 = ít nhất 2 công dụng cụ thể, hoặc host thử trên camera và nói kết quả; 1 = chỉ 1 công dụng \
hoặc khen chung chung ("dùng thích lắm"); 0 = chỉ đọc tên, giá, mã, không nói món dùng để làm gì.
- "c3" Trọn ý: 2 = mở ở câu bắt đầu một ý, kết ở câu kết ý, không cắt giữa đoạn báo giá hay giữa một công dụng; \
1 = đầu hoặc cuối hụt một chút; 0 = mở hoặc kết giữa chừng, người xem không hiểu.
- "c4" Sạch, đúng món: 2 = cả clip nói về món này; 1 = lạc đề tới khoảng 10 giây (đọc tên người comment, chào người \
mới vào, tán gẫu, nhắc món khác); 0 = lạc đề hơn 10 giây hoặc nửa clip là món khác.
- "c5" Giá và kêu chốt: 2 = giá cụ thể kèm ưu đãi hoặc lời kêu chốt; 1 = giá/ưu đãi mơ hồ ("giá rất tốt"), hoặc chỉ \
kêu chốt mà không có giá; 0 = không giá, không kêu chốt.

Trả lời đúng một đối tượng json, không viết gì thêm: {{"c1": 2, "c2": 1, "c3": 2, "c4": 2, "c5": 0, "why": "một câu ngắn"}}"""


# clip_j2 (26/11). Trên 25 clip mẫu, j1 cho đạt loại Giới thiệu 17/22 clip, Tân 10/22; lệch nhiều ở tiêu chí 1 (Tân 0,
# LLM 2: nghi LLM thấy tên món trong đề rồi tưởng host có nói) và LLM viết ra lỗi ("lạc đề khoảng 20 giây") mà vẫn
# cho điểm cao. j2: LLM chỉ chỉ ra câu (mã câu) làm bằng chứng, chưa cho điểm; code đọc giờ của câu và tự tính
# điểm theo đúng chữ của thang điểm (derive_j2). Giờ mỗi câu trong clip ghi "+giây" tính từ đầu clip.
JUDGE2 = """\
Bạn kiểm một clip highlight cắt từ livestream bán hàng tiếng Việt (chữ do máy nghe chép lại, có thể méo). Shop sẽ đăng \
clip này cho người KHÔNG xem live, nên chỉ tính những gì host NÓI RA trong clip. Món đang bán: "{name}" (tên này do \
người gán nhãn đặt, host có thể không hề nói tên này; chỉ dùng để biết clip phải nói về món nào).

Các câu trong clip có dấu "»" và "+giây" tính từ đầu clip; vài câu trước và sau clip (không dấu) để bạn biết clip mở \
và kết ở đâu.

{lines}

Chỉ ra bằng chứng bằng mã câu (s....) của câu có dấu "»". Không thấy thì để rỗng, đừng đoán.
- "ten": câu ĐẦU TIÊN trong clip mà host gọi được món là gì (loại hàng, tên dòng hoặc hãng, vd "kem chống nắng bí \
đao", "sạc dự phòng Anker"). "món này", "em này", "cái này", "mã 12" KHÔNG tính là tên.
- "ma": câu đầu tiên trong clip host đọc mã / số thứ tự món (vd "mã 12", "số 5 trong giỏ"); không có thì "".
- "cong_dung": các câu nói một công dụng hay đặc điểm CỤ THỂ của món (vd "thấm hút 12 tiếng", "pin 20.000 mAh"), \
mỗi phần tử {{"cau": "s....", "y": "công dụng, vài chữ"}}; cùng một công dụng nói lại thì chỉ ghi một lần. Khen chung \
("dùng thích lắm", "xịn lắm", "chất lượng") không tính.
- "khen_chung": true nếu host có khen chung chung về món.
- "thu": câu host tả việc đang thử món trên camera và nói kết quả (vd "thoa lên tay thấy thấm nhanh"); không có thì "".
- "lac_de": mọi câu trong clip KHÔNG nói về món này: đọc tên / chào người xem, trả lời câu hỏi không về món, tán gẫu, \
nói về món khác, nhạc hay hát.
- "mo_tron": true nếu câu "»" đầu tiên bắt đầu một ý mới (người xem không cần câu trước mới hiểu); false nếu mở giữa \
chừng một ý đang nói dở (vd giữa lúc đang đọc giá, "rồi cái này nữa nè" nối tiếp câu trước).
- "ket_tron": true nếu câu "»" cuối cùng kết thúc một ý; false nếu ý còn đang nói dở ở câu ngay sau clip.
- "gia": câu nói giá CỤ THỂ có số (vd "còn 279k"); "uu_dai": câu nói ưu đãi cụ thể (giảm bao nhiêu, tặng gì, mua 2 \
tặng 1); "keu_chot": câu kêu chốt đơn / bấm giỏ; "gia_mo_ho": câu nói giá hay ưu đãi mà không có số ("giá rất tốt").

Trả lời đúng một đối tượng json, không viết gì thêm:
{{"ten": "s0012", "ma": "", "cong_dung": [{{"cau": "s0013", "y": "..."}}], "khen_chung": false, "thu": "", \
"lac_de": ["s0020"], "mo_tron": true, "ket_tron": true, "gia": "", "uu_dai": "", "keu_chot": "", "gia_mo_ho": "", \
"why": "một câu ngắn"}}"""


# clip_j3 (26/11), sửa 2 chỗ j2 khắt khe hơn thang điểm (xem trên 22 clip Tân chấm, bỏ sunhouse_0115):
# - j2 tính kêu chốt, mời comment chiều cao cân nặng để tư vấn size là lạc đề (anker p01: 50 giây "lạc đề" toàn câu
#   "cả nhà comment cho em"), trong khi thang điểm chỉ kể đọc tên / chào người xem, tán gẫu, món khác;
# - mở / kết chỉ có đúng / sai nên "hụt một chút" (1 điểm) bị gộp với "giữa chừng" (0 điểm).
_J2_LACDE = ('- "lac_de": mọi câu trong clip KHÔNG nói về món này: đọc tên / chào người xem, trả lời câu hỏi không '
             'về món, tán gẫu, nói về món khác, nhạc hay hát.')
_J3_LACDE = ('- "lac_de": các câu trong clip lạc khỏi món này: đọc tên / chào / cảm ơn người xem, trả lời câu hỏi '
             'không về món, tán gẫu, nói về món khác, nhạc hay hát. KHÔNG tính là lạc đề: kêu chốt, nhắc bấm giỏ, mời '
             'comment hay hỏi chiều cao cân nặng, loại da... để tư vấn món này, nói ưu đãi chung của phiên đang áp cho '
             'món này.')
_J2_MOKET = ('- "mo_tron": true nếu câu "»" đầu tiên bắt đầu một ý mới (người xem không cần câu trước mới hiểu); false '
             'nếu mở giữa chừng một ý đang nói dở (vd giữa lúc đang đọc giá, "rồi cái này nữa nè" nối tiếp câu trước).\n'
             '- "ket_tron": true nếu câu "»" cuối cùng kết thúc một ý; false nếu ý còn đang nói dở ở câu ngay sau clip.')
_J3_MOKET = ('- "mo": cách clip mở ở câu "»" đầu tiên: "tron" = bắt đầu một ý, người xem không cần câu trước vẫn hiểu; '
             '"hut_chut" = hơi hụt nhưng vẫn hiểu (vd mở bằng "rồi", "nha", "cái này nữa nè"); "giua_chung" = mở giữa '
             'một ý đang nói dở, người xem không hiểu đang nói gì (vd giữa lúc đọc giá hay giữa một công dụng).\n'
             '- "ket": cách clip kết ở câu "»" cuối: "tron" = kết xong một ý; "hut_chut" = ý sau còn tiếp chút ít nhưng '
             'clip vẫn trọn; "giua_chung" = cắt ngang khi ý đang nói dở.')
JUDGE3 = (JUDGE2.replace(_J2_LACDE, _J3_LACDE).replace(_J2_MOKET, _J3_MOKET)
          .replace('"lac_de": ["s0020"], "mo_tron": true, "ket_tron": true,', '"lac_de": [], "mo": "tron", "ket": "tron",'))
assert JUDGE3.count("KHÔNG tính là lạc đề") == 1 and JUDGE3.count('"giua_chung"') == 2 and "mo_tron" not in JUDGE3


# clip_j4 (24/12) = clip_j2 + 2 chỗ, vẫn một lượt gọi mỗi clip:
# - hỏi thêm câu host đang thử món ("canh_thu"), đặt SAU CÙNG để không kéo câu trả lời của các mục khác. Chỉ để gắn
#   nhãn "có cảnh thử món", không cộng điểm;
# - LLM hay kể câu kêu chốt, câu giá, câu tư vấn là lạc đề. Code chỉ giữ câu lạc đề mà model pha (3 nhóm) cũng xếp vào
#   nhóm KHAC (keep_off_topic).
# Mặc định vẫn là clip_j2; bật bằng LIVECLIP_CLIP_PROMPT=clip_j4 (live) hay --clip-prompt clip_j4 (run_session.py).
_J4_THU = ('- "canh_thu": mã MỌI câu host nói trong lúc đang thao tác thử món trên camera: thoa, quẹt, bóp ra tay, lau, '
           'xịt, mặc / đeo thử, nấu, bấm nút, mở nắp, tháo lắp. Không cần nói kết quả. Không có thì [].')
_J2_CUOI, _J2_WHY = "\n\nTrả lời đúng một đối tượng json", '"why": "một câu ngắn"'
JUDGE4 = (JUDGE2.replace(_J2_CUOI, "\n" + _J4_THU + _J2_CUOI)
          .replace(_J2_WHY, _J2_WHY + ', "canh_thu": ["s0015"]'))
assert JUDGE4.count('"canh_thu"') == 2
JUDGES = {"clip_j2": JUDGE2, "clip_j3": JUDGE3, "clip_j4": JUDGE4, "clip_j5": JUDGE4}

# clip_j5 (25/12) = câu hỏi và câu trả lời y hệt clip_j4, chỉ đổi cách tính điểm: một điểm trên 100 cộng từ bốn mục
# (points) thay cho 5 tiêu chí 0–2 và hai loại Giới thiệu / Chốt deal. Giá không cộng điểm, chỉ hiện nhãn "có giá".
PASS_AT, SHOW_AT, MIN_REASON = 60, 30, 20  # điểm để Đạt, điểm để còn đưa shop, điểm "lý do để mua" tối thiểu để Đạt


def points(sc: dict) -> dict:
    """Điểm 100 của một clip từ bằng chứng của derive_j2. "muc" là bốn dòng (điểm, tối đa, lý do) để trang web và báo
    cáo in ra; "thieu" nói clip còn thiếu gì để Đạt."""
    e = sc["evidence"]
    n, thu, s = len(e["cong_dung"]), bool(e["thu"]), round(e["ten_s"] or 0)
    ly_do = min(10 * (n + 2 * thu), 40)  # mỗi công dụng 10, thử món có kết quả bằng 2 công dụng
    mon = 20 if sc["c1"] == 2 else 10 if e["ten"] else 5 if e["ma"] else 0
    tron = 10 * e["mo_tron"] + 10 * e["ket_tron"]
    sach = max(0, 20 - 2 * e["lac_de_s"])  # trừ 2 điểm mỗi giây lạc đề
    tong = round(ly_do + mon + tron + sach)
    vi_mon = ((f"nói tên sau {s} giây" if s else "nói tên ngay đầu clip") if mon == 20 else f"nói tên muộn, sau {s} giây"
              if mon == 10 else "chỉ đọc mã, không nói tên" if mon else "không nói tên hay mã")
    vi_tron = {20: "mở và kết trọn ý", 0: "mở và kết đều giữa chừng"}.get(
        tron, "kết giữa chừng" if e["mo_tron"] else "mở giữa chừng")
    rows = [("Lý do để mua", ly_do, 40, ", ".join([f"{n} công dụng"] * (n > 0) + ["có thử món"] * thu)
             or "chưa có công dụng cụ thể"),
            ("Nhận ra món", mon, 20, vi_mon), ("Trọn ý", tron, 20, vi_tron),
            ("Đúng món", round(sach), 20, f"{e['lac_de_s']:.0f} giây ngoài lề" if e["lac_de"] else "không lạc đề")]
    p = {"tong": tong, "ly_do": ly_do, "mon": mon, "gia": bool(e["gia"]),
         "muc": [dict(zip(("ten", "diem", "toi_da", "vi"), r)) for r in rows]}
    lv = points_level(p)
    p["thieu"] = ("" if lv == "dat" else "không biết đang bán món gì" if not mon else
                  "cần ít nhất 2 lý do để mua" if ly_do < MIN_REASON else f"cần thêm {PASS_AT - tong} điểm")
    return p


def points_level(p: dict) -> str:
    """Đạt: từ 60 điểm và có ít nhất 2 lý do để mua. Chưa đạt: dưới 30 điểm, hoặc không biết đang bán gì."""
    if p["tong"] < SHOW_AT or not p["mon"]:
        return "khong"
    return "dat" if p["tong"] >= PASS_AT and p["ly_do"] >= MIN_REASON else "tam"


def off_topic_ids(utts: list[dict], probs: list[list[float]]) -> set[str]:
    """Mã các câu model pha xếp vào nhóm KHAC (pha 3 nhóm; bằng điểm nhau thì tính là KHAC)."""
    if "KHAC" not in hl.PHASES:
        sys.exit(f"{PROMPT_VERSION} cần pha 3 nhóm (BAN / GIA_CHOT / KHAC)")
    k = hl.PHASES.index("KHAC")
    return {x["utt_id"] for x, p in zip(utts, probs) if p[k] >= max(p)}


def keep_off_topic(ans: dict, khac: set[str]) -> dict:
    """Bỏ khỏi "lac_de" những câu model pha không xếp vào nhóm KHAC."""
    ld = ans.get("lac_de")
    code = lambda x: str((x.get("cau") if isinstance(x, dict) else x) or "").strip()  # noqa: E731
    return {**ans, "lac_de": [x for x in ld if code(x) in khac] if isinstance(ld, list) else []}


def derive(ans: dict, u: dict, c: dict) -> dict:
    """Điểm của một clip theo PROMPT_VERSION đang dùng. PHASE_CHECKED cần u["khac"] (off_topic_ids)."""
    if PROMPT_VERSION in PHASE_CHECKED:
        ans = keep_off_topic(ans, u["khac"])
    sc = derive_j2(ans, u, c)
    return {**sc, "points": points(sc)} if PROMPT_VERSION == "clip_j5" else sc


def plain_ids(text: str, utts: list[dict]) -> str:
    """Đổi mã câu (s0132) trong lời nhận xét thành giờ của câu trong buổi (12:57): người xem không biết mã câu là gì."""
    at = {x["utt_id"]: int(x["start"]) for x in utts}
    return re.sub(r"\bs\d{4,}\b", lambda m: f"{at[m[0]] // 60}:{at[m[0]] % 60:02d}" if m[0] in at else m[0], text)


def derive_j2(ans: dict, u: dict, c: dict) -> dict:
    """Điểm 5 tiêu chí tính từ bằng chứng của clip_j2, theo đúng chữ của thang điểm. Mã câu ngoài clip bị bỏ."""
    utts = u["utts"]
    inside = {utts[i]["utt_id"]: i for i in range(c["a"], c["b"] + 1)}
    t0 = utts[c["a"]]["start"]

    def ok(x) -> str:
        x = str(x or "").strip()
        return x if x in inside else ""

    def many(xs) -> list[str]:
        out = []
        for x in xs if isinstance(xs, list) else []:
            x = ok(x.get("cau") if isinstance(x, dict) else x)
            if x and x not in out:
                out.append(x)
        return out

    off = lambda x: utts[inside[x]]["start"] - t0  # noqa: E731
    ten, ma = ok(ans.get("ten")), ok(ans.get("ma"))
    c1 = 2 if ten and off(ten) <= 10 else 1 if ten or ma else 0
    cd = many(ans.get("cong_dung"))
    c2 = 2 if len(cd) >= 2 or ok(ans.get("thu")) else 1 if cd or ans.get("khen_chung") is True else 0
    if "mo" in ans or "ket" in ans:  # clip_j3: tron / hut_chut / giua_chung
        mk = [str(ans.get("mo") or ""), str(ans.get("ket") or "")]
        tron = [x == "tron" for x in mk]
        c3 = 2 if all(tron) else 0 if "giua_chung" in mk else 1
    else:
        tron = [ans.get("mo_tron") is True, ans.get("ket_tron") is True]
        c3 = 2 if all(tron) else 1 if any(tron) else 0
    ld = many(ans.get("lac_de"))
    off_s = sum(utts[inside[x]]["end"] - utts[inside[x]]["start"] for x in ld)
    dur = utts[c["b"]]["end"] - t0
    c4 = 0 if off_s > 10 or off_s >= dur / 2 else 1 if off_s > 3 else 2
    gia, deal = ok(ans.get("gia")), ok(ans.get("uu_dai")) or ok(ans.get("keu_chot"))
    c5 = 2 if gia and deal else 1 if gia or deal or ok(ans.get("gia_mo_ho")) else 0
    return {"c1": c1, "c2": c2, "c3": c3, "c4": c4, "c5": c5, "why": plain_ids(str(ans.get("why") or ""), utts)[:300],
            "evidence": {"ten": ten, "ten_s": round(off(ten), 1) if ten else None, "ma": ma, "cong_dung": cd,
                         "thu": ok(ans.get("thu")), "lac_de": ld, "lac_de_s": round(off_s, 1),
                         "mo_tron": tron[0], "ket_tron": tron[1], "gia": gia, "uu_dai_chot": deal,
                         **({"canh_thu": many(ans.get("canh_thu"))} if "canh_thu" in ans else {})}}


SILENCE_S, MIN_LEFT_S = 8, 15  # im lặng từ bao nhiêu giây thì xét cắt; clip còn lại phải dài ít nhất bao nhiêu giây


def trim_silence(sc: dict, u: dict, a: int, b: int) -> tuple[int, int, dict]:
    """clip_j5: bỏ phần đầu clip nằm trước một khoảng im lặng dài, và phần cuối nằm sau, khi phần bỏ đi không có câu nào
    LLM dẫn làm bằng chứng. Có bằng chứng (nhất là cảnh thử món) thì giữ: host im lúc đó là đang thử. Im lặng = khoảng trống
    giữa hai câu. Trả về (a, b, điểm tính lại từ bằng chứng còn trong clip); không gọi thêm LLM."""
    utts, e = u["utts"], sc.get("evidence") or {}
    cited = {e.get(k) for k in ("ten", "ma", "thu", "gia", "uu_dai_chot")} | {*e.get("cong_dung", []), *e.get("canh_thu", [])}
    used = [utts[i]["utt_id"] in cited for i in range(a, b + 1)]
    off = set(e.get("lac_de", []))
    quiet = [i for i in range(a, b) if utts[i + 1]["start"] - utts[i]["end"] >= SILENCE_S]
    a2, b2 = a, b
    head = [i for i in quiet if not any(used[:i + 1 - a])]
    if head:
        a2 = head[-1] + 1
        while a2 < b and utts[a2]["utt_id"] in off and not used[a2 - a]:
            a2 += 1  # câu lạc đề ngay sau chỗ im (cảm ơn khách...) cũng bỏ
    tail = [i for i in quiet if i >= a2 and not any(used[i + 1 - a:])]
    if tail:
        b2 = tail[0]
    if (a2, b2) == (a, b) or utts[b2]["end"] - utts[a2]["start"] < MIN_LEFT_S:
        return a, b, sc
    new = derive_j2({**e, "uu_dai": e.get("uu_dai_chot"), "why": sc.get("why")}, u, {"a": a2, "b": b2})
    return a2, b2, {**new, "points": points(new)}


def clip_lines2(u: dict, c: dict, around: int = 3, cap: int = 80) -> str:
    """Như clip_lines nhưng câu trong clip ghi thêm "+giây" tính từ đầu clip."""
    lo, hi = max(0, c["a"] - around), min(len(u["utts"]) - 1, c["b"] + around)
    if c["b"] - c["a"] + 1 > cap:
        hi = c["a"] + cap
    t0, out = u["utts"][c["a"]]["start"], []
    for i in range(lo, hi + 1):
        x = u["utts"][i]
        mark = f"» +{x['start'] - t0:.0f}s " if c["a"] <= i <= c["b"] else "  "
        out.append(f"{mark}{x['utt_id']} {u['text'].get(x['utt_id'], '')}")
    return "\n".join(out)


# ---------------------------------------------------------------- mức đạt (bảng "Điểm và ngưỡng")

def levels(c: dict) -> dict:
    """Mức loại Giới thiệu (1+2+3+4, tối đa 8) và Chốt deal (1 + ½·2 + 3 + 4 + 5, tối đa 9): dat / tam / khong."""
    if any(c.get(k) is None for k in CRIT):
        return {}
    if c.get("points"):  # clip_j5: một điểm 100, không tách hai loại
        p = c["points"]
        return {"intro": points_level(p), "deal": "", "intro_score": p["tong"], "deal_score": 0, "points": p["tong"]}
    intro = c["c1"] + c["c2"] + c["c3"] + c["c4"]
    deal = c["c1"] + 0.5 * c["c2"] + c["c3"] + c["c4"] + c["c5"]
    li = ("khong" if c["c1"] == 0 or c["c2"] == 0 or intro <= 3 else "dat" if intro >= 6 else "tam")
    ld = ("dat" if deal >= 6.5 and c["c1"] > 0 and c["c5"] > 0 else "tam" if deal >= 4.5 else "khong")
    return {"intro": li, "deal": ld, "intro_score": intro, "deal_score": deal}


# ---------------------------------------------------------------- clip

def video_urls() -> dict[str, str]:
    if not MANIFEST.exists():
        return {}
    with MANIFEST.open(encoding="utf-8-sig") as f:
        return {r["stream_id"]: r.get("video_url") or "" for r in csv.DictReader(f)}


def setup(side: str) -> None:
    hl.use_groups("3")
    if side == "test":  # pha PhoBERT + LightGBM như pipeline
        hl.PHASE_RUNS = ROOT / "data" / "phase_runs" / hl.G3_RUN / "runs"
        hl.PHASE_CFG = hl.G3_CFG


def unit_probs(u: dict, probs: dict | None) -> list[list[float]]:
    """Xác suất pha từng câu: pha máy đoán (tập test) hay pha theo nhãn (probs = None)."""
    if probs is None:
        return hl.gold_probs(u["utts"])
    uniform = [1 / len(hl.PHASES)] * len(hl.PHASES)
    return [probs.get(f"{u['stream_id']}/{x['utt_id']}", uniform) for x in u["utts"]]


def all_clips(side: str) -> list[dict]:
    setup(side)
    w = hl.load_weights()
    probs = hl.phobert_probs("test") if side == "test" else None
    urls = video_urls()
    out = []
    for u in hl.units_of(side):
        utts = u["utts"]
        pr = unit_probs(u, probs)
        cm = hl.comments_of(u["stream_id"])
        for prod, segs in hl.gold_products(u):
            clips = hl.top_clips(utts, pr, cm, segs, w, 99, 0.3)
            for rank, (a, b) in enumerate(clips, 1):
                f = hl.features(utts, pr, cm, a, b, next(s for s in segs if s[0] <= a <= s[1]),
                                segs[0][0] <= a <= segs[0][1])
                t0, t1 = utts[a]["start"], utts[b]["end"]
                hlg, alt = prod.get("highlight"), prod.get("alt_highlight")
                out.append({"id": f"{u['unit']}__{prod['product_id']}__{rank}", "unit": u["unit"],
                            "stream_id": u["stream_id"], "shop": u["shop"], "product_id": prod["product_id"],
                            "name": prod.get("name") or "", "rank": rank, "n_clips": len(clips),
                            "a": a, "b": b, "start": t0, "end": t1, "start_id": utts[a]["utt_id"],
                            "end_id": utts[b]["utt_id"], "score": round(sum(w[x] * f[x] for x in hl.FEATS), 3),
                            "tiou_gold": round(max(tiou([t0, t1], hlg) or 0 if hlg else 0,
                                                   tiou([t0, t1], alt) or 0 if alt else 0), 3),
                            "video": urls.get(u["stream_id"], "")})
    return out


def clip_lines(u: dict, c: dict, around: int = 3, cap: int = 80) -> str:
    """Lời host của món quanh clip: câu trong clip có "»", thêm `around` câu trước/sau (trong món)."""
    lo, hi = max(0, c["a"] - around), min(len(u["utts"]) - 1, c["b"] + around)
    if c["b"] - c["a"] + 1 > cap:
        hi = c["a"] + cap
    return "\n".join(llm_hl.line(u, i, "» " if c["a"] <= i <= c["b"] else "  ") for i in range(lo, hi + 1))


def load_clips(side: str) -> list[dict]:
    f = OUT / f"clips_{side}.json"
    if not f.exists():
        sys.exit(f"Missing {f.relative_to(ROOT)}: run `cham_clip.py clips --side {side}` first")
    return json.loads(f.read_text(encoding="utf-8"))


def cmd_clips(args) -> None:
    clips = all_clips(args.side)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"clips_{args.side}.json").write_text(json.dumps(clips, ensure_ascii=False, indent=0) + "\n",
                                                  encoding="utf-8")
    prods = collections.Counter((c["unit"], c["product_id"]) for c in clips)
    print(f"{len(clips)} clips, {len(prods)} products ({len(clips) / max(len(prods), 1):.1f} per product), "
          f"{sum(c['tiou_gold'] >= 0.5 for c in clips)} overlap the labeled clip (tIoU >= 0.5) "
          f"-> {(OUT / f'clips_{args.side}.json').relative_to(ROOT)}")


# ---------------------------------------------------------------- LLM chấm

def judge_folder(model: str) -> Path:
    return (card.OUT / re.sub(r"[^a-zA-Z0-9.-]+", "-", model)
            / (f"clip_judge_{PROMPT_VERSION}" + (f"_think-{THINKING}" if THINKING != "default" else "")
               + (f"_name-{re.sub(r'[^a-zA-Z0-9.-]+', '-', NAMES)}" if NAMES else "") + (f"_r{REP}" if REP > 1 else "")))


def parse_scores(content: str) -> dict:
    ans = llm_hl.parse(content)
    out = {}
    for k in CRIT:
        try:
            v = int(ans.get(k))
        except (TypeError, ValueError):
            return {}
        if v not in (0, 1, 2):
            return {}
        out[k] = v
    out["why"] = str(ans.get("why") or "")[:300]
    return out


def judged(model: str = MODEL) -> dict[str, dict]:
    folder = judge_folder(model)
    out = {}
    for f in folder.glob("*.json") if folder.exists() else []:
        s = json.loads(f.read_text(encoding="utf-8")).get("scores")
        if s:
            out[f.stem] = s
    return out


def clip_prompt(u: dict, c: dict) -> str:
    name = c.get("name") or "(chưa rõ tên)"
    if PROMPT_VERSION in EVIDENCE_PROMPTS:
        return JUDGES[PROMPT_VERSION].format(name=name, lines=clip_lines2(u, c))
    return JUDGE.format(name=name, lines=clip_lines(u, c))


def steady(la):
    """clip_j5 hỏi Gemini ở nhiệt độ 0: hỏi lại cùng một clip thì mức Đạt ít đổi hơn (6,3% xuống 1,7% số clip, tập phát
    triển), chất lượng ngang. Bản khác giữ cách gọi đã đo; Claude không nhận temperature."""
    if PROMPT_VERSION == "clip_j5" and "gemini" in la.model:
        la.temperature, la.send_sampling = 0, True
    return la


def judge_jobs(jobs: list[tuple[str, dict, dict]], la, folder: Path, label: str = "") -> dict[str, dict]:
    """Chấm (mã clip, unit, clip{a, b, name}) bằng LLM; kết quả lưu folder/<mã>.json, đầu vào không đổi thì dùng lại.
    Trả {mã: điểm 5 tiêu chí} (rỗng nếu LLM trả lời không đọc được). Dùng chung cho `judge` và pipeline/run_session.py."""
    folder.mkdir(parents=True, exist_ok=True)
    la = steady(la)
    out, todo = {}, []
    for cid, u, c in jobs:
        body = providers.make_body(la, [{"role": "user", "content": clip_prompt(u, c)}], max_tokens=8192)
        text = PROMPT_VERSION + json.dumps({k: v for k, v in body.items() if k != "max_tokens"},
                                           sort_keys=True, ensure_ascii=False)
        if PROMPT_VERSION in PHASE_CHECKED:  # điểm còn tuỳ pha của câu: pha đổi thì chấm lại
            text += "|" + ",".join(x["utt_id"] for x in u["utts"][c["a"]:c["b"] + 1] if x["utt_id"] in u["khac"])
        digest = hashlib.sha256(text.encode()).hexdigest()[:16]
        path = folder / f"{cid}.json"
        if path.exists():
            old = json.loads(path.read_text(encoding="utf-8"))
            if old.get("input_hash") == digest and old.get("scores"):
                out[cid] = old["scores"]
                continue
        todo.append((cid, u, c, body, digest, path))
    print(f"{len(jobs)} clips{label}, calling {len(todo)} with {la.model} -> {folder.relative_to(ROOT)}", flush=True)
    if not todo:
        return out
    key = providers.api_key(la)
    t0, done, bad, usage = time.time(), 0, 0, collections.Counter()

    def one(job):
        return job, providers.call(la, key, job[3])

    with cf.ThreadPoolExecutor(la.workers) as ex:
        for f in cf.as_completed([ex.submit(one, j) for j in todo]):
            try:
                (cid, u, c, body, digest, path), data = f.result()
            except RuntimeError as e:
                print(f"  error: {e}", flush=True)
                continue
            content = ((((data or {}).get("choices") or [{}])[0].get("message")) or {}).get("content") or ""
            if PROMPT_VERSION in EVIDENCE_PROMPTS:
                ans = llm_hl.parse(content)
                scores = derive(ans, u, c) if "raw" not in ans else {}
            else:
                scores = parse_scores(content)
            bad += not scores
            out[cid] = scores
            path.write_text(json.dumps({"id": cid, "input_hash": digest, "model": la.model,
                                        "prompt": PROMPT_VERSION, "scores": scores, "content": content,
                                        "usage": data.get("usage")}, ensure_ascii=False, indent=1) + "\n",
                            encoding="utf-8")
            usage.update({k: v for k, v in (data.get("usage") or {}).items() if isinstance(v, int)})
            done += 1
            if done % 25 == 0 or done == len(todo):
                print(f"  [{done}/{len(todo)}] {time.time() - t0:.0f}s", flush=True)
    print(f"Done {done}/{len(todo)}, unparsed {bad} (rerun to retry); tokens in {usage['prompt_tokens']:,}, "
          f"out {usage['completion_tokens']:,}", flush=True)
    return out


def cmd_judge(args) -> None:
    clips = load_clips(args.side)
    if args.sample:
        clips = random.Random(args.seed).sample(clips, min(args.sample, len(clips)))
    if args.ids:
        want = set(args.ids)
        clips = [c for c in clips if c["id"] in want]
    if args.part:  # "k/n": every n-th clip from k, to split one run across several proxy accounts
        k, n = (int(x) for x in args.part.split("/"))
        clips = clips[k - 1::n]
    if PROMPT_VERSION in PHASE_CHECKED:
        setup(args.side)
    units = {u["unit"]: u for u in hl.units_of(args.side)}
    if PROMPT_VERSION in PHASE_CHECKED:
        probs = hl.phobert_probs("test") if args.side == "test" else None
        for u in units.values():
            u["khac"] = off_topic_ids(u["utts"], unit_probs(u, probs))
    if NAMES:  # tên thẻ: data/llm/<NAMES>/<unit>__<product_id>.json; món chưa có thẻ thì giữ tên nhãn
        for c in clips:
            f = card.OUT / NAMES / f"{c['unit']}__{c['product_id']}.json"
            if f.exists():
                c["name"] = (json.loads(f.read_text(encoding="utf-8")).get("card") or {}).get("name") or c["name"]
    la = llm_hl.llm_args(args.provider, args.model, args.workers)
    la.thinking = THINKING
    judge_jobs([(c["id"], units[c["unit"]], c) for c in clips], la, judge_folder(la.model), f" ({args.side})")


def cmd_so(args) -> None:
    """So cách chọn cũ (top k theo công thức) với cách mới (mọi clip LLM cho đạt, không có thì 1 clip tạm).
    Clip của mỗi món là mọi clip không chồng nhau xếp theo công thức (clips --side ...); nhãn đạt do LLM chấm."""
    clips, sc = load_clips(args.side), judged(args.model)
    by = collections.defaultdict(list)
    for c in clips:
        by[(c["unit"], c["product_id"])].append(dict(c, lv=levels(sc[c["id"]]) if c["id"] in sc else {}))
    missing = sum(not c["lv"] for v in by.values() for c in v)
    any_dat = lambda c: "dat" in (c["lv"].get("intro"), c["lv"].get("deal"))  # noqa: E731
    both_no = lambda c: c["lv"].get("intro") == "khong" and c["lv"].get("deal") in ("khong", None)  # noqa: E731
    new = {k: hl.passing_clips(sorted(v, key=lambda c: c["rank"])) for k, v in by.items()}
    methods = {"top 1 (formula)": {k: sorted(v, key=lambda c: c["rank"])[:1] for k, v in by.items()},
               "top 3 (formula, old)": {k: sorted(v, key=lambda c: c["rank"])[:3] for k, v in by.items()},
               "formula, same count as new": {k: sorted(v, key=lambda c: c["rank"])[:len(new[k])]
                                              for k, v in by.items()},
               "all LLM-passing, else 1 'tam' (new)": new,
               "new + formula top 1": {k: new[k] + [c for c in sorted(v, key=lambda c: c["rank"])[:1]
                                                    if c["id"] not in {x["id"] for x in new[k]}]
                                       for k, v in by.items()}}
    n = len(by)
    have = sum(any(any_dat(c) for c in v) for v in by.values())
    lines = [f"== Clip selection, side {args.side}: {n} products, {len(clips)} candidate clips "
             f"({missing} not judged), LLM {args.model} prompt {PROMPT_VERSION}",
             f"products with >= 1 LLM-passing clip among candidates: {have}/{n} ({have / n:.0%})",
             "hit = a delivered clip has tIoU >= 0.5 with the labeled clip or alt; 'passing' and 'fail' are the LLM's "
             "verdicts (on 22 clips Tan rated, 78% of LLM-passing intro clips were passing for Tan)", "",
             "| method | clips / product | clips total | LLM-passing share | LLM-fail share | products given a passing clip "
             "| hit | delivered clips overlapping labeled clip |", "|---|---|---|---|---|---|---|---|"]
    for m, sel in methods.items():
        got = [c for v in sel.values() for c in v]
        hit = sum(any(c["tiou_gold"] >= 0.5 for c in v) for v in sel.values())
        lines.append(f"| {m} | {len(got) / n:.2f} | {len(got)} | {sum(map(any_dat, got)) / len(got):.0%} | "
                     f"{sum(map(both_no, got)) / len(got):.0%} | {sum(any(map(any_dat, v)) for v in sel.values())}/{n} | "
                     f"{hit / n:.0%} | {sum(c['tiou_gold'] >= 0.5 for c in got) / len(got):.0%} |")
    tam = [k for k, v in new.items() if v and v[0]["tam"]]
    cnt = collections.Counter(len(v) for v in new.values())
    lines += ["", f"new: {len(tam)} products get one 'tam, chua dat' clip; clips per product: "
              + ", ".join(f"{k}: {cnt[k]}" for k in sorted(cnt)),
              f"new, first delivered clip = formula top 1 in {sum(v[0]['rank'] == 1 for v in new.values() if v)}/{n} products"]
    text = "\n".join(lines)
    print(text)
    (OUT / f"so_chon_{args.side}.md").write_text(text + "\n", encoding="utf-8")


def cmd_bang(args) -> None:
    """Bảng dễ đọc: mỗi phiên -> mỗi món -> clip theo hạng công thức, kèm mức LLM (và người chấm nếu có)."""
    clips, sc = load_clips(args.side), judged(args.model)
    people = [read_ratings(f) for f in args.ratings]
    short = {"dat": "ĐẠT", "tam": "tạm", "khong": "-"}
    rows, md, last = [], [f"# Clip theo phiên và hạng công thức ({args.side}), LLM {args.model} {PROMPT_VERSION}", "",
                         "Hạng = thứ tự của công thức (1 = điểm cao nhất trong món). GT = loại Giới thiệu, CD = Chốt deal. "
                         "'trùng nhãn' = chồng clip người gán (hoặc alt) tIoU >= 0,5.", ""], None
    for c in sorted(clips, key=lambda c: (c["unit"], c["product_id"], c["rank"])):
        lv = levels(sc[c["id"]]) if c["id"] in sc else {}
        ppl = [(n, levels(r[c["id"]]) if c["id"] in r and all(k in r[c["id"]] for k in CRIT) else None) for n, r in people]
        if (c["unit"], c["product_id"]) != last:
            if last is None or c["unit"] != last[0]:
                md += ["", f"## {c['unit']}", ""]
            md += ["", f"**{c['product_id']} {c['name']}** ({c['n_clips']} clip)", "",
                   "| hạng | giờ | dài | LLM GT | LLM CD | " + " | ".join(f"{n} GT | {n} CD" for n, _ in ppl) +
                   (" | " if ppl else "") + "trùng nhãn |",
                   "|---|---|---|---|---|" + "---|---|" * len(ppl) + "---|"]
            last = (c["unit"], c["product_id"])
        hm = lambda t: f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{int(t % 60):02d}"  # noqa: E731
        pc = "".join(f" {short.get(x['intro'], '?')} | {short.get(x['deal'], '?')} |" if x else " | |" for _, x in ppl)
        md.append(f"| {c['rank']} | {hm(c['start'])} | {c['end'] - c['start']:.0f}s | {short.get(lv.get('intro'), '?')} | "
                  f"{short.get(lv.get('deal'), '?')} |{pc} {'có' if c['tiou_gold'] >= 0.5 else ''} |")
        rows.append({"unit": c["unit"], "product_id": c["product_id"], "name": c["name"], "rank": c["rank"],
                     "n_clips": c["n_clips"], "start": round(c["start"], 1), "end": round(c["end"], 1),
                     "llm_intro": lv.get("intro", ""), "llm_deal": lv.get("deal", ""),
                     **{f"{n}_{k}": (x or {}).get(k, "") for n, x in ppl for k in ("intro", "deal")},
                     "match_label": int(c["tiou_gold"] >= 0.5), "id": c["id"]})
    (OUT / f"bang_clip_{args.side}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with (OUT / f"bang_clip_{args.side}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} clips -> {(OUT / f'bang_clip_{args.side}.md').relative_to(ROOT)} and .csv")


def cmd_show(args) -> None:
    clips = load_clips(args.side)
    sc = judged(args.model)
    rows = [(c, levels(sc[c["id"]])) for c in clips if c["id"] in sc]
    print(f"== LLM ({args.model}) judged {len(rows)}/{len(clips)} clips, side {args.side}")
    for kind in ("intro", "deal"):
        print(f"\n{kind}: share of clips by level")
        by_rank = collections.defaultdict(collections.Counter)
        for c, lv in rows:
            by_rank[min(c["rank"], 4)][lv[kind]] += 1
        for r in sorted(by_rank):
            n = sum(by_rank[r].values())
            print(f"  rank {r if r < 4 else '4+'}: {n:4d} clips | dat {by_rank[r]['dat'] / n:.0%}, "
                  f"tam {by_rank[r]['tam'] / n:.0%}, khong {by_rank[r]['khong'] / n:.0%}")
        prods = collections.defaultdict(list)
        for c, lv in rows:
            prods[(c["unit"], c["product_id"])].append(lv[kind])
        any_ok = sum("dat" in v for v in prods.values())
        print(f"  products with >= 1 'dat' clip: {any_ok}/{len(prods)} = {any_ok / max(len(prods), 1):.0%}")
    gold = [lv["intro"] for c, lv in rows if c["tiou_gold"] >= 0.5]
    if gold:
        print(f"\nclips overlapping the labeled clip: {len(gold)}, intro 'dat' {gold.count('dat') / len(gold):.0%} "
              f"(other clips {sum(lv['intro'] == 'dat' for c, lv in rows if c['tiou_gold'] < 0.5) / max(1, sum(c['tiou_gold'] < 0.5 for c, _ in rows)):.0%})")


# ---------------------------------------------------------------- người chấm

def cmd_trang(args) -> None:
    """Rút mẫu clip train (rải theo hạng và shop, seed cố định) → trang chấm offline. Giữ mẫu cũ nếu đã có."""
    clips = load_clips("train")
    units = {u["unit"]: u for u in hl.units_of("train")}
    old = KIEM / "cham_clip_items.json"
    if old.exists() and not args.new:
        ids = [x["id"] for x in json.loads(old.read_text(encoding="utf-8"))]
        pick = [c for i in ids for c in clips if c["id"] == i]
        print(f"Reusing {len(pick)} clips from {old.name} (use --new to draw again)")
    else:
        rng = random.Random(args.seed)
        by_rank = collections.defaultdict(list)
        for c in clips:
            by_rank[min(c["rank"], 3)].append(c)
        want = {1: round(args.n * 0.4), 2: round(args.n * 0.3)}
        want[3] = args.n - want[1] - want[2]
        pick, used = [], collections.Counter()
        for r, k in want.items():  # rải shop: mỗi lượt lấy một clip của shop đang ít clip nhất trong mẫu
            pools = collections.defaultdict(list)
            for c in by_rank[r]:
                pools[c["shop"]].append(c)
            for p in pools.values():
                rng.shuffle(p)
            for _ in range(k):
                shops = [s for s in pools if pools[s]]
                if not shops:
                    break
                rng.shuffle(shops)
                s = min(shops, key=lambda s: used[s])
                pick.append(pools[s].pop())
                used[s] += 1
        rng.shuffle(pick)
    items, gip = [], {}
    for n, c in enumerate(pick, 1):
        u = units[c["unit"]]
        if c["stream_id"] not in gip:  # 25/11: kèm chữ Gipformer để người chấm đổi bộ chữ khi câu PhoWhisper méo
            f = card.RAW / c["stream_id"] / "sentences_gip.json"
            gip[c["stream_id"]] = ({x["utt_id"]: (x.get("text") or "").strip() for x in
                                    json.loads(f.read_text(encoding="utf-8"))["utterances"]} if f.exists() else {})
        g = gip[c["stream_id"]]
        lo, hi = max(0, c["a"] - 2), min(len(u["utts"]) - 1, c["b"] + 2)
        items.append({"id": c["id"], "no": n, "name": c["name"], "shop": c["shop"],
                      "time": f"{card.mmss(c['start'])}–{card.mmss(c['end'])}", "dur": round(c["end"] - c["start"]),
                      "video": f"{c['video']}?t={max(0, int(c['start']) - 5)}s" if c["video"] else "",
                      "lines": [{"t": card.mmss(u["utts"][i]["start"]), "in": c["a"] <= i <= c["b"],
                                 "text": u["text"].get(u["utts"][i]["utt_id"], ""),
                                 "gip": g.get(u["utts"][i]["utt_id"], "")} for i in range(lo, hi + 1)]})
    KIEM.mkdir(parents=True, exist_ok=True)
    old.write_text(json.dumps(items, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    html = TEMPLATE.read_text(encoding="utf-8").replace("__ITEMS__", json.dumps(items, ensure_ascii=False))
    PAGE.write_text(html, encoding="utf-8")
    print(f"{len(items)} clips ({collections.Counter(min(c['rank'], 3) for c in pick)} by rank, "
          f"{len({c['shop'] for c in pick})} shops) -> {PAGE.relative_to(ROOT)}, {old.relative_to(ROOT)}")


def read_ratings(path: str) -> tuple[str, dict]:
    d = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    name = d.get("rater") or ""
    if not name or name.startswith("("):  # trang ghi "(chưa ghi tên)" khi người chấm bỏ trống ô tên
        name = Path(path).stem.replace("cham_clip_ratings_", "")
    return name, d.get("ratings") or {}


def kappa(pairs: list[tuple]) -> float:
    if not pairs:
        return float("nan")
    po = sum(a == b for a, b in pairs) / len(pairs)
    ca, cb = collections.Counter(a for a, _ in pairs), collections.Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / len(pairs) ** 2
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def compare(a: dict, b: dict, name_a: str, name_b: str) -> list[str]:
    ids = [i for i in a if i in b]
    out = [f"{name_a} vs {name_b}: {len(ids)} clips"]
    for k in CRIT:
        ps = [(a[i][k], b[i][k]) for i in ids if a[i].get(k) is not None and b[i].get(k) is not None]
        if ps:
            out.append(f"  {k}: exact {sum(x == y for x, y in ps) / len(ps):.0%}, within 1 "
                       f"{sum(abs(x - y) <= 1 for x, y in ps) / len(ps):.0%}, kappa {kappa(ps):.2f} (n {len(ps)})")
    for kind in ("intro", "deal"):
        ps = [(levels(a[i]).get(kind), levels(b[i]).get(kind)) for i in ids]
        ps = [p for p in ps if None not in p]
        if ps:
            out.append(f"  level {kind} (from criteria): agree {sum(x == y for x, y in ps) / len(ps):.0%}, "
                       f"kappa {kappa(ps):.2f}")
    return out


def cmd_tinh(args) -> None:
    files = [read_ratings(f) for f in args.ratings]
    llm = judged(args.model)
    lines = []
    if args.skip:  # 26/11: bỏ clip theo chuỗi trong mã clip (vd shop tiếng quá nhỏ, người chấm theo tiếng chứ không theo nội dung)
        files = [(n, {i: v for i, v in r.items() if not any(k in i for k in args.skip)}) for n, r in files]
        lines.append(f"skip clips whose id contains: {', '.join(args.skip)}")
    for name, r in files:
        crit = {i: v for i, v in r.items() if all(v.get(k) is not None for k in CRIT)}
        lines.append(f"== rater {name}: {len(r)} clips rated, {len(crit)} with all 5 criteria")
        for kind in ("intro", "deal"):  # ngưỡng điểm có khớp cảm nhận chung của người không
            ps = [(levels(v)[kind], v.get(f"overall_{kind}")) for v in crit.values() if v.get(f"overall_{kind}")]
            if ps:
                lines.append(f"  {kind}: rule level vs this rater's overall feeling agree "
                             f"{sum(x == y for x, y in ps) / len(ps):.0%} (n {len(ps)}) | "
                             + ", ".join(f"rule {x}/felt {y}: {n}" for (x, y), n in sorted(collections.Counter(ps).items())))
        lines += compare(crit, llm, name, f"LLM {args.model}")
    for i in range(len(files)):
        for j in range(i + 1, len(files)):
            lines += compare(files[i][1], files[j][1], files[i][0], files[j][0])
    text = "\n".join(lines)
    print(text)
    (OUT / "cham_clip_tinh.txt").write_text(text + "\n", encoding="utf-8")


def main() -> None:
    global PROMPT_VERSION, THINKING, NAMES, REP
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt", default=PROMPT_VERSION, choices=PROMPTS, help="bản prompt LLM chấm clip")
    ap.add_argument("--rep", type=int, default=1, help="lần chấm (2, 3...: chấm lại để đo độ lệch)")
    ap.add_argument("--names", default=NAMES, help="tên món đưa LLM: '' = tên nhãn, hoặc thư mục thẻ trong data/llm")
    ap.add_argument("--thinking", default=THINKING, choices=["default", "minimal", "low"],
                    help="mức suy nghĩ của LLM chấm (proxy Kaggle); mỗi mức một thư mục kết quả")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("clips")
    p.add_argument("--side", default="train", choices=["train", "test"])
    p = sub.add_parser("judge")
    p.add_argument("--side", default="train", choices=["train", "test"])
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("--seed", type=int, default=363)
    p.add_argument("--ids", nargs="*", help="chỉ chấm các clip này (vd mẫu của trang chấm)")
    p.add_argument("--provider", default="kaggle", choices=list(providers.PROVIDERS))
    p.add_argument("--model", default=MODEL)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--part", default="", help="k/n: chỉ chấm phần k trong n phần (chia cho 2 tài khoản proxy)")
    p = sub.add_parser("show")
    p.add_argument("--side", default="train", choices=["train", "test"])
    p.add_argument("--model", default=MODEL)
    p = sub.add_parser("so", help="so top k cũ với mọi clip đạt (cách mới)")
    p.add_argument("--side", default="train", choices=["train", "test"])
    p.add_argument("--model", default=MODEL)
    p = sub.add_parser("bang", help="bảng clip theo phiên, món, hạng công thức")
    p.add_argument("--side", default="train", choices=["train", "test"])
    p.add_argument("--model", default=MODEL)
    p.add_argument("--ratings", nargs="*", default=[], help="file chấm của người (thêm cột)")
    p = sub.add_parser("trang")
    p.add_argument("--n", type=int, default=25)
    p.add_argument("--seed", type=int, default=363)
    p.add_argument("--new", action="store_true")
    p = sub.add_parser("tinh")
    p.add_argument("ratings", nargs="+")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--skip", nargs="*", default=[], help="bỏ clip có mã chứa chuỗi này (vd mr.sunhouse_20261025_0115)")
    args = ap.parse_args()
    PROMPT_VERSION = args.prompt
    THINKING = args.thinking
    NAMES = args.names
    REP = args.rep
    {"clips": cmd_clips, "judge": cmd_judge, "show": cmd_show, "so": cmd_so, "bang": cmd_bang, "trang": cmd_trang, "tinh": cmd_tinh}[args.cmd](args)


if __name__ == "__main__":
    main()
