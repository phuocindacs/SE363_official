"""Bản clip_n2 (24/12, mặc định tắt): cắt clip ở chỗ trọn ý và chấm mỗi clip hai lượt. Dùng chung cho live (J3) và
pipeline/run_session.py.

Với mỗi món:
1. một lượt LLM đánh dấu câu nào mở được clip, kết được clip, gọi tên món, lạc đề (MARK);
2. code cho điểm mọi cửa sổ 30–90 giây từ các dấu đó và pha của câu (hệ số "cut"), lấy lần lượt từ cao xuống, không
   chồng nhau quá 0,3, không nhiều clip hơn cách cắt cũ;
3. mỗi clip hỏi LLM hai lượt: clip_j4 (chỉ ra câu làm bằng chứng) và SECOND (nói lý do rồi cho điểm 5 tiêu chí);
4. hai hồi quy (hệ số "dat", "khong") gộp hai lượt thành mức Đạt / Tạm / Không. Câu lạc đề và cảnh thử món chỉ tính khi
   cả hai lượt cùng thấy.
Lượt đánh dấu hỏng thì cắt như cũ; lượt chấm hai hỏng thì lấy điểm của clip_j4.

Bản clip_j4x2 (24/12) bỏ bước 1 và 2: giữ cách cắt cũ, chỉ chấm hai lượt. Trên tập kiểm tra bản này qua luật chọn, còn
clip_n2 thì không (highlight/README.md).

Hệ số ở weights_n2.json, học trên tập phát triển (1.461 clip, 9 shop). Cần pha 3 nhóm.
"""
from __future__ import annotations

import concurrent.futures as cf
import functools
import hashlib
import json
from pathlib import Path
from typing import Callable

import cham_clip as cc
import chon_hl as hl

VERSION = "clip_n2"
TWO_CALLS = "clip_j4x2"  # cắt cũ, chấm hai lượt
VERSIONS = (TWO_CALLS, VERSION)
WEIGHTS = Path(__file__).with_name("weights_n2.json")
PRICE, OFF = 1, 2  # thứ tự pha 3 nhóm: BAN, GIA_CHOT, KHAC

MARK = """Bạn giúp cắt clip bán hàng từ livestream tiếng Việt (chữ do máy nghe chép lại, có thể méo). Dưới đây là lời host trong lúc bán món "{name}", mỗi dòng có giây và mã câu. Câu không có dấu "»" nằm ngoài món, chỉ để hiểu ngữ cảnh.

{lines}

Clip cắt ra sẽ đăng cho người KHÔNG xem live. Với các câu có dấu "»", tìm:
- "mo": mã mọi câu dùng làm câu MỞ clip được: câu bắt đầu một ý mới, người chưa nghe câu trước vẫn hiểu. Không tính câu đang nói dở ý của câu trước (vd nửa sau một câu báo giá, "rồi cái này nữa nè").
- "ket": mã mọi câu dùng làm câu KẾT clip được: nói xong trọn một ý, câu ngay sau chuyển sang ý khác. Không tính câu mà ý còn nói tiếp ở câu sau.
- "ten": mã MỌI câu host gọi được món là gì (loại hàng, tên dòng hoặc hãng, vd "kem chống nắng bí đao", "sạc dự phòng Anker"); "món này", "em này", "mã 12" không tính.
- "lac": mã mọi câu host đọc tên / chào / cảm ơn người xem, tán gẫu, nói về món khác, trả lời câu hỏi không về món. Kêu chốt, nói giá, ưu đãi, tư vấn món này KHÔNG tính.

Trả về đúng một JSON: {{"mo": ["s0001"], "ket": ["s0004"], "ten": ["s0001"], "lac": []}}"""

SECOND = """Bạn chấm clip highlight cắt từ livestream bán hàng tiếng Việt. Shop đăng clip cho người KHÔNG xem live. Bạn chỉ có lời host (chữ do máy nghe chép lại, có thể méo), không có hình. Món đang bán: "{name}" (tên do người gán nhãn đặt, host có thể không nói đúng tên này).

Câu trong clip có dấu "»" và "+giây" tính từ đầu clip; câu không dấu chỉ để biết clip mở và kết ở đâu.

{lines}

Chấm 5 tiêu chí, mỗi tiêu chí 0, 1 hoặc 2, CHỈ dựa vào các câu "»":
- c1 Nhận ra món. 2: loại hàng hay tên món được nói trong khoảng 10 giây đầu. 1: có nói tên nhưng muộn, hoặc chỉ có mã hay "món này". 0: cả clip không nhắc tên hay mã.
- c2 Lý do để mua. 2: ít nhất 2 công dụng hay đặc điểm cụ thể, hoặc host thử trên camera và cho biết kết quả. 1: chỉ 1 công dụng, hoặc khen chung chung. 0: chỉ đọc tên, giá, mã.
- c3 Trọn ý. 2: mở ở đầu một ý và kết khi hết ý. 1: đầu hoặc cuối hụt một chút. 0: mở hoặc kết giữa chừng, người xem không hiểu.
- c4 Sạch, đúng món. 2: cả clip nói về món này. 1: có đến khoảng 10 giây lạc đề (đọc tên, chào người xem, tán gẫu, món khác). 0: lạc đề hơn 10 giây hoặc nửa clip là món khác.
- c5 Giá và kêu chốt. 2: có giá cụ thể kèm ưu đãi hoặc kêu chốt. 1: giá hay ưu đãi mơ hồ, hoặc chỉ kêu chốt. 0: không có giá, không kêu chốt.
Ngoài ra:
- "cong_dung": mã mọi câu "»" nói một công dụng hay đặc điểm cụ thể của món (khen chung không tính).
- "thu_mon": true nếu có câu "»" host nói trong lúc đang thao tác thử món trên camera (thoa, lau, bóp ra tay, mặc thử, nấu, bấm nút, mở nắp, tháo lắp).
- "dang": shop có nên đăng clip này không: "dat", "tam" hoặc "khong", theo cảm nhận chung.

- "lac": mã các câu "»" mà bỏ đi thì clip hay hơn vì host đọc tên, chào, cảm ơn người xem, tán gẫu, nói món khác, trả lời chuyện ngoài món. Giá, ưu đãi, kêu chốt, tư vấn món này KHÔNG tính.
- "mo", "ket", "mach", "xem": đóng vai người lướt mạng CHƯA xem live, chỉ nghe các câu "»", thật khắt khe. mo: câu đầu nghe là hiểu ngay thì 2, hơi cụt 1, đang nói dở ý câu trước 0. ket: câu cuối đã nói xong ý thì 2, hơi hụt 1, bị cắt ngang 0. mach: cả clip một mạch rõ 2, nhảy ý vài chỗ 1, lộn xộn 0. xem: 0 đến 10, muốn xem hết và hiểu vì sao nên mua đến mức nào.
Với mỗi tiêu chí, nói lý do thật ngắn (trích chữ trong câu) TRƯỚC rồi mới cho điểm.

Trả về đúng một JSON: {{"l1": "...", "c1": 0, "l2": "...", "c2": 0, "l3": "câu đầu mở ý mới hay đang dở? câu cuối trọn ý chưa, câu sau có nói tiếp ý đó không?", "mo": 0, "ket": 0, "c3": 0, "lac": [], "c4": 0, "l5": "...", "c5": 0, "mach": 0, "xem": 0, "cong_dung": ["s0001"], "thu_mon": false, "dang": "tam"}}"""


@functools.lru_cache(maxsize=1)
def weights() -> dict:
    return json.loads(WEIGHTS.read_text(encoding="utf-8"))


def linear(name: str, x: list) -> float:
    """Điểm của một hồi quy tuyến tính đã chuẩn hoá đặc trưng; với "dat" và "khong", ≥ 0 nghĩa là xác suất ≥ 0,5."""
    w = weights()[name]
    return w["bias"] + sum((float(v) - m) / s * k for v, m, s, k in zip(x, w["mean"], w["scale"], w["coef"], strict=True))


def hard(probs: list[list[float]]) -> list[list[float]]:
    """Xác suất pha → 0/1 theo pha cao nhất (hệ số học trên dạng này)."""
    return [[float(v == max(p)) for v in p] for p in probs]


def codes(ans: dict, key: str) -> set[str]:
    """Các mã câu trong một mục của câu trả lời (mục là mã, hay {"cau": mã, ...})."""
    xs = ans.get(key)
    return {str(x.get("cau") if isinstance(x, dict) else x).strip() for x in xs} if isinstance(xs, list) else set()


# ---------------------------------------------------------------- cắt clip

def mark_prompt(u: dict, segs: list[tuple[int, int]], name: str) -> str:
    """Lời host của cả món, thêm 3 câu quanh mỗi đoạn."""
    utts, t0 = u["utts"], u["utts"][segs[0][0]]["start"]
    inside = {i for a, b in segs for i in range(a, b + 1)}
    seen, out = set(), []
    for a, b in segs:
        for i in range(max(0, a - 3), min(len(utts) - 1, b + 3) + 1):
            if i not in seen:
                seen.add(i)
                x = utts[i]
                out.append(f"{'» ' if i in inside else '  '}{x['start'] - t0:.0f}s {x['utt_id']} "
                           f"{u['text'].get(x['utt_id'], '')}")
        out.append("---")
    return MARK.format(name=name, lines="\n".join(out[:-1]))


def marks(ans: dict, u: dict, segs: list[tuple[int, int]]) -> dict[str, set[int]]:
    """Câu trả lời của MARK → chỉ số câu; mã nằm ngoài món thì bỏ."""
    at = {u["utts"][i]["utt_id"]: i for a, b in segs for i in range(a, b + 1)}
    return {k: {at[x] for x in codes(ans, k) if x in at} for k in ("mo", "ket", "ten", "lac")}


def window_features(u: dict, pr: list, segs: list[tuple[int, int]], mk: dict[str, set[int]], a: int, b: int) -> list:
    t = u["utts"]
    seg = next(s for s in segs if s[0] <= a <= s[1])
    f = hl.features(t, pr, [], a, b, seg, seg == segs[0])
    d = t[b]["end"] - t[a]["start"]
    dur = {i: t[i]["end"] - t[i]["start"] for i in range(a, b + 1)}
    named = [t[i]["start"] - t[a]["start"] for i in dur if i in mk["ten"]]
    off = sum(dur[i] for i in dur if i in mk["lac"])
    return [a in mk["mo"], b in mk["ket"], any(x <= 10 for x in named), bool(named), min(named, default=90) / 90,
            a in mk["ten"], min(off, 40), off > 10, off / d,
            f["benefit"] / d, f["benefit"], f["price"], f["start"], -f["filler"], f["cut_price"], d, d < 40,
            sum(pr[i][OFF] * dur[i] for i in dur) / d, b - a + 1, pr[a][OFF], pr[b][OFF], pr[b][PRICE],
            a == seg[0], b == seg[1], a in mk["lac"], b in mk["lac"]]


def cut(u: dict, pr: list, segs: list[tuple[int, int]], mk: dict[str, set[int]], limit: int) -> list[tuple[int, int]]:
    """Tối đa `limit` clip, tốt nhất trước. pr = hard(xác suất pha)."""
    cand = [(a, b) for a, b, _, _ in hl.candidates(u["utts"], segs)]
    score = {c: linear("cut", window_features(u, pr, segs, mk, *c)) for c in cand}
    return hl.non_overlap(sorted(cand, key=lambda c: -score[c]), u["utts"], limit, 0.3)


# ---------------------------------------------------------------- chấm hai lượt

def digit(x, default: int = 1) -> int:
    return int(x) if str(x).strip() in ("0", "1", "2") else default


def merge(first: dict, second: dict, u: dict, c: dict, pr: list) -> dict:
    """Gộp câu trả lời của clip_j4 và SECOND thành điểm 5 tiêu chí, bằng chứng và "level" (dat / tam / khong)."""
    ix = range(c["a"], c["b"] + 1)
    utts = [u["utts"][i] for i in ix]
    p = [pr[i] for i in ix]
    dur = {x["utt_id"]: x["end"] - x["start"] for x in utts}
    total = sum(dur.values())
    khac = {x["utt_id"] for x, q in zip(utts, p) if q[OFF]}

    # lượt 1: clip_j4, câu lạc đề chỉ giữ khi pha cũng là KHAC
    s = cc.derive_j2(cc.keep_off_topic(first, khac), u, c)
    e = s["evidence"]
    all_off = sum(dur[x] for x in codes(first, "lac_de") if x in dur)
    in_group = [sum(d * q[k] for d, q in zip(dur.values(), p)) for k in range(3)]
    x1 = [s["c1"], s["c1"] == 2, s["c2"], s["c2"] == 2, s["c5"], s["c5"] == 2, len(e["cong_dung"]), e["mo_tron"],
          e["ket_tron"], min(all_off, 60), all_off > 10, min(e["lac_de_s"], 60), e["lac_de_s"] > 10, e["lac_de_s"] > 3,
          in_group[OFF], in_group[OFF] / total, in_group[0] / total, in_group[PRICE] / total, total, len(utts),
          p[0][OFF], p[-1][OFF], p[0][0], p[-1][PRICE], e["ten_s"] if e["ten_s"] is not None else 60,
          bool(first.get("canh_thu")) and isinstance(first["canh_thu"], list), first.get("khen_chung") is True,
          bool(first.get("gia")), bool(e["uu_dai_chot"])]

    # lượt 2: SECOND
    r = {k: digit(second.get(k)) for k in cc.CRIT}
    lv = hl.clip_status(cc.levels(r))
    off2 = codes(second, "lac") & khac
    off2_s = sum(dur[x] for x in off2 if x in dur)
    try:
        watch = float(second.get("xem", 5))
    except (TypeError, ValueError):
        watch = 5.0
    x2 = [*r.values(), r["c3"] == 2, r["c4"] == 2, r["c4"] == 0, lv == "dat", lv == "khong",
          {"dat": 2, "tam": 1}.get(str(second.get("dang")), 0), bool(second.get("thu_mon")),
          digit(second.get("mo")), digit(second.get("ket")), digit(second.get("mach")), watch, min(off2_s, 60),
          off2_s > 10, off2_s > 3]

    x = x1 + x2
    level = "dat" if linear("dat", x) >= 0 else "khong" if linear("khong", x) >= 0 else "tam"
    # điểm và bằng chứng để hiện ra: câu lạc đề, cảnh thử món chỉ tính khi cả hai lượt cùng thấy
    shown = cc.derive_j2(cc.keep_off_topic(first, off2), u, c)
    if second.get("thu_mon") is not True and "canh_thu" in shown["evidence"]:
        shown["evidence"]["canh_thu"] = []
    return {**shown, "level": level, "second": {k: v for k, v in r.items()}}


# ---------------------------------------------------------------- cả món

def cached_ask(la, folder: Path, prefix: str) -> Callable[[str, str], dict]:
    """ask() cho lúc chạy offline: lưu câu trả lời ở folder/<prefix><mã>.json, prompt và model không đổi thì dùng lại."""
    folder.mkdir(parents=True, exist_ok=True)
    key = functools.lru_cache(maxsize=1)(lambda: cc.providers.api_key(la))

    def ask(tag: str, prompt: str) -> dict:
        body = cc.providers.make_body(la, [{"role": "user", "content": prompt}], max_tokens=8192)
        digest = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
        path = folder / f"{prefix}{tag}.json"
        if path.exists():
            old = json.loads(path.read_text(encoding="utf-8"))
            if old.get("input_hash") == digest and old.get("answer"):
                return old["answer"]
        try:
            data = cc.providers.call(la, key(), body)
        except RuntimeError as ex:
            print(f"  error {prefix}{tag}: {ex}", flush=True)
            return {}
        ans = cc.llm_hl.parse((((data.get("choices") or [{}])[0].get("message")) or {}).get("content") or "")
        ans = {} if "raw" in ans else ans
        path.write_text(json.dumps({"input_hash": digest, "model": la.model, "answer": ans, "usage": data.get("usage")},
                                   ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        return ans
    return ask


def judge_product(u: dict, segs: list[tuple[int, int]], probs: list[list[float]], cmts: list[float], w: dict, name: str,
                  ask: Callable[[str, str], dict], workers: int = 4, recut: bool = True) -> tuple[list[tuple[int, int]], dict]:
    """Cắt và chấm mọi clip của một món. ask(mã lượt gọi, prompt) → JSON đã đọc, {} khi lỗi hay không đọc được.
    recut=False (clip_j4x2): giữ cách cắt cũ, không gọi lượt đánh dấu.
    Trả (các cửa sổ clip theo hạng, {(a, b): điểm}); clip không chấm được thì không có trong dict."""
    pr, name = hard(probs), name or "(chưa rõ tên)"
    old = hl.top_clips(u["utts"], probs, cmts, segs, w, 99, 0.3)
    if not old:
        return [], {}
    ans = ask("mark", mark_prompt(u, segs, name)) if recut else {}
    clips = cut(u, pr, segs, marks(ans, u, segs), len(old)) if ans else old

    def prompts(a: int, b: int) -> dict[str, str]:
        lines = cc.clip_lines2(u, {"a": a, "b": b})
        return {"j4": cc.JUDGE4.format(name=name, lines=lines), "second": SECOND.format(name=name, lines=lines)}

    out = {}
    with cf.ThreadPoolExecutor(workers) as pool:
        got = {(c, k): pool.submit(ask, f"{k}_{c[0]}-{c[1]}", t) for c in clips for k, t in prompts(*c).items()}
        for a, b in clips:
            first, second = got[(a, b), "j4"].result(), got[(a, b), "second"].result()
            c = {"a": a, "b": b}
            if first and second:
                out[a, b] = merge(first, second, u, c, pr)
            elif first:
                khac = {x["utt_id"] for x, q in zip(u["utts"], pr) if q[OFF]}
                out[a, b] = cc.derive_j2(cc.keep_off_topic(first, khac), u, c)
    return clips, out
