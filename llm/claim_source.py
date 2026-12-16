"""
Câu nguồn cho từng claim của thẻ món (2/12, sau khi bàn có nên thêm agent / RAG): mỗi claim tìm 1–3 câu liền nhau
trong lời host của món trùng chữ nhiều nhất; điểm dưới ngưỡng thì gắn cờ "không thấy trong lời host". Chỉ dùng code,
không gọi LLM, không đổi prompt thẻ (v7 chốt 27/11), nên số chấm thẻ không đổi; shop thấy thêm mốc giờ để bấm nghe
lại và cờ cho ý có thể do LLM thêm. Cùng kiểu với `card.quote_grounded` (câu trích giá) và `clip_j2` (LLM chỉ ra
bằng chứng, code kiểm). Chỉ dùng thư viện chuẩn.

    python llm/claim_source.py eval --side train                 # so các cách tính điểm, chọn cách + ngưỡng
    python llm/claim_source.py eval --side test                  # một lần, với cách + ngưỡng đã chọn trên train
    python llm/claim_source.py show --side train --limit 40      # in claim của thẻ máy bị cờ để đọc tay

Cách đo (không có nhãn "claim này có trong lời host"): claim người gán (viết từ lời host) so với lời host của chính
món đó là mẫu dương; claim người gán của một món khác cùng ngành, khác shop, so với lời host của món này là mẫu âm.
Mẫu âm có nhiễu (hai kem dưỡng cùng "dưỡng ẩm" thì claim đúng cho cả hai), nên AUC chỉ để so các cách với nhau. Sau
đó chạy trên claim của thẻ máy (mặc định Gemini v7) và so với giám khảo j2 ở thẻ Gemini v6 (claim máy có cùng ý claim
người không; v7 chưa chấm j2, phần claims của prompt v6 và v7 như nhau).
"""

import argparse
import collections
import csv
import json
import math
import random
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import card  # noqa: E402

# Hư từ, đại từ, từ đệm của lời host: không tính khi đếm chữ trùng (có trong gần như mọi câu).
STOP = set("""là và có cho của được giúp khi với các những một này rất không thì mà để nhé nha ạ á à ơi luôn cũng đã sẽ
đang bị như từ trong ra vào lên xuống em chị anh mình bạn cái con người cả nhà ở thể nên lại thêm hơn nhiều nó đó kia
vậy rồi thôi nữa mọi bên nào gì làm hay hoặc nhưng vì do bởi thật quá lắm siêu cực kỳ mấy ai đây đấy nhá nhỉ ha hả
thế nhé ấy""".split())


def _plain(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn").replace("đ", "d")


STOP_PLAIN = {_plain(w) for w in STOP}

# Cấu hình chọn trên train (xem `eval --side train`, ghi ở llm/README.md mục "Câu nguồn cho claims").
# 2/12: cách tính điểm nào cũng AUC khó 0,95–0,96 (chênh trong mức nhiễu), giữ mix, 3 câu, có dấu, không idf (khỏi
# mang bảng idf theo pipeline); ngưỡng 0,4 gần ngưỡng Youden 0,37 so với mẫu âm khó.
METHOD, WINDOW, ACCENTS, THR = "mix", 3, True, 0.4


# Chuẩn hoá chung cho claim và lời host (đọc lỗi trên train 2/12: claim thông số điện tử bị cờ dù host có nói, vì
# ASR viết số bằng chữ và nghe méo từ tiếng Anh: "ba cổng tay si", "một trăm bốn mươi oát", "dây lining").
_DIGIT = {"không": 0, "một": 1, "mốt": 1, "hai": 2, "ba": 3, "bốn": 4, "tư": 4, "năm": 5, "lăm": 5, "sáu": 6,
          "bảy": 7, "bẩy": 7, "tám": 8, "chín": 9}
_SCALE = {"nghìn": 1000, "ngàn": 1000, "triệu": 1_000_000, "tỷ": 1_000_000_000}
_NUMWORD = set(_DIGIT) | set(_SCALE) | {"mười", "mươi", "chục", "trăm", "linh", "lẻ", "rưỡi"}
_ALIAS = [  # (mẫu sau khi gập chữ, token chung); chỉ những chữ gặp khi đọc lỗi trên train
    (r"\b(?:type|típ|tai|tay)\s*(?:c|si|xi)\b|\btaxi\b|\busb\s*c\b", "typec"),
    (r"\b(?:lightning|lining|lai\s*ninh|lai\s*ning)\b", "lightning"),
    (r"\bu\s*vê\b", "uv"),
    (r"\b(\d+)\s*(?:w|oát|oat)\b", r"\1 w"),
    (r"\b(\d+)\s*(?:mah|mi\s*li\s*am\s*pe|mi\s*ám\s*pe|mi\s*li\s*ampe)\b", r"\1 mah"),
]


def _num_value(words: list[str]) -> int:
    """Một chuỗi số bằng chữ → số: "một trăm bốn mươi" 140, "hai mươi nghìn" 20000, "một trăm chín chín" 199,
    "một trăm hai" 120, "hai triệu bảy" 2700000, "ba trăm rưỡi" 350. Chữ số liền nhau ("hai bảy") đọc như viết số."""
    total, group, small = 0, 0, None  # phần đã qua nghìn / triệu; phần trăm; phần dưới 100
    last, head, ndig, tens_word, scale = None, None, 0, False, 1

    def low() -> int:  # phần dưới 100, sửa cách nói tắt sau "trăm" ("một trăm hai" = 120)
        if small is None:
            return 0
        return small * 10 if head == "hundred" and ndig == 1 and not tens_word else small

    for w in words:
        if w in _DIGIT:
            d = _DIGIT[w]
            if last in ("ten", "zero"):
                small = (small or 0) + d
            elif last == "digit":
                small, ndig = small * 10 + d, ndig + 1
            else:
                small, head, ndig, tens_word = d, last, 1, False
            last = "digit" if last not in ("ten", "zero") else "unit"
        elif w in ("mười", "mươi", "chục"):
            small = 10 if w == "mười" else (small or 1) * 10
            head, tens_word, last = last if w == "mười" else head, True, "ten"
        elif w in ("linh", "lẻ"):
            small, tens_word, last = 0, True, "zero"
        elif w == "trăm":
            group += (small or 1) * 100
            small, last = None, "hundred"
        elif w in _SCALE:
            if small is not None and head == "scale" and ndig == 1 and not tens_word:
                total += small * scale // 10  # "hai triệu bảy nghìn"? hiếm; coi như "hai triệu bảy"
                small = None
            total += (group + low() or 1) * _SCALE[w]
            group, small, scale, last = 0, None, _SCALE[w], "scale"
        elif w == "rưỡi":
            if last == "hundred":
                group += 50
            elif last == "scale":
                total += scale // 2
            last = "half"
    if small is not None and head == "scale" and ndig == 1 and not tens_word:
        return total + group + small * scale // 10  # "hai triệu bảy" = 2.700.000
    return total + group + low()


def normalize(text: str) -> str:
    """Gập chữ (như card._fold_text, giữ dấu), bỏ dấu ngăn nghìn ("20.000" → "20000"), tách số khỏi đơn vị ("140W"
    → "140 w"), đổi số bằng chữ ra chữ số, rồi gộp vài chữ kỹ thuật về một token."""
    s = unicodedata.normalize("NFC", (text or "").lower())
    s = re.sub(r"(?<=\d)[.,](?=\d{3}(?!\d))", "", s)
    s = re.sub(r"(?<=\d)(?=[^\W\d_])|(?<=[^\W\d_])(?=\d)", " ", s)
    out = []
    # Gom số trong từng đoạn giữa hai dấu câu ("mười lăm, hai chục" là 2 số); dấu giữa hai chữ số (2.5, 2,5) giữ.
    for chunk in re.split(r"[;:!?()\[\]–—/]|[,.](?!\d)|(?<!\d)[,.-]|-(?!\d)", s):
        words = card._fold_text(chunk).split()
        i = 0
        while i < len(words):
            # "lẻ" (giá lẻ), "linh", "rưỡi", "mươi" đứng đầu không phải số. "ba", "năm", "tư" một mình vẫn đổi (ba
            # cổng, năm món): đổi cả hai phía nên "năm" (năm tháng) thành "5" cũng chỉ trùng với "5" phía kia.
            if (words[i] not in _NUMWORD or words[i] in ("lẻ", "linh", "rưỡi", "mươi")
                    or (words[i] == "năm" and out and out[-1].isdigit())):  # "2 năm" (claim) như "hai năm"
                out.append(words[i])
                i += 1
                continue
            j = i
            while j < len(words) and words[j] in _NUMWORD:
                j += 1
            run = words[i:j]
            if run[-1] == "năm" and len(run) > 1 and run[-2] in _DIGIT:
                out += [str(_num_value(run[:-1])), "năm"]  # "hai năm" (bảo hành) chứ không phải 25
            else:
                out.append(str(_num_value(run)))
            i = j
    s = " ".join(out)
    for pat, rep in _ALIAS:
        s = re.sub(pat, rep, s)
    return s


def syllables(text: str, accents: bool = True) -> list[str]:
    s = normalize(text)
    return (s if accents else _plain(s)).split()


def features(text: str, accents: bool = True) -> tuple[set, set]:
    """(tiếng có nghĩa, cặp tiếng liền nhau trừ cặp toàn hư từ)."""
    stop = STOP if accents else STOP_PLAIN
    syl = syllables(text, accents)
    return ({w for w in syl if w not in stop},
            {(a, b) for a, b in zip(syl, syl[1:]) if not (a in stop and b in stop)})


def line_parts(line: str) -> tuple[str, str]:
    """"[12:05] lời host" → ("12:05", "lời host")."""
    m = re.match(r"\s*\[([\d:]+)\]\s*(.*)", line)
    return (m.group(1), m.group(2)) if m else ("", line)


class Lines:
    """Lời host của một món, mọi cửa sổ 1..window câu liền nhau, tính đặc trưng sẵn một lần."""

    def __init__(self, lines: list[str], window: int = WINDOW, accents: bool = ACCENTS):
        parts = [line_parts(ln) for ln in lines]
        self.times = [t for t, _ in parts]
        self.texts = [x for _, x in parts]
        self.accents = accents
        self.wins = []
        for i in range(len(self.texts)):
            for k in range(1, window + 1):
                if i + k > len(self.texts):
                    break
                self.wins.append((i, i + k, *features(" ".join(self.texts[i:i + k]), accents)))

    def best(self, claim: str, method: str = METHOD, idf: dict | None = None) -> dict:
        """Cửa sổ có điểm cao nhất cho claim: {score, i, j, time, text}. Điểm 0–1: phần chữ của claim có trong cửa sổ
        (uni: tiếng, bi: cặp tiếng liền nhau, mix: trung bình hai cái). Cùng điểm thì giữ cửa sổ ngắn, đến sớm."""
        cu, cb = features(claim, self.accents)
        w = (lambda t: idf.get(t, idf[""])) if idf else (lambda t: 1.0)
        tot_u = sum(w(t) for t in cu)
        best = {"score": 0.0, "i": None, "j": None, "time": "", "text": ""}
        if not cu:
            return best
        rank = (0.0, 0, 0)
        for i, j, wu, wb in self.wins:
            u = sum(w(t) for t in cu & wu) / tot_u
            b = len(cb & wb) / len(cb) if cb else u
            s = {"uni": u, "bi": b, "mix": (u + b) / 2}[method]
            if s > 0 and (round(s, 9), i - j, -i) > rank:
                rank = (round(s, 9), i - j, -i)
                best = {"score": s, "i": i, "j": j, "time": self.times[i], "text": " ".join(self.texts[i:j])}
        best["score"] = round(best["score"], 3)
        return best


def claim_sources(lines: list[str], claims: list[str], thr: float = THR, **kw) -> list[dict]:
    """Dùng ở pipeline: mỗi claim {claim, score, ok, time, text, line}; ok = False là "không thấy trong lời host";
    line = số thứ tự (từ 0) của câu đầu trong `lines`, để người gọi đổi ra giây (None khi không thấy)."""
    idx = Lines(lines, kw.pop("window", WINDOW), kw.pop("accents", ACCENTS))
    out = []
    for c in claims:
        b = idx.best(c, **kw)
        ok = b["score"] >= thr
        out.append({"claim": c, "score": round(b["score"], 3), "ok": ok, "time": b["time"] if ok else "",
                    "text": b["text"] if ok else "", "line": b["i"] if ok else None})
    return out


# ---------------------------------------------------------------- đo

def make_idf(items: list[dict], accents: bool) -> dict:
    """idf theo món: tiếng có trong lời host của bao nhiêu món. Khoá "" = tiếng chưa gặp."""
    df = collections.Counter()
    for it in items:
        df.update(features(" ".join(line_parts(ln)[1] for ln in it["lines"]), accents)[0])
    n = len(items)
    return {**{t: math.log((n + 1) / (c + 1)) + 1 for t, c in df.items()}, "": math.log(n + 1) + 1}


def auc(pos: list[float], neg: list[float]) -> float:
    """Xác suất một mẫu dương có điểm cao hơn một mẫu âm (bằng nhau tính nửa)."""
    if not pos or not neg:
        return float("nan")
    srt = sorted(neg)
    import bisect
    tot = 0.0
    for p in pos:
        lo, hi = bisect.bisect_left(srt, p), bisect.bisect_right(srt, p)
        tot += lo + (hi - lo) / 2
    return tot / (len(pos) * len(neg))


def gold_pairs(items: list[dict], seed: int = 363) -> tuple[list, list, list]:
    """Mẫu dương (món, claim người của chính món); mẫu âm dễ (claim người của một món cùng ngành, khác shop); mẫu âm
    khó (claim người của một món khác trong cùng cửa sổ: cùng shop, hay cùng loại hàng)."""
    rng = random.Random(seed)
    has = [it for it in items if it["gold"].get("claims")]
    by_cat, by_unit = collections.defaultdict(list), collections.defaultdict(list)
    for it in has:
        by_cat[it["gold"].get("category")].append(it)
        by_unit[it["unit"]].append(it)
    pos, neg, hard = [], [], []
    for it in has:
        pos += [(it, c) for c in it["gold"]["claims"]]
        others = [o for o in by_cat[it["gold"].get("category")] if o["shop"] != it["shop"]]
        if others:
            neg += [(it, c) for c in rng.choice(others)["gold"]["claims"]]
        mates = [o for o in by_unit[it["unit"]] if o["key"] != it["key"]]
        if mates:
            hard += [(it, c) for c in rng.choice(mates)["gold"]["claims"]]
    return pos, neg, hard


def load_cards(folder: str, items: list[dict]) -> dict:
    d = card.OUT / folder
    out = {}
    for it in items:
        f = d / f"{it['key']}.json"
        if f.exists():
            c = json.loads(f.read_text(encoding="utf-8"))["card"]
            if "raw" not in c:
                out[it["key"]] = c
    return out


def load_verdicts(folder: str, judge: str, keys: set) -> dict:
    d = card.OUT / folder / f"judge_{judge}"
    out = {}
    for f in d.glob("*.json") if d.exists() else []:
        v = json.loads(f.read_text(encoding="utf-8")).get("verdict")
        if v and f.stem in keys:
            out[f.stem] = v
    return out


def ratio(a: int, b: int) -> str:
    return f"{a}/{b} ({a / b:.0%})" if b else "-"


def cmd_eval(a) -> None:
    items = [it for it in card.load_items(a.side) if it["lines"]]
    pos, neg, hard = gold_pairs(items)
    out = [f"== claim sources, side {a.side}: {len(items)} products; labeled claims of the product itself "
           f"(positive) {len(pos)}; labeled claims of a product from another shop, same category (easy negative) "
           f"{len(neg)}; of another product in the same window (hard negative) {len(hard)}", ""]
    # So mọi cách tính điểm (chọn trên train; phía test chỉ in cấu hình đã chọn).
    grid = ([(m, w, acc, use_idf) for m in ("uni", "bi", "mix") for w in (1, 2, 3, 5) for acc in (True, False)
             for use_idf in (False, True)] if a.side == "train" or a.grid else
            [(a.method, a.window, not a.no_accents, a.idf)])
    cache, rows = {}, []
    for m, w, acc, use_idf in grid:
        idf = make_idf(items, acc) if use_idf else None
        r = {"method": m, "window": w, "accents": acc, "idf": use_idf}
        for tag, pairs in (("pos", pos), ("neg", neg), ("hard", hard)):
            vals = []
            for it, c in pairs:
                key = (it["key"], w, acc)
                if key not in cache:
                    cache[key] = Lines(it["lines"], w, acc)
                vals.append(cache[key].best(c, m, idf)["score"])
            r[tag] = vals
        r["auc"], r["auc_hard"] = auc(r["pos"], r["neg"]), auc(r["pos"], r["hard"])
        rows.append(r)
    rows.sort(key=lambda r: -r["auc_hard"])

    def share(vals: list, t: float) -> str:
        return f"{sum(x >= t for x in vals) / len(vals):.0%}" if vals else "-"  # test: mỗi ngành một shop

    out.append("method window accents idf | AUC easy | AUC hard | share >= thr, positive/easy/hard, "
               "thr 0.3 | 0.4 | 0.5")
    for r in rows[:14]:
        cells = " | ".join(f"{share(r['pos'], t)}/{share(r['neg'], t)}/{share(r['hard'], t)}" for t in (0.3, 0.4, 0.5))
        out.append(f"  {r['method']:<4} {r['window']} {'acc' if r['accents'] else 'plain':<5} "
                   f"{'idf' if r['idf'] else '-':<3} | {r['auc']:.3f} | {r['auc_hard']:.3f} | {cells}")
    want = (a.method, a.window, not a.no_accents, a.idf)
    chosen = next(r for r in rows if (r["method"], r["window"], r["accents"], r["idf"]) == want)
    ts = sorted({round(x, 2) for x in chosen["pos"] + chosen["hard"]})
    youden = max(ts, key=lambda t: sum(x >= t for x in chosen["pos"]) / len(chosen["pos"])
                 - sum(x >= t for x in chosen["hard"]) / len(chosen["hard"]))
    out += ["", f"config used: {chosen['method']} window {chosen['window']} "
                f"{'accents' if chosen['accents'] else 'no accents'} {'idf' if chosen['idf'] else 'no idf'}, "
                f"AUC easy {chosen['auc']:.3f}, hard {chosen['auc_hard']:.3f}; threshold {a.thr} "
                f"(Youden vs hard negatives on this side: {youden})"]
    for t in sorted({a.thr, youden}):
        out.append(f"  thr {t}: labeled claims with source {ratio(sum(x >= t for x in chosen['pos']), len(pos))}; "
                   f"easy negatives {ratio(sum(x >= t for x in chosen['neg']), len(neg))}; "
                   f"hard negatives {ratio(sum(x >= t for x in chosen['hard']), len(hard))}")
    # Claim của thẻ máy.
    m, w, acc, use_idf = chosen["method"], chosen["window"], chosen["accents"], chosen["idf"]
    idf = make_idf(items, acc) if use_idf else None
    byk = {it["key"]: it for it in items}
    csv_rows = []
    for folder in a.cards.split(","):
        cards = load_cards(folder, items)
        verdicts = load_verdicts(folder, a.judge, set(cards)) if a.judge else {}
        n = ok = prod_flag = 0
        cross = collections.Counter()
        by_cat = collections.defaultdict(lambda: [0, 0])
        for k, cd in cards.items():
            it = byk[k]
            idx = cache.get((k, w, acc)) or Lines(it["lines"], w, acc)
            flags = 0
            v = verdicts.get(k)
            for ci, c in enumerate(cd.get("claims") or []):
                b = idx.best(c, m, idf)
                good = b["score"] >= a.thr
                n += 1
                ok += good
                flags += not good
                by_cat[it["gold"].get("category")][0] += 1
                by_cat[it["gold"].get("category")][1] += good
                same = None
                if v and ci < len(v.get("claims_pred") or []):
                    same = bool(v["claims_pred"][ci])
                    cross[(good, same)] += 1
                csv_rows.append({"cards": folder, "key": k, "category": it["gold"].get("category"), "claim": c,
                                 "score": b["score"], "has_source": good, "time": b["time"], "source": b["text"],
                                 "judge_same_as_label": "" if same is None else same,
                                 "label_claims": "; ".join(it["gold"].get("claims") or [])})
            prod_flag += flags > 0
        out += ["", f"machine claims {folder}: {len(cards)} products, claims with source {ratio(ok, n)}; "
                    f"products with >= 1 flagged claim {ratio(prod_flag, len(cards))}"]
        out.append("  by category (claims with source): " + ", ".join(
            f"{c} {ratio(g, t)}" for c, (t, g) in sorted(by_cat.items())))
        if cross:
            out.append(f"  vs judge {a.judge} (claim has same meaning as a labeled claim): "
                       f"with source {ratio(cross[(True, True)], cross[(True, True)] + cross[(True, False)])}, "
                       f"flagged {ratio(cross[(False, True)], cross[(False, True)] + cross[(False, False)])}")
    text = "\n".join(out)
    print(text)
    (card.OUT / f"claim_source_{a.side}.txt").write_text(text + "\n", encoding="utf-8")
    if csv_rows:
        with (card.OUT / f"claim_source_{a.side}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
            wr.writeheader()
            wr.writerows(csv_rows)
        print(f"\nPer claim: {(card.OUT / f'claim_source_{a.side}.csv').relative_to(card.ROOT)}")


def cmd_show(a) -> None:
    items = [it for it in card.load_items(a.side) if it["lines"]]
    cards = load_cards(a.cards.split(",")[0], items)
    idf = make_idf(items, not a.no_accents) if a.idf else None
    shown = 0
    for it in items:
        cd = cards.get(it["key"])
        if not cd:
            continue
        idx = Lines(it["lines"], a.window, not a.no_accents)
        for c in cd.get("claims") or []:
            b = idx.best(c, a.method, idf)
            if b["score"] >= a.thr:
                continue
            print(f"{it['key'][3:60]} | score {b['score']:.2f} | {c}\n    closest [{b['time']}] {b['text'][:160]}")
            shown += 1
            if shown >= a.limit:
                return


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("eval", "show"):
        p = sub.add_parser(name)
        p.add_argument("--side", default="train", choices=["train", "test"])
        p.add_argument("--cards", default="google-gemini-3-flash-preview/v7",
                       help="thư mục thẻ máy trong data/llm, nhiều thư mục cách nhau dấu phẩy")
        p.add_argument("--method", default=METHOD, choices=["uni", "bi", "mix"])
        p.add_argument("--window", type=int, default=WINDOW)
        p.add_argument("--no-accents", action="store_true")
        p.add_argument("--idf", action="store_true")
        p.add_argument("--thr", type=float, default=THR)
        if name == "eval":
            p.add_argument("--grid", action="store_true", help="phía test cũng in cả lưới (mặc định chỉ cấu hình chọn)")
            p.add_argument("--judge", default="google-gemini-3-flash-preview__j2",
                           help="thư mục judge_<…> cạnh thẻ để so (rỗng = bỏ)")
        else:
            p.add_argument("--limit", type=int, default=40)
    a = ap.parse_args()
    {"eval": cmd_eval, "show": cmd_show}[a.cmd](a)


if __name__ == "__main__":
    main()
