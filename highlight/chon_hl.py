"""
Chọn clip highlight 30–90 giây cho từng món kèm lý do, theo đúng luật chọn clip của người gán (mục 4.3 quy trình
v4): nằm trọn trong một đoạn của món; ưu tiên câu DEMO, BENEFIT, PRICE_DEAL và chỗ nhiều comment; nên bắt đầu ở câu
nhắc tên món; không cắt ngang câu báo giá; tránh FILLER ở đầu, cuối; món bán < 30 giây thì lấy cả đoạn (short);
không có gì đáng đăng thì vẫn chọn đoạn tốt nhất và gắn weak_hl. Lý do ghép từ chính các thành phần đó.

    python highlight/chon_hl.py tune                    # chỉnh trọng số trên train (món và pha theo nhãn)
    python highlight/chon_hl.py eval --side test        # chấm test 3 tầng: pha nhãn, pha PhoBERT, món LLM tách (mặc định Gemini) + pha PhoBERT
    python highlight/chon_hl.py show --side test --n 5  # in vài clip kèm lý do (giá, công dụng lấy từ thẻ món)
    python highlight/chon_hl.py export --side test      # mỗi món một dòng cho shop: thẻ + clip + lý do → CSV

Đo: Hit@tIoU ≥ 0,5 so với highlight nhãn (cột "hoặc alt": khớp highlight hay alt_highlight), tIoU trung bình;
weak_hl P/R so với cờ nhãn. Mốc: ngẫu nhiên, 60 giây đầu món, chỉ pha, chỉ comment. Chỉ dùng thư viện chuẩn.
Trọng số chỉnh trên train rồi lưu ở highlight/weights.json; test chỉ để báo cáo.
"""

import argparse
import collections
import functools
import csv
import json
import random
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "llm"))
sys.path.insert(0, str(ROOT / "pipeline"))
import card  # noqa: E402
import segment  # noqa: E402
from tien_ich import tiou  # noqa: E402

PHASES = ["INTRO", "DEMO", "BENEFIT", "PRICE_DEAL", "CTA", "QA", "FILLER"]  # thứ tự cột probs của PhoBERT
PHASE_RUNS = ROOT / "data" / "phase_runs" / "20261113_1802" / "runs"  # --phase-run đổi (vd lần train trên chữ Gipformer)
# Pha 3 nhóm mặc định (25/11, Daniel chốt): PhoBERT + LightGBM (model/stack.py), dự đoán test ở runs/stackF50_s1.
# PhoBERT thuần: --phase-run 20261124_0252 (cấu hình g3ctx2). File báo cáo thêm _<cấu hình> khi không phải mặc định.
G3_RUN, G3_CFG = "20261125_0105", "stackF50"
PHASE_CFG = "ctx2"
WEIGHTS = HERE / "weights.json"
MIN_LEN, MAX_LEN = 30.0, 90.0
# 24/11 (nhánh ba-lop): --groups 3 = PhoBERT 3 nhóm (BAN / GIA_CHOT / KHAC, model/phase.py GROUPS). Giữ tên đặc trưng
# để dùng chung code: benefit = giây × P(BAN), price = max P(GIA_CHOT), filler = phạt P(KHAC) ở hai đầu clip,
# cut_price theo GIA_CHOT, demo = 0. Trọng số riêng ở weights_g3.json; không có cờ weak_hl.
GROUP_MAP: dict[str, str] = {}


def phase_name() -> str:
    return "PhoBERT + LightGBM" if PHASE_CFG.startswith("stack") else "PhoBERT"


def gtag() -> str:
    """Hậu tố tên file báo cáo: _g3 cho pha 3 nhóm mặc định, thêm _<cấu hình> nếu dùng lần chạy pha khác."""
    if not GROUP_MAP:
        return ""
    return "_g3" + ("" if PHASE_CFG == G3_CFG else f"_{PHASE_CFG}")


def use_groups(group: str) -> None:
    global PHASES, WEIGHTS, PHASE_CFG
    sys.path.insert(0, str(ROOT / "model"))
    from phase import GROUPS, PHASES7  # noqa: E402
    GROUP_MAP.update(GROUPS[group])
    PHASES = list(dict.fromkeys(GROUPS[group][p] for p in PHASES7))
    WEIGHTS = HERE / f"weights_g{group}.json"
    PHASE_CFG = f"g{group}ctx2"


DEFAULT_W = {"demo": 1.0, "benefit": 1.0, "price": 20.0, "cmt": 3.0, "start": 10.0, "early": 0.1, "filler": 5.0,
             "cut_price": 10.0, "length": 0.0}
FEATS = list(DEFAULT_W)


# ---------------------------------------------------------------- dữ liệu

@functools.lru_cache(maxsize=None)
def comments_of(sid: str) -> list[float]:
    f = card.RAW / sid / "comments.jsonl"
    if not f.exists():
        return []
    return sorted(json.loads(x)["t"] for x in f.read_text(encoding="utf-8").splitlines() if x.strip())


def phobert_probs(side: str = "test") -> dict[str, list[float]]:
    """Xác suất 7 pha từng câu, trung bình 3 seed ctx2 (model pha đã chọn 13/11). Khoá '<phiên>/<mã câu>'."""
    acc = collections.defaultdict(list)
    for d in sorted(PHASE_RUNS.glob(f"{PHASE_CFG}_s*")):
        f = d / f"pred_{side}.jsonl"
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                acc[r["id"]].append(r["probs"])
    return {k: [statistics.mean(c) for c in zip(*v)] for k, v in acc.items()}


def gold_probs(utts: list[dict]) -> list[list[float]]:
    return [[1.0 if GROUP_MAP.get(u.get("phase"), u.get("phase")) == p else 0.0 for p in PHASES] for u in utts]


def runs_of(lab: list, key) -> list[tuple[int, int]]:
    """Các đoạn câu liền nhau mang nhãn key (theo chỉ số câu)."""
    out, i = [], 0
    while i < len(lab):
        if lab[i] == key:
            j = i
            while j + 1 < len(lab) and lab[j + 1] == key:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


# ---------------------------------------------------------------- ứng viên, đặc trưng, chấm

def features(utts, probs, cmts, a: int, b: int, seg: tuple[int, int], first_seg: bool) -> dict:
    t0, t1 = utts[a]["start"], utts[b]["end"]
    dur = [u["end"] - u["start"] for u in utts[a:b + 1]]
    pr = probs[a:b + 1]
    col = {p: [x[k] for x in pr] for k, p in enumerate(PHASES)}
    if GROUP_MAP:  # 3 nhóm: BAN đứng chỗ BENEFIT, GIA_CHOT chỗ PRICE_DEAL, KHAC chỗ FILLER
        col = {"DEMO": [0.0] * len(pr), "BENEFIT": col["BAN"], "PRICE_DEAL": col["GIA_CHOT"], "FILLER": col["KHAC"]}
    price_name = "GIA_CHOT" if GROUP_MAP else "PRICE_DEAL"
    price_in = max(col["PRICE_DEAL"]) if pr else 0.0
    after = probs[b + 1][PHASES.index(price_name)] if b + 1 <= seg[1] else 0.0
    return {
        "demo": sum(d * p for d, p in zip(dur, col["DEMO"])),
        "benefit": sum(d * p for d, p in zip(dur, col["BENEFIT"])),
        "price": price_in,
        "cmt": sum(t0 <= c <= t1 + 10 for c in cmts),  # comment phản ứng trễ vài giây
        "start": 1.0 if a == seg[0] and first_seg else (0.5 if a == seg[0] else 0.0),
        "early": -(utts[a]["start"] - utts[seg[0]]["start"]),  # càng gần đầu đoạn càng cao
        "filler": -(col["FILLER"][0] + col["FILLER"][-1]),
        "cut_price": -after * price_in,  # câu ngay sau clip vẫn đang báo giá
        "length": t1 - t0,
    }


def candidates(utts, segs: list[tuple[int, int]]):
    """(a, b, đoạn, là đoạn đầu): cửa sổ câu dài 30–90 giây nằm trọn trong một đoạn; đoạn < 30 giây thì cả đoạn."""
    for k, (s, e) in enumerate(segs):
        if utts[e]["end"] - utts[s]["start"] < MIN_LEN:
            yield s, e, (s, e), k == 0
            continue
        for a in range(s, e + 1):
            for b in range(a, e + 1):
                L = utts[b]["end"] - utts[a]["start"]
                if L > MAX_LEN:
                    break
                if L >= MIN_LEN:
                    yield a, b, (s, e), k == 0


def pick(utts, probs, cmts, segs, w: dict) -> dict | None:
    best = None
    for a, b, seg, first in candidates(utts, segs):
        f = features(utts, probs, cmts, a, b, seg, first)
        sc = sum(w[k] * f[k] for k in FEATS)
        if best is None or sc > best["score"]:
            best = {"a": a, "b": b, "score": sc, "f": f, "short": utts[b]["end"] - utts[a]["start"] < MIN_LEN}
    return best


def weak(f: dict, thr: float = 8.0) -> bool:
    """Không có gì đáng đăng: dưới thr giây demo + công dụng và không báo giá."""
    return f["demo"] + f["benefit"] < thr and f["price"] < 0.5


def vnd(n: int | None) -> str:
    """199000 → 199k, 1290000 → 1,29tr."""
    if not n:
        return ""
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}".rstrip("0").rstrip(".").replace(".", ",") + "tr"
    return f"{n / 1000:g}".replace(".", ",") + "k"


def parse_time(s: str) -> float | None:
    """mm:ss hay h:mm:ss (có thể kèm ngoặc vuông) → giây; không đọc được thì None."""
    parts = str(s or "").strip(" []").split(":")
    try:
        nums = [float(x) for x in parts]
    except ValueError:
        return None
    if len(nums) == 2:
        return nums[0] * 60 + nums[1]
    if len(nums) == 3:
        return nums[0] * 3600 + nums[1] * 60 + nums[2]
    return None


def card_parts(card_info: dict | None, t0: float, t1: float) -> list[str]:
    """Giá và công dụng từ thẻ món (llm/card.py), nói rõ giá báo trong hay ngoài clip."""
    if not card_info:
        return []
    out = []
    sale, lst = card_info.get("sale_price"), card_info.get("list_price")
    if sale:
        price = f"giá {vnd(sale)}" + (f" (gốc {vnd(lst)})" if lst and lst > sale else "")
        t = parse_time(card_info.get("price_time"))
        if t is None:
            out.append(price)
        elif t0 - 1 <= t <= t1 + 1:
            out.append(f"{price}, báo lúc {card.mmss(t)} trong clip")
        else:
            out.append(f"{price} (báo lúc {card.mmss(t)}, ngoài clip)")
    elif card_info.get("price_hint"):
        out.append(f"giá chưa rõ: {card_info['price_hint'][:80]}")
    claims = [c for c in card_info.get("claims") or [] if c][:2]
    if claims:
        out.append("công dụng chính: " + "; ".join(claims))
    return out


def load_card(folder: Path | None, key: str) -> dict | None:
    f = folder / f"{key}.json" if folder else None
    if f and f.exists():
        c = json.loads(f.read_text(encoding="utf-8")).get("card") or {}
        return None if "raw" in c else c
    return None


def reason(utts, probs, cmts, text: dict, a: int, b: int, w_flag: bool, card_info: dict | None = None) -> str:
    """Lý do bằng chữ, chỉ từ các thành phần trong clip (pha từng câu, câu báo giá, comment), cộng giá và công dụng
    của thẻ món nếu có (17/11). Chế độ 3 nhóm không viết lý do bằng luật: lý do do LLM viết (highlight/llm_hl.py)."""
    if GROUP_MAP:
        return ""
    parts = []
    for ph, say in (("DEMO", "có thử/demo"), ("BENEFIT", "nêu công dụng"), ("PRICE_DEAL", "báo giá")):
        k = PHASES.index(ph)
        idx = [i for i in range(a, b + 1) if probs[i][k] >= 0.5]
        if idx:
            i = max(idx, key=lambda j: probs[j][k])  # câu model chắc nhất là pha đó
            quote = " ".join(text.get(utts[i]["utt_id"], "").split()[:10])
            parts.append(f"{say} {card.mmss(utts[i]['start'])} ({len(idx)} câu, vd \"{quote}\")")
    n = sum(utts[a]["start"] <= c <= utts[b]["end"] + 10 for c in cmts)
    if n:
        parts.append(f"{n} comment trong clip")
    parts += card_parts(card_info, utts[a]["start"], utts[b]["end"])
    head = "Clip yếu (ít demo, công dụng, không báo giá)" if w_flag else "Clip"
    return f"{head} {card.mmss(utts[a]['start'])}–{card.mmss(utts[b]['end'])}: " + ("; ".join(parts) or "chỉ giới thiệu")


# ---------------------------------------------------------------- các cách chọn (gồm mốc)

def first60(utts, segs):
    s, e = segs[0]
    b = s
    while b < e and utts[b + 1]["end"] - utts[s]["start"] <= 60:
        b += 1
    return s, b


def random_clip(utts, segs, rng):
    cands = list(candidates(utts, segs))
    a, b, _, _ = rng.choice(cands)
    return a, b


def method_weights(name: str, w: dict) -> dict:
    """Mốc 'chỉ pha', 'chỉ comment' dùng chung pick() với trọng số rút gọn."""
    if name == "chỉ pha":
        return {**{k: 0.0 for k in FEATS}, "demo": 1.0, "benefit": 1.0, "price": 20.0}
    if name == "chỉ comment":
        return {**{k: 0.0 for k in FEATS}, "cmt": 1.0, "early": 1e-3}
    return w


# ---------------------------------------------------------------- món: theo nhãn hay theo Qwen

def gold_products(u):
    """(món nhãn, các đoạn câu của món) theo product_id của từng câu."""
    lab = [x.get("product_id") or None for x in u["utts"]]
    for p in u["doc"]["products"]:
        segs = runs_of(lab, p["product_id"])
        if segs:
            yield p, segs


def qwen_products(u, preds):
    """Món đoán của Qwen ghép một-một với món nhãn (như segment.py); món nhãn không ghép được thì None."""
    g = segment.gold_labels(u)
    p = segment.pred_labels(u, preds[u["unit"]], 30)
    mp = segment.mapping(g, p)
    inv = {v: k for k, v in mp.items()}
    for prod in u["doc"]["products"]:
        k = inv.get(prod["product_id"])
        yield prod, (runs_of(p, k) if k is not None else None)


# ---------------------------------------------------------------- chấm

def evaluate(units, w, phase_src: str, seg_src: str, probs_pred=None, qwen=None, methods=None, seed: int = 363):
    """Hit@0.5 so với highlight, so với highlight hoặc alt, tIoU trung bình; weak_hl P/R. Mỗi cách một dòng."""
    methods = methods or ["công thức", "60 giây đầu", "ngẫu nhiên", "chỉ pha", "chỉ comment"]
    rng = random.Random(seed)
    stats = {m: collections.Counter() for m in methods}
    ious = {m: [] for m in methods}
    for u in units:
        utts = u["utts"]
        cm = comments_of(u["stream_id"])
        if phase_src == "nhãn":
            pr = gold_probs(utts)
        else:
            uniform = [1 / len(PHASES)] * len(PHASES)
            pr = [probs_pred.get(f"{u['stream_id']}/{x['utt_id']}", uniform) for x in utts]
        prods = gold_products(u) if seg_src == "nhãn" else qwen_products(u, qwen)
        for prod, segs in prods:
            hl, alt = prod.get("highlight"), prod.get("alt_highlight")
            gold_weak = "weak_hl" in (prod.get("flags") or [])
            for m in methods:
                c = stats[m]
                c["n"] += 1
                if not segs:  # Qwen không ra món này: tính trượt
                    ious[m].append(0.0)
                    c["miss_seg"] += 1
                    continue
                if m == "60 giây đầu":
                    a, b = first60(utts, segs)
                    best = None
                elif m == "ngẫu nhiên":
                    a, b = random_clip(utts, segs, rng)
                    best = None
                else:
                    best = pick(utts, pr, cm, segs, method_weights(m, w))
                    a, b = best["a"], best["b"]
                clip = [utts[a]["start"], utts[b]["end"]]
                i1 = tiou(clip, hl) or 0.0
                i2 = max(i1, tiou(clip, alt) or 0.0) if alt else i1
                ious[m].append(i1)
                c["hit"] += i1 >= 0.5
                c["hit_any"] += i2 >= 0.5
                if best is not None and m == "công thức" and not GROUP_MAP:
                    pw = weak(best["f"])
                    c["weak_tp"] += pw and gold_weak
                    c["weak_pred"] += pw
                    c["weak_gold"] += gold_weak
    rows = []
    for m in methods:
        c = stats[m]
        n = c["n"] or 1
        row = {"cách": m, "món": c["n"], "Hit@0.5": c["hit"] / n, "Hit@0.5 hoặc alt": c["hit_any"] / n,
               "tIoU TB": statistics.mean(ious[m]) if ious[m] else 0.0}
        if c["miss_seg"]:
            row["món LLM không ra"] = c["miss_seg"]
        if c["weak_pred"] or c["weak_gold"]:
            p = c["weak_tp"] / c["weak_pred"] if c["weak_pred"] else 0
            r = c["weak_tp"] / c["weak_gold"] if c["weak_gold"] else 0
            row["weak_hl P/R"] = f"{p:.2f}/{r:.2f} ({c['weak_pred']} đoán, {c['weak_gold']} nhãn)"
        rows.append(row)
    return rows


def table(rows: list[dict]) -> str:
    cols = list(dict.fromkeys(k for r in rows for k in r))

    def cell(v):
        if isinstance(v, float):
            return f"{v:.2f}" if v > 1 or "tIoU" in str(v) else f"{v:.0%}"
        return "" if v is None else str(v)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(f"{r[k]:.2f}" if k == "tIoU TB" else cell(r.get(k)) for k in cols) + " |")
    return "\n".join(out)


def units_of(side: str) -> list[dict]:
    return segment.load_units(side)


def load_weights() -> dict:
    return {**DEFAULT_W, **json.loads(WEIGHTS.read_text(encoding="utf-8"))} if WEIGHTS.exists() else dict(DEFAULT_W)


# ---------------------------------------------------------------- lệnh

# 24/11 (Daniel chốt): tách món chính là Gemini 3 Flash (gọi qua proxy Kaggle khi thử nghiệm), v2c khúc 300s + soát 240s
SEG_DEFAULT = "google-gemini-3-flash-preview/seg_v2c_t0_c300_split240"


def add_seg_args(p) -> None:
    p.add_argument("--seg", default=SEG_DEFAULT, help="thư mục tách món trong data/llm (mặc định Gemini 3 Flash, chốt 24/11)")
    p.add_argument("--qwen", default=None, help="thư mục tách món cũ trong data/llm/qwen3.8-27b, vd "
                   "seg_v2c_think-disabled_json-on_t0_c300_split240 (cấu hình Qwen chốt 21/11); đè --seg")


def cmd_tune(args) -> None:
    """Dò từng trọng số một (coordinate ascent) trên train, món và pha theo nhãn, mục tiêu Hit@0.5 rồi tIoU."""
    units = units_of("train")
    grid = {"demo": [0, 0.5, 1, 2, 4], "benefit": [0, 0.5, 1, 2, 4], "price": [0, 5, 10, 20, 40, 80],
            "cmt": [0, 1, 3, 10], "start": [0, 5, 10, 20, 40, 80], "early": [0, 0.05, 0.1, 0.3, 1, 3],
            "filler": [0, 5, 10, 20], "cut_price": [0, 5, 10, 20, 40], "length": [-0.3, -0.1, 0, 0.1, 0.3]}

    def obj(w):
        r = evaluate(units, w, "nhãn", "nhãn", methods=["công thức"])[0]
        return r["Hit@0.5"], r["tIoU TB"]
    w = load_weights() if args.resume else dict(DEFAULT_W)
    best = obj(w)
    print(f"bắt đầu: Hit {best[0]:.1%}, tIoU {best[1]:.3f}", flush=True)
    for it in range(args.passes):
        changed = False
        for k in FEATS:
            for v in grid[k]:
                if v == w[k]:
                    continue
                cand = {**w, k: v}
                sc = obj(cand)
                if sc > best:
                    best, w, changed = sc, cand, True
                    print(f"  lượt {it + 1}: {k} = {v} → Hit {sc[0]:.1%}, tIoU {sc[1]:.3f}", flush=True)
        if not changed:
            break
    WEIGHTS.write_text(json.dumps(w, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Ghi {WEIGHTS.relative_to(ROOT)}: {w}")


def cmd_eval(args) -> None:
    w = load_weights()
    units = units_of(args.side)
    out = [f"== Highlight, phía {args.side}, trọng số {WEIGHTS.name if WEIGHTS.exists() else '(mặc định)'}: {w}", ""]
    tiers = [("món nhãn, pha nhãn", "nhãn", "nhãn", None, None)]
    if args.side == "test":
        probs = phobert_probs("test")
        qdir = card.OUT / args.seg
        qwen = {}
        for u in units:
            f = qdir / f"{u['unit']}.json"
            if f.exists():
                rec = json.loads(f.read_text(encoding="utf-8"))
                if rec.get("products") is not None:
                    qwen[u["unit"]] = rec["products"]
        tiers += [(f"món nhãn, pha {phase_name()}", "phobert", "nhãn", probs, None)]
        if all(u["unit"] in qwen for u in units):
            tiers += [(f"món LLM tách ({args.seg}), pha {phase_name()}", "phobert", "qwen", probs, qwen)]
    if args.phase_group:  # mô phỏng model chỉ phân biệt nhóm pha: xác suất nhóm chia đều cho các pha trong nhóm
        sys.path.insert(0, str(ROOT / "model"))
        from merge_classes import GROUPINGS  # noqa: E402
        g = next(v for k, v in GROUPINGS.items() if k.startswith(args.phase_group))
        size = collections.Counter(g.values())

        def merged(pr):
            tot = collections.Counter()
            for k, v in zip(PHASES, pr):
                tot[g[k]] += v
            return [tot[g[k]] / size[g[k]] for k in PHASES]
        tiers = [(f"{name.split(',')[0]}, PhoBERT gộp '{args.phase_group}'", ph, sg,
                  {k: merged(v) for k, v in probs.items()}, qwen) for name, ph, sg, probs, qwen in tiers if ph == "phobert"]
        out[0] += f" | --phase-group {args.phase_group}"
    if args.phase_off:  # đo pha giúp được bao nhiêu: mọi câu xác suất 7 pha bằng nhau, giữ trọng số và mọi tín hiệu khác
        tiers = [(f"{name.split(',')[0]}, KHÔNG pha", "phobert", sg, {}, qwen) for name, ph, sg, probs, qwen in tiers
                 if ph == "phobert" or args.side == "train"]
        out[0] += " | --phase-off"
    for name, ph, sg, probs, qwen in tiers:
        out += [f"### {name}", "", table(evaluate(units, w, ph, sg, probs, qwen)), ""]
    text = "\n".join(out)
    print(text)
    tag = ("_phase-off" if args.phase_off else f"_group{args.phase_group[0]}" if args.phase_group else "") + gtag()
    (HERE / f"eval_{args.side}{card.text_tag()}{tag}.md").write_text(text + "\n", encoding="utf-8")


def covered(utts, segs, iv) -> float:
    """Phần (0–1) của khoảng iv nằm trong các đoạn câu segs."""
    if not iv or iv[1] <= iv[0]:
        return 0.0
    tot = sum(max(0.0, min(iv[1], utts[e]["end"]) - max(iv[0], utts[s]["start"])) for s, e in segs)
    return tot / (iv[1] - iv[0])


def cmd_loss(args) -> None:
    """Vì sao highlight tụt khi thay món nhãn bằng món Qwen: công thức + pha PhoBERT, chấm từng món nhãn ở hai tầng,
    món trúng ở tầng nhãn mà trượt ở tầng Qwen thì xếp vào lý do đầu tiên khớp (thứ tự như dưới)."""
    w = load_weights()
    units = units_of("test")
    probs = phobert_probs("test")
    qdir = card.OUT / args.seg
    qwen = {u["unit"]: json.loads((qdir / f"{u['unit']}.json").read_text(encoding="utf-8"))["products"] for u in units}
    reasons = ["no LLM product: merged into an LLM product matched to another labeled product",
               "no LLM product: sentences left unassigned / spread over several LLM products",
               "labeled highlight mostly outside the LLM product (<50% covered)",
               "LLM product start off by >15 s", "LLM product also covers >30 s of other labeled products",
               "other: start within 15 s, formula picked a different clip"]
    cnt, gain, both, ex = collections.Counter(), 0, 0, collections.defaultdict(list)
    n = 0
    for u in units:
        utts = u["utts"]
        uniform = [1 / len(PHASES)] * len(PHASES)
        pr = [probs.get(f"{u['stream_id']}/{x['utt_id']}", uniform) for x in utts]
        cm = comments_of(u["stream_id"])
        glab = segment.gold_labels(u)
        plab = segment.pred_labels(u, qwen[u["unit"]], 30)
        gp = {p["product_id"]: s for p, s in gold_products(u)}
        for prod, qsegs in qwen_products(u, qwen):
            pid, hl = prod["product_id"], prod.get("highlight")
            gsegs = gp.get(pid)
            if not gsegs or not hl:
                continue
            n += 1
            bg = pick(utts, pr, cm, gsegs, w)
            hit_g = (tiou([utts[bg["a"]]["start"], utts[bg["b"]]["end"]], hl) or 0) >= 0.5
            hit_q = False
            if qsegs:
                bq = pick(utts, pr, cm, qsegs, w)
                hit_q = (tiou([utts[bq["a"]]["start"], utts[bq["b"]]["end"]], hl) or 0) >= 0.5
            if hit_g and hit_q:
                both += 1
            if hit_q and not hit_g:
                gain += 1
            if not hit_g or hit_q:
                continue
            if not qsegs:  # món nhãn không được ghép: câu của nó rơi vào món Qwen của món khác, hay không vào đâu
                mine = collections.Counter(p for p, g in zip(plab, glab) if g == pid)
                top, top_n = mine.most_common(1)[0] if mine else (None, 0)
                mapped = set(segment.mapping(glab, plab))
                r = 0 if top is not None and top in mapped and top_n >= 0.5 * sum(mine.values()) else 1
            elif covered(utts, qsegs, hl) < 0.5:
                r = 2
            elif abs(utts[qsegs[0][0]]["start"] - utts[gsegs[0][0]]["start"]) > 15:
                r = 3
            else:
                k = plab[qsegs[0][0]]
                other = sum(x["end"] - x["start"] for x, p, g in zip(utts, plab, glab) if p == k and g and g != pid)
                r = 4 if other > 30 else 5
            cnt[r] += 1
            gs, qs = utts[gsegs[0][0]]["start"], (utts[qsegs[0][0]]["start"] if qsegs else None)
            ex[r].append(f"{u['unit'][3:40]} {pid} '{(prod.get('name') or '')[:35]}': labeled start {gs:.0f}s"
                         + (f", LLM start {qs:.0f}s, LLM span {sum(utts[e]['end'] - utts[s]['start'] for s, e in qsegs):.0f}s"
                            f" vs labeled {sum(utts[e]['end'] - utts[s]['start'] for s, e in gsegs):.0f}s" if qsegs else ""))
    hits_g = both + sum(cnt.values())
    lines = [f"== Highlight loss, labeled products -> LLM products ({args.seg}), formula 7 phases + PhoBERT, test",
             f"{n} labeled products with a highlight; hit with labeled products {hits_g}, with LLM products {both + gain}",
             f"hit in both {both}; lost {sum(cnt.values())}; gained {gain} (miss with labels, hit with LLM products)", ""]
    for r, name in enumerate(reasons):
        lines.append(f"  {cnt[r]:3d}  {name}")
    for r, name in enumerate(reasons):
        if ex[r]:
            lines += ["", f"-- {name}"] + [f"   {e}" for e in ex[r][:args.n]]
    text = "\n".join(lines)
    print(text)
    (HERE / f"loss_test_{args.seg.split('/')[0]}{gtag()}.txt").write_text(text + "\n", encoding="utf-8")


def non_overlap(cands, utts, k: int, overlap: float) -> list[tuple[int, int]]:
    """Lấy lần lượt theo thứ tự cands, bỏ clip chồng (tIoU) ≥ overlap với clip đã lấy; tối đa k clip."""
    out = []
    for a, b in cands:
        iv = [utts[a]["start"], utts[b]["end"]]
        if all((tiou(iv, [utts[x]["start"], utts[y]["end"]]) or 0) < overlap for x, y in out):
            out.append((a, b))
            if len(out) == k:
                break
    return out


def top_clips(utts, probs, cmts, segs, w, k: int, overlap: float) -> list[tuple[int, int]]:
    scored = sorted(((sum(w[x] * f[x] for x in FEATS), a, b) for a, b, seg, first in candidates(utts, segs)
                     for f in [features(utts, probs, cmts, a, b, seg, first)]), reverse=True)
    return non_overlap([(a, b) for _, a, b in scored], utts, k, overlap)


LEVEL_RANK = {"dat": 2, "tam": 1, "khong": 0}


def passing_clips(clips: list[dict]) -> list[dict]:
    """Cách chọn 25/11 (thang_diem_clip_v1.md): đưa mọi clip đạt ít nhất một loại (Giới thiệu hoặc Chốt deal),
    xếp theo điểm LLM rồi hạng công thức; không có clip đạt thì đưa 1 clip tốt nhất, gắn `tam = True`
    ("tạm, chưa đạt"). Mỗi clip là dict có `rank` (hạng công thức, clip đã không chồng nhau) và `lv` = levels()
    của cham_clip ({intro, deal, intro_score, deal_score}; rỗng nếu LLM chưa chấm được)."""
    def best(c):
        lv = c.get("lv") or {}
        return (max(LEVEL_RANK.get(lv.get("intro"), -1), LEVEL_RANK.get(lv.get("deal"), -1)),
                (lv.get("intro_score") or 0) / 8 + (lv.get("deal_score") or 0) / 9, -c["rank"])
    ok = [c for c in clips if "dat" in ((c.get("lv") or {}).get("intro"), (c.get("lv") or {}).get("deal"))]
    if ok:
        return [dict(c, tam=False) for c in sorted(ok, key=best, reverse=True)]
    return [dict(max(clips, key=best), tam=True)] if clips else []


def clip_status(lv: dict) -> str:
    """Mức để đưa shop: 'dat' nếu đạt ít nhất một loại, 'tam' nếu tạm ít nhất một loại, không thì 'khong'."""
    got = {(lv or {}).get("intro"), (lv or {}).get("deal")}
    return "dat" if "dat" in got else "tam" if "tam" in got else "khong"


def shop_clips(clips: list[dict]) -> list[dict]:
    """Cách đưa clip cho shop (Daniel 27/11): mọi clip đạt hoặc tạm, gom theo đoạn bán món (`seg`, lần host bán/quay
    lại món, theo giờ), trong mỗi đoạn clip đạt trước rồi tạm, cùng mức thì theo hạng công thức. Không có clip đạt
    hay tạm thì đưa 1 clip hạng 1 công thức, mức 'khong' ("chưa đạt"). Không giới hạn số clip; shop tự chọn.
    Mỗi clip: dict có `rank`, `seg` (số thứ tự đoạn), `lv` = levels() của cham_clip."""
    for c in clips:
        c["status"] = clip_status(c.get("lv"))
    keep = [c for c in clips if c["status"] != "khong"]
    if any("points" in (c.get("lv") or {}) for c in clips):  # clip_j5: xếp cả món, Đạt trước Tạm, cùng mức thì theo điểm
        order = sorted(keep or clips, key=lambda c: (-LEVEL_RANK[c["status"]], -(c.get("lv") or {}).get("points", -1),
                                                     c["rank"]))
        return order if keep else order[:1]
    if not keep:
        return [dict(min(clips, key=lambda c: c["rank"]), status="khong")] if clips else []
    return sorted(keep, key=lambda c: (c["seg"], -LEVEL_RANK[c["status"]], c["rank"]))


def drop_repeats(clips: list[dict], utts: list[dict], overlap: float = 0.3) -> list[dict]:
    """Cắt im lặng (cham_clip.trim_silence, cờ `trimmed`) có thể làm hai clip của một món gần trùng nhau, hay cùng giây bắt
    đầu nên cùng mã clip: giữ clip đứng trước trong danh sách đã xếp. Clip không bị cắt thì không động tới."""
    iv = lambda c: [utts[c["a"]]["start"], utts[c["b"]]["end"]]  # noqa: E731
    out: list[dict] = []
    for c in clips:
        if not any((c.get("trimmed") or x.get("trimmed")) and
                   (int(iv(c)[0]) == int(iv(x)[0]) or (tiou(iv(c), iv(x)) or 0) >= overlap) for x in out):
            out.append(c)
    return out


def seq_clips(utts, segs, k: int) -> list[tuple[int, int]]:
    """Mốc: các đoạn ~60 giây nối nhau từ đầu món (đoạn đầu = mốc '60 giây đầu')."""
    out = []
    for s, e in segs:
        a = s
        while a <= e and len(out) < k:
            b = a
            while b < e and utts[b + 1]["end"] - utts[a]["start"] <= 60:
                b += 1
            out.append((a, b))
            a = b + 1
    return out[:k]


def cmd_topk(args) -> None:
    """Mỗi món đưa ra k clip không chồng nhau (thang điểm v1, highlight/thang_diem_clip_v1.md); trúng nếu một clip
    có tIoU ≥ 0,5 với clip người gán (hoặc alt). k và ngưỡng chồng đặt trước, không chỉnh trên test."""
    w = load_weights()
    units = units_of(args.side)
    probs = phobert_probs(args.side) if args.side == "test" else None
    tiers = [(f"labeled products, {phase_name()} phases" if probs else "labeled products, labeled phases", "nhãn")]
    seg = {}
    if args.side == "test":
        qdir = card.OUT / args.seg
        seg = {u["unit"]: json.loads((qdir / f"{u['unit']}.json").read_text(encoding="utf-8"))["products"] for u in units}
        tiers.append((f"LLM products ({args.seg}), {phase_name()} phases", "llm"))
    rng = random.Random(363)
    lines = [f"== Top-{args.k} highlight clips per product (overlap < {args.overlap}), side {args.side}; "
             f"hit = tIoU >= 0.5 with labeled clip; 'or alt' also accepts alt_highlight", ""]
    for name, src in tiers:
        c = collections.Counter()
        for u in units:
            utts = u["utts"]
            if probs is None:
                pr = gold_probs(utts)
            else:
                uniform = [1 / len(PHASES)] * len(PHASES)
                pr = [probs.get(f"{u['stream_id']}/{x['utt_id']}", uniform) for x in utts]
            cm = comments_of(u["stream_id"])
            gsegs = {p["product_id"]: s for p, s in gold_products(u)}
            prods = gold_products(u) if src == "nhãn" else qwen_products(u, seg)
            for prod, segs in prods:
                hl, alt = prod.get("highlight"), prod.get("alt_highlight")
                if not hl or prod["product_id"] not in gsegs:
                    continue
                gs = gsegs[prod["product_id"]]
                long_ = sum(utts[e]["end"] - utts[s]["start"] for s, e in gs) >= 180
                for grp in ("all", "long") if long_ else ("all",):
                    c[(grp, "n")] += 1
                if not segs:
                    continue
                cands = list(candidates(utts, segs))
                methods = {"formula": top_clips(utts, pr, cm, segs, w, args.k, args.overlap),
                           "60 s blocks from product start": seq_clips(utts, segs, args.k),
                           "random": non_overlap([(a, b) for a, b, _, _ in rng.sample(cands, len(cands))],
                                                 utts, args.k, args.overlap)}
                for m, clips in methods.items():
                    ious = [tiou([utts[a]["start"], utts[b]["end"]], hl) or 0 for a, b in clips]
                    ialt = [tiou([utts[a]["start"], utts[b]["end"]], alt) or 0 for a, b in clips] if alt else [0] * len(clips)
                    for grp in ("all", "long") if long_ else ("all",):
                        c[(grp, m, "clips")] += len(clips)
                        c[(grp, m, "hit1")] += bool(ious) and ious[0] >= 0.5
                        c[(grp, m, "hitk")] += any(x >= 0.5 for x in ious)
                        c[(grp, m, "hitk_alt")] += any(max(x, y) >= 0.5 for x, y in zip(ious, ialt))
        lines += [f"### {name}", "", f"| products | method | Hit@1 | Hit@{args.k} | Hit@{args.k} or alt | clips per product |",
                  "|---|---|---|---|---|---|"]
        for grp, label in (("all", "all"), ("long", ">= 3 min")):
            n = c[(grp, "n")]
            for m in ("formula", "60 s blocks from product start", "random"):
                lines.append(f"| {label} ({n}) | {m} | {c[(grp, m, 'hit1')] / n:.0%} | {c[(grp, m, 'hitk')] / n:.0%} | "
                             f"{c[(grp, m, 'hitk_alt')] / n:.0%} | {c[(grp, m, 'clips')] / n:.1f} |")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    (HERE / f"topk_{args.side}{card.text_tag()}{gtag()}.md").write_text(text + "\n", encoding="utf-8")


def viewers_of(sid: str) -> list[tuple[float, int]]:
    """(giây, số người đang xem) theo viewers.jsonl (RoomUserSeqEvent.total, ~2–5 giây một mẫu)."""
    f = card.RAW / sid / "viewers.jsonl"
    if not f.exists():
        return []
    rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    return sorted((r["t"], r["viewers"]) for r in rows if r.get("viewers") is not None)


def viewers_at(series, t: float) -> float | None:
    import bisect
    i = bisect.bisect_right([x for x, _ in series], t) - 1
    return series[i][1] if i >= 0 else None


def cmd_viewers(args) -> None:
    """Số người xem và comment có giúp chọn highlight không: với mỗi món nhãn, xếp clip người gán trong mọi clip ứng viên theo
    từng đặc trưng (0 = thấp nhất, 1 = cao nhất). Đặc trưng vô dụng thì trung bình ~0,5. So với điểm công thức."""
    w = load_weights()
    units = units_of(args.side)
    probs = phobert_probs(args.side) if args.side == "test" else None
    ranks = collections.defaultdict(list)
    n_no = 0
    for u in units:
        utts = u["utts"]
        series = viewers_of(u["stream_id"])
        if len(series) < 10:
            n_no += 1
            continue
        w0, w1 = u["doc"]["window"]
        inside = [v for t, v in series if w0 <= t <= w1]
        if not inside or not (args.min_viewers <= statistics.median(inside) < args.max_viewers):
            continue  # chỉ xét cửa sổ có số người xem trung vị trong khoảng [min, max)
        if probs is None:
            pr = gold_probs(utts)
        else:
            uniform = [1 / len(PHASES)] * len(PHASES)
            pr = [probs.get(f"{u['stream_id']}/{x['utt_id']}", uniform) for x in utts]
        cm = comments_of(u["stream_id"])
        for prod, segs in gold_products(u):
            hl = prod.get("highlight")
            if not hl:
                continue
            cands = list(candidates(utts, segs))
            if len(cands) < 5:
                continue
            feats = {}
            for a, b, seg, first in cands:
                t0, t1 = utts[a]["start"], utts[b]["end"]
                grid = [viewers_at(series, t0 + i * 5) for i in range(int((t1 - t0) // 5) + 1)]
                grid = [g for g in grid if g is not None]
                v0, v1 = viewers_at(series, t0), viewers_at(series, t1)
                f = features(utts, pr, cm, a, b, seg, first)
                feats[(a, b)] = {"viewers mean": statistics.mean(grid) if grid else 0,
                                 "viewers change (end - start)": (v1 or 0) - (v0 or 0),
                                 "viewers change after clip (+30 s)": (viewers_at(series, t1 + 30) or 0) - (v1 or 0),
                                 "comments in clip (+10 s)": f["cmt"],
                                 "comments per minute in clip": f["cmt"] / max(t1 - t0, 1) * 60,
                                 "comments in 30 s after clip": sum(t1 + 10 < c <= t1 + 40 for c in cm),
                                 "formula score": sum(w[x] * f[x] for x in FEATS)}
            gold = max(feats, key=lambda k: tiou([utts[k[0]]["start"], utts[k[1]]["end"]], hl) or 0)
            for name in feats[gold]:
                vals = [v[name] for v in feats.values()]
                g = feats[gold][name]
                ranks[name].append((sum(x < g for x in vals) + 0.5 * sum(x == g for x in vals) - 0.5) / (len(vals) - 1))
    lines = [f"== Viewer count and comments as highlight signals, side {args.side}: rank of the labeled clip among all candidate "
             f"clips of its product (0 = lowest, 1 = highest, 0.5 = no signal); {n_no} windows without viewer data; "
             f"windows with median viewers in [{args.min_viewers:g}, {args.max_viewers:g})", "",
             "| feature | products | mean rank | share ranked in top 20% |", "|---|---|---|---|"]
    for name, r in ranks.items():
        lines.append(f"| {name} | {len(r)} | {statistics.mean(r):.2f} | {sum(x >= 0.8 for x in r) / len(r):.0%} |")
    text = "\n".join(lines)
    print(text)
    tag = f"_v{args.min_viewers:g}-{args.max_viewers:g}" if (args.min_viewers, args.max_viewers) != (0, float("inf")) else ""
    (HERE / f"viewers_{args.side}{tag}{gtag()}.md").write_text(text + "\n", encoding="utf-8")


def mean_viewers(series, t0: float, t1: float) -> float | None:
    grid = [viewers_at(series, t0 + i * 5) for i in range(int((t1 - t0) // 5) + 1)]
    grid = [g for g in grid if g is not None]
    return statistics.mean(grid) if grid else None


def session_pct(series):
    """Hàm phân vị trong cả phiên: tỉ lệ thời gian (lưới 5 giây) số người xem thấp hơn x. Chuẩn hoá theo phiên nên dùng
    được cho live 10 người lẫn vài nghìn người. Lưu ý: cả phiên là thông tin offline; khi live chỉ có phần đã qua."""
    import bisect
    t_end = series[-1][0]
    vals = sorted(v for v in (viewers_at(series, i * 5.0) for i in range(int(t_end // 5) + 1)) if v is not None)

    def pct(x: float) -> float:
        lo, hi = bisect.bisect_left(vals, x), bisect.bisect_right(vals, x)
        return (lo + 0.5 * (hi - lo)) / len(vals)
    return pct


def cmd_viewgate(args) -> None:
    """Ý Daniel 24/11: đoạn có số người xem thấp hơn phân vị q của chính phiên đó thì không tính là highlight. Đo:
    (1) clip người gán nằm ở phân vị nào; (2) món weak_hl có rơi vào lúc vắng người hơn không; (3) Hit@1/Hit@k của công
    thức khi bỏ ứng viên dưới ngưỡng (strict: món không còn ứng viên thì không ra clip; fallback: dùng lại mọi ứng viên)."""
    w = load_weights()
    units = units_of(args.side)
    probs = phobert_probs(args.side) if args.side == "test" else None
    gold_p, rand_p, prod_p = [], [], []
    c = collections.Counter()
    for u in units:
        utts = u["utts"]
        series = viewers_of(u["stream_id"])
        if len(series) < 10:
            continue
        pct = session_pct(series)
        if probs is None:
            pr = gold_probs(utts)
        else:
            uniform = [1 / len(PHASES)] * len(PHASES)
            pr = [probs.get(f"{u['stream_id']}/{x['utt_id']}", uniform) for x in utts]
        cm = comments_of(u["stream_id"])
        for prod, segs in gold_products(u):
            hl, alt = prod.get("highlight"), prod.get("alt_highlight")
            if not hl:
                continue
            mv = mean_viewers(series, *hl)
            if mv is None:
                continue
            c["n"] += 1
            gold_p.append(pct(mv))
            seg_v = [(utts[e]["end"] - utts[s]["start"], mean_viewers(series, utts[s]["start"], utts[e]["end"])) for s, e in segs]
            seg_v = [(d, v) for d, v in seg_v if v is not None]
            prod_p.append((pct(sum(d * v for d, v in seg_v) / sum(d for d, _ in seg_v)), "weak_hl" in (prod.get("flags") or [])))
            scored = []
            for a, b, seg, first in candidates(utts, segs):
                f = features(utts, pr, cm, a, b, seg, first)
                v = mean_viewers(series, utts[a]["start"], utts[b]["end"])
                scored.append((sum(w[x] * f[x] for x in FEATS), a, b, pct(v) if v is not None else 0.5))
            scored.sort(reverse=True)
            rand_p += [p for *_, p in scored]
            for q in args.gates:
                kept = [(a, b) for _, a, b, p in scored if p >= q]
                for mode in ("strict", "fallback"):
                    pool = kept if kept or mode == "strict" else [(a, b) for _, a, b, _ in scored]
                    if not pool:
                        c[(q, mode, "empty")] += 1
                        continue
                    clips = non_overlap(pool, utts, args.k, 0.3)
                    hits = [max(tiou([utts[a]["start"], utts[b]["end"]], hl) or 0,
                                (tiou([utts[a]["start"], utts[b]["end"]], alt) or 0) if alt else 0) >= 0.5 for a, b in clips]
                    c[(q, mode, "hit1")] += hits[0]
                    c[(q, mode, "hitk")] += any(hits)
    n = c["n"]
    weak = [p for p, wk in prod_p if wk]
    good = [p for p, wk in prod_p if not wk]
    auc = (sum((g > x) + 0.5 * (g == x) for g in good for x in weak) / (len(good) * len(weak))) if weak and good else None
    lines = [f"== Viewer-percentile gate (Daniel 24/11), side {args.side}, labeled products; percentile = share of the "
             f"session's time with fewer viewers (offline: uses the whole session)", "",
             f"Labeled clips: {n}; mean percentile {statistics.mean(gold_p):.2f} (all candidate clips {statistics.mean(rand_p):.2f}); "
             f"below p25 {sum(p < 0.25 for p in gold_p) / n:.0%}, below median {sum(p < 0.5 for p in gold_p) / n:.0%}",
             f"Products: weak_hl {len(weak)} mean percentile {statistics.mean(weak) if weak else float('nan'):.2f}, "
             f"others {len(good)} {statistics.mean(good):.2f}; AUC (others higher than weak_hl) "
             + (f"{auc:.2f}" if auc is not None else "-"), "",
             f"| gate (drop candidates below percentile) | mode | Hit@1 (or alt) | Hit@{args.k} (or alt) | products left without clip |",
             "|---|---|---|---|---|"]
    for q in args.gates:
        for mode in ("strict", "fallback"):
            lines.append(f"| {q:g} | {mode} | {c[(q, mode, 'hit1')] / n:.0%} | {c[(q, mode, 'hitk')] / n:.0%} | "
                         f"{c[(q, mode, 'empty')]} |")
    text = "\n".join(lines)
    print(text)
    (HERE / f"viewgate_{args.side}{gtag()}.md").write_text(text + "\n", encoding="utf-8")


def cmd_show(args) -> None:
    w = load_weights()
    units = units_of(args.side)
    probs = phobert_probs(args.side) if args.phase == "phobert" else None
    shown = 0
    for u in units:
        utts = u["utts"]
        cm = comments_of(u["stream_id"])
        uniform = [1 / len(PHASES)] * len(PHASES)
        pr = gold_probs(utts) if probs is None else [probs.get(f"{u['stream_id']}/{x['utt_id']}", uniform) for x in utts]
        for prod, segs in gold_products(u):
            best = pick(utts, pr, cm, segs, w)
            clip = [utts[best["a"]]["start"], utts[best["b"]]["end"]]
            wk = weak(best["f"])
            ci = load_card(cards_dir(args), f"{u['unit']}__{prod['product_id']}")
            print(f"{u['unit'][3:]} {prod['product_id']} {prod.get('name', '')[:50]}"
                  + (f"  | thẻ: {ci.get('name', '')} ({ci.get('brand', '')})" if ci else ""))
            print(f"   máy: {reason(utts, pr, cm, u['text'], best['a'], best['b'], wk, ci)}")
            hl = prod.get("highlight")
            print(f"   nhãn: {card.mmss(hl[0])}–{card.mmss(hl[1])}" + (" weak_hl" if "weak_hl" in (prod.get("flags") or [])
                                                                        else "") + f"; tIoU {tiou(clip, hl) or 0:.2f}")
            shown += 1
            if shown >= args.n:
                return


def cards_dir(args) -> Path | None:
    d = card.OUT / args.cards if args.cards else None
    return d if d and d.exists() else None


def cmd_export(args) -> None:
    """Mỗi món một dòng cho shop (món theo nhãn, thẻ món của LLM): tên, brand, giá, claims, clip, lý do."""
    w = load_weights()
    units = units_of(args.side)
    probs = phobert_probs(args.side) if args.phase == "phobert" else None
    rows = []
    for u in units:
        utts = u["utts"]
        cm = comments_of(u["stream_id"])
        uniform = [1 / len(PHASES)] * len(PHASES)
        pr = gold_probs(utts) if probs is None else [probs.get(f"{u['stream_id']}/{x['utt_id']}", uniform) for x in utts]
        for prod, segs in gold_products(u):
            best = pick(utts, pr, cm, segs, w)
            wk = weak(best["f"])
            ci = load_card(cards_dir(args), f"{u['unit']}__{prod['product_id']}") or {}
            rows.append({"phiên": u["unit"], "món": prod["product_id"], "tên": ci.get("name", ""),
                         "brand": ci.get("brand", ""), "ngành": ci.get("category", ""),
                         "giá bán": ci.get("sale_price") or "", "giá gốc": ci.get("list_price") or "",
                         "claims": "; ".join(ci.get("claims") or []),
                         "clip từ": card.mmss(utts[best["a"]]["start"]), "clip đến": card.mmss(utts[best["b"]]["end"]),
                         "weak_hl": int(wk),
                         "lý do": reason(utts, pr, cm, u["text"], best["a"], best["b"], wk, ci or None)})
    out = ROOT / "data" / "highlight" / f"bang_{args.side}_{args.phase}{card.text_tag()}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"{len(rows)} món, {sum(bool(r['tên']) for r in rows)} có thẻ món → {out.relative_to(ROOT)} (mở bằng Excel)")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("tune")
    p.add_argument("--passes", type=int, default=3)
    p.add_argument("--resume", action="store_true", help="bắt đầu từ weights.json đã có")
    p = sub.add_parser("eval")
    p.add_argument("--side", default="test", choices=["train", "test"])
    add_seg_args(p)
    p.add_argument("--phase-off", action="store_true",
                   help="bỏ pha (mọi câu xác suất pha bằng nhau) để đo pha giúp highlight bao nhiêu")
    p.add_argument("--phase-group", default="", choices=["", "5", "3"],
                   help="mô phỏng PhoBERT chỉ phân biệt nhóm pha (cách gộp trong model/merge_classes.py), giữ trọng số")
    p = sub.add_parser("viewers", help="số người xem, comment có giúp chọn highlight không")
    p.add_argument("--side", default="train", choices=["train", "test"])
    p.add_argument("--min-viewers", type=float, default=0, help="chỉ xét cửa sổ có số người xem trung vị từ mức này")
    p.add_argument("--max-viewers", type=float, default=float("inf"), help="... và dưới mức này")
    p = sub.add_parser("viewgate", help="bỏ đoạn có số người xem dưới phân vị q của phiên (ý Daniel 24/11)")
    p.add_argument("--side", default="train", choices=["train", "test"])
    p.add_argument("--gates", type=float, nargs="+", default=[0, 0.1, 0.25, 0.5])
    p.add_argument("--k", type=int, default=3)
    p = sub.add_parser("topk", help="mỗi món k clip không chồng nhau, Hit@k (thang điểm v1)")
    p.add_argument("--side", default="test", choices=["train", "test"])
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--overlap", type=float, default=0.3, help="bỏ clip có tIoU với clip đã lấy từ ngưỡng này")
    add_seg_args(p)
    p = sub.add_parser("loss", help="vì sao highlight tụt khi dùng món LLM tách (test)")
    add_seg_args(p)
    p.add_argument("--n", type=int, default=6, help="số ví dụ in cho mỗi lý do")
    for name in ("show", "export"):
        p = sub.add_parser(name)
        p.add_argument("--side", default="test", choices=["train", "test"])
        p.add_argument("--phase", default="nhãn" if name == "show" else "phobert", choices=["nhãn", "phobert"])
        # thẻ món theo món nhãn (llm/card.py run); DeepSeek v3 là cấu hình chốt cho thẻ món; rỗng = không dùng thẻ
        p.add_argument("--cards", default="deepseek-flash/v3", help="thư mục thẻ món trong data/llm")
        if name == "show":
            p.add_argument("--n", type=int, default=5)
    for p in sub.choices.values():
        card.add_text_arg(p)
        p.add_argument("--groups", default="3", choices=["3", "7"],
                       help="pha (Daniel chốt 3 nhóm 24/11): 3 = BAN / GIA_CHOT / KHAC, trọng số weights_g3.json, bỏ "
                            "weak_hl, PhoBERT lần 20261124_0252; 7 = 7 pha như các bảng trước 24/11")
        p.add_argument("--phase-run", default="", help="thư mục data/phase_runs/<lần chạy> có runs/<cấu hình>_s*/pred_*.jsonl"
                       " (mặc định 20261125_0105 = PhoBERT + LightGBM khi --groups 3, 20261113_1802 khi --groups 7; chữ PhoWhisper)")
        p.add_argument("--phase-cfg", default="ctx2", help="cấu hình PhoBERT trong lần chạy đó")
    args = ap.parse_args()
    global PHASE_RUNS, PHASE_CFG
    card.TEXT = args.text
    if args.phase_run:
        PHASE_RUNS = ROOT / "data" / "phase_runs" / args.phase_run / "runs"
    PHASE_CFG = args.phase_cfg
    if args.groups == "3":
        if getattr(args, "phase_group", "") or getattr(args, "phase_off", False):
            sys.exit("--phase-group / --phase-off simulate on 7-phase PhoBERT: add --groups 7")
        if not args.phase_run:
            if args.text:
                sys.exit("No 3-group PhoBERT run on this text set yet: add --groups 7 (and --phase-run of that text set)")
            PHASE_RUNS = ROOT / "data" / "phase_runs" / G3_RUN / "runs"
        use_groups("3")
        PHASE_CFG = args.phase_cfg if args.phase_cfg != "ctx2" else ("g3ctx2" if args.phase_run else G3_CFG)
    if getattr(args, "qwen", None):  # tên thư mục cũ trong data/llm/qwen3.8-27b
        args.seg = f"qwen3.8-27b/{args.qwen}"
    if getattr(args, "seg", None) and args.text and not args.seg.endswith(card.text_tag()):
        args.seg += card.text_tag()  # mặc định theo bộ chữ: thư mục tách món chạy trên cùng bộ chữ
    {"tune": cmd_tune, "eval": cmd_eval, "show": cmd_show, "export": cmd_export, "loss": cmd_loss, "topk": cmd_topk, "viewers": cmd_viewers, "viewgate": cmd_viewgate}[args.cmd](args)


if __name__ == "__main__":
    main()
