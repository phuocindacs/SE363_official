"""So nhãn 3 nhóm pha với 7 pha khi đưa vào prompt của LLM. Cách đo, kết quả và giới hạn: highlight/so_pha.md.

Hệ thống không đưa nhãn pha vào prompt nào; script này gắn thêm nhãn để thử. Cần dữ liệu ở data/ (không có trên git).

    python highlight/so_pha.py thu      # thử prompt trên 2 phiên train
    python highlight/so_pha.py judge    # Gemini chấm mọi clip ứng viên của test, 6 điều kiện
    python highlight/so_pha.py giai     # Gemini viết phần giải thích clip
    python highlight/so_pha.py cham     # Sonnet kiểm từng ý
    python highlight/so_pha.py cap      # Sonnet so từng cặp, hai thứ tự
    python highlight/so_pha.py bang     # bảng kết quả (data/so_pha/ket_qua.md)
"""
import argparse, collections, concurrent.futures as cf, hashlib, json, random, sys, threading, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "llm"), str(ROOT / "pipeline"), str(ROOT / "model")]
import cham_clip as cc, card, llm_hl, providers, segment  # noqa: E402,E401
from tien_ich import tiou  # noqa: E402
hl = cc.hl
SEG = "google-gemini-3-flash-preview/seg_v2c_t0_c300_split240"
OUT = ROOT / "data" / "so_pha"
GEMINI, SONNET = cc.MODEL, "anthropic/claude-sonnet-5@default"
PROVIDER = "kaggle"  # --provider
ARMS = ["K", "P3", "P3b", "P7", "G3", "G7"]
P7L = list(hl.PHASES)
from phase import GROUPS  # noqa: E402
G3MAP = GROUPS["3"]
NOTE = "Trong ngoặc cạnh mã câu là pha của câu do máy đoán (có thể sai), chỉ để tham khảo: "
LEG3 = NOTE + "BAN = giới thiệu món, thao tác thử trên camera, nói công dụng; GIA_CHOT = báo giá, ưu đãi, kêu chốt đơn; KHAC = hỏi đáp với người xem, ngoài lề."
LEG7 = NOTE + ("INTRO = giới thiệu món là gì; DEMO = host đang thao tác thử món trên camera; BENEFIT = nói công dụng; "
               "PRICE_DEAL = báo giá, ưu đãi cụ thể; CTA = kêu chốt đơn; QA = hỏi đáp với người xem; FILLER = ngoài lề.")
GIAI = """Bạn viết phần giải thích clip highlight cho shop livestream bán hàng tiếng Việt. Shop đọc phần này để biết clip có gì mà không cần xem lại video.
Bạn chỉ có lời nói (chữ do máy nghe chép lại, có thể méo), không thấy hình: chỉ nói host thử, cầm, cho xem khi chính lời host nói ra.

Món: {name}
Các câu trong clip có dấu "»"; vài câu trước và sau clip (không dấu) chỉ để hiểu ngữ cảnh.

{lines}

Nêu mọi ý đáng nói trong các câu có dấu "»": host thử gì, công dụng gì, thông tin gì về món, giá hay ưu đãi gì, trả lời câu hỏi gì, kêu chốt ra sao. Mỗi ý một mục, cụ thể, dưới 25 chữ, kèm mã câu làm bằng chứng. Không lặp ý, không thêm điều không có trong lời host.
Trả về đúng một JSON: {{"ly_do": "1–2 câu: vì sao clip đáng hay không đáng đăng", "chi_tiet": [{{"cau": "s0001", "y": "..."}}]}}"""
CHECK = """Bạn kiểm các bản giải thích clip do nhiều máy viết cho cùng một clip livestream bán hàng tiếng Việt. Chữ do máy nghe chép lại, có thể sai chính tả.

LỜI HOST (câu có dấu "»" là trong clip):
{lines}

{reports}

Với MỖI bản và MỖI mục của bản đó, theo đúng thứ tự, trả:
- "ok": true nếu lời trong các câu "»" có nói hoặc thể hiện rõ ý đó (diễn đạt khác, sửa chữ méo vẫn tính); false nếu không có, sai số, sai món, hay suy diễn thêm.
- "trung": true nếu ý lặp lại một mục trước đó trong cùng bản.
- "loai": "thu" (host thao tác thử món), "cong_dung", "thong_tin" (món là gì, thành phần, cách dùng), "gia" (giá, ưu đãi), "chot", "hoi_dap", "khac".
Trả về đúng một JSON: {{"A": [{{"ok": true, "trung": false, "loai": "cong_dung"}}], "B": [...]}}"""
PAIR = """Hai bản giải thích dưới đây viết cho cùng một clip livestream bán hàng tiếng Việt. Shop dùng bản giải thích để biết clip có gì và quyết định có đăng không, mà không xem lại video.

LỜI HOST (câu có dấu "»" là trong clip; chữ do máy nghe chép lại):
{lines}

BẢN 1:
{a}

BẢN 2:
{b}

Bản nào có ích hơn cho shop: đúng với lời host, cụ thể, nêu đủ ý quan trọng? Dài hơn không tự nó là tốt hơn. Nếu gần như ngang nhau thì chọn "hoa".
Trả về đúng một JSON: {{"chon": "1" hoặc "2" hoặc "hoa"}}"""
PAIRS = [("P3", "P7"), ("G3", "G7"), ("P3", "P3b"), ("K", "P7"), ("K", "P3")]


# ---- dữ liệu
def setup(side):
    hl.PHASE_RUNS, hl.PHASE_CFG = ROOT / "data/phase_runs/20261113_1802/runs", "ctx2"
    p7 = hl.phobert_probs("test") if side == "test" else {}
    cc.setup("test")
    p3 = hl.phobert_probs("test") if side == "test" else {}
    w, prods = hl.load_weights(), []
    units = hl.units_of(side)
    if side == "train":
        units = [u for u in units if (card.OUT / SEG / f"{u['unit']}.json").exists() and u["shop"] in ("cocoon", "sunhouse")][:2]
    top = lambda p, L: L[max(range(len(p)), key=p.__getitem__)]  # noqa: E731
    for u in units:
        ids = [f"{u['stream_id']}/{x['utt_id']}" for x in u["utts"]]
        g7 = [x["phase"] for x in u["utts"]]
        u["tag"] = {"G7": g7, "G3": [G3MAP[x] for x in g7]}
        if side == "test":
            miss = [i for i in ids if i not in p7 or i not in p3]
            if miss:
                sys.exit(f"thiếu dự đoán pha {len(miss)} câu {miss[:3]}")
            u["tag"]["P7"] = [top(p7[i], P7L) for i in ids]
            u["tag"]["P3"] = u["tag"]["P3b"] = [top(p3[i], hl.PHASES) for i in ids]
            pr = [p3[i] for i in ids]
        else:
            pr = hl.gold_probs(u["utts"])
        preds = json.loads((card.OUT / SEG / f"{u['unit']}.json").read_text(encoding="utf-8"))["products"]
        lab = segment.pred_labels(u, preds, 30)
        u["lab"], u["preds"] = lab, preds
        mp = segment.mapping(segment.gold_labels(u), lab)
        cm = hl.comments_of(u["stream_id"])
        for k in sorted({x for x in lab if x is not None}):
            segs = hl.runs_of(lab, k)
            prods.append({"u": u, "k": k, "key": f"{u['unit']}__m{k + 1:02d}", "name": preds[k]["name"], "pid": mp.get(k),
                          "segs": segs, "clips": hl.top_clips(u["utts"], pr, cm, segs, w, 99, 0.3)})
    return units, prods


def legend(arm):
    return "" if arm == "K" else (LEG7 if arm.endswith("7") else LEG3) + "\n\n"


def tag(u, arm, i):
    return "" if arm == "K" else f" ({u['tag'][arm][i]})"


def lines_of(u, a, b, arm, around=3):
    """Như cham_clip.clip_lines2, thêm nhãn pha sau mã câu."""
    lo, hi, t0, out = max(0, a - around), min(len(u["utts"]) - 1, b + around), u["utts"][a]["start"], []
    for i in range(lo, hi + 1):
        x = u["utts"][i]
        m = f"» +{x['start'] - t0:.0f}s " if a <= i <= b else "  "
        out.append(f"{m}{x['utt_id']}{tag(u, arm, i)} {u['text'].get(x['utt_id'], '')}")
    return legend(arm) + "\n".join(out)


# ---- gọi LLM, cache theo nội dung gửi
_la, _lock = {}, threading.Lock()


def client(model, think):
    k = (PROVIDER, model, think)
    with _lock:
        if k not in _la:
            la = llm_hl.llm_args(k[0], model, 8)
            la.thinking = think
            _la[k] = (la, providers.api_key(la))
    return _la[k]


def run(jobs, folder, model, think, parse, max_tokens=8192, workers=8):
    """jobs [(mã, messages)] → {mã: kết quả đọc được}."""
    d = OUT / folder
    d.mkdir(parents=True, exist_ok=True)
    res, todo, spent = {}, [], 0.0
    for cid, msg in jobs:
        h = hashlib.sha256((model + think + json.dumps(msg, ensure_ascii=False)).encode()).hexdigest()[:16]
        f = d / f"{cid}.json"
        if f.exists():
            o = json.loads(f.read_text(encoding="utf-8"))
            if o["hash"] == h and o["parsed"] is not None:
                res[cid] = o["parsed"]
                continue
        todo.append((cid, msg, h, f))
    t0 = time.time()

    def one(j):
        cid, msg, h, f = j
        for _ in range(3):
            la, key = client(model, think)
            try:
                data = providers.call(la, key, providers.make_body(la, msg, max_tokens=max_tokens))
                c = data["choices"][0]["message"].get("content") or ""
                p = parse(c, cid)
                cost = sum(v for v in ((data.get("usage") or {}).get("cost") or {}).values() if isinstance(v, (int, float))) / 1e9
                f.write_text(json.dumps({"hash": h, "model": model, "usage": data.get("usage"), "content": c, "parsed": p}, ensure_ascii=False, indent=1), encoding="utf-8")
                if p is not None:
                    return cid, p, cost, ""
                err = "không đọc được"
            except (Exception, SystemExit) as ex:  # noqa: BLE001
                err = f"{la.provider}: {str(ex)[:160]}"
        return cid, None, 0.0, err
    bad = collections.Counter()
    with cf.ThreadPoolExecutor(workers) as ex:
        for i, f in enumerate(cf.as_completed([ex.submit(one, j) for j in todo]), 1):
            cid, p, cost, err = f.result()
            spent += cost
            if p is None:
                bad[err] += 1
            else:
                res[cid] = p
    print(f"{folder}: {len(jobs)} lượt, gọi {len(todo)}, hỏng {sum(bad.values())}, {spent:.2f} USD, {time.time() - t0:.0f}s", *bad.most_common(3), flush=True)
    return res


def js(c, _=None):
    d = llm_hl.parse(c)
    return None if "raw" in d else d


def user(x):
    return [{"role": "user", "content": x}]


# ---- ba việc
def do_judge(prods, arms, limit=None):
    out = {}
    for arm in arms:
        jobs, meta = [], {}
        for p in prods:
            for r, (a, b) in enumerate(p["clips"][:limit], 1):
                cid = f"{p['key']}__{r}"
                meta[cid] = (p["u"], {"a": a, "b": b})
                jobs.append((cid, user(cc.JUDGE2.format(name=p["name"], lines=lines_of(p["u"], a, b, arm)))))
        got = run(jobs, f"judge_{arm}", GEMINI, "minimal", js)
        out[arm] = {c: cc.derive_j2(x, *meta[c]) for c, x in got.items()}
    return out


def shipped(p, sc):
    cl = [{"rank": r, "seg": next(i for i, s in enumerate(p["segs"]) if s[0] <= a <= s[1]), "ab": (a, b), "id": f"{p['key']}__{r}",
           "lv": cc.levels(sc[f"{p['key']}__{r}"]) if f"{p['key']}__{r}" in sc else {}} for r, (a, b) in enumerate(p["clips"], 1)]
    return hl.shop_clips(cl) if cl else []


def chosen(prods, scK):
    """Tối đa 2 clip mỗi món: đạt trước, tạm sau, cùng mức theo hạng công thức."""
    out = []
    for p in prods:
        got = sorted(shipped(p, scK), key=lambda c: ({"dat": 0, "tam": 1}.get(c["status"], 2), c["rank"]))[:2]
        out += [(c["id"], p, *c["ab"]) for c in got]
    return out


def giai_parse(c, _):
    d = js(c)
    if d is None or not isinstance(d.get("chi_tiet"), list):
        return None
    d["chi_tiet"] = [{"cau": str(x.get("cau") or ""), "y": str(x["y"])} for x in d["chi_tiet"] if isinstance(x, dict) and x.get("y")]
    return d


def do_giai(ch, arms):
    return {arm: run([(cid, user(GIAI.format(name=p["name"], lines=lines_of(p["u"], a, b, arm)))) for cid, p, a, b in ch],
                     f"giai_{arm}", GEMINI, "minimal", giai_parse) for arm in arms}


def text_of(r):
    return f"Lý do: {r.get('ly_do', '')}\n" + "\n".join(f"{i}. {x['y']}" for i, x in enumerate(r["chi_tiet"], 1))


def order_of(cid, arms):
    o = list(arms)
    random.Random("363" + cid).shuffle(o)
    return o


def do_cham(ch, gi, arms):
    jobs, sizes = [], {}
    for cid, p, a, b in ch:
        o = order_of(cid, arms)
        sizes[cid] = [len(gi[m][cid]["chi_tiet"]) for m in o]
        rep = "\n\n".join(f"BẢN {'ABCDEF'[i]}:\n" + ("\n".join(f"{n}. {x['y']}" for n, x in enumerate(gi[m][cid]["chi_tiet"], 1)) or "(không có mục nào)") for i, m in enumerate(o))
        jobs.append((cid, user(CHECK.format(lines=lines_of(p["u"], a, b, "K"), reports=rep))))

    def parse(c, cid):
        d = js(c)
        if d is None:
            return None
        L = [d.get("ABCDEF"[i]) or [] for i in range(len(sizes[cid]))]
        return L if all(isinstance(x, list) and len(x) == n for x, n in zip(L, sizes[cid])) else None
    got = run(jobs, "cham", SONNET, "default", parse, max_tokens=32768)
    return {cid: dict(zip(order_of(cid, arms), v)) for cid, v in got.items()}


def do_cap(ch, gi):
    out = {}
    for x, y in PAIRS:
        jobs = []
        for cid, p, a, b in ch:
            L = lines_of(p["u"], a, b, "K")
            for d, (m, n) in enumerate(((x, y), (y, x))):
                jobs.append((f"{cid}__{d}", user(PAIR.format(lines=L, a=text_of(gi[m][cid]), b=text_of(gi[n][cid])))))
        got = run(jobs, f"cap_{x}_{y}", SONNET, "default", lambda c, _: (js(c) or {}).get("chon") if (js(c) or {}).get("chon") in ("1", "2", "hoa") else None)
        # điểm của bên y: 1 thắng, 0,5 hoà, 0 thua
        out[(x, y)] = {cid: [0.5 if got[f"{cid}__{d}"] == "hoa" else float((got[f"{cid}__{d}"] == "2") == (d == 0)) for d in (0, 1)]
                       for cid, *_ in ch if all(f"{cid}__{d}" in got for d in (0, 1))}
    return out


# ---- tổng kết
def boot(units, f, n=2000):
    """Khoảng 95% khi lấy lại cả cửa sổ; f(danh sách cửa sổ) → số."""
    r = random.Random(363)
    v = sorted(x for x in (f(r.choices(units, k=len(units))) for _ in range(n)) if x is not None)
    return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]


def ratio(rows, a, b=None):
    """rows {cửa sổ: [dict]} → hàm tính tổng a / tổng b (b None: trung bình)."""
    def f(us):
        x = sum(r[a] for w in us for r in rows.get(w, []))
        y = sum((r[b] if b else 1) for w in us for r in rows.get(w, []))
        return x / y if y else None
    return f


def bang(units, prods):
    W = [u["unit"] for u in units]
    sc = do_judge(prods, ARMS)
    ch = chosen(prods, sc["K"])
    gi = do_giai(ch, ARMS)
    cm, cp = do_cham(ch, gi, ARMS), do_cap(ch, gi)
    ch = [x for x in ch if x[0] in cm]
    so = lambda v, n=2: f"{v:.{n}f}".replace(".", ",")  # noqa: E731
    pc = lambda v: f"{100 * v:.0f}%"  # noqa: E731
    rows = {m: collections.defaultdict(list) for m in ARMS}
    loai = {m: collections.Counter() for m in ARMS}
    for cid, p, a, b in ch:
        inside = {p["u"]["utts"][i]["utt_id"] for i in range(a, b + 1)}
        gold = any(p["u"]["tag"]["G7"][i] == "DEMO" for i in range(a, b + 1))
        for m in ARMS:
            v = cm[cid][m]
            good = [x for x in v if x.get("ok") is True and x.get("trung") is not True]
            loai[m].update(str(x.get("loai")) for x in good)
            thu = bool(sc[m][cid]["evidence"]["thu"])
            rows[m][p["u"]["unit"]].append({
                "dung": len(good), "n": len(v), "sai": sum(x.get("ok") is not True for x in v),
                "cau": len({x["cau"] for x in gi[m][cid]["chi_tiet"]} & inside), "tp": thu and gold, "thu": thu, "gold": gold})
    L = ["# Kết quả: nhãn 3 pha và 7 pha khi đưa vào LLM", "",
         f"{len(units)} cửa sổ test, {len(prods)} món Gemini tách, {len(prods) and sum(len(p['clips']) for p in prods)} clip ứng viên, {len(ch)} clip có giải thích. Cách đo: `highlight/so_pha.md`.", "",
         "## 1. Giải thích clip", "", "| Điều kiện | Ý đúng mỗi clip | Câu host được dẫn | Ý sai |", "|---|---|---|---|"]
    for m in ARMS:
        L.append(f"| {m} | {so(ratio(rows[m], 'dung')(W))} | {so(ratio(rows[m], 'cau')(W))} | {so(100 * ratio(rows[m], 'sai', 'n')(W), 1)}% ({sum(r['sai'] for w in W for r in rows[m][w])}/{sum(r['n'] for w in W for r in rows[m][w])}) |")
    L += ["", "| So sánh (sau trừ trước) | Ý đúng mỗi clip | Tương đối | Câu được dẫn | Ý sai (điểm %) |", "|---|---|---|---|---|"]
    for x, y in PAIRS:
        o = []
        for a, b, k in (("dung", None, 1), ("rel", None, 100), ("cau", None, 1), ("sai", "n", 100)):
            f = (lambda us, x=x, y=y: ratio(rows[y], "dung")(us) / ratio(rows[x], "dung")(us) - 1) if a == "rel" else \
                (lambda us, x=x, y=y, a=a, b=b: ratio(rows[y], a, b)(us) - ratio(rows[x], a, b)(us))
            lo, hi = boot(W, f)
            n = 2 if k == 1 else 1
            o.append(f"{f(W) * k:+.{n}f}{'%' if a == 'rel' else ''} [{lo * k:+.{n}f}; {hi * k:+.{n}f}]".replace(".", ","))
        L.append(f"| {x} → {y} | " + " | ".join(o) + " |")
    ks = ["thu", "cong_dung", "thong_tin", "gia", "chot", "hoi_dap", "khac"]
    L += ["", "Ý đúng theo loại:", "", "| Điều kiện | " + " | ".join(ks) + " |", "|---" * (len(ks) + 1) + "|"]
    L += [f"| {m} | " + " | ".join(str(loai[m][k]) for k in ks) + " |" for m in ARMS]
    L += ["", "## 2. Bên nào được chọn (Sonnet 5, không biết điều kiện, hai thứ tự)", "",
          "| Cặp | Điểm bên sau (50% = ngang) | Thắng / hoà / thua của bên sau | Chọn ngược khi đổi thứ tự |", "|---|---|---|---|"]
    win = {}
    uof = {cid: p["u"]["unit"] for cid, p, *_ in ch}
    for x, y in PAIRS:
        g = {c: v for c, v in cp[(x, y)].items() if c in uof}
        r = collections.defaultdict(list)
        for c, v in g.items():
            r[uof[c]].append({"s": sum(v) / 2})
        s = [sum(v) / 2 for v in g.values()]
        lo, hi = boot(W, ratio(r, "s"))
        win[(x, y)] = (sum(s) / len(s), lo, hi)
        L.append(f"| {x} và {y} | {pc(sum(s) / len(s))} [{pc(lo)}; {pc(hi)}] | {sum(z > .5 for z in s)} / {sum(z == .5 for z in s)} / {sum(z < .5 for z in s)} | {sum(abs(v[0] - v[1]) == 1 for v in g.values())}/{len(g)} |")
    L += ["", "## 3. Chấm clip: bắt được demo và kết quả cho shop", "",
          f"Trong {len(ch)} clip có {sum(r['gold'] for w in W for r in rows['K'][w])} clip chứa câu DEMO theo đáp án. Bảng dưới tính trên mọi clip ứng viên.", "",
          "| Điều kiện | Demo P / R / F1 | Món có clip trùng clip nhãn | Clip mỗi món nhãn | Đạt / Tạm / Không | Clip đổi mức so với P3 |", "|---|---|---|---|---|---|"]
    allc = [(f"{p['key']}__{r}", p, a, b) for p in prods for r, (a, b) in enumerate(p["clips"], 1)]
    st = {m: {c: hl.clip_status(cc.levels(sc[m][c])) for c, *_ in allc if c in sc[m]} for m in ARMS}
    for m in ARMS:
        tp = fp = fn = 0
        for c, p, a, b in allc:
            g, t = any(p["u"]["tag"]["G7"][i] == "DEMO" for i in range(a, b + 1)), bool(sc[m][c]["evidence"]["thu"])
            tp, fp, fn = tp + (g and t), fp + (t and not g), fn + (g and not t)
        P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        hit = nclip = ngold = 0
        by = {(p["u"]["unit"], p["pid"]): p for p in prods if p["pid"]}
        for u in units:
            for g, _ in hl.gold_products(u):
                ngold += 1
                p = by.get((u["unit"], g["product_id"]))
                got = shipped(p, sc[m]) if p else []
                nclip += len(got)
                iv = [[u["utts"][c["ab"][0]]["start"], u["utts"][c["ab"][1]]["end"]] for c in got]
                hit += any((tiou(v, h) or 0) >= 0.5 for v in iv for h in (g.get("highlight"), g.get("alt_highlight")) if h)
        n = collections.Counter(st[m].values())
        L.append(f"| {m} | {so(P)} / {so(R)} / {so(2 * P * R / max(P + R, 1e-9))} ({tp + fn} clip có demo) | {hit}/{ngold} = {pc(hit / ngold)} | {so(nclip / ngold)} | {n['dat']} / {n['tam']} / {n['khong']} | {sum(st[m][c] != st['P3'][c] for c in st[m])}/{len(st[m])} |")
    dm = [cid for cid, p, a, b in ch if any(p["u"]["tag"]["G7"][i] == "DEMO" for i in range(a, b + 1))]
    L += ["", f"Riêng {len(dm)} clip có demo (xem thêm sau khi có bảng, không đặt trước), điểm bên sau: "
          + "; ".join(f"{x} và {y} {pc(sum(sum(cp[(x, y)][c]) / 2 for c in dm) / len(dm))}" for x, y in PAIRS)]
    f = lambda us: ratio(rows["P7"], "dung")(us) / ratio(rows["P3"], "dung")(us) - 1  # noqa: E731
    lo, hi = boot(W, f)
    ds = 100 * (ratio(rows["P7"], "sai", "n")(W) - ratio(rows["P3"], "sai", "n")(W))
    w = win[("P3", "P7")]
    ok = [f(W) >= .10 and lo > 0, w[1] > .5, ds <= 2]
    L += ["", "## 4. Ba điều kiện đặt trước cho P7 so với P3", "",
          f"1. Ý đúng tăng ≥ 10%, khoảng không chứa 0: {100 * f(W):+.1f}% [{100 * lo:+.1f}; {100 * hi:+.1f}] → {'đạt' if ok[0] else 'không đạt'}",
          f"2. Được chọn nhiều hơn, cận dưới > 50%: {pc(w[0])} [{pc(w[1])}; {pc(w[2])}] → {'đạt' if ok[1] else 'không đạt'}",
          f"3. Ý sai không tăng quá 2 điểm: {ds:+.1f} → {'đạt' if ok[2] else 'không đạt'}", ""]
    (OUT / "ket_qua.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["thu", "judge", "giai", "cham", "cap", "dem", "bang"])
    ap.add_argument("--provider", default="kaggle", help="cấu hình trong llm/providers.py")
    global OUT, PROVIDER
    args = ap.parse_args()
    c, PROVIDER = args.cmd, args.provider
    if c == "thu":
        OUT = ROOT / "data" / "so_pha_thu"
        units, prods = setup("train")
        prods = prods[2:5] + prods[-3:]
        arms = ["K", "G3", "G7"]
        sc = do_judge(prods, arms, 3)
        ch = chosen([dict(p, clips=p["clips"][:3]) for p in prods], sc["K"])[:5]
        gi = do_giai(ch, arms)
        cm = do_cham(ch, gi, arms)
        cid, p, a, b = ch[0]
        print(lines_of(p["u"], a, b, "G7"))
        for m in arms:
            print("\n==", m, text_of(gi[m][cid]), "\n", cm.get(cid, {}).get(m), sc[m][cid]["evidence"])
        return
    units, prods = setup("test")
    if c == "dem":
        n = sum(len(p["clips"]) for p in prods)
        print(f"{len(units)} cửa sổ, {len(prods)} món đoán, {sum(p['pid'] is not None for p in prods)} ghép được, {n} clip ứng viên")
        for m in ("P3", "P7"):
            ok = [x == (y if m == "P7" else G3MAP[y]) for u in units for x, y in zip(u["tag"][m], u["tag"]["G7"])]
            print(m, f"đúng {sum(ok) / len(ok):.3f} trên {len(ok)} câu")
        for m, g in (("P7", "G7"), ("P3", "G3")):
            xy = [z for u in units for z in zip(u["tag"][m], u["tag"][g])]
            f1 = {k: 2 * sum(x == y == k for x, y in xy) / (sum(x == k for x, _ in xy) + sum(y == k for _, y in xy))
                  for k in dict.fromkeys(P7L if g == "G7" else G3MAP.values())}
            print(m, {k: round(v, 3) for k, v in f1.items()}, "macro", round(sum(f1.values()) / len(f1), 3))
        return
    if c == "bang":
        bang(units, prods)
    if c == "judge":
        do_judge(prods, ARMS)
    if c in ("giai", "cham", "cap"):
        ch = chosen(prods, do_judge(prods, ["K"])["K"])
        gi = do_giai(ch, ARMS)
        ch = [x for x in ch if all(x[0] in gi[m] for m in ARMS)]
        print(len(ch), "clip đủ 6 bản")
        if c == "cham":
            do_cham(ch, gi, ARMS)
        if c == "cap":
            do_cap(ch, gi)


if __name__ == "__main__":
    main()
