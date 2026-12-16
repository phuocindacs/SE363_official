"""
Thống kê mọi kết quả LLM đã lưu ở data/llm/<model>/: chấm lại từ câu trả lời gốc (không gọi API) so với nhãn hiện
tại, theo model, bản prompt, chế độ suy nghĩ, cách gọi (ép json, temperature, top_p) và từng lần chạy. Dùng trong
llm/thong_ke.ipynb; chạy thẳng thì in mọi bảng.

    python llm/thong_ke.py

Ba loại thư mục:
- thẻ món   v<prompt>[_think-x][cách gọi]            vd v3, v2_think-disabled          (card.py run)
- tách món  seg_<bản>[_think-x][cách gọi][_r<lần>]  vd seg_v1_think-disabled_json-on_t0, ..._r2   (segment.py run)
- cả chuỗi  <thư mục tách món>/cards_v<prompt>[_min..][_vote..][_card-think-x]                (segment.py cards)

Lưu ý: chấm trên nhãn hiện tại (data/processed). Nhãn brand kênh một hãng đổi 17/11 nên số brand cũ trong các file
eval_*.txt có thể khác. Tách món bỏ cửa sổ Con Cưng 0805 (ví dụ mẫu của seg_v2) ở mọi bản để so cùng tập.
"""

import collections
import json
import random
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "pipeline"))
import card  # noqa: E402
import segment  # noqa: E402

OUT = card.OUT
SKIP = "tt_concungofficial_20261027_0805"
MIN_RUN = 30
CALL = r"(?P<call>(?:_json-(?:on|off))?(?:_t[\d.]+)?(?:_p[\d.]+)?(?:_k\d+)?)"
THINK = r"(?:_think-(?P<think>enabled|disabled))?"
RE_CARD = re.compile(rf"^v(?P<prompt>\d+){THINK}{CALL}$")
V2 = r"(?P<v2>(?:_c[\d.]+)?(?:_noshot|_shot-[\w.]+)?(?:_n\d+)?(?:_carry\d+)?)"
RE_SEG = re.compile(rf"^seg_(?P<method>v1b|v1|v2c|v2){THINK}{CALL}{V2}(?:_r(?P<run>\d+))?$")
RE_E2E = re.compile(r"^cards_v(?P<prompt>\d+)(?:_min(?P<min>[\d.]+))?(?:_snap(?P<snap>[\d.]+))?(?:_vote(?P<vote>\d+))?"
                    r"(?:_fill(?P<fill>[\d.]+))?(?:_card-think-(?P<cthink>\w+))?(?:_card-(?P<cmodel>[\w.-]+))?$")


# ---------------------------------------------------------------- tiện ích

def call_label(call: str, model: str) -> str:
    """Hậu tố cách gọi → chữ dễ đọc, điền mặc định của model."""
    qwen = "qwen" in model
    json_on = "_json-on" in call or ("_json-off" not in call and not qwen)
    t = re.search(r"_t([\d.]+)", call)
    p = re.search(r"_p([\d.]+)", call)
    parts = ["ép json" if json_on else "không ép json", f"t{t.group(1) if t else ('0.6' if qwen else '0')}"]
    if p or qwen:
        parts.append(f"p{p.group(1) if p else '0.95'}")
    return ", ".join(parts)


def tokens(folder: Path) -> dict:
    c = collections.Counter()
    secs = []
    for f in folder.glob("tt_*.json"):
        try:
            r = json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        u = r.get("usage") or {}
        c["in"] += u.get("prompt_tokens", 0) or 0
        c["out"] += u.get("completion_tokens", 0) or 0
        c["files"] += 1
        if r.get("seconds"):
            secs.append(r["seconds"])
    c["sec_median"] = statistics.median(secs) if secs else None
    return dict(c)


def md(rows: list[dict], cols: list[str] | None = None) -> str:
    """Bảng markdown; số thực 2 chữ số, tỉ lệ (khoá có %) dạng phần trăm."""
    if not rows:
        return "(không có dòng nào)"
    cols = cols or list(rows[0])

    def cell(k, v):
        if v is None:
            return "–"
        if isinstance(v, float):
            return f"{v:.0%}" if "%" in k else f"{v:.2f}"
        if isinstance(v, int) and not isinstance(v, bool) and v >= 1000:
            return f"{v:,}"
        return str(v)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(cell(k, r.get(k)) for k in cols) + " |" for r in rows]
    return "\n".join(out)


def folders() -> list[tuple[str, str, Path]]:
    """(model, tên thư mục, đường dẫn) mọi thư mục kết quả cấp 1."""
    return [(m.name, d.name, d) for m in sorted(OUT.iterdir()) if m.is_dir()
            for d in sorted(m.iterdir()) if d.is_dir()]


# ---------------------------------------------------------------- thẻ món (card.py)

_ITEMS: dict[str, list[dict]] = {}


def items(side: str) -> list[dict]:
    if side not in _ITEMS:
        _ITEMS[side] = card.load_items(side)
    return _ITEMS[side]


def card_row(c: dict) -> dict:
    n = c["n"]
    return {"tên F1": c["name_f1_mean"], "brand %": c["brand_ok"] / n, "ngành %": c["cat_ok"] / n,
            "giá bán đúng": f"{c['sale_price_hit']}/{c['sale_price_gold']}",
            "bịa giá %": c["sale_price_invented"] / max(1, n - c["sale_price_gold"]),
            "giá gốc đúng": f"{c['list_price_hit']}/{c['list_price_gold']}",
            "claims F1": _f1(c["claim_tp"], c["claim_pred"], c["claim_gold"])}


def _f1(tp: int, n_pred: int, n_gold: int) -> float:
    p, r = (tp / n_pred if n_pred else 0), (tp / n_gold if n_gold else 0)
    return 2 * p * r / (p + r) if p + r else 0.0


def card_table() -> list[dict]:
    rows = []
    for model, name, d in folders():
        m = RE_CARD.match(name)
        if not m:
            continue
        for side in ("train", "test"):
            its = [it for it in items(side) if (d / f"{it['key']}.json").exists()]
            if not its:
                continue
            cards = {it["key"]: json.loads((d / f"{it['key']}.json").read_text(encoding="utf-8"))["card"]
                     for it in its}
            c, _ = card.score(its, cards)
            tk = tokens(d)
            rows.append({"model": model, "prompt": f"v{m['prompt']}", "suy nghĩ": m["think"] or "mặc định",
                         "cách gọi": call_label(m["call"], model), "phía": side, "món": c["n"],
                         **card_row(c), "giây/món (trung vị)": tk["sec_median"], "thư mục": f"{model}/{name}"})
    return rows


# ---------------------------------------------------------------- tách món (segment.py)

_UNITS: dict[str, list[dict]] = {}


def units(side: str) -> list[dict]:
    if side not in _UNITS:
        _UNITS[side] = [u for u in segment.load_units(side) if u["unit"] != SKIP]
    return _UNITS[side]


def load_folder(d: Path, us: list[dict]) -> dict[str, list[dict]]:
    out = {}
    for u in us:
        f = d / f"{u['unit']}.json"
        if f.exists():
            r = json.loads(f.read_text(encoding="utf-8"))
            if r.get("products") is not None:
                out[u["unit"]] = r["products"]
    return out


def seg_scores(us: list[dict], preds: dict) -> dict:
    """Biên ±15s/±30s (P, R, F1), khớp từng câu, số món; chỉ trên các cửa sổ có kết quả."""
    us = [u for u in us if u["unit"] in preds]
    gold = [segment.gold_starts(u) for u in us]
    pred = [segment.pred_starts(u, preds[u["unit"]], MIN_RUN) for u in us]
    a, b = segment.f1s(pred, gold, 15), segment.f1s(pred, gold, 30)
    ok = either = n_pred = n_gold = 0
    for u in us:
        g, p = segment.gold_labels(u), segment.pred_labels(u, preds[u["unit"]], MIN_RUN)
        mp = segment.mapping(g, p)
        either += sum(x is not None or y is not None for x, y in zip(g, p))
        ok += sum(x is not None and y is not None and mp.get(y) == x for x, y in zip(g, p))
        n_pred += len({y for y in p if y is not None})
        n_gold += len({x for x in g if x})
    return {"±15 P": a[0], "±15 R": a[1], "±15 F1": a[2], "±30 P": b[0], "±30 R": b[1], "±30 F1": b[2],
            "khớp câu %": ok / either if either else 0.0, "món đoán": n_pred, "món nhãn": n_gold}


def seg_runs() -> list[dict]:
    """Mỗi thư mục tách món (mỗi lần chạy) × phía."""
    rows = []
    for model, name, d in folders():
        m = RE_SEG.match(name)
        if not m:
            continue
        tk = tokens(d)
        for side in ("train", "test"):
            us = units(side)
            preds = load_folder(d, us)
            if not preds:
                continue
            rows.append({"model": model, "bản": m["method"] + (m["v2"] or ""), "suy nghĩ": m["think"] or "mặc định",
                         "cách gọi": call_label(m["call"], model), "lần": int(m["run"] or 0), "phía": side,
                         "cửa sổ": f"{len(preds)}/{len(us)}", "đủ": len(preds) == len(us),
                         **seg_scores(us, preds), "giây/cửa sổ (trung vị)": tk["sec_median"],
                         "config": (model, m["method"] + (m["v2"] or ""), m["think"] or "mặc định", m["call"]), "dir": d})
    return rows


def seg_configs(runs: list[dict]) -> list[dict]:
    """Gộp các lần chạy đủ cửa sổ của cùng cấu hình: trung bình (thấp nhất–cao nhất)."""
    groups = collections.defaultdict(list)
    for r in runs:
        if r["đủ"]:
            groups[(r["config"], r["phía"])].append(r)
    rows = []
    for (cfg, side), rs in sorted(groups.items(), key=lambda x: (x[0][1], x[0][0])):
        row = {"model": cfg[0], "bản": cfg[1], "suy nghĩ": cfg[2], "cách gọi": call_label(cfg[3], cfg[0]),
               "phía": side, "số lần": len(rs)}
        for k in ("±15 F1", "±30 F1", "khớp câu %"):
            vals = [r[k] for r in rs]
            row[k] = statistics.mean(vals)
            f = "{:.0%}" if "%" in k else "{:.2f}"
            row[k.replace("F1", "thấp–cao").replace(" %", " thấp–cao")] = (
                f"{f.format(min(vals))}–{f.format(max(vals))}" if len(vals) > 1 else "")
        rows.append(row)
    return rows


def seg_vote(runs: list[dict], config: tuple, side: str, n: int | None = None) -> dict | None:
    """Biểu quyết n lần chạy đầu (đủ cửa sổ) của một cấu hình."""
    rs = sorted([r for r in runs if r["config"] == config and r["phía"] == side and r["đủ"]], key=lambda r: r["lần"])
    rs = rs[:n] if n else rs
    if len(rs) < 2:
        return None
    us = units(side)
    loaded = [load_folder(r["dir"], us) for r in rs]
    preds = {}
    for u in us:
        labs = [segment.merge_short(segment.assign(p[u["unit"]], len(u["utts"])), u["utts"], MIN_RUN) for p in loaded]
        lab, ref = segment.vote_labels(labs, u["utts"], MIN_RUN)
        names = {k + 1: x["name"] for k, x in enumerate(loaded[ref][u["unit"]])}
        preds[u["unit"]] = segment.labels_to_products([None if x is None else x + 1 for x in lab], names)
    return {"model": config[0], "bản": config[1], "cách gọi": call_label(config[3], config[0]), "phía": side,
            "biểu quyết": len(rs), **seg_scores(us, preds)}


def seg_baselines(side: str) -> list[dict]:
    """Các mốc không dùng LLM, cùng cách chấm (như segment.py eval)."""
    import tien_ich
    us = units(side)
    gold = [segment.gold_starts(u) for u in us]
    rng = random.Random(363)
    sessions = [{"doc": u["doc"], "text": u["text"]} for u in us]
    pins = [tien_ich.pin_changes(u["shop_events"], *u["doc"]["window"]) for u in us]
    codes = [tien_ich.code_changes(s) for s in sessions]
    rows = []
    for name, pred in (("ngẫu nhiên, cùng số biên", [[rng.uniform(*u["doc"]["window"]) for _ in g]
                                                       for u, g in zip(us, gold)]),
                       ("đổi ghim giỏ", pins), ("host đọc mã món khác", codes),
                       ("đọc mã + đổi ghim", [sorted(set(a) | set(b)) for a, b in zip(codes, pins)])):
        a, b = segment.f1s(pred, gold, 15), segment.f1s(pred, gold, 30)
        rows.append({"mốc": name, "phía": side, "biên đoán": sum(map(len, pred)), "biên nhãn": sum(map(len, gold)),
                     "±15 F1": a[2], "±30 F1": b[2]})
    return rows


def seg_per_window(dir_a: Path, dir_b: Path, side: str = "test") -> list[dict]:
    """So hai thư mục tách món theo từng cửa sổ."""
    us = units(side)
    pa, pb = load_folder(dir_a, us), load_folder(dir_b, us)
    rows = []
    for u in us:
        if u["unit"] not in pa or u["unit"] not in pb:
            continue
        g = [segment.gold_starts(u)]
        row = {"cửa sổ": u["unit"][3:], "biên": len(g[0])}
        for tag, p in (("A", pa), ("B", pb)):
            x = [segment.pred_starts(u, p[u["unit"]], MIN_RUN)]
            row[f"{tag} ±15"], row[f"{tag} ±30"] = float(segment.f1s(x, g, 15)[2]), float(segment.f1s(x, g, 30)[2])
        rows.append(row)
    return rows


def chunk_latency() -> list[dict]:
    """seg_v2 (theo khúc 10 phút, cách chạy được khi live): thời gian từng khúc. Khúc phải xong trước khi khúc sau kết
    thúc (10 phút) thì mới không dồn việc; độ trễ ra kết quả của một khúc = thời gian gọi khúc đó. Chỉ có ở các lần chạy
    từ 17/11 (trước đó không ghi thời gian từng khúc)."""
    rows = []
    for model, name, d in folders():
        m = RE_SEG.match(name)
        if not m or m["method"] not in ("v2", "v2c"):
            continue
        for side in ("train", "test"):
            secs, fallback, bad, chunks = [], 0, 0, 0
            for u in units(side):
                f = d / f"{u['unit']}.json"
                if not f.exists():
                    continue
                for c in json.loads(f.read_text(encoding="utf-8")).get("calls", []):
                    chunks += 1
                    fallback += bool(c.get("fallback"))
                    bad += bool(c.get("parse_failed"))
                    if c.get("seconds") is not None:
                        secs.append(c["seconds"])
            if not chunks:
                continue
            q = sorted(secs)
            rows.append({"model": model, "bản": "v2" + (m["v2"] or ""), "suy nghĩ": m["think"] or "mặc định",
                         "cách gọi": call_label(m["call"], model), "phía": side, "khúc": chunks, "có giờ": len(secs),
                         "giây/khúc trung vị": statistics.median(q) if q else None,
                         "giây/khúc p90": q[int(0.9 * (len(q) - 1))] if q else None,
                         "giây/khúc lâu nhất": q[-1] if q else None,
                         "khúc > 10 phút": sum(x > 600 for x in q), "gọi lại không suy nghĩ": fallback,
                         "không đọc được json": bad})
    return rows


# ---------------------------------------------------------------- cả chuỗi (segment.py cards)

def e2e_table() -> list[dict]:
    rows = []
    for model, name, d in folders():
        m = RE_SEG.match(name)
        if not m:
            continue
        for sub in sorted(x for x in d.iterdir() if x.is_dir()):
            e = RE_E2E.match(sub.name)
            if not e:
                continue
            min_run = float(e["min"] or 0)
            for side in ("train", "test"):
                us = units(side)
                preds = load_folder(d, us)
                if e["vote"]:  # biểu quyết các lần chạy của cùng cấu hình
                    continue
                us = [u for u in us if u["unit"] in preds]
                if not us:
                    continue
                jobs, gold_items, pred_for_gold = segment.cards_plan(us, preds, min_run, float(e["snap"] or 0))
                if not any((sub / f"{j['key']}.json").exists() for j in jobs):
                    continue
                c, _, missed = segment.cards_score(sub, gold_items, pred_for_gold)
                rows.append({"model tách": model, "model thẻ": e["cmodel"] or model, "bản tách": m["method"] + (m["v2"] or ""),
                             "cách gọi tách": call_label(m["call"], model), "lần": int(m["run"] or 0),
                             "suy nghĩ thẻ": {"default": "mặc định (bật)"}.get(e["cthink"], e["cthink"]) or (m["think"] or "mặc định"), "prompt thẻ": f"v{e['prompt']}",
                             "phía": side, "món nhãn": c["n"], "không ghép được": missed,
                             "món đoán": len(jobs), **card_row(c), "thư mục": f"{model}/{name}/{sub.name}"})
    return rows


def token_table() -> list[dict]:
    rows = []
    for model, name, d in folders():
        for sub in [d, *sorted(x for x in d.iterdir() if x.is_dir())]:
            tk = tokens(sub)
            if tk.get("files"):
                rows.append({"model": model, "thư mục": str(sub.relative_to(OUT / model)), "file": tk["files"],
                             "token vào": tk["in"], "token ra": tk["out"]})
    return rows


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    runs = seg_runs()
    for title, rows in (("Thẻ món (tách món theo nhãn)", card_table()),
                        ("Tách món: mốc không dùng LLM", seg_baselines("train") + seg_baselines("test")),
                        ("Tách món: theo cấu hình (các lần chạy đủ cửa sổ)", seg_configs(runs)),
                        ("Cả chuỗi (tách món LLM + điền thẻ)", e2e_table()),
                        ("Token", token_table())):
        print(f"\n## {title}\n")
        print(md(rows, [k for k in (rows[0] if rows else {}) if k not in ("config", "dir")]))


if __name__ == "__main__":
    main()
