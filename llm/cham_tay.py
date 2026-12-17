"""Người chấm tay tên món để kiểm giám khảo LLM (22/11; bản 2 ngày 24/11).

    python llm/cham_tay.py tao     # ~30 món test → data/labels/kiem/cham_ten_items.json (cho trang chấm)
                                   # và cham_ten_map.json (nguồn của từng tên, giữ trên máy, không đưa lên trang).
                                   # Đã có map thì giữ đúng các món cũ, cùng thứ tự; --new để rút lại từ đầu
    python llm/cham_tay.py trang   # sinh handoff/cham_ten_mon.html (mở bằng trình duyệt, chấm offline, nút Copy kết quả)
    python llm/cham_tay.py tinh data/labels/kiem/cham_ten_ratings_Tan.json [file người khác ...]
                                   # so người với giám khảo (Qwen, Claude, Gemini; j1, j2); 2 file trở lên thì so cả
                                   # người với người

Mỗi món: thẻ người gán (tên, hãng, ghi chú) và các cặp tên + hãng khác nhau do DeepSeek ghi từ 3 bộ chữ (PhoWhisper,
Gipformer, ghép), xáo thứ tự, giấu nguồn. Chọn món: tối đa 15 món Qwen j2 và Claude j2 chấm lệch nhau ở ít nhất một
bộ chữ, còn lại rút ngẫu nhiên (seed 363).

Bản 1 chỉ hiện tên máy ghi (giấu hãng máy ghi, trong khi giám khảo thấy cả hai) và bắt người chấm chọn ngay đúng /
gần đúng / sai: tên nào không có chữ hãng cũng thành gần đúng. Bản 2 hiện cả hãng, người chấm 4 tiêu chí như giám khảo
j2 (loại hàng, hãng, chi tiết phân biệt, cùng món), trang tự ghép nhãn bằng đúng luật `judge.name_rule`; thêm câu
"tên nào dùng tốt nhất" mỗi món để so 3 bộ chữ.
"""
import argparse
import collections
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import card  # noqa: E402
import judge  # noqa: E402

KIEM = card.ROOT / "data" / "labels" / "kiem"
SETS = {"pw": "deepseek-flash/v3", "gip": "deepseek-flash/v3_gip", "both": "deepseek-flash/v3_both"}
JUDGES = {"qwen_j1": "judge_qwen3.8-27b", "qwen_j2": "judge_qwen3.8-27b__j2",
          "claude_j1": "judge_anthropic-claude-sonnet-5-default", "claude_j2": "judge_anthropic-claude-sonnet-5-default__j2",
          "gemini_j2": "judge_google-gemini-3-flash-preview__j2"}
ASPECTS = ["type", "brand", "variant", "same_product"]
LABELS = ("dung", "gan_dung", "sai")


def verdicts(set_dir: str, judge_dir: str) -> dict[str, dict]:
    out = {}
    for f in (card.OUT / set_dir / judge_dir).glob("*.json"):
        v = json.loads(f.read_text(encoding="utf-8")).get("verdict")
        if v:
            out[f.stem] = v
    return out


def _key(name: str, brand: str) -> tuple[str, str]:
    return " ".join((name or "").lower().split()), judge._fold(brand or "").replace(" ", "")


def cmd_tao(args) -> None:
    items = {it["key"]: it for it in card.load_items("test")}
    cards = {s: judge.cards_of(card.OUT / d, list(items.values())) for s, d in SETS.items()}
    keys = sorted(k for k in items if all(k in cards[s] for s in SETS))
    q = {s: {k: v["name"] for k, v in verdicts(SETS[s], JUDGES["qwen_j2"]).items()} for s in SETS}
    c = {s: {k: v["name"] for k, v in verdicts(SETS[s], JUDGES["claude_j2"]).items()} for s in SETS}
    split = [k for k in keys if any(q[s].get(k) != c[s].get(k) for s in SETS)]
    rng = random.Random(args.seed)
    old = KIEM / "cham_ten_map.json"
    if old.exists() and not args.new:  # giữ đúng các món của bản trước để người đã chấm không phải làm quen món mới
        pick = [m["key"] for m in json.loads(old.read_text(encoding="utf-8")).values()]
        print(f"Reusing {len(pick)} items from {old.name} (use --new to draw again)")
    else:
        pick = rng.sample(split, min(args.n // 2, len(split)))
        rest = [k for k in keys if k not in pick]
        pick += rng.sample(rest, args.n - len(pick))
        rng.shuffle(pick)
    page, mapping = [], {}
    for n, k in enumerate(pick, 1):
        g = items[k]["gold"]
        opts = collections.defaultdict(list)  # cặp tên + hãng giống nhau (bỏ hoa thường, dấu, khoảng trắng) chấm một lần
        for s in SETS:
            nm, br = (cards[s][k].get("name") or "").strip(), (cards[s][k].get("brand") or "").strip()
            opts[_key(nm, br)].append((s, nm, br))
        opts = list(opts.values())
        rng.shuffle(opts)
        iid = f"m{n:02d}"
        page.append({"id": iid, "gold_name": g.get("name") or "", "gold_brand": g.get("brand") or "",
                     "note": (g.get("note") or "")[:200], "shop": items[k]["shop"],
                     "options": [{"id": f"{iid}_{chr(97 + i)}", "name": o[0][1], "brand": o[0][2]}
                                 for i, o in enumerate(opts)]})
        mapping[iid] = {"key": k, "split": k in split, "gold_brand": bool(g.get("brand")),
                        "options": {f"{iid}_{chr(97 + i)}": [s for s, _, _ in o] for i, o in enumerate(opts)}}
    KIEM.mkdir(parents=True, exist_ok=True)
    (KIEM / "cham_ten_items.json").write_text(json.dumps(page, ensure_ascii=False, indent=1), encoding="utf-8")
    (KIEM / "cham_ten_map.json").write_text(json.dumps(mapping, ensure_ascii=False, indent=1), encoding="utf-8")
    n_opts = sum(len(p["options"]) for p in page)
    print(f"{len(page)} items ({sum(m['split'] for m in mapping.values())} where judges disagree), "
          f"{n_opts} name + brand pairs to rate -> {KIEM / 'cham_ten_items.json'}")


TEMPLATE = HERE / "cham_ten_template.html"
PAGE = card.ROOT / "handoff" / "cham_ten_mon.html"


def cmd_trang(args) -> None:
    items = (KIEM / "cham_ten_items.json").read_text(encoding="utf-8")
    html = TEMPLATE.read_text(encoding="utf-8").replace("__ITEMS__", json.dumps(json.loads(items), ensure_ascii=False))
    PAGE.write_text(html, encoding="utf-8")
    print(f"{PAGE.relative_to(card.ROOT)}: {len(json.loads(items))} items")


def human_label(r: dict, has_gold_brand: bool) -> str | None:
    """Nhãn người: bản 2 ghép từ tiêu chí bằng judge.name_rule; bản 1 có sẵn nhãn."""
    if "type" not in r:
        return r.get("label") if r.get("label") in LABELS else None
    v = {k: r.get(k) for k in ASPECTS}
    if not has_gold_brand:
        v["brand"] = "khong_ap_dung"
    if v["type"] == "sai":
        return "sai"
    if v["type"] != "dung" or None in (v["brand"], v["variant"], v["same_product"]):
        return None
    return judge.name_rule(v)


def read_ratings(path: str) -> tuple[str, dict, dict]:
    """File chép từ nút Copy kết quả ({page, rater, ratings, best}) hoặc bản rất cũ {option_id: {...}}."""
    d = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if isinstance(d.get("ratings"), dict):
        if d.get("page") != "cham_ten_v2":
            print(f"  ! {path}: page {d.get('page')!r}; option ids of the old page may not match the current map")
        name = d.get("rater") or ""
        if not name or name.startswith("("):  # trang ghi "(chưa ghi tên)" khi người chấm bỏ trống ô tên
            name = Path(path).stem.replace("cham_ten_ratings_", "")
        return name, d["ratings"], d.get("best") or {}
    return Path(path).stem, d, {}


def human_table(mapping: dict, ratings: dict) -> dict:
    """(key, bộ chữ) -> {label, type, brand, variant, same_product} của người."""
    out = {}
    for iid, m in mapping.items():
        for oid, sets in m["options"].items():
            r = ratings.get(oid)
            if not r:
                continue
            lab = human_label(r, m.get("gold_brand", True))
            row = {"label": lab, **{k: r.get(k) for k in ASPECTS}}
            if "type" in r and not m.get("gold_brand", True):
                row["brand"] = "khong_ap_dung"
            for s in sets:
                out[(m["key"], s)] = row
    return out


def pct(a: int, b: int) -> str:
    return f"{a}/{b} = {a / b:.0%}" if b else "0/0"


def cmd_tinh(args) -> None:
    mapping = json.loads((KIEM / "cham_ten_map.json").read_text(encoding="utf-8"))
    files = [read_ratings(f) for f in args.ratings]
    tables = [(name, human_table(mapping, r), best) for name, r, best in files]
    if len(tables) > 1:  # người với người, trên từng tên đã chấm cả hai
        for i in range(len(tables)):
            for j in range(i + 1, len(tables)):
                (na, ta, ba), (nb, tb, bb) = tables[i], tables[j]
                print(f"== human vs human: {na} / {nb}")
                compare(ta, tb, "  ")
                both = [k for k in ba if k in bb]
                print(f"  best name pick agrees: {pct(sum(ba[k] == bb[k] for k in both), len(both))}")
    for name, table, best in tables:
        print(f"== rater {name}")
        score_one(mapping, table, best)


def compare(ta: dict, tb: dict, indent: str) -> None:
    """Khớp nhãn và từng tiêu chí giữa hai bảng (người hay giám khảo), trên các tên cả hai cùng có."""
    common = [k for k in ta if k in tb]
    labs = [k for k in common if ta[k].get("label") and tb[k].get("name", tb[k].get("label"))]
    lab_b = lambda k: tb[k].get("name", tb[k].get("label"))  # noqa: E731 (giám khảo lưu nhãn ở "name")
    print(f"{indent}label: {pct(sum(ta[k]['label'] == lab_b(k) for k in labs), len(labs))}", end="")
    for a in ASPECTS:
        ks = [k for k in common if ta[k].get(a) is not None and tb[k].get(a) is not None]
        if ks:
            print(f" · {a}: {pct(sum(ta[k][a] == tb[k][a] for k in ks), len(ks))}", end="")
    print()


def score_one(mapping: dict, human: dict, best: dict) -> None:
    rated = {k: v for k, v in human.items() if v["label"]}
    print(f"Human ratings: {len(rated)} (item, text set) pairs")
    for jn, jd in JUDGES.items():
        judged = {}
        for s in SETS:
            judged.update({(k, s): v for k, v in verdicts(SETS[s], jd).items()})
        if judged:
            print(f"  vs {jn:10s}", end=" ")
            compare(rated, judged, "")
    for s in SETS:
        labs = [v["label"] for (k, s2), v in rated.items() if s2 == s]
        if labs:
            print(f"  human, {s:4s}: correct {pct(labs.count('dung'), len(labs))}, "
                  f"near {labs.count('gan_dung')}, wrong {labs.count('sai')}")
    if best:  # tên được chọn tốt nhất thuộc bộ chữ nào (một tên có thể chung nhiều bộ chữ)
        wins, ties = collections.Counter(), 0
        for iid, pick in best.items():
            if pick == "ngang":
                ties += 1
                continue
            for s in mapping.get(iid, {}).get("options", {}).get(pick, []):
                wins[s] += 1
        print(f"  best name ({len(best)} items, {ties} ties): "
              + ", ".join(f"{s} {wins[s]}" for s in SETS) + " (a name shared by several text sets counts for each)")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("tao")
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--seed", type=int, default=363)
    p.add_argument("--new", action="store_true", help="rút món mới thay vì giữ món của map cũ")
    sub.add_parser("trang")
    p = sub.add_parser("tinh")
    p.add_argument("ratings", nargs="+", help="file kết quả (nút Copy kết quả / Tải file .json của trang)")
    args = ap.parse_args()
    {"tao": cmd_tao, "trang": cmd_trang, "tinh": cmd_tinh}[args.cmd](args)


if __name__ == "__main__":
    main()
