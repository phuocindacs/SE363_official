"""
Chấm thẻ món theo NGHĨA bằng LLM (mặc định Qwen của trường, miễn phí), bổ sung cho cách chấm trùng từ của
llm/card.py eval. Cách trùng từ khắt khe: "toner B3" so với "nước hoa hồng B3" bị F1 0,33 dù cùng món; claims viết
khác chữ cũng bị tính sai. Ở đây LLM chấm từng món:
- tên: đúng / gần đúng / sai (luật ở JUDGE_SYSTEM);
- claims: từng claim của máy có cùng ý với claim nào của người không (precision), từng claim của người có được máy
  nói tới không (recall).

    python llm/judge.py run --cards deepseek-flash/v3 --side test     # chấm thẻ DeepSeek (món theo nhãn)
    python llm/judge.py run --cards qwen3.8-27b/v3 --side test
    python llm/judge.py report --side test                             # bảng so mọi thư mục thẻ đã chấm
    python llm/judge.py agree                                          # độ khớp giữa các giám khảo (cùng thẻ)

Kết quả chấm lưu ở data/llm/<thư mục thẻ>/judge_<model chấm>/<món>.json (chạy lại chỉ chấm món mới hay đổi đầu vào).
Báo cáo ghi cả hai cách chấm. Lưu ý: người chấm là LLM (Qwen) nên có thể thiên vị thẻ của chính nó; đọc tay một
mẫu trước khi tin (17/11: viết sau khi Daniel thấy tên 0,65, claims 0,58 có vẻ thấp).
"""

import argparse
import collections
import concurrent.futures
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import card  # noqa: E402
import providers  # noqa: E402

JUDGE_VERSION = "j1"
JUDGE_SYSTEM = """\
Bạn chấm thẻ sản phẩm do máy trích từ lời host một buổi livestream bán hàng tiếng Việt, so với thẻ do người gán \
(người gán đã xem video, coi là đúng). Chữ do máy nghe chép lại nên tên hãng có thể bị méo. Trả lời bằng đúng một \
đối tượng json, không viết gì thêm.

Tên món (khoá "name"):
- "dung": cùng một sản phẩm và tên của máy đủ để nhận ra món đó. Khác cách viết, khác thứ tự, thêm hay bớt chi tiết \
phụ (size, màu, dung tích, số miếng, mã số, combo), tên hãng lệch chính tả nhỏ (Goby và Gooby) vẫn là "dung".
- "gan_dung": đúng loại hàng nhưng sai hay thiếu chi tiết quan trọng để phân biệt món: sai hãng, sai dòng sản phẩm, \
sai đối tượng dùng (cho bé và cho mẹ), hay hơi chung chung nhưng vẫn đúng loại.
- "sai": khác món, khác loại hàng, hay chung chung tới mức không biết là món gì ("sản phẩm gia dụng").
Tên của người gán có thể kèm ghi chú trong ngoặc (mã số, chữ máy nghe, comment): bỏ qua phần ghi chú đó.

Công dụng (claims): so theo ý, không theo chữ. Hai claim "cùng ý" nếu nói cùng một lợi ích (diễn đạt khác vẫn được; \
một claim rộng bao trùm claim hẹp hơn cũng được).
- "claims_pred": mỗi claim của MÁY theo đúng thứ tự, true nếu cùng ý với ít nhất một claim của người, không thì false.
- "claims_gold": mỗi claim của NGƯỜI theo đúng thứ tự, true nếu có ít nhất một claim của máy cùng ý, không thì false.
Danh sách rỗng thì trả [].

Dạng trả lời: {"name": "dung", "name_why": "lý do ngắn", "claims_pred": [true, false], "claims_gold": [true]}"""


# 22/11 (j2): giám khảo không phán một nhãn chung mà trả từng tiêu chí; code ghép ra đúng / gần đúng / sai theo luật
# cố định (name_rule), nên ai đọc cũng biết vì sao một tên bị tính sai, và đổi luật không phải chấm lại.
JUDGE_J2_SYSTEM = """\
Bạn chấm tên món trong thẻ sản phẩm do máy trích từ lời host livestream bán hàng tiếng Việt, so với thẻ do người gán \
(người gán đã xem video, coi là đúng). Chữ do máy nghe chép lại nên tên có thể bị méo. Tên của người gán có thể kèm \
ghi chú trong ngoặc (mã số, chữ máy nghe, comment): chỉ dùng để hiểu, không bắt máy phải ghi. Trả lời đúng một đối \
tượng json, không viết gì thêm. Chấm từng tiêu chí riêng:

- "type": loại hàng của máy (sữa bột, bỉm, serum, kem chống nắng, bình giữ nhiệt, sạc dự phòng…) có đúng loại của \
người không: "dung" hoặc "sai". Cách gọi khác cùng loại (toner và nước hoa hồng, tã và bỉm) là "dung".
- "brand": hãng hay thương hiệu trong tên (hoặc khoá hãng) của máy: "dung" (đúng hãng, lệch chính tả nhỏ như Goby và \
Gooby vẫn tính), "sai" (hãng khác hay tên hãng méo tới mức không nhận ra), "thieu" (người có hãng mà máy không ghi), \
"khong_ap_dung" (người không ghi hãng).
- "variant": chi tiết phân biệt món này với món khác cùng hãng cùng loại mà người có ghi (dòng sản phẩm, số, \
dê/bò, vitamin K/C, size hay dung tích khi đó là thứ phân biệt món): "dung", "sai" (máy ghi chi tiết khác), "thieu" \
(máy không ghi chi tiết đó), "khong_ap_dung" (tên người không có chi tiết phân biệt nào). Chi tiết phụ không dùng để \
phân biệt món (mô tả công dụng, "cho bé", combo, mã số) không tính.
- "same_product": nhìn tổng thể, tên của máy có chỉ đúng món người gán nói không: true hoặc false.
- "why": một câu ngắn.

Công dụng (claims): so theo ý, không theo chữ. Hai claim "cùng ý" nếu nói cùng một lợi ích (một claim rộng bao trùm \
claim hẹp hơn cũng được).
- "claims_pred": mỗi claim của MÁY theo đúng thứ tự, true nếu cùng ý với ít nhất một claim của người.
- "claims_gold": mỗi claim của NGƯỜI theo đúng thứ tự, true nếu có ít nhất một claim của máy cùng ý.

Dạng trả lời: {"type": "dung", "brand": "dung", "variant": "thieu", "same_product": true, "why": "…", \
"claims_pred": [true], "claims_gold": [true, false]}"""
ASPECTS = {"type": ("dung", "sai"), "brand": ("dung", "sai", "thieu", "khong_ap_dung"),
           "variant": ("dung", "sai", "thieu", "khong_ap_dung")}


def name_rule(v: dict) -> str:
    """Luật ghép tiêu chí thành nhãn tên (j2): đúng = cùng món, đúng loại, hãng và chi tiết phân biệt không sai/thiếu;
    gần đúng = đúng loại mà sai hay thiếu hãng/chi tiết; sai = sai loại hàng."""
    if v["type"] == "sai":
        return "sai"
    if v["same_product"] and v["brand"] in ("dung", "khong_ap_dung") and v["variant"] in ("dung", "khong_ap_dung"):
        return "dung"
    return "gan_dung"


def _fold(s: str) -> str:
    s = unicodedata.normalize("NFD", (s or "").lower().replace("đ", "d"))
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def parse_judge_j2(content: str, n_pred: int, n_gold: int) -> dict | None:
    m = re.search(r"\{.*\}", content or "", re.S)
    try:
        d = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None
    if not isinstance(d, dict):
        return None
    v = {}
    for k, allowed in ASPECTS.items():
        x = _fold(str(d.get(k) or "")).strip().replace(" ", "_")
        if x not in allowed:
            return None
        v[k] = x
    sp = d.get("same_product")
    v["same_product"] = sp if isinstance(sp, bool) else str(sp).strip().lower() in ("true", "1", "co", "có")
    def bools(x, n):
        x = [bool(t) if not isinstance(t, str) else t.strip().lower() in ("true", "co", "có", "1") for t in (x or [])]
        return (x + [False] * n)[:n]
    v.update(name=name_rule(v), name_why=str(d.get("why") or "")[:200],
             claims_pred=bools(d.get("claims_pred"), n_pred), claims_gold=bools(d.get("claims_gold"), n_gold))
    return v


# độ đo không dùng LLM (cố định, tái lập được): bỏ ghi chú trong ngoặc của tên người, bỏ dấu, so ký tự và con số
_NUM = re.compile(r"\d+(?:[.,]\d+)?\s*(?:ml|l|g|kg|w|mah|cm|mm|m|thang|tuoi|%)?\b")


def plain_name(s: str) -> str:
    return " ".join(_fold(re.sub(r"\([^)]*\)", " ", s or "")).split())


def name_char_sim(gold: str, pred: str) -> float:
    import difflib
    return difflib.SequenceMatcher(None, plain_name(gold), plain_name(pred)).ratio()


def name_numbers(s: str) -> set[str]:
    return {re.sub(r"\s+", "", x) for x in _NUM.findall(plain_name(s))}


def judge_message(gold: dict, pred: dict) -> str:
    def lst(xs):
        return "\n".join(f"  {i + 1}. {x}" for i, x in enumerate(xs)) or "  (không có)"
    note = (gold.get("note") or "").strip()[:300]
    return (f"NGƯỜI GÁN\n- tên: {gold.get('name') or ''}\n- hãng: {gold.get('brand') or ''}\n"
            + (f"- ghi chú của người gán: {note}\n" if note else "")
            + f"- claims ({len(gold.get('claims') or [])}):\n{lst(gold.get('claims') or [])}\n\n"
            f"MÁY\n- tên: {pred.get('name') or ''}\n- hãng: {pred.get('brand') or ''}\n"
            f"- claims ({len(pred.get('claims') or [])}):\n{lst(pred.get('claims') or [])}\n\nTrả lời bằng json.")


def parse_judge(content: str, n_pred: int, n_gold: int) -> dict | None:
    m = re.search(r"\{.*\}", content or "", re.S)
    try:
        d = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None
    if not isinstance(d, dict):
        return None
    name = unicodedata.normalize("NFD", str(d.get("name") or "").strip().lower().replace("đ", "d"))
    name = "".join(ch for ch in name if not unicodedata.combining(ch)).replace(" ", "_")
    name = {"dung": "dung", "gan_dung": "gan_dung", "sai": "sai"}.get(name)
    if name is None:
        return None

    def bools(x, n):  # ép đúng độ dài: thiếu thì false, thừa thì cắt
        x = [bool(v) if not isinstance(v, str) else v.strip().lower() in ("true", "co", "có", "1") for v in (x or [])]
        return (x + [False] * n)[:n]
    return {"name": name, "name_why": str(d.get("name_why") or "")[:200],
            "claims_pred": bools(d.get("claims_pred"), n_pred), "claims_gold": bools(d.get("claims_gold"), n_gold)}


def judge_args(provider: str, workers: int | None, model: str | None = None) -> argparse.Namespace:
    # Kaggle proxy (Claude…) không chắc nhận response_format: để prompt tự đòi json
    a = argparse.Namespace(provider=provider, model=model, thinking="disabled",
                           json="off" if providers.is_kaggle(provider) else "on", temperature=0.0,
                           top_p=None, top_k=None, base_url=None, key_file=None, workers=workers,
                           # Gemini 3 Flash trên proxy vẫn suy nghĩ ngầm, tính vào max_tokens: 2048 có lúc cắt cụt json
                           max_tokens=8192 if providers.is_kaggle(provider) else 2048)
    providers.resolve(a)
    return a


def cards_of(folder: Path, items: list[dict]) -> dict[str, dict]:
    out = {}
    for it in items:
        f = folder / f"{it['key']}.json"
        if f.exists():
            c = json.loads(f.read_text(encoding="utf-8"))["card"]
            out[it["key"]] = c if "raw" not in c else {"name": "", "brand": "", "claims": []}
    return out


def cmd_run(args) -> None:
    folder = card.OUT / args.cards
    items = card.load_items(args.side)
    cards = cards_of(folder, items)
    items = [it for it in items if it["key"] in cards]
    ja = judge_args(args.judge_provider, args.workers, args.judge_model)
    j2 =args.rubric == "j2"
    out = folder / (f"judge_{re.sub(r'[^a-zA-Z0-9.-]+', '-', ja.model)}" + ("__j2" if j2 else ""))
    out.mkdir(parents=True, exist_ok=True)
    version = args.rubric
    todo = []
    for it in items:
        pred, gold = cards[it["key"]], it["gold"]
        body = providers.make_body(ja, [{"role": "system", "content": JUDGE_J2_SYSTEM if j2 else JUDGE_SYSTEM},
                                        {"role": "user", "content": judge_message(gold, pred)}])
        digest = hashlib.sha256((version + json.dumps({k: v for k, v in body.items() if k != "max_tokens"},
                                                             sort_keys=True, ensure_ascii=False)).encode()).hexdigest()[:16]
        path = out / f"{it['key']}.json"
        if path.exists():
            old = json.loads(path.read_text(encoding="utf-8"))
            if old.get("input_hash") == digest and old.get("verdict"):  # câu trả lời hỏng thì chấm lại
                continue
        todo.append((it, pred, body, digest, path))
    print(f"{len(items)} món có thẻ ở {args.cards} ({args.side}), chấm {len(todo)} bằng {ja.model} "
          f"({out.relative_to(card.ROOT)})", flush=True)
    if not todo:
        return
    key = providers.api_key(ja)

    def one(job):
        it, pred, body, digest, path = job
        data = providers.call(ja, key, body)
        content = data["choices"][0]["message"].get("content", "")
        verdict = (parse_judge_j2 if j2 else parse_judge)(content, len(pred.get("claims") or []),
                                                          len(it["gold"].get("claims") or []))
        rec = {"key": it["key"], "judge": ja.model, "version": version, "input_hash": digest,
               "content": content, "verdict": verdict}
        path.write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        return verdict

    bad = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=ja.workers) as pool:
        futures = {pool.submit(one, j): j[0]["key"] for j in todo}
        for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            try:
                if fut.result() is None:
                    bad += 1
            except Exception as ex:  # noqa: BLE001
                print(f"  {futures[fut]} LỖI: {ex}", flush=True)
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}", flush=True)
    print(f"Xong; {bad} món không đọc được câu trả lời (chạy lại để thử lại)" if bad else "Xong")


def summarize(folder: Path, items: list[dict], judge_dir: str) -> dict | None:
    jd = folder / judge_dir
    cards = cards_of(folder, items)
    its = [it for it in items if it["key"] in cards]
    verdicts = {}
    for it in its:
        f = jd / f"{it['key']}.json"
        if f.exists():
            v = json.loads(f.read_text(encoding="utf-8")).get("verdict")
            if v:
                verdicts[it["key"]] = v
    if not verdicts:
        return None
    c = collections.Counter()
    for k, v in verdicts.items():
        c[v["name"]] += 1
        c["cp_tp"] += sum(v["claims_pred"])
        c["cp_n"] += len(v["claims_pred"])
        c["cg_tp"] += sum(v["claims_gold"])
        c["cg_n"] += len(v["claims_gold"])
    n = len(verdicts)
    p = c["cp_tp"] / c["cp_n"] if c["cp_n"] else 0
    r = c["cg_tp"] / c["cg_n"] if c["cg_n"] else 0
    tok, _ = card.score([it for it in its if it["key"] in verdicts], cards)
    tp, npred, ngold = tok["claim_tp"], tok["claim_pred"], tok["claim_gold"]
    tp_p, tp_r = (tp / npred if npred else 0), (tp / ngold if ngold else 0)
    return {"món chấm": f"{n}/{len(its)}", "tên đúng %": c["dung"] / n, "tên đúng + gần đúng %": (c["dung"] + c["gan_dung"]) / n,
            "tên sai": c["sai"], "tên F1 trùng từ": tok["name_f1_mean"],
            "claims P": p, "claims R": r, "claims F1 nghĩa": 2 * p * r / (p + r) if p + r else 0.0,
            "claims F1 trùng từ": 2 * tp_p * tp_r / (tp_p + tp_r) if tp_p + tp_r else 0.0,
            **aspect_cols(verdicts), **plain_cols([it for it in its if it["key"] in verdicts], cards)}


def aspect_cols(verdicts: dict) -> dict:
    """j2: tỉ lệ từng tiêu chí trên các món có áp dụng (hãng, chi tiết phân biệt người có ghi)."""
    vs = [v for v in verdicts.values() if "type" in v]
    if not vs:
        return {"loại đúng %": "", "hãng đúng %": "", "chi tiết đúng %": ""}
    out = {"loại đúng %": sum(v["type"] == "dung" for v in vs) / len(vs)}
    for k, col in (("brand", "hãng đúng %"), ("variant", "chi tiết đúng %")):
        app = [v for v in vs if v[k] != "khong_ap_dung"]
        out[col] = sum(v[k] == "dung" for v in app) / len(app) if app else ""
    return out


def plain_cols(its: list[dict], cards: dict) -> dict:
    """Không dùng LLM: độ giống ký tự của tên (bỏ dấu, bỏ ngoặc) và tỉ lệ con số/đơn vị của tên người mà máy có ghi."""
    sims = [name_char_sim(it["gold"].get("name") or "", cards[it["key"]].get("name") or "") for it in its]
    hit = tot = 0
    for it in its:
        g = name_numbers(it["gold"].get("name") or "")
        if g:
            tot += len(g)
            hit += len(g & name_numbers(cards[it["key"]].get("name") or ""))
    return {"tên giống ký tự": sum(sims) / len(sims) if sims else 0.0,
            "con số trong tên %": hit / tot if tot else ""}


def cmd_report(args) -> None:
    items = card.load_items(args.side)
    rows = []
    for model_dir in sorted(x for x in card.OUT.iterdir() if x.is_dir()):  # data/llm có cả file judge_*.txt
        for d in sorted(x for x in model_dir.iterdir() if x.is_dir() and re.match(r"^v\d", x.name)):
            for jd in sorted(x.name for x in d.iterdir() if x.is_dir() and x.name.startswith("judge_")):
                s = summarize(d, items, jd)
                if s:
                    rows.append({"thẻ": f"{model_dir.name}/{d.name}", "người chấm": jd[6:], **s})
    if not rows:
        sys.exit("Chưa có kết quả chấm: chạy `judge.py run` trước")
    cols = list(rows[0])
    lines = [f"== Thẻ món chấm theo nghĩa ({JUDGE_VERSION}), phía {args.side}; món theo nhãn (tách món đúng)", "",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(f"{v:.0%}" if isinstance(v, float) and "%" in k else
                                       (f"{v:.2f}" if isinstance(v, float) else str(v)) for k, v in r.items()) + " |")
    text = "\n".join(lines)
    print(text)
    (card.OUT / f"judge_{args.side}.txt").write_text(text + "\n", encoding="utf-8")
    if args.show:  # in các món tên không "đúng" để đọc tay
        for row in rows:
            d = card.OUT / row["thẻ"]
            cards = cards_of(d, items)
            print(f"\n--- {row['thẻ']}: tên không 'đúng'")
            for it in items:
                f = d / f"judge_{row['người chấm']}" / f"{it['key']}.json"
                if it["key"] in cards and f.exists():
                    v = json.loads(f.read_text(encoding="utf-8")).get("verdict") or {}
                    if v.get("name") in ("gan_dung", "sai"):
                        print(f"  {v['name']:<8} | {(it['gold'].get('name') or '')[:40]:<40} | "
                              f"{cards[it['key']].get('name', '')[:40]:<40} | {v.get('name_why', '')[:70]}")


def judge_verdicts(folder: Path, judge_dir: str, keys: set) -> dict:
    out = {}
    for f in (folder / judge_dir).glob("*.json"):
        if f.stem in keys:
            v = json.loads(f.read_text(encoding="utf-8")).get("verdict")
            if v:
                out[f.stem] = v
    return out


def cohen_kappa(pairs: list[tuple]) -> float:
    n = len(pairs)
    if not n:
        return 0.0
    po = sum(a == b for a, b in pairs) / n
    ca, cb = collections.Counter(a for a, _ in pairs), collections.Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in ca) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def cmd_agree(args) -> None:
    """Độ khớp giữa các giám khảo trên cùng thẻ: dùng để xem một giám khảo mới (vd Gemini) có tin được không."""
    keys = {it["key"] for it in card.load_items(args.side)}
    folders = [card.OUT / c for c in args.cards]
    suffix = "__j2" if args.rubric == "j2" else ""
    judges = args.judges or sorted(
        set.intersection(*[{d.name for d in f.iterdir() if d.is_dir() and d.name.startswith("judge_")
                            and (d.name.endswith("__j2") if suffix else not d.name.endswith("__j2"))} for f in folders]))
    short = {j: re.sub(r"^judge_|__j2$", "", j) for j in judges}
    V = {(c, j): judge_verdicts(card.OUT / c, j, keys) for c in args.cards for j in judges}
    lines = [f"== Judge agreement ({args.rubric}, side {args.side}), cards: {', '.join(args.cards)}", "",
             "Share of names judged correct (dung):", "",
             "| judge | " + " | ".join(args.cards) + " |", "|---|" + "---|" * len(args.cards)]
    for j in judges:
        cells = []
        for c in args.cards:
            v = V[(c, j)]
            cells.append(f"{sum(x['name'] == 'dung' for x in v.values()) / len(v):.0%} (n={len(v)})" if v else "-")
        lines.append(f"| {short[j]} | " + " | ".join(cells) + " |")
    cols = ["pair", "items", "name 3-way %", "kappa", "dung vs not %", "kappa 2-way"]
    if suffix:
        cols += ["type %", "brand %", "variant %"]
    cols += ["claims_pred %", "claims_gold %"]
    lines += ["", "Pairwise agreement, pooled over the card sets (same item judged by both):", "",
              "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for i in range(len(judges)):
        for k in range(i + 1, len(judges)):
            a, b = judges[i], judges[k]
            both = [(V[(c, a)][key], V[(c, b)][key]) for c in args.cards for key in V[(c, a)] if key in V[(c, b)]]
            if not both:
                continue
            names = [(x["name"], y["name"]) for x, y in both]
            bins = [(x == "dung", y == "dung") for x, y in names]
            row = [f"{short[a]} / {short[b]}", str(len(both)),
                   f"{sum(x == y for x, y in names) / len(names):.0%}", f"{cohen_kappa(names):.2f}",
                   f"{sum(x == y for x, y in bins) / len(bins):.0%}", f"{cohen_kappa(bins):.2f}"]
            if suffix:
                for asp in ASPECTS:
                    row.append(f"{sum(x.get(asp) == y.get(asp) for x, y in both) / len(both):.0%}")
            for fld in ("claims_pred", "claims_gold"):
                el = [(p, q) for x, y in both for p, q in zip(x.get(fld) or [], y.get(fld) or [])]
                row.append(f"{sum(p == q for p, q in el) / len(el):.0%}" if el else "-")
            lines.append("| " + " | ".join(row) + " |")
    text = "\n".join(lines)
    print(text)
    out = card.OUT / f"judge_agree_{args.rubric}_{args.side}.txt"
    out.write_text(text + "\n", encoding="utf-8")
    print(f"\nwritten {out.relative_to(card.ROOT)}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--cards", required=True, help="thư mục thẻ trong data/llm, vd deepseek-flash/v3")
    p.add_argument("--side", default="test", choices=["train", "test", "all"])
    p.add_argument("--judge-provider", default="uit-qwen", choices=list(providers.PROVIDERS))
    p.add_argument("--judge-model", default=None, help="mặc định theo --judge-provider (kaggle: claude-sonnet-5)")
    p.add_argument("--rubric", default="j1", choices=["j1", "j2"],
                   help="j1: giám khảo phán đúng/gần đúng/sai; j2: giám khảo chấm từng tiêu chí, code ghép theo luật")
    p.add_argument("--workers", type=int, default=None)
    p = sub.add_parser("report")
    p.add_argument("--side", default="test", choices=["train", "test", "all"])
    p.add_argument("--show", action="store_true", help="in các món tên bị chấm gần đúng / sai")
    p = sub.add_parser("agree", help="độ khớp giữa các giám khảo trên cùng thẻ")
    p.add_argument("--cards", nargs="+", default=["deepseek-flash/v3", "deepseek-flash/v3_gip", "deepseek-flash/v3_both"])
    p.add_argument("--judges", nargs="*", default=None,
                   help="tên thư mục judge_*; mặc định mọi giám khảo có ở mọi thư mục thẻ, theo --rubric")
    p.add_argument("--rubric", default="j2", choices=["j1", "j2"])
    p.add_argument("--side", default="test", choices=["train", "test", "all"])
    args = ap.parse_args()
    {"run": cmd_run, "report": cmd_report, "agree": cmd_agree}[args.cmd](args)


if __name__ == "__main__":
    main()
