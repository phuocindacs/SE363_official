"""Highlight do LLM (24/11, nhánh ba-lop): viết lý do cho clip công thức, hoặc tự chọn clip + lý do; kiểm lý do bịa.

    python highlight/llm_hl.py run --mode explain|pick [--side test] [--tier nhan|qwen|gemini] [--provider kaggle] [--sample N]
    python highlight/llm_hl.py eval [--side test]         # Hit@0.5, alt, tIoU: công thức 3 nhóm, LLM chọn, mốc
    python highlight/llm_hl.py check [--side test]        # Qwen trường kiểm từng ý trong lý do có trong lời host không
    python highlight/llm_hl.py show [--side test] [--n 8] # in vài món: clip, lý do

Hai cách (Daniel chọn 24/11 chạy cả hai rồi so):
- explain (A): clip do công thức 3 nhóm chọn (chon_hl.py --groups 3, trọng số weights_g3.json); LLM chỉ viết lý do.
- pick (B): LLM đọc lời host của món (mã câu, giờ, nhóm pha PhoBERT làm gợi ý, comment) rồi tự chọn đoạn 30–90 giây và
  viết lý do. Code kiểm đoạn: phải nằm trong một đoạn của món, sửa độ dài về 30–90 giây; trả sai mã câu thì lùi về clip
  công thức (đếm số lần lùi).
Chỉ dùng câu của món đang xét: đúng thông tin có sau khi bán xong món, như khi chạy theo live.

Tầng món: `nhan` = đoạn món theo nhãn; `qwen` = món do Qwen tách (v2c khúc 300s + soát 240s, cấu hình online), ghép
một-một với món nhãn như segment.py. Pha: test dùng PhoBERT 3 nhóm (--phase-run), train dùng nhóm theo nhãn (để thử
prompt). Thẻ món (tên, giá) lấy từ thẻ Sonnet đã chạy (card.py / segment.py cards). Câu trả lời cache theo hash đầu
vào ở data/highlight/llm/<model>/<bản prompt>/<mode>_<tier>/. Khoá API ngoài repo (llm/providers.py).
"""
import argparse
import collections
import concurrent.futures as cf
import hashlib
import json
import random
import re
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import chon_hl as hl  # noqa: E402

card = hl.card
sys.path.insert(0, str(ROOT / "llm"))
import providers  # noqa: E402

OUT = ROOT / "data" / "highlight" / "llm"
PROMPT_VERSION = "h2"  # h1 → h2 (24/11, thử trên 6 món train): lý do hay nói "host thoa thử/cho xem" dù chỉ có lời; lý do có câu thừa về mở/kết
SEG_QWEN = "seg_v2c_think-disabled_json-on_t0_c300_split240"
# Tầng món do LLM tách: thư mục kết quả segment.py. 24/11: thêm Gemini 3 Flash (Kaggle proxy) khi Qwen trường hỏng,
# cùng cấu hình v2c khúc 300s + soát 240s, chọn trên train.
SEGS = {"qwen": f"qwen3.8-27b/{SEG_QWEN}", "gemini": "google-gemini-3-flash-preview/seg_v2c_t0_c300_split240"}
SEG_TIERS = tuple(SEGS)
CARDS = {"nhan": "anthropic-claude-sonnet-5-default/v3",
         **{t: f"{d}/cards_v3_min30_card-anthropic-claude-sonnet-5-default" for t, d in SEGS.items()}}
TIER_NAME = {"nhan": "món nhãn", "qwen": f"món Qwen ({SEGS['qwen']})", "gemini": f"món Gemini ({SEGS['gemini']})"}
GROUP_NAME = {"BAN": "giới thiệu/thử/công dụng", "GIA_CHOT": "giá/kêu chốt", "KHAC": "hỏi đáp/ngoài lề"}

RULES = """Clip highlight là đoạn 30–90 giây shop cắt ra đăng lại để bán món này. Đoạn tốt: host đang cầm/thử/dùng món \
trước camera, nói công dụng hay điểm khác biệt, nói giá hoặc ưu đãi; mở đầu và kết thúc gọn (không cắt giữa câu báo giá, \
không bắt đầu bằng câu tán gẫu).
Bạn chỉ có lời nói, không thấy hình: chỉ nói host thử, cầm, cho xem khi chính lời host nói ra (vd "em thoa thử nè", "các chị nhìn nè"). Lý do viết cho shop đọc, nói nội dung của đoạn (thử gì, công dụng gì, giá/ưu đãi gì, trả lời câu hỏi gì), không nhận xét chuyện mở đầu/kết thúc, độ dài hay cắt câu."""

EXPLAIN = """Bạn viết lý do chọn clip highlight cho shop livestream bán hàng tiếng Việt.
""" + RULES + """

Món: {name}
Dưới đây là lời host (chữ nhận dạng giọng nói, có thể sai chính tả) của món này, mỗi dòng: mã câu, giờ trong live, lời. \
Các dòng có dấu » là đoạn đã được chọn làm clip.

{lines}

Viết 1–2 câu (tối đa 40 từ) giải thích vì sao đoạn có dấu » đáng đăng: host làm gì, nói gì trong đoạn đó. Chỉ dựa vào \
lời trong các dòng có dấu »; không thêm giá, con số, tính năng không có trong các dòng đó. Nếu đoạn yếu (chỉ kêu chốt, \
không thử, không công dụng, không giá) thì nói thẳng là đoạn yếu.
Trả về đúng một JSON: {{"reason": "..."}}"""

PICK = """Bạn chọn clip highlight cho shop livestream bán hàng tiếng Việt.
""" + RULES + """

Món: {name}
Dưới đây là lời host (chữ nhận dạng giọng nói, có thể sai chính tả) của món này, mỗi dòng: mã câu, giờ trong live, \
nhóm câu do máy đoán (giới thiệu/thử/công dụng; giá/kêu chốt; hỏi đáp/ngoài lề, có thể sai), lời. Dòng "---" ngăn \
các lần host quay lại món.{comments}

{lines}

Chọn MỘT đoạn liên tiếp dài 30–90 giây (tính từ giờ câu đầu tới hết câu cuối), nằm trọn giữa hai dòng "---". Rồi viết \
1–2 câu (tối đa 40 từ) lý do, chỉ dựa vào lời trong đoạn đã chọn, không thêm số liệu không có trong đoạn.
Trả về đúng một JSON: {{"start_id": "mã câu đầu", "end_id": "mã câu cuối", "reason": "..."}}"""

CHECK = """Kiểm một lý do chọn clip có bịa không. Dưới đây là lời host trong clip (chữ nhận dạng giọng nói, có thể sai \
chính tả), rồi tới lý do.

LỜI TRONG CLIP:
{lines}

LÝ DO: {reason}

Tách lý do thành các ý (mỗi ý một nhận định: host làm gì, nói công dụng gì, giá bao nhiêu, ...). Với mỗi ý, xét lời \
trong clip có nói hoặc thể hiện rõ ý đó không (diễn đạt khác vẫn tính có; chữ sai chính tả mà đoán được vẫn tính có; \
nhận xét chung như "đoạn hấp dẫn" thì bỏ qua, không tính là ý).
Trả về đúng một JSON: {{"claims": [{{"y": "ý", "supported": true}}]}}"""


# ---------------------------------------------------------------- dữ liệu

def comments_text(sid: str) -> list[tuple[float, str]]:
    f = card.RAW / sid / "comments.jsonl"
    if not f.exists():
        return []
    rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    return sorted((r["t"], r.get("text") or "") for r in rows)


def phase_probs(side: str, run: str) -> dict | None:
    """Xác suất 3 nhóm PhoBERT (test/dev). Train không có dự đoán: dùng nhóm theo nhãn."""
    if side == "train":
        return None
    hl.PHASE_RUNS = ROOT / "data" / "phase_runs" / run / "runs"
    probs = hl.phobert_probs(side)
    if not probs:
        sys.exit(f"No {hl.PHASE_CFG}_s*/pred_{side}.jsonl under data/phase_runs/{run}/runs")
    return probs


def products(u: dict, tier: str, qwen: dict | None):
    """(món nhãn, các đoạn câu, khoá thẻ món) cho tầng món nhãn hay món LLM tách (qwen/gemini)."""
    if tier == "nhan":
        for prod, segs in hl.gold_products(u):
            yield prod, segs, f"{u['unit']}__{prod['product_id']}"
        return
    g = hl.segment.gold_labels(u)
    p = hl.segment.pred_labels(u, qwen[u["unit"]], 30)
    inv = {v: k for k, v in hl.segment.mapping(g, p).items()}
    for prod in u["doc"]["products"]:
        k = inv.get(prod["product_id"])
        yield prod, (hl.runs_of(p, k) if k is not None else None), (f"{u['unit']}__m{k + 1:02d}" if k is not None else None)


def load_qwen(units: list[dict], tier: str = "qwen") -> dict:
    out, qdir = {}, card.OUT / SEGS[tier]
    for u in units:
        f = qdir / f"{u['unit']}.json"
        rec = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        if rec.get("products") is None:
            sys.exit(f"Missing {tier} segmentation {f.relative_to(ROOT)}")
        out[u["unit"]] = rec["products"]
    return out


def line(u: dict, i: int, mark: str = "", group: str = "") -> str:
    x = u["utts"][i]
    g = f" ({GROUP_NAME.get(group, group)})" if group else ""
    return f"{mark}{x['utt_id']} [{card.mmss(x['start'])}–{card.mmss(x['end'])}]{g} {u['text'].get(x['utt_id'], '')}"


def lines_of(u: dict, segs, probs_u, a: int | None = None, b: int | None = None, groups: bool = False) -> str:
    out = []
    for k, (s, e) in enumerate(segs):
        if k:
            out.append("---")
        for i in range(s, e + 1):
            grp = hl.PHASES[max(range(len(probs_u[i])), key=probs_u[i].__getitem__)] if groups else ""
            mark = "» " if a is not None and a <= i <= b else ("  " if a is not None else "")
            out.append(line(u, i, mark, grp))
    return "\n".join(out)


def comments_in(cm: list[tuple[float, str]], u: dict, segs, n: int = 15) -> str:
    spans = [(u["utts"][s]["start"], u["utts"][e]["end"] + 10) for s, e in segs]
    got = [(t, x) for t, x in cm if x and any(a <= t <= b for a, b in spans)][:n]
    return ("\nComment của người xem trong lúc bán món (giờ, nội dung):\n"
            + "\n".join(f"[{card.mmss(t)}] {x}" for t, x in got)) if got else ""


def parse(content: str) -> dict:
    m = re.search(r"\{.*\}", content or "", re.S)
    try:
        d = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        d = None
    return d if isinstance(d, dict) else {"raw": (content or "")[:300]}


def fit_clip(u: dict, segs, a: int, b: int) -> tuple[int, int]:
    """Đưa đoạn [a, b] về trong một đoạn món và dài 30–90 giây (nới cuối rồi đầu; dài quá thì cắt cuối)."""
    utts = u["utts"]
    s, e = next(((s, e) for s, e in segs if s <= a <= e), min(segs, key=lambda r: abs(r[0] - a)))
    a, b = max(a, s), min(max(a, b), e)
    if utts[e]["end"] - utts[s]["start"] < hl.MIN_LEN:
        return s, e
    while utts[b]["end"] - utts[a]["start"] < hl.MIN_LEN:
        if b < e:
            b += 1
        elif a > s:
            a -= 1
        else:
            break
    while b > a and utts[b]["end"] - utts[a]["start"] > hl.MAX_LEN:
        b -= 1
    return a, b


# ---------------------------------------------------------------- dùng chung (pipeline/run_session.py gọi các hàm này)

def explain_prompt(u: dict, segs, probs_u, a: int, b: int, name: str) -> str:
    return EXPLAIN.format(name=name or "(chưa rõ tên)", lines=lines_of(u, segs, probs_u, a, b))


def pick_prompt(u: dict, segs, probs_u, name: str, cm: list[tuple[float, str]]) -> str:
    return PICK.format(name=name or "(chưa rõ tên)", lines=lines_of(u, segs, probs_u, groups=True),
                       comments=comments_in(cm, u, segs))


def apply_pick(u: dict, segs, ans: dict, formula: tuple[int, int]) -> tuple[int, int, bool]:
    """Đoạn LLM chọn → (a, b, có lùi về công thức không)."""
    idx = {x["utt_id"]: i for i, x in enumerate(u["utts"])}
    a, b = idx.get(str(ans.get("start_id", "")).strip()), idx.get(str(ans.get("end_id", "")).strip())
    if a is None or b is None or not any(s <= a <= e for s, e in segs):
        return formula[0], formula[1], True
    a, b = fit_clip(u, segs, min(a, b), max(a, b))
    return a, b, False


def llm_args(provider: str = "kaggle", model: str | None = None, workers: int | None = None) -> argparse.Namespace:
    la = argparse.Namespace(provider=provider, model=model, thinking="default", json="auto", temperature=None,
                            top_p=None, top_k=None, base_url=None, key_file=None, workers=workers, max_tokens=4096)
    providers.resolve(la)
    return la


# ---------------------------------------------------------------- chạy

def jobs_for(args, units, probs, qwen, cms):
    w = hl.load_weights()
    for u in units:
        utts = u["utts"]
        pr = hl.gold_probs(utts) if probs is None else [
            probs.get(f"{u['stream_id']}/{x['utt_id']}", [1 / 3] * 3) for x in utts]
        cm_times = hl.comments_of(u["stream_id"])
        for prod, segs, ckey in products(u, args.tier, qwen):
            if not segs:
                continue
            best = hl.pick(utts, pr, cm_times, segs, w)
            c = hl.load_card(card.OUT / CARDS[args.tier], ckey) if ckey else None
            name = (c or {}).get("name") or "(chưa rõ tên)"
            key = f"{u['unit']}__{prod['product_id']}"
            if args.mode == "explain":
                prompt = explain_prompt(u, segs, pr, best["a"], best["b"], name)
            else:
                prompt = pick_prompt(u, segs, pr, name, cms[u["stream_id"]])
            yield {"key": key, "u": u, "segs": segs, "formula": (best["a"], best["b"]), "prompt": prompt}


def folder_of(args) -> Path:
    model = re.sub(r"[^a-zA-Z0-9.-]+", "-", args.model)
    return OUT / model / PROMPT_VERSION / f"{args.mode}_{args.tier}"


def cmd_run(args) -> None:
    hl.use_groups("3")
    units = hl.units_of(args.side)
    probs = phase_probs(args.side, args.phase_run)
    qwen = load_qwen(units, args.tier) if args.tier in SEGS else None
    cms = {u["stream_id"]: comments_text(u["stream_id"]) for u in units}
    jobs = list(jobs_for(args, units, probs, qwen, cms))
    if args.sample:
        jobs = sorted(random.Random(args.seed).sample(jobs, min(args.sample, len(jobs))), key=lambda j: j["key"])
    folder = folder_of(args)
    folder.mkdir(parents=True, exist_ok=True)
    todo = []
    for j in jobs:
        body = providers.make_body(args, [{"role": "user", "content": j["prompt"]}], max_tokens=args.max_tokens)
        same = {k: v for k, v in body.items() if k != "max_tokens"}
        j["hash"] = hashlib.sha256(json.dumps(same, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
        j["body"], j["path"] = body, folder / f"{j['key']}.json"
        if not (j["path"].exists() and json.loads(j["path"].read_text(encoding="utf-8")).get("input_hash") == j["hash"]):
            todo.append(j)
    print(f"{len(jobs)} products ({args.side}, {args.mode}, tier {args.tier}), calling {len(todo)} -> "
          f"{folder.relative_to(ROOT)}", flush=True)
    if not todo:
        return
    key = providers.api_key(args)
    t0, done, usage = time.time(), 0, collections.Counter()

    def one(j):
        data = providers.call(args, key, j["body"])
        return j, data

    with cf.ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(one, j) for j in todo]
        for f in cf.as_completed(futs):
            try:
                j, data = f.result()
            except RuntimeError as e:
                print(f"  error: {e}", flush=True)
                continue
            # 24/11: proxy có lúc trả message rỗng (content None) làm cả lượt dừng; bỏ món đó, chạy lại sẽ gọi lại
            content = ((((data or {}).get("choices") or [{}])[0].get("message")) or {}).get("content")
            if not content:
                print(f"  empty answer for {j['key']}, skipped (rerun to retry)", flush=True)
                continue
            ans = parse(content)
            if not isinstance(ans, dict):  # vd model trả "null" hay một danh sách
                ans = {"raw": content}
            u, segs = j["u"], j["segs"]
            rec = {"input_hash": j["hash"], "key": j["key"], "mode": args.mode, "tier": args.tier,
                   "formula": [u["utts"][j["formula"][0]]["utt_id"], u["utts"][j["formula"][1]]["utt_id"]],
                   "answer": ans, "content": content, "usage": data.get("usage")}
            if args.mode == "pick":
                a, b, rec["fallback"] = apply_pick(u, segs, ans, j["formula"])
                rec["clip"] = [u["utts"][a]["utt_id"], u["utts"][b]["utt_id"]]
            else:
                rec["clip"] = rec["formula"]
            j["path"].write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            usage.update({k: v for k, v in (data.get("usage") or {}).items() if isinstance(v, int)})
            done += 1
            if done % 10 == 0 or done == len(todo):
                print(f"  [{done}/{len(todo)}] {time.time() - t0:.0f}s", flush=True)
    print(f"Done {done}/{len(todo)}; tokens in {usage['prompt_tokens']:,}, out {usage['completion_tokens']:,}")


# ---------------------------------------------------------------- chấm

def clip_of(u: dict, ids: list[str]) -> list[float]:
    idx = {x["utt_id"]: i for i, x in enumerate(u["utts"])}
    a, b = idx[ids[0]], idx[ids[1]]
    return [u["utts"][a]["start"], u["utts"][b]["end"]]


def cmd_eval(args) -> None:
    hl.use_groups("3")
    units = hl.units_of(args.side)
    model = re.sub(r"[^a-zA-Z0-9.-]+", "-", args.model)
    rng = random.Random(363)
    out = [f"== LLM highlight ({model}, prompt {PROMPT_VERSION}), side {args.side}; formula = 3 groups "
           f"(weights_g3.json); Hit@0.5 / or alt / mean tIoU", ""]
    for tier in ("nhan", *SEG_TIERS):
        if tier != "nhan" and not (OUT / model / PROMPT_VERSION / f"pick_{tier}").exists():
            continue
        qwen = load_qwen(units, tier) if tier in SEGS else None
        folders = {m: OUT / model / PROMPT_VERSION / f"{m}_{tier}" for m in ("explain", "pick")}
        stats = {m: collections.Counter() for m in ("công thức 3 nhóm", "LLM chọn", "60 giây đầu", "ngẫu nhiên")}
        ious = {m: [] for m in stats}
        fallback = n_pick = 0
        for u in units:
            for prod, segs, _ in products(u, tier, qwen):
                key = f"{u['unit']}__{prod['product_id']}"
                hlg, alt = prod.get("highlight"), prod.get("alt_highlight")
                fe, fp = folders["explain"] / f"{key}.json", folders["pick"] / f"{key}.json"
                clips = {}
                if segs:
                    if fe.exists():
                        clips["công thức 3 nhóm"] = clip_of(u, json.loads(fe.read_text(encoding="utf-8"))["formula"])
                    if fp.exists():
                        rec = json.loads(fp.read_text(encoding="utf-8"))
                        clips["LLM chọn"] = clip_of(u, rec["clip"])
                        clips.setdefault("công thức 3 nhóm", clip_of(u, rec["formula"]))
                        n_pick += 1
                        fallback += bool(rec.get("fallback"))
                    a, b = hl.first60(u["utts"], segs)
                    clips["60 giây đầu"] = [u["utts"][a]["start"], u["utts"][b]["end"]]
                    a, b = hl.random_clip(u["utts"], segs, rng)
                    clips["ngẫu nhiên"] = [u["utts"][a]["start"], u["utts"][b]["end"]]
                for m in stats:
                    c = stats[m]
                    c["n"] += 1
                    clip = clips.get(m)
                    i1 = (hl.tiou(clip, hlg) or 0.0) if clip else 0.0
                    i2 = max(i1, (hl.tiou(clip, alt) or 0.0) if (clip and alt) else 0.0)
                    ious[m].append(i1)
                    c["hit"] += i1 >= 0.5
                    c["any"] += i2 >= 0.5
                    c["none"] += clip is None
        out += [f"### tier {TIER_NAME[tier]}", "",
                "| cách | món | Hit@0.5 | Hit@0.5 hoặc alt | tIoU TB | không có clip |", "|---|---|---|---|---|---|"]
        for m, c in stats.items():
            n = c["n"] or 1
            out.append(f"| {m} | {c['n']} | {c['hit'] / n:.0%} | {c['any'] / n:.0%} | {statistics.mean(ious[m]):.2f} "
                       f"| {c['none']} |")
        out += ["", f"LLM chọn: {n_pick} answers, fell back to formula {fallback} times", ""]
    text = "\n".join(out)
    print(text)
    (HERE / f"eval_llm_{args.side}.md").write_text(text + "\n", encoding="utf-8")


def cmd_check(args) -> None:
    """Qwen trường kiểm từng ý của lý do so với lời trong clip."""
    hl.use_groups("3")
    units = {u["unit"]: u for u in hl.units_of(args.side)}
    model = re.sub(r"[^a-zA-Z0-9.-]+", "-", args.model)
    ja = argparse.Namespace(provider=args.judge_provider, model=args.judge_model, thinking="disabled",
                            json="off" if providers.is_kaggle(args.judge_provider) else "on",
                            temperature=0.0, top_p=None, top_k=None, base_url=None, key_file=None,
                            workers=args.workers, max_tokens=2048)
    providers.resolve(ja)
    key = providers.api_key(ja)
    report = []
    for mode in ("explain", "pick"):
        for tier in ("nhan", *SEG_TIERS):
            src = OUT / model / PROMPT_VERSION / f"{mode}_{tier}"
            dst = src / f"check_{re.sub(r'[^a-zA-Z0-9.-]+', '-', ja.model)}"
            if not src.exists():
                continue
            dst.mkdir(exist_ok=True)
            todo = []
            for f in sorted(src.glob("*.json")):
                rec = json.loads(f.read_text(encoding="utf-8"))
                reason = (rec.get("answer") or {}).get("reason")
                if not reason:
                    continue
                u = units.get(f.stem.rsplit("__", 1)[0])
                if u is None:  # món của phía khác (thư mục chung cho train và test)
                    continue
                idx = {x["utt_id"]: i for i, x in enumerate(u["utts"])}
                a, b = idx[rec["clip"][0]], idx[rec["clip"][1]]
                prompt = CHECK.format(lines="\n".join(line(u, i) for i in range(a, b + 1)), reason=reason)
                out = dst / f.name
                h = hashlib.sha256(prompt.encode()).hexdigest()[:16]
                if out.exists() and json.loads(out.read_text(encoding="utf-8")).get("input_hash") == h:
                    continue
                todo.append((prompt, out, h))

            def one(job):
                prompt, out, h = job
                body = providers.make_body(ja, [{"role": "user", "content": prompt}], max_tokens=2048)
                data = providers.call(ja, key, body)
                ans = parse(data["choices"][0]["message"]["content"])
                out.write_text(json.dumps({"input_hash": h, "answer": ans}, ensure_ascii=False, indent=1) + "\n",
                               encoding="utf-8")

            with cf.ThreadPoolExecutor(ja.workers) as ex:
                for f in cf.as_completed([ex.submit(one, j) for j in todo]):
                    try:
                        f.result()
                    except RuntimeError as e:
                        print(f"  error: {e}", flush=True)
            n = ok = claims = sup = 0
            for f in dst.glob("*.json"):
                cl = (json.loads(f.read_text(encoding="utf-8"))["answer"].get("claims")) or []
                cl = [c for c in cl if isinstance(c, dict)]
                n += 1
                ok += all(bool(c.get("supported")) for c in cl)
                claims += len(cl)
                sup += sum(bool(c.get("supported")) for c in cl)
            report.append(f"{mode:8s} {tier:6s} reasons {n:3d} | fully supported {ok / max(n, 1):.0%} | "
                          f"claims supported {sup}/{claims} = {sup / max(claims, 1):.0%}")
    text = f"== Reason check by {ja.model} (side {args.side})\n" + "\n".join(report)
    print(text)
    (HERE / f"check_llm_{args.side}.txt").write_text(text + "\n", encoding="utf-8")


def cmd_show(args) -> None:
    hl.use_groups("3")
    units = {u["unit"]: u for u in hl.units_of(args.side)}
    model = re.sub(r"[^a-zA-Z0-9.-]+", "-", args.model)
    for mode in ("explain", "pick"):
        src = OUT / model / PROMPT_VERSION / f"{mode}_{args.tier}"
        files = sorted(src.glob("*.json"))[:args.n] if src.exists() else []
        print(f"\n===== {mode} ({args.tier}): {len(files)} shown")
        for f in files:
            rec = json.loads(f.read_text(encoding="utf-8"))
            u = units.get(f.stem.rsplit("__", 1)[0])
            if u is None:
                continue
            c = clip_of(u, rec["clip"])
            print(f"- {f.stem}: clip {card.mmss(c[0])}–{card.mmss(c[1])}"
                  + (" (fallback)" if rec.get("fallback") else "") + f"\n    {(rec.get('answer') or {}).get('reason')}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "eval", "check", "show"):
        p = sub.add_parser(name)
        p.add_argument("--side", default="test", choices=["train", "test"])
        p.add_argument("--tier", default="nhan", choices=["nhan", *SEG_TIERS])
        p.add_argument("--phase-run", default="", help="data/phase_runs/<lần> có g3ctx2_s*/pred_<side>.jsonl")
        if name == "run":
            p.add_argument("--mode", required=True, choices=["explain", "pick"])
            p.add_argument("--sample", type=int, default=0)
            p.add_argument("--seed", type=int, default=363)
        if name == "check":
            p.add_argument("--judge-provider", default="uit-qwen", choices=list(providers.PROVIDERS))
            # 24/11: máy chủ Qwen trường trả "!!!!" và lỗi 500 → dự phòng qwen/qwen3-next-80b-a3b-instruct qua Kaggle proxy
            p.add_argument("--judge-model", default=None, help="mặc định theo --judge-provider")
        if name == "show":
            p.add_argument("--n", type=int, default=8)
        providers.add_args(p, call=name in ("run", "check"), max_tokens=4096)
        p.set_defaults(provider="kaggle")
    args = ap.parse_args()
    if args.cmd == "run":
        if args.side != "train" and not args.phase_run:
            sys.exit("--phase-run is required for dev/test (PhoBERT 3-group predictions)")
        providers.resolve(args)
    else:
        args.model = args.model or providers.PROVIDERS[args.provider]["model"]
        if args.cmd == "check":
            args.workers = args.workers or 8
    {"run": cmd_run, "eval": cmd_eval, "check": cmd_check, "show": cmd_show}[args.cmd](args)


if __name__ == "__main__":
    main()
