"""
Chạy cả chuỗi LiveClip-VN cho MỘT phiên đã quay, không cần nhãn (offline, cấu hình chốt 18/11):

    câu (sentences.json) → pha từng câu (3 nhóm) → tách món (Gemini 3 Flash, theo khúc 300 giây) → thẻ món (DeepSeek)
    → chọn highlight 30–90 giây + lý do → mỗi món một dòng cho shop

    python pipeline/run_session.py tt_prettyskin.vietnam_20261027_0922                  # cả phiên
    python pipeline/run_session.py tt_cocoon.vietnam_20261025_0636 --start 180 --end 2580  # một đoạn (giây)
    python pipeline/run_session.py <phiên> --card-provider uit-qwen                       # thẻ bằng Qwen (miễn phí, chậm)
    python pipeline/run_session.py <phiên> --seg-provider uit-qwen                        # tách món bằng Qwen trường
    python pipeline/run_session.py <phiên> --dry                                          # chỉ in kế hoạch, không gọi API

Đầu vào: thư mục phiên trong data/.cache/gdrive_LiveClip_raw/<phiên>/ (sentences.json, shop_events.jsonl,
comments.jsonl), như các script khác. Ra: data/pipeline/<phiên>__<từ>-<đến>/ gồm tach_mon.json, the/<món>.json,
bang.csv (mở bằng Excel), bang.md, ket_qua.json. Chạy lại thì dùng lại kết quả đã có (tách món, thẻ), chỉ gọi phần
thiếu hay đã đổi đầu vào.

Pha từng câu: 3 nhóm BAN / GIA_CHOT / KHAC (Daniel chốt 24/11; `--groups 7` để chạy 7 pha như trước), PhoBERT +
LightGBM (Daniel chốt 25/11, model/stack.py; `--no-stack` để dùng PhoBERT thuần). PhoBERT chỉ có dự đoán sẵn cho các
câu trong cửa sổ nhãn (5 model bỏ shop chạy trên Kaggle; máy này không có trọng số và torch); LightGBM chạy sau bước
tách món vì dùng vị trí câu trong món. Câu nào không có dự đoán PhoBERT thì dùng Naive Bayes (đặc trưng ở
pipeline/tien_ich.py) học từ nhãn phía train, bỏ chính phiên đang chạy (macro-F1 3 nhóm test: PhoBERT + LightGBM
0,815, PhoBERT 0,78, NB 0,72). Bảng ghi rõ tỉ lệ câu dùng mỗi nguồn.

Tốn tiền: chỉ phần thẻ món khi --card-provider deepseek (mỗi món một lời gọi, bật suy nghĩ; một phiên 2 giờ ~30–60
món, ước vài US cent tới ~0,2 USD). Tách món (24/11, Daniel chốt) bằng Gemini 3 Flash: lúc thử nghiệm gọi qua proxy
Kaggle (`--seg-provider kaggle`), chạy lâu dài thì gọi API Google (~0,2 USD/giờ live). Qwen trường (`--seg-provider uit-qwen`) miễn phí nhưng cần mạng UIT hoặc VPN.
"""

import argparse
import collections
import csv
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for sub in ("llm", "highlight", "model", "pipeline"):
    sys.path.insert(0, str(ROOT / sub))
import card  # noqa: E402
import chon_hl  # noqa: E402
import tien_ich  # noqa: E402
import product_result  # noqa: E402
import providers  # noqa: E402
import segment  # noqa: E402
from tien_ich import pin_changes_g as pin_changes  # noqa: E402
import stack  # noqa: E402  (model/stack.py)

OUT = ROOT / "data" / "pipeline"
G3_RUN = "20261124_0252"  # lần train PhoBERT 3 nhóm trên Kaggle (data/phase_runs/), mặc định khi --groups 3
# 25/11 (Daniel chốt): pha = PhoBERT + LightGBM. Xác suất PhoBERT từ 5 model bỏ shop (câu train: model chưa thấy shop đó;
# dev, test: trung bình 5 model), LightGBM model/stack_g3.* (model/stack.py). --no-stack để dùng PhoBERT G3_RUN như trước
STACK_RUN = "20261125_0105"
PHASES = chon_hl.PHASES
MANIFEST = ROOT / "data" / "manifest.csv"


# ---------------------------------------------------------------- đầu vào

def shop_of(sid: str) -> str:
    with MANIFEST.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["stream_id"] == sid:
                return r["shop_group"]
    return ""


def load_session(sid: str, start: float | None, end: float | None) -> dict:
    d = card.RAW / sid
    f = card.sentences_path(sid)  # --text gip: sentences_gip.json (cùng câu, chữ Gipformer)
    if not f.exists():
        sys.exit(f"Thiếu {f.relative_to(ROOT)} (kéo cache từ Drive như model/phase.py prepare)")
    data = card.read_sentences(sid)
    sents = sorted(data["utterances"] if isinstance(data, dict) else data, key=lambda u: u["start"])
    w0 = start if start is not None else sents[0]["start"]
    w1 = end if end is not None else sents[-1]["end"]
    if card.TEXT:  # bộ chữ khác thường chỉ chạy quanh cửa sổ nhãn: câu chưa có chữ thì dừng, không lặng lẽ bỏ
        miss = [u["utt_id"] for u in sents if u.get("text") is None and w0 <= (u["start"] + u["end"]) / 2 <= w1]
        if miss:
            sys.exit(f"{f.name} thiếu chữ {len(miss)} câu trong {card.mmss(w0)}–{card.mmss(w1)}: chạy "
                     f"asr/gipformer_vad.py run --sessions {sid} --all, hay đặt --start/--end trong khoảng đã chạy")
    utts = [{"utt_id": u["utt_id"], "start": u["start"], "end": u["end"]} for u in sents
            if u.get("text") and w0 <= (u["start"] + u["end"]) / 2 <= w1]
    text = {u["utt_id"]: (u.get("text") or "").strip() for u in sents}
    pins = pin_changes(d)
    before = [p for p in pins if p[0] < w0]
    pins = before[-1:] + [p for p in pins if w0 <= p[0] <= w1]
    return {"unit": f"{sid}__{int(w0)}-{int(w1)}", "stream_id": sid, "shop": shop_of(sid), "side": "chạy",
            "utts": utts, "text": text, "pins": [(max(t, w0), g) for t, g in pins],
            "doc": {"window": [w0, w1], "products": []}}


# ---------------------------------------------------------------- pha từng câu

class NaiveBayes:
    """Multinomial NB (đặc trưng tien_ich.features), trả xác suất 7 pha (softmax của log-likelihood)."""

    def __init__(self, exclude_stream: str, alpha: float = 0.3):
        self.alpha = alpha
        self.counts = {k: collections.Counter() for k in PHASES}
        for u in segment.load_units("train"):
            if u["stream_id"] == exclude_stream:
                continue
            us = u["utts"]
            for i, x in enumerate(us):
                if x.get("phase") in self.counts:
                    self.counts[x["phase"]].update(self.feats(u["text"], us, i))
        self.vocab = len({f for c in self.counts.values() for f in c})
        self.sums = {k: sum(c.values()) for k, c in self.counts.items()}

    @staticmethod
    def feats(text: dict, us: list[dict], i: int) -> list[str]:
        get = lambda j: text.get(us[j]["utt_id"], "") if 0 <= j < len(us) else ""  # noqa: E731
        return tien_ich.features(get(i), get(i - 1), get(i + 1))

    def probs(self, text: dict, us: list[dict], i: int) -> list[float]:
        fs = self.feats(text, us, i)
        ll = [sum(math.log((self.counts[k][f] + self.alpha) / (self.sums[k] + self.alpha * self.vocab)) for f in fs)
              for k in PHASES]
        # NB rất tự tin (xác suất gần 0/1); chia log-likelihood cho số đặc trưng để xác suất mềm hơn cho phần chấm
        # clip highlight (dùng số giây x xác suất); nhãn đoán (argmax) không đổi
        ll = [x / max(1, len(fs)) for x in ll]
        m = max(ll)
        e = [math.exp(x - m) for x in ll]
        return [x / sum(e) for x in e]


def phase_probs(u: dict, mode: str, pb: dict | None = None) -> tuple[list[list[float]], dict, list[int]]:
    """Xác suất pha từng câu: PhoBERT nếu câu có dự đoán sẵn (pb, mặc định lần chạy PhoBERT trong chon_hl), không thì
    Naive Bayes. Trả thêm chỉ số các câu dùng PhoBERT (để LightGBM chỉnh lại sau bước tách món)."""
    if pb is None:
        pb = {}
        if mode in ("auto", "phobert"):
            for side in ("test", "dev"):
                pb.update(chon_hl.phobert_probs(side))
    out, used, idx = [], collections.Counter(), []
    nb = None
    for i, x in enumerate(u["utts"]):
        key = f"{u['stream_id']}/{x['utt_id']}"
        if key in pb and mode != "nb":
            out.append(pb[key])
            used["PhoBERT"] += 1
            idx.append(i)
        else:
            if nb is None:
                nb = NaiveBayes(u["stream_id"])
            pr = nb.probs(u["text"], u["utts"], i)
            if chon_hl.GROUP_MAP:  # NB học 7 pha: cộng xác suất theo nhóm
                pr = [sum(v for k, v in zip(PHASES, pr) if chon_hl.GROUP_MAP[k] == g) for g in chon_hl.PHASES]
            out.append(pr)
            used["Naive Bayes"] += 1
    return out, dict(used), idx


def phobert_missing(u: dict, pb: dict, out: Path, enabled: bool) -> dict:
    """25/11: câu chưa có xác suất PhoBERT sẵn (ngoài cửa sổ nhãn, hay phiên mới) thì chạy 5 model bỏ shop ngay trên
    máy (phase.py predict, CPU được), trung bình xác suất. Cache ở out/phobert.jsonl. Không có trọng số hay torch thì
    để trống (các câu đó dùng Naive Bayes như trước)."""
    runs = sorted(d for d in (ROOT / "data" / "phase_runs" / STACK_RUN / "runs").glob("g3oof_f*") if (d / "model").exists())
    want = {f"{u['stream_id']}/{x['utt_id']}" for x in u["utts"]} - set(pb)
    if not want or not enabled:
        return {}
    cache_f = out / "phobert.jsonl"
    cache = {}
    if cache_f.exists():
        for line in cache_f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("models") == len(runs):
                cache[r["id"]] = r["probs"]
    todo = want - set(cache)
    if todo and not runs:
        print(f"  PhoBERT: {len(todo)} câu chưa có dự đoán, không thấy trọng số ở data/phase_runs/{STACK_RUN}/runs/"
              f"g3oof_f*/model (kaggle_run.py pull --models) → Naive Bayes", flush=True)
        return {k: v for k, v in cache.items() if k in want}
    if todo:
        try:
            import torch  # noqa: F401
        except ImportError:
            print(f"  PhoBERT: {len(todo)} câu chưa có dự đoán, .venv chưa có torch → Naive Bayes", flush=True)
            return {k: v for k, v in cache.items() if k in want}
        w0, w1 = u["doc"]["window"]
        t0 = time.time()
        ids, probs, labels = stack.phase.predict_probs(
            stack.phase.predict_args(runs, [u["stream_id"]], text=card.TEXT, start=w0, end=w1), keep=todo)
        if labels and labels != list(chon_hl.PHASES):
            sys.exit(f"PhoBERT labels {labels} differ from {chon_hl.PHASES}")
        with cache_f.open("a", encoding="utf-8") as f:
            for i, pr in zip(ids, probs):
                cache[i] = pr
                f.write(json.dumps({"id": i, "models": len(runs), "probs": [round(v, 5) for v in pr]}) + "\n")
        print(f"  PhoBERT trên máy: {len(ids)} câu × {len(runs)} model, {time.time() - t0:.0f}s", flush=True)
    return {k: v for k, v in cache.items() if k in want}


def stack_probs(u: dict, rec: dict, probs: list, used: dict, idx: list[int], pb: dict) -> tuple[list, dict]:
    """PhoBERT + LightGBM (25/11): chỉnh xác suất PhoBERT của các câu idx bằng model/stack_g3.*, dùng câu lân cận,
    chữ, comment, ghim và vị trí trong món theo kết quả tách món của chính lần chạy này (rec['labels'])."""
    rs = [{"id": f"{u['stream_id']}/{u['utts'][i]['utt_id']}", "utt_id": u["utts"][i]["utt_id"],
           "start": u["utts"][i]["start"], "end": u["utts"][i]["end"],
           "text": stack.phase.clean_text(u["text"].get(u["utts"][i]["utt_id"], ""))} for i in idx]
    sp = stack.predict_unit(stack.load_model(), rs, pb, u["stream_id"], stack.seg_info(u["utts"], rec["labels"]))
    probs = list(probs)
    for i, r in zip(idx, rs):
        probs[i] = sp[r["id"]]
    return probs, {("PhoBERT + LightGBM" if k == "PhoBERT" else k): v for k, v in used.items()}


# ---------------------------------------------------------------- gọi model

VIEWER_COLS = product_result.VIEWER_COLS
VIEWER_NOTE = product_result.VIEWER_NOTE


def seg_args(a) -> argparse.Namespace:
    kaggle = bool(providers.PROVIDERS[a.seg_provider].get("env_file"))  # proxy Kaggle: để mặc định như segment.py run
    s = argparse.Namespace(provider=a.seg_provider, model=a.seg_model, thinking="default" if kaggle else "disabled",
                           json="auto" if kaggle else "on", temperature=0.0,
                           top_p=None, top_k=None, base_url=None, key_file=None, workers=None, max_tokens=32768,
                           chunk_seconds=a.chunk_seconds, run=0, method="v2c",
                           split_seconds=a.split_seconds)
    providers.resolve(s)
    return s


def card_args(a) -> argparse.Namespace:
    c = argparse.Namespace(provider=a.card_provider, model=a.card_model, thinking="default", json="auto", temperature=None,
                           top_p=None, top_k=None, base_url=None, key_file=None, workers=None,
                           max_tokens=a.card_max_tokens)
    providers.resolve(c)
    return c


def run_segment(u: dict, a, out: Path) -> dict:
    sa = seg_args(a)
    shot_unit = next((x for x in segment.load_units("train") if x["unit"] == segment.SHOT), None)
    shot = segment.shot_messages(shot_unit, segment.SHOT_N, "v2c")
    tag = hashlib.sha256(json.dumps([segment.SYSTEM_V2C, shot, a.chunk_seconds, sa.model, u["doc"]["window"],
                                     segment.SPLIT_NOTE, a.split_seconds],
                                    ensure_ascii=False).encode()).hexdigest()[:16]
    f = out / "tach_mon.json"
    if f.exists():
        rec = json.loads(f.read_text(encoding="utf-8"))
        if rec.get("input_hash") == tag:
            print(f"  tách món: dùng lại {f.relative_to(ROOT)}", flush=True)
            return rec
    n_chunks = len(segment.chunks_of(u, a.chunk_seconds))
    print(f"  tách món: {len(u['utts'])} câu, {n_chunks} khúc {a.chunk_seconds:g}s bằng {sa.model} …", flush=True)
    key = providers.api_key(sa)
    rec = segment.run_unit_chunked(u, sa, key, shot)
    if a.split_seconds:  # lượt soát đoạn một món dài (21/11), chạy sau cả cửa sổ
        n0 = len(rec["products"])
        rec = {**segment.resplit_unit(u, rec, sa, key), "chunk_calls": rec["calls"]}
        print(f"  soát tách: {len(rec['calls'])} đoạn > {a.split_seconds:g}s, món {n0} → {len(rec['products'])}",
              flush=True)
    rec["input_hash"] = tag
    f.write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return rec


def run_cards(u: dict, products: list[dict], lab: list, a, out: Path) -> dict[int, dict]:
    ca = card_args(a)
    folder = out / "the"
    folder.mkdir(parents=True, exist_ok=True)
    jobs = []
    for k in sorted({x for x in lab if x is not None}):
        lines = [f"[{card.mmss(u['utts'][i]['start'])}] {u['text'].get(u['utts'][i]['utt_id'], '')}"
                 for i, x in enumerate(lab) if x == k]
        item = {"key": f"m{k + 1:02d}", "stream_id": u["stream_id"], "unit": u["unit"], "side": "chạy",
                "shop": u["shop"], "lines": lines}
        body = card.body_for(item, ca)
        digest = hashlib.sha256(json.dumps({x: v for x, v in body.items() if x != "max_tokens"}, sort_keys=True,
                                           ensure_ascii=False).encode()).hexdigest()[:16]
        jobs.append((k, item, body, digest, folder / f"{item['key']}.json"))
    todo = [j for j in jobs if not (j[4].exists() and json.loads(j[4].read_text(encoding="utf-8")).get("input_hash")
                                     == j[3])]
    print(f"  thẻ món: {len(jobs)} món, gọi {len(todo)} bằng {ca.model}", flush=True)
    if todo:
        key = providers.api_key(ca)
        import concurrent.futures

        def one(job):
            k, item, body, digest, path = job
            data = providers.call(ca, key, body)
            msg = data["choices"][0]["message"]
            rec = {"key": item["key"], "model": ca.model, "input_hash": digest, "usage": data.get("usage", {}),
                   "content": msg.get("content", ""), "card": card.parse_card(msg.get("content", ""))}
            path.write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

        with concurrent.futures.ThreadPoolExecutor(max_workers=ca.workers) as pool:
            for fut in concurrent.futures.as_completed([pool.submit(one, j) for j in todo]):
                try:
                    fut.result()
                except Exception as ex:  # noqa: BLE001 - món lỗi thì thẻ trống, chạy lại để bù
                    print(f"    LỖI thẻ: {ex}", flush=True)
    cards = {}
    for k, item, body, digest, path in jobs:
        if path.exists():
            c = json.loads(path.read_text(encoding="utf-8"))["card"]
            starts = [u["utts"][i]["start"] for i, x in enumerate(lab) if x == k]
            # 8/12: same code-only checks as J3 (price quote in host words, source sentence per claim)
            cards[k] = product_result.check_card(c, item["lines"], starts) if "raw" not in c else {}
    return cards


# ---------------------------------------------------------------- chính

def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stream_id")
    ap.add_argument("--start", type=float, default=None, help="giây bắt đầu (mặc định đầu phiên)")
    ap.add_argument("--end", type=float, default=None, help="giây kết thúc (mặc định cuối phiên)")
    ap.add_argument("--chunk-seconds", type=float, default=300, help="độ dài khúc tách món (chốt 18/11: 300)")
    ap.add_argument("--split-seconds", type=float, default=240,
                    help="lượt soát đoạn một món dài hơn chừng này giây (v2c, chốt 21/11: 240), 0 = không")
    ap.add_argument("--seg-provider", default="kaggle", choices=list(providers.PROVIDERS),
                    help="tách món: kaggle/kaggle2 = proxy Kaggle (mặc định, 24/11), uit-qwen = Qwen trường")
    ap.add_argument("--seg-model", default=None,
                    help="model tách món; mặc định google/gemini-3-flash-preview với proxy Kaggle, model của provider "
                         "với provider khác")
    # 27/11: thẻ món mặc định Gemini 3 Flash prompt v4 (chọn trên 40 món train; test tên đúng 83–86% so với DeepSeek v3
    # 56–62%, Sonnet v3 42–56%, llm/README.md). --card-provider deepseek / --card-model … để dùng model khác.
    ap.add_argument("--card-provider", default="kaggle", choices=list(providers.PROVIDERS))
    ap.add_argument("--card-model", default=None,
                    help="model thẻ món; mặc định google/gemini-3-flash-preview với proxy Kaggle")
    ap.add_argument("--card-prompt", default="v7", choices=list(card.PROMPTS), help="bản prompt thẻ món")
    # 18/11: món gộp dài (prettyskin m01, ~40 phút lời host) làm DeepSeek suy nghĩ hết 16.384 token
    ap.add_argument("--card-max-tokens", type=int, default=32768, help="trần token trả lời của thẻ, gồm suy nghĩ")
    ap.add_argument("--phase", default="auto", choices=["auto", "phobert", "nb"],
                    help="auto: PhoBERT (+ LightGBM khi 3 nhóm) nếu câu có dự đoán sẵn, không thì Naive Bayes")
    ap.add_argument("--no-predict", action="store_true",
                    help="không chạy PhoBERT trên máy cho câu chưa có dự đoán sẵn (các câu đó dùng Naive Bayes)")
    ap.add_argument("--no-stack", action="store_true",
                    help="3 nhóm: chỉ PhoBERT train cả train (lần G3_RUN), không qua LightGBM (như trước 25/11)")
    ap.add_argument("--dry", action="store_true", help="chỉ in kế hoạch, không gọi API")
    card.add_text_arg(ap)
    ap.add_argument("--phase-run", default="", help="lần chạy PhoBERT có dự đoán sẵn (data/phase_runs/<lần>); "
                    "--text gip thì nên trỏ vào lần train trên chữ Gipformer")
    # 24/11 (nhánh ba-lop): pha 3 nhóm, highlight do LLM, không weak_hl
    # 24/11 Daniel chốt pha 3 nhóm cho hệ thống (macro-F1 0,78 so với 7 pha 0,61, highlight ngang nhau)
    ap.add_argument("--groups", default="3", choices=["3", "7"],
                    help="3 (mặc định) = PhoBERT 3 nhóm BAN / GIA_CHOT / KHAC, trọng số weights_g3.json, bỏ weak_hl; "
                         "7 = 7 pha như trước 24/11")
    ap.add_argument("--hl", default="formula", choices=["formula", "explain", "pick"],
                    help="formula: công thức + lý do theo luật; explain: công thức chọn, LLM viết lý do; "
                         "pick: LLM tự chọn clip và viết lý do (highlight/llm_hl.py)")
    ap.add_argument("--hl-provider", default="kaggle", choices=list(providers.PROVIDERS))
    # 27/11 (Daniel): đưa shop mọi clip LLM cho đạt hoặc tạm, gom theo đoạn bán món, shop tự chọn (highlight/README.md)
    ap.add_argument("--clips", default="judged", choices=["judged", "best"],
                    help="judged (mặc định): mọi clip không chồng nhau của món, LLM chấm theo thang điểm, đưa clip "
                         "đạt + tạm (cham_clip.py, prompt clip_j2); best: chỉ 1 clip điểm công thức cao nhất, không gọi LLM")
    ap.add_argument("--clip-provider", default="kaggle", choices=list(providers.PROVIDERS),
                    help="proxy gọi LLM chấm clip (Gemini 3 Flash)")
    ap.add_argument("--post", default="mp4", choices=["mp4", "flags", "off"],
                    help="hậu kỳ clip đưa shop (highlight/hau_ky.py): mp4 = đo, gắn cờ, sửa tiếng và xuất "
                         "<thư mục phiên>/clips/<mã>.mp4; flags = chỉ đo và gắn cờ; off = bỏ")
    ap.add_argument("--clip-name", default="seg", choices=["seg", "card"],
                    help="tên món đưa LLM chấm clip: seg = tên ngắn của bước tách món (mặc định 27/11), card = tên thẻ")
    ap.add_argument("--clip-thinking", default="minimal", choices=["default", "minimal", "low"],
                    help="mức suy nghĩ của LLM chấm clip; minimal (mặc định 27/11) rẻ hơn ~4,5 lần, khớp người chấm ngang")
    ap.add_argument("--clip-prompt", default="clip_j2", choices=["clip_j2", "clip_j4", "clip_j4x2", "clip_n2"],
                    help="clip_j4 (24/12): thêm nhãn \"có cảnh thử món\", chỉ trừ điểm câu lạc đề khi model pha cũng thấy "
                         "lạc đề. clip_j4x2 (24/12): cắt như cũ, chấm mỗi clip hai lượt. clip_n2 (24/12): thêm cắt clip ở chỗ "
                         "trọn ý. Cả ba cần --groups 3")
    a = ap.parse_args()
    if a.clip_prompt != "clip_j2" and a.groups != "3":
        ap.error(f"--clip-prompt {a.clip_prompt} cần --groups 3")
    if not a.seg_model and providers.is_kaggle(a.seg_provider):
        a.seg_model = "google/gemini-3-flash-preview"
    if not a.card_model and providers.is_kaggle(a.card_provider):
        a.card_model = "google/gemini-3-flash-preview"
    card.PROMPT_VERSION, card.SYSTEM = a.card_prompt, card.PROMPTS[a.card_prompt]
    card.TEXT = a.text
    g3 = a.groups == "3"
    if g3:
        chon_hl.use_groups("3")
        a.phase_run = a.phase_run or G3_RUN
    if a.phase_run:
        chon_hl.PHASE_RUNS = ROOT / "data" / "phase_runs" / a.phase_run / "runs"
    began = time.time()
    u = load_session(a.stream_id, a.start, a.end)
    w0, w1 = u["doc"]["window"]
    out = OUT / (u["unit"] + card.text_tag() + ("_g3" if g3 else "")
                 + (f"_hl-{a.hl}" if a.hl != "formula" else "")
                 + (f"_seg-{a.seg_model.split('/')[-1]}" if a.seg_model else ""))
    out.mkdir(parents=True, exist_ok=True)
    n_chunks = len(segment.chunks_of(u, a.chunk_seconds))
    print(f"{a.stream_id} {card.mmss(w0)}–{card.mmss(w1)} ({(w1 - w0) / 60:.0f} phút), {len(u['utts'])} câu, "
          f"shop {u['shop'] or '?'}, {n_chunks} khúc → {out.relative_to(ROOT)}", flush=True)
    if a.dry:
        return

    use_stack = g3 and a.phase == "auto" and not a.no_stack
    pb = stack.read_probs(ROOT / "data" / "phase_runs" / STACK_RUN) if use_stack else None
    if use_stack:
        pb.update(phobert_missing(u, pb, out, not a.no_predict))
    probs, used, pb_idx = phase_probs(u, a.phase, pb)
    rec = run_segment(u, a, out)
    if use_stack and pb_idx:  # LightGBM cần vị trí trong món nên chạy sau bước tách món
        probs, used = stack_probs(u, rec, probs, used, pb_idx, pb)
    print(f"  pha: {used}", flush=True)
    products = rec["products"]
    lab = segment.pred_labels(u, products, 30)  # gộp đoạn món < 30 giây (luật 4.1)
    cards = run_cards(u, products, lab, a, out)

    w = chon_hl.load_weights()
    cmts = chon_hl.comments_of(a.stream_id)
    # 24/11 (Daniel): số người xem chỉ để tham khảo, không dùng chọn clip (đo trên nhãn: không có tín hiệu, xem
    # highlight/README.md); phân vị tính trên cả phiên nên chỉ có sau khi live kết thúc (trễ vài phút là chấp nhận được)
    vseries = chon_hl.viewers_of(a.stream_id)
    vpct = chon_hl.session_pct(vseries) if len(vseries) >= 10 else None
    rows, clip_rows, post = [], [], []
    keys = sorted({x for x in lab if x is not None})
    judged, windows = {}, {}

    def clip_name(k: int) -> str:
        seg_name = products[k].get("name", "") if k < len(products) else ""
        card_name = (cards.get(k) or {}).get("name") or ""
        return (seg_name or card_name) if a.clip_name == "seg" else (card_name or seg_name)
    if a.clips == "judged" and a.clip_prompt in ("clip_j4x2", "clip_n2"):
        import cham_clip  # noqa: E402
        import clip_n2  # noqa: E402
        cla = cham_clip.llm_hl.llm_args(a.clip_provider, cham_clip.MODEL)
        cla.thinking = a.clip_thinking
        for k in keys:
            ask = clip_n2.cached_ask(cla, out / a.clip_prompt, f"m{k + 1:02d}_")
            windows[k], got = clip_n2.judge_product(u, chon_hl.runs_of(lab, k), probs, cmts, w, clip_name(k), ask, 8,
                                                    recut=a.clip_prompt == clip_n2.VERSION)
            judged.update({f"m{k + 1:02d}__{a_}-{b_}": sc for (a_, b_), sc in got.items()})
            print(f"  {a.clip_prompt} m{k + 1:02d}: {len(windows[k])} clip, chấm được {len(got)}", flush=True)
    elif a.clips == "judged":  # mọi clip ứng viên của mọi món chấm một lượt (song song)
        import cham_clip  # noqa: E402
        jobs = []
        for k in keys:
            segs = chon_hl.runs_of(lab, k)
            name = clip_name(k)
            for a_, b_ in chon_hl.top_clips(u["utts"], probs, cmts, segs, w, 99, 0.3):
                jobs.append((f"m{k + 1:02d}__{a_}-{b_}", u, {"a": a_, "b": b_, "name": name}))
        cla = cham_clip.llm_hl.llm_args(a.clip_provider, cham_clip.MODEL)
        cla.thinking = cham_clip.THINKING = a.clip_thinking
        cham_clip.PROMPT_VERSION = a.clip_prompt
        if a.clip_prompt == "clip_j4":
            u["khac"] = cham_clip.off_topic_ids(u["utts"], probs)
        judged = cham_clip.judge_jobs(jobs, cla, out / (cham_clip.judge_folder(cla.model).name
                                                        + ("_name-card" if a.clip_name == "card" else "")),
                                      " (all products)")
    hl_ctx = None
    if a.hl != "formula":
        import llm_hl  # noqa: E402
        la = llm_hl.llm_args(a.hl_provider)
        hl_ctx = {"la": la, "hl_key": providers.api_key(la), "cm_text": llm_hl.comments_text(a.stream_id)}
    for k in keys:
        segs = chon_hl.runs_of(lab, k)
        built = product_result.build_product(
            u, k, segs, probs, cmts, cards.get(k) or {}, judged, w, vseries,
            product_name=products[k].get("name", "") if k < len(products) else "",
            g3=g3, clips_mode=a.clips, hl_mode=a.hl, hl_ctx=hl_ctx, vpct=vpct,
            clip_row_offset=len(clip_rows), windows=windows.get(k))
        rows.append(built["row"])
        clip_rows.extend(built["clips"])
        post.extend(built["post"])
    rows.sort(key=lambda r: r["clip giây"][0])
    cols = [c for c in rows[0] if c != "clip giây"] if rows else []
    with (out / "bang.csv").open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    if clip_rows and a.post != "off":
        import hau_ky  # noqa: E402
        t_post = time.time()
        cache_f = out / f"hau_ky_{a.post}.json"  # clip đã làm (cùng giờ cắt, file còn) thì không làm lại
        cache = json.loads(cache_f.read_text(encoding="utf-8")) if cache_f.exists() else {}
        ok = lambda c, d: (d.get("span") == [c["start"], c["end"]] and "flags" in d  # noqa: E731
                           and (a.post != "mp4" or (out / "clips" / f"{c['id']}.mp4").exists()))
        todo = [c for c in post if not ok(c, cache.get(c["id"]) or {})]
        print(f"  hậu kỳ: {len(post)} clip, {len(post) - len(todo)} đã có, làm {len(todo)}", flush=True)
        new = hau_ky.run_clips(todo, export_dir=out / "clips" if a.post == "mp4" else None,
                               log=lambda m: print(m, flush=True)) if todo else {}
        for c in todo:
            cache[c["id"]] = {**new.get(c["id"], {}), "span": [c["start"], c["end"]]}
        cache_f.write_text(json.dumps(cache, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        done = cache
        for c in post:
            d, r = done.get(c["id"]) or {}, clip_rows[c["row"]]
            r["cờ kỹ thuật"] = "; ".join(hau_ky.FLAG_TEXT[f] for f in d.get("flags", [])) or ("" if d else "lỗi hậu kỳ")
            r["độ to gốc LUFS"] = (d.get("measure") or {}).get("lufs", "")
            r["file"] = Path(d["file"]).relative_to(out).as_posix() if d.get("file") else ""
        print(f"  hậu kỳ: {len(post)} clip, {sum(bool((done.get(c['id']) or {}).get('flags')) for c in post)} có cờ, "
              f"{(time.time() - t_post) / 60:.1f} phút", flush=True)
    if clip_rows:
        with (out / "clips.csv").open("w", encoding="utf-8-sig", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(clip_rows[0]))
            wr.writeheader()
            wr.writerows(clip_rows)
    md = [f"# {a.stream_id} {card.mmss(w0)}–{card.mmss(w1)}", "",
          f"{len(rows)} món · pha {used} · tách món {rec.get('model')} khúc {a.chunk_seconds:g}s · thẻ {card_args(a).model}",
          ""]
    if vpct is not None:
        vs = [v for _, v in vseries]
        md += [f"Người xem cả phiên: trung vị {statistics.median(vs):g}, cao nhất {max(vs)}. {VIEWER_NOTE}", ""]
        legend = ["Cột người xem trong bang.csv:", *[f"- {c}" for c in VIEWER_COLS], "", VIEWER_NOTE, ""]
        (out / "bang_chu_thich.txt").write_text("\n".join(legend), encoding="utf-8")
    for r in rows:
        price = f" · {chon_hl.vnd(r['giá bán'])}" if r["giá bán"] else ""
        md += [f"## {r['món']} {r['tên'] or r['tên (tách món)']}{price}",
               f"- brand {r['brand'] or '–'}, ngành {r['ngành'] or '–'}; bán {r['các đoạn']}",
               *([f"- giá lấy từ câu: {r['câu báo giá']}"] if r.get("câu báo giá") else []),
               *([f"- ghi chú giá: {r['ghi chú giá']}"] if r.get("ghi chú giá") and not r.get("giá bán") else []),
               f"- clip {r['clip từ']}–{r['clip đến']}" + (" (weak_hl)" if r.get("weak_hl") else ""),
               *([f"- người xem: lúc bán món TB {r[VIEWER_COLS[0]]} người (đông hơn {r[VIEWER_COLS[1]]} thời gian phiên); "
                  f"trong clip TB {r[VIEWER_COLS[2]]} người (đông hơn {r[VIEWER_COLS[3]]})"] if r.get(VIEWER_COLS[0]) else []),
               *([f"- {r['lý do']}"] if r["lý do"] else [])]  # 3 nhóm + formula: lý do do LLM viết (--hl), để trống
        mine = [c for c in clip_rows if c["món"] == r["món"]]
        if mine:
            md.append(f"- {len(mine)} clip đưa shop ({r['clip đạt']} đạt, {r['clip tạm']} tạm), shop tự chọn:")
            for seg in dict.fromkeys(c["đoạn"] for c in mine):
                md.append(f"  - {seg}:")
                md += [f"    - [{c['mức']}] {c['clip từ']}–{c['clip đến']} ({c['giây']}s, hạng {c['hạng công thức']})"
                       + (f" `{c['file']}`" if c.get("file") else "")
                       + (f" ⚠ {c['cờ kỹ thuật']}" if c.get("cờ kỹ thuật") else "")
                       + (f": {c['nhận xét LLM']}" if c["nhận xét LLM"] else "") for c in mine if c["đoạn"] == seg]
        md.append("")
    (out / "bang.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    usage = rec.get("usage", {})
    (out / "ket_qua.json").write_text(json.dumps({"stream_id": a.stream_id, "window": [w0, w1], "phase_source": used,
                                                  "seg_model": rec.get("model"), "chunk_seconds": a.chunk_seconds,
                                                  "card_model": card_args(a).model, "seg_usage": usage,
                                                  "seconds": round(time.time() - began, 1), "rows": rows},
                                                 ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Xong {len(rows)} món trong {(time.time() - began) / 60:.1f} phút → {(out / 'bang.md').relative_to(ROOT)}, "
          f"bang.csv" + (f", clips.csv ({len(clip_rows)} clip)" if clip_rows else ""))


if __name__ == "__main__":
    main()
