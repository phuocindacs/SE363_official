"""
Phân loại pha bán hàng cho từng câu (7 nhãn INTRO, DEMO, BENEFIT, PRICE_DEAL, CTA, QA, FILLER) bằng PhoBERT.

    python model/phase.py prepare --test-shops prettyskin,bibomart      # trên máy: ghép câu + nhãn, chia theo shop
    python model/phase.py pack data/phase/split                         # → data/handoff/kaggle_phase.zip
    python model/phase.py train data/phase/split --out runs/ctx2        # GPU (Kaggle T4), xem model/kaggle_phase.ipynb
    python model/phase_tpu.py train data/phase/split --out runs/ctx2    # TPU v5e-8 (JAX), xem model/kaggle_phase_tpu.ipynb
    python model/phase.py eval data/phase/split --pred runs/ctx2/pred_test.jsonl

prepare  Đọc nhãn JSON (data/labels/json), lấy chữ từng câu trong thư mục phiên: mã `s…` đọc
         sentences.json, mã `u…` (dòng VAD cũ) đọc transcript.json. Mỗi câu có nhãn pha thành một dòng, kèm tối
         đa CTX câu trước và sau trong cùng phiên (kể cả câu ngoài cửa sổ gán), chữ đã tách từ cho PhoBERT.
         Mỗi phiên lấy một bản nhãn: reviewed, rồi manual, rồi draft. Chia theo shop_group của model/batches.csv
         (một shop chỉ nằm ở một phía): shop trong --test-shops vào test, chỉ nhãn người (manual/reviewed),
         nháp (draft) của shop test bị bỏ hẳn; --dev-shops (mặc định tự chọn) để chọn epoch; còn lại train.
         Phiên có cột use = none trong batches.csv bị bỏ; use = phase (chỉ học pha) vẫn dùng như thường.
         Ghi train/dev/test.jsonl + split.json vào --out.
train    Fine-tune PhoBERT (cần torch + transformers, GPU). Đầu vào `<s> câu </s></s> câu trước </s></s> câu sau </s>`
         (--prev/--next câu, 0/0 = chỉ câu đó). Chọn epoch theo macro-F1 trên dev, ghi dự đoán dev/test, model,
         log và báo cáo vào --out.
eval     Báo cáo trên test (chưa có test thì dev): macro-F1 kèm khoảng tin cậy 95% (bootstrap theo phiên), F1 từng
         pha, ma trận nhầm, tách theo ngành, bỏ câu `unsure`, gộp cặp INTRO/BENEFIT và PRICE_DEAL/CTA. So với 2
         mốc học trên cùng tập train: đoán hằng và Naive Bayes (đặc trưng chữ ở pipeline/tien_ich.py, prior
         đều). Không cần torch: chỉ đọc file dự đoán. Không có --pred thì chỉ in các mốc.
pack     Đóng zip code + dữ liệu đã chuẩn bị để upload thành Kaggle Dataset.
regroup  (24/11) Từ một split đã prepare, đổi nhãn 7 pha sang nhóm (GROUPS, vd 3 nhóm BAN / GIA_CHOT / KHAC), giữ
         đúng các câu và cách chia; nhãn gốc giữ ở trường phase7. split.json ghi `phases`, nên train/eval/Naive
         Bayes tự dùng bộ nhãn đó.

Tách từ: underthesea (word_tokenize), xem lý do ở model/README.md. Dữ liệu lên Kaggle đã tách từ sẵn, nên khi
train không cần underthesea; lúc chạy demo phải tách từ bằng đúng công cụ và phiên bản ghi trong split.json.

Đổi code thì đổi VERSION: notebook Kaggle dừng nếu code trong Input khác bản nó cần.
"""

import argparse
import bisect
import collections
import csv
from dataclasses import dataclass, field
import glob
import json
import math
import random
import re
import sys
import time
import unicodedata
import zipfile
from datetime import datetime
from pathlib import Path

VERSION = "2026-11-25b"
TEXT_FILES = {"": "sentences.json", "gip": "sentences_gip.json"}  # --text của prepare

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / ".cache" / "gdrive_LiveClip_raw"
BATCHES = ROOT / "model" / "batches.csv"
LABELS = ROOT / "data" / "labels" / "json"
OUT = ROOT / "data" / "phase" / "split"
HANDOFF = ROOT / "data" / "handoff" / "kaggle_phase.zip"
PHASES = ["INTRO", "DEMO", "BENEFIT", "PRICE_DEAL", "CTA", "QA", "FILLER"]
SHORT = {"INTRO": "INT", "DEMO": "DEM", "BENEFIT": "BEN", "PRICE_DEAL": "PRI", "CTA": "CTA", "QA": "QA", "FILLER": "FIL"}
# 24/11: gộp pha thành nhóm (regroup). 3 nhóm: BAN = giới thiệu/thử/công dụng, GIA_CHOT = giá + kêu chốt, KHAC = hỏi
# đáp + ngoài lề. model/merge_classes.py và highlight/chon_hl.py dùng chung bảng này.
GROUPS = {
    "3": {"INTRO": "BAN", "DEMO": "BAN", "BENEFIT": "BAN", "PRICE_DEAL": "GIA_CHOT", "CTA": "GIA_CHOT",
          "QA": "KHAC", "FILLER": "KHAC"},
    "5": {"INTRO": "GIOI_THIEU", "BENEFIT": "GIOI_THIEU", "DEMO": "DEMO", "PRICE_DEAL": "GIA_CHOT",
          "CTA": "GIA_CHOT", "QA": "QA", "FILLER": "FILLER"},
}
SHORT.update({"BAN": "BAN", "GIA_CHOT": "GIA", "KHAC": "KHA", "GIOI_THIEU": "GTH"})
PHASES7 = list(PHASES)


def group_labels(group: str) -> list[str]:
    """Tên nhóm theo thứ tự xuất hiện của pha (BAN, GIA_CHOT, KHAC)."""
    return list(dict.fromkeys(GROUPS[group][p] for p in PHASES7))


MERGED = {"BENEFIT": "INTRO", "PRICE_DEAL": "CTA"}  # 2 cặp guideline cho gộp nếu người gán không đồng thuận
OLD_SOURCES = {"gold_scratch": "manual", "gold_corrected": "reviewed", "silver": "draft"}
HUMAN = ("reviewed", "manual")
PRIORITY = {"reviewed": 0, "manual": 1, "draft": 2}
CTX = 3                              # số câu trước/sau lưu trong dữ liệu; train chọn --prev/--next ≤ CTX
# Comment người xem quanh câu (15/11): QA có comment trong 30s trước câu ở 69–70% số câu, CTA 15–18%, INTRO 21–29%.
CMT_WINDOW = 30                      # giây trước đầu câu; lấy comment từ start - CMT_WINDOW tới hết câu
CMT_MAX = 3                          # số comment gần nhất lưu mỗi câu; train chọn --cmt ≤ CMT_MAX
CMT_TOKENS = 48                      # trần token cho đoạn comment trong đầu vào
TRAIN_ONLY = "vinamilk,fptshop"      # vinamilk: bỏ ngành thực phẩm (29/10); FPT: mảnh ngắn, chỉ train (3/11)
SEGMENTER = "underthesea"
SPLITS = ("train", "dev", "test")
# File kèm trong zip Kaggle (đường dẫn từ gốc repo). naive_bayes cần pipeline/tien_ich.py.
PACK_CODE = ["model/phase.py", "model/phase_tpu.py", "model/test_phase.py", "model/smooth.py", "model/ensemble.py",
             "pipeline/tien_ich.py"]  # test_phase.py import smooth


# ---------------------------------------------------------------- tách từ

def segmenter(name: str):
    """Hàm tách từ cho PhoBERT: 'underthesea' nối âm tiết của một từ bằng '_' (sản phẩm → sản_phẩm); 'none' giữ nguyên."""
    if name == "none":
        return lambda text: text, {"name": "none"}
    if name != "underthesea":
        sys.exit(f"--seg {name}: chỉ có underthesea hoặc none")
    try:
        import underthesea
        from underthesea import word_tokenize
    except ImportError:
        sys.exit("Chưa cài underthesea. Chạy: uv pip install --python .venv/Scripts/python.exe underthesea==9.5.0 "
                 "(hoặc --seg none nếu chỉ thử pipeline)")
    return (lambda text: word_tokenize(text, format="text")), {"name": "underthesea",
                                                               "version": getattr(underthesea, "__version__", "?")}


def rel(path: Path) -> str:
    path = path.resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def clean_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text or "").split())


def read_comments(raw: Path, sid: str) -> list[tuple[float, str]]:
    """Comment của phiên theo giờ (comments.jsonl do collect_live.py ghi). Không có file thì rỗng."""
    path = raw / sid / "comments.jsonl"
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                c = json.loads(line)
                text = clean_text(c.get("text", ""))
                if text and c.get("t") is not None:
                    out.append((float(c["t"]), text))
    return sorted(out)


def comments_near(comments: list[tuple[float, str]], start: float, end: float, window: float, keep: int) -> list[str]:
    """Tối đa `keep` comment gần nhất trong [start - window, end], theo thứ tự thời gian. Lúc chạy live, mọi comment
    này đã có khi câu vừa nói xong."""
    lo = bisect.bisect_left(comments, (start - window, ""))
    hi = bisect.bisect_right(comments, (end, "￿"))
    return [t for _, t in comments[lo:hi]][-keep:] if keep else []


# ---------------------------------------------------------------- prepare

def read_batches(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as f:
        return {r["stream_id"]: r for r in csv.DictReader(f)}


def label_files(specs: list[str]) -> list[Path]:
    files = []
    for spec in specs:
        p = Path(spec)
        if p.is_dir():
            files += sorted(p.glob("*.json"))
        elif p.is_file():
            files.append(p)
        else:
            files += sorted(Path(x) for x in glob.glob(spec))
    return files


def source_of(doc: dict) -> str:
    src = OLD_SOURCES.get(doc.get("label_source"), doc.get("label_source"))
    if src not in PRIORITY:
        raise ValueError(f"label_source '{doc.get('label_source')}' không rõ")
    return src


def unit_of(sid: str, window_no: int) -> str:
    """Tên một cửa sổ gán: cửa sổ 1 là tên phiên, cửa sổ 2 trở đi thêm #w2…"""
    return sid if window_no <= 1 else f"{sid}#w{window_no}"


def pick_docs(files: list[Path]) -> tuple[dict[tuple[str, int], tuple[Path, dict]], list[str]]:
    """Mỗi cửa sổ của mỗi phiên một bản nhãn: reviewed > manual > draft; cùng loại thì file đứng trước theo tên.
    Khoá là (phiên, số cửa sổ); file nhãn trước 10/11 không có window_no là cửa sổ 1."""
    chosen, notes = {}, []
    for path in files:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if "utterances" not in doc or "stream_id" not in doc:
            notes.append(f"bỏ {path.name}: không phải file nhãn (thiếu stream_id/utterances)")
            continue
        key = (doc["stream_id"], int(doc.get("window_no") or 1))
        name = unit_of(*key)
        if key in chosen:
            old_path, old = chosen[key]
            if PRIORITY[source_of(doc)] < PRIORITY[source_of(old)]:
                notes.append(f"{name}: dùng {path.name} ({source_of(doc)}), bỏ {old_path.name} ({source_of(old)})")
                chosen[key] = (path, doc)
            else:
                notes.append(f"{name}: dùng {old_path.name} ({source_of(old)}), bỏ {path.name} ({source_of(doc)})")
            continue
        chosen[key] = (path, doc)
    return chosen, notes


def read_units(raw: Path, sid: str, prefix: str, sent_file: str = "sentences.json") -> list[dict]:
    """Câu của cả phiên theo thời gian: mã s… ở sentences.json (hay sentences_gip.json: cùng câu, chữ Gipformer,
    --text gip), mã u… (dòng VAD cũ) ở transcript.json."""
    name = {"s": sent_file, "u": "transcript.json"}.get(prefix)
    if not name:
        raise ValueError(f"{sid}: mã câu bắt đầu bằng '{prefix}', không biết đọc file nào (s… hoặc u…)")
    path = raw / sid / name
    if not path.exists():
        raise FileNotFoundError(f"{sid}: thiếu {path} (nhãn dùng mã {prefix}…)")
    data = json.loads(path.read_text(encoding="utf-8"))
    units = data["utterances"] if isinstance(data, dict) else data
    return sorted(units, key=lambda u: u["start"])


def auto_dev(sizes: dict[str, int], frac: float, seed: int) -> list[str]:
    """Chọn shop dev đến khi đủ khoảng frac số câu; bỏ qua shop quá lớn (vd realpewpew) để train không mất nhiều."""
    total = sum(sizes.values())
    shops = sorted(sizes)
    random.Random(seed).shuffle(shops)
    dev, got = [], 0
    for shop in shops:
        if got >= frac * total:
            break
        if sizes[shop] > 2 * frac * total:
            continue
        dev.append(shop)
        got += sizes[shop]
    return sorted(dev)


def side_of(shop: str, source: str, test_shops: set, dev_shops: set, allow_draft_test: bool) -> str:
    if shop in test_shops:
        if source in HUMAN or allow_draft_test:
            return "test"
        return "drop"  # nháp của shop test: không vào test (chưa qua người), cũng không vào train (lộ shop)
    return "dev" if shop in dev_shops else "train"


def cmd_prepare(args) -> None:
    test_shops = {s for s in args.test_shops.split(",") if s}
    train_only = {s for s in args.train_only_shops.split(",") if s}
    if test_shops & train_only:
        sys.exit(f"Shop chỉ dùng để train không được vào test: {', '.join(sorted(test_shops & train_only))}")
    batches = read_batches(Path(args.batches))
    known = {r["shop_group"] for r in batches.values()}
    unknown = test_shops - known
    if unknown:
        sys.exit(f"--test-shops có shop không thấy trong {args.batches}: {', '.join(sorted(unknown))}")
    split_fn, seg_info = segmenter(args.seg)
    files = label_files(args.labels)
    if not files:
        sys.exit(f"Không thấy file nhãn ở {args.labels}")
    chosen, notes = pick_docs(files)

    seg_cache: dict[str, str] = {}

    def seg(text: str) -> str:
        if text not in seg_cache:
            seg_cache[text] = clean_text(split_fn(text))
        return seg_cache[text]

    sessions, rows, skipped = [], [], collections.Counter()
    for sid, wno in sorted(chosen):
        path, doc = chosen[(sid, wno)]
        unit = unit_of(sid, wno)
        if sid not in batches:
            notes.append(f"bỏ {sid}: không có trong {Path(args.batches).name} (không biết shop_group)")
            continue
        b = batches[sid]
        if (b.get("use") or "all") == "none":  # cột use của batches.csv: none = bỏ hẳn (chữ ASR quá méo, không bán gì)
            notes.append(f"bỏ {unit}: use = none trong {Path(args.batches).name}")
            continue
        source = source_of(doc)
        labeled = [u for u in doc["utterances"] if u.get("utt_id")]
        prefixes = {u["utt_id"][0] for u in labeled}
        if len(prefixes) > 1:
            sys.exit(f"{path.name}: lẫn mã câu {sorted(prefixes)}, một file nhãn chỉ được dùng một kiểu câu")
        prefix = prefixes.pop() if prefixes else "s"
        units = read_units(Path(args.raw), sid, prefix, TEXT_FILES[args.text])
        comments = read_comments(Path(args.raw), sid)
        if not comments:
            notes.append(f"{unit}: không có comment nào (comments.jsonl thiếu hoặc rỗng)")
        texts = [clean_text(u.get("text") or "") for u in units]  # bộ chữ gip: câu ngoài khoảng đã chạy có text null
        index = {u["utt_id"]: i for i, u in enumerate(units)}
        segs = [seg(t) for t in texts]
        n = 0
        for u in labeled:
            if u.get("phase") not in PHASES:
                skipped["chưa có pha" if not u.get("phase") else "pha lạ"] += 1
                continue
            i = index.get(u["utt_id"])
            if i is None or not texts[i]:
                skipped["không có chữ trong file câu"] += 1
                continue
            rows.append({
                "id": f"{sid}/{u['utt_id']}", "stream_id": sid, "window": wno, "unit": unit, "utt_id": u["utt_id"],
                "start": u.get("start"), "end": u.get("end"), "shop": b["shop_group"],
                "category": b.get("category") or doc.get("category"), "source": source,
                "annotator": doc.get("annotator"), "unsure": bool(u.get("unsure")), "phase": u["phase"],
                "text": texts[i], "prev_text": texts[i - 1] if i else "",
                "next_text": texts[i + 1] if i + 1 < len(texts) else "",
                "seg": segs[i], "prev": segs[max(0, i - CTX):i], "next": segs[i + 1:i + 1 + CTX],
                "cmt_raw": (cm := comments_near(comments, units[i]["start"], units[i]["end"], args.cmt_window,
                                                CMT_MAX)),
                "cmt": [seg(c) for c in cm],
            })
            n += 1
        sessions.append({"stream_id": sid, "window": wno, "unit": unit,
                         "shop": b["shop_group"], "category": b.get("category"), "role": b.get("role"),
                         "source": source, "annotator": doc.get("annotator"), "units": prefix, "rows": n,
                         "file": rel(path)})

    # --- chia theo shop
    if args.dev_shops == "auto":
        sizes = collections.Counter()
        for s in sessions:
            if s["shop"] not in test_shops and s["shop"] not in train_only:
                sizes[s["shop"]] += s["rows"]
        dev_shops = set(auto_dev(sizes, args.dev_frac, args.seed))
    else:
        dev_shops = {s for s in args.dev_shops.split(",") if s}
    if dev_shops & (test_shops | train_only):
        sys.exit(f"Shop dev trùng shop test hoặc shop chỉ train: {', '.join(sorted(dev_shops & (test_shops | train_only)))}")
    # theo từng cửa sổ: cửa sổ 2 nháp của phiên test bị bỏ dù cửa sổ 1 đã duyệt (và ngược lại)
    side = {s["unit"]: side_of(s["shop"], s["source"], test_shops, dev_shops, args.allow_draft_test)
            for s in sessions}
    for s in sessions:
        s["side"] = side[s["unit"]]
    parts = {k: [r for r in rows if side[r["unit"]] == k] for k in SPLITS}
    dropped = [r for r in rows if side[r["unit"]] == "drop"]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for k in SPLITS:
        with (out / f"{k}.jsonl").open("w", encoding="utf-8") as f:
            for r in parts[k]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    info = {
        "version": VERSION, "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "text": args.text or "phowhisper", "sentence_file": TEXT_FILES[args.text],
        "labels": args.labels, "segmenter": seg_info, "ctx": CTX, "cmt_window": args.cmt_window, "cmt_max": CMT_MAX,
        "test_shops": sorted(test_shops), "dev_shops": sorted(dev_shops), "train_only_shops": sorted(train_only),
        "allow_draft_test": args.allow_draft_test,
        "counts": {k: dict(collections.Counter(r["phase"] for r in parts[k])) for k in SPLITS},
        "dropped_rows": len(dropped), "skipped": dict(skipped), "sessions": sessions,
    }
    (out / "split.json").write_text(json.dumps(info, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print_prepare(info, parts, dropped, notes, out)


def print_prepare(info: dict, parts: dict, dropped: list, notes: list, out: Path) -> None:
    print(f"Tách từ: {info['segmenter']}. {sum(map(len, parts.values()))} câu có nhãn → {out}")
    for note in notes:
        print("  " + note)
    if info["skipped"]:
        print("  bỏ câu: " + ", ".join(f"{k} {v}" for k, v in info["skipped"].items()))
    print("\n== Chia theo shop (một shop chỉ ở một phía)")
    for k in (*SPLITS, "drop"):
        ss = [s for s in info["sessions"] if s["side"] == k]
        rows = dropped if k == "drop" else parts[k]
        name = {"drop": "bỏ (nháp của shop test)"}.get(k, k)
        if not ss:
            print(f"{name:<6} trống")
            continue
        src = collections.Counter(s["source"] for s in ss)
        shops = sorted({s["shop"] for s in ss})
        n_sid = len({s["stream_id"] for s in ss})
        extra = f" (+{len(ss) - n_sid} cửa sổ thêm)" if len(ss) > n_sid else ""
        print(f"{name:<6} {len(rows):>6} câu, {n_sid:>2} phiên{extra}, {len(shops):>2} shop "
              f"[{', '.join(f'{a} {b}' for a, b in src.most_common())}]: {', '.join(shops)}")
    if not parts["test"]:
        print("!!! test trống: eval sẽ chấm trên dev (dev cũng dùng để chọn epoch nên số sẽ cao hơn thật)")
    if info["allow_draft_test"] and any(r["source"] == "draft" for r in parts["test"]):
        print("!!! test có nhãn nháp (--allow-draft-test): số đo chỉ để thử pipeline, không phải kết quả")
    print("\n== Số câu theo pha")
    print(f"{'pha':<11}" + "".join(f"{k:>14}" for k in SPLITS))
    for p in PHASES:
        cells = []
        for k in SPLITS:
            n = sum(r["phase"] == p for r in parts[k])
            cells.append(f"{n:>6} ({n / len(parts[k]):>4.0%})" if parts[k] else f"{'–':>14}")
        print(f"{p:<11}" + "".join(f"{c:>14}" for c in cells))
    print(f"{'tổng':<11}" + "".join(f"{len(parts[k]):>14}" for k in SPLITS))
    print(f"{'unsure':<11}" + "".join(f"{sum(r['unsure'] for r in parts[k]):>14}" for k in SPLITS))
    print("\n== Theo ngành (số câu)")
    cats = sorted({r["category"] for k in SPLITS for r in parts[k]})
    print(f"{'ngành':<11}" + "".join(f"{k:>8}" for k in SPLITS))
    for c in cats:
        print(f"{c:<11}" + "".join(f"{sum(r['category'] == c for r in parts[k]):>8}" for k in SPLITS))


# ---------------------------------------------------------------- đo

def read_split(data: Path) -> dict[str, list[dict]]:
    """Đọc train/dev/test; bộ nhãn lấy theo split.json (`phases`, có từ regroup 24/11), mặc định 7 pha."""
    global PHASES
    info = data / "split.json"
    PHASES = (json.loads(info.read_text(encoding="utf-8")).get("phases") if info.exists() else None) or PHASES7
    out = {}
    for k in SPLITS:
        path = data / f"{k}.jsonl"
        with path.open(encoding="utf-8") as f:
            out[k] = [json.loads(line) for line in f if line.strip()]
    return out


def scores(gold: list[str], pred: list[str], labels: list[str] | None = None) -> dict:
    """P/R/F1 từng nhãn trong một lượt. Macro-F1 lấy trung bình trên các nhãn có trong gold (support > 0)."""
    tp, fp, fn = collections.Counter(), collections.Counter(), collections.Counter()
    for g, p in zip(gold, pred):
        if g == p:
            tp[g] += 1
        else:
            fp[p] += 1
            fn[g] += 1
    labels = labels or PHASES
    per = {}
    for k in labels:
        support = tp[k] + fn[k]
        prec = tp[k] / (tp[k] + fp[k]) if tp[k] + fp[k] else 0.0
        rec = tp[k] / support if support else 0.0
        f1 = 2 * tp[k] / (2 * tp[k] + fp[k] + fn[k]) if tp[k] else 0.0
        per[k] = {"p": prec, "r": rec, "f1": f1, "support": support}
    present = [k for k in labels if per[k]["support"]]
    macro = sum(per[k]["f1"] for k in present) / len(present) if present else 0.0
    acc = sum(g == p for g, p in zip(gold, pred)) / len(gold) if gold else 0.0
    return {"macro_f1": macro, "acc": acc, "per": per, "n": len(gold)}


def macro(gold: list[str], pred: list[str]) -> float:
    return scores(gold, pred)["macro_f1"]


def bootstrap(rows: list[dict], preds: dict[str, list[str]], n: int, seed: int = 363) -> dict:
    """Khoảng tin cậy 95% của macro-F1, lấy mẫu lại theo phiên (câu trong một phiên không độc lập).
    Trả về {tên: (thấp, cao)} và {(a, b): (thấp, cao)} cho hiệu a − b với b là mốc đầu tiên."""
    if n <= 0 or not rows:
        return {}
    groups = collections.defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["stream_id"]].append(i)
    keys = sorted(groups)
    rng = random.Random(seed)
    gold = [r["phase"] for r in rows]
    names = list(preds)
    samples = {name: [] for name in names}
    for _ in range(n):
        idx = [i for k in (rng.choice(keys) for _ in keys) for i in groups[k]]
        g = [gold[i] for i in idx]
        for name in names:
            samples[name].append(macro(g, [preds[name][i] for i in idx]))

    def ci(values: list[float]) -> tuple[float, float]:
        v = sorted(values)
        return v[int(0.025 * len(v))], v[min(len(v) - 1, int(0.975 * len(v)))]

    out = {name: ci(samples[name]) for name in names}
    base = names[0]
    for name in names[1:]:
        out[(name, base)] = ci([a - b for a, b in zip(samples[name], samples[base])])
    return out


SEED_NAME = re.compile(r"^(.+)_s(\d+)$")


def seed_groups(names) -> dict[str, list[str]]:
    """Gom các lần chạy cùng cấu hình khác seed: tên `<cấu hình>_s<seed>` (vd ctx2_s1, ctx2_s2)."""
    groups = collections.defaultdict(list)
    for name in names:
        m = SEED_NAME.match(name)
        if m:
            groups[m.group(1)].append(name)
    return dict(groups)


def seed_summary(rows: list[dict], gold: list[str], preds: dict[str, list[str]], groups: dict[str, list[str]],
                 n_boot: int, seed: int = 363) -> tuple[list[str], dict]:
    """Mỗi cấu hình: trung bình, độ lệch chuẩn, min–max macro-F1 qua các seed (độ dao động do seed), F1 từng pha
    trung bình. Mỗi cặp cấu hình: hiệu trung bình kèm khoảng tin cậy 95% bootstrap theo phiên, trên trung bình
    các seed của mỗi bên (cùng mẫu phiên cho mọi model, nên là so cặp)."""
    lines, result = [], {}
    say = lines.append
    say("\n== Theo cấu hình, trung bình qua các seed")
    say(f"{'cấu hình':<16}{'seed':>5}{'TB':>7}{'±sd':>7}{'min':>7}{'max':>7}"
        + "".join(f"{SHORT[k]:>6}" for k in PHASES))
    for g, names in groups.items():
        vals = [macro(gold, preds[n]) for n in names]
        mean = sum(vals) / len(vals)
        sd = (sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5 if len(vals) > 1 else 0.0
        per = [scores(gold, preds[n])["per"] for n in names]
        per_mean = {k: sum(p[k]["f1"] for p in per) / len(per) for k in PHASES}
        say(f"{g:<16}{len(vals):>5}{mean:>7.3f}{sd:>7.3f}{min(vals):>7.3f}{max(vals):>7.3f}"
            + "".join(f"{per_mean[k]:>6.2f}" for k in PHASES))
        result[g] = {"runs": names, "macro_f1": vals, "mean": mean, "sd": sd, "per_phase_mean": per_mean}
    if len(groups) < 2 or n_boot <= 0:
        return lines, result
    by_stream = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by_stream[r["stream_id"]].append(i)
    keys = sorted(by_stream)
    rng = random.Random(seed)
    samples = {g: [] for g in groups}
    for _ in range(n_boot):
        idx = [i for k in (rng.choice(keys) for _ in keys) for i in by_stream[k]]
        gs = [gold[i] for i in idx]
        for g, names in groups.items():
            samples[g].append(sum(macro(gs, [preds[n][i] for i in idx]) for n in names) / len(names))
    say(f"Hiệu trung bình (khoảng 95% bootstrap theo {len(keys)} phiên; ±sd ở trên là dao động do seed):")
    order = list(groups)
    result["_pairs"] = {}
    for a_i, a in enumerate(order):
        for b in order[a_i + 1:]:
            d = sorted(x - y for x, y in zip(samples[a], samples[b]))
            lo, hi = d[int(0.025 * len(d))], d[min(len(d) - 1, int(0.975 * len(d)))]
            diff = result[a]["mean"] - result[b]["mean"]
            verdict = "hơn rõ" if lo > 0 else ("kém rõ" if hi < 0 else "chưa phân biệt được")
            say(f"  {a} − {b}: {diff:+.3f} [{lo:+.3f}, {hi:+.3f}] → {verdict}")
            result["_pairs"][f"{a} - {b}"] = {"diff": diff, "ci95": (lo, hi)}
    return lines, result


def naive_bayes(train: list[dict], rows: list[dict], context: bool, alpha: float = 0.3) -> list[str]:
    """Naive Bayes (đặc trưng tien_ich.features, prior đều, alpha 0.3) học trên tập train rồi chấm `rows`.
    context: thêm 1 câu trước và 1 câu sau."""
    sys.path.insert(0, str(ROOT / "pipeline"))
    from tien_ich import features  # noqa: E402

    def feats(r: dict) -> list[str]:
        return features(r["text"], r["prev_text"], r["next_text"]) if context else features(r["text"])

    counts = {k: collections.Counter() for k in PHASES}
    for r in train:
        counts[r["phase"]].update(feats(r))
    vocab = len({f for c in counts.values() for f in c})
    denom = {k: sum(c.values()) + alpha * vocab for k, c in counts.items()}
    preds = []
    for r in rows:
        fs = feats(r)
        best = max(PHASES, key=lambda k: sum(math.log((counts[k][f] + alpha) / denom[k]) for f in fs))
        preds.append(best)
    return preds


def read_preds(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8") as f:
        return {d["id"]: d["pred"] for d in map(json.loads, (line for line in f if line.strip()))}


def report(data: dict[str, list[dict]], split: str, models: dict[str, dict[str, str]], n_boot: int) -> tuple[str, dict]:
    """Báo cáo chữ + số (dict) cho tập `split`. models: tên → {id câu: pha dự đoán}."""
    rows = data[split]
    lines = []
    say = lines.append
    if models:
        covered = [r for r in rows if all(r["id"] in m for m in models.values())]
        if len(covered) < len(rows):
            say(f"(chỉ chấm {len(covered)}/{len(rows)} câu có dự đoán của mọi model, vd chạy thử với --limit)")
        rows = covered
    if not rows:
        return f"Tập {split} trống, không có gì để chấm.", {}
    train = data["train"]
    gold = [r["phase"] for r in rows]
    top = collections.Counter(r["phase"] for r in train).most_common(1)[0][0] if train else "FILLER"
    preds = {f"đoán hằng {top}": [top] * len(rows),
             "Naive Bayes, chỉ câu đó": naive_bayes(train, rows, context=False),
             "Naive Bayes, ±1 câu": naive_bayes(train, rows, context=True)}
    for name, m in models.items():
        preds[name] = [m[r["id"]] for r in rows]
    nb = "Naive Bayes, ±1 câu"

    shops = sorted({r["shop"] for r in rows})
    src = collections.Counter(r["source"] for r in rows)
    say(f"== Chấm trên {split}: {len(rows)} câu, {len({r['stream_id'] for r in rows})} phiên, {len(shops)} shop "
        f"({', '.join(shops)}); nhãn {', '.join(f'{a} {b}' for a, b in src.most_common())}")
    if split == "dev":
        say("!!! Đang chấm trên dev: dev dùng để chọn epoch nên số cao hơn thật. Kết quả báo cáo phải là test.")
    if src.get("draft"):
        say("!!! Có nhãn nháp (draft) trong tập chấm: số đo chỉ để thử pipeline, không phải kết quả.")
    say(f"Train: {len(train)} câu, {len({r['shop'] for r in train})} shop. Macro-F1 = trung bình F1 trên các pha có "
        "trong nhãn của tập chấm; [a, b] = khoảng tin cậy 95%, bootstrap theo phiên.")
    order = list(preds)
    ci = bootstrap(rows, {nb: preds[nb], **{k: preds[k] for k in order if k != nb}}, n_boot)
    sure = [i for i, r in enumerate(rows) if not r["unsure"]]
    result = {"split": split, "n": len(rows), "models": {}}
    say("")
    say(f"{'':<28}{'macro-F1':>10}{'95%':>16}{'acc':>6}{'bỏ ?':>7}{'gộp 2 cặp':>11}")
    for name in order:
        p = preds[name]
        s = scores(gold, p)
        s_sure = macro([gold[i] for i in sure], [p[i] for i in sure]) if sure else 0.0
        s_merged = macro([MERGED.get(g, g) for g in gold], [MERGED.get(x, x) for x in p])
        band = f"[{ci[name][0]:.2f}, {ci[name][1]:.2f}]" if name in ci else ""
        say(f"{name:<28}{s['macro_f1']:>10.2f}{band:>16}{s['acc']:>6.0%}{s_sure:>7.2f}{s_merged:>11.2f}")
        result["models"][name] = {"macro_f1": s["macro_f1"], "ci95": ci.get(name), "acc": s["acc"],
                                  "macro_f1_sure": s_sure, "macro_f1_merged": s_merged,
                                  "per_phase": {k: v["f1"] for k, v in s["per"].items()}}
    say(f"(bỏ ? = bỏ {len(rows) - len(sure)} câu unsure; gộp 2 cặp = INTRO+BENEFIT, PRICE_DEAL+CTA)")
    for name in models:
        if (name, nb) in ci:
            lo, hi = ci[(name, nb)]
            verdict = "hơn rõ" if lo > 0 else ("kém rõ" if hi < 0 else "chưa phân biệt được")
            say(f"{name} − {nb}: [{lo:+.2f}, {hi:+.2f}] → {verdict}")
            result["models"][name]["diff_vs_nb_ci95"] = (lo, hi)
    groups = seed_groups(models)
    if groups:
        extra, result["by_config"] = seed_summary(rows, gold, preds, groups, n_boot)
        lines.extend(extra)

    say("\n== F1 từng pha (P/R/F1, n = số câu có nhãn đó)")
    show = [nb, *models]
    if groups:  # nhiều seed thì bảng quá rộng: mỗi cấu hình chỉ hiện seed đầu, trung bình đã có ở bảng trên
        seeded = {n for names in groups.values() for n in names[1:]}
        show = [n for n in show if n not in seeded]
        say("(nhiều seed: mỗi cấu hình chỉ hiện lần chạy đầu)")
    say(f"{'pha':<11}{'n':>6}" + "".join(f"{name[:24]:>26}" for name in show))
    per = {name: scores(gold, preds[name])["per"] for name in show}
    for k in PHASES:
        cells = [f"{per[n][k]['p']:.2f}/{per[n][k]['r']:.2f}/{per[n][k]['f1']:.2f}" for n in show]
        say(f"{k:<11}{per[nb][k]['support']:>6}" + "".join(f"{c:>26}" for c in cells))

    for name in show[-1:]:
        say(f"\n== Ma trận nhầm của {name} (dòng = nhãn, cột = dự đoán)")
        matrix = collections.Counter(zip(gold, preds[name]))
        say(f"{'':<5}" + "".join(f"{SHORT[k]:>6}" for k in PHASES) + f"{'tổng':>7}")
        for g in PHASES:
            say(f"{SHORT[g]:<5}" + "".join(f"{matrix[(g, p)]:>6}" for p in PHASES) + f"{sum(matrix[(g, p)] for p in PHASES):>7}")
        pairs = collections.Counter(tuple(sorted(x)) for x in zip(gold, preds[name]) if x[0] != x[1])
        say("lẫn nhiều nhất: " + ", ".join(f"{a}↔{b} {n}" for (a, b), n in pairs.most_common(6)))
        result["confusion"] = {g: {p: matrix[(g, p)] for p in PHASES} for g in PHASES}

    say("\n== Theo ngành (macro-F1)")
    say(f"{'ngành':<12}{'câu':>6}{'phiên':>6}" + "".join(f"{name[:24]:>26}" for name in show))
    result["by_category"] = {}
    for c in sorted({r["category"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["category"] == c]
        g = [gold[i] for i in idx]
        vals = {name: macro(g, [preds[name][i] for i in idx]) for name in show}
        say(f"{c:<12}{len(idx):>6}{len({rows[i]['stream_id'] for i in idx}):>6}"
            + "".join(f"{vals[name]:>26.2f}" for name in show))
        result["by_category"][c] = {"n": len(idx), **vals}
    if len({r["category"] for r in rows}) > 1:
        say("(ngành ít câu hoặc thiếu pha thì số dao động mạnh)")
    return "\n".join(lines), result


def cmd_eval(args) -> None:
    data = read_split(Path(args.data))
    split = args.split or ("test" if data["test"] else "dev")
    models = {}
    for p in args.pred:
        path = Path(p)
        name = path.parent.name if path.parent.name else path.stem
        if name in models:
            name = f"{name}/{path.stem}"
        models[name] = read_preds(path)
    text, result = report(data, split, models, args.bootstrap)
    print(text)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.txt").write_text(text + "\n", encoding="utf-8")
        (out / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- train

def build_ids(cur: list[int], prev: list[list[int]], nxt: list[list[int]], max_len: int, bos: int, eos: int,
              context: bool, cmt: list[list[int]] | None = None) -> list[int]:
    """`<s> câu </s></s> câu trước </s></s> câu sau </s>`; context=False: `<s> câu </s>`.
    Câu đang xét đứng đầu để luôn ở cùng chỗ và không bị cắt ngữ cảnh lấn; giữ tối đa max_len/2 token của nó.
    Ngữ cảnh chia đôi phần còn lại: câu trước giữ đoạn cuối (gần câu đang xét), câu sau giữ đoạn đầu.
    cmt: comment người xem quanh câu (cũ trước, mới sau). None = không dùng, đầu vào y như trên. Có thì thêm đuôi
    `</s></s> comment` trước `</s>` cuối, giữ tối đa CMT_TOKENS (và max_len/4 - 2) token gần nhất; không có comment thì đuôi rỗng
    (model học được "không ai vừa hỏi")."""
    tail = []
    if cmt is not None:
        flat = [t for ids in cmt for t in ids]
        # đuôi không quá 1/4 chuỗi, và vẫn vừa khi câu đang xét chiếm đủ max_len/2 cùng 8 token đặc biệt
        keep = max(0, min(CMT_TOKENS, max_len // 4 - 2, max_len - max_len // 2 - 8))
        tail = [eos, eos] + (flat[len(flat) - keep:] if keep else [])
    if not context:
        return [bos] + cur[:max_len - 2 - len(tail)] + tail + [eos]
    cur = cur[:max_len // 2]
    budget = max(0, max_len - len(cur) - 6 - len(tail))
    before = [t for ids in prev for t in ids]
    after = [t for ids in nxt for t in ids]
    take_before = min(len(before), budget // 2)
    take_after = min(len(after), budget - take_before)
    take_before = min(len(before), budget - take_after)
    before = before[len(before) - take_before:]
    after = after[:take_after]
    return [bos] + cur + [eos, eos] + before + [eos, eos] + after + tail + [eos]


def take_sessions(rows: list[dict], frac: float, seed: int) -> list[dict]:
    """Learning curve: lấy ngẫu nhiên (theo seed) trọn phiên cho tới khi đủ `frac` số câu train. Lấy theo phiên,
    không theo câu, vì câu trong một phiên giống nhau: bớt câu lẻ thì gần như không mất thông tin."""
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["stream_id"]].append(r)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    out, goal = [], frac * len(rows)
    for k in keys:
        if len(out) >= goal:
            break
        out.extend(groups[k])
    print(f"--train-frac {frac}: giữ {len(out)}/{len(rows)} câu train, "
          f"{len({r['stream_id'] for r in out})}/{len(keys)} phiên", flush=True)
    return out


def cmd_train(args) -> None:
    import torch
    from torch import nn
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    data_dir = Path(args.data)
    info = json.loads((data_dir / "split.json").read_text(encoding="utf-8"))
    data = read_split(data_dir)
    if info["segmenter"]["name"] == "none" and "phobert" in args.model.lower():
        print("!!! Dữ liệu chưa tách từ (--seg none) mà model là PhoBERT: chỉ dùng để thử pipeline")
    if max(args.prev, args.next) > info["ctx"]:
        sys.exit(f"--prev/--next tối đa {info['ctx']} (dữ liệu chỉ lưu {info['ctx']} câu mỗi bên)")
    if args.cmt and "cmt_max" not in info:
        sys.exit("--cmt cần dữ liệu có comment: chạy lại `phase.py prepare` (bản từ 2026-11-15) rồi `pack`")
    if args.cmt > info.get("cmt_max", 0):
        sys.exit(f"--cmt tối đa {info.get('cmt_max', 0)} (dữ liệu chỉ lưu chừng đó comment mỗi câu)")
    # 25/11 (stacking): --holdout-shops bỏ các shop train này khỏi train và dự đoán cho chúng (pred_oof.jsonl), để mỗi
    # câu train có xác suất từ một model chưa thấy shop của nó (model/stack.py dùng làm đặc trưng cho LightGBM)
    holdout = set(filter(None, args.holdout_shops.split(",")))
    unknown = holdout - {r["shop"] for r in data["train"]}
    if unknown:
        sys.exit(f"--holdout-shops: {sorted(unknown)} không có trong train")
    hold = [r for r in data["train"] if r["shop"] in holdout]
    train = [r for r in data["train"] if r["shop"] not in holdout and not (args.drop_unsure and r["unsure"])]
    dev, test = data["dev"], data["test"]
    if args.limit:
        rng = random.Random(args.seed)
        train = rng.sample(train, min(args.limit, len(train)))
        dev = rng.sample(dev, min(args.limit // 4, len(dev)))
        test = rng.sample(test, min(args.limit // 4, len(test)))
        hold = rng.sample(hold, min(args.limit // 4, len(hold)))
    if args.train_frac < 1:
        train = take_sessions(train, args.train_frac, args.seed)
    if not train:
        sys.exit("Tập train trống")
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    fp16 = device == "cuda" and not args.no_fp16
    print(f"phase.py {VERSION} | {device}"
          + (f" {torch.cuda.get_device_name(0)}" if device == "cuda" else "")
          + f" | fp16 {fp16} | train {len(train)}, dev {len(dev)}, test {len(test)} câu"
          + (f", bỏ ra {len(hold)} câu của {','.join(sorted(holdout))}" if holdout else "")
          + f" | ngữ cảnh {args.prev} trước, {args.next} sau" + (f", {args.cmt} comment" if args.cmt else ""), flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    label2id = {k: i for i, k in enumerate(PHASES)}
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(PHASES), id2label=dict(enumerate(PHASES)), label2id=label2id)
    limit = getattr(model.config, "max_position_embeddings", args.max_len)
    if model.config.model_type in ("roberta", "xlm-roberta", "camembert"):
        limit -= (model.config.pad_token_id or 0) + 1  # vị trí của RoBERTa bắt đầu sau pad_token_id
    max_len = min(args.max_len, limit)
    if max_len < args.max_len:
        print(f"--max-len {args.max_len} vượt giới hạn model, dùng {max_len}")
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.cls_token_id
    eos = tok.eos_token_id if tok.eos_token_id is not None else tok.sep_token_id
    pad = tok.pad_token_id
    context = bool(args.prev or args.next)

    cache: dict[str, list[int]] = {}

    def ids_of(text: str) -> list[int]:
        if text not in cache:
            cache[text] = tok(text, add_special_tokens=False)["input_ids"]
        return cache[text]

    def encode(rows: list[dict]) -> list[list[int]]:
        return [build_ids(ids_of(r["seg"]), [ids_of(t) for t in r["prev"][-args.prev:]] if args.prev else [],
                          [ids_of(t) for t in r["next"][:args.next]], max_len, bos, eos, context,
                          [ids_of(t) for t in r["cmt"][-args.cmt:]] if args.cmt else None) for r in rows]

    t0 = time.time()
    enc = {"train": encode(train), "dev": encode(dev), "test": encode(test), "oof": encode(hold)}
    lengths = sorted(len(x) for x in enc["train"])
    print(f"Mã hoá {len(cache)} câu khác nhau trong {time.time() - t0:.0f}s; độ dài trung vị {lengths[len(lengths) // 2]}, "
          f"p95 {lengths[int(0.95 * (len(lengths) - 1))]}, chạm trần {max_len}: "
          f"{sum(n >= max_len for n in lengths) / len(lengths):.0%}", flush=True)
    y_train = [label2id[r["phase"]] for r in train]

    def collate(seqs: list[list[int]]):
        width = max(map(len, seqs))
        ids = torch.full((len(seqs), width), pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), width), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
            mask[i, :len(s)] = 1
        return ids.to(device), mask.to(device)

    def train_batches(rng: random.Random) -> list[list[int]]:
        order = list(range(len(train)))
        rng.shuffle(order)
        out = []
        chunk = args.batch_size * 50  # trộn rồi xếp theo độ dài trong từng khúc: ít đệm mà vẫn ngẫu nhiên
        for c in range(0, len(order), chunk):
            part = sorted(order[c:c + chunk], key=lambda i: len(enc["train"][i]))
            out += [part[i:i + args.batch_size] for i in range(0, len(part), args.batch_size)]
        rng.shuffle(out)
        return out

    @torch.no_grad()
    def predict(seqs: list[list[int]]) -> list[list[float]]:
        model.eval()
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        probs = [None] * len(seqs)
        for c in range(0, len(order), args.batch_size * 2):
            idx = order[c:c + args.batch_size * 2]
            ids, mask = collate([seqs[i] for i in idx])
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=fp16):
                logits = model(input_ids=ids, attention_mask=mask).logits
            for i, p in zip(idx, torch.softmax(logits.float(), -1).cpu().tolist()):
                probs[i] = p
        return probs

    def labels_of(probs: list[list[float]]) -> list[str]:
        return [PHASES[max(range(len(p)), key=p.__getitem__)] for p in probs]

    counts = collections.Counter(y_train)
    if args.class_weight == "none":
        weight = None
    else:
        power = 0.5 if args.class_weight == "sqrt" else 1.0
        w = [(len(y_train) / (len(PHASES) * max(counts[i], 1))) ** power for i in range(len(PHASES))]
        mean = sum(w) / len(w)
        weight = torch.tensor([x / mean for x in w], dtype=torch.float, device=device)
        print("Trọng số lớp: " + ", ".join(f"{k} {x / mean:.2f}" for k, x in zip(PHASES, w)))
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    model.to(device)
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(x in n for x in no_decay)], "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if any(x in n for x in no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=args.lr)
    steps = math.ceil(len(train) / args.batch_size) * args.epochs
    warmup = max(1, int(args.warmup * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warmup if s < warmup else max(0.0, (steps - s) / max(1, steps - warmup)))
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "log.jsonl").open("w", encoding="utf-8")
    rng = random.Random(args.seed)
    best_f1, best_state, best_epoch, bad, step = -1.0, None, 0, 0, 0
    run_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, seen, total_loss, n_loss = time.time(), 0, 0.0, 0
        batches = train_batches(rng)
        for b, idx in enumerate(batches, 1):
            ids, mask = collate([enc["train"][i] for i in idx])
            y = torch.tensor([y_train[i] for i in idx], device=device)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=fp16):
                logits = model(input_ids=ids, attention_mask=mask).logits
            loss = loss_fn(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            seen += len(idx)
            total_loss += loss.item() * len(idx)
            n_loss += len(idx)
            if b % args.log_every == 0 or b == len(batches):
                rate = seen / (time.time() - t0)
                print(f"epoch {epoch} bước {b}/{len(batches)} loss {total_loss / n_loss:.3f} "
                      f"lr {sched.get_last_lr()[0]:.1e} {rate:.0f} câu/s", flush=True)
        train_loss = total_loss / max(n_loss, 1)
        rate = seen / (time.time() - t0)
        if epoch == 1:
            print(f"Ước tính cả {args.epochs} epoch: ~{len(train) * args.epochs / rate / 60:.0f} phút "
                  f"(chưa tính chấm dev)", flush=True)
        entry = {"epoch": epoch, "train_loss": train_loss, "seconds": time.time() - t0}
        if dev:
            dev_pred = labels_of(predict(enc["dev"]))
            s = scores([r["phase"] for r in dev], dev_pred)
            entry.update(dev_macro_f1=s["macro_f1"], dev_acc=s["acc"])
            print(f"== epoch {epoch}: loss {train_loss:.3f}, dev macro-F1 {s['macro_f1']:.3f}, acc {s['acc']:.0%} "
                  "| " + " ".join(f"{SHORT[k]} {v['f1']:.2f}" for k, v in s["per"].items()), flush=True)
            if args.select == "last":  # số epoch cố định: dev chỉ để xem, không chọn, không dừng sớm
                best_f1, best_epoch = s["macro_f1"], epoch
            elif s["macro_f1"] > best_f1:
                best_f1, best_epoch, bad = s["macro_f1"], epoch, 0
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            else:
                bad += 1
        else:
            best_epoch = epoch
            print(f"== epoch {epoch}: loss {train_loss:.3f} (không có dev, giữ epoch cuối)", flush=True)
        log.write(json.dumps(entry) + "\n")
        log.flush()
        if dev and bad >= args.patience:
            print(f"Dừng sớm: dev không tăng {args.patience} epoch liền")
            break
    log.close()
    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"Dùng epoch {best_epoch}" + (f" (dev macro-F1 {best_f1:.3f})" if dev else "")
          + f"; train mất {(time.time() - run_start) / 60:.1f} phút", flush=True)

    for name, rows in (("dev", dev), ("test", test), ("oof", hold)):
        if not rows:
            continue
        probs = predict(enc[name])
        with (out / f"pred_{name}.jsonl").open("w", encoding="utf-8") as f:
            for r, p, label in zip(rows, probs, labels_of(probs)):
                f.write(json.dumps({"id": r["id"], "phase": r["phase"], "pred": label,
                                    "probs": [round(x, 4) for x in p]}, ensure_ascii=False) + "\n")
    if not args.no_save:
        if args.save_fp16:  # 25/11: trọng số fp16 (~270 MB thay vì ~540 MB) để tải về máy; predict đọc lại ở fp32
            model.half()
        model.save_pretrained(out / "model")
        tok.save_pretrained(out / "model")
    import transformers
    config = {"version": VERSION, "args": {k: v for k, v in vars(args).items() if k != "func"},
              "max_len_used": max_len, "best_epoch": best_epoch, "best_dev_macro_f1": best_f1 if dev else None, "segmenter": info["segmenter"],
              "split": {k: info[k] for k in ("test_shops", "dev_shops", "train_only_shops", "created")},
              "holdout_shops": sorted(holdout),
              "torch": torch.__version__, "transformers": transformers.__version__,
              "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # báo cáo trên đúng các câu đã dự đoán (với --limit chỉ là mẫu)
    data_eval = {"train": data["train"], "dev": dev, "test": test}
    split = "test" if test else "dev"
    preds = read_preds(out / f"pred_{split}.jsonl") if (out / f"pred_{split}.jsonl").exists() else {}
    text, result = report(data_eval, split, {out.name: preds} if preds else {}, args.bootstrap)
    print("\n" + text)
    (out / "report.txt").write_text(text + "\n", encoding="utf-8")
    (out / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- predict

def cmd_predict(args) -> None:
    """Xác suất pha từng câu cho phiên bất kỳ (không cần nhãn) bằng một hay nhiều model đã train (trung bình xác
    suất). Mỗi thư mục --runs là một lần train: config.json (tham số ngữ cảnh) + model/ (trọng số). Câu, ngữ cảnh,
    tách từ dựng y như prepare: ngữ cảnh lấy từ mọi câu của phiên, kể cả câu ngoài cửa sổ nhãn."""
    ids, probs, labels = predict_probs(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for i, pr in zip(ids, probs):
            f.write(json.dumps({"id": i, "pred": labels[max(range(len(pr)), key=pr.__getitem__)],
                                "probs": [round(v, 4) for v in pr]}, ensure_ascii=False) + "\n")
    meta = {"version": VERSION, "labels": labels, "runs": [str(r) for r in args.runs], "sessions": args.sessions,
            "start": args.start, "end": args.end, "text": args.text or "phowhisper", "sentences": len(ids)}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"-> {out} ({len(ids)} sentences, labels {labels})")


def predict_args(runs: list, sessions: list[str], **kw) -> argparse.Namespace:
    """Tham số mặc định của predict khi gọi từ code khác (vd pipeline/run_session.py)."""
    base = dict(runs=[str(r) for r in runs], sessions=sessions, raw=str(RAW), text="", start=None, end=None,
                seg=SEGMENTER, batch_size=32, threads=0, cpu=False, out="")
    base.update(kw)
    return argparse.Namespace(**base)


@dataclass
class PhaseModels:
    """Loaded PhoBERT ensemble for reuse across streaming or offline batches."""
    runs: list[Path]
    labels: list[str]
    n_prev: int
    n_next: int
    n_cmt: int
    max_len: int
    device: str
    split_fn: object
    models: list[tuple]
    seg_cache: dict[str, str] = field(default_factory=dict)

    def seg(self, text: str) -> str:
        t = clean_text(text)
        if not t:
            return ""
        if t not in self.seg_cache:
            self.seg_cache[t] = clean_text(self.split_fn(t))
        return self.seg_cache[t]


def load_models(runs: list[Path], device: str = "cpu", threads: int = 0, seg: str = SEGMENTER) -> PhaseModels:
    """Load PhoBERT tokenizers and weights once for repeated inference."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    run_paths = [Path(r) for r in runs]
    if not run_paths:
        raise ValueError("load_models requires at least one run directory")
    cfgs = [json.loads((r / "config.json").read_text(encoding="utf-8")) for r in run_paths]
    keys = {(c["args"]["prev"], c["args"]["next"], c["args"]["cmt"], c["max_len_used"]) for c in cfgs}
    if len(keys) != 1:
        sys.exit(f"Runs use different context settings {keys}: predict them separately")
    n_prev, n_next, n_cmt, max_len = keys.pop()
    split_fn, _ = segmenter(seg)
    dev = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
    if dev == "cpu" and threads:
        torch.set_num_threads(threads)
    loaded, labels = [], None
    for r in run_paths:
        tok = AutoTokenizer.from_pretrained(r / "model")
        model = AutoModelForSequenceClassification.from_pretrained(r / "model", dtype=torch.float32).to(dev).eval()
        names = [model.config.id2label[i] for i in range(model.config.num_labels)]
        if labels is None:
            labels = names
        elif names != labels:
            sys.exit(f"{r}: labels {names} differ from {labels}")
        bos = tok.bos_token_id if tok.bos_token_id is not None else tok.cls_token_id
        eos = tok.eos_token_id if tok.eos_token_id is not None else tok.sep_token_id
        loaded.append((r.name, tok, model, bos, eos))
    return PhaseModels(runs=run_paths, labels=labels or [], n_prev=n_prev, n_next=n_next, n_cmt=n_cmt,
                       max_len=max_len, device=dev, split_fn=split_fn, models=loaded)


def predict_rows(models: PhaseModels, rows: list[dict], batch_size: int = 32) -> list[list[float]]:
    """Predict averaged phase probabilities for rows using preloaded PhaseModels.
    Each row may provide raw {'text', 'prev', 'next', 'comments'} or pre-segmented {'seg', 'prev', 'next', 'cmt'}."""
    import torch

    if not rows:
        return []
    prepared = []
    for r in rows:
        if "seg" in r:
            prepared.append({
                "seg": r["seg"],
                "prev": list(r.get("prev") or []),
                "next": list(r.get("next") or []),
                "cmt": list(r.get("cmt") if r.get("cmt") is not None else (r.get("comments") or [])),
            })
        else:
            raw_cmt = r.get("comments") if r.get("comments") is not None else (r.get("cmt") or [])
            prepared.append({
                "seg": models.seg(r.get("text") or ""),
                "prev": [models.seg(t) for t in (r.get("prev") or [])],
                "next": [models.seg(t) for t in (r.get("next") or [])],
                "cmt": [models.seg(c) for c in raw_cmt],
            })

    n_prev, n_next, n_cmt, max_len = models.n_prev, models.n_next, models.n_cmt, models.max_len
    context = bool(n_prev or n_next)
    total = None
    for _, tok, model, bos, eos in models.models:
        cache: dict[str, list[int]] = {}

        def ids_of(text: str) -> list[int]:
            if text not in cache:
                cache[text] = tok(text, add_special_tokens=False)["input_ids"]
            return cache[text]

        seqs = [build_ids(ids_of(x["seg"]), [ids_of(t) for t in x["prev"][-n_prev:]] if n_prev else [],
                          [ids_of(t) for t in x["next"][:n_next]], max_len, bos, eos, context,
                          [ids_of(t) for t in x["cmt"][-n_cmt:]] if n_cmt else None) for x in prepared]
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        probs = [None] * len(seqs)
        with torch.no_grad():
            for c in range(0, len(order), batch_size):
                idx = order[c:c + batch_size]
                width = max(len(seqs[i]) for i in idx)
                ids = torch.full((len(idx), width), tok.pad_token_id, dtype=torch.long)
                mask = torch.zeros((len(idx), width), dtype=torch.long)
                for k, i in enumerate(idx):
                    ids[k, :len(seqs[i])] = torch.tensor(seqs[i])
                    mask[k, :len(seqs[i])] = 1
                logits = model(input_ids=ids.to(models.device), attention_mask=mask.to(models.device)).logits
                for i, pr in zip(idx, torch.softmax(logits.float(), -1).cpu().tolist()):
                    probs[i] = pr
        total = probs if total is None else [[a + b for a, b in zip(x, y)] for x, y in zip(total, probs)]
    n_models = len(models.models)
    return [[v / n_models for v in pr] for pr in (total or [])]


def predict_probs(args, keep: set[str] | None = None) -> tuple[list[str], list[list[float]], list[str]]:
    """Như `predict` nhưng trả về (id câu, xác suất trung bình các model, tên nhãn); keep: chỉ các id này."""
    import torch
    runs = [Path(r) for r in args.runs]
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    models = load_models(runs, device=device, threads=args.threads, seg=args.seg)
    rows = []
    for sid in args.sessions:
        units = read_units(Path(args.raw), sid, "s", TEXT_FILES[args.text])
        texts = [clean_text(u.get("text") or "") for u in units]
        segs = [models.seg(t) for t in texts]
        comments = read_comments(Path(args.raw), sid) if models.n_cmt else []
        for i, u in enumerate(units):
            mid = (u["start"] + u["end"]) / 2
            if not texts[i] or (args.start is not None and mid < args.start) or (args.end is not None and mid > args.end):
                continue
            if keep is not None and f"{sid}/{u['utt_id']}" not in keep:
                continue
            rows.append({"id": f"{sid}/{u['utt_id']}", "seg": segs[i], "prev": segs[max(0, i - CTX):i],
                         "next": segs[i + 1:i + 1 + CTX],
                         "cmt": [models.seg(c) for c in comments_near(comments, u["start"], u["end"], CMT_WINDOW, CMT_MAX)]})
    if not rows:
        return [], [], []
    print(f"phase.py {VERSION} predict | {models.device} | {len(rows)} sentences from {len(args.sessions)} session(s) | "
          f"{len(runs)} model(s), context {models.n_prev} before / {models.n_next} after", flush=True)
    t0 = time.time()
    probs = predict_rows(models, rows, batch_size=args.batch_size)
    print(f"  predicted {len(rows)} rows in {time.time() - t0:.1f}s", flush=True)
    return [x["id"] for x in rows], probs, models.labels


# ---------------------------------------------------------------- pack

def cmd_regroup(args) -> None:
    src, out = Path(args.data), Path(args.out)
    if args.group not in GROUPS:
        sys.exit(f"--group {args.group}: chỉ có {', '.join(GROUPS)}")
    g = GROUPS[args.group]
    info = json.loads((src / "split.json").read_text(encoding="utf-8"))
    if info.get("phases"):
        sys.exit(f"{src} đã là bản gộp ({info['phases']}), hãy regroup từ split 7 pha")
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for k in SPLITS:
        rows = [json.loads(x) for x in (src / f"{k}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        for r in rows:
            r["phase7"], r["phase"] = r["phase"], g[r["phase"]]
        (out / f"{k}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        counts[k] = dict(collections.Counter(r["phase"] for r in rows))
    info.update(phases=group_labels(args.group), group=args.group, group_map=g, counts=counts,
                regrouped_from=rel(src), version=VERSION)
    (out / "split.json").write_text(json.dumps(info, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{out}: {info['phases']} | " + " | ".join(f"{k} {sum(v.values())}: {v}" for k, v in counts.items()))


def cmd_pack(args) -> None:
    data = Path(args.data).resolve()
    if not (data / "split.json").exists():
        sys.exit(f"{data} chưa có split.json: chạy prepare trước")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    inside = f"data/phase/{data.name}"  # notebook tìm dữ liệu ở <gốc dataset>/data/phase/<tên>
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in PACK_CODE:
            z.write(ROOT / name, name)
        for path in sorted(data.iterdir()):
            if path.is_file():
                z.write(path, f"{inside}/{path.name}")
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB), code {VERSION}, dữ liệu {inside}")
    print("Kaggle: Datasets → New Dataset (lần sau: New Version) → upload file zip này; trong notebook "
          "panel Input → Add Input → chọn dataset (đổi sang version mới nhất nếu vừa cập nhật).")


# ---------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="ghép câu + nhãn, chia train/dev/test theo shop")
    p.add_argument("--labels", nargs="+", default=[str(LABELS)],
                   help="thư mục / file / glob nhãn JSON (mặc định data/labels/json; nháp cũ: data/labels/cu/silver)")
    p.add_argument("--raw", default=str(RAW), help="thư mục phiên có sentences.json / transcript.json")
    p.add_argument("--text", default="", choices=list(TEXT_FILES),
                   help="bộ chữ của câu s…: '' = PhoWhisper (sentences.json), gip = Gipformer (sentences_gip.json, 21/11)")
    p.add_argument("--batches", default=str(BATCHES), help="model/batches.csv (shop_group, category)")
    p.add_argument("--test-shops", default="", help="shop_group vào test, cách nhau bằng dấu phẩy (nhóm chưa chốt)")
    p.add_argument("--dev-shops", default="auto", help="shop_group vào dev; 'auto' = tự chọn khoảng --dev-frac số câu")
    p.add_argument("--dev-frac", type=float, default=0.15)
    p.add_argument("--train-only-shops", default=TRAIN_ONLY, help="shop không bao giờ vào test hay dev")
    p.add_argument("--allow-draft-test", action="store_true",
                   help="cho nhãn nháp vào test: CHỈ để thử pipeline khi chưa có nhãn người")
    p.add_argument("--seg", default=SEGMENTER, choices=["underthesea", "none"], help="công cụ tách từ")
    p.add_argument("--cmt-window", type=float, default=CMT_WINDOW,
                   help="giây trước đầu câu để lấy comment người xem (tối đa CMT_MAX comment gần nhất)")
    p.add_argument("--seed", type=int, default=363)
    p.add_argument("--out", default=str(OUT))
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("train", help="fine-tune PhoBERT (GPU)")
    p.add_argument("data", help="thư mục prepare ghi ra")
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="vinai/phobert-base-v2")
    p.add_argument("--prev", type=int, default=2, help="số câu trước làm ngữ cảnh")
    p.add_argument("--next", type=int, default=2,
                   help="số câu sau làm ngữ cảnh (lúc chạy live phải đợi thêm chừng đó câu mới ra pha)")
    p.add_argument("--cmt", type=int, default=0,
                   help="số comment người xem gần nhất (trong cmt_window giây trước câu) đưa vào đầu vào; 0 = không")
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--warmup", type=float, default=0.1, help="tỉ lệ số bước tăng dần lr")
    p.add_argument("--patience", type=int, default=2, help="dừng khi dev macro-F1 không tăng chừng này epoch")
    p.add_argument("--select", default="best", choices=["best", "last"],
                   help="best: giữ epoch dev macro-F1 cao nhất, dừng sớm; last: train đủ --epochs, giữ epoch cuối "
                        "(dev nhỏ, nhiễu thì chọn epoch theo dev cũng là may rủi)")
    p.add_argument("--train-frac", type=float, default=1.0,
                   help="chỉ lấy chừng này phần số câu train, theo trọn phiên (learning curve); dev, test giữ nguyên")
    p.add_argument("--class-weight", default="sqrt", choices=["sqrt", "inv", "none"],
                   help="trọng số lớp trong loss (DEMO chỉ ~4%% số câu)")
    p.add_argument("--drop-unsure", action="store_true", help="bỏ câu unsure khỏi train")
    p.add_argument("--holdout-shops", default="",
                   help="shop train (cách nhau dấu phẩy) bỏ khỏi train và dự đoán ra pred_oof.jsonl (stacking, 25/11)")
    p.add_argument("--limit", type=int, default=0, help="chỉ lấy chừng này câu train (dev, test 1/4) để chạy thử")
    p.add_argument("--no-save", action="store_true", help="không lưu model (~540 MB)")
    p.add_argument("--save-fp16", action="store_true", help="lưu trọng số fp16 (~270 MB), dự đoán đã ghi trước khi đổi")
    p.add_argument("--no-fp16", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--bootstrap", type=int, default=1000, help="số lần lấy mẫu lại cho khoảng tin cậy (0 = bỏ)")
    p.add_argument("--seed", type=int, default=363)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("eval", help="báo cáo từ file dự đoán (không cần torch)")
    p.add_argument("data")
    p.add_argument("--pred", action="append", default=[], help="pred_<tập>.jsonl do train ghi; lặp lại để so nhiều model")
    p.add_argument("--split", choices=["dev", "test"], help="mặc định test, test trống thì dev")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--out", help="ghi report.txt / report.json vào đây")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("predict", help="xác suất pha cho phiên bất kỳ bằng model đã train (CPU được, 25/11)")
    p.add_argument("--runs", nargs="+", required=True, help="thư mục lần train có config.json + model/ (nhiều = trung bình)")
    p.add_argument("--sessions", nargs="+", required=True, help="stream_id trong --raw")
    p.add_argument("--raw", default=str(RAW))
    p.add_argument("--text", default="", choices=list(TEXT_FILES))
    p.add_argument("--start", type=float, help="chỉ câu có giữa câu từ giây này")
    p.add_argument("--end", type=float)
    p.add_argument("--seg", default=SEGMENTER, choices=["underthesea", "none"])
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--threads", type=int, default=0, help="số luồng CPU cho torch (0 = mặc định)")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--out", required=True, help="file jsonl: id, pred, probs (trung bình các model)")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("pack", help="đóng zip code + dữ liệu cho Kaggle")
    p.add_argument("data", nargs="?", default=str(OUT))
    p.add_argument("--out", default=str(HANDOFF))
    p.set_defaults(func=cmd_pack)

    p = sub.add_parser("regroup", help="đổi nhãn 7 pha của một split sang nhóm (vd 3 nhóm), giữ nguyên câu và cách chia")
    p.add_argument("data", nargs="?", default=str(OUT))
    p.add_argument("--group", default="3")
    p.add_argument("--out", default=str(OUT.parent / "split_g3"))
    p.set_defaults(func=cmd_regroup)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
