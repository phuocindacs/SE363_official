"""PhoBERT + LightGBM cho pha 3 nhóm (stacking, 25/11).

    python model/stack.py cv   --run 20261125_xxxx      # chọn bộ đặc trưng, số vòng trên train + dev (CV bỏ từng shop)
    python model/stack.py test --run 20261125_xxxx --set F --rounds 200   # train cả train + dev, chấm test MỘT lần
    python model/stack.py check --run 20261125_xxxx --set F --rounds 200  # hơn đều không: từng shop CV, từng cửa sổ test
    python model/stack.py save  --run 20261125_xxxx --set F --rounds 200  # lưu model cho pipeline (model/stack_g3.*)

Đầu vào:
- `data/phase/split_g3` (câu, nhãn 3 nhóm, chia train/dev/test theo shop như lần 13/11);
- `data/phase_runs/<run>/runs/g3oof_f*/`: 5 lần PhoBERT 3 nhóm, mỗi lần bỏ một phần shop train ra
  (`phase.py train --holdout-shops`, notebook `kaggle_phase.ipynb`). `pred_oof.jsonl` cho mỗi câu train xác suất từ
  một model chưa thấy shop của nó; câu dev và test lấy trung bình 5 model (cũng chưa thấy các shop đó).

LightGBM học trên xác suất PhoBERT + những thứ PhoBERT không thấy. Bộ đặc trưng cộng dồn:
  A  xác suất PhoBERT của câu
  B  + xác suất 3 câu trước, 3 câu sau, trung bình các câu trước trong cửa sổ
  C  + chữ: số từ, độ dài, tốc độ nói, có số, từ giá, từ kêu chốt, từ hỏi đáp, dấu hỏi
  D  + comment: số comment 30s / 60s trước câu và trong câu, cách comment gần nhất, comment có dấu hỏi
  E  + ghim: cách lần đổi ghim gần nhất, số lần đổi ghim trong 2 phút trước
  F  + vị trí trong món do Gemini 3 Flash tách (không dùng nhãn món): trong món không, cách đầu / cuối đoạn món,
       vị trí tương đối, đoạn quay lại món cũ. Cửa sổ không có kết quả tách món (phiên chỉ học pha) để trống.
Mọi đặc trưng chỉ dùng thông tin có trước hay trong câu, trừ 3 câu sau (PhoBERT ctx2 cũng đọc 2 câu sau) và vị trí
trong món (có sau khi bán xong món, đúng lúc pipeline chốt highlight và thẻ).

Thêm `--gem data/phase/gemini_pha` (25/12) thì có thêm bộ G: pha Gemini 3 Flash đọc cho câu, 2 câu trước và 2 câu sau
(`model/doc_pha.py`). Model lưu ở model/stack_g3_gem.*, chỉ dùng khi bật LIVECLIP_PHASE_LLM=1.

Chọn trên train: CV bỏ từng shop ra trên train + dev (12 shop), macro-F1 gộp mọi câu, so với PhoBERT (argmax) trên
cùng câu, khoảng tin cậy theo phiên. Test chạy một lần với bộ và số vòng đã chọn; mốc so sánh là trung bình 5 model
PhoBERT trên test (cùng đầu vào). Kết quả ghi vào data/phase_runs/<run>/stack/.
"""
import argparse
import bisect
import collections
import json
import math
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "pipeline"))
import phase  # noqa: E402

SPLIT = ROOT / "data" / "phase" / "split_g3"
RUNS = ROOT / "data" / "phase_runs"
SEG = ROOT / "data" / "llm" / "google-gemini-3-flash-preview" / "seg_v2c_t0_c300_split240"
PROCESSED = ROOT / "data" / "processed" / "labels"
SETS = "ABCDEF"

NUM = re.compile(r"\d")
PRICE = re.compile(r"\b(giá|k|nghìn|ngàn|triệu|tr|trăm|củ|xu|đồng|sale|giảm|off)\b", re.I)
CTA = re.compile(r"\b(chốt|giỏ|mã|đặt|đơn|voucher|freeship|ưu đãi|deal|link|bấm|nhấn|săn|mua)\b", re.I)
QA = re.compile(r"\b(hỏi|ơi|inbox|được không|có không|bao nhiêu|sao|nhé|ạ)\b", re.I)


# ---------------------------------------------------------------- dữ liệu

def read_probs(run: Path) -> dict[str, list[float]]:
    """id câu → xác suất PhoBERT: câu train từ pred_oof (mỗi câu đúng một lần), dev/test trung bình 5 model."""
    folds = sorted((run / "runs").glob("g3oof_f*"))
    if not folds:
        sys.exit(f"No g3oof_f* runs in {run / 'runs'}")
    out, acc = {}, collections.defaultdict(list)
    for f in folds:
        for line in (f / "pred_oof.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["id"] in out:
                sys.exit(f"{r['id']} appears in two out-of-fold files")
            out[r["id"]] = r["probs"]
        for k in ("dev", "test"):
            for line in (f / f"pred_{k}.jsonl").read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                acc[r["id"]].append(r["probs"])
    n = len(folds)
    for i, ps in acc.items():
        if len(ps) != n:
            sys.exit(f"{i}: {len(ps)}/{n} fold predictions")
        out[i] = [sum(p[c] for p in ps) / n for c in range(len(ps[0]))]
    print(f"PhoBERT probs: {len(folds)} folds, {len(out)} sentences")
    return out


def seg_info(utts: list[dict], labels: list) -> dict[str, tuple]:
    """utt_id → (món, đầu đoạn, cuối đoạn, đoạn thứ mấy của món, tổng giây của món) từ nhãn món từng câu của LLM tách
    món (`labels` của segment.py, trước khi gộp đoạn ngắn). utts xếp theo giờ, cùng độ dài với labels."""
    if len(labels) != len(utts):
        sys.exit(f"{len(labels)} segment labels vs {len(utts)} sentences")
    runs, i = [], 0  # các đoạn liền nhau cùng món
    while i < len(utts):
        j = i
        while j + 1 < len(utts) and labels[j + 1] == labels[i]:
            j += 1
        runs.append((labels[i], i, j))
        i = j + 1
    seen, total = collections.Counter(), collections.Counter()
    for lab, a, b in runs:
        if lab is not None:
            total[lab] += utts[b]["end"] - utts[a]["start"]
    out = {}
    for lab, a, b in runs:
        if lab is not None:
            seen[lab] += 1
        for k in range(a, b + 1):
            out[utts[k]["utt_id"]] = (lab, utts[a]["start"], utts[b]["end"], seen[lab], total[lab])
    return out


def seg_labels(unit: str) -> dict[str, tuple]:
    """seg_info theo kết quả tách món Gemini đã lưu của cửa sổ nhãn; rỗng nếu cửa sổ chưa tách món."""
    name = unit.replace("#w", "__w")
    f, doc_f = SEG / f"{name}.json", PROCESSED / f"{name}.json"
    if not f.exists() or not doc_f.exists():
        return {}
    utts = sorted(json.loads(doc_f.read_text(encoding="utf-8"))["utterances"], key=lambda u: u["start"])
    return seg_info(utts, json.loads(f.read_text(encoding="utf-8"))["labels"])


def session_signals(sid: str) -> tuple[list[tuple[float, str]], list[float]]:
    """Comment (giờ, chữ) và các lúc đổi ghim của phiên."""
    from tien_ich import pin_changes_g
    return phase.read_comments(phase.RAW, sid), [t for t, _ in pin_changes_g(phase.RAW / sid)]


def unit_features(rs: list[dict], probs: dict[str, list[float]], cm: list[tuple[float, str]], pn: list[float],
                  sg: dict[str, tuple]) -> list[dict]:
    """Đặc trưng A–F cho các câu của một cửa sổ, xếp theo giờ. Mỗi câu cần id, utt_id, start, end, text và có
    xác suất PhoBERT trong probs. Dùng chung cho train (build) và pipeline/run_session.py."""
    cm_t = [t for t, _ in cm]
    run_sum = [0.0, 0.0, 0.0]
    out = []
    for i, r in enumerate(rs):
        p = probs[r["id"]]
        f = {"id": r["id"]}
        # A
        for c in range(3):
            f[f"A_p{c}"] = p[c]
        # B
        for d in (-3, -2, -1, 1, 2, 3):
            q = probs[rs[i + d]["id"]] if 0 <= i + d < len(rs) else [math.nan] * 3
            for c in range(3):
                f[f"B_p{c}_{d:+d}"] = q[c]
        for c in range(3):
            f[f"B_mean{c}"] = run_sum[c] / i if i else math.nan
            run_sum[c] += p[c]
        f["B_pos"] = r["start"] - rs[0]["start"]
        # C
        text = r.get("text") or ""
        words = len(text.split())
        dur = max(r["end"] - r["start"], 0.1)
        f.update(C_words=words, C_dur=dur, C_rate=words / dur, C_num=int(bool(NUM.search(text))),
                 C_price=len(PRICE.findall(text)), C_cta=len(CTA.findall(text)), C_qa=len(QA.findall(text)),
                 C_q=int("?" in text))
        # D
        s, e = r["start"], r["end"]
        lo30, lo60 = bisect.bisect_left(cm_t, s - 30), bisect.bisect_left(cm_t, s - 60)
        at, hi = bisect.bisect_left(cm_t, s), bisect.bisect_right(cm_t, e)
        f.update(D_c30=at - lo30, D_c60=at - lo60, D_in=hi - at,
                 D_since=min(s - cm_t[hi - 1], 600) if hi else 600,
                 D_q30=int(any("?" in t for _, t in cm[lo30:hi])))
        # E
        k = bisect.bisect_right(pn, s)
        f.update(E_since=min(s - pn[k - 1], 1800) if k else 1800,
                 E_n120=k - bisect.bisect_left(pn, s - 120))
        # F
        if sg and r["utt_id"] in sg:
            lab, a, b, nth, total = sg[r["utt_id"]]
            inside = lab is not None
            f.update(F_in=int(inside), F_since=s - a, F_until=b - e, F_rel=(s - a) / max(b - a, 1),
                     F_run=b - a, F_nth=nth if inside else 0, F_total=total if inside else 0)
        else:
            f.update(F_in=math.nan, F_since=math.nan, F_until=math.nan, F_rel=math.nan, F_run=math.nan,
                     F_nth=math.nan, F_total=math.nan)
        out.append(f)
    return out


def build(data: dict[str, list[dict]], probs: dict[str, list[float]]) -> tuple[list[dict], list[str]]:
    """Mỗi câu một dict đặc trưng (+ id, phần, shop, phiên, nhãn); trả về cả tên đặc trưng theo bộ A–F."""
    rows = [dict(r, part=k) for k in ("train", "dev", "test") for r in data[k] if r["id"] in probs]
    missing = sum(len(data[k]) for k in ("train", "dev", "test")) - len(rows)
    if missing:
        print(f"! {missing} sentences without PhoBERT probs are left out")
    by_unit = collections.defaultdict(list)
    for r in rows:
        by_unit[r["unit"]].append(r)
    signals = {}
    out = []
    for unit, rs in by_unit.items():
        rs.sort(key=lambda r: r["start"])
        sid = rs[0]["stream_id"]
        if sid not in signals:
            signals[sid] = session_signals(sid)
        for r, f in zip(rs, unit_features(rs, probs, *signals[sid], seg_labels(unit))):
            out.append({"id": r["id"], "part": r["part"], "shop": r["shop"], "stream_id": r["stream_id"],
                        "unit": unit, "phase": r["phase"], **f})
    names = [k for k in out[0] if k[:2] in {f"{x}_" for x in SETS}]
    covered = sum(1 for f in out if not math.isnan(f["F_in"]))
    print(f"Features: {len(out)} sentences, {len(names)} features; segmentation covers {covered} sentences "
          f"({sum(1 for f in out if f['part'] == 'test' and not math.isnan(f['F_in']))}/"
          f"{sum(1 for f in out if f['part'] == 'test')} test)")
    return out, names


def cols(names: list[str], upto: str) -> list[str]:
    keep = SETS[:SETS.index(upto) + 1] + "G"  # G chỉ có khi chạy với --gem
    return [n for n in names if n[0] in keep]


# ---------------------------------------------------------------- model

PARAMS = {"objective": "multiclass", "num_class": 3, "learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 40,
          "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0, "verbose": -1,
          "seed": 363, "num_threads": 4}


def weights(y: list[int]) -> list[float]:
    """Trọng số lớp căn bậc hai nghịch tần suất, như PhoBERT (`--class-weight sqrt`)."""
    n = collections.Counter(y)
    w = {c: (len(y) / (3 * n[c])) ** 0.5 for c in n}
    return [w[c] for c in y]


def fit_predict(train: list[dict], other: list[dict], feats: list[str], rounds: int, keep: list | None = None):
    import lightgbm as lgb
    import numpy as np
    lab = {p: i for i, p in enumerate(phase.PHASES)}
    x = np.array([[f[c] for c in feats] for f in train], dtype=float)
    y = [lab[f["phase"]] for f in train]
    booster = lgb.train(PARAMS, lgb.Dataset(x, y, weight=weights(y)), num_boost_round=rounds)
    if keep is not None:
        keep.append(booster)
    return booster.predict(np.array([[f[c] for c in feats] for f in other], dtype=float)).tolist()


def argmax(p: list[float]) -> str:
    return phase.PHASES[max(range(len(p)), key=p.__getitem__)]


def macro(rows: list[dict], pred: list[str]) -> float:
    return phase.macro([r["phase"] for r in rows], pred)


def boot_diff(rows: list[dict], a: list[str], b: list[str], n: int = 1000) -> tuple[float, float]:
    """Khoảng tin cậy 95% của macro-F1(a) − macro-F1(b), lấy mẫu lại theo phiên."""
    groups = collections.defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["stream_id"]].append(i)
    keys, rng, diffs = sorted(groups), random.Random(363), []
    for _ in range(n):
        idx = [i for k in (rng.choice(keys) for _ in keys) for i in groups[k]]
        g = [rows[i]["phase"] for i in idx]
        diffs.append(phase.macro(g, [a[i] for i in idx]) - phase.macro(g, [b[i] for i in idx]))
    diffs.sort()
    return diffs[int(0.025 * n)], diffs[int(0.975 * n) - 1]


def per_class(rows: list[dict], pred: list[str]) -> str:
    s = phase.scores([r["phase"] for r in rows], pred, phase.PHASES)
    return " ".join(f"{k} {v['f1']:.3f}" for k, v in s["per"].items())


# ---------------------------------------------------------------- lệnh

def load(run_name: str, gem: Path | None = None):
    run = Path(run_name) if Path(run_name).is_absolute() else RUNS / run_name
    data = phase.read_split(SPLIT)
    if phase.PHASES != ["BAN", "GIA_CHOT", "KHAC"]:
        sys.exit(f"{SPLIT} is not the 3-group split: {phase.PHASES}")
    feats, names = build(data, read_probs(run))
    if gem:
        import doc_pha
        labels, by_unit = doc_pha.load_labels(Path(gem)), collections.defaultdict(list)
        for f in feats:  # build xếp câu theo giờ trong từng cửa sổ
            by_unit[f["unit"]].append(f)
        for fs in by_unit.values():
            doc_pha.add_features(fs, labels)
        names = names + doc_pha.FEATURES
        print(f"Gemini phases: {sum(f['id'] in labels for f in feats)}/{len(feats)} sentences")
    out = run / "stack"
    out.mkdir(parents=True, exist_ok=True)
    return feats, names, out


def cmd_cv(args) -> None:
    feats, names, out = load(args.run, getattr(args, "gem", None))
    rows = [f for f in feats if f["part"] in ("train", "dev")]
    shops = sorted({f["shop"] for f in rows})
    base = [argmax([f["A_p0"], f["A_p1"], f["A_p2"]]) for f in rows]
    lines = [f"== Stacking CV (leave one shop out, {len(shops)} shops, {len(rows)} sentences train + dev), run {args.run}",
             f"PhoBERT out-of-fold argmax: macro-F1 {macro(rows, base):.3f} | {per_class(rows, base)}", "",
             "| set | rounds | features | macro-F1 | minus PhoBERT [95% CI by session] | per class |", "|---|---|---|---|---|---|"]
    print("\n".join(lines), flush=True)
    best = None
    for s in args.sets:
        fs = cols(names, s)
        for rounds in args.rounds:
            probs = [None] * len(rows)
            for shop in shops:
                tr = [f for f in rows if f["shop"] != shop]
                idx = [i for i, f in enumerate(rows) if f["shop"] == shop]
                for i, p in zip(idx, fit_predict(tr, [rows[i] for i in idx], fs, rounds)):
                    probs[i] = p
            pred = [argmax(p) for p in probs]
            m = macro(rows, pred)
            lo, hi = boot_diff(rows, pred, base, args.bootstrap)
            line = (f"| {s} | {rounds} | {len(fs)} | {m:.3f} | {m - macro(rows, base):+.3f} [{lo:+.3f}, {hi:+.3f}] "
                    f"| {per_class(rows, pred)} |")
            print(line, flush=True)
            lines.append(line)
            if best is None or m > best[0]:
                best = (m, s, rounds)
    lines += ["", f"Best on train CV: set {best[1]}, {best[2]} rounds, macro-F1 {best[0]:.3f}"]
    print(lines[-1])
    (out / "cv.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> {out / 'cv.md'}")


def cmd_test(args) -> None:
    feats, names, out = load(args.run, getattr(args, "gem", None))
    train = [f for f in feats if f["part"] in ("train", "dev")]
    test = [f for f in feats if f["part"] == "test"]
    fs = cols(names, args.set)
    boosters = []
    probs = fit_predict(train, test, fs, args.rounds, boosters)
    pred = [argmax(p) for p in probs]
    base = [argmax([f["A_p0"], f["A_p1"], f["A_p2"]]) for f in test]
    lo, hi = boot_diff(test, pred, base, args.bootstrap)
    gain = dict(zip(fs, boosters[0].feature_importance("gain")))
    total = sum(gain.values()) or 1
    by_set = {x: sum(v for k, v in gain.items() if k[0] == x) / total for x in SETS[:SETS.index(args.set) + 1]}
    top = sorted(gain.items(), key=lambda kv: -kv[1])[:12]
    ref = {}  # mốc phụ: PhoBERT train trên cả train (lần 24/11), cùng câu test
    for f in sorted((RUNS / args.ref_run / "runs").glob("g3ctx2_s*/pred_test.jsonl")) if args.ref_run else []:
        ref[f.parent.name] = {json.loads(x)["id"]: json.loads(x)["pred"] for x in f.read_text(encoding="utf-8").splitlines()}
    lines = [f"== Stacking TEST (run once), run {args.run}, set {args.set}, {args.rounds} rounds, {len(fs)} features, "
             f"trained on {len(train)} train + dev sentences, {len(test)} test sentences",
             f"PhoBERT, mean of 5 fold models: macro-F1 {macro(test, base):.3f} | {per_class(test, base)}",
             f"PhoBERT + LightGBM:             macro-F1 {macro(test, pred):.3f} | {per_class(test, pred)}",
             f"difference {macro(test, pred) - macro(test, base):+.3f} [95% CI by session {lo:+.3f}, {hi:+.3f}]"]
    for name, m in ref.items():
        r = [m[f["id"]] for f in test]
        a, b = boot_diff(test, pred, r, args.bootstrap)
        lines.append(f"vs PhoBERT on full train {args.ref_run}/{name}: {macro(test, r):.3f} | {per_class(test, r)} | "
                     f"stack minus it {macro(test, pred) - macro(test, r):+.3f} [{a:+.3f}, {b:+.3f}]")
    lines += ["", "Share of LightGBM split gain by feature set (final model, no extra test run): "
              + ", ".join(f"{k} {v:.0%}" for k, v in by_set.items()),
              "Top features by gain: " + ", ".join(f"{k} {v / total:.0%}" for k, v in top)]
    print("\n".join(lines))
    (out / f"test_{args.set}_{args.rounds}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (out / f"pred_test_stack_{args.set}_{args.rounds}.jsonl").open("w", encoding="utf-8") as fo:
        for f, p, lab in zip(test, probs, pred):
            fo.write(json.dumps({"id": f["id"], "phase": f["phase"], "pred": lab,
                                 "probs": [round(x, 4) for x in p]}, ensure_ascii=False) + "\n")
    with (out / "pred_test_phobert_folds.jsonl").open("w", encoding="utf-8") as fo:
        for f, lab in zip(test, base):
            fo.write(json.dumps({"id": f["id"], "phase": f["phase"], "pred": lab,
                                 "probs": [round(f[f"A_p{c}"], 4) for c in range(3)]}, ensure_ascii=False) + "\n")
    print(f"-> {out}")


MODEL = HERE / "stack_g3.json"  # model dùng trong pipeline: stack_g3.txt (LightGBM) + stack_g3.json (bộ đặc trưng)
GEM_MODEL = HERE / "stack_g3_gem.json"  # 25/12: có thêm bộ G (--gem)


def cmd_save(args) -> None:
    """Train model cuối trên cả train + dev (giống `test`), lưu cho pipeline, và ghi dự đoán test dạng pred_*.jsonl
    (runs/stack<bộ><vòng>_s1/) để highlight/chon_hl.py đọc như một lần chạy PhoBERT."""
    feats, names, out = load(args.run, getattr(args, "gem", None))
    train = [f for f in feats if f["part"] in ("train", "dev")]
    test = [f for f in feats if f["part"] == "test"]
    fs = cols(names, args.set)
    boosters = []
    probs = fit_predict(train, test, fs, args.rounds, boosters)
    # 8/12: --out ghi ra chỗ khác (DAG Airflow offline_train_phase lưu bản ứng viên trong thư mục lần chạy, không đè
    # model/stack_g3.* đang chạy; bật bằng stream/registry.py activate)
    gem = getattr(args, "gem", None)
    dest = Path(args.out).resolve() if getattr(args, "out", None) else GEM_MODEL if gem else MODEL
    dest.parent.mkdir(parents=True, exist_ok=True)
    boosters[0].save_model(str(dest.with_suffix(".txt")))
    meta = {"run": args.run, "set": args.set, "rounds": args.rounds, "features": fs, "phases": phase.PHASES,
            "params": PARAMS, "trained_on": len(train), "phobert": "mean of runs/g3oof_f*", "segmentation": SEG.name,
            "split": SPLIT.relative_to(ROOT).as_posix() if SPLIT.is_relative_to(ROOT) else str(SPLIT)}
    if gem:
        meta["gemini"] = "model/doc_pha.py"
    dest.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    d = RUNS / args.run / "runs" / f"stack{args.set}{args.rounds}{'gem' if gem else ''}_s1"
    d.mkdir(parents=True, exist_ok=True)
    with (d / "pred_test.jsonl").open("w", encoding="utf-8") as fo:
        for f, p in zip(test, probs):
            fo.write(json.dumps({"id": f["id"], "phase": f["phase"], "pred": argmax(p),
                                 "probs": [round(x, 4) for x in p]}, ensure_ascii=False) + "\n")
    print(f"Saved {dest.with_suffix('.txt')} + {dest.name} ({len(fs)} features, {args.rounds} "
          f"rounds, {len(train)} sentences); test predictions -> {d.relative_to(ROOT)}")


def load_model(path: Path = MODEL):
    import lightgbm as lgb
    meta = json.loads(path.read_text(encoding="utf-8"))
    return lgb.Booster(model_file=str(path.with_suffix(".txt"))), meta


def predict_unit(model, rs: list[dict], probs: dict[str, list[float]], sid: str, sg: dict[str, tuple]
                 ) -> dict[str, list[float]]:
    """Xác suất 3 nhóm của PhoBERT + LightGBM cho các câu rs (xếp theo giờ, mỗi câu có xác suất PhoBERT)."""
    import numpy as np
    booster, meta = model
    feats = unit_features(rs, probs, *session_signals(sid), sg)
    x = np.array([[f[c] for c in meta["features"]] for f in feats], dtype=float)
    return {f["id"]: p for f, p in zip(feats, booster.predict(x).tolist())}


def cmd_source(args) -> None:
    """Chọn trên dev (25/11): lúc chạy phiên mới dùng xác suất của 1 PhoBERT train cả train (rẻ, 1 lần chạy) thay cho
    trung bình 5 model bỏ shop (LightGBM học trên loại này) có được không. LightGBM học lại CHỈ trên train, chấm dev."""
    run = RUNS / args.run
    data = phase.read_split(SPLIT)
    folds = read_probs(run)
    one = {}
    for line in (RUNS / args.full_run / "runs" / args.full_cfg / "pred_dev.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        one[r["id"]] = r["probs"]
    train_ids = {r["id"] for r in data["train"]}
    variants = {"5 fold models": folds, f"1 model {args.full_run}/{args.full_cfg}":
                {**{k: v for k, v in folds.items() if k in train_ids}, **one}}
    lines = [f"== Probability source for new sessions, chosen on DEV (LightGBM set {args.set}, {args.rounds} rounds, "
             f"trained on train only)", ""]
    preds = {}
    for name, probs in variants.items():
        feats, names = build(data, probs)
        tr = [f for f in feats if f["part"] == "train"]
        dev = sorted([f for f in feats if f["part"] == "dev"], key=lambda f: f["id"])
        pred = [argmax(p) for p in fit_predict(tr, dev, cols(names, args.set), args.rounds)]
        base = [argmax([f["A_p0"], f["A_p1"], f["A_p2"]]) for f in dev]
        preds[name] = (dev, pred)
        lines.append(f"{name}: PhoBERT {macro(dev, base):.3f} | stack {macro(dev, pred):.3f} ({len(dev)} dev sentences) "
                     f"| stack per class {per_class(dev, pred)}")
    (d1, p1), (d2, p2) = preds.values()
    assert [f["id"] for f in d1] == [f["id"] for f in d2]
    lo, hi = boot_diff(d1, p2, p1, 1000)
    lines.append(f"stack with 1 model minus stack with 5 models: {macro(d1, p2) - macro(d1, p1):+.3f} "
                 f"[95% CI by session {lo:+.3f}, {hi:+.3f}]")
    text = "\n".join(lines)
    print(text)
    (run / "stack" / "source_dev.md").write_text(text + "\n", encoding="utf-8")


def sign_p(wins: int, losses: int) -> float:
    """p hai phía của kiểm dấu (hoà bỏ)."""
    n = wins + losses
    k = min(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def cmd_check(args) -> None:
    """Có hơn đều không: từng shop trong CV (train + dev) và từng cửa sổ test (từ file dự đoán đã ghi, không chạy
    lại test)."""
    feats, names, out = load(args.run, getattr(args, "gem", None))
    rows = [f for f in feats if f["part"] in ("train", "dev")]
    fs = cols(names, args.set)
    lines = [f"== Check set {args.set}, {args.rounds} rounds, run {args.run}", "",
             "### CV, leave one shop out (train + dev)", "",
             "| shop | sentences | PhoBERT | stack | diff |", "|---|---|---|---|---|"]
    wins = losses = 0
    for shop in sorted({f["shop"] for f in rows}):
        te = [f for f in rows if f["shop"] == shop]
        pred = [argmax(p) for p in fit_predict([f for f in rows if f["shop"] != shop], te, fs, args.rounds)]
        base = [argmax([f["A_p0"], f["A_p1"], f["A_p2"]]) for f in te]
        a, b = macro(te, base), macro(te, pred)
        wins, losses = wins + (b > a), losses + (b < a)
        lines.append(f"| {shop} | {len(te)} | {a:.3f} | {b:.3f} | {b - a:+.3f} |")
    lines += ["", f"stack better in {wins} shops, worse in {losses} (sign test p {sign_p(wins, losses):.2f})", ""]
    test = {f["id"]: f for f in feats if f["part"] == "test"}
    def read(path: Path) -> dict[str, str]:
        return {json.loads(x)["id"]: json.loads(x)["pred"] for x in path.read_text(encoding="utf-8").splitlines()}
    st = read(out / f"pred_test_stack_{args.set}_{args.rounds}.jsonl")
    fo = read(out / "pred_test_phobert_folds.jsonl")
    full = read(RUNS / args.ref_run / "runs" / "g3ctx2_s1" / "pred_test.jsonl")
    lines += ["### Test, per session (both windows; predictions already written by `test`, no new run)", "",
              "| session | sentences | PhoBERT full train s1 | PhoBERT 5 folds | stack | stack − 5 folds |",
              "|---|---|---|---|---|---|"]
    by_unit = collections.defaultdict(list)
    for i, f in test.items():
        by_unit[i.rsplit("/", 1)[0]].append(f)
    wins = losses = 0
    for unit in sorted(by_unit):
        rs = by_unit[unit]
        m = [macro(rs, [d[f["id"]] for f in rs]) for d in (full, fo, st)]
        wins, losses = wins + (m[2] > m[1]), losses + (m[2] < m[1])
        lines.append(f"| {unit} | {len(rs)} | {m[0]:.3f} | {m[1]:.3f} | {m[2]:.3f} | {m[2] - m[1]:+.3f} |")
    lines += ["", f"stack better in {wins} test sessions, worse in {losses} (sign test p {sign_p(wins, losses):.2f})"]
    text = "\n".join(lines)
    print(text)
    (out / f"check_{args.set}_{args.rounds}.md").write_text(text + "\n", encoding="utf-8")


def cmd_compare(args) -> None:
    """So hai file dự đoán test trên các câu chung (vd PhoBERT + LightGBM chữ Gipformer với chữ PhoWhisper)."""
    def read(path: str) -> dict:
        return {json.loads(x)["id"]: json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines()}
    a, b = read(args.a), read(args.b)
    ids = sorted(set(a) & set(b))
    rows = [{"phase": a[i]["phase"], "stream_id": i.rsplit("/", 1)[0].split("#")[0]} for i in ids]
    pa, pb = [a[i]["pred"] for i in ids], [b[i]["pred"] for i in ids]
    phase.PHASES = sorted({r["phase"] for r in rows})  # trước boot_diff: macro chấm theo bộ nhãn này
    lo, hi = boot_diff(rows, pa, pb, 1000)
    print(f"{len(ids)} common sentences | A {macro(rows, pa):.3f} ({per_class(rows, pa)}) | "
          f"B {macro(rows, pb):.3f} ({per_class(rows, pb)}) | A - B {macro(rows, pa) - macro(rows, pb):+.3f} "
          f"[95% CI by session {lo:+.3f}, {hi:+.3f}]")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="data/phase/split_g3",
                    help="dữ liệu 3 nhóm (đặt trước tên lệnh); chữ Gipformer: data/phase/split_gip_g3 (25/11)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("cv")
    p.add_argument("--run", required=True, help="thư mục trong data/phase_runs có runs/g3oof_f*")
    p.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    p.add_argument("--rounds", nargs="+", type=int, default=[100, 300])
    p.add_argument("--bootstrap", type=int, default=1000)
    p = sub.add_parser("test")
    p.add_argument("--run", required=True)
    p.add_argument("--set", required=True, choices=list(SETS))
    p.add_argument("--rounds", type=int, required=True)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--ref-run", default="20261124_0252", help="lần PhoBERT 3 nhóm train trên cả train, để so thêm")
    p = sub.add_parser("source")
    p.add_argument("--run", required=True)
    p.add_argument("--set", default="F", choices=list(SETS))
    p.add_argument("--rounds", type=int, default=50)
    p.add_argument("--full-run", default="20261124_0252")
    p.add_argument("--full-cfg", default="g3ctx2_s1")
    p = sub.add_parser("save")
    p.add_argument("--run", required=True)
    p.add_argument("--set", required=True, choices=list(SETS))
    p.add_argument("--rounds", type=int, required=True)
    p.add_argument("--out", help="ghi model (.json + .txt) ra đây thay cho model/stack_g3.* (bản ứng viên, 8/12)")
    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    p = sub.add_parser("check")
    p.add_argument("--run", required=True)
    p.add_argument("--set", required=True, choices=list(SETS))
    p.add_argument("--rounds", type=int, required=True)
    p.add_argument("--ref-run", default="20261124_0252")
    for name in ("cv", "test", "save", "check"):
        sub.choices[name].add_argument("--gem", type=Path,
                                       help="thư mục pha Gemini đọc (model/doc_pha.py run): thêm bộ G")
    args = ap.parse_args()
    global SPLIT
    SPLIT = ROOT / args.split if not Path(args.split).is_absolute() else Path(args.split)
    if args.cmd == "save" and not args.out and SPLIT.resolve() != (ROOT / "data" / "phase" / "split_g3").resolve():
        sys.exit("save writes the pipeline model (model/stack_g3.*): only for the PhoWhisper split")
    {"cv": cmd_cv, "test": cmd_test, "check": cmd_check, "save": cmd_save, "source": cmd_source, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
