"""
Đoạn pha từ dự đoán từng câu: đo độ vụn và làm mượt bằng Viterbi. Không cần GPU: dùng xác suất 7 pha `train`
đã ghi trong pred_dev.jsonl / pred_test.jsonl.

    python model/smooth.py data/phase/split data/phase_runs/<ngày>/runs/ctx2_s1 [runs/ctx2_s2 ...] [--out <thư mục>]

Đoạn pha = các câu liền nhau (trong cùng một cửa sổ gán) cùng pha. Model đoán từng câu riêng nên đoạn hay bị vụn
(INTRO, QA, INTRO...). Làm mượt: chọn chuỗi pha có điểm cao nhất
    Σ log p(pha | câu)  −  λ · [đổi pha]                           (kiểu "phạt")
    Σ log p(pha | câu)  +  w · log T(pha trước → pha sau)          (kiểu "chuyển"; T đếm trên nhãn train)
λ, w chọn trên dev (macro-F1 đoạn), rồi mới chấm test.

Số đo đoạn:
- số đoạn / cửa sổ, độ dài đoạn trung vị (giây);
- biên đoạn F1 ±5s, ±15s: giờ bắt đầu mỗi đoạn (trừ đoạn đầu cửa sổ), ghép một-một với biên của nhãn;
- đoạn khớp F1: đoạn đoán đúng pha và tIoU ≥ 0,5 với một đoạn của nhãn; macro theo pha.
"""

import argparse
import collections
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase  # noqa: E402

PHASES = phase.PHASES
PENALTIES = [0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6]
WEIGHTS = [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3]


def units(rows: list[dict], preds: dict[str, dict]) -> list[list[dict]]:
    """Gom câu theo cửa sổ gán, xếp theo giờ; gắn xác suất dự đoán."""
    groups = collections.defaultdict(list)
    for r in rows:
        if r["id"] in preds:
            groups[r["unit"]].append({**r, "probs": preds[r["id"]]["probs"]})
    return [sorted(g, key=lambda r: r["start"]) for _, g in sorted(groups.items())]


def segments(seq: list[dict], labels: list[str]) -> list[tuple[str, float, float]]:
    out = []
    for r, lab in zip(seq, labels):
        if out and out[-1][0] == lab:
            out[-1] = (lab, out[-1][1], r["end"])
        else:
            out.append((lab, r["start"], r["end"]))
    return out


def transitions(train: list[dict]) -> list[list[float]]:
    """log T[a][b] = log P(pha sau = b | pha trước = a) trên nhãn train, làm trơn cộng 1."""
    count = [[1.0] * len(PHASES) for _ in PHASES]
    for seq in units(train, {r["id"]: {"probs": None} for r in train}):
        for a, b in zip(seq, seq[1:]):
            count[PHASES.index(a["phase"])][PHASES.index(b["phase"])] += 1
    return [[math.log(c / sum(row)) for c in row] for row in count]


def viterbi(probs: list[list[float]], penalty: float = 0.0, logT=None, w: float = 0.0) -> list[str]:
    k = len(PHASES)
    emit = [[math.log(max(p, 1e-9)) for p in ps] for ps in probs]
    score, back = emit[0][:], []
    for e in emit[1:]:
        new, ptr = [], []
        for b in range(k):
            best, arg = -math.inf, 0
            for a in range(k):
                s = score[a] - (penalty if a != b else 0.0) + (w * logT[a][b] if logT else 0.0)
                if s > best:
                    best, arg = s, a
            new.append(best + e[b])
            ptr.append(arg)
        score, back = new, back + [ptr]
    i = max(range(k), key=lambda j: score[j])
    path = [i]
    for ptr in reversed(back):
        i = ptr[i]
        path.append(i)
    return [PHASES[j] for j in reversed(path)]


def match_boundaries(gold: list[float], pred: list[float], tol: float) -> int:
    pairs = sorted((abs(g - p), gi, pi) for gi, g in enumerate(gold) for pi, p in enumerate(pred) if abs(g - p) <= tol)
    used_g, used_p, n = set(), set(), 0
    for _, gi, pi in pairs:
        if gi not in used_g and pi not in used_p:
            used_g.add(gi)
            used_p.add(pi)
            n += 1
    return n


def f1(tp: int, n_pred: int, n_gold: int) -> float:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def segment_scores(seqs: list[list[dict]], preds: list[list[str]]) -> dict:
    n_gold = n_pred = 0
    lens_gold, lens_pred = [], []
    bound = {5: [0, 0, 0], 15: [0, 0, 0]}  # tp, số biên đoán, số biên nhãn
    seg = {k: [0, 0, 0] for k in PHASES}   # tp, số đoạn đoán, số đoạn nhãn theo pha
    for seq, lab in zip(seqs, preds):
        g = segments(seq, [r["phase"] for r in seq])
        p = segments(seq, lab)
        n_gold += len(g)
        n_pred += len(p)
        lens_gold += [e - s for _, s, e in g]
        lens_pred += [e - s for _, s, e in p]
        gb, pb = [s for _, s, _ in g[1:]], [s for _, s, _ in p[1:]]
        for tol in bound:
            bound[tol][0] += match_boundaries(gb, pb, tol)
            bound[tol][1] += len(pb)
            bound[tol][2] += len(gb)
        for lab_p, ps, pe in p:
            seg[lab_p][1] += 1
            for lab_g, gs, ge in g:
                inter = max(0.0, min(pe, ge) - max(ps, gs))
                union = max(pe, ge) - min(ps, gs)
                if lab_g == lab_p and union > 0 and inter / union >= 0.5:
                    seg[lab_p][0] += 1
                    break
        for lab_g, _, _ in g:
            seg[lab_g][2] += 1
    present = [k for k in PHASES if seg[k][2]]
    gold_all = [r["phase"] for s in seqs for r in s]
    pred_all = [x for lab in preds for x in lab]
    return {"sent_macro_f1": phase.macro(gold_all, pred_all),
            "segs_per_unit": n_pred / len(seqs), "gold_segs_per_unit": n_gold / len(seqs),
            "median_len": statistics.median(lens_pred), "gold_median_len": statistics.median(lens_gold),
            "bound_f1_5": f1(*bound[5]), "bound_f1_15": f1(*bound[15]),
            "seg_macro_f1": sum(f1(*seg[k]) for k in present) / len(present),
            "seg_f1": {k: f1(*seg[k]) for k in present}}


def random_boundaries(seqs: list[list[dict]], seed: int = 363, n: int = 20) -> tuple[float, float]:
    """Mốc: đặt ngẫu nhiên đúng số biên của nhãn vào đầu các câu, trung bình n lần. Biên ±15s rộng so với đoạn
    trung vị ~8s nên ngẫu nhiên cũng được điểm khá; phải so với mốc này."""
    import random
    rng = random.Random(seed)
    out = {5: [], 15: []}
    for _ in range(n):
        tot = {5: [0, 0, 0], 15: [0, 0, 0]}
        for seq in seqs:
            gb = [s for _, s, _ in segments(seq, [r["phase"] for r in seq])[1:]]
            pb = sorted(rng.sample([r["start"] for r in seq[1:]], len(gb)))
            for tol in tot:
                tot[tol][0] += match_boundaries(gb, pb, tol)
                tot[tol][1] += len(pb)
                tot[tol][2] += len(gb)
        for tol in out:
            out[tol].append(f1(*tot[tol]))
    return statistics.mean(out[5]), statistics.mean(out[15])


def decode(seqs, how: str, value: float, logT) -> list[list[str]]:
    probs = [[r["probs"] for r in s] for s in seqs]
    if how == "không":
        return [[PHASES[max(range(len(PHASES)), key=lambda j: p[j])] for p in ps] for ps in probs]
    if how == "phạt":
        return [viterbi(ps, penalty=value) for ps in probs]
    return [viterbi(ps, logT=logT, w=value) for ps in probs]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", help="thư mục prepare (train/dev/test.jsonl)")
    ap.add_argument("runs", nargs="+", help="thư mục lần chạy có pred_dev.jsonl, pred_test.jsonl")
    ap.add_argument("--out", help="ghi smooth.txt / smooth.json vào đây")
    args = ap.parse_args()

    data = phase.read_split(Path(args.data))
    logT = transitions(data["train"])
    lines, result = [], {}
    say = lines.append
    say("Đoạn pha = câu liền nhau cùng pha trong một cửa sổ. λ, w chọn trên dev theo macro-F1 đoạn, chấm test.")
    head = (f"{'':<26}{'câu F1':>8}{'đoạn/cs':>9}{'dài TV':>8}{'biên±5s':>9}{'biên±15s':>10}{'đoạn F1':>9}")
    for run in map(Path, args.runs):
        read = lambda split: {d["id"]: d for d in map(json.loads, (run / f"pred_{split}.jsonl").open(encoding="utf-8"))}
        dev, test = units(data["dev"], read("dev")), units(data["test"], read("test"))
        best = {}
        for how, grid in (("phạt", PENALTIES), ("chuyển", WEIGHTS)):
            tried = [(segment_scores(dev, decode(dev, how, v, logT))["seg_macro_f1"], v) for v in grid]
            best[how] = max(tried)[1]
        say(f"\n== {run.name} (test: {sum(map(len, test))} câu, {len(test)} cửa sổ)")
        say(head)
        g = segment_scores(test, [[r["phase"] for r in s] for s in test])
        say(f"{'nhãn người':<26}{'':>8}{g['gold_segs_per_unit']:>9.0f}{g['gold_median_len']:>8.1f}")
        r5, r15 = random_boundaries(test)
        say(f"{'biên ngẫu nhiên (cùng số)':<26}{'':>8}{g['gold_segs_per_unit']:>9.0f}{'':>8}{r5:>9.3f}{r15:>10.3f}")
        result[run.name] = {}
        for how, value in (("không", None), ("phạt", best["phạt"]), ("chuyển", best["chuyển"])):
            s = segment_scores(test, decode(test, how, value, logT))
            name = "không làm mượt" if how == "không" else (f"phạt λ={value}" if how == "phạt" else f"chuyển w={value}")
            say(f"{name:<26}{s['sent_macro_f1']:>8.3f}{s['segs_per_unit']:>9.0f}{s['median_len']:>8.1f}"
                f"{s['bound_f1_5']:>9.3f}{s['bound_f1_15']:>10.3f}{s['seg_macro_f1']:>9.3f}")
            result[run.name][name] = s
        say("đoạn F1 từng pha:  " + " | ".join(
            f"{phase.SHORT[k]} " + "/".join(f"{result[run.name][n]['seg_f1'].get(k, 0):.2f}" for n in result[run.name])
            for k in PHASES) + "   (không / phạt / chuyển)")
    text = "\n".join(lines)
    print(text)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "smooth.txt").write_text(text + "\n", encoding="utf-8")
        (out / "smooth.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
