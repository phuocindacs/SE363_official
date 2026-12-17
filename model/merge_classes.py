"""Gộp lớp pha có làm bài dễ hơn không (24/11), đo trên dự đoán PhoBERT đã có, không train lại.

    .venv/Scripts/python model/merge_classes.py [--run 20261113_1802] [--cfg ctx2] [--part test]

Cộng xác suất PhoBERT (trung bình các seed) theo nhóm, lấy nhóm cao nhất, so với nhãn gộp cùng cách. In macro-F1, kappa
(đã trừ phần trùng do may, so được giữa các cách gộp có số lớp khác nhau), độ chính xác, F1 từng nhóm. Gộp sau khi
train chỉ là xấp xỉ: train thẳng trên nhãn gộp có thể khác một chút. Ghi model/merge_classes_<part>.txt.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PHASES = ["INTRO", "DEMO", "BENEFIT", "PRICE_DEAL", "CTA", "QA", "FILLER"]  # thứ tự cột probs
GROUPINGS = {
    "7 pha (hiện tại)": {p: p for p in PHASES},
    "5: INTRO+BENEFIT, PRICE+CTA": {"INTRO": "GIOI_THIEU", "BENEFIT": "GIOI_THIEU", "DEMO": "DEMO",
                                    "PRICE_DEAL": "GIA_CHOT", "CTA": "GIA_CHOT", "QA": "QA", "FILLER": "FILLER"},
    "4: như trên + QA+FILLER": {"INTRO": "GIOI_THIEU", "BENEFIT": "GIOI_THIEU", "DEMO": "DEMO",
                                "PRICE_DEAL": "GIA_CHOT", "CTA": "GIA_CHOT", "QA": "KHAC", "FILLER": "KHAC"},
    "4: theo công thức highlight": {"DEMO": "DEMO", "BENEFIT": "BENEFIT", "PRICE_DEAL": "PRICE_DEAL",
                                    "INTRO": "KHAC", "CTA": "KHAC", "QA": "KHAC", "FILLER": "KHAC"},
    "3: giới thiệu+thử / giá+chốt / khác": {"INTRO": "BAN", "DEMO": "BAN", "BENEFIT": "BAN", "PRICE_DEAL": "GIA_CHOT",
                                            "CTA": "GIA_CHOT", "QA": "KHAC", "FILLER": "KHAC"},
    "2: DEMO / còn lại": {p: ("DEMO" if p == "DEMO" else "KHAC") for p in PHASES},
}


def load(run: str, cfg: str, part: str) -> tuple[list[str], list[list[float]]]:
    acc, gold = collections.defaultdict(list), {}
    dirs = sorted((ROOT / "data" / "phase_runs" / run / "runs").glob(f"{cfg}_s*"))
    if not dirs:
        sys.exit(f"No {cfg}_s* under data/phase_runs/{run}/runs")
    for d in dirs:
        for line in (d / f"pred_{part}.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            acc[r["id"]].append(r["probs"])
            gold[r["id"]] = r["phase"]
    ids = sorted(acc)
    probs = [[sum(col) / len(col) for col in zip(*acc[i])] for i in ids]
    return [gold[i] for i in ids], probs


def scores(y: list[str], p: list[str]) -> tuple[float, float, float, dict[str, float]]:
    labels = sorted(set(y))
    f1 = {}
    for c in labels:
        tp = sum(a == c and b == c for a, b in zip(y, p))
        npred, ngold = sum(b == c for b in p), sum(a == c for a in y)
        f1[c] = 2 * tp / max(1, npred + ngold)
    acc = sum(a == b for a, b in zip(y, p)) / len(y)
    pe = sum((sum(a == c for a in y) / len(y)) * (sum(b == c for b in p) / len(p)) for c in set(y) | set(p))
    return sum(f1.values()) / len(f1), (acc - pe) / (1 - pe), acc, f1


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="20261113_1802")
    ap.add_argument("--cfg", default="ctx2")
    ap.add_argument("--part", default="test", choices=["dev", "test"])
    args = ap.parse_args()
    gold, probs = load(args.run, args.cfg, args.part)
    out = [f"== Merge phase classes: PhoBERT {args.cfg} ({args.run}), {args.part}, {len(gold)} sentences "
           "(probabilities summed per group, no retraining)", "",
           f"{'grouping':40s} {'classes':>7s} {'macroF1':>8s} {'kappa':>6s} {'acc':>5s}  per-group F1 (share of sentences)"]
    for name, g in GROUPINGS.items():
        groups = sorted(set(g.values()))
        y = [g[x] for x in gold]
        pred = []
        for pr in probs:
            s = collections.Counter()
            for k, v in zip(PHASES, pr):
                s[g[k]] += v
            pred.append(max(groups, key=lambda c: s[c]))
        mf, kappa, acc, f1 = scores(y, pred)
        per = ", ".join(f"{c} {f1[c]:.2f} ({sum(a == c for a in y) / len(y):.0%})" for c in sorted(f1, key=lambda c: -f1[c]))
        out.append(f"{name:40s} {len(groups):7d} {mf:8.3f} {kappa:6.3f} {acc:5.2f}  {per}")
    text = "\n".join(out)
    print(text)
    (ROOT / "model" / f"merge_classes_{args.part}.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
