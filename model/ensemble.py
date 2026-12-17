"""
Hậu xử lý dự đoán pha, không cần GPU: gộp nhiều lần chạy và chỉnh lệch tỉ lệ pha giữa train và test.

    python model/ensemble.py data/phase/split data/phase_runs/<ngày>/runs/ctx2_s1 runs/ctx2_s2 runs/ctx2_s3 \
        [--name ctx2] [--out <thư mục>]

Đọc xác suất 7 pha trong pred_dev.jsonl / pred_test.jsonl của từng lần chạy (`phase.py train` ghi), rồi chấm trên
test bằng `phase.report` (cùng Naive Bayes, khoảng tin cậy bootstrap theo phiên):
- từng lần chạy (đoán pha có xác suất cao nhất);
- gộp: trung bình xác suất các lần chạy;
- gộp + chỉnh prior: p(pha) / prior_train(pha)^a rồi lấy cao nhất. Train là nháp và lệch tỉ lệ so với test (vd FILLER
  21% train, 5% test), model học thiên theo pha nhiều ở train. a chọn trên dev theo macro-F1 (a = 0 là không chỉnh).
  Dev chỉ ~1.400 câu nên chỉ chỉnh 1 tham số chung, không chỉnh riêng từng pha cho khỏi khớp dev.
"""

import argparse
import collections
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase  # noqa: E402

PHASES = phase.PHASES
ALPHAS = [round(0.1 * k, 1) for k in range(16)]  # 0 .. 1,5


def read_probs(path: Path) -> dict[str, list[float]]:
    with path.open(encoding="utf-8") as f:
        return {d["id"]: d["probs"] for d in map(json.loads, (line for line in f if line.strip()))}


def mean_probs(runs: list[dict[str, list[float]]]) -> dict[str, list[float]]:
    ids = set.intersection(*(set(r) for r in runs))
    return {i: [sum(r[i][k] for r in runs) / len(runs) for k in range(len(PHASES))] for i in ids}


def decide(probs: dict[str, list[float]], prior: list[float], alpha: float) -> dict[str, str]:
    out = {}
    for i, p in probs.items():
        s = [math.log(max(p[k], 1e-9)) - alpha * math.log(prior[k]) for k in range(len(PHASES))]
        out[i] = PHASES[max(range(len(PHASES)), key=s.__getitem__)]
    return out


def macro_on(rows: list[dict], pred: dict[str, str]) -> float:
    rows = [r for r in rows if r["id"] in pred]
    return phase.macro([r["phase"] for r in rows], [pred[r["id"]] for r in rows])


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", help="thư mục prepare (train/dev/test.jsonl)")
    ap.add_argument("runs", nargs="+", help="thư mục lần chạy có pred_dev.jsonl, pred_test.jsonl")
    ap.add_argument("--name", default="gộp", help="tên cấu hình gộp trong báo cáo")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--out", help="ghi ensemble.txt / ensemble.json vào đây")
    args = ap.parse_args()

    data = phase.read_split(Path(args.data))
    count = collections.Counter(r["phase"] for r in data["train"])
    prior = [count[k] / sum(count.values()) for k in PHASES]
    runs = [Path(r) for r in args.runs]
    dev = [read_probs(r / "pred_dev.jsonl") for r in runs]
    test = [read_probs(r / "pred_test.jsonl") for r in runs]
    dev_mean, test_mean = mean_probs(dev), mean_probs(test)

    tried = [(macro_on(data["dev"], decide(dev_mean, prior, a)), a) for a in ALPHAS]
    best_f1, best_a = max(tried, key=lambda x: (round(x[0], 4), -x[1]))  # hoà thì lấy a nhỏ hơn
    lines = [f"Gộp {len(runs)} lần chạy: {', '.join(r.name for r in runs)}",
             "Prior train: " + ", ".join(f"{phase.SHORT[k]} {p:.0%}" for k, p in zip(PHASES, prior)),
             "Chọn a trên dev (macro-F1): " + ", ".join(f"{a:g}: {f:.3f}" for f, a in tried)
             + f" → a = {best_a:g}", ""]

    models = {r.name: decide(t, prior, 0.0) for r, t in zip(runs, test)}
    models[f"{args.name} (gộp)"] = decide(test_mean, prior, 0.0)
    if best_a:
        models[f"{args.name} (gộp, a={best_a:g})"] = decide(test_mean, prior, best_a)
    text, result = phase.report(data, "test", models, args.bootstrap)
    lines.append(text)
    result["alpha"] = {"chosen": best_a, "dev": {str(a): f for f, a in tried}}
    print("\n".join(lines))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "ensemble.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (out / "ensemble.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
