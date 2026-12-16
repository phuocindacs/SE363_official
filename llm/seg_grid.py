"""
Lưới cấu hình cho khâu tách món (segment.py, tắt suy nghĩ). Chạy mọi cấu hình trên train và test rồi in bảng có cả
cột gộp train + test.

    python llm/seg_grid.py run                       # v1: ép json, temperature, top_p
    python llm/seg_grid.py run --method v2           # v2 (theo khúc, chạy được khi live): độ dài khúc, ví dụ mẫu, số câu mang theo
    python llm/seg_grid.py report --method v2        # chỉ in bảng từ kết quả đã có
    python llm/seg_grid.py run --provider deepseek   # lưới v1 cho DeepSeek (tốn tiền)

Đã có thì bỏ qua (chạy lại để bù cửa sổ lỗi). Cấu hình có temperature > 0 chạy --runs lần (seed 0..N-1); temperature
0 chạy một lần. Kết quả từng cấu hình ở thư mục riêng (hậu tố providers.variant và segment.v2_tag), bảng ghi ở
data/llm/<model>/seg_grid[_v2].txt.

Chọn cấu hình: lưới v1 (17/11) chọn theo train; Daniel đề xuất 17/11 dùng số gộp train + test để so cấu hình (LLM
không học từ train, gộp thì bớt nhiễu). Lưu ý: nhãn test do người kiểm toàn bộ, train phần lớn là nháp Claude chỉ
kiểm cờ; cấu hình nào đã chỉnh theo train (v1b, trọng số) thì số gộp hơi lạc quan.
"""

import argparse
import concurrent.futures
import os
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import providers  # noqa: E402
import segment  # noqa: E402

# (tên, cờ thêm); mặc định của uit-qwen: không ép json, t 0.6, top_p 0.95, top_k 20
GRID = [
    ("mặc định: không ép json, t0.6 p0.95", []),
    ("ép json, t0.6 p0.95", ["--json", "on"]),
    ("không ép json, t0", ["--temperature", "0"]),
    ("ép json, t0", ["--json", "on", "--temperature", "0"]),
    ("không ép json, t0.7 p0.8 (Qwen khuyên khi tắt suy nghĩ)", ["--temperature", "0.7", "--top-p", "0.8"]),
    ("ép json, t0.7 p0.8", ["--json", "on", "--temperature", "0.7", "--top-p", "0.8"]),
]
GRID_DEEPSEEK = [
    ("ép json, t0 (mặc định)", []),
    ("không ép json, t0", ["--json", "off"]),
    ("không ép json, t0.6", ["--json", "off", "--temperature", "0.6"]),
    ("ép json, t0.6", ["--temperature", "0.6"]),
]
# v2: cách gọi chốt từ lưới v1 (ép json, t0); đổi từng tham số của cách chia khúc
BASE_V2 = ["--json", "on", "--temperature", "0"]
GRID_V2 = [
    ("khúc 600s, ví dụ Con Cưng 45 câu, mang 8 câu (chốt)", BASE_V2),
    ("khúc 300s", BASE_V2 + ["--chunk-seconds", "300"]),
    ("khúc 900s", BASE_V2 + ["--chunk-seconds", "900"]),
    ("không ví dụ mẫu", BASE_V2 + ["--shot", ""]),
    ("mang 0 câu khúc trước", BASE_V2 + ["--carry", "0"]),
    ("mang 20 câu khúc trước", BASE_V2 + ["--carry", "20"]),
    ("không ép json, t0", ["--temperature", "0"]),
]


def parse(provider: str, flags: list[str], method: str) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    providers.add_args(ap, call=False)
    ap.add_argument("--chunk-seconds", type=float, default=segment.CHUNK_SECONDS)
    ap.add_argument("--shot", default=segment.SHOT)
    ap.add_argument("--shot-n", type=int, default=segment.SHOT_N)
    ap.add_argument("--carry", type=int, default=segment.CARRY)
    a = ap.parse_args(["--provider", provider, "--thinking", "disabled", *flags])
    providers.resolve(a)
    a.method, a.min_run, a.snap = method, 30, 0
    return a


def n_runs(a, runs: int) -> int:
    t = a.temperature if a.temperature is not None else a.cfg["sampling"].get("temperature", 0)
    return runs if t > 0 else 1


def run_one(provider: str, method: str, side: str, flags: list[str], runs: int) -> str:
    cmd = [sys.executable, str(HERE / "segment.py"), "run", "--provider", provider, "--side", side,
           "--thinking", "disabled", "--method", method, "--runs", str(runs), *flags]
    out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                         env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    errors = out.stdout.count("LỖI") + out.stdout.count("không đọc được json")
    return f"{side} {method} {' '.join(flags) or '(mặc định)'} x{runs}: mã thoát {out.returncode}, lỗi {errors}" + (
        f"\n{out.stderr[-500:]}" if out.returncode else "")


def preds_of(units: list[dict], a, run: int) -> dict | None:
    segment.VARIANT = providers.variant(a)
    segment.V2_TAG = segment.v2_tag(a)
    pr = segment.load_run(units, a, run)
    return pr if all(u["unit"] in pr for u in units) else None


def scores(units: list[dict], pr: dict) -> tuple[float, float, float]:
    gold = [segment.gold_starts(u) for u in units]
    pred = [segment.pred_starts(u, pr[u["unit"]], 30) for u in units]
    ok = either = 0
    for u in units:
        g, p = segment.gold_labels(u), segment.pred_labels(u, pr[u["unit"]], 30)
        mp = segment.mapping(g, p)
        either += sum(x is not None or y is not None for x, y in zip(g, p))
        ok += sum(x is not None and y is not None and mp.get(y) == x for x, y in zip(g, p))
    return segment.f1s(pred, gold, 15)[2], segment.f1s(pred, gold, 30)[2], ok / either


def fmt(vals: list[float], pct: bool = False) -> str:
    f = (lambda x: f"{x:.0%}") if pct else (lambda x: f"{x:.2f}")
    if not vals:
        return "–"
    if len(vals) == 1:
        return f(vals[0])
    return f"{f(statistics.mean(vals))} ({f(min(vals))}–{f(max(vals))})"


def report(provider: str, method: str, grid: list, runs: int) -> str:
    sides = {s: [u for u in segment.load_units(s) if u["unit"] != segment.SHOT] for s in ("train", "test")}
    sides["gộp"] = sides["train"] + sides["test"]
    head = [f"== Lưới cấu hình tách món, {provider}, {method}, tắt suy nghĩ, gộp đoạn < 30s. Ô nhiều lần chạy: trung "
            "bình (thấp nhất–cao nhất). Bỏ cửa sổ Con Cưng 0805 (ví dụ mẫu của v2) ở mọi cấu hình.", "",
            "| Cấu hình | lần | gộp ±15s | gộp ±30s | gộp khớp câu | train ±15s | train ±30s | train khớp câu "
            "| test ±15s | test ±30s | test khớp câu |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, flags in grid:
        a = parse(provider, flags, method)
        k = n_runs(a, runs)
        cells, done = [], 0
        for side in ("gộp", "train", "test"):
            got = []
            for r in range(k):
                pr = preds_of(sides[side], a, r)
                if pr:
                    got.append(scores(sides[side], pr))
            done = len(got) if side == "gộp" else done
            cells += [fmt([x[0] for x in got]), fmt([x[1] for x in got]), fmt([x[2] for x in got], True)]
        head.append(f"| {name} | {done}/{k} | " + " | ".join(cells) + " |")
    return "\n".join(head)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--provider", default="uit-qwen", choices=list(providers.PROVIDERS))
    ap.add_argument("--method", default="v1", choices=["v1", "v2"])
    ap.add_argument("--runs", type=int, default=3, help="số lần chạy cho cấu hình có temperature > 0")
    ap.add_argument("--parallel", type=int, default=2, help="số cấu hình chạy cùng lúc (mỗi cái 4 luồng)")
    args = ap.parse_args()
    grid = GRID_V2 if args.method == "v2" else (GRID_DEEPSEEK if args.provider == "deepseek" else GRID)
    if args.cmd == "run":
        jobs = [(side, flags, n_runs(parse(args.provider, flags, args.method), args.runs))
                for side in ("test", "train") for _, flags in grid]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel) as pool:
            for msg in pool.map(lambda j: run_one(args.provider, args.method, *j), jobs):
                print(msg, flush=True)
    text = report(args.provider, args.method, grid, args.runs)
    print(text)
    model = parse(args.provider, [], args.method).model
    out = segment.card.OUT / segment.re.sub(r"[^a-zA-Z0-9.-]+", "-", model) / (
        "seg_grid.txt" if args.method == "v1" else f"seg_grid_{args.method}.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    print(f"\nGhi ở {out.relative_to(segment.ROOT)}")


if __name__ == "__main__":
    main()
