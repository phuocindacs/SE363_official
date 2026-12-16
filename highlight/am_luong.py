"""Đo độ to tiếng của clip highlight (26/11).

Lý do: người chấm (Tân) cho 0 điểm mọi clip của sunhouse_0115 vì "tiếng quá nhỏ", trong khi nội dung lời host vẫn
đọc được trên chữ ASR. Tiếng nhỏ là lỗi kỹ thuật của cả buổi live, không phải lỗi của đoạn được chọn, nên không nên
làm rớt clip; cần đo để (1) gắn cờ "tiếng nhỏ" và (2) khi cắt clip thì chuẩn hoá âm lượng (ffmpeg `loudnorm`).

Đo bằng bộ lọc `ebur128` của ffmpeg (độ to tích hợp, LUFS, theo chuẩn EBU R128) và `volumedetect` (đỉnh, dB).
Video đọc thẳng từ Drive qua `rclone serve http`, ffmpeg chỉ tải đúng đoạn tiếng của clip (`-vn`).

    python highlight/am_luong.py do                       # 25 clip của trang chấm (data/labels/kiem/cham_clip_items.json)
    python highlight/am_luong.py do --all --workers 6     # mọi clip trong data/highlight/clips_<side>.json

Ra `data/highlight/am_luong_<side>.json` {mã clip: {lufs, peak_db, gain_db}}; chạy lại thì bỏ qua clip đã đo.
"""
import argparse
import collections
import json
import re
import shutil
import subprocess
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "video"))
import frames  # noqa: E402  (find_ffmpeg, video_root)

HL = ROOT / "data" / "highlight"
ITEMS = ROOT / "data" / "labels" / "kiem" / "cham_clip_items.json"
TARGET_LUFS = -14.0   # mức TikTok/YouTube hay chuẩn hoá về; clip cắt ra đưa về mức này
QUIET_LUFS = -40.0    # 26/11: sunhouse_0115 -46 (Tân: không nghe được), realpewpew_0127 -34 (Tân chấm đạt); chỉnh khi đo đủ
PEAK_LIMIT_DB = -1.0  # trần đỉnh sau chuẩn hoá


def measure(ffmpeg: str, url: str, start: float, end: float) -> dict:
    r = subprocess.run([ffmpeg, "-hide_banner", "-nostats", "-ss", f"{start:.2f}", "-i", url, "-t",
                        f"{end - start:.2f}", "-vn", "-af", "ebur128=framelog=quiet,volumedetect", "-f", "null", "-"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
    err = r.stderr
    lufs = re.findall(r"I:\s+(-?[\d.]+|-inf) LUFS", err)
    peak = re.findall(r"max_volume:\s+(-?[\d.]+|-inf) dB", err)
    mean = re.findall(r"mean_volume:\s+(-?[\d.]+|-inf) dB", err)
    if r.returncode != 0 or not lufs:
        return {"error": err.strip()[-300:]}
    f = lambda x: float(x) if x != "-inf" else -99.0  # noqa: E731
    out = {"lufs": f(lufs[-1]), "peak_db": f(peak[-1]) if peak else None, "mean_db": f(mean[-1]) if mean else None}
    # Tăng bao nhiêu để về TARGET_LUFS; phần vượt trần đỉnh thì loudnorm phải nén (vẫn nghe được, chỉ bớt "động")
    out["gain_db"] = round(TARGET_LUFS - out["lufs"], 1)
    out["needs_limiter"] = out["peak_db"] is not None and out["peak_db"] + out["gain_db"] > PEAK_LIMIT_DB
    return out


def cmd_do(args) -> None:
    clips = {c["id"]: c for c in json.loads((HL / f"clips_{args.side}.json").read_text(encoding="utf-8"))}
    ids = list(clips) if args.all else [i["id"] for i in json.loads(ITEMS.read_text(encoding="utf-8"))]
    out_f = HL / f"am_luong_{args.side}.json"
    done = json.loads(out_f.read_text(encoding="utf-8")) if out_f.exists() else {}
    todo = [i for i in ids if i in clips and "lufs" not in done.get(i, {})]
    print(f"{len(ids)} clips, {len(ids) - len(todo)} already measured, measuring {len(todo)}", flush=True)
    ffmpeg = frames.find_ffmpeg()
    src = types.SimpleNamespace(is_remote=not Path(args.src).exists(), src=args.src.rstrip("/\\"),
                                local=Path(args.src))
    with frames.video_root(src) as root:
        def one(i):
            c = clips[i]
            return i, measure(ffmpeg, f"{root}/{c['stream_id']}/video.mp4", c["start"], c["end"])
        with ThreadPoolExecutor(args.workers) as ex:
            for n, (i, m) in enumerate(ex.map(one, todo), 1):
                done[i] = m
                print(f"  [{n}/{len(todo)}] {i}: " + (f"{m['lufs']:.1f} LUFS, peak {m['peak_db']} dB"
                                                      if "lufs" in m else f"ERROR {m['error'][-120:]}"), flush=True)
                if n % 20 == 0:
                    out_f.write_text(json.dumps(done, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    out_f.write_text(json.dumps(done, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    report(ids, clips, done)


def report(ids, clips, done) -> None:
    by_shop = collections.defaultdict(list)
    for i in ids:
        if "lufs" in done.get(i, {}):
            by_shop[clips[i]["stream_id"]].append(done[i]["lufs"])
    print(f"\nLoudness by session (target {TARGET_LUFS} LUFS, quiet flag < {QUIET_LUFS}):")
    for s, v in sorted(by_shop.items(), key=lambda kv: min(kv[1])):
        v = sorted(v)
        print(f"  {s:50s} n {len(v):3d}  LUFS min {v[0]:6.1f}  median {v[len(v) // 2]:6.1f}  max {v[-1]:6.1f}"
              + ("  <- quiet" if v[len(v) // 2] < QUIET_LUFS else ""))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("do")
    p.add_argument("--side", default="train", choices=["train", "test"])
    p.add_argument("--all", action="store_true", help="mọi clip của clips_<side>.json thay vì 25 clip trang chấm")
    p.add_argument("--src", default="gdrive:LiveClip/raw")
    p.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if not shutil.which("rclone") and not Path(args.src).exists():
        sys.exit("rclone not found")
    cmd_do(args)


if __name__ == "__main__":
    main()
