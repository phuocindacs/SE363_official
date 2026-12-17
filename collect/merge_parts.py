"""
Ghép các mảnh parts/part_*.ts (collect_live.py --chunk-seconds, quay liên tục từ 25/11) thành một file video.

    python collect/merge_parts.py <thư mục phiên>                       # cả phiên → <phiên>/video.mp4
    python collect/merge_parts.py gdrive:LiveClip/raw_chain/<phiên>      # trên Drive: tải về data/.cache rồi ghép
    python collect/merge_parts.py <phiên> --from 3600 --to 6000          # chỉ khúc này → video_3600-6000.mp4
    python collect/merge_parts.py <phiên> --check                        # chỉ kiểm mảnh: số mảnh, độ dài, chỗ hở

Ghép chỉ nối dữ liệu (-c copy), không nén lại: nhanh, không giảm chất lượng. Ghép cả phiên thì t của video.mp4 trùng
t của comments.jsonl, viewers.jsonl… như phiên quay kiểu cũ. Ghép một khúc thì file bắt đầu ở đầu mảnh chứa --from
(cắt theo mảnh, không cắt giữa mảnh); giây bắt đầu thật ghi trong <tên file>.json (offset_s): t của sự kiện trừ
offset_s là giây trong file đó.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from collect_live import ffmpeg_exe, read_parts_csv  # noqa: E402

SMALL = ["meta.json", "parts.csv", "comments.jsonl", "viewers.jsonl", "engagement.jsonl", "shop_events.jsonl",
         "captions.jsonl", "ffmpeg.log"]


def rclone(*args: str) -> subprocess.CompletedProcess:
    exe = shutil.which("rclone")
    if not exe:
        sys.exit("rclone not found on PATH")
    return subprocess.run([exe, *args], capture_output=True, text=True, encoding="utf-8")


def local_copy(src: str, parts: list[str] | None) -> Path:
    """Phiên trên Drive: tải file nhỏ và các mảnh cần về data/.cache/<remote>/<phiên> (mảnh đã có thì bỏ qua)."""
    if Path(src).exists():
        return Path(src)
    remote, name = src.rstrip("/").rsplit("/", 1)
    dest = ROOT / "data" / ".cache" / re.sub(r"[^A-Za-z0-9_.-]+", "_", remote) / name
    (dest / "parts").mkdir(parents=True, exist_ok=True)
    for f in SMALL:
        rclone("copyto", f"{src}/{f}", str(dest / f))
    if parts is not None:
        todo = [p for p in parts if not (dest / "parts" / p).exists()]
        if todo:
            lst = dest / "_download.txt"
            lst.write_text("\n".join(todo) + "\n", encoding="utf-8")
            print(f"Downloading {len(todo)} parts of {name}", flush=True)
            r = rclone("copy", f"{src}/parts", str(dest / "parts"), "--files-from", str(lst))
            lst.unlink()
            if r.returncode != 0:
                sys.exit(f"rclone copy failed: {r.stderr.strip()[-300:]}")
    return dest


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", help="session folder (local) or gdrive:… path")
    ap.add_argument("--from", dest="t_from", type=float, default=None, help="start second (session t)")
    ap.add_argument("--to", dest="t_to", type=float, default=None, help="end second (session t)")
    ap.add_argument("--check", action="store_true", help="only report parts, duration and gaps")
    args = ap.parse_args()

    remote = not Path(args.session).exists()
    folder = local_copy(args.session, None) if remote else Path(args.session)
    rows = read_parts_csv(folder / "parts.csv")
    if not rows:
        sys.exit(f"No parts.csv (or empty) in {args.session}: not a chunked session?")
    base = rows[0][1]
    rel = [(n, a - base, b - base) for n, a, b in rows]  # giây theo t của phiên (mảnh đầu bắt đầu ở 0)
    gaps = [round(b[1] - a[2], 3) for a, b in zip(rel, rel[1:])]
    print(f"{len(rel)} parts, {rel[-1][2] / 3600:.2f} h, largest gap between parts {max(gaps, default=0):.3f} s")
    if args.check:
        bad = [(rel[i][0], g) for i, g in enumerate(gaps, 1) if abs(g) > 0.5]
        print("Gaps > 0.5 s:", bad or "none")
        return
    t_from = args.t_from if args.t_from is not None else 0.0
    t_to = args.t_to if args.t_to is not None else rel[-1][2]
    pick = [r for r in rel if r[2] > t_from and r[1] < t_to]
    if not pick:
        sys.exit(f"No part overlaps {t_from}–{t_to} s")
    if remote:
        folder = local_copy(args.session, [r[0] for r in pick])
    missing = [r[0] for r in pick if not (folder / "parts" / r[0]).exists()]
    if missing:
        sys.exit(f"Missing parts locally: {missing[:5]}…")
    whole = args.t_from is None and args.t_to is None
    out = folder / ("video.mp4" if whole else f"video_{int(t_from)}-{int(t_to)}.mp4")
    lst = folder / "_concat.txt"
    lst.write_text("".join(f"file '{(folder / 'parts' / r[0]).as_posix()}'\n" for r in pick), encoding="utf-8")
    r = subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                        "-i", str(lst), "-map", "0", "-c", "copy", "-movflags", "+faststart", str(out)],
                       capture_output=True, text=True)
    lst.unlink()
    if r.returncode != 0:
        sys.exit(f"ffmpeg concat failed: {r.stderr[-500:]}")
    info = {"parts": [r[0] for r in pick], "offset_s": round(pick[0][1], 3), "end_s": round(pick[-1][2], 3)}
    if not whole:
        out.with_suffix(".json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.0f} MB, t {info['offset_s']}–{info['end_s']} s, "
          f"{len(pick)} parts)")


if __name__ == "__main__":
    main()
