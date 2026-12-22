"""Ghép video gốc của một phòng live đã xong rồi đẩy lên Drive (DAG online_session gọi sau khi phòng kết thúc).

    python collect/save_video.py --stream-id tt_midora.02_20261221_0001 --remote gdrive:LiveClip/online/<phòng>/raw
    python collect/save_video.py --stream-id <phòng>                    # chỉ ghép trên máy, không đẩy

Lúc live, collect_live.py quay mảnh 5 phút vào data/raw/<phòng>/parts/ (bước cắt clip đọc ngay các mảnh này, nên
không ghi thẳng lên Drive). Live xong thì:
  1. merge_parts.py nối các mảnh thành data/raw/<phòng>/video.mp4 (không nén lại), kiểm độ dài khớp parts.csv;
  2. rclone copy video.mp4 + meta, comment, người xem, ghim... lên --remote (bỏ ffmpeg.log);
  3. rclone check so từng file trên Drive với bản trên máy; lệch thì báo lỗi.
Không xoá gì trên máy: mảnh gốc và video.mp4 còn nguyên. Chạy lại thì dùng lại video.mp4 đã đủ độ dài, và rclone
chỉ đẩy file còn thiếu. Phòng không có mảnh quay (phát lại, mở từ video có sẵn) thì thoát mã 99 (Airflow: skipped).
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from collect_live import ffmpeg_exe, read_parts_csv  # noqa: E402
from merge_parts import SMALL, rclone  # noqa: E402

RAW = Path(os.environ.get("LIVECLIP_DATA", ROOT / "data")) / "raw"
FILES = ["video.mp4", *(f for f in SMALL if f != "ffmpeg.log")]
TOL_S = 2.0  # độ dài video.mp4 được lệch parts.csv chừng này
SKIP = 99


def duration(video: Path) -> float:
    """Giây, đọc từ `ffmpeg -i` (máy Windows chỉ có ffmpeg của imageio, không có ffprobe)."""
    err = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(video)], capture_output=True, text=True,
                         encoding="utf-8", errors="replace").stderr
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
    return int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0.0


def merge(folder: Path) -> Path:
    rows = read_parts_csv(folder / "parts.csv")
    want = rows[-1][2] - rows[0][1]
    video = folder / "video.mp4"
    if video.exists() and abs(duration(video) - want) <= TOL_S:
        print(f"{video} already covers {want:.0f} s, not merged again", flush=True)
        return video
    r = subprocess.run([sys.executable, str(HERE / "merge_parts.py"), str(folder)])
    if r.returncode != 0:
        sys.exit(f"merge_parts.py failed (exit {r.returncode})")
    got = duration(video)
    if abs(got - want) > TOL_S:
        sys.exit(f"{video} lasts {got:.1f} s but parts.csv says {want:.1f} s: not uploaded")
    print(f"Duration OK: {got:.1f} s ({len(rows)} parts)", flush=True)
    return video


def push(folder: Path, remote: str) -> None:
    names = [f for f in FILES if (folder / f).exists()]
    include = [a for f in names for a in ("--include", f"/{f}")]
    for cmd in (["copy", str(folder), remote, *include], ["check", str(folder), remote, "--one-way", *include]):
        r = rclone(*cmd)
        if r.returncode != 0:
            sys.exit(f"rclone {cmd[0]} failed: {r.stderr.strip()[-500:]}")
    size = sum((folder / f).stat().st_size for f in names)
    print(f"On Drive and checked: {remote} ({len(names)} files, {size / 1e6:.0f} MB)", flush=True)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stream-id", required=True)
    ap.add_argument("--remote", default="", help="rclone folder to upload to; empty = only merge on this machine")
    args = ap.parse_args()
    folder = RAW / args.stream_id
    if not read_parts_csv(folder / "parts.csv"):
        print(f"No recorded parts in {folder}: replayed or opened from a file, nothing to save", flush=True)
        sys.exit(SKIP)
    merge(folder)
    if args.remote:
        push(folder, args.remote)


if __name__ == "__main__":
    main()
