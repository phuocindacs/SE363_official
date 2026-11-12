"""
Kiểm tra chất lượng và dọn các phiên đã quay (thư mục do collect_live.py tạo).

Nguồn có thể là thư mục local (data/raw) hoặc remote rclone (gdrive:LiveClip/raw). Với remote,
script chỉ kéo các file nhỏ (meta, comments...) về data/.cache, không tải video.

    python collect/sessions.py check gdrive:LiveClip/raw
    python collect/sessions.py clean gdrive:LiveClip/raw                       # chỉ in việc sẽ làm
    python collect/sessions.py clean gdrive:LiveClip/raw --apply \\
        --exclude "tt_baseus.vietnam.official_20261025_0201=host AI"
    python collect/sessions.py manifest gdrive:LiveClip/raw                    # → data/manifest.csv

`clean` làm 3 việc, chạy lại nhiều lần không sao:
  1. Xoá phiên không có video (link stream 404). Trên Google Drive thư mục vào thùng rác.
  2. Bỏ comment tồn đọng: comment gửi trước đầu video quá 10 giây mà bản cũ của script đặt ở t≈0.
  3. Đánh dấu "exclude": true kèm lý do cho các phiên được chỉ định (live phát lại, host AI...).
Phiên exclude không bị xoá, chỉ được đánh dấu: vẫn xem lại được và là bằng chứng cho bước lọc dữ liệu.

`manifest` ghi danh sách mọi phiên có video, cột `use` = 1 là phiên dùng được, 0 là phiên bị loại
(kèm lý do). Các bước sau (gán nhãn, chia train/test theo shop_group) lấy danh sách phiên từ file này.
"""

import argparse
import collections
import csv
import json
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MEDIA_FILES = ("video.mp4", "audio.m4a", "recording.ts")
BACKLOG_SLACK = 10  # khớp với collect_live.py
LOW_ACTIVITY_PER_HOUR = 5  # phiên dài mà ít comment hơn mức này thì nên xem lại (host AI, phát lại)
LOW_SPEECH = 0.4  # transcript có tỉ lệ tiếng nói thấp hơn: phần lớn là nhạc, demo không lời hoặc mất tiếng
REPEAT_MIN = 10  # một câu (dài) lặp lại từng này lần trong phiên: ảo giác ASR hoặc audio phát vòng lặp


def rclone(*args: str) -> str:
    exe = shutil.which("rclone")
    if not exe:
        sys.exit("Không tìm thấy rclone trên PATH")
    result = subprocess.run([exe, *args], capture_output=True, text=True, encoding="utf-8")
    if result.returncode != 0:
        sys.exit(f"rclone {args[0]} lỗi:\n{result.stderr.strip()}")
    return result.stdout


class Source:
    """Một thư mục chứa các phiên, local hoặc remote. `local` là nơi đọc/sửa các file nhỏ."""

    def __init__(self, src: str):
        self.src = src.rstrip("/\\")
        self.is_remote = not Path(src).exists()
        if self.is_remote:
            safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", self.src)
            self.local = ROOT / "data" / ".cache" / safe
            print(f"Kéo file nhỏ từ {self.src} về {self.local} ...", flush=True)
            rclone("copy", self.src, str(self.local), "--exclude", "*.mp4", "--exclude", "*.m4a",
                   "--exclude", "*.ts")
            listing = json.loads(rclone("lsjson", "-R", "--files-only", self.src))
            self.files = collections.defaultdict(dict)
            self.ids = collections.defaultdict(dict)  # id file trên Drive, để tạo link xem video
            for f in listing:
                parts = f["Path"].split("/")
                if len(parts) == 2:
                    self.files[parts[0]][parts[1]] = f["Size"]
                    self.ids[parts[0]][parts[1]] = f.get("ID", "")
        else:
            self.local = Path(src)
            self.files = {d.name: {f.name: f.stat().st_size for f in d.iterdir() if f.is_file()}
                          for d in self.local.iterdir() if d.is_dir()}
            self.ids = collections.defaultdict(dict)

    def sessions(self) -> list[str]:
        return sorted(name for name in self.files if name.startswith("tt_"))

    def has_media(self, name: str) -> bool:
        return any(self.files[name].get(m, 0) > 0 for m in MEDIA_FILES)

    def delete(self, name: str) -> None:
        if self.is_remote:
            rclone("purge", f"{self.src}/{name}", "--drive-use-trash=true")
        shutil.rmtree(self.local / name, ignore_errors=True)

    def push(self, name: str, filename: str) -> None:
        if self.is_remote:
            rclone("copyto", str(self.local / name / filename), f"{self.src}/{name}/{filename}")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_meta(src: Source, name: str) -> dict:
    path = src.local / name / "meta.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def backlog_comments(meta: dict, comments: list[dict]) -> list[dict]:
    t0 = meta.get("video_t0_wall")
    if not t0:
        return []
    return [c for c in comments if c.get("ts_server") and c["ts_server"] < t0 - BACKLOG_SLACK]


def max_gap(times: list[float], duration: float) -> float:
    """Khoảng trống dài nhất (giây) không có sự kiện, tính cả đầu và cuối video."""
    points = [0.0] + sorted(times) + [duration]
    return max(b - a for a, b in zip(points, points[1:]))


def transcript_stats(folder: Path, issues: dict, name: str) -> tuple[str, list[str]]:
    """Cột câu/nói%/bỏ cho bảng check và ghi chú nếu transcript có vấn đề."""
    path = folder / "transcript.json"
    if not path.exists():
        issues["Chưa có transcript (chạy asr/transcribe.py plan + notebook ASR)"].append(name)
        return f"{'-':>5} {'-':>4} {'-':>4}", []
    tr = json.loads(path.read_text(encoding="utf-8"))
    utts = tr.get("utterances", [])
    speech = tr["speech_s"] / tr["audio_duration_s"] if tr.get("audio_duration_s") else 0
    dropped = sum(tr.get("dropped", {}).values())
    notes = []
    if speech < LOW_SPEECH:
        notes.append(f"nói {speech:.0%}")
        issues["Transcript ít tiếng nói: xem video (nhạc, demo không lời, mất tiếng?)"].append(f"{name} ({speech:.0%})")
    repeats = collections.Counter(u["text"] for u in utts if len(u["text"]) >= 20).most_common(1)
    if repeats and repeats[0][1] >= REPEAT_MIN:
        text, n = repeats[0]
        notes.append(f"câu lặp x{n}")
        issues["Một câu lặp lại nhiều lần: ảo giác ASR hoặc audio phát vòng lặp"].append(f"{name} (x{n}: {text[:60]})")
    return f"{len(utts):5} {speech:4.0%} {dropped:4}", notes


def cmd_check(src: Source) -> None:
    print(f"\n{'phiên':44} {'giờ':>5} {'cmt/h':>6} {'user':>5} {'xem TB':>6} {'ghim':>4} "
          f"{'gapCmt':>6} {'gapXem':>6} {'t0chk':>6} {'end_reason':14} {'câu':>5} {'nói':>4} {'bỏ':>4} ghi chú")
    issues = collections.defaultdict(list)
    hours_by_cat = collections.Counter()
    total_comments = 0
    total_utts = 0
    for name in src.sessions():
        meta = read_meta(src, name)
        folder = src.local / name
        if not src.has_media(name):
            issues["Không có video (nên xoá)"].append(name)
            print(f"{name:44} {'-':>5}  không có video")
            continue
        duration = meta.get("video_duration_s") or 0
        comments = read_jsonl(folder / "comments.jsonl")
        viewers = read_jsonl(folder / "viewers.jsonl")
        shop = read_jsonl(folder / "shop_events.jsonl")
        backlog = backlog_comments(meta, comments)
        hours = duration / 3600
        per_hour = len(comments) / hours if hours else 0
        views = [v["viewers"] for v in viewers if v.get("viewers") is not None]
        pops = {s["pop_product_id"] for s in shop if s.get("pop_product_id")}
        t0chk = meta.get("t0_end_check_s")

        notes = []
        if meta.get("exclude"):
            notes.append(f"exclude: {meta.get('exclude_reason') or ''}")
        else:
            hours_by_cat[meta.get("category") or "?"] += hours
            total_comments += len(comments) - len(backlog)
        if backlog:
            notes.append(f"{len(backlog)} comment tồn đọng")
            issues["Có comment tồn đọng (clean sẽ bỏ)"].append(f"{name} ({len(backlog)})")
        if t0chk is not None and abs(t0chk) > 10:
            notes.append("lệch mốc t0")
            issues["Lệch mốc thời gian > 10 giây"].append(f"{name} ({t0chk})")
        if hours >= 1 and per_hour < LOW_ACTIVITY_PER_HOUR and not meta.get("exclude"):
            notes.append("ít tương tác")
            issues["Dài mà rất ít comment: xem video, có thể là host AI hoặc live phát lại"].append(name)
        if meta.get("end_reason") in (None, "unknown"):
            issues["end_reason chưa rõ (bản script cũ)"].append(name)
        if meta.get("exclude"):
            asr_cols = f"{'-':>5} {'-':>4} {'-':>4}"
        else:
            asr_cols, asr_notes = transcript_stats(folder, issues, name)
            notes += asr_notes
            if (folder / "transcript.json").exists():
                total_utts += int(asr_cols.split()[0])

        print(f"{name:44} {hours:5.1f} {per_hour:6.1f} {len({c.get('user_hash') for c in comments}):5} "
              f"{(statistics.mean(views) if views else 0):6.0f} {len(pops):4} "
              f"{max_gap([c['t'] for c in comments], duration) / 60:5.0f}m "
              f"{max_gap([v['t'] for v in viewers], duration) / 60:5.1f}m "
              f"{str(t0chk):>6} {str(meta.get('end_reason')):14} {asr_cols} {'; '.join(notes)}")

    print(f"\nTổng (không tính phiên exclude): {sum(hours_by_cat.values()):.1f} giờ, {total_comments} comment, "
          f"{total_utts} câu transcript")
    for cat, h in hours_by_cat.most_common():
        print(f"  {cat:12} {h:5.1f} giờ")
    print("\nVấn đề:" if issues else "\nKhông thấy vấn đề.")
    for title, names in issues.items():
        print(f"- {title}: {len(names)}")
        for n in names:
            print(f"    {n}")


def cmd_clean(src: Source, apply: bool, excludes: dict[str, str]) -> None:
    mode = "THỰC HIỆN" if apply else "XEM TRƯỚC (thêm --apply để làm thật)"
    print(f"\n== clean {src.src}: {mode}")
    unknown = set(excludes) - set(src.sessions())
    if unknown:
        sys.exit(f"Không có phiên: {', '.join(sorted(unknown))}")

    for name in src.sessions():
        if not src.has_media(name):
            print(f"[xoá] {name}: không có video" + (" (Drive: vào thùng rác)" if src.is_remote else ""))
            if apply:
                src.delete(name)
            continue

        meta = read_meta(src, name)
        changed_meta = False
        comments_path = src.local / name / "comments.jsonl"
        comments = read_jsonl(comments_path)
        backlog = backlog_comments(meta, comments)
        if backlog:
            print(f"[lọc] {name}: bỏ {len(backlog)}/{len(comments)} comment tồn đọng")
            if apply:
                drop = {id(c) for c in backlog}
                kept = [c for c in comments if id(c) not in drop]
                write_jsonl(comments_path, kept)
                src.push(name, "comments.jsonl")
                cleaned = meta.setdefault("cleaned", {})
                cleaned["backlog_comments_removed"] = cleaned.get("backlog_comments_removed", 0) + len(backlog)
                meta["n_comments"] = len(kept)
                changed_meta = True

        if name in excludes and not (meta.get("exclude") and meta.get("exclude_reason") == excludes[name]):
            print(f"[exclude] {name}: {excludes[name]}")
            meta["exclude"] = True
            meta["exclude_reason"] = excludes[name]
            changed_meta = True

        if changed_meta and apply:
            (src.local / name / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                                        encoding="utf-8")
            src.push(name, "meta.json")


def load_shop_groups() -> dict[str, str]:
    groups = {}
    for name in ("channels.csv", "channels_v2.csv", "channels_v3.csv"):  # bản sau đè bản trước nếu trùng kênh
        path = ROOT / "collect" / name
        if path.exists():
            with path.open(encoding="utf-8") as f:
                groups.update({r["unique_id"]: r.get("shop_group") or "" for r in csv.DictReader(f)})
    return groups


def cmd_manifest(src: Source, out: Path) -> None:
    groups = load_shop_groups()
    rows = []
    for name in src.sessions():
        if not src.has_media(name):
            continue
        meta = read_meta(src, name)
        folder = src.local / name
        tr_path = folder / "transcript.json"
        tr = json.loads(tr_path.read_text(encoding="utf-8")) if tr_path.exists() else {}
        rows.append({
            "stream_id": name,
            "use": 0 if meta.get("exclude") else 1,
            "exclude_reason": meta.get("exclude_reason") or "",
            "unique_id": meta.get("unique_id") or "",
            "shop_group": groups.get(meta.get("unique_id"), ""),
            "category": meta.get("category") or "",
            "start": meta.get("video_t0_iso") or "",
            "hours": f"{(meta.get('video_duration_s') or 0) / 3600:.2f}",
            "n_comments": len(read_jsonl(folder / "comments.jsonl")),
            "n_utterances": len(tr.get("utterances", [])) if tr else "",
            "asr_version": tr.get("asr_version", ""),
            "video_url": (f"https://drive.google.com/file/d/{src.ids[name]['video.mp4']}/view"
                          if src.ids[name].get("video.mp4") else ""),
        })

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as f:  # có BOM để Excel đọc đúng tiếng Việt
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    used = [r for r in rows if r["use"]]
    print(f"\n{len(rows)} phiên có video: dùng {len(used)} phiên "
          f"({sum(float(r['hours']) for r in used):.1f} giờ, {len({r['shop_group'] for r in used})} shop_group), "
          f"loại {len(rows) - len(used)} phiên")
    missing = [r["stream_id"] for r in used if not r["shop_group"]]
    if missing:
        print("Chưa có shop_group (thêm kênh vào channels_v2.csv):", ", ".join(missing))
    print(f"Đã ghi {out}")


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Kiểm tra / dọn các phiên live đã quay")
    parser.add_argument("command", choices=["check", "clean", "manifest"])
    parser.add_argument("src", help="thư mục local (data/raw) hoặc remote rclone (gdrive:LiveClip/raw)")
    parser.add_argument("--apply", action="store_true", help="(clean) làm thật; không có thì chỉ in việc sẽ làm")
    parser.add_argument("--exclude", action="append", default=[], metavar="PHIÊN=LÝ_DO",
                        help="(clean) đánh dấu exclude cho phiên, lặp lại được")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "manifest.csv", help="(manifest) file ghi ra")
    args = parser.parse_args()

    excludes = {}
    for item in args.exclude:
        name, sep, reason = item.partition("=")
        if not sep or not reason.strip():
            sys.exit(f"--exclude cần dạng PHIÊN=LÝ_DO: {item}")
        excludes[name.strip()] = reason.strip()

    src = Source(args.src)
    if args.command == "check":
        cmd_check(src)
    elif args.command == "manifest":
        cmd_manifest(src, args.out)
    else:
        cmd_clean(src, args.apply, excludes)


if __name__ == "__main__":
    main()
