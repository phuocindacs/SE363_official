"""Open and stop rooms from the web page (28/11): the API runs the same scripts one would type by hand.

    live link   -> collect/collect_live.py --user <channel> --kafka ... (records + streams comments/viewers/pins);
                   stream/asr_launcher.py (started once with the API) then starts ASR + HLS for the room
    video file  -> stream/file_room.py (paced ASR + the session's comments/viewers if it has them)
    video URL   -> ffmpeg copies it to data/uploads/<room>/video.mp4 first, then as a video file
    Drive link  -> gdrive.py downloads it once to data/uploads/drive_<file id>/video.mp4 (reused next time), then as a
                   video file

Jobs live in this process (they stop with the API container). Only for a local demo machine: anyone who can open
the page can start processes, so do not expose the API port beyond localhost.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import unicodedata
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "stream"))
import common  # noqa: E402
import shop_catalog  # noqa: E402

try:  # server.py imports this file as a plain module (stream/api on sys.path); also allow `stream.api.manager`
    from . import gdrive
except ImportError:
    import gdrive  # noqa: E402

UPLOADS = common.DATA_DIR / "uploads"
LOGS = common.STREAM_DIR / "logs"
ROOMS = common.STREAM_DIR / "rooms"  # <room>.json: video path and start offset, read by server.video_info
LIVE_RAW = common.DATA_DIR / "raw"
VIDEO_DIRS = {"raw": common.RAW_DIR, "raw_chain": common.DATA_DIR / ".cache" / "gdrive_LiveClip_raw_chain",
              "uploads": UPLOADS, "live": LIVE_RAW}
BOOTSTRAP = os.environ.get("KAFKA_BOOTSTRAP", common.KAFKA_BOOTSTRAP)


def slug(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").lower()[:40] or "video"


def stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


_ISSUED_SIDS: set[str] = set()
_SID_LOCK = threading.Lock()


def unique_sid(base: str) -> str:
    """Ids carry a one-second stamp, so two opens of one video in the same second (double click, two users) used to
    share a room id and their sentences overwrote each other. A taken id gets a counter."""
    with _SID_LOCK:
        sid, n = base, 2
        while sid in _ISSUED_SIDS or (ROOMS / f"{sid}.json").exists():
            sid, n = f"{base}_{n}", n + 1
        _ISSUED_SIDS.add(sid)
        return sid


def channel_from_link(text: str) -> str:
    """'https://www.tiktok.com/@cerave.vietnam_official/live?x=1', '@cerave.vietnam_official' or the bare name."""
    text = text.strip()
    m = re.search(r"@([A-Za-z0-9._]+)", text)
    if m:
        return m.group(1)
    if re.fullmatch(r"[A-Za-z0-9._]+", text):
        return text
    raise ValueError("Không đọc được tên kênh. Dán link dạng tiktok.com/@tenkenh/live hoặc chỉ tên kênh.")


def write_room(sid: str, info: dict) -> None:
    ROOMS.mkdir(parents=True, exist_ok=True)
    (ROOMS / f"{sid}.json").write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")


def read_room(sid: str) -> dict:
    f = ROOMS / f"{sid}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


class Job:
    def __init__(self, kind: str, label: str, sid: str = ""):
        self.id = f"{kind}_{stamp()}_{os.getpid() % 1000}{len(JOBS)}"
        self.kind, self.label, self.sid = kind, label, sid
        self.proc: subprocess.Popen | None = None
        self.status = "starting"
        self.message = ""
        self.started = time.time()
        self.log = LOGS / f"job_{self.id}.log"

    def tail(self, n: int = 6) -> list[str]:
        if not self.log.exists():
            return []
        lines = self.log.read_text(encoding="utf-8", errors="replace").splitlines()
        return [ln for ln in lines if "Warning: You are sending" not in ln][-n:]

    def to_dict(self) -> dict:
        self.refresh()
        return {"id": self.id, "kind": self.kind, "label": self.label, "sid": self.sid, "status": self.status,
                "message": self.message, "started": self.started, "log": self.tail()}

    def refresh(self) -> None:
        if self.proc is None or self.status in ("stopped", "failed", "done"):
            return
        code = self.proc.poll()
        if self.kind == "live" and not self.sid:
            self.sid = find_live_sid(self.label, self.started)
            if self.sid:
                self.status = "running"
                write_room(self.sid, {"source": "live"})  # marks the room as ours, see end_orphan_rooms
        if code is None:
            return
        text = "\n".join(self.tail(30))
        if self.kind == "live" and not self.sid:
            self.status = "failed"
            if "không live" in text:
                self.message = f"Kênh @{self.label} hiện không live."
            elif "không tồn tại" in text:
                self.message = f"Không tìm thấy kênh @{self.label} (hoặc kênh chưa từng live)."
            elif "18+" in text:
                self.message = "Live giới hạn 18+, phải đăng nhập mới xem được: không quay."
            else:
                self.message = "Không mở được live, xem log."
        else:
            self.status = "done" if code == 0 else ("stopped" if self.status == "stopping" else "failed")


JOBS: dict[str, Job] = {}
_LOCK = threading.Lock()
_LAUNCHER: subprocess.Popen | None = None


def spawn(job: Job, cmd: list[str]) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    log = open(job.log, "a", encoding="utf-8")
    job.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT),
                                env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"})
    if job.status == "starting" and job.kind != "live":
        job.status = "running"


def ensure_launcher() -> None:
    """One ASR + HLS launcher for live rooms, started with the API (env LIVECLIP_START_LAUNCHER=1)."""
    global _LAUNCHER
    if os.environ.get("LIVECLIP_START_LAUNCHER") != "1":
        return
    if _LAUNCHER is not None and _LAUNCHER.poll() is None:
        return
    LOGS.mkdir(parents=True, exist_ok=True)
    log = open(LOGS / "asr_launcher.log", "a", encoding="utf-8")
    _LAUNCHER = subprocess.Popen([sys.executable, str(ROOT / "stream" / "asr_launcher.py"), "--bootstrap", BOOTSTRAP],
                                 stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT),
                                 env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"})


def end_orphan_rooms(running: list[dict], send) -> list[str]:
    """A restarted API has no child processes, so a room it opened that still says `running` will never get its
    `end` event: send it here, so the jobs close its products and the page stops waiting. `running` = session rows
    plus `t` (end of the last sentence). Rooms replayed from the command line have no room file and are left alone."""
    ended = []
    for r in running:
        sid = r["stream_id"]
        if not read_room(sid):
            continue
        body = {"event": "end", "shop": r.get("shop") or "", "channel": r.get("channel") or "",
                "source": r.get("source") or "", "speed": float(r.get("speed") or 1)}
        # seq far above the dead producer's counter so it is never taken for a duplicate
        send(common.TOPIC_SESSIONS, sid, common.make_envelope(sid, float(r.get("t") or 0.0), 10**9, body))
        ended.append(sid)
    return ended


def find_live_sid(channel: str, since: float) -> str:
    """collect_live.py names the folder tt_<channel>_<YYYYmmdd_HHMM>; pick the newest one made after the job."""
    best, best_t = "", 0.0
    if LIVE_RAW.exists():
        for d in LIVE_RAW.glob(f"tt_{channel}_*"):
            t = d.stat().st_mtime
            if t >= since - 5 and t > best_t:
                best, best_t = d.name, t
    return best


def feature_args(feats: dict | None) -> list[str]:
    """Optional steps chosen on the form (stream/features.py), passed on to the script that sends the room's start event."""
    return ["--features", json.dumps(feats, ensure_ascii=False)] if feats else []


def start_live(link: str, minutes: float, category: str = "", feats: dict | None = None) -> Job:
    channel = channel_from_link(link)
    with _LOCK:  # one recorder per channel: a second click must not start another one writing the same room folder
        for j in JOBS.values():
            j.refresh()
            if j.kind == "live" and j.label == channel and j.status in ("starting", "running", "stopping"):
                return j
    ensure_launcher()
    job = Job("live", channel)
    cmd = [sys.executable, str(ROOT / "collect" / "collect_live.py"), "--user", channel, "--chunk-seconds", "300",
           "--kafka", BOOTSTRAP, "--out", str(LIVE_RAW)]
    if minutes > 0:  # 0 = until the live ends (collect_live exits by itself then); the page's Stop button still works
        cmd += ["--stop-after-hours", f"{max(1.0, minutes) / 60:.4f}"]
    if category:
        cmd += ["--category", category]
    spawn(job, cmd + feature_args(feats))
    with _LOCK:
        JOBS[job.id] = job
    return job


def video_channel(name: str) -> str:
    """TikTok channel of a recorded session (its folder name says so); '' for an uploaded or Drive video."""
    ch = shop_catalog.channel_of(name)  # a name of another form comes back as it was, without the "__..." part
    return "" if ch == name.split("__", 1)[0] else ch


def local_videos() -> list[dict]:
    """Session videos already on this machine (cache of Drive sessions, chain recordings, uploads)."""
    out = []
    for kind, base in VIDEO_DIRS.items():
        if not base.exists():
            continue
        for d in base.iterdir():
            v = d / "video.mp4"
            if not v.exists():
                continue
            out.append({"key": f"{kind}/{d.name}", "name": d.name, "where": kind,
                        "size_gb": round(v.stat().st_size / 1e9, 2),
                        "has_comments": (d / "comments.jsonl").exists() and (d / "comments.jsonl").stat().st_size > 0,
                        "channel": video_channel(d.name)})
    return sorted(out, key=lambda x: x["name"])


def start_file(video: Path, sid: str, speed: float, events_dir: Path | None, start: float = 0.0,
               end: float | None = None, source: str = "local", label: str = "", feats: dict | None = None) -> Job:
    write_room(sid, {"video": str(video), "start": start, "source": source})
    job = Job("file", label or sid, sid)
    cmd = [sys.executable, str(ROOT / "stream" / "file_room.py"), "--video", str(video), "--stream-id", sid,
           "--speed", f"{speed:g}", "--start", f"{start:g}", "--source", source, "--bootstrap", BOOTSTRAP]
    if end is not None:
        cmd += ["--end", f"{end:g}"]
    if events_dir is not None:
        cmd += ["--events-dir", str(events_dir)]
    spawn(job, cmd + feature_args(feats))
    with _LOCK:
        JOBS[job.id] = job
    return job


def start_local(key: str, speed: float, with_events: bool, start: float = 0.0, end: float | None = None,
                feats: dict | None = None) -> Job:
    kind, _, name = key.partition("/")
    base = VIDEO_DIRS.get(kind)
    if base is None or not (base / name / "video.mp4").exists():
        raise ValueError(f"Không thấy video {key}")
    d = base / name
    sid = unique_sid(f"{name}__run_{datetime.now().strftime('%m%d_%H%M%S')}")
    ev = d if with_events and (d / "comments.jsonl").exists() else None
    return start_file(d / "video.mp4", sid, speed, ev, start, end, source="local", label=name, feats=feats)


def new_upload_sid(name: str) -> str:
    return unique_sid(f"up_{slug(Path(name).stem)}_{stamp()}")


def start_drive(url: str, speed: float, feats: dict | None = None) -> Job:
    """Google Drive share link: download once into uploads/drive_<id>/ (the room id starts with that folder name so
    server.video_info finds the video), then play it like a local video. No comments: Drive gives only the file."""
    try:
        fid = gdrive.file_id(url)
    except gdrive.DriveError as ex:
        raise ValueError(str(ex)) from ex
    folder = f"drive_{fid}"
    out = UPLOADS / folder / "video.mp4"
    sid = unique_sid(f"{folder}__run_{datetime.now().strftime('%m%d_%H%M%S')}")
    job = Job("file", f"Drive {fid[:12]}…", sid)
    job.status = "downloading"
    with _LOCK:  # a second click while the same file is downloading must not start another writer on the same .part
        for j in JOBS.values():
            if j.sid.startswith(folder + "__") and j.status == "downloading":
                return j
        JOBS[job.id] = job

    def progress(done: int, total: int) -> None:
        job.message = f"Đang tải từ Drive: {done / 1e9:.2f}/{total / 1e9:.2f} GB" if total else \
            f"Đang tải từ Drive: {done / 1e9:.2f} GB"

    def worker():
        if not out.exists():  # a finished download is renamed from .part, so an existing file is complete
            try:
                gdrive.download(fid, out, progress)
            except Exception as ex:  # any error must end the job, or it stays "downloading" and blocks a retry
                job.status = "failed"
                job.message = str(ex) if isinstance(ex, gdrive.DriveError) else f"Tải từ Drive lỗi: {ex}"
                return
        job.message = ""
        write_room(sid, {"video": str(out), "start": 0.0, "source": "upload"})
        cmd = [sys.executable, str(ROOT / "stream" / "file_room.py"), "--video", str(out), "--stream-id", sid,
               "--speed", f"{speed:g}", "--source", "upload", "--bootstrap", BOOTSTRAP]
        job.status = "starting"
        spawn(job, cmd + feature_args(feats))

    threading.Thread(target=worker, daemon=True).start()
    return job


def start_url(url: str, speed: float, feats: dict | None = None) -> Job:
    if not re.match(r"^https?://", url.strip()):
        raise ValueError("Link video phải bắt đầu bằng http:// hoặc https://")
    if "tiktok.com/@" in url:
        raise ValueError("Đây là link kênh TikTok: dùng mục Link TikTok live.")
    if gdrive.is_drive_link(url):
        return start_drive(url, speed, feats)
    sid = new_upload_sid(url.rstrip("/").split("/")[-1].split("?")[0] or "link")
    out = UPLOADS / sid / "video.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    job = Job("file", url[:60], sid)
    job.status = "downloading"
    with _LOCK:
        JOBS[job.id] = job

    def worker():
        sys.path.insert(0, str(ROOT / "video"))
        import frames  # noqa: E402
        LOGS.mkdir(parents=True, exist_ok=True)
        with open(job.log, "a", encoding="utf-8") as log:
            r = subprocess.run([frames.find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-i", url.strip(),
                                "-c", "copy", "-movflags", "+faststart", str(out)], stdout=log, stderr=subprocess.STDOUT)
        if r.returncode != 0 or not out.exists():
            job.status, job.message = "failed", "Không tải được video từ link này (cần link trực tiếp tới mp4/m3u8)."
            return
        write_room(sid, {"video": str(out), "start": 0.0, "source": "upload"})
        cmd = [sys.executable, str(ROOT / "stream" / "file_room.py"), "--video", str(out), "--stream-id", sid,
               "--speed", f"{speed:g}", "--source", "upload", "--bootstrap", BOOTSTRAP]
        job.status = "starting"
        spawn(job, cmd + feature_args(feats))

    threading.Thread(target=worker, daemon=True).start()
    return job


def stop(job_id: str) -> Job:
    job = JOBS.get(job_id)
    if job is None:
        raise KeyError(job_id)
    if job.proc is not None and job.proc.poll() is None:
        job.status = "stopping"
        # live: SIGINT lets collect_live end the room cleanly (end event, meta.json); file_room handles SIGTERM
        job.proc.send_signal(signal.SIGINT if job.kind == "live" and os.name != "nt" else signal.SIGTERM)
    return job


def jobs() -> list[dict]:
    with _LOCK:
        items = list(JOBS.values())
    return [j.to_dict() for j in sorted(items, key=lambda j: -j.started)]
