"""v2 frame check (22/12): a picture that has stopped moving, and a room that is too dark. No model, no new connection
to TikTok: one grey 160x280 frame every few seconds from the HLS copy the page already plays (asr_launcher.py).

    hinh_tinh   almost the whole picture (STILL_CELLS of 16) has not moved for HOLD_S: frozen video, or a still image
                left on screen with nobody in front of it
    thieu_sang  mean brightness under DARK for HOLD_S

The plan's rule was "more than 8 of 16 cells still" (TikTok allows a still image on up to half of the screen). Measured
on six recorded rooms, it fires about 90% of the time on a normal room with a fixed camera: a wall behind the host is as
still as a picture. So a still image that covers part of the screen beside a moving host is NOT detected here.

    python stream/frame_check.py              # Docker: service `frame_check`, profile v2
"""
from __future__ import annotations

import collections
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "stream"), str(ROOT / "video")]
import alerts  # noqa: E402
import common  # noqa: E402
import v2_loop  # noqa: E402

SOURCE = "frame_check@1"
TOPICS = [common.TOPIC_SESSIONS, common.TOPIC_COMMENTS, common.TOPIC_VIEWERS]   # only for the room clock
HLS_DIR = common.STREAM_DIR / "hls"
EVERY_S = 5.0
W, H, GRID = 160, 280, 4
HOLD_S = 30.0
MAX_GAP_S = 20.0      # frames further apart than this say nothing about what happened in between
MOVED = 3.0           # mean change of a cell (0-255); video noise on a frozen picture stays under it
STILL_CELLS = 15
DARK = 45.0           # the darkest recorded room (dim on purpose) stays at 58 or more


def cells_changed(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return d.reshape(GRID, H // GRID, GRID, W // GRID).mean(axis=(1, 3))


class Watch:
    """Alerts of one room from its frames (t, grey HxW array)."""

    def __init__(self, stream_id: str):
        self.stream_id = stream_id
        self.frames: collections.deque = collections.deque()    # (t, frame) of the last HOLD_S
        self.open: dict[str, dict[str, Any]] = {}

    def add(self, t: float, frame: np.ndarray, ts_wall: float | None) -> list[dict[str, Any]]:
        if self.frames and not 0 < t - self.frames[-1][0] <= MAX_GAP_S:
            self.frames.clear()
        self.frames.append((t, frame))
        while len(self.frames) > 1 and self.frames[1][0] <= t - HOLD_S:
            self.frames.popleft()
        if t - self.frames[0][0] < HOLD_S:
            return self.close(t) if len(self.frames) == 1 else []
        still = np.max([cells_changed(frame, f) for _, f in list(self.frames)[:-1]], axis=0) < MOVED
        bright = [float(f.mean()) for _, f in self.frames]
        n = int(still.sum())
        out = self.step("hinh_tinh", n >= STILL_CELLS, ts_wall, 3, "Hình đứng yên hơn 30 giây",
                        "Kiểm tra camera, đường truyền hoặc tắt ảnh đang che màn hình", {"cells": n})
        return out + self.step("thieu_sang", max(bright) < DARK, ts_wall, 2, "Hình quá tối",
                               "Bật thêm đèn hoặc tăng sáng camera để khách thấy rõ sản phẩm",
                               {"brightness": round(sum(bright) / len(bright))})

    def step(self, kind: str, true: bool, ts_wall, severity: int, title: str, suggest: str, evidence: dict) -> list[dict]:
        if true and kind not in self.open:
            self.open[kind] = alerts.make_alert(self.stream_id, kind, "khung", self.frames[0][0], title, SOURCE,
                                                severity=severity, suggest=suggest, evidence=evidence, ts_wall=ts_wall)
            return [self.open[kind]]
        return [self.done(kind, self.frames[-1][0])] if not true and kind in self.open else []

    def done(self, kind: str, t: float) -> dict[str, Any]:
        return {**self.open.pop(kind), "state": "xong", "t_end": round(t, 1)}

    def close(self, t: float) -> list[dict[str, Any]]:
        return [self.done(k, t) for k in list(self.open)]


class Room(v2_loop.RoomClock):
    def __init__(self, stream_id: str):
        super().__init__(stream_id)
        self.watch = Watch(stream_id)
        self.segment = ""

    def add(self, topic: str, msg: dict[str, Any], recv: float) -> None:
        self.tick(topic, msg, recv)


def last_segment(room_dir: Path) -> Path | None:
    try:
        names = [x.strip() for x in (room_dir / "index.m3u8").read_text(encoding="utf-8").splitlines()
                 if x.strip() and not x.startswith("#")]
    except OSError:
        return None
    seg = room_dir / Path(names[-1]).name if names else None
    return seg if seg is not None and seg.exists() else None


def grab(path: Path) -> np.ndarray | None:
    """First frame of a segment, grey and stretched to WxH."""
    import frames
    cmd = [frames.find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-threads", "1", "-i", str(path), "-an",
           "-frames:v", "1", "-vf", f"scale={W}:{H},format=gray", "-f", "rawvideo", "pipe:"]
    try:
        raw = subprocess.run(cmd, capture_output=True, timeout=10).stdout
    except subprocess.TimeoutExpired:
        return None
    return np.frombuffer(raw, np.uint8).reshape(H, W) if len(raw) == W * H else None


class Service:
    def __init__(self, producer=None, hls_dir: Path = HLS_DIR) -> None:
        self.rooms = v2_loop.Rooms(Room)
        self.out = v2_loop.AlertOut(producer)
        self.hls_dir = hls_dir

    def look(self, r: Room, now: float) -> list[dict[str, Any]]:
        if r.ended_t is not None:
            return r.watch.close(r.now_t(now))
        seg = last_segment(self.hls_dir / r.stream_id)
        if seg is None or seg.name == r.segment:
            return []                         # not a live room, or no new video since last time
        frame = grab(seg)
        if frame is None:
            return []
        r.segment = seg.name
        wall = seg.stat().st_mtime
        return r.watch.add(max(0.0, r.now_t(now) - (now - wall) * r.speed), frame, round(wall, 3))

    def flush(self, conn, now: float) -> str:
        for r in self.rooms.active(now):
            for a in self.look(r, now):
                self.out.put(a)
        n = self.out.flush(conn)
        return f"{n} alerts" if n else ""


def main() -> None:
    args = v2_loop.cli(__doc__).parse_args()
    svc = Service(v2_loop.alert_producer(args.bootstrap))
    v2_loop.run("frame_check", TOPICS, svc.rooms.add, svc.flush, args.bootstrap, args.pg_dsn, args.lookback_hours, EVERY_S)


if __name__ == "__main__":
    main()
