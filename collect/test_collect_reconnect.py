"""Tests for collect_live.py keeping a room alive through network drops (12/12: cerave ended at 18 min on a websocket
drop, maonau99 at 24 min on a live-check timeout after ffmpeg stopped; both lives were still on).

    python collect/test_collect_reconnect.py      # last line must be OK

1. Segment.restart with a real ffmpeg on a local file: parts go on numbering in the same folder and parts.csv gets
   the second run's parts shifted to the room clock.
2. LiveSession.run with a fake TikTok client and fake segment: a dropped websocket is reopened, a failing live check
   does not end the room, ffmpeg restarts in place (no _p2), and LiveEndEvent still ends it.
"""
import argparse
import asyncio
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collect_live as C  # noqa: E402

_real_sleep = asyncio.sleep


async def fast_sleep(s, *a, **kw):
    return await _real_sleep(min(s, 0.01), *a, **kw)


# ---------- 1. real ffmpeg ----------

async def _segment_restart(tmp: Path) -> None:
    ff = C.ffmpeg_exe()
    src = tmp / "src.ts"
    subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=10",
                    "-f", "lavfi", "-i", "sine=frequency=440", "-t", "4", "-g", "10", "-c:v", "mpeg2video",
                    "-c:a", "mp2", "-f", "mpegts", str(src)], check=True)
    seg = C.Segment(tmp / "room", ff, str(src), max_seconds=60, chunk_seconds=1)
    await seg.start()
    await seg.proc.wait()  # a file input ends at once: stands in for the stream dropping
    run1 = C.read_parts_csv(seg.parts_csv)
    assert len(run1) >= 3, run1
    # a live stream runs in real time: the next run starts after the content of the first one
    await _real_sleep(4.5)
    await seg.restart(str(src))
    await seg.proc.wait()
    rows = await seg.settle_parts()
    names = [r[0] for r in rows]
    assert len(names) == len(set(names)) == 2 * len(run1), names
    assert names[len(run1)] == f"part_{len(run1):05d}.ts", names  # numbering goes on
    off = seg.run_lists[0]["offset"]
    assert off >= 4.5, off
    got = rows[len(run1)][1] - rows[0][1]
    assert abs(got - off) < 0.01, (got, off)  # run 2 starts at its wall offset from t0
    assert all(b[1] >= a[1] for a, b in zip(rows, rows[1:])), rows
    seg.comments.close(); seg.shop.close(); seg.viewers.close(); seg.captions.close(); seg.engagement.close()
    seg._ffmpeg_log.close()
    assert await seg.finalize_parts({}) is True
    meta = __import__("json").loads((seg.folder / "meta.json").read_text(encoding="utf-8"))
    assert meta["ffmpeg_runs"] == 2 and meta["n_parts"] == len(rows), meta
    assert seg.sync_parts() == 0, "rows copied twice"
    print(f"  [PASS] Segment.restart: {len(run1)} + {len(run1)} parts in one folder, run 2 at +{off:.1f}s")


# ---------- 2. fake client + segment ----------

class FakeProc:
    def __init__(self):
        self.done = asyncio.Event()
        self.returncode = None

    def end(self):
        self.returncode = 1
        self.done.set()

    async def wait(self):
        await self.done.wait()
        return self.returncode


class FakeWriter:
    count = 0


class FakeSegment:
    made = []

    def __init__(self, folder, ffmpeg, url, max_seconds, audio_only=False, chunk_seconds=0):
        self.folder, self.url, self.chunk_seconds = Path(folder), url, chunk_seconds
        self.proc, self.t0, self.run, self.restarts = FakeProc(), time.time(), 1, []
        self.comments = FakeWriter()
        FakeSegment.made.append(self)

    async def start(self):
        pass

    async def restart(self, url):
        self.run += 1
        self.restarts.append(url)
        self.proc = FakeProc()

    def t(self, wall):
        return round(wall - self.t0, 2)

    @property
    def recording(self):
        return self.proc.returncode is None

    async def stop(self, grace=0.0):
        self.proc.end()

    async def finalize(self, meta):
        self.meta = meta
        return True


class FakeWeb:
    def __init__(self, live_answers):
        self.live_answers = list(live_answers)  # True / False / Exception, consumed in order; then True
        self.checks = 0

    async def fetch_is_live(self, room_id=None):
        self.checks += 1
        a = self.live_answers.pop(0) if self.live_answers else True
        if isinstance(a, Exception):
            raise a
        return a

    async def fetch_room_info(self):
        return ROOM_INFO

    async def close(self):
        pass


ROOM_INFO = {"stream_url": {"flv_pull_url": {"HD1": "http://cdn/x.flv"}}}


class FakeClient:
    def __init__(self, web, ws_plan):
        self.web, self.ws_plan, self.starts = web, list(ws_plan), 0
        self.room_id, self.room_info, self.connected = 42, ROOM_INFO, False

    async def start(self, **kw):
        self.starts += 1
        self.connected = True
        plan = self.ws_plan.pop(0) if self.ws_plan else ("wait", None)

        async def ws():
            kind, after = plan
            if kind == "drop":
                await _real_sleep(after)
                self.connected = False
                raise ConnectionError("no close frame received or sent")
            await asyncio.Event().wait()  # stays open
        return asyncio.create_task(ws())

    async def disconnect(self):
        self.connected = False
        self.room_id = None  # like TikTokLive: disconnect clears the room id


class FakeKafka:
    def __init__(self):
        self.events = []

    def emit(self, topic, sid, t, payload):
        self.events.append((topic, sid, payload.get("event")))

    def flush(self):
        pass

    def close(self):
        pass


def make_session(web, ws_plan):
    args = argparse.Namespace(out="unused", quality="hd", max_hours=1, max_parts=5, chunk_seconds=300, kafka=None)
    s = C.LiveSession("shop", args, {"category": "x"}, "salt", room_id=42)
    s.client, s.kafka = FakeClient(web, ws_plan), FakeKafka()
    return s


async def _ws_drop() -> None:
    """cerave 12/12: websocket drops at 18 min while live; must reconnect, then end on LiveEndEvent."""
    FakeSegment.made.clear()
    s = make_session(FakeWeb([True]), [("drop", 0.05), ("wait", None)])
    run = asyncio.create_task(s.run())
    while s.client.starts < 2:
        await _real_sleep(0.01)
    assert not run.done(), s.end_reason
    await s.on_live_end(None)
    await asyncio.wait_for(run, 5)
    assert s.end_reason == "live_end" and s.client.starts == 2, (s.end_reason, s.client.starts)
    assert len(FakeSegment.made) == 1 and s.part == 1
    ev = [e[2] for e in s.kafka.events]
    assert ev == ["start", "end"], ev
    print("  [PASS] websocket drop: reconnected in the same room, ended on LiveEndEvent")


async def _ffmpeg_stop_check_timeout() -> None:
    """maonau99 12/12: ffmpeg stops, the live check times out once; must restart ffmpeg in place, not end."""
    FakeSegment.made.clear()
    s = make_session(FakeWeb([TimeoutError("connect timeout")]), [("wait", None)])
    run = asyncio.create_task(s.run())
    while not FakeSegment.made:
        await _real_sleep(0.01)
    seg = FakeSegment.made[0]
    seg.proc.end()
    while not seg.restarts:
        await _real_sleep(0.01)
        assert not run.done(), s.end_reason
    assert seg.restarts == ["http://cdn/x.flv"] and s.client.web.checks == 2
    await s.on_live_end(None)
    await asyncio.wait_for(run, 5)
    assert s.end_reason == "live_end" and len(FakeSegment.made) == 1, (s.end_reason, len(FakeSegment.made))
    ev = [e[2] for e in s.kafka.events]
    assert ev == ["start", "stream_url", "end"], ev
    assert len({e[1] for e in s.kafka.events}) == 1, "events left the room's stream_id"
    print("  [PASS] ffmpeg stop + live-check timeout: ffmpeg restarted in place, stream_url sent, one room")


async def _real_end() -> None:
    """The websocket closes and TikTok says the live is over: end the room (no endless reconnects)."""
    FakeSegment.made.clear()
    s = make_session(FakeWeb([False]), [("drop", 0.05)])
    await asyncio.wait_for(s.run(), 5)
    assert s.end_reason == "live_end" and s.client.starts == 1, (s.end_reason, s.client.starts)
    print("  [PASS] websocket closed + not live: room ended once")


async def _ws_never_back() -> None:
    """Websocket cannot be reopened: keep recording video until ffmpeg stops and the live check says ended."""
    FakeSegment.made.clear()
    web = FakeWeb([True])
    s = make_session(web, [("drop", 0.05)])

    async def fail_start(**kw):
        s.client.starts += 1
        raise RuntimeError("sign server down")
    first = s.client.start
    calls = {"n": 0}

    async def start(**kw):
        calls["n"] += 1
        return await (first(**kw) if calls["n"] == 1 else fail_start(**kw))
    s.client.start = start
    run = asyncio.create_task(s.run())
    while calls["n"] < 1 + len(C.WS_RETRY_WAITS):
        await _real_sleep(0.01)
    await _real_sleep(0.05)
    assert not run.done(), s.end_reason
    web.live_answers = [False]
    FakeSegment.made[0].proc.end()
    await asyncio.wait_for(run, 5)
    assert s.end_reason == "live_end", s.end_reason
    print("  [PASS] websocket never back: video kept recording until the stream ended")


def main() -> None:
    asyncio.sleep = fast_sleep
    real_segment, C.Segment = C.Segment, FakeSegment
    try:
        asyncio.run(_ws_drop())
        asyncio.run(_ffmpeg_stop_check_timeout())
        asyncio.run(_real_end())
        asyncio.run(_ws_never_back())
    finally:
        asyncio.sleep = _real_sleep
        C.Segment = real_segment
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:  # Windows: ffmpeg may hold a file
        asyncio.run(_segment_restart(Path(d)))
    print("OK")


if __name__ == "__main__":
    main()
