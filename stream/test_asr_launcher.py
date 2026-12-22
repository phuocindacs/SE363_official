"""asr_launcher restarts a live room's ASR worker / HLS copy that exits before the room's end event (2/12).

Tân 29/11, room Olay: TikTok closed the ASR worker's own connection, the worker exited 0 and was never started again,
so the room had no host speech until the recorder reconnected as _p2. Checks, with dummy child processes:
  - Keeper: restart after an early exit, back-off doubling on quick exits, giving up, restart flag for the command
  - Launcher: live start -> ASR + HLS; replay ignored; ASR exit -> restarted; HLS restart appends to its playlist;
    end event -> both stopped, no more restarts
  - asr_worker --seq-file: a restarted worker goes on numbering (s0005 after s0004) instead of overwriting s0001
No Kafka, no Gipformer (a fake recognizer), needs ffmpeg (imageio-ffmpeg in .venv).

Run:
    .venv/Scripts/python.exe stream/test_asr_launcher.py
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
import asr_launcher  # noqa: E402
import asr_worker  # noqa: E402

PY = sys.executable
QUICK = [PY, "-c", "pass"]
LONG = [PY, "-c", "import time; time.sleep(60)"]


def test_keeper_backoff(tmp: Path) -> None:
    said, flags = [], []

    def cmd(restart: bool) -> list[str]:
        flags.append(restart)
        return QUICK

    with open(tmp / "k.log", "a", encoding="utf-8") as log:
        k = asr_launcher.Keeper("ASR", "r1", cmd, log, quick_s=30, restart_s=1, restart_max_s=4, give_up=3,
                                say=said.append)
        k.start(now=0)
        k.proc.wait()
        k.tick(now=100)  # lived 100 s: a normal early exit, first back-off
        assert k.next_at == 101 and k.failed == 0, (k.next_at, k.failed)
        k.tick(now=100.5)
        assert k.runs == 1
        k.tick(now=101)
        assert k.runs == 2
        delays = []
        while not k.done and k.runs < 10:  # each run now dies 1 s after it starts (within quick_s)
            k.proc.wait()
            now = k.started + 1
            k.tick(now=now)
            if k.done:
                break
            delays.append(k.next_at - now)
            k.tick(now=k.next_at)
        assert delays == [2, 4], delays  # 1 * 2**1, then capped at 4
        assert k.done and k.runs == 4, (k.done, k.runs)
        k.tick(now=10_000)
        assert k.runs == 4, "restarted after giving up"
    assert flags == [False, True, True, True], flags
    assert any("giving up" in m for m in said), said
    print(f"  [PASS] Keeper: restart, back-off {delays}, give up after 3 quick exits; restart flag {flags}")


def test_launcher_rooms(tmp: Path) -> None:
    asr_launcher.LOG_DIR = tmp / "logs"
    asr_launcher.HLS_DIR = tmp / "hls"
    said, hls_calls, asr_calls = [], [], []

    def worker_fn(sid, url, t0, args):
        asr_calls.append((sid, url, t0))
        return QUICK  # the worker's stream "drops" at once

    def hls_fn(url, out, append=False):
        hls_calls.append(append)
        return QUICK if len(hls_calls) == 1 else LONG  # HLS drops once, then keeps running

    args = argparse.Namespace(no_hls=False, bootstrap="x:1", threads=1)
    la = asr_launcher.Launcher(args, worker_fn=worker_fn, hls_fn=hls_fn,
                               keeper_kw={"restart_s": 0.2, "say": said.append})
    la.on_event({"source": "replay", "event": "start", "stream_url": "f.mp4"}, "replay1")
    assert not la.rooms, "replay rooms carry their own sentences"
    la.on_event({"source": "live", "event": "start", "stream_url": "http://x/live.flv", "video_t0_wall": 1700000000.5},
                "live1")
    room = la.rooms["live1"]
    room["asr"].proc.wait()
    room["hls"].proc.wait()
    deadline = time.monotonic() + 10
    while (room["asr"].runs < 2 or room["hls"].runs < 2) and time.monotonic() < deadline:
        la.tick()
        time.sleep(0.05)
    assert room["asr"].runs >= 2 and room["hls"].runs == 2, (room["asr"].runs, room["hls"].runs)
    assert asr_calls[0] == ("live1", "http://x/live.flv", 1700000000.5) and len(set(asr_calls)) == 1, asr_calls
    assert hls_calls[:2] == [False, True], hls_calls  # the restart appends to the playlist
    hls_proc = room["hls"].proc
    assert hls_proc.poll() is None
    # 12/12: the recorder reopened the stream with a new link -> the next ASR restart uses it
    la.on_event({"source": "live", "event": "stream_url", "stream_url": "http://x/live2.flv"}, "live1")
    n = len(asr_calls)
    deadline = time.monotonic() + 10
    while len(asr_calls) == n and time.monotonic() < deadline:
        la.tick()
        time.sleep(0.05)
    assert asr_calls[-1] == ("live1", "http://x/live2.flv", 1700000000.5), asr_calls[-1]
    la.on_event({"source": "live", "event": "end"}, "live1")
    assert not la.rooms and hls_proc.poll() is not None, "end event must stop the HLS copy"
    runs_at_end = room["asr"].runs
    for _ in range(5):
        la.tick()
        time.sleep(0.05)
    assert room["asr"].runs == runs_at_end, "restarted after the end event"
    assert (tmp / "logs" / "asr_live1.log").exists()
    print(f"  [PASS] Launcher: ASR restarted ({room['asr'].runs} runs), HLS restarted with append, "
          f"new link after stream_url, stopped on end; replay ignored")


def test_hls_append_flag() -> None:
    first = asr_launcher.hls_cmd("u", Path("o"))
    again = asr_launcher.hls_cmd("u", Path("o"), append=True)
    assert first[first.index("-hls_flags") + 1] == "delete_segments+omit_endlist"
    assert again[again.index("-hls_flags") + 1] == "delete_segments+omit_endlist+append_list"
    cmd = asr_launcher.worker_cmd("sid9", "u", 1.0, argparse.Namespace(bootstrap="b", threads=2))
    assert cmd[cmd.index("--seq-file") + 1].endswith("asr_sid9.seq.json"), cmd
    print("  [PASS] HLS restart uses append_list; worker gets --seq-file")


class FakeStream:
    def __init__(self):
        self.result = SimpleNamespace(text="")

    def accept_waveform(self, sr, audio):
        self.result.text = "xin chào cả nhà"


class FakeRec:
    def create_stream(self):
        return FakeStream()

    def decode_streams(self, streams):
        pass


def test_worker_continues_numbering(tmp: Path) -> None:
    sys.path.insert(0, str(ROOT / "video"))
    import frames  # noqa: E402
    wav = tmp / "bursts.wav"
    # 4 tone bursts of 2 s with 1.5 s of silence between: the energy VAD hears 4 "sentences"
    subprocess.run([frames.find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "aevalsrc=0.3*sin(2*PI*440*t)*lt(mod(t\\,3.5)\\,2):s=16000:d=14", str(wav)], check=True)
    seq = tmp / "logs" / "asr_room.seq.json"
    assert asr_worker.load_seq(seq) == (0, 0)
    ids = []
    for _ in range(2):  # the second run is the launcher's restart of the same room
        sent = []
        a = argparse.Namespace(stream_id="room", url=str(wav), t0=0.0, bootstrap="x:1", dry_run=False,
                               audio_filter="", readrate=0.0, start=0.0, end=None, seq_file=str(seq))
        asr_worker.run_worker(a, send_fn=lambda topic, key, msg: sent.append(msg), rec=FakeRec())
        ids.append([(m["utt_id"], m["seq"]) for m in sent if "utt_id" in m])  # LIVECLIP_WORDS=1 adds early segments
    first, second = ids
    assert len(first) == 4 and len(second) == 4, ids
    assert [u for u, _ in first] == ["s0001", "s0002", "s0003", "s0004"], first
    assert [u for u, _ in second] == ["s0005", "s0006", "s0007", "s0008"], second
    assert [s for _, s in second] == [5, 6, 7, 8], second
    assert asr_worker.load_seq(seq) == (8, 8)
    # 22/12: LIVECLIP_WORDS=1 also sends each segment at once; the sentences stay the same
    os.environ["LIVECLIP_WORDS"], sent = "1", []
    try:
        a.seq_file = str(tmp / "logs" / "asr_words.seq.json")
        asr_worker.run_worker(a, send_fn=lambda topic, key, msg: sent.append((topic, msg)), rec=FakeRec())
    finally:
        del os.environ["LIVECLIP_WORDS"]
    words, sents = ([m for t, m in sent if t == x] for x in ("live.words", "live.sentences"))
    assert [(m["utt_id"], m["seq"]) for m in sents] == first and sent[0][0] == "live.words", sent
    assert [m["seq"] for m in words] == [1, 2, 3, 4] and "utt_id" not in words[0] and abs(words[0]["t"] - words[0]["end"]) < 0.01
    assert " ".join(m["text"] for m in words) == " ".join(m["text"] for m in sents)
    seq.write_text("not json", encoding="utf-8")
    assert asr_worker.load_seq(seq) == (0, 0)
    print(f"  [PASS] asr_worker --seq-file: run 1 {first[0][0]}..{first[-1][0]}, restart {second[0][0]}..{second[-1][0]}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        t = Path(d)
        test_keeper_backoff(t)
        test_launcher_rooms(t)
        test_hls_append_flag()
        test_worker_continues_numbering(t)
    print("ALL ASR LAUNCHER TESTS PASSED")
