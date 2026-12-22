"""Live ASR worker (Milestone M7): live stream audio -> VAD -> Gipformer (CPU) -> sentence split -> Kafka.

Opens ffmpeg on a live FLV/HLS URL (or local video file for offline testing) piping 16 kHz mono
PCM (`-f s16le pipe:`), segments speech via streaming VAD (Silero VAD when cached/available,
with energy-based RMS VAD fallback), transcribes each segment on CPU with Gipformer
(`asr/thu_gipformer.recognizer`), buffers the last 60 seconds of words, splits into sentences
(pause >= 1s or 18s long; with LIVECLIP_PUNCT=1, vibert-capu punctuation as in `asr/resegment.py`),
finalizes sentences ending > 10s before the buffer tail, and publishes `live.sentences`
(`asr="gipformer"`, `t = end`).

Run:
    .venv/Scripts/python.exe stream/asr_worker.py --stream-id tt_demo_20261127_1200 --url <flv_or_mp4> --t0 <epoch>
    .venv/Scripts/python.exe stream/asr_worker.py --stream-id tt_demo --url clip.mp4 --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
import common  # noqa: E402

common.ensure_repo_paths()
import frames  # noqa: E402
import resegment  # noqa: E402
from resegment import spread  # noqa: E402

SR = 16000
FRAME_MS = 32  # 512 samples @ 16kHz (matches Silero VAD frame size)
FRAME_SAMPLES = int(SR * FRAME_MS / 1000)
AUDIO_FILTER = "dynaudnorm=f=250:g=15:p=0.9:m=30"  # max gain x30 (~30 dB); "" = off (--audio-filter "")
PUNCT_CTX = 12  # words already sent that the punctuation model still sees before the buffer


class StreamingVAD:
    """Streaming speech segmenter (uses Silero VAD if loaded, else RMS energy VAD)."""

    def __init__(self, min_silence_s: float = 0.5, max_speech_s: float = 15.0,
                 min_speech_s: float = 0.35, energy_thresh: float = 0.012,
                 silero_model=None):
        self.min_silence_s = min_silence_s
        self.max_speech_s = max_speech_s
        self.min_speech_s = min_speech_s
        self.energy_thresh = energy_thresh
        self.silero = silero_model

        self._in_speech = False
        self._buf: list[np.ndarray] = []
        self._speech_start_s = 0.0
        self._silence_dur_s = 0.0
        self._cursor_s = 0.0

    def _is_speech(self, frame: np.ndarray) -> bool:
        if self.silero is not None:
            import torch
            prob = float(self.silero(torch.from_numpy(frame), SR).item())
            return prob >= 0.5
        rms = float(np.sqrt(np.mean(frame * frame) + 1e-12))
        return rms >= self.energy_thresh

    def feed(self, pcm_f32: np.ndarray) -> list[tuple[float, float, np.ndarray]]:
        """Feed float32 16kHz mono samples; returns finalized (start_s, end_s, audio) segments."""
        out: list[tuple[float, float, np.ndarray]] = []
        n = len(pcm_f32)
        pos = 0
        while pos + FRAME_SAMPLES <= n:
            frame = pcm_f32[pos : pos + FRAME_SAMPLES]
            pos += FRAME_SAMPLES
            frame_dur = FRAME_SAMPLES / SR
            speech = self._is_speech(frame)

            if speech:
                if not self._in_speech:
                    self._in_speech = True
                    self._speech_start_s = self._cursor_s
                    self._buf = []
                self._silence_dur_s = 0.0
                self._buf.append(frame)
            elif self._in_speech:
                self._buf.append(frame)
                self._silence_dur_s += frame_dur
                if self._silence_dur_s >= self.min_silence_s:
                    seg = self._flush_segment(self._cursor_s + frame_dur - self._silence_dur_s)
                    if seg is not None:
                        out.append(seg)

            self._cursor_s += frame_dur
            if self._in_speech and (self._cursor_s - self._speech_start_s) >= self.max_speech_s:
                seg = self._flush_segment(self._cursor_s)
                if seg is not None:
                    out.append(seg)
        return out

    def flush(self) -> list[tuple[float, float, np.ndarray]]:
        if not self._in_speech or not self._buf:
            return []
        seg = self._flush_segment(self._cursor_s)
        return [seg] if seg is not None else []

    def _flush_segment(self, end_s: float) -> tuple[float, float, np.ndarray] | None:
        audio = np.concatenate(self._buf) if self._buf else np.zeros(0, dtype=np.float32)
        start_s = self._speech_start_s
        self._in_speech = False
        self._buf = []
        self._silence_dur_s = 0.0
        if end_s - start_s < self.min_speech_s or len(audio) < int(0.1 * SR):
            return None
        return (round(start_s, 3), round(end_s, 3), audio)


def punct_enabled() -> bool:
    return os.environ.get("LIVECLIP_PUNCT", "").strip().lower() in ("1", "true", "on")


def words_enabled() -> bool:
    """v2: also send every speech segment to `live.words` at once (a sentence waits for 10 s of later speech)."""
    return os.environ.get("LIVECLIP_WORDS", "").strip().lower() in ("1", "true", "on")


def load_punctuator(threads: int = 2) -> Callable[[list[str]], list[str]]:
    """vibert-capu on CPU: words -> the mark after each word. Loads in the background so a live room does not lose its
    first seconds; the first call waits for it. A load error is raised by that call (SentenceBuffer then falls back)."""
    err: list[BaseException] = []

    def load() -> None:
        try:
            import torch
            torch.set_num_threads(threads)
            resegment.load_punct(resegment.PUNCT_MODEL, "cpu")
        except BaseException as ex:  # noqa: BLE001
            err.append(ex)

    th = threading.Thread(target=load, daemon=True)
    th.start()

    def mark(words: list[str]) -> list[str]:
        th.join()
        if err:
            raise RuntimeError(f"cannot load {resegment.PUNCT_MODEL}: {err[0]}") from err[0]
        return resegment.punctuate(words, resegment.PUNCT_MODEL, "cpu")

    return mark


@dataclass
class SentenceBuffer:
    """Rolling 60-second word buffer that commits sentences ending > 10s before buffer tail.

    Gipformer writes no punctuation, so a host who talks without 1s pauses was cut every `max_sent_s` in the middle of
    sentences (midora 21/12: 95 of 98 sentences). `punct` (load_punctuator) adds the marks and the cut is then the
    offline one, `resegment.make_sentences`."""
    stream_id: str
    window_s: float = 60.0
    commit_lag_s: float = 10.0
    pause_cut_s: float = 1.0
    max_sent_s: float = 18.0
    words: list[dict[str, Any]] = field(default_factory=list)
    utt_seq: int = 0
    msg_seq: int = 0
    punct: Callable[[list[str]], list[str]] | None = None
    ctx: list[str] = field(default_factory=list)

    def add_vad_text(self, start_s: float, end_s: float, text: str) -> None:
        text = " ".join((text or "").lower().split())
        if not text:
            return
        # Drop hallucinated high-rate segments (> 12 words/sec for >= 6 words, matches resegment.py)
        wlist = text.split()
        dur = max(0.05, end_s - start_s)
        if len(wlist) >= 6 and (len(wlist) / dur) > 12.0:
            return
        for w in spread(text, start_s, end_s):
            self.words.append({"w": w["w"], "start": float(w["start"]), "end": float(w["end"])})
        # Cap memory to recent window_s + slack
        if self.words:
            cutoff = self.words[-1]["end"] - (self.window_s + 30.0)
            if self.words[0]["end"] < cutoff:
                self.words = [w for w in self.words if w["end"] >= cutoff]

    def _split_words(self, words: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        """Group words into sentence spans using punctuation / pause >= pause_cut_s / max_sent_s."""
        if not words:
            return []
        sents: list[list[dict[str, Any]]] = []
        cur: list[dict[str, Any]] = [words[0]]
        for w in words[1:]:
            prev = cur[-1]
            pause = w["start"] - prev["end"]
            dur = w["end"] - cur[0]["start"]
            end_punct = prev["w"].endswith((".", "?", "!"))
            if end_punct or pause >= self.pause_cut_s or dur >= self.max_sent_s:
                sents.append(cur)
                cur = [w]
            else:
                cur.append(w)
        if cur:
            sents.append(cur)
        return sents

    def _groups(self) -> list[tuple[list[dict[str, Any]], str]]:
        """(words, text) of every sentence in the buffer, the last one possibly unfinished."""
        if self.punct is not None:
            try:
                marks = self.punct(self.ctx + [w["w"] for w in self.words])[len(self.ctx):]
                out, i = [], 0
                for s in resegment.make_sentences(self.words, marks):
                    n = len(s["text"].split())  # one token per word: marks are glued to the word
                    out.append((self.words[i:i + n], s["text"]))
                    i += n
                if i != len(self.words):
                    raise ValueError(f"{i} words in sentences, {len(self.words)} in buffer")
                return out
            except Exception as ex:  # noqa: BLE001
                print(f"[asr_worker] punctuation off, cutting by pause/length: {ex}", flush=True)
                self.punct = None
        return [(g, " ".join(w["w"] for w in g).strip()) for g in self._split_words(self.words)]

    def commit(self, flush_all: bool = False) -> list[dict[str, Any]]:
        """Commit completed sentences ending at least `commit_lag_s` before latest word (or all if flush_all)."""
        if not self.words:
            return []
        tail_t = self.words[-1]["end"]
        groups = self._groups()
        emitted: list[dict[str, Any]] = []
        kept_words: list[dict[str, Any]] = []
        for idx, (grp, txt) in enumerate(groups):
            g_end = grp[-1]["end"]
            is_last = idx == len(groups) - 1
            if flush_all or (not is_last and (tail_t - g_end) >= self.commit_lag_s):
                self.utt_seq += 1
                self.msg_seq += 1
                self.ctx = (self.ctx + [w["w"] for w in grp])[-PUNCT_CTX:]
                if txt:
                    emitted.append(common.make_envelope(self.stream_id, g_end, self.msg_seq, {
                        "utt_id": f"s{self.utt_seq:04d}",
                        "start": round(grp[0]["start"], 2),
                        "end": round(g_end, 2),
                        "text": txt,
                        "asr": "gipformer",
                    }))
            else:
                kept_words.extend(grp)
        self.words = kept_words
        return emitted


def load_seq(path: str | Path) -> tuple[int, int]:
    """Last sentence and message numbers a previous worker of the same room wrote (0, 0 if none)."""
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return int(d.get("utt", 0)), int(d.get("msg", 0))
    except (OSError, ValueError, TypeError, AttributeError):
        return 0, 0


def save_seq(path: str | Path, utt: int, msg: int) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps({"utt": utt, "msg": msg}), encoding="utf-8")
    os.replace(tmp, p)


def transcribe_segment(rec, audio_f32: np.ndarray) -> str:
    st = rec.create_stream()
    st.accept_waveform(SR, audio_f32)
    rec.decode_streams([st])
    return " ".join((st.result.text or "").lower().split())


def speech_wall(end: float, t0: float, open_wall: float, start: float, readrate: float) -> float | None:
    """Wall clock (epoch s) when the host finished a sentence ending at `end`: a live room counts from the recorder's
    t0, a file read at `readrate` from the moment ffmpeg opened it. None when a file is read as fast as possible."""
    if t0:
        return round(t0 + end, 3)
    if readrate > 0:
        return round(open_wall + (end - start) / readrate, 3)
    return None


def run_worker(args, send_fn: Callable[[str, str, dict], None] | None = None, rec=None) -> list[dict[str, Any]]:
    """Stream audio from ffmpeg -> VAD -> Gipformer -> SentenceBuffer -> Kafka. `rec`: an already loaded recognizer
    (file_room.py loads it before starting its clock, so the first download does not put ASR behind the comments)."""
    from thu_gipformer import recognizer  # noqa: E402

    ffmpeg = frames.find_ffmpeg()
    use_punct = getattr(args, "punct", None)
    punct = load_punctuator() if (punct_enabled() if use_punct is None else use_punct) else None
    if rec is None:
        rec = recognizer(args.version, args.quant, args.threads, args.method)
    vad = StreamingVAD()
    buf = SentenceBuffer(stream_id=args.stream_id, punct=punct)
    emitted_all: list[dict[str, Any]] = []
    # 2/12: asr_launcher restarts a worker whose stream connection dropped while the room is still live; the new
    # worker must go on from the last sentence number, or its s0001... would overwrite the room's first sentences
    # (sentences are upserted by (stream_id, utt_id)). The file is written before each send, so it never lags.
    seq_file = getattr(args, "seq_file", None)
    if seq_file:
        buf.utt_seq, buf.msg_seq = load_seq(seq_file)
        if buf.utt_seq:
            print(f"[asr_worker] Continuing {args.stream_id} after s{buf.utt_seq:04d} (restarted)", flush=True)

    def publish(msgs: list[dict[str, Any]]) -> None:
        if msgs and seq_file:
            save_seq(seq_file, buf.utt_seq, buf.msg_seq)
        for msg in msgs:
            msg["ts_wall"] = speech_wall(msg["end"], args.t0, open_wall, start, readrate)
            emitted_all.append(msg)
            if send_fn:
                send_fn(common.TOPIC_SENTENCES, args.stream_id, msg)

    close_fn = None
    if send_fn is None and not args.dry_run:
        from kafka import KafkaProducer  # type: ignore
        prod = KafkaProducer(bootstrap_servers=args.bootstrap,
                             key_serializer=lambda k: k.encode("utf-8"),
                             value_serializer=common.encode_json)
        send_fn = lambda topic, key, val: prod.send(topic, key=key, value=val)  # noqa: E731
        close_fn = lambda: (prod.flush(), prod.close())  # noqa: E731

    start = float(getattr(args, "start", 0.0) or 0.0)
    end = getattr(args, "end", None)
    readrate = float(getattr(args, "readrate", 0.0) or 0.0)
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error"]
    if readrate > 0:  # 28/11: read a file at replay pace (1 = real time, 5 = x5) instead of as fast as possible
        cmd += ["-readrate", f"{readrate:g}"]
    if start > 0:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", args.url]
    if end is not None and float(end) > start:
        cmd += ["-t", f"{float(end) - start:.3f}"]
    # 28/11: some rooms are very quiet (CeraVe at night -44 LUFS vs -16..-25 for normal speech); the VAD then hears no
    # speech at all. dynaudnorm raises the level frame by frame, in real time, before VAD and ASR.
    af = getattr(args, "audio_filter", None)
    af = AUDIO_FILTER if af is None else af
    cmd += ["-vn", "-ac", "1", "-ar", str(SR)] + (["-af", af] if af else []) + ["-f", "s16le", "pipe:1"]
    open_wall = time.time()
    # t of a sentence = seconds from the start of the video: live -> wall clock vs the recorder's t0; file -> --start
    clock_offset = round(open_wall - args.t0, 3) if args.t0 else start
    print(f"[asr_worker] Starting stream={args.stream_id} url={args.url} clock_offset_s={clock_offset}", flush=True)

    # stderr goes to this worker's log (asr_launcher writes it to data/stream/logs/asr_<sid>.log): it says why a live
    # stream ended, and a PIPE nobody reads would block ffmpeg once a flaky stream fills it with errors
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=None)
    chunk_bytes = FRAME_SAMPLES * 2 * 16  # ~0.512s per read
    early, n_early = words_enabled(), 0

    def hear(segments) -> None:
        nonlocal n_early
        for s0, s1, seg_audio in segments:
            text = transcribe_segment(rec, seg_audio)
            if text:
                a, b = s0 + clock_offset, s1 + clock_offset
                if early and send_fn:
                    n_early += 1
                    send_fn(common.TOPIC_WORDS, args.stream_id, common.make_envelope(args.stream_id, b, n_early, {
                        "start": round(a, 2), "end": round(b, 2), "text": text, "asr": "gipformer",
                        "ts_wall": speech_wall(b, args.t0, open_wall, start, readrate)}))
                buf.add_vad_text(a, b, text)
            publish(buf.commit(flush_all=False))

    try:
        assert proc.stdout is not None
        while True:
            raw = proc.stdout.read(chunk_bytes)
            if not raw:
                break
            pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            hear(vad.feed(pcm))
        hear(vad.flush())
        publish(buf.commit(flush_all=True))
    finally:
        if sys.exc_info()[0] is not None and proc.poll() is None:
            proc.kill()  # stopped early: ffmpeg would block forever on a pipe nobody reads
        proc.wait()
        if close_fn:
            close_fn()
    print(f"[asr_worker] Finished stream={args.stream_id}: {len(emitted_all)} sentences emitted "
          f"(ffmpeg exit {proc.returncode})", flush=True)
    return emitted_all


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stream-id", required=True)
    ap.add_argument("--url", required=True, help="Live FLV/HLS stream URL or local video/audio file")
    ap.add_argument("--t0", type=float, default=0.0, help="Epoch timestamp t0 from collect_live.py for clock alignment")
    ap.add_argument("--bootstrap", default=common.KAFKA_BOOTSTRAP)
    ap.add_argument("--version", default="1.5")
    ap.add_argument("--quant", default="fp32", choices=["fp32", "int8"])
    ap.add_argument("--method", default="modified_beam_search", choices=["modified_beam_search", "greedy_search"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true", help="Transcribe and print sentences without sending to Kafka")
    ap.add_argument("--audio-filter", default=None, help=f"ffmpeg audio filter before VAD (default {AUDIO_FILTER!r}; '' = none)")
    ap.add_argument("--readrate", type=float, default=0.0,
                    help="file input: read at this multiple of real time (1 = live pace, 5 = x5; 0 = as fast as possible)")
    ap.add_argument("--start", type=float, default=0.0, help="file input: start second")
    ap.add_argument("--end", type=float, default=None, help="file input: end second")
    ap.add_argument("--seq-file", default=None,
                    help="JSON with the last sentence/message numbers of this room; read at start, written as "
                         "sentences go out (asr_launcher passes it so a restarted worker goes on numbering)")
    ap.add_argument("--punct", action=argparse.BooleanOptionalAction, default=None,
                    help="add punctuation (vibert-capu, needs torch + transformers) before cutting sentences "
                         "(default: LIVECLIP_PUNCT)")
    args = ap.parse_args()
    msgs = run_worker(args)
    if args.dry_run:
        for m in msgs[:10]:
            print(f"  {m['utt_id']} [{m['start']:.1f}-{m['end']:.1f}] {m['text']}")


if __name__ == "__main__":
    main()
