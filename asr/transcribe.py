"""
ASR PhoWhisper cho các phiên đã quay: ghi transcript.json vào thư mục từng phiên (local hoặc Drive).

    python asr/transcribe.py plan gdrive:LiveClip/raw --shards 4     # chốt danh sách phiên, chia đều → asr/plan.csv
    python asr/transcribe.py run gdrive:LiveClip/raw --shard 0,1     # chạy phần 0 và 1 của plan (cần GPU)
    python asr/transcribe.py run gdrive:LiveClip/raw --shard 0 --test-minutes 5   # đo tốc độ, không ghi Drive
    python asr/transcribe.py run data/raw --model vinai/PhoWhisper-tiny --device cpu  # thử trên máy, không cần plan

`plan` lấy các phiên có video và không bị exclude, chia vào --shards phần sao cho tổng giờ audio các
phần gần bằng nhau, ghi asr/plan.csv. Mỗi notebook Kaggle chạy một vài phần, nên plan phải chốt trước
(commit vào repo): phiên quay thêm sau đó không làm lệch cách chia, sẽ vào plan đợt sau.

`run` với mỗi phiên:
  1. Tải video.mp4, tách audio 16 kHz mono bằng ffmpeg. Chỗ stream rớt được lấp bằng im lặng để mốc
     thời gian khớp video, tính từ đầu video như `t` trong comments.jsonl.
  2. Silero VAD cắt thành các đoạn có tiếng nói (tối đa MAX_UTT_S giây). Mỗi đoạn là một câu `utt_id`
     trong transcript; đoạn chỉ có nhạc nền bị bỏ qua.
  3. PhoWhisper chép lời từng đoạn theo lô. Đoạn ra chữ rỗng hoặc lặp vòng (Whisper hay "ảo giác" khi
     gặp nhạc) bị bỏ, số lượng ghi trong transcript.json.
Trong lúc GPU chép lời phiên này thì phiên kế tiếp được tải và chạy VAD song song.

Phiên đã có transcript.json thì bỏ qua: guideline gán nhãn trên transcript đã freeze, nên chạy lại
notebook (hết giờ, lỗi giữa chừng) chỉ làm tiếp phần còn thiếu. Đổi model hay tham số thì tăng
PIPELINE_VERSION và chủ động xoá transcript cũ.
"""

import argparse
import collections
import csv
import json
import logging
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PLAN_FILE = Path(__file__).resolve().parent / "plan.csv"
PIPELINE_VERSION = "v1"  # tăng khi đổi tham số dưới đây; asr_version = "<model>@<PIPELINE_VERSION>"
SR = 16000
VAD = dict(threshold=0.5, min_speech_duration_ms=250, min_silence_duration_ms=500, speech_pad_ms=100)
MAX_UTT_S = 15            # đoạn nói liền dài hơn thì VAD cắt ở chỗ ngắt nghỉ gần nhất
MAX_COMPRESSION = 2.4     # chữ nén được hơn mức này là lặp vòng (ngưỡng mặc định của Whisper)
VN = timezone(timedelta(hours=7))

log = logging.getLogger("asr")


def rclone(*args: str) -> str:
    exe = shutil.which("rclone")
    if not exe:
        sys.exit("Không tìm thấy rclone trên PATH")
    result = subprocess.run([exe, *args], capture_output=True, text=True, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(f"rclone {args[0]} lỗi:\n{result.stderr.strip()[-500:]}")
    return result.stdout


def find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg  # máy Windows của nhóm lấy ffmpeg từ imageio-ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


class Source:
    """Thư mục chứa các phiên: local (data/raw) hoặc remote rclone (gdrive:LiveClip/raw)."""

    def __init__(self, src: str, work: Path):
        self.src = src.rstrip("/\\")
        self.is_remote = not Path(src).exists()
        self.work = work
        if self.is_remote:
            listing = json.loads(rclone("lsjson", "-R", "--files-only", self.src))
            self.files = collections.defaultdict(dict)
            for f in listing:
                parts = f["Path"].split("/")
                if len(parts) == 2:
                    self.files[parts[0]][parts[1]] = f["Size"]
        else:
            root = Path(self.src)
            self.files = {d.name: {f.name: f.stat().st_size for f in d.iterdir() if f.is_file()}
                          for d in root.iterdir() if d.is_dir()}

    def sessions(self) -> list[str]:
        return sorted(name for name in self.files if name.startswith("tt_"))

    def has(self, name: str, filename: str) -> bool:
        return self.files.get(name, {}).get(filename, 0) > 0

    def metas(self) -> dict[str, dict]:
        if self.is_remote:
            cache = self.work / "meta"
            rclone("copy", self.src, str(cache), "--include", "*/meta.json")
            base = cache
        else:
            base = Path(self.src)
        result = {}
        for name in self.sessions():
            path = base / name / "meta.json"
            result[name] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        return result

    def fetch_video(self, name: str) -> Path:
        if not self.is_remote:
            return Path(self.src) / name / "video.mp4"
        dst = self.work / "video" / f"{name}.mp4"
        rclone("copyto", f"{self.src}/{name}/video.mp4", str(dst))
        return dst

    def put_transcript(self, name: str, path: Path) -> None:
        if self.is_remote:
            rclone("copyto", str(path), f"{self.src}/{name}/transcript.json")
        else:
            shutil.copyfile(path, Path(self.src) / name / "transcript.json")


# ---------- plan ----------

def cmd_plan(src: Source, shards: int, out: Path) -> None:
    metas = src.metas()
    rows, done = [], 0
    for name in src.sessions():
        meta = metas[name]
        if meta.get("exclude") or not src.has(name, "video.mp4"):
            continue
        if src.has(name, "transcript.json"):  # chỉ chia phần việc còn lại
            done += 1
            continue
        hours = (meta.get("video_duration_s") or 0) / 3600
        rows.append({"stream_id": name, "category": meta.get("category") or "", "hours": hours})
    if not rows:
        sys.exit(f"Không còn phiên nào cần ASR ({done} phiên đã có transcript)")

    # chia tham lam: phiên dài trước, mỗi phiên vào phần đang có ít giờ nhất
    load = [0.0] * shards
    for row in sorted(rows, key=lambda r: (-r["hours"], r["stream_id"])):
        k = min(range(shards), key=lambda i: (load[i], i))
        row["shard"] = k
        load[k] += row["hours"]

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["shard", "stream_id", "category", "hours"])
        for row in sorted(rows, key=lambda r: (r["shard"], r["stream_id"])):
            writer.writerow([row["shard"], row["stream_id"], row["category"], f"{row['hours']:.2f}"])

    print(f"\n{len(rows)} phiên, {sum(load):.1f} giờ audio" + (f" (bỏ {done} phiên đã có transcript)" if done else ""))
    for k in range(shards):
        mine = [r["hours"] for r in rows if r["shard"] == k]
        print(f"  phần {k}: {len(mine):3} phiên, {load[k]:5.1f} giờ, dài nhất {max(mine, default=0):.1f} giờ")
    print(f"Đã ghi {out}")


def read_plan(path: Path, shards: list[int]) -> list[str]:
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    names = [r["stream_id"] for r in rows if int(r["shard"]) in shards]
    if not names:
        sys.exit(f"{path} không có phiên nào thuộc phần {shards}")
    return names


# ---------- run ----------

def load_audio(ffmpeg: str, video: Path, max_seconds: float | None = None) -> np.ndarray:
    # aresample async=1 lấp chỗ rớt stream bằng im lặng, first_pts=0 để mẫu đầu tiên ứng với giây 0 của video
    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(video), "-vn",
           "-af", "aresample=async=1:first_pts=0", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    if max_seconds:
        cmd[-1:-1] = ["-t", str(max_seconds)]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg lỗi: {result.stderr.decode(errors='replace')[-300:]}")
    return np.frombuffer(result.stdout, np.int16).astype(np.float32) / 32768


def compression_ratio(text: str) -> float:
    data = text.encode("utf-8")
    return len(data) / len(zlib.compress(data))


class PhoWhisper:
    def __init__(self, model_id: str, device: str, batch_size: int, num_beams: int):
        import huggingface_hub
        import torch
        import transformers
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.torch = torch
        self.model_id = model_id
        self.revision = huggingface_hub.model_info(model_id).sha  # ghi lại đúng bản model đã dùng
        self.processor = WhisperProcessor.from_pretrained(model_id, revision=self.revision)
        model = WhisperForConditionalGeneration.from_pretrained(model_id, revision=self.revision).to(device)
        self.model = (model.half() if device.startswith("cuda") else model).eval()
        self.device = device
        self.batch_size = batch_size
        self.num_beams = num_beams
        self.versions = {"transformers": transformers.__version__, "torch": torch.__version__}

    def __call__(self, clips: list[np.ndarray]) -> list[str]:
        texts = []
        for i in range(0, len(clips), self.batch_size):
            batch = self.processor.feature_extractor(clips[i:i + self.batch_size], sampling_rate=SR,
                                                     return_tensors="pt", return_attention_mask=True)
            feats = batch.input_features.to(self.device, self.model.dtype)
            with self.torch.inference_mode():
                ids = self.model.generate(feats, attention_mask=batch.attention_mask.to(self.device),
                                          language="vi", task="transcribe", num_beams=self.num_beams)
            texts += self.processor.batch_decode(ids, skip_special_tokens=True)
        return texts


def prepare(src: Source, name: str, ffmpeg: str, vad_model, max_seconds: float | None):
    """Tải video, tách audio, chạy VAD. Chạy ở luồng nền trong lúc GPU làm phiên trước."""
    from silero_vad import get_speech_timestamps
    import torch

    video = src.fetch_video(name)
    try:
        audio = load_audio(ffmpeg, video, max_seconds)
    finally:
        if src.is_remote:
            video.unlink(missing_ok=True)
    spans = get_speech_timestamps(torch.from_numpy(audio), vad_model, sampling_rate=SR,
                                  max_speech_duration_s=MAX_UTT_S, **VAD)
    return audio, [(s["start"], s["end"]) for s in spans]


def transcribe_session(asr: PhoWhisper, name: str, audio: np.ndarray, spans: list[tuple[int, int]]) -> dict:
    texts = asr([audio[a:b] for a, b in spans])
    utterances, dropped = [], collections.Counter()
    for (a, b), text in zip(spans, texts):
        text = unicodedata.normalize("NFC", re.sub(r"\s+", " ", text).strip())
        if not text:
            dropped["empty"] += 1
            continue
        if compression_ratio(text) > MAX_COMPRESSION:
            dropped["repetitive"] += 1
            continue
        utterances.append({"utt_id": f"u{len(utterances) + 1:04d}", "start": round(a / SR, 2),
                           "end": round(b / SR, 2), "text": text})
    return {
        "stream_id": name,
        "asr_version": f"{asr.model_id.split('/')[-1].lower()}@{PIPELINE_VERSION}",
        "model": asr.model_id,
        "model_revision": asr.revision,
        "params": {"vad": {**VAD, "max_speech_duration_s": MAX_UTT_S}, "num_beams": asr.num_beams,
                   "max_length": asr.model.generation_config.max_length, "max_compression": MAX_COMPRESSION,
                   "language": "vi"},
        "tools": {**asr.versions, "silero_vad": version("silero-vad")},
        "audio_duration_s": round(len(audio) / SR, 2),
        "speech_s": round(sum(b - a for a, b in spans) / SR, 2),
        "dropped": dict(dropped),
        "created": datetime.now(VN).isoformat(timespec="seconds"),
        "utterances": utterances,
    }


def cmd_run(src: Source, names: list[str], args) -> None:
    started = time.time()
    todo = [n for n in names if src.has(n, "video.mp4") and not src.has(n, "transcript.json")]
    skipped = len(names) - len(todo)
    log.info("%d phiên cần chạy%s", len(todo), f", bỏ qua {skipped} phiên đã có transcript/không có video"
             if skipped else "")
    if args.test_minutes:
        todo = todo[:1]
    if not todo:
        return

    from silero_vad import load_silero_vad
    ffmpeg = find_ffmpeg()
    vad_model = load_silero_vad()
    asr = PhoWhisper(args.model, args.device, args.batch_size, args.num_beams)
    log.info("Model %s @ %s trên %s", asr.model_id, asr.revision[:10], args.device)
    keep = args.keep or src.work / "transcripts"
    keep.mkdir(parents=True, exist_ok=True)
    max_seconds = args.test_minutes * 60 if args.test_minutes else None

    def time_left() -> bool:
        return not args.stop_after_hours or time.time() - started < args.stop_after_hours * 3600

    done_audio = done_wall = 0.0
    with ThreadPoolExecutor(1) as pool:
        upcoming = pool.submit(prepare, src, todo[0], ffmpeg, vad_model, max_seconds)
        for i, name in enumerate(todo):
            current = upcoming
            if current is None:
                log.info("Hết %.1f giờ (--stop-after-hours), dừng; còn %d phiên cho lượt sau",
                         args.stop_after_hours, len(todo) - i)
                break
            upcoming = (pool.submit(prepare, src, todo[i + 1], ffmpeg, vad_model, max_seconds)
                        if i + 1 < len(todo) and time_left() else None)
            try:
                audio, spans = current.result()
                t = time.time()
                result = transcribe_session(asr, name, audio, spans)
                wall = time.time() - t
            except Exception as ex:  # một phiên lỗi không làm dừng cả lượt
                log.error("[%d/%d] %s: lỗi %s", i + 1, len(todo), name, ex)
                continue
            out = keep / f"{name}.json"
            out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
            done_audio += result["audio_duration_s"]
            done_wall += wall
            log.info("[%d/%d] %s: %.0f phút audio, %d câu, bỏ %s, GPU %.1f phút (x%.0f thời gian thực)",
                     i + 1, len(todo), name, result["audio_duration_s"] / 60, len(result["utterances"]),
                     result["dropped"] or 0, wall / 60, result["audio_duration_s"] / max(wall, 1e-6))
            if args.test_minutes:
                log.info("Chạy thử: không ghi lên nguồn, bản ở %s", out)
            else:
                try:
                    src.put_transcript(name, out)
                except Exception as ex:
                    log.error("%s: ghi transcript lên nguồn lỗi, bản sao vẫn ở %s: %s", name, out, ex)
    if done_wall:
        log.info("Xong: %.1f giờ audio trong %.1f giờ GPU (x%.0f)", done_audio / 3600, done_wall / 3600,
                 done_audio / done_wall)


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    log.setLevel(logging.INFO)  # chỉ log của script; httpx/huggingface in mỗi request ở mức INFO
    parser = argparse.ArgumentParser(description="ASR PhoWhisper → transcript.json cho các phiên live")
    parser.add_argument("command", choices=["plan", "run"])
    parser.add_argument("src", help="thư mục local (data/raw) hoặc remote rclone (gdrive:LiveClip/raw)")
    parser.add_argument("--plan", type=Path, default=PLAN_FILE, help="file plan (mặc định asr/plan.csv)")
    parser.add_argument("--shards", type=int, default=4, help="(plan) số phần cần chia")
    parser.add_argument("--shard", help="(run) các phần cần chạy, vd 0 hoặc 0,1; bỏ trống = mọi phiên trong src")
    parser.add_argument("--model", default="vinai/PhoWhisper-large")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--work", type=Path, default=Path(tempfile.gettempdir()) / "liveclip_asr",
                        help="thư mục tạm để tải video")
    parser.add_argument("--keep", type=Path, help="nơi giữ bản sao transcript (mặc định <work>/transcripts)")
    parser.add_argument("--stop-after-hours", type=float, default=0, help="không bắt đầu phiên mới sau chừng này giờ")
    parser.add_argument("--test-minutes", type=float, help="chỉ chạy N phút đầu của 1 phiên để đo tốc độ, không ghi lên nguồn")
    args = parser.parse_args()

    src = Source(args.src, args.work)
    if args.command == "plan":
        cmd_plan(src, args.shards, args.plan)
    else:
        names = read_plan(args.plan, [int(k) for k in args.shard.split(",")]) if args.shard else src.sessions()
        cmd_run(src, names, args)


if __name__ == "__main__":
    main()
