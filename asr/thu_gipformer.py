"""So chữ PhoWhisper (đang dùng) với Gipformer (g-group-ai-lab, Zipformer RNN-T 68M, chạy ONNX trên CPU) trên đúng
biên câu của sentences.json, để quyết có đổi ASR không (21/11).

Giữ nguyên biên câu nên nếu đổi ASR thì nhãn không phải gán lại (chỉ thay chữ). Mỗi đoạn thử: cắt audio cả khoảng
một lần bằng ffmpeg (16 kHz mono, qua `rclone serve http` như video/frames.py), rồi chạy Gipformer trên từng câu.

    .venv/Scripts/python asr/thu_gipformer.py run tt_locknlockvietnam_20261025_1103 13:20-14:50 28:00-29:45
    .venv/Scripts/python asr/thu_gipformer.py run --preset         # các đoạn PhoWhisper sai đã biết
Kết quả: data/asr_thu/gipformer_<phiên>.md (bảng câu: giờ, chữ cũ, chữ mới) + .json.
Cần: sherpa-onnx, soundfile, huggingface_hub (uv pip install sherpa-onnx sherpa-onnx-core soundfile huggingface_hub).
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "video"))
sys.path.insert(0, str(ROOT / "collect"))
sys.path.insert(0, str(ROOT / "pipeline"))
import frames  # noqa: E402
import sessions  # noqa: E402
from tien_ich import hms  # noqa: E402

SR = 16000
REPO = {"1.5": "g-group-ai-lab/gipformer1.5-68M-rnnt", "1": "g-group-ai-lab/gipformer-68M-rnnt"}
CACHE = ROOT / "data" / ".cache" / "gdrive_LiveClip_raw"
OUT = ROOT / "data" / "asr_thu"
# đoạn PhoWhisper-large nghe sai đã thấy khi soi lỗi tách món (21/11) và phiên điện tử chữ méo (29/10)
PRESET = {
    "tt_locknlockvietnam_20261025_1103": ["13:15-14:50", "28:00-29:45", "36:15-36:50", "42:40-43:20", "49:40-50:35"],
    "tt_ugreenofficial.vn_20261027_0803": ["39:55-40:30", "1:09:40-1:10:45"],
    "tt_prettyskin.vietnam_20261027_0922": ["3:20-4:20", "1:00:00-1:00:45"],
    "tt_bibomartofficial_20261027_0803": ["53:05-53:50", "1:16:20-1:17:20"],
    "tt_anker.vietnam.official_20261027_1002": ["10:00-13:00"],
}


def secs(x: str) -> float:
    parts = [float(p) for p in x.split(":")]
    return sum(p * 60 ** i for i, p in enumerate(reversed(parts)))


def recognizer(version: str, quant: str, threads: int, method: str):
    import sherpa_onnx
    from huggingface_hub import hf_hub_download
    suffix = ".int8.onnx" if quant == "int8" else ".onnx"
    get = lambda f: hf_hub_download(repo_id=REPO[version], filename=f)  # noqa: E731
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=get("encoder" + suffix), decoder=get("decoder" + suffix), joiner=get("joiner" + suffix),
        tokens=get("tokens.txt"), num_threads=threads, sample_rate=SR, feature_dim=80, decoding_method=method)


def cut_audio(ffmpeg: str, url: str, t0: float, t1: float) -> np.ndarray:
    raw = subprocess.run([ffmpeg, "-v", "error", "-ss", f"{t0:.2f}", "-i", url, "-t", f"{t1 - t0:.2f}", "-vn",
                          "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def cmd_run(args) -> None:
    jobs = {s: list(r) for s, r in PRESET.items()} if args.preset else {args.session: args.ranges}
    rec = recognizer(args.version, args.quant, args.threads, args.method)
    ffmpeg = frames.find_ffmpeg()
    OUT.mkdir(parents=True, exist_ok=True)
    src = sessions.Source(args.src)
    with frames.video_root(src) as root:
        for sid, ranges in jobs.items():
            utts = json.loads((CACHE / sid / "sentences.json").read_text(encoding="utf-8"))["utterances"]
            rows, audio_s, cpu_s = [], 0.0, 0.0
            for r in ranges:
                a, b = (secs(x) for x in r.split("-"))
                sel = [u for u in utts if u["start"] < b and u["end"] > a]
                if not sel:
                    continue
                t0, t1 = sel[0]["start"], sel[-1]["end"]
                wav = cut_audio(ffmpeg, f"{root}/{sid}/video.mp4", t0, t1)
                for u in sel:
                    seg = wav[int((u["start"] - t0) * SR):int((u["end"] - t0) * SR)]
                    began = time.time()
                    st = rec.create_stream()
                    st.accept_waveform(SR, seg)
                    rec.decode_streams([st])
                    cpu_s += time.time() - began
                    audio_s += len(seg) / SR
                    rows.append({"range": r, "utt_id": u["utt_id"], "start": u["start"], "end": u["end"],
                                 "phowhisper": (u.get("text") or "").strip(), "gipformer": st.result.text.strip()})
            tag = f"gipformer{args.version}-{args.quant}"
            (OUT / f"{tag}_{sid}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
            md = [f"# {sid}: PhoWhisper-large (đang dùng) và Gipformer {args.version} {args.quant}", "",
                  f"{len(rows)} câu, {audio_s:.0f} giây audio, Gipformer chạy {cpu_s:.1f} giây CPU "
                  f"(x{audio_s / max(cpu_s, 1e-9):.0f} thời gian thực). Nghe video ở giờ ghi bên trái để xem bên nào đúng.",
                  ""]
            for r in ranges:
                md += [f"## {r}", "", "| câu | giờ | PhoWhisper | Gipformer |", "|---|---|---|---|"]
                md += [f"| {x['utt_id']} | {hms(x['start'])} | {x['phowhisper']} | {x['gipformer']} |"
                       for x in rows if x["range"] == r]
                md.append("")
            path = OUT / f"{tag}_{sid}.md"
            path.write_text("\n".join(md), encoding="utf-8")
            print(f"{sid}: {len(rows)} câu, {audio_s:.0f}s audio, CPU {cpu_s:.1f}s → {path.relative_to(ROOT)}",
                  flush=True)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("session", nargs="?")
    p.add_argument("ranges", nargs="*", help="khoảng giờ, vd 13:20-14:50 hay 1:09:40-1:10:45")
    p.add_argument("--preset", action="store_true", help="chạy các đoạn PhoWhisper sai đã biết")
    p.add_argument("--src", default="gdrive:LiveClip/raw")
    p.add_argument("--version", default="1.5", choices=list(REPO))
    p.add_argument("--quant", default="fp32", choices=["fp32", "int8"])
    p.add_argument("--method", default="modified_beam_search", choices=["modified_beam_search", "greedy_search"])
    p.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    if not args.preset and not (args.session and args.ranges):
        ap.error("cần phiên + khoảng giờ, hoặc --preset")
    cmd_run(args)


if __name__ == "__main__":
    main()
