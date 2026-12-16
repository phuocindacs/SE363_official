"""Thay chữ PhoWhisper bằng chữ Gipformer mà giữ nguyên câu (21/11), để so A/B cả chuỗi với cùng nhãn.

Gipformer (g-group-ai-lab/gipformer1.5-68M-rnnt, Zipformer RNN-T 68M, ONNX, MIT) chạy trên CPU, trên từng dòng VAD
của transcript.json (biên khoảng lặng thật, như transcribe.py cắt), không chạy trên biên câu của sentences.json
(biên câu do bước oldtext 6/11 chia theo số ký tự, nên cắt audio theo biên câu làm chữ tràn qua câu bên cạnh, xem
asr/thu_gipformer.py). Chữ mới của mỗi dòng VAD được chia giờ theo số ký tự từng từ (như oldtext, resegment.spread),
rồi mỗi từ vào câu cũ chứa điểm giữa của từ (rơi vào khe giữa 2 câu thì vào câu gần nhất trong cùng dòng VAD).
Giữ nguyên utt_id, start, end của sentences.json: nhãn (neo theo utt_id) dùng lại được nguyên vẹn.

    .venv/Scripts/python asr/gipformer_vad.py run                      # mọi cửa sổ nhãn trong data/processed/split.csv
    .venv/Scripts/python asr/gipformer_vad.py run --part 1/3           # chia 3 tiến trình chạy song song
    .venv/Scripts/python asr/gipformer_vad.py run --sessions tt_x,tt_y --all   # cả phiên
    .venv/Scripts/python asr/gipformer_vad.py push gdrive:LiveClip/raw # đẩy sentences_gip.json lên Drive

Ghi data/.cache/gdrive_LiveClip_raw/<phiên>/sentences_gip.json cạnh sentences.json (không đè): cùng dạng, chữ thường,
không dấu câu (Gipformer không ra dấu câu); câu nằm ngoài khoảng đã chạy có text = null (`covered` ghi các khoảng).
Mặc định chạy mỗi cửa sổ nhãn ± MARGIN giây (đủ cho 3 câu ngữ cảnh của PhoBERT). Đọc video qua `rclone serve http`.
Cần: sherpa-onnx, soundfile, huggingface_hub.
"""
import argparse
import csv
import json
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "video"))
sys.path.insert(0, str(ROOT / "collect"))
import frames  # noqa: E402
import sessions  # noqa: E402
from resegment import spread  # noqa: E402
from thu_gipformer import REPO, SR, cut_audio, recognizer  # noqa: E402

RAW = ROOT / "data" / ".cache" / "gdrive_LiveClip_raw"
SPLIT = ROOT / "data" / "processed" / "split.csv"
OUT_NAME = "sentences_gip.json"
MARGIN = 60.0  # giây chạy thêm mỗi bên cửa sổ nhãn
BATCH = 16
CODE = "2026-11-21a"  # sửa cách chia chữ thì đổi, lần chạy sau làm lại


def merge(ranges: list[list[float]]) -> list[list[float]]:
    out = []
    for a, b in sorted(ranges):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def targets(args) -> dict[str, list[list[float]] | None]:
    """{phiên: khoảng giờ cần chạy}; None = cả phiên."""
    want = set(args.sessions.split(",")) if args.sessions else None
    out: dict[str, list] = {}
    with SPLIT.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            # phía bo (nháp của shop test) chỉ chạy khi gọi đích danh: phase.py prepare vẫn đọc file câu của chúng
            if (want and r["stream_id"] not in want) or (r["side"] == "bo" and not want):
                continue
            w = json.loads((ROOT / "data" / "processed" / r["file"]).read_text(encoding="utf-8"))["window"]
            out.setdefault(r["stream_id"], []).append([max(0.0, w[0] - MARGIN), w[1] + MARGIN])
    for s in want or []:
        out.setdefault(s, [])
    return {s: (None if args.all else merge(v)) for s, v in sorted(out.items())}


def norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).lower().split())


def assign(sents: list[dict], lines: list[dict]) -> tuple[dict[str, list[str]], dict]:
    """Từ của mỗi dòng VAD (giờ chia theo ký tự) → câu cũ. Trả {utt_id: [từ]} và số đếm."""
    words: dict[str, list[str]] = {}
    stats = {"words": 0, "dropped_words": 0, "gap_words": 0}
    k0 = 0
    for ln in lines:
        while k0 < len(sents) and sents[k0]["end"] <= ln["start"]:
            k0 += 1
        cand = []
        k = k0
        while k < len(sents) and sents[k]["start"] < ln["end"]:
            cand.append(sents[k])
            k += 1
        for w in spread(ln["text"], ln["start"], ln["end"]):
            stats["words"] += 1
            if not cand:  # dòng VAD không có câu nào (đoạn bịa đã bị bỏ ở bước split 6/11)
                stats["dropped_words"] += 1
                continue
            m = (w["start"] + w["end"]) / 2
            hit = next((s for s in cand if s["start"] <= m < s["end"]), None)
            if hit is None:
                stats["gap_words"] += 1
                hit = min(cand, key=lambda s: min(abs(m - s["start"]), abs(m - s["end"])))
            words.setdefault(hit["utt_id"], []).append(w["w"])
    return words, stats


def spans_two_lines(sents: list[dict], lines: list[dict]) -> int:
    """Số câu chồng lên từ 2 dòng VAD trở lên (do bước gộp mảnh ngắn của split)."""
    n, j = 0, 0
    for s in sents:
        while j < len(lines) and lines[j]["end"] <= s["start"]:
            j += 1
        c, k = 0, j
        while k < len(lines) and lines[k]["start"] < s["end"]:
            c += 1
            k += 1
        n += c >= 2
    return n


def decode(rec, wav: np.ndarray, t0: float, lines: list[dict]) -> list[str]:
    out = []
    for i in range(0, len(lines), BATCH):
        streams = []
        for ln in lines[i:i + BATCH]:
            st = rec.create_stream()
            st.accept_waveform(SR, wav[int((ln["start"] - t0) * SR):int((ln["end"] - t0) * SR)])
            streams.append(st)
        rec.decode_streams(streams)
        out += [norm(st.result.text) for st in streams]
    return out


def run_session(rec, ffmpeg: str, root: str, sid: str, ranges, args) -> str:
    dest = RAW / sid / OUT_NAME
    tag = f"gipformer{args.version}-{args.quant}-{args.method}"
    sent_doc = json.loads((RAW / sid / "sentences.json").read_text(encoding="utf-8"))
    tr = json.loads((RAW / sid / "transcript.json").read_text(encoding="utf-8"))
    if ranges is None:
        ranges = [[0.0, float(tr.get("audio_duration_s") or tr["utterances"][-1]["end"]) + 1]]
    if dest.exists() and not args.force:
        old = json.loads(dest.read_text(encoding="utf-8"))
        if old.get("asr_version") == tag and old.get("code") == CODE and old.get("requested") == ranges:
            return f"{sid}: đã có, bỏ qua"
    sents = sorted(sent_doc["utterances"], key=lambda u: u["start"])
    vad = sorted(tr["utterances"], key=lambda u: u["start"])
    lines, covered, audio_s, cpu_s = [], [], 0.0, 0.0
    for a, b in ranges:
        sel = [u for u in vad if u["end"] > a and u["start"] < b]
        if not sel:
            continue
        t0, t1 = sel[0]["start"], sel[-1]["end"]
        wav = cut_audio(ffmpeg, f"{root}/{sid}/video.mp4", t0, t1)
        began = time.time()
        texts = decode(rec, wav, t0, sel)
        cpu_s += time.time() - began
        audio_s += sum(u["end"] - u["start"] for u in sel)
        lines += [{"start": u["start"], "end": u["end"], "old": u.get("text", ""), "text": t}
                  for u, t in zip(sel, texts)]
        covered.append([t0, t1])
    words, stats = assign(sents, lines)
    inside = lambda s: any(a <= s["start"] and s["end"] <= b for a, b in covered)  # noqa: E731
    utts, n_in, n_empty = [], 0, 0
    for s in sent_doc["utterances"]:
        ok = inside(s)
        n_in += ok
        text = " ".join(words.get(s["utt_id"], [])) if ok else None
        n_empty += ok and not text
        utts.append({**s, "text": text})
    in_sents = [s for s in sents if inside(s)]
    stats.update({"sentences_covered": n_in, "sentences_empty": n_empty,
                  "sentences_two_vad_lines": spans_two_lines(in_sents, lines),
                  "vad_lines": len(lines), "audio_s": round(audio_s, 1), "cpu_s": round(cpu_s, 1)})
    doc = {k: v for k, v in sent_doc.items() if k != "utterances"}
    doc.update({"asr_version": tag, "asr_repo": REPO[args.version], "base_asr_version": sent_doc.get("asr_version"),
                "units": "sentence", "text_source": "gipformer trên dòng VAD, chia vào câu sentences.json theo ký tự",
                "code": CODE, "requested": ranges, "covered": covered, "stats": stats, "vad_text": lines,
                "utterances": utts})
    dest.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    return (f"{sid}: {len(lines)} dòng VAD, {audio_s / 60:.0f} phút audio, CPU {cpu_s:.0f}s "
            f"(x{audio_s / max(cpu_s, 1e-9):.0f}), {n_in} câu ({n_empty} rỗng, "
            f"{stats['sentences_two_vad_lines']} vắt 2 dòng VAD), từ vào khe {stats['gap_words']}, "
            f"bỏ {stats['dropped_words']}")


def cmd_run(args) -> None:
    jobs = list(targets(args).items())
    if args.part:
        k, n = (int(x) for x in args.part.split("/"))
        jobs = jobs[k - 1::n]
    print(f"{len(jobs)} phiên, Gipformer {args.version} {args.quant} {args.method}, {args.threads} luồng", flush=True)
    rec = recognizer(args.version, args.quant, args.threads, args.method)
    ffmpeg = frames.find_ffmpeg()
    began = time.time()
    with frames.video_root(sessions.Source(args.src)) as root:
        for i, (sid, ranges) in enumerate(jobs, 1):
            try:
                print(f"  [{i}/{len(jobs)}] " + run_session(rec, ffmpeg, root, sid, ranges, args), flush=True)
            except Exception as ex:  # noqa: BLE001
                print(f"  [{i}/{len(jobs)}] {sid} LỖI: {ex}", flush=True)
    print(f"Xong trong {(time.time() - began) / 60:.1f} phút")


def cmd_push(args) -> None:
    files = sorted(RAW.glob(f"*/{OUT_NAME}"))
    for f in files:
        subprocess.run(["rclone", "copyto", str(f), f"{args.dest}/{f.parent.name}/{OUT_NAME}"], check=True)
    print(f"Đẩy {len(files)} file lên {args.dest}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--sessions", default="", help="danh sách phiên, phẩy ngăn cách (mặc định: mọi phiên có cửa sổ nhãn)")
    p.add_argument("--all", action="store_true", help="chạy cả phiên thay vì cửa sổ nhãn ± MARGIN")
    p.add_argument("--part", default="", help="k/n: chỉ chạy phần thứ k trong n phần (chạy song song)")
    p.add_argument("--force", action="store_true")
    p.add_argument("--src", default="gdrive:LiveClip/raw")
    p.add_argument("--version", default="1.5", choices=list(REPO))
    p.add_argument("--quant", default="fp32", choices=["fp32", "int8"])
    p.add_argument("--method", default="modified_beam_search", choices=["modified_beam_search", "greedy_search"])
    p.add_argument("--threads", type=int, default=4)
    q = sub.add_parser("push")
    q.add_argument("dest", help="vd gdrive:LiveClip/raw")
    args = ap.parse_args()
    {"run": cmd_run, "push": cmd_push}[args.cmd](args)


if __name__ == "__main__":
    main()
