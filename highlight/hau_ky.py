"""Hậu kỳ clip highlight trước khi xuất (26/11): sửa âm thanh và gắn cờ kỹ thuật. Không đánh rớt clip.

Lý do: người chấm (Tân) cho 0 điểm clip của sunhouse_0115 vì "tiếng quá nhỏ", và ghi "nhạc nền hơi to", "có hát ở
giữa" ở vài clip khác. Đó là lỗi kỹ thuật của buổi live, không phải lỗi của đoạn được chọn. Daniel muốn món nào cũng
có highlight, nên lớp này chỉ sửa được gì thì sửa, còn lại gắn cờ để shop biết trước khi đăng. Điểm 5 tiêu chí
(`thang_diem_clip_v1.md`) vẫn chấm theo nội dung lời host.

Mỗi clip:
  1. Đo trên tiếng gốc: độ to (LUFS, ebur128), tỉ lệ thời gian có lời (dòng VAD Silero của transcript.json), độ nổi của
     giọng so với nền (dB trung bình lúc có lời trừ lúc không lời), giá trong lời (cho loại clip Giới thiệu), và trên
     hình: màn đen (`blackdetect`), đứng hình (`freezedetect`, ngưỡng chặt nên hình bàn bày đồ đứng yên không bị tính).
  2. Sửa tiếng: lọc tần thấp 90 Hz (ù, quạt) → khử ồn nhẹ `afftdn` chỉ khi tiếng nhỏ hoặc nền to → `loudnorm` 2 lượt
     về -14 LUFS, đỉnh -1 dB → fade 0,3 / 0,4 giây ở đầu / cuối.
  3. Kiểm bản đã sửa (vì người không nghe hết được): độ to và đỉnh sau sửa có trúng đích không; chạy Gipformer (CPU)
     trên từng dòng VAD của bản gốc và bản sửa, so chữ với PhoWhisper (ASR khác, chạy trên tiếng gốc). Bản sửa làm hỏng
     giọng thì chữ Gipformer lệch xa hơn; bản sửa giúp nghe rõ thì chữ hai ASR gần nhau hơn. Đây chỉ là số đo thay,
     không thay được tai người.

    python highlight/hau_ky.py kiem                    # 25 clip trang chấm, kèm mp3 gốc/sau để nghe
    python highlight/hau_ky.py kiem --all --no-video   # mọi clip train, bỏ phần kiểm hình (đỡ tải video)

Ra `data/highlight/hau_ky_<side>.json` và bảng `hau_ky_<side>.md`; mp3 ở `data/highlight/hau_ky_nghe/`.
"""
import argparse
import collections
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import types
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "video"))
sys.path.insert(0, str(ROOT / "asr"))
import frames  # noqa: E402

HL = ROOT / "data" / "highlight"
RAW = ROOT / "data" / ".cache" / "gdrive_LiveClip_raw"
ITEMS = ROOT / "data" / "labels" / "kiem" / "cham_clip_items.json"
LISTEN = HL / "hau_ky_nghe"
SR = 48000

TARGET_LUFS, PEAK_DB = float(os.environ.get("LIVECLIP_TARGET_LUFS", "-14.0")), -1.0
QUIET_LUFS = -40.0     # 26/11: sunhouse_0115 -46 (Tân: không nghe được), realpewpew_0127 -34 (Tân chấm đạt)
LOW_SPEECH = 0.5       # dưới một nửa thời gian clip có lời → cờ "ít lời"
LOW_SNR_DB = 10.0      # giọng nổi trên nền dưới chừng này → cờ "nền to (nhạc/ồn)"
BLACK_S, FREEZE_S = 2.0, 3.0
# ASR viết số bằng chữ ("hai trăm chín mươi chín nghìn"), nên bắt cả số chữ đứng trước đơn vị tiền
_NUM = r"(\d+([.,]\d+)?|một|hai|ba|bốn|tư|năm|lăm|sáu|bảy|tám|chín|mười|mươi|mốt|trăm|chục|rưỡi|lẻ|linh)"
PRICE = re.compile(rf"\b{_NUM}\s*(k|ka|nghìn|ngàn|triệu|tr|củ|cành|đồng)\b", re.I)
FLAG_TEXT = {"tieng_nho": "tiếng gốc rất nhỏ (đã tăng âm, nên nghe lại)", "it_loi": "ít lời nói (hát, nhạc, im lặng)",
             "nen_to": "nền to (nhạc hoặc ồn)", "hinh_den": "có màn đen", "dung_hinh": "có đứng hình",
             "ho_manh": "dính chỗ hở giữa mảnh quay", "gia_live": "có nói giá (giá live, đăng sau dễ sai)"}


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1200)


def loudness(ffmpeg: str, wav: Path) -> dict:
    # no framelog=quiet: ffmpeg 5.1 (Debian 12, the app image) rejects it and the filter never runs (lufs read 0.0);
    # for audio the per-frame lines are logged at verbose level anyway, so the summary is all that prints
    err = run([ffmpeg, "-hide_banner", "-nostats", "-i", str(wav), "-af", "ebur128=peak=true",
               "-f", "null", "-"]).stderr
    i = re.findall(r"I:\s+(-?[\d.]+|-inf) LUFS", err)
    pk = re.findall(r"Peak:\s+(-?[\d.]+|-inf) dBFS", err)
    f = lambda x: float(x) if x != "-inf" else -99.0  # noqa: E731
    return {"lufs": f(i[-1]) if i else None, "true_peak_db": f(pk[-1]) if pk else None}


def speech_mask(vad: list[dict], start: float, end: float, n: int) -> np.ndarray:
    m = np.zeros(n, dtype=bool)
    for u in vad:
        a, b = max(u["start"], start), min(u["end"], end)
        if b > a:
            m[int((a - start) * SR):int((b - start) * SR)] = True
    return m


def db(x: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(x.astype(np.float64) ** 2) + 1e-12)) if len(x) else -99.0


def video_checks(ffmpeg: str, url: str, start: float, end: float) -> dict:
    err = run([ffmpeg, "-hide_banner", "-nostats", "-ss", f"{start:.2f}", "-i", url, "-t", f"{end - start:.2f}",
               "-an", "-vf", "fps=5,scale=320:-2,blackdetect=d=0.5:pix_th=0.10,freezedetect=n=-60dB:d=2",
               "-f", "null", "-"]).stderr
    black = sum(float(x) for x in re.findall(r"black_duration:\s*([\d.]+)", err))
    freeze = sum(float(x) for x in re.findall(r"freeze_duration:\s*([\d.]+)", err))
    return {"black_s": round(black, 1), "freeze_s": round(freeze, 1)}


def part_gaps(sid: str, start: float, end: float, session_dir: Path | None = None) -> float | None:
    """Phiên quay mảnh (từ 25/11) có parts.csv: tổng giây hở giữa các mảnh rơi vào clip. Phiên cũ: None."""
    f = (session_dir / "parts.csv") if session_dir and (session_dir / "parts.csv").exists() else (RAW / sid / "parts.csv")
    if not f.exists():
        return None
    rows = _read_parts(f)
    if not rows:
        return None
    base = rows[0][1]
    rel = [(a - base, b - base) for _, a, b in rows]
    gap = 0.0
    for (_, e0), (s1, _) in zip(rel, rel[1:]):
        a, b = max(e0, start), min(s1, end)
        gap += max(0.0, b - a)
    return round(gap, 2)


def _read_parts(path: Path) -> list[tuple[str, float, float]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        bits = line.strip().split(",")
        if len(bits) >= 3:
            try:
                rows.append((bits[0], float(bits[1]), float(bits[2])))
            except ValueError:
                pass
    return rows


def merge_clip_parts(session_dir: Path, start: float, end: float, ffmpeg: str, out_mp4: Path,
                     remote_src: str | None = None) -> tuple[str, float]:
    """Concat only the 5-min .ts parts covering [start, end] into `out_mp4`. Returns (video_path, offset_s)."""
    parts_csv = session_dir / "parts.csv"
    rows = _read_parts(parts_csv)
    if not rows:
        raise FileNotFoundError(f"Empty or missing parts.csv in {session_dir}")
    base = rows[0][1]
    rel = [(name, a - base, b - base) for name, a, b in rows]
    pick = [r for r in rel if r[2] > start and r[1] < end]
    if not pick:
        raise RuntimeError(f"No parts overlap {start:.1f}-{end:.1f}s in {session_dir}")
    if remote_src:
        sys.path.insert(0, str(ROOT / "collect"))
        import merge_parts  # noqa: E402
        session_dir = merge_parts.local_copy(remote_src, [r[0] for r in pick])
    missing = [r[0] for r in pick if not (session_dir / "parts" / r[0]).exists()]
    if missing:
        raise FileNotFoundError(f"Missing part files in {session_dir / 'parts'}: {missing[:3]}")
    lst = out_mp4.parent / "_concat.txt"
    lst.write_text("".join(f"file '{(session_dir / 'parts' / r[0]).as_posix()}'\n" for r in pick), encoding="utf-8")
    r = run([ffmpeg, "-hide_banner", "-v", "error", "-y", "-f", "concat", "-safe", "0",
             "-i", str(lst), "-map", "0", "-c", "copy", "-movflags", "+faststart", str(out_mp4)])
    lst.unlink(missing_ok=True)
    if r.returncode != 0 or not out_mp4.exists():
        raise RuntimeError(f"ffmpeg concat failed: {r.stderr.strip()[-300:]}")
    return str(out_mp4), round(pick[0][1], 3)


def price_said(sid: str, start: float, end: float, texts: list[str] | None = None) -> int:
    """Số câu trong clip có nói giá (số + đơn vị tiền), đọc từ chữ PhoWhisper (hoặc danh sách câu truyền vào)."""
    if texts is not None:
        return sum(bool(PRICE.search(t or "")) for t in texts)
    sf_path = RAW / sid / "sentences.json"
    if not sf_path.exists():
        return 0
    sents = json.loads(sf_path.read_text(encoding="utf-8"))["utterances"]
    return sum(bool(PRICE.search(u.get("text") or "")) for u in sents
               if u["start"] >= start - 0.5 and u["end"] <= end + 0.5)


def fold(t: str) -> str:
    return " ".join(re.sub(r"[^\w ]+", " ", unicodedata.normalize("NFC", t.lower())).split())


def sim(a: str, b: str) -> float:
    a, b = fold(a), fold(b)
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() if (a or b) else 1.0


class Asr:
    def __init__(self):
        from thu_gipformer import recognizer
        self.rec = recognizer("1.5", "fp32", 4, "modified_beam_search")
        self.lock = threading.Lock()

    def lines(self, wav48: np.ndarray, vad: list[dict], start: float) -> list[str]:
        from scipy.signal import resample_poly
        x = resample_poly(wav48, 1, 3).astype(np.float32)  # 48 kHz → 16 kHz
        out = []
        with self.lock:
            for u in vad:
                seg = x[max(0, int((u["start"] - start) * 16000)):int((u["end"] - start) * 16000)]
                if len(seg) < 1600:
                    out.append("")
                    continue
                st = self.rec.create_stream()
                st.accept_waveform(16000, seg)
                self.rec.decode_streams([st])
                out.append(st.result.text.strip())
        return out


def process(c: dict, root: str, ffmpeg: str, asr: Asr | None, args, tmp: Path) -> dict:
    sid, start, end = c["stream_id"], c["start"], c["end"]
    tdir = Path(tempfile.mkdtemp(dir=tmp))
    goc, sau = tdir / "goc.wav", tdir / "sau.wav"
    session_dir = None
    offset_s = float(c.get("offset_s") or 0.0)
    if c.get("video_path"):
        url = str(c["video_path"])
    else:
        cand_dirs = [Path(c["session_dir"])] if c.get("session_dir") else []
        if root and not str(root).startswith("http"):
            cand_dirs.append(Path(root) / sid)
        cand_dirs.append(RAW / sid)
        session_dir = next((d for d in cand_dirs if (d / "parts.csv").exists()), None)
        if session_dir is not None:
            try:
                url, offset_s = merge_clip_parts(session_dir, start, end, ffmpeg, tdir / "parts_clip.mp4",
                                                 remote_src=c.get("remote_src"))
            except Exception as ex:  # noqa: BLE001
                shutil.rmtree(tdir, ignore_errors=True)
                return {"error": str(ex)[-300:]}
        else:
            url = f"{root}/{sid}/video.mp4"
    rel_start = max(0.0, start - offset_s)
    clip_dur = max(0.1, end - start)
    r = run([ffmpeg, "-hide_banner", "-v", "error", "-y", "-ss", f"{rel_start:.2f}", "-i", url,
             "-t", f"{clip_dur:.2f}", "-vn", "-ac", "1", "-ar", str(SR), str(goc)])
    if r.returncode != 0 or not goc.exists():
        shutil.rmtree(tdir, ignore_errors=True)
        return {"error": r.stderr.strip()[-300:]}
    wav, _ = sf.read(goc, dtype="float32")
    dur = len(wav) / SR
    tr_path = RAW / sid / "transcript.json"
    if c.get("vad") is not None:
        vad = [u for u in c["vad"] if u["end"] > start and u["start"] < end]
    elif tr_path.exists():
        vad = [u for u in json.loads(tr_path.read_text(encoding="utf-8"))["utterances"]
               if u["end"] > start and u["start"] < end]
    else:
        vad = None
    if vad is not None:
        mask = speech_mask(vad, start, end, len(wav))
        speech_ratio = round(float(mask.mean()), 2)
        snr_db = round(db(wav[mask]) - db(wav[~mask]), 1) if (~mask).sum() >= 3 * SR and mask.sum() else None
    else:
        speech_ratio, snr_db = None, None
    m = {"dur_s": round(dur, 1), **loudness(ffmpeg, goc), "speech_ratio": speech_ratio, "snr_db": snr_db}
    m["price_said"] = price_said(sid, start, end, texts=c.get("texts"))
    if not args.no_video:
        m.update(video_checks(ffmpeg, url, rel_start, rel_start + clip_dur))
    m["part_gap_s"] = part_gaps(sid, start, end, session_dir=session_dir)
    flags = []
    if m["lufs"] is not None and m["lufs"] < QUIET_LUFS:
        flags.append("tieng_nho")
    if m["speech_ratio"] is not None and m["speech_ratio"] < LOW_SPEECH:
        flags.append("it_loi")
    if m["snr_db"] is not None and m["snr_db"] < LOW_SNR_DB:
        flags.append("nen_to")
    if m.get("black_s", 0) >= BLACK_S:
        flags.append("hinh_den")
    if m.get("freeze_s", 0) >= FREEZE_S:
        flags.append("dung_hinh")
    if m["part_gap_s"]:
        flags.append("ho_manh")
    if m["price_said"]:
        flags.append("gia_live")
    # Chuỗi sửa tiếng. Khử ồn chỉ khi cần: khử mạnh trên tiếng sạch làm giọng méo.
    pre = ["highpass=f=90"] + (["afftdn=nf=-25"] if {"tieng_nho", "nen_to"} & set(flags) else [])
    ln = f"loudnorm=I={TARGET_LUFS}:TP={PEAK_DB}:LRA=11"
    err = run([ffmpeg, "-hide_banner", "-nostats", "-i", str(goc), "-af", ",".join(pre + [ln + ":print_format=json"]),
               "-f", "null", "-"]).stderr
    js = json.loads(err[err.rfind("{"):err.rfind("}") + 1])
    ln2 = (f"{ln}:measured_I={js['input_i']}:measured_TP={js['input_tp']}:measured_LRA={js['input_lra']}"
           f":measured_thresh={js['input_thresh']}:offset={js['target_offset']}:linear=true")
    chain = pre + [ln2, "afade=t=in:d=0.3", f"afade=t=out:st={max(0.0, dur - 0.4):.2f}:d=0.4"]
    run([ffmpeg, "-hide_banner", "-v", "error", "-y", "-i", str(goc), "-af", ",".join(chain), "-ar", str(SR), str(sau)])
    after = loudness(ffmpeg, sau)
    res = {"measure": m, "flags": flags, "chain": [x.split(":measured")[0] for x in chain], "after": after}
    out_mp4 = getattr(args, "export_mp4", None)
    if out_mp4:  # 27/11: clip xuất cho shop = hình gốc (mã hoá lại để cắt đúng giờ) + tiếng đã sửa
        Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
        r = run([ffmpeg, "-hide_banner", "-v", "error", "-y", "-ss", f"{rel_start:.2f}", "-i", url, "-i", str(sau),
                 "-t", f"{clip_dur:.2f}", "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-preset", "veryfast",
                 "-crf", "23", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
                 str(out_mp4)])
        res["file"] = str(out_mp4) if r.returncode == 0 else ""
        if r.returncode != 0:
            res["file_error"] = r.stderr.strip()[-300:]
    if asr is not None and vad:
        w2, _ = sf.read(sau, dtype="float32")
        g0, g1 = asr.lines(wav, vad, start), asr.lines(w2, vad, start)
        pw = [(u.get("text") or "").strip() for u in vad]
        res["asr"] = {"lines": len(vad), "gip_goc_vs_sau": round(sim(" ".join(g0), " ".join(g1)), 3),
                      "pw_vs_gip_goc": round(sim(" ".join(pw), " ".join(g0)), 3),
                      "pw_vs_gip_sau": round(sim(" ".join(pw), " ".join(g1)), 3),
                      "sample": [{"pw": a, "gip_goc": b, "gip_sau": d} for a, b, d in list(zip(pw, g0, g1))[:3]]}
    if args.mp3:
        LISTEN.mkdir(parents=True, exist_ok=True)
        stem = LISTEN / f"{c.get('no', 0):02d}_{c['id'].replace('tt_', '')}"
        for src, tag in ((goc, "goc"), (sau, "sau")):
            run([ffmpeg, "-hide_banner", "-v", "error", "-y", "-i", str(src), "-ac", "1", "-b:a", "96k",
                 f"{stem}_{tag}.mp3"])
    shutil.rmtree(tdir, ignore_errors=True)
    return res


def run_clips(clips: list[dict], src: str = "gdrive:LiveClip/raw", workers: int = 4, video: bool = True,
              export_dir: Path | None = None, log=print) -> dict[str, dict]:
    """Hậu kỳ cho pipeline: mỗi clip {id, stream_id, start, end} đo + gắn cờ + sửa tiếng (không chạy so chữ ASR);
    export_dir thì ghi <export_dir>/<id>.mp4 (hình gốc + tiếng đã sửa). Trả {id: kết quả như `kiem`}."""
    ffmpeg = frames.find_ffmpeg()
    tmp = ROOT / "data" / ".cache" / "hau_ky"
    tmp.mkdir(parents=True, exist_ok=True)
    out = {}
    s = types.SimpleNamespace(is_remote=not Path(src).exists(), src=src.rstrip("/\\"), local=Path(src))
    with frames.video_root(s) as root:
        with ThreadPoolExecutor(workers) as ex:
            futs = {}
            for c in clips:
                opt = types.SimpleNamespace(no_video=not video, mp3=False,
                                            export_mp4=(export_dir / f"{c['id']}.mp4") if export_dir else None)
                futs[c["id"]] = ex.submit(process, c, root, ffmpeg, None, opt, tmp)
            for n, (i, f) in enumerate(futs.items(), 1):
                try:
                    out[i] = f.result()
                except Exception as e:  # noqa: BLE001
                    out[i] = {"error": repr(e)[-300:]}
                if n % 10 == 0 or n == len(futs):
                    log(f"  post-processing [{n}/{len(futs)}]")
    return out


def cmd_kiem(args) -> None:
    clips = {c["id"]: c for c in json.loads((HL / f"clips_{args.side}.json").read_text(encoding="utf-8"))}
    if args.all:
        ids = list(clips)
    else:
        items = json.loads(ITEMS.read_text(encoding="utf-8"))
        ids = [i["id"] for i in items]
        for i in items:
            clips[i["id"]]["no"] = i["no"]
    out_f = HL / f"hau_ky_{args.side}.json"
    done = json.loads(out_f.read_text(encoding="utf-8")) if out_f.exists() and not args.force else {}
    todo = [i for i in ids if i in clips and "flags" not in done.get(i, {})]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(ids)} clips, {sum('flags' in done.get(i, {}) for i in ids)} done, processing {len(todo)}", flush=True)
    ffmpeg = frames.find_ffmpeg()
    asr = None if args.no_asr else Asr()
    tmp = ROOT / "data" / ".cache" / "hau_ky"
    tmp.mkdir(parents=True, exist_ok=True)
    src = types.SimpleNamespace(is_remote=not Path(args.src).exists(), src=args.src.rstrip("/\\"), local=Path(args.src))
    with frames.video_root(src) as root:
        with ThreadPoolExecutor(args.workers) as ex:
            futs = {i: ex.submit(process, clips[i], root, ffmpeg, asr, args, tmp) for i in todo}
            for n, (i, f) in enumerate(futs.items(), 1):
                try:
                    done[i] = f.result()
                except Exception as e:  # noqa: BLE001
                    done[i] = {"error": repr(e)[-300:]}
                d = done[i]
                print(f"  [{n}/{len(todo)}] {i}: " + (f"flags {d['flags']}, {d['measure']['lufs']} -> "
                                                      f"{d['after']['lufs']} LUFS" if "flags" in d else
                                                      f"ERROR {d['error'][-150:]}"), flush=True)
                if n % 10 == 0:
                    out_f.write_text(json.dumps(done, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for i in ids:  # cờ giá chỉ cần chữ: tính lại cho cả clip đã chạy (không tải lại tiếng)
        d = done.get(i, {})
        if "flags" in d:
            c = clips[i]
            d["measure"]["price_said"] = price_said(c["stream_id"], c["start"], c["end"])
            d["flags"] = [f for f in d["flags"] if f != "gia_live"] + (["gia_live"] if d["measure"]["price_said"] else [])
    out_f.write_text(json.dumps(done, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    report(ids, clips, done, HL / f"hau_ky_{args.side}.md")


def report(ids, clips, done, path: Path) -> None:
    ok = [i for i in ids if "flags" in done.get(i, {})]
    if not ok:
        return
    hit = lambda x, lo, hi: x is not None and lo <= x <= hi  # noqa: E731
    lines = [f"# Hậu kỳ clip: {len(ok)} clip", "",
             f"Đích: {TARGET_LUFS} LUFS, đỉnh ≤ {PEAK_DB} dB. Cờ không đánh rớt clip.", "",
             "## Bản sửa có trúng đích không", "",
             f"- Độ to sau sửa trong ±1 LU quanh đích: {sum(hit(done[i]['after']['lufs'], TARGET_LUFS - 1, TARGET_LUFS + 1) for i in ok)}/{len(ok)}",
             f"- Đỉnh thật sau sửa ≤ {PEAK_DB + 0.5} dB: {sum(hit(done[i]['after']['true_peak_db'], -99, PEAK_DB + 0.5) for i in ok)}/{len(ok)}",
             f"- Độ to gốc: từ {min(done[i]['measure']['lufs'] for i in ok):.1f} đến {max(done[i]['measure']['lufs'] for i in ok):.1f} LUFS", ""]
    a = [done[i]["asr"] for i in ok if "asr" in done[i]]
    if a:
        md = lambda k: float(np.median([x[k] for x in a]))  # noqa: E731
        better = sum(x["pw_vs_gip_sau"] > x["pw_vs_gip_goc"] + 0.02 for x in a)
        worse = sum(x["pw_vs_gip_sau"] < x["pw_vs_gip_goc"] - 0.02 for x in a)
        lines += ["## ASR trên bản gốc và bản sửa (số đo thay cho tai người)", "",
                  f"- Gipformer bản gốc với bản sửa giống nhau (trung vị): {md('gip_goc_vs_sau'):.2f}",
                  f"- Chữ Gipformer gần chữ PhoWhisper (trung vị): bản gốc {md('pw_vs_gip_goc'):.2f}, bản sửa {md('pw_vs_gip_sau'):.2f}",
                  f"- Bản sửa gần PhoWhisper hơn (> +0,02): {better}/{len(a)} clip; xa hơn (< −0,02): {worse}/{len(a)}", ""]
    cnt = collections.Counter(f for i in ok for f in done[i]["flags"])
    lines += ["## Cờ", "", "| Cờ | Số clip |", "|---|---|"] + [f"| {FLAG_TEXT[k]} | {cnt[k]} |" for k in FLAG_TEXT] + [""]
    lines += ["## Từng clip", "",
              "| # | Clip | LUFS gốc → sau | Có lời | Giọng/nền dB | Đen/đứng s | Cờ | Gip gốc~sau | PW~Gip gốc → sau |",
              "|---|---|---|---|---|---|---|---|---|"]
    for i in ok:
        d, m = done[i], done[i]["measure"]
        s = d.get("asr", {})
        lines.append(f"| {clips[i].get('no', '')} | {i.replace('tt_', '')} | {m['lufs']} → {d['after']['lufs']} | "
                     f"{m['speech_ratio']:.0%} | {m['snr_db']} | {m.get('black_s', '-')}/{m.get('freeze_s', '-')} | "
                     f"{', '.join(d['flags']) or '-'} | {s.get('gip_goc_vs_sau', '-')} | "
                     f"{s.get('pw_vs_gip_goc', '-')} → {s.get('pw_vs_gip_sau', '-')} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:22]))
    print(f"-> {path.relative_to(ROOT)}")


def main() -> None:
    global TARGET_LUFS
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("kiem")
    p.add_argument("--side", default="train", choices=["train", "test"])
    p.add_argument("--all", action="store_true", help="mọi clip của clips_<side>.json thay vì 25 clip trang chấm")
    p.add_argument("--src", default="gdrive:LiveClip/raw")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--no-video", action="store_true", help="bỏ kiểm màn đen / đứng hình (đỡ tải video)")
    p.add_argument("--no-asr", action="store_true", help="bỏ phần so chữ Gipformer gốc / sau")
    p.add_argument("--mp3", action="store_true", help="lưu mp3 gốc / sau để nghe")
    p.add_argument("--force", action="store_true")
    p.add_argument("--target", type=float, default=TARGET_LUFS,
                   help="độ to đích (LUFS); -14 = mức TikTok / YouTube chuẩn hoá, -16 nhỏ hơn ~1,6 lần năng lượng")
    p.add_argument("--limit", type=int, default=0, help="chỉ chạy chừng này clip (thử)")
    args = ap.parse_args()
    TARGET_LUFS = args.target
    cmd_kiem(args)


if __name__ == "__main__":
    main()
