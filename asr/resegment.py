"""
Thử cắt câu theo nghĩa thay cho cắt theo khoảng lặng, trên một cửa sổ của một phiên (vd phiên mẫu).

    python asr/resegment.py words gdrive:LiveClip/raw tt_cocoon.vietnam_20261025_0636 --start 0:03:00   # cần GPU
    python asr/resegment.py oldtext tt_cocoon.vietnam_20261025_0636     # hoặc: chữ cũ, không cần GPU → chu_cu/
    python asr/resegment.py split tt_cocoon.vietnam_20261025_0636 [--old-text]                          # thêm dấu câu, cắt câu
    python asr/resegment.py transfer tt_cocoon.vietnam_20261025_0636 [--old-text] data/labels/json/<phiên>__*.json

Kết quả thử 6/11 trên 2 phiên mẫu: oldtext (chữ transcript.json, giờ chia theo ký tự) cắt câu ngang words
(367 so với 370 câu trong cửa sổ cocoon, tách 11/12 dòng 2 ý đã biết như nhau), không đổi chữ, chạy CPU ~40 s/phiên.
words thì PhoWhisper bịa câu ở 12 đoạn VAD ngắn (split lọc được) và chữ chỉ giống bản cũ 93–94%.

Vì sao: transcribe.py cắt dòng bằng Silero VAD ở chỗ host ngừng nói (>= 0,5 giây), nên ~17% dòng chứa 2 ý
(đo tay trên cocoon_0636, 6/11). Ba bước:
  words     Cùng audio và cùng VAD như transcribe.py, nhưng PhoWhisper trả kèm mốc giờ từng từ
            (pipeline transformers, return_timestamps="word"; PhoWhisper-large giữ alignment_heads của
            whisper-large-v2). Đoạn nào model không trả mốc giờ thì chia giờ của đoạn theo số ký tự từng từ
            (ghi số đoạn như vậy vào words.json). Đoạn rỗng hoặc lặp vòng bị bỏ như transcribe.py.
            Notebook Kaggle: asr/kaggle_reseg.ipynb (sinh từ asr/make_reseg_nb.py).
            → data/reseg/<phiên>/words.json
  oldtext   Thay cho words, không cần GPU: chữ của transcript.json cũ, giờ từng từ chia theo số ký tự trong dòng
            (lệch so với mốc giờ của words: trung vị 0,3 s, p90 0,9 s). → data/reseg/<phiên>/chu_cu/words.json
  split     Model thêm dấu câu (mặc định leakless/vibert-capu = dragonSwing/vibert-capu + tokenizer viBERT,
            cc-by-sa-4.0) đoán dấu sau từng từ; cắt câu sau . ? ! ; câu dài quá MAX_S thì cắt thêm ở dấu phẩy
            (không có phẩy thì ở chỗ lặng dài nhất); khoảng lặng >= GAP_S cũng là chỗ cắt; mảnh ngắn hơn MIN_S
            nhập vào câu trước. Dấu "." PhoWhisper tự thêm ở cuối mọi đoạn VAD bị bỏ (chỉ là biên VAD).
            Đoạn VAD PhoWhisper bịa câu (>= MIN_INVENTED từ, > MAX_WPS từ/giây) bị bỏ cả đoạn.
            Dấu đoán được lưu ở punct.json, lần sau (vd chỉnh GAP_S/MIN_S/MAX_S trên máy) dùng lại, khỏi tải model.
            --no-punct: chỉ cắt theo khoảng lặng giữa từ.
            → data/reseg/<phiên>/sentences.json (cùng dạng transcript.json, utt_id s0001…)
  transfer  Với mỗi file nhãn (JSON của sheet.py import), mỗi câu mới nhận pha + product_id của các dòng cũ
            chồng lên nó theo thời gian. "xem lại": mảnh ở mép một dòng cũ bị tách, giáp dòng kế bên khác nhãn
            (dòng gộp 2 ý); "gán lại": câu vắt qua các dòng cũ khác nhãn (< KEEP thời gian cùng nhãn); còn lại
            "giữ". In thống kê, ghi data/reseg/<phiên>/transfer__<người>.json.

Chạy lại ASR cho cả kho chỉ khi bước thử cho thấy câu mới tốt hơn rõ (nhóm đọc thử, tỉ lệ dòng 2 ý giảm).
Đổi cách cắt câu thì utt_id đổi hết, nhãn phải chuyển như bước transfer.
"""

import argparse
import collections
import csv
import functools
import subprocess
import json
import re
import sys
import tempfile
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "label"))

OUT = ROOT / "data" / "reseg"
VERSION = "2026-11-06d"  # notebook Kaggle kiểm tra đúng bản này (Kaggle Dataset không tự lên version mới). Sửa code thì đổi
PUNCT_MODEL = "leakless/vibert-capu"
GAP_S = 1.0     # lặng giữa 2 từ từ chừng này trở lên thì luôn cắt câu
MIN_S = 1.5     # câu ngắn hơn thì nhập vào câu trước (tránh dòng "ừ", "dạ" đứng riêng)
MAX_S = 20.0    # câu dài hơn thì cắt thêm ở dấu phẩy gần giữa nhất
KEEP = 0.9      # tỉ lệ thời gian phải cùng nhãn để câu mới giữ nhãn cũ
# Đoạn VAD ngắn (nhạc, tiếng động) PhoWhisper hay bịa cả câu: 0,5 giây ra 20–40 từ. Lời nói thật tối đa ~8 từ/giây
# (99,9% của 31.553 dòng cũ, đo 6/11); đoạn bịa trong kết quả Kaggle 6/11 từ 24 từ/giây trở lên.
MAX_WPS = 12.0     # đoạn VAD có >= MIN_INVENTED từ mà nhanh hơn chừng này thì bỏ cả đoạn
MIN_INVENTED = 6
TRANSCRIPTS = ROOT / "data" / ".cache" / "gdrive_LiveClip_raw"  # transcript.json cũ (collect/sessions.py tải về)
OLD_TEXT = "chu_cu"  # thư mục con của bước oldtext (chữ cũ, không chạy lại ASR)
END_MARKS = (".", "?", "!")
START = "$START"  # token đầu chuỗi của model GECToR; nhãn ở vị trí i+1 là thao tác sau từ i
APPEND = {"$APPEND_.": ".", "$APPEND_?": "?", "$APPEND_!": "!", "$APPEND_,": ",", "$APPEND_:": ":"}


def parse_time(text: str) -> float:
    seconds = 0.0
    for part in text.split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


# ---------- words (GPU) ----------

def spread(text: str, a: float, b: float) -> list[dict]:
    """Không có mốc giờ từng từ: chia khoảng [a, b] theo số ký tự của từng từ."""
    toks = text.split()
    total = sum(len(t) for t in toks) or 1
    out, t = [], a
    for tok in toks:
        d = (b - a) * len(tok) / total
        out.append({"w": tok, "start": round(t, 2), "end": round(t + d, 2)})
        t += d
    return out


def recognize(asr, clips: list, gen: dict, errors: list, free=lambda: None) -> list[dict]:
    """Chép lời một lô kèm mốc giờ từng từ. Lô lỗi (thường là hết bộ nhớ GPU) thì làm lại từng đoạn; đoạn vẫn lỗi
    thì chép lời không mốc giờ; vẫn lỗi nữa thì bỏ đoạn đó ({"failed": True}) chứ không dừng cả phiên.
    Thử lại ở NGOÀI khối except và gọi free() trước: trong khối except, traceback còn giữ tensor của lần lỗi nên GPU
    chưa được giải phóng (6/11 trên Kaggle: lô 16 hết bộ nhớ, lần thử lại cũng hết, tiến trình chết)."""

    def attempt(call):
        try:
            return call()
        except Exception as ex:
            errors.append(f"{type(ex).__name__}: {str(ex)[:200]}")
            if len(errors) == 1:
                print(f"  lỗi khi chép lời (chỉ in lần đầu, có thử lại): {errors[0]}", flush=True)
            return None

    res = attempt(lambda: asr(clips, return_timestamps="word", batch_size=len(clips), generate_kwargs=gen))
    if res is not None:
        return res
    free()
    if len(clips) > 1:
        return [r for c in clips for r in recognize(asr, [c], gen, errors, free)]
    res = attempt(lambda: [asr(clips[0], generate_kwargs=gen)])
    if res is not None:
        return res
    free()
    return [{"text": "", "failed": True}]


def smaller_batch(size: int, new_errors: list[str]) -> int:
    """Lô vừa rồi hết bộ nhớ GPU thì các lô sau nhỏ đi một nửa (đến 1), khỏi lần nào cũng thử hỏng rồi mới làm lẻ.
    Mốc giờ từng từ bắt cả encoder lẫn decoder trả attention (ước chừng ~3 GB mỗi đoạn với model large)."""
    if size > 1 and any("out of memory" in e.lower() for e in new_errors):
        size = max(1, size // 2)
        print(f"  hết bộ nhớ GPU: từ giờ chép lời {size} đoạn mỗi lô", flush=True)
    return size


def cmd_words(args) -> None:
    import numpy as np
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad
    from transformers import pipeline

    import transcribe as tr

    src = tr.Source(args.src, args.work)
    start = parse_time(args.start)
    video = src.fetch_video(args.session)
    audio = tr.load_audio(tr.find_ffmpeg(), video, start + args.minutes * 60)
    spans = get_speech_timestamps(torch.from_numpy(audio), load_silero_vad(), sampling_rate=tr.SR,
                                  max_speech_duration_s=tr.MAX_UTT_S, **tr.VAD)
    lo, hi = int(start * tr.SR), len(audio)
    spans = [(s["start"], s["end"]) for s in spans if lo <= s["start"] < hi]
    asr = pipeline("automatic-speech-recognition", model=args.model, device=args.device,
                   dtype=torch.float16 if args.device.startswith("cuda") else torch.float32)
    gen = {"language": "vi", "task": "transcribe"}
    errors = []
    # mỗi đoạn in "Whisper did not predict an ending timestamp" (vô hại với mốc giờ từng từ) → chỉ in lỗi
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()

    words, spread_n, dropped, kept_spans = [], 0, collections.Counter(), []
    size, k = args.batch_size, 0
    while k < len(spans):
        batch = spans[k:k + size]
        seen = len(errors)
        results = recognize(asr, [np.ascontiguousarray(audio[a:b]) for a, b in batch], gen, errors,
                            torch.cuda.empty_cache)
        size = smaller_batch(size, errors[seen:])
        k += len(batch)
        for (a, b), res in zip(batch, results):
            a_s, b_s = a / tr.SR, b / tr.SR
            if res.get("failed"):
                dropped["error"] += 1
                continue
            text = re.sub(r"\s+", " ", res.get("text", "")).strip()
            if not text:
                dropped["empty"] += 1
                continue
            if tr.compression_ratio(text) > tr.MAX_COMPRESSION:  # lặp vòng, bỏ như transcribe.py
                dropped["repetitive"] += 1
                continue
            kept_spans.append([round(a_s, 2), round(b_s, 2)])
            chunks = res.get("chunks") or []
            if chunks and all(c.get("timestamp") and c["timestamp"][0] is not None for c in chunks):
                for c in chunks:
                    w0, w1 = c["timestamp"]
                    w1 = w1 if w1 is not None else w0
                    for tok in c["text"].split():  # một chunk thường là một từ, đôi khi dính dấu cách
                        words.append({"w": unicodedata.normalize("NFC", tok),
                                      "start": round(min(a_s + w0, b_s), 2), "end": round(min(a_s + w1, b_s), 2)})
            else:
                spread_n += 1
                words += spread(unicodedata.normalize("NFC", text), a_s, b_s)
        print(f"  {k}/{len(spans)} đoạn VAD", flush=True)
    if src.is_remote:
        video.unlink(missing_ok=True)
    if not words:
        sys.exit(f"Không ra từ nào ({len(spans)} đoạn VAD, bỏ {dict(dropped)}): xem lỗi in phía trên")
    out = OUT / args.session / "words.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"stream_id": args.session, "model": args.model, "window": [start, hi / tr.SR],
                               "vad_spans": len(spans), "spans": kept_spans, "spread_spans": spread_n,
                               "dropped": dict(dropped),
                               "errors": len(errors), "batch_size": [args.batch_size, size], "code": VERSION,
                               "words": words}, ensure_ascii=False), encoding="utf-8")
    print(f"{len(words)} từ, {len(spans)} đoạn VAD ({spread_n} đoạn không có mốc giờ từng từ, bỏ "
          f"{dict(dropped) or 0}, {len(errors)} lần lỗi) → {out}")


def folder_of(session: str, old_text: bool) -> Path:
    return OUT / session / OLD_TEXT if old_text else OUT / session


def cmd_oldtext(args) -> None:
    """Không cần GPU: lấy chữ của transcript.json cũ, chia giờ mỗi dòng theo số ký tự từng từ (spread).
    So với mốc giờ từng từ của PhoWhisper trên 2 phiên mẫu (6/11): lệch trung vị 0,3 s, p90 0,9 s."""
    path = args.transcript or TRANSCRIPTS / args.session / "transcript.json"
    if not path.exists():
        sys.exit(f"Không có {path} (chạy collect/sessions.py manifest gdrive:LiveClip/raw để tải về, hoặc --transcript)")
    tr = json.loads(path.read_text(encoding="utf-8"))
    words, spans = [], []
    for u in tr["utterances"]:
        spans.append([u["start"], u["end"]])
        words += spread(unicodedata.normalize("NFC", u["text"]), u["start"], u["end"])
    out = folder_of(args.session, True) / "words.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"stream_id": args.session, "model": tr.get("asr_version"), "source": str(path),
                               "window": [0, tr.get("audio_duration_s")], "vad_spans": len(spans), "spans": spans,
                               "spread_spans": len(spans), "code": VERSION, "words": words}, ensure_ascii=False),
                   encoding="utf-8")
    print(f"{len(words)} từ, {len(spans)} dòng cũ → {out}")


# ---------- split ----------

@functools.lru_cache(maxsize=2)  # chạy cả kho: nạp model một lần
def load_punct(model_id: str, device: str):
    """vibert-capu là model GECToR (Seq2Labels): BERT + một lớp tuyến tính đoán thao tác cho từng từ ($KEEP,
    $APPEND_., $TRANSFORM_CASE_CAPITAL…), kèm code riêng không nạp được bằng AutoModelForTokenClassification.
    Ở đây dựng lại BERT + lớp đó rồi nạp trọng số, khỏi chạy code tải từ Hub."""
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, BertConfig, BertModel

    folder = Path(snapshot_download(model_id, allow_patterns=[
        "config.json", "pytorch_model.bin", "vocabulary/labels.txt", "base_model/*"]))
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    # leakless/vibert-capu kèm sẵn base_model/ (config + vocab viBERT); dragonSwing/vibert-capu thì trỏ lên Hub
    base = str(folder / "base_model") if (folder / "base_model" / "config.json").exists() else cfg["pretrained_name_or_path"]
    labels = (folder / "vocabulary" / "labels.txt").read_text(encoding="utf-8").split()
    # viBERT là model có dấu: do_lower_case mặc định True sẽ bỏ luôn dấu tiếng Việt
    tok = AutoTokenizer.from_pretrained(base, do_lower_case=False, do_basic_tokenize=False)
    tok.add_tokens([START])
    state = torch.load(folder / "pytorch_model.bin", map_location="cpu", weights_only=True)
    bert = BertModel(BertConfig.from_pretrained(base), add_pooling_layer=False)
    rows = state["bert.embeddings.word_embeddings.weight"].shape[0]
    start_ids = tok([START], is_split_into_words=True, add_special_tokens=False)["input_ids"]
    if start_ids != [rows - 1]:
        raise RuntimeError(f"Tokenizer không khớp model: {START} → {start_ids}, model có {rows} token")
    bert.resize_token_embeddings(rows, mean_resizing=False)  # trọng số nạp đè ngay dưới đây
    missing, _ = bert.load_state_dict({k[5:]: v for k, v in state.items() if k.startswith("bert.")}, strict=False)
    if missing:
        raise RuntimeError(f"Thiếu trọng số BERT: {missing[:5]}")
    head = torch.nn.Linear(state["classifier.weight"].shape[1], state["classifier.weight"].shape[0])
    head.load_state_dict({"weight": state["classifier.weight"], "bias": state["classifier.bias"]})
    if head.out_features != len(labels):
        raise RuntimeError(f"Model có {head.out_features} nhãn nhưng labels.txt có {len(labels)}")
    return tok, bert.to(device).eval(), head.to(device).eval(), labels


def punctuate(words: list[str], model_id: str, device: str | None = None,
              window: int = 48, overlap: int = 12) -> list[str]:
    """Dấu câu sau từng từ ('' nếu không có). Chạy theo cửa sổ `window` từ chồng nhau `overlap` từ (như
    GecBERTModel gốc: chunk 48, overlap 12); mỗi từ lấy kết quả của cửa sổ mà nó nằm xa mép nhất.
    Một lượt duy nhất, chỉ so $KEEP với các nhãn thêm dấu: nhãn viết hoa ($TRANSFORM_CASE_*) bị bỏ qua, nếu không
    từ cần cả viết hoa lẫn dấu chấm (tên riêng cuối câu) sẽ mất dấu (bản gốc chạy 3 lượt để sửa dần)."""
    import torch

    if not words:
        return []
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok, bert, head, labels = load_punct(model_id, device)
    cand = [i for i, name in enumerate(labels) if name == "$KEEP" or name in APPEND]
    clean = [w.lower().strip(".,?!:") or w.lower() for w in words]
    marks = [""] * len(words)
    k, step = 0, window - overlap
    while True:
        chunk = clean[k:k + window]
        last = k + window >= len(clean)
        enc = tok([START] + chunk, is_split_into_words=True, add_special_tokens=False, return_tensors="pt")
        first = {}  # vị trí subtoken đầu của mỗi từ (từ 0 là $START)
        for pos, wid in enumerate(enc.word_ids()):
            if wid is not None and wid not in first:
                first[wid] = pos
        with torch.inference_mode():
            hidden = bert(input_ids=enc["input_ids"].to(device),
                          attention_mask=enc["attention_mask"].to(device)).last_hidden_state[0]
            ids = sorted(first)
            best = head(hidden[[first[w] for w in ids]])[:, cand].argmax(-1).tolist()
        pred = {w: labels[cand[b]] for w, b in zip(ids, best)}
        lo = 0 if k == 0 else overlap // 2
        hi = len(chunk) if last else window - overlap // 2
        for j in range(lo, hi):
            marks[k + j] = APPEND.get(pred.get(j + 1, ""), "")
        if last:
            return marks
        k += step


def make_sentences(words: list[dict], marks: list[str]) -> list[dict]:
    """Cắt chuỗi từ thành câu: sau dấu kết câu, hoặc ở chỗ lặng >= GAP_S; câu quá MAX_S cắt thêm ở dấu phẩy;
    mảnh ngắn hơn MIN_S nhập vào câu trước."""
    pieces, cur = [], []
    for i, w in enumerate(words):
        if cur and w["start"] - words[i - 1]["end"] >= GAP_S:
            pieces.append(cur)
            cur = []
        cur.append(i)
        if marks[i] in END_MARKS:
            pieces.append(cur)
            cur = []
    if cur:
        pieces.append(cur)

    def dur(p):
        return words[p[-1]]["end"] - words[p[0]]["start"]

    split = []
    for p in pieces:  # câu quá dài: cắt ở dấu phẩy gần giữa nhất (không có phẩy thì ở chỗ lặng dài nhất), lặp
        stack = [p]
        while stack:
            q = stack.pop(0)
            if dur(q) <= MAX_S or len(q) < 2:
                split.append(q)
                continue
            mid = words[q[0]]["start"] + dur(q) / 2
            # chỉ cắt ở chỗ để lại mỗi bên >= MIN_S (không thì mảnh nhỏ bị nhập ngược lại vào câu trước)
            cuts = [j for j in range(len(q) - 1) if words[q[j]]["end"] - words[q[0]]["start"] >= MIN_S
                    and words[q[-1]]["end"] - words[q[j + 1]]["start"] >= MIN_S] or list(range(len(q) - 1))
            commas = [j for j in cuts if marks[q[j]] == ","]
            if commas:
                j = min(commas, key=lambda j: abs(words[q[j]]["end"] - mid))
            else:  # lặng dài nhất (làm tròn 0,1 giây), ngang nhau thì gần giữa nhất
                j = max(cuts, key=lambda j: (round(words[q[j + 1]]["start"] - words[q[j]]["end"], 1),
                                             -abs(words[q[j]]["end"] - mid)))
            stack[:0] = [q[:j + 1], q[j + 1:]]
    merged = []
    for p in split:
        gap = words[p[0]]["start"] - words[merged[-1][-1]]["end"] if merged else None
        if merged and dur(p) < MIN_S and gap is not None and gap < GAP_S:
            merged[-1] = merged[-1] + p
        else:
            merged.append(p)
    def word(i):  # PhoWhisper thêm "." vào cuối mọi đoạn VAD (31.553/31.553 dòng, 6/11): bỏ, chỉ giữ dấu model đoán
        return (words[i]["w"].rstrip(".,?!:") or words[i]["w"]) + marks[i]

    out = []
    for n, p in enumerate(merged, start=1):
        text = " ".join(word(i) for i in p)
        out.append({"utt_id": f"s{n:04d}", "start": words[p[0]]["start"], "end": words[p[-1]]["end"],
                    "text": re.sub(r"\s+", " ", text).strip()})
    return out


def drop_invented(words: list[dict], spans: list) -> tuple[list[bool], list[dict]]:
    """Đoạn VAD mà PhoWhisper bịa câu (>= MIN_INVENTED từ, nhanh hơn MAX_WPS từ/giây): bỏ mọi từ trong đoạn."""
    keep, bad = [True] * len(words), []
    for a, b in spans:
        idx = [i for i, w in enumerate(words) if w["start"] >= a - 0.01 and w["end"] <= b + 0.01]
        if len(idx) >= MIN_INVENTED and len(idx) / max(b - a, 0.05) > MAX_WPS:
            bad.append({"start": a, "end": b, "text": " ".join(words[i]["w"] for i in idx)})
            for i in idx:
                keep[i] = False
    return keep, bad


def vad_spans(data: dict, session: str) -> tuple[list | None, str]:
    """Biên các đoạn VAD. words.json từ code <= 2026-11-06c chưa lưu: lấy từ transcript.json cũ (cùng VAD,
    cùng audio: kiểm 6/11, mọi từ của 2 phiên mẫu đều nằm trong một dòng cũ)."""
    if data.get("spans"):
        return data["spans"], "words.json"
    path = TRANSCRIPTS / session / "transcript.json"
    if path.exists():
        utts = json.loads(path.read_text(encoding="utf-8"))["utterances"]
        return [[u["start"], u["end"]] for u in utts], str(path.relative_to(ROOT))
    return None, ""


def cmd_split(args) -> None:
    folder = folder_of(args.session, args.old_text)
    data = json.loads((folder / "words.json").read_text(encoding="utf-8"))
    words = data["words"]
    tokens = [w["w"] for w in words]
    cache = folder / "punct.json"
    if args.no_punct:
        marks = [""] * len(words)
    else:
        old = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
        if old.get("model") == args.punct_model and old.get("words") == tokens:
            marks = old["marks"]
            print(f"Dùng lại dấu câu đã đoán ở {cache.name}")
        else:
            marks = punctuate(tokens, args.punct_model, args.device)
            cache.write_text(json.dumps({"model": args.punct_model, "words": tokens, "marks": marks},
                                        ensure_ascii=False), encoding="utf-8")
        count = collections.Counter(m for m in marks if m)
        print(f"Dấu câu sau {sum(count.values())}/{len(marks)} từ: {dict(count.most_common())}")
    spans, source = vad_spans(data, args.session)
    bad = []
    if spans is None:
        print(f"!! Không biết biên đoạn VAD (words.json cũ, không có {TRANSCRIPTS.name}/{args.session}/"
              "transcript.json): không lọc được đoạn bịa")
    else:
        keep, bad = drop_invented(words, spans)
        words = [w for w, k in zip(words, keep) if k]
        marks = [m for m, k in zip(marks, keep) if k]
        print(f"Bỏ {len(bad)} đoạn bịa ({len(keep) - len(words)} từ; >= {MIN_INVENTED} từ và > {MAX_WPS:g} từ/giây; "
              f"biên đoạn VAD lấy từ {source})")
        for b in bad:
            print(f"   {b['start']:.1f}–{b['end']:.1f}s: {b['text'][:90]}")
    sents = make_sentences(words, marks)
    lens = sorted(s["end"] - s["start"] for s in sents)
    out = folder / "sentences.json"
    out.write_text(json.dumps({"stream_id": args.session, "asr_model": data["model"],
                               "punct_model": None if args.no_punct else args.punct_model,
                               "params": {"gap_s": GAP_S, "min_s": MIN_S, "max_s": MAX_S, "max_wps": MAX_WPS,
                                          "min_invented": MIN_INVENTED},
                               "invented": bad, "utterances": sents}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(sents)} câu, trung vị {lens[len(lens) // 2]:.1f}s, dài nhất {lens[-1]:.1f}s, "
          f"< 2s: {sum(x < 2 for x in lens)} → {out}")


# ---------- transfer ----------

def transfer(sents: list[dict], doc: dict) -> list[dict]:
    """Nhãn cũ (dòng VAD) → câu mới, theo thời gian chồng lên nhau.
    giữ     câu nằm trong các dòng cũ cùng nhãn, không phải mảnh ở mép như dưới.
    xem lại dòng cũ bị tách thành nhiều câu và câu là mảnh ở mép giáp dòng kế bên khác nhãn. Dòng gộp 2 ý
            khác nhãn thì người gán chỉ chọn được nhãn của một ý; ý kia thường cùng nhãn với dòng kế bên, nên
            mảnh mép đó có thể sai. Dòng nằm giữa các dòng cùng nhãn bị tách thì giữ: bản đầu (6/11) bắt
            xem lại mọi mảnh, ra 84–89% số câu của 2 phiên mẫu.
    gán lại câu vắt qua các dòng khác nhãn (< KEEP thời gian cùng nhãn)."""
    old = doc["utterances"]
    label = [(u["phase"], u["product_id"]) for u in old]

    def overlap(s, u):
        return min(s["end"], u["end"]) - max(s["start"], u["start"])

    pieces = collections.defaultdict(list)  # dòng cũ → các câu mới chồng lên nó >= 0,5 s, theo thứ tự
    for k, s in enumerate(sents):
        for i, u in enumerate(old):
            if overlap(s, u) >= 0.5:
                pieces[i].append(k)
    out = []
    for k, s in enumerate(sents):
        share = collections.Counter()
        rows, main, best = [], None, 0.0
        for i, u in enumerate(old):
            ov = overlap(s, u)
            if ov > 0:
                share[label[i]] += ov
                rows.append(u["utt_id"])
                if ov > best:
                    main, best = i, ov
        total = sum(share.values())
        if not total:
            out.append({**s, "phase": None, "product_id": None, "status": "ngoài cửa sổ", "old": []})
            continue
        (phase, pid), top = share.most_common(1)[0]
        keep = top / total >= KEEP
        p = pieces.get(main, [])
        edge = len(p) > 1 and (
            (k == p[0] and main > 0 and label[main - 1] != label[main])
            or (k == p[-1] and main + 1 < len(old) and label[main + 1] != label[main]))
        status = "gán lại" if not keep else "xem lại" if edge else "giữ"
        out.append({**s, "phase": phase if keep else None, "product_id": pid if keep else None,
                    "guess": {"phase": phase, "product_id": pid}, "status": status, "old": rows})
    return out


def cmd_transfer(args) -> None:
    folder = folder_of(args.session, args.old_text)
    sents = json.loads((folder / "sentences.json").read_text(encoding="utf-8"))["utterances"]
    for path in args.labels:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        lo, hi = doc["window"]
        inside = [s for s in sents if s["start"] >= lo - 1 and s["end"] <= hi + 1]
        res = transfer(inside, doc)
        st = collections.Counter(r["status"] for r in res)
        print(f"== {Path(path).name}: {len(doc['utterances'])} dòng cũ → {len(inside)} câu mới; "
              f"giữ nhãn {st['giữ']}, xem lại {st['xem lại']} (từ dòng cũ bị tách), gán lại {st['gán lại']} "
              f"(vắt qua dòng khác nhãn); phải người xem {(st['xem lại'] + st['gán lại']) / max(len(res), 1):.0%}")
        out = folder / f"transfer__{doc['annotator']}.json"
        out.write_text(json.dumps({"from": Path(path).name, "keep": KEEP, "sentences": res},
                                  ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"   → {out}")


def cmd_corpus(args) -> None:
    """Mọi phiên use = 1 trong data/manifest.csv: oldtext + split, chép sentences.json vào thư mục phiên
    (cache của collect/sessions.py) và đẩy lên Drive nếu có --push. Phiên đã có sentences.json cùng VERSION thì bỏ qua."""
    with (ROOT / "data" / "manifest.csv").open(encoding="utf-8-sig") as f:
        names = [r["stream_id"] for r in csv.DictReader(f) if r["use"] == "1"]
    done, total = 0, collections.Counter()
    for n, name in enumerate(names, 1):
        dest = TRANSCRIPTS / name / "sentences.json"
        if dest.exists() and json.loads(dest.read_text(encoding="utf-8")).get("code") == VERSION and not args.force:
            continue
        print(f"[{n}/{len(names)}] {name}", flush=True)
        cmd_oldtext(argparse.Namespace(session=name, transcript=None))
        cmd_split(argparse.Namespace(session=name, punct_model=args.punct_model, no_punct=False,
                                     device=args.device, old_text=True))
        sent = json.loads((folder_of(name, True) / "sentences.json").read_text(encoding="utf-8"))
        tr = json.loads((TRANSCRIPTS / name / "transcript.json").read_text(encoding="utf-8"))
        sent.update({"asr_version": tr["asr_version"], "audio_duration_s": tr.get("audio_duration_s"),
                     "units": "sentence", "code": VERSION})
        dest.write_text(json.dumps(sent, ensure_ascii=False, indent=1), encoding="utf-8")
        if args.push:
            subprocess.run(["rclone", "copyto", str(dest), f"{args.push}/{name}/sentences.json"], check=True)
        done += 1
        total["lines"] += len(tr["utterances"])
        total["sents"] += len(sent["utterances"])
        total["invented"] += len(sent.get("invented", []))
    print(f"Xong {done} phiên: {total['lines']} dòng cũ → {total['sents']} câu, bỏ {total['invented']} đoạn bịa")


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description="Thử cắt câu ASR theo nghĩa và chuyển nhãn sang câu mới")
    sub = p.add_subparsers(dest="command", required=True)
    w = sub.add_parser("words", help="PhoWhisper kèm mốc giờ từng từ (cần GPU)")
    w.add_argument("src")
    w.add_argument("session")
    w.add_argument("--start", default="0:00:00")
    w.add_argument("--minutes", type=float, default=40)
    w.add_argument("--model", default="vinai/PhoWhisper-large")
    w.add_argument("--device", default="cuda")
    w.add_argument("--batch-size", type=int, default=2,
                   help="mốc giờ từng từ phải giữ attention: lô 16 hết bộ nhớ T4 (6/11); hết bộ nhớ thì tự giảm")
    w.add_argument("--work", type=Path, default=Path(tempfile.gettempdir()) / "liveclip_asr")
    o = sub.add_parser("oldtext", help=f"không cần GPU: từ của transcript.json cũ, giờ chia theo ký tự → {OLD_TEXT}/")
    o.add_argument("session")
    o.add_argument("--transcript", type=Path, help=f"mặc định {TRANSCRIPTS.relative_to(ROOT)}/<phiên>/transcript.json")
    s = sub.add_parser("split", help="thêm dấu câu và cắt câu")
    s.add_argument("session")
    s.add_argument("--punct-model", default=PUNCT_MODEL)
    s.add_argument("--no-punct", action="store_true", help="chỉ cắt theo khoảng lặng giữa các từ")
    s.add_argument("--device", help="mặc định cuda nếu có, không thì cpu")
    t = sub.add_parser("transfer", help="chuyển nhãn cũ sang câu mới")
    t.add_argument("session")
    t.add_argument("labels", nargs="+", type=Path)
    c = sub.add_parser("corpus", help="oldtext + split cho mọi phiên use = 1 → <phiên>/sentences.json")
    c.add_argument("--punct-model", default=PUNCT_MODEL)
    c.add_argument("--device", default="cpu")
    c.add_argument("--push", help="đẩy sentences.json lên remote, vd gdrive:LiveClip/raw")
    c.add_argument("--force", action="store_true", help="làm lại cả phiên đã có")
    for x in (s, t):
        x.add_argument("--old-text", action="store_true", help=f"dùng {OLD_TEXT}/words.json của bước oldtext")
    args = p.parse_args()
    {"words": cmd_words, "oldtext": cmd_oldtext, "split": cmd_split, "corpus": cmd_corpus, "transfer": cmd_transfer}[args.command](args)


if __name__ == "__main__":
    main()
