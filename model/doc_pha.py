"""Gemini đọc pha của từng câu, làm đặc trưng thêm cho LightGBM (25/12).

    python model/doc_pha.py run --provider kaggle          # đọc cả train, dev, test → data/phase/gemini_pha/<phần>.json
    python model/stack.py cv   --run 20261125_0105 --gem data/phase/gemini_pha --sets F --rounds 50
    python model/stack.py save --run 20261125_0105 --gem data/phase/gemini_pha --set F --rounds 50   # → stack_g3_gem.*

Gemini 3 Flash đọc từng khúc 40 câu (kèm 5 câu trước, 3 câu sau) theo luật gán pha, suy nghĩ `minimal`, trả một chữ cái
cho mỗi câu. Một mình nó không hơn PhoBERT, nhưng sai ở chỗ khác, nên LightGBM ghép hai bên thì tốt hơn cả hai.
Khi chạy live, J3 gọi `read_session` (bật bằng LIVECLIP_PHASE_LLM=1); câu nào chưa đọc được thì giữ pha của model cũ.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import math
import re
import sys
import threading
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (HERE, ROOT / "llm"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import card  # noqa: E402  (llm/card.py: cách ghi giờ, tên kênh, hãng)

CHUNK, BEFORE, AFTER = 40, 5, 3
MAX_TOKENS = 4000
MIN_READ = 0.9  # câu trả lời thiếu quá 10% số câu thì coi là hỏng
CODES = {"G": "PRICE_DEAL", "D": "DEMO", "H": "QA", "L": "BENEFIT", "C": "CTA", "M": "INTRO", "K": "FILLER"}
PHASES7 = list(CODES.values())
GROUP = {"INTRO": 0, "BENEFIT": 0, "DEMO": 0, "PRICE_DEAL": 1, "CTA": 1, "QA": 2, "FILLER": 2}  # BAN, GIA_CHOT, KHAC
AROUND = (-2, -1, 1, 2)
FEATURES = ([f"G_7_{p}" for p in PHASES7] + [f"G_3_{g}" for g in range(3)]
            + [f"G_3_{g}_{d:+d}" for d in AROUND for g in range(3)])

SYSTEM = """Bạn gán pha cho từng câu nói của host trong livestream bán hàng tiếng Việt. Chữ do máy nghe chép lại nên có thể méo; đọc cả đoạn rồi hãy gán. Mỗi câu đúng một pha. Xét từ trên xuống, khớp luật nào trước thì dừng:
G (giá, ưu đãi): có con số giá hoặc ưu đãi cụ thể để bán: giá, % giảm, voucher có giá trị, quà kèm đơn, mua 2 tính 1, số suất còn lại, giá hàng ngoài đem so. Trả lời người xem bằng giá cũng vậy. Không phải G: dung tích, mã giỏ, số không dính tới việc bán; voucher chung chung, úp mở giá thì là C.
D (thử món): tay host đang thao tác thử trên camera: thoa, lau, bóp ra tay, mặc thử, nấu, bấm nút, mở nắp, tháo lắp. Chỉ giơ món lên thì thường là M. "Lát nữa mình test" không phải D.
H (hỏi đáp): host đang nói chuyện với một người xem cụ thể. Tính cả chuỗi câu: từ câu đọc comment, gọi tên hay lặp lại câu hỏi, rồi MỌI câu tiếp theo còn đang trả lời người đó, kể cả câu trả lời chỉ nêu thành phần, công dụng, cách dùng, size, còn hàng hay không, hay khuyên người đó mua món nào. Chuỗi hết khi host quay lại nói chung cho cả live hoặc chuyển sang giới thiệu món. Dấu hiệu: xưng hô với một người ("mẹ", "chị", "bạn" kèm tên hay hoàn cảnh riêng), câu trả lời không có câu hỏi trong lời host vì câu hỏi nằm ở comment. Host tự giảng cho cả live, không nhắm ai, thì theo nội dung. Đáp comment không hỏi về sản phẩm, đơn hàng của ai đó thì là K.
L (lợi ích): công dụng, hiệu quả, điểm mạnh khi dùng; thông số có tác dụng ("giữ nhiệt 12 giờ"). Chỉ nêu thành phần, chất liệu thì là M.
C (kêu chốt): hối mua, bấm giỏ, đếm ngược, không kèm con số; "comment chiều cao cân nặng để em tư vấn"; đọc comment chốt đơn. Kêu thả tim, follow thì là K. Giới thiệu kèm "chốt nha" là C.
M (món là gì): tên, hãng, thành phần, chất liệu, dung tích, size, xuất xứ, dành cho ai, cách dùng, bảo hành, đổi trả, giao hàng thường.
K (khác): chào, thả tim, chờ, tán gẫu, chuyện đơn hàng, minigame, kể bối cảnh.
Câu ngắn ("ừ", "nè", "ok") lấy pha của câu trước; mở đầu một đoạn ngoài lề thì K. Câu máy chép bịa, lạc hẳn ngữ cảnh: K.
Trả lời đúng một đối tượng json, đủ mọi câu cần gán, không viết gì thêm: {"s0001": "M", "s0002": "C"}"""


def message(utts: list[dict], texts: list[str], a: int, b: int, channel: str, brand: str = "") -> str:
    """Lời nhắn cho các câu [a, b) của một phiên. texts[i] là chữ của utts[i], đã qua phase.clean_text."""
    out = [f"Kênh: {channel}." + (f" Kênh chính hãng của {brand}." if brand else "")]
    if a:
        out += ["Mấy câu ngay trước (không gán):"] + texts[max(0, a - BEFORE):a]
    out += ["", f"Các câu cần gán ({b - a} câu):"]
    out += [f"{utts[i]['utt_id']} [{card.mmss(utts[i]['start'])}] {texts[i]}" for i in range(a, b)]
    if b < len(utts):
        out += ["", "Mấy câu ngay sau (không gán):"] + texts[b:b + AFTER]
    return "\n".join(out) + "\n\nTrả lời bằng json."


def parse(content: str, utt_ids: list[str]) -> dict[str, str]:
    """{utt_id: pha 7 nhãn}; rỗng nếu câu trả lời hỏng hoặc thiếu quá nhiều câu."""
    m = re.search(r"\{.*\}", content or "", re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except ValueError:
        return {}
    got = {x: CODES.get(str(d.get(x, "")).strip().upper()[:1]) for x in utt_ids}
    got = {x: p for x, p in got.items() if p}
    return got if len(got) >= MIN_READ * len(utt_ids) else {}


def add_features(feats: list[dict], labels: dict[str, str]) -> list[dict]:
    """Thêm các cột FEATURES vào đặc trưng của một cửa sổ (xếp theo giờ); labels: id câu → pha Gemini đọc."""
    seven, three = [], []
    for f in feats:
        p = labels.get(f["id"])
        seven.append([float(p == x) for x in PHASES7] if p else [math.nan] * 7)
        three.append([float(GROUP[p] == g) for g in range(3)] if p else [math.nan] * 3)
    for i, f in enumerate(feats):
        f.update({f"G_7_{x}": v for x, v in zip(PHASES7, seven[i])})
        f.update({f"G_3_{g}": three[i][g] for g in range(3)})
        for d in AROUND:
            row = three[i + d] if 0 <= i + d < len(feats) else [math.nan] * 3
            f.update({f"G_3_{g}_{d:+d}": row[g] for g in range(3)})
    return feats


def llm_args(provider: str, model: str) -> argparse.Namespace:
    import providers
    ns = argparse.Namespace(provider=provider, model=model, thinking="minimal", json="auto", temperature=None,
                            top_p=None, top_k=None, base_url=None, key_file=None, workers=4, max_tokens=MAX_TOKENS)
    providers.resolve(ns)
    return ns


def body_for(la: argparse.Namespace, text: str) -> dict:
    import providers
    return providers.make_body(la, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
                               max_tokens=MAX_TOKENS)


def answer_text(resp: dict) -> str:
    return ((((resp or {}).get("choices") or [{}])[0].get("message")) or {}).get("content") or ""


# ---------------------------------------------------------------- lúc live (J3)

_READ: dict[tuple[str, int], tuple[str, dict[str, str]]] = {}  # (phiên, câu đầu khúc) → (hash lời nhắn, pha)
_LOCKS: dict[str, threading.Lock] = collections.defaultdict(threading.Lock)
_GUARD = threading.Lock()
KEEP_SESSIONS = 8


def read_session(sid: str, utts: list[dict], texts: list[str], upto: int, channel: str, brand: str,
                 ask: Callable[[str], str], workers: int = 4) -> dict[str, str]:
    """Pha Gemini đọc cho các câu từ đầu phiên tới câu `upto`. Khúc đã đọc thì dùng lại; khúc cuối chưa đủ 40 câu sẽ
    được đọc lại khi có thêm câu. Lượt gọi hỏng thì các câu của khúc đó không có pha. Nhiều món của một phiên gọi
    cùng lúc thì lần lượt chờ nhau, để không hỏi hai lần cùng một khúc."""
    with _GUARD:
        lock = _LOCKS[sid]
        for old in [s for s in _LOCKS if s != sid][:max(0, len(_LOCKS) - KEEP_SESSIONS)]:
            if not _LOCKS[old].locked():
                del _LOCKS[old]
                for k in [k for k in _READ if k[0] == old]:
                    del _READ[k]

    def one(a: int) -> dict[str, str]:
        b = min(a + CHUNK, len(utts))
        text = message(utts, texts, a, b, channel, brand)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        hit = _READ.get((sid, a))
        if hit and hit[0] == digest:
            return hit[1]
        try:
            got = parse(ask(text), [utts[i]["utt_id"] for i in range(a, b)])
        except Exception as ex:  # noqa: BLE001
            print(f"[pha] Gemini đọc pha lỗi {sid} câu {a}: {ex}", flush=True)
            got = {}
        if got:
            _READ[sid, a] = (digest, got)
        elif hit:  # lần này hỏng thì dùng lần đọc trước của khúc (ít câu hơn)
            return hit[1]
        return got

    out: dict[str, str] = {}
    with lock, concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for got in pool.map(one, range(0, min(upto + 1, len(utts)), CHUNK)):
            out.update(got)
    return out


# ---------------------------------------------------------------- đọc cả bộ dữ liệu để học LightGBM

def load_labels(folder: Path) -> dict[str, str]:
    """id câu → pha Gemini đọc, gộp mọi phần do `run` ghi."""
    out: dict[str, str] = {}
    for f in sorted(folder.glob("*.json")):
        out.update(json.loads(f.read_text(encoding="utf-8")))
    if not out:
        sys.exit(f"No Gemini phase files in {folder} (python model/doc_pha.py run)")
    return out


def cmd_run(args) -> None:
    import providers
    la = llm_args(args.provider, args.model)
    key = providers.api_key(la)
    args.out.mkdir(parents=True, exist_ok=True)
    for part in args.parts:
        rows = [json.loads(x) for x in (args.split / f"{part}.jsonl").read_text(encoding="utf-8").splitlines()]
        units: dict[str, list[dict]] = collections.defaultdict(list)
        for r in rows:
            units[r["unit"]].append(r)
        jobs = []
        for rs in units.values():
            rs.sort(key=lambda r: r["start"])
            jobs += [(rs, a) for a in range(0, len(rs), CHUNK)]

        def one(job) -> dict[str, str]:
            rs, a = job
            b = min(a + CHUNK, len(rs))
            text = message(rs, [r["text"] for r in rs], a, b, card.channel_of(rs[0]["stream_id"]),
                           card.SHOP_BRAND.get(rs[0]["shop"]) or "")
            for _ in range(3):
                got = parse(answer_text(providers.call(la, key, body_for(la, text))), [r["utt_id"] for r in rs[a:b]])
                if got:
                    return {r["id"]: got[r["utt_id"]] for r in rs[a:b] if r["utt_id"] in got}
            return {}

        out: dict[str, str] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for got in pool.map(one, jobs):
                out.update(got)
        (args.out / f"{part}.json").write_text(json.dumps(out, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
        print(f"{part}: {len(jobs)} khúc, {len(out)}/{len(rows)} câu -> {args.out / f'{part}.json'}", flush=True)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--split", type=Path, default=ROOT / "data" / "phase" / "split_g3")
    p.add_argument("--out", type=Path, default=ROOT / "data" / "phase" / "gemini_pha")
    p.add_argument("--parts", nargs="+", default=["train", "dev", "test"])
    p.add_argument("--provider", default="kaggle")
    p.add_argument("--model", default="google/gemini-3-flash-preview")
    p.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    cmd_run(args)


if __name__ == "__main__":
    main()
