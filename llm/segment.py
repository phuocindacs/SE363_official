"""
Tách món bằng LLM: đọc cả cửa sổ lời host (kèm lúc đổi ghim giỏ), chia thành đoạn bán từng món; chấm so với nhãn;
rồi điền thẻ món (prompt của llm/card.py) trên đoạn đoán ra để có số end-to-end.

    python llm/segment.py run --side train --sample 4      # thử prompt trên vài cửa sổ train
    python llm/segment.py eval --side train                 # biên món ±15s/±30s và khớp từng câu, kèm các mốc
    python llm/segment.py run --side test
    python llm/segment.py cards --side test                 # thẻ món trên đoạn đoán (gọi API), chấm như card.py

Đầu vào mỗi cửa sổ gán (40 phút): mọi câu trong cửa sổ "s0123 [mm:ss] lời host", chen dòng "[mm:ss] [ghim G4]" lúc
món đang ghim đổi (G đánh theo thứ tự món được ghim lần đầu; ghim không có tên hay giá).
Không gửi comment. Luật tách theo luật gán product segment (README, mục Gán nhãn).

Bản này đọc cả cửa sổ một lượt, tức là được nhìn cả phần sau (offline). Lúc chạy live phải cắt theo từng khúc và
mang theo danh sách món đã thấy; số ở đây là mức có được khi nhìn đủ ngữ cảnh.

Chỉ lấy cửa sổ có `use = all` (phiên `phase` không dùng cho tách món). Khoá API và --provider (deepseek, uit-qwen…) như llm/card.py.
"""

import argparse
import collections
import concurrent.futures
import csv
from dataclasses import dataclass, field
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "pipeline"))
import card  # noqa: E402
import providers  # noqa: E402
import tien_ich  # noqa: E402
from tien_ich import match_points  # noqa: E402

EDGE = tien_ich.EDGE
SEG_VERSION = "seg_v1"
SYSTEM = """\
Bạn đọc lời host của một đoạn livestream bán hàng trên TikTok bằng tiếng Việt (khoảng 40 phút). Chữ do máy nghe chép \
lại nên có thể sai chính tả, nghe méo tên hàng. Mỗi dòng là một câu: mã câu, mốc [mm:ss], lời host. Dòng \
"[ghim Gk]" là lúc host đổi món đang ghim trong giỏ hàng (Gk là món ghim thứ k, cùng món thì cùng số; không có tên \
hay giá). Hãy chia đoạn này thành các đoạn host bán từng món và trả lời bằng đúng một đối tượng json, không viết gì \
thêm.

Luật chia:
- Một món là một sản phẩm thật. Biến thể (màu, mùi, size, dung tích, vị) là cùng một món. Khác loại, khác công thức \
dù cùng hãng (sữa bột và sữa nước, bỉm dán và bỉm quần) là món riêng. Đánh số món theo thứ tự xuất hiện.
- Đoạn của món bắt đầu ở câu đầu tiên nói về món với ý bán: giới thiệu, đọc mã, ghim, báo giá. Câu chuyển ý ("rồi \
qua em tiếp theo") thuộc món mới. Câu nhắc trước ("lát lên em kia") không tính. Host đọc tên món người xem hỏi trong \
vài giây chưa phải là bắt đầu bán món đó. Đoạn kết thúc ngay trước câu bắt đầu món sau.
- Ngoài lề (chào, cảm ơn, đơn hàng, giao hàng, tán gẫu, minigame, tư vấn chung không về một món): không quá 60 giây \
thì vẫn tính vào món đang bán; quá 60 giây thì để ngoài, không thuộc món nào. Trước món đầu tiên thì để ngoài.
- Vòng kêu chốt chung ("chốt trong live đi") vẫn thuộc món đang bán, kể cả dài.
- Quay lại món cũ từ 30 giây trở lên thì tính là một đoạn mới của món cũ (cùng món). Nhắc xen món khác dưới 30 giây \
giữa lúc đang bán một món thì vẫn thuộc món đang bán.
- Món mới nói dưới 30 giây: chỉ tạo món khi host chuyển hẳn sang bán món đó cho cả live (chuyển ý, giới thiệu, báo \
giá, đọc mã) rồi đi tiếp. Trả lời comment và ghim lần lượt nhiều món, món nào cũng dưới 30 giây, thì coi như ngoài lề.
- Món hết hàng, không bán trong live thì không tạo món.

Trả lời: {"products": [{"name": "tên món ngắn", "segments": [["s0012", "s0045"], ["s0120", "s0131"]]}]}, mỗi đoạn là \
mã câu đầu và mã câu cuối (gồm cả hai), các đoạn theo thứ tự thời gian, không chồng nhau giữa các món. Câu không \
thuộc món nào thì không nằm trong đoạn nào."""


# v1b (17/11): sửa 2 loại lỗi thấy ở Qwen biểu quyết 3 lần trên train (82 biên bị sót, ±30s): 40 "gộp" (nối món
# trước sang món sau, nhất là món cùng loại khác dòng như củ sạc Anker 100W 4 cổng và củ sạc nhanh 20W) và 42
# "ngoài" (bắt đầu món muộn hơn câu đầu host nhắc tới). Chỉ đổi 2 luật đầu, thêm luật về ghim; phần còn lại như v1.
SEG_V1B = "seg_v1b"
SYSTEM_B = SYSTEM.replace(
    """- Một món là một sản phẩm thật. Biến thể (màu, mùi, size, dung tích, vị) là cùng một món. Khác loại, khác công thức dù cùng hãng (sữa bột và sữa nước, bỉm dán và bỉm quần) là món riêng. Đánh số món theo thứ tự xuất hiện.""",
    """- Một món là một sản phẩm thật, thường là một mã trong giỏ. Biến thể là các lựa chọn khi mua cùng một mã (màu, mùi, size, dung tích, vị) và là cùng một món. Khác loại, khác dòng, khác công thức, khác mã dù cùng hãng và cùng nhóm hàng là món riêng (sữa bột và sữa nước, bỉm dán và bỉm quần, củ sạc 4 cổng 100W và củ sạc nhanh 20W, kem chống nắng và sữa chống nắng). Host đọc mã số khác hay mô tả món khác đi thì thường là đã sang món mới. Đánh số món theo thứ tự xuất hiện.""").replace(
    """- Đoạn của món bắt đầu ở câu đầu tiên nói về món với ý bán: giới thiệu, đọc mã, ghim, báo giá.""",
    """- Đoạn của món bắt đầu ở câu đầu tiên nói về món với ý bán: giới thiệu, đọc mã, ghim, báo giá, cầm lên cho xem, trả lời câu hỏi về món rồi bán tiếp món đó. Lấy câu sớm nhất, đừng đợi tới lúc host nói kỹ hay báo giá.""").replace(
    """- Món hết hàng, không bán trong live thì không tạo món.""",
    """- Món hết hàng, không bán trong live thì không tạo món.
- Dòng [ghim Gk] đổi sang số khác thường đi cùng lúc đổi món (host hay nói về món mới vài câu rồi mới ghim, nên đoạn món mới thường bắt đầu trước dòng ghim). Đổi ghim mà lời host vẫn nói món cũ thì vẫn là món cũ.""")
assert SYSTEM_B.count("củ sạc 4 cổng") == 1 and "Lấy câu sớm nhất" in SYSTEM_B and "đổi sang số khác" in SYSTEM_B


# ---------------------------------------------------------------- dữ liệu

def load_units(side: str) -> list[dict]:
    from tien_ich import pin_changes_g as pin_changes  # số G theo thứ tự món được ghim lần đầu
    units = []
    with (card.PROCESSED / "split.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["side"] != "bo" and r["use"] == "all"
                and (side == "all" or r["side"] == side)]
    for r in rows:
        doc = json.loads((card.PROCESSED / r["file"]).read_text(encoding="utf-8"))
        sid, (w0, w1) = r["stream_id"], doc["window"]
        data = card.read_sentences(sid)
        text = {u["utt_id"]: (u.get("text") or "").strip() for u in data["utterances"]}
        utts = sorted(doc["utterances"], key=lambda u: u["start"])
        if card.TEXT:  # bộ chữ khác chỉ chạy quanh cửa sổ nhãn: câu nào trong cửa sổ chưa có chữ thì dừng
            raw = {u["utt_id"]: u.get("text") for u in data["utterances"]}
            miss = [u["utt_id"] for u in utts if raw.get(u["utt_id"]) is None]
            if miss:
                sys.exit(f"{card.TEXTS[card.TEXT]} của {sid} thiếu chữ {len(miss)} câu trong cửa sổ (vd {miss[0]})")
        pins = pin_changes(card.RAW / sid)
        before = [p for p in pins if p[0] < w0]
        pins = before[-1:] + [p for p in pins if w0 <= p[0] <= w1]
        events = [(u["start"], f"{u['utt_id']} [{card.mmss(u['start'])}] {text.get(u['utt_id'], '')}") for u in utts]
        events += [(max(t, w0), f"[{card.mmss(max(t, w0))}] [ghim {g}]") for t, g in pins]
        lines = [line for _, line in sorted(events, key=lambda e: e[0])]
        shop_events = [json.loads(x) for x in (card.RAW / sid / "shop_events.jsonl").read_text(
            encoding="utf-8").splitlines() if x.strip()] if (card.RAW / sid / "shop_events.jsonl").exists() else []
        units.append({"unit": Path(r["file"]).stem, "stream_id": sid, "side": r["side"], "shop": r["shop_group"],
                      "doc": doc, "utts": utts, "text": text, "lines": lines, "shop_events": shop_events,
                      "pins": [(max(t, w0), g) for t, g in pins]})
    return units


def user_message(u: dict) -> str:
    brand = card.SHOP_BRAND.get(u["shop"])
    shop = f"Kênh chính hãng của {brand}." if brand else "Kênh bán nhiều hãng (chuỗi cửa hàng hoặc KOL)."
    return (f"Kênh: {card.channel_of(u['stream_id'])}. {shop}\nCửa sổ {card.mmss(u['doc']['window'][0])}–"
            f"{card.mmss(u['doc']['window'][1])}, {len(u['utts'])} câu:\n" + "\n".join(u["lines"]) +
            "\n\nTrả lời bằng json.")


def parse_segments(content: str, utts: list[dict]) -> list[dict] | None:
    """→ [{name, segments: [[i0, i1], ...]}] theo chỉ số câu trong cửa sổ; mã câu lạ hay ngược thì bỏ đoạn đó."""
    m = re.search(r"\{.*\}", content, re.S)
    try:
        d = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None
    if not isinstance(d, dict) or not isinstance(d.get("products"), list):
        return None
    index = {u["utt_id"]: i for i, u in enumerate(utts)}
    out = []
    for p in d["products"]:
        if not isinstance(p, dict):
            continue
        segs = []
        for s in p.get("segments") or []:
            if isinstance(s, dict):
                s = [s.get("from"), s.get("to")]
            if isinstance(s, (list, tuple)) and len(s) == 2 and s[0] in index and s[1] in index:
                a, b = index[s[0]], index[s[1]]
                if a <= b:
                    segs.append([a, b])
        if segs:
            out.append({"name": str(p.get("name") or "").strip(), "segments": sorted(segs)})
    return out


def assign(products: list[dict], n: int) -> list[int | None]:
    """Mỗi câu một chỉ số món (hay None). Hai món chồng nhau thì món nói trước giữ câu."""
    lab = [None] * n
    for k, p in enumerate(products):
        for a, b in p["segments"]:
            for i in range(a, b + 1):
                if lab[i] is None:
                    lab[i] = k
    return lab


def merge_short(lab: list, utts: list[dict], min_s: float) -> list:
    """Luật 30 giây (quy trình 4.1) làm sau: đoạn món liền nhau ngắn hơn min_s giây thì trả về món đang chạy trước
    nó (đầu cửa sổ thì món sau nó). LLM hay tạo món cho mỗi lần host nhắc món theo comment vài giây."""
    if min_s <= 0:
        return lab
    lab = list(lab)
    while True:
        runs, i = [], 0
        while i < len(lab):
            j = i
            while j + 1 < len(lab) and lab[j + 1] == lab[i]:
                j += 1
            runs.append((i, j))
            i = j + 1
        short = [(k, a, b) for k, (a, b) in enumerate(runs) if lab[a] is not None and len(runs) > 1
                 and utts[b]["end"] - utts[a]["start"] < min_s]
        if not short:
            return lab
        k, a, b = min(short, key=lambda x: utts[x[2]]["end"] - utts[x[1]]["start"])
        fill = lab[runs[k - 1][0]] if k > 0 else lab[runs[k + 1][0]]
        for i in range(a, b + 1):
            lab[i] = fill


# ---------------------------------------------------------------- gọi API

def seg_dir(model: str, thinking: str, method: str = "v1", run: int = 0) -> Path:
    """Lần chạy 0 giữ thư mục cũ; lần chạy r > 0 (gửi seed r) ở thư mục cùng tên thêm _r<r>."""
    name = {"v1": SEG_VERSION, "v1b": SEG_V1B, "v2": SEG_V2, "v2c": SEG_V2C, "v2d": SEG_V2D, "v2e": SEG_V2E}[method]
    name = name if thinking == "default" else f"{name}_think-{thinking}"
    name += VARIANT + (V2_TAG + SPLIT_TAG if method in CHUNKED else "")
    name += card.text_tag()
    return card.out_dir(model, thinking).parent / (name if not run else f"{name}_r{run}")


def with_seed(body: dict, run: int) -> dict:
    """Lần chạy r > 0 gửi seed r: mỗi lần một mẫu khác (cần temperature > 0, như preset uit-qwen). Lần 0 không gửi
    để khớp cache cũ."""
    return {**body, "seed": run} if run else body


def pick(units: list[dict], args) -> list[dict]:
    if args.sessions:
        want = set(args.sessions.split(","))
        units = [u for u in units if u["stream_id"] in want or u["unit"] in want]
    if args.sample:
        units = sorted(random.Random(args.seed).sample(units, min(args.sample, len(units))), key=lambda u: u["unit"])
    return units


def cmd_run(args) -> None:
    if args.method in CHUNKED:
        return cmd_run_v2(args)
    units = pick(load_units(args.side), args)
    folder = seg_dir(args.model, args.thinking, args.method, args.run)
    folder.mkdir(parents=True, exist_ok=True)
    todo = []
    for u in units:
        body = with_seed(providers.make_body(args, [{"role": "system", "content": SYSTEM_B if args.method == "v1b"
                                                     else SYSTEM},
                                                    {"role": "user", "content": user_message(u)}]), args.run)
        same = {k: v for k, v in body.items() if k != "max_tokens"}
        digest = hashlib.sha256(json.dumps(same, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
        path = folder / f"{u['unit']}.json"
        if path.exists() and json.loads(path.read_text(encoding="utf-8")).get("input_hash") == digest:
            continue
        todo.append((u, body, digest, path))
    print(f"{len(units)} cửa sổ ({args.side}), gọi {len(todo)} bằng {args.model} ({folder.relative_to(ROOT)})",
          flush=True)
    if not todo:
        return
    key = providers.api_key(args)
    usage, began = collections.Counter(), time.time()

    def one(job):
        u, body, digest, path = job
        t0 = time.time()
        data = providers.call(args, key, body)
        content = data["choices"][0]["message"].get("content", "")
        products = parse_segments(content, u["utts"])
        rec = {"unit": u["unit"], "model": data.get("model"), "prompt": SEG_VERSION, "input_hash": digest,
               "seconds": round(time.time() - t0, 1), "usage": data.get("usage", {}), "content": content,
               "products": products}
        path.write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        return rec

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(one, job): job[0]["unit"] for job in todo}
        for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            try:
                rec = fut.result()
                usage.update({k: rec["usage"].get(k, 0) or 0 for k in ("prompt_tokens", "completion_tokens")})
                n = len(rec["products"]) if rec["products"] is not None else "không đọc được json"
                print(f"  [{i}/{len(todo)}] {futures[fut]}: {n} món, {rec['seconds']}s", flush=True)
            except Exception as ex:  # noqa: BLE001
                print(f"  [{i}/{len(todo)}] {futures[fut]} LỖI: {ex}", flush=True)
    print(f"Xong trong {(time.time() - began) / 60:.1f} phút; token vào {usage['prompt_tokens']:,}, "
          f"ra {usage['completion_tokens']:,}")


# ---------------------------------------------------------------- seg_v2: theo khúc, gán từng câu

SEG_V2 = "seg_v2"
RULES = SYSTEM.split("Luật chia:")[1].split("Trả lời:")[0].strip()
SYSTEM_V2 = """\
Bạn đọc lời host của một buổi livestream bán hàng trên TikTok bằng tiếng Việt, từng khúc khoảng 10 phút, theo thứ \
tự thời gian. Chữ do máy nghe chép lại nên có thể sai chính tả, nghe méo tên hàng. Mỗi dòng là một câu: mã câu, mốc \
[mm:ss], lời host. Dòng "[ghim Gk]" là lúc host đổi món đang ghim trong giỏ hàng (Gk là món ghim thứ k, cùng món \
thì cùng số; không có tên hay giá). Nhiệm vụ: gán cho TỪNG câu của khúc này số của món host đang bán, hoặc 0 nếu \
câu không thuộc món nào. Đầu vào cho biết các món đã gặp ở các khúc trước (giữ đúng số cũ khi host quay lại món \
cũ) và món đang bán ở cuối khúc trước (khúc này thường nối tiếp món đó). Món mới thì lấy số tiếp theo và ghi tên.

Luật chia:
RULES_HERE

Trả lời bằng đúng một đối tượng json, không viết gì thêm: {"new_products": [{"id": 4, "name": "tên món ngắn"}], \
"labels": {"s0123": 3, "s0124": 3, "s0125": 0, "s0126": 4}}. labels phải có đủ mọi câu của khúc cần gán, \
không gồm các câu của khúc trước.""".replace("RULES_HERE", RULES)
# v2c (20/11): sửa lỗi gộp món soi ở prettyskin_0922 (phiên test, chạy cả phiên 18/11): món đầu khúc 1 được đặt tên
# chung cả dòng hàng ("Combo trị nám (Serum B5, Kem dưỡng, Retin A)") nên các khúc sau khớp mọi combo có B5/retinal
# vào món đó (nuốt 4 món nhãn: retinal mã 1, combo B5 mã 2, combo số 3, combo số 28); danh sách món mang qua khúc
# không có mã giỏ host đọc; nhắc quà tặng kèm làm đổi món giữa chừng. Vì ý sửa đến từ phiên test nên chỉ chọn theo
# train (Vinamilk, Anker ở train cũng có lỗi gộp món cùng loại). Thêm 3 luật + trường code; phần còn lại như v2.
SEG_V2C = "seg_v2c"
RULES_C = RULES + """
- Mã giỏ: host hay đọc mã hay số thứ tự trong giỏ ("mã số một", "vị trí số hai", "combo số hai mươi tám"). Món mới \
nghe được mã thì ghi số mã vào code (vd "1", "28"), không nghe thì để "". Host đọc một mã khác với mã của món đang \
bán và nói về món đó thì thường là đã sang món khác; mã trùng với món đã gặp thì là quay lại món đó. Số vị trí có \
thể bị đảo khi host ghim lại, nên mã chỉ là gợi ý, vẫn phải xem lời host.
- Combo khác món lẻ, combo khác thành phần là món khác nhau, dù có chung một sản phẩm bên trong (combo serum B5 + \
kem dưỡng khác combo serum B3 + kem dưỡng, khác tuýp retinal lẻ).
- Tên món phải đủ riêng để phân biệt với các món khác cùng kênh: loại hàng + điểm riêng (thành phần chính, dòng, \
dung tích), không đặt tên chung cho cả dòng hàng hay gộp mọi thứ host nhắc. Khúc chỉ hướng dẫn cách dùng chung, \
chưa bán một món cụ thể, thì áp luật ngoài lề.
- Nhắc món khác vì là quà tặng kèm, để so sánh, hay dùng chung với món đang bán thì vẫn thuộc món đang bán."""
SYSTEM_V2C = SYSTEM_V2.replace(RULES, RULES_C).replace(
    '{"new_products": [{"id": 4, "name": "tên món ngắn"}]',
    '{"new_products": [{"id": 4, "name": "tên món ngắn", "code": "12"}]')
assert "Mã giỏ" in SYSTEM_V2C and '"code": "12"' in SYSTEM_V2C
# v2d/v2e (22/11, hướng 2 + 3): lỗi soi ở test (locknlock 28:09, 42:50) đều ngay đầu khúc 300s: host nói rõ "qua mã ba
# tư" mà model vẫn gán món đang bán ở cuối khúc trước. v2d: mỗi khúc (trừ khúc đầu) gối lại OVERLAP_S giây cuối khúc
# trước và gán lại phần đó, nên chỗ đổi món không còn nằm ở mép khúc. v2e: như v2d, thêm bảng mã giỏ đã gặp vào mỗi khúc
# (chỉ làm gợi ý: hướng 1 cho thấy trên train cùng mã thường là món khác, vì host ghim lại làm đổi vị trí).
SEG_V2D, SEG_V2E = "seg_v2d", "seg_v2e"
OVERLAP_S = 60.0
RULES_D = RULES_C + """
- Đầu khúc cần gán gối lại vài chục giây cuối khúc trước để gán lại: "món đang bán ở cuối khúc trước" chỉ là kết quả tạm của lượt trước và có thể sai. Host nói chuyển món ("qua mã tiếp theo", "em lên mã …", "xong rồi, sang …") thì đổi món ngay từ câu đó, đừng giữ món cũ vì quán tính."""
SYSTEM_V2D = SYSTEM_V2C.replace(RULES_C, RULES_D)
assert "gối lại" in SYSTEM_V2D
CHUNKED = ("v2", "v2c", "v2d", "v2e")  # các cách gán theo khúc (run_unit_chunked)
CODED = ("v2c", "v2d", "v2e")         # có trường code (mã giỏ)


def system_for(method: str) -> str:
    return {"v2": SYSTEM_V2, "v2c": SYSTEM_V2C, "v2d": SYSTEM_V2D, "v2e": SYSTEM_V2D}[method]


def prompt_for(method: str) -> str:
    return {"v2": SEG_V2, "v2c": SEG_V2C, "v2d": SEG_V2D, "v2e": SEG_V2E}[method]


def code_table(known: dict[int, str]) -> str:
    """v2e: "mã 34 → món 2, 5; mã 62 → món 6" từ tên món đã gặp (v2c ghi "(mã 34)" vào tên)."""
    by = {}
    for k, v in sorted(known.items()):
        c = product_code(v)
        if c:
            by.setdefault(c, []).append(str(k))
    return "; ".join(f"mã {c} → món {', '.join(ks)}" for c, ks in by.items())
CHUNK_SECONDS = 600
CARRY = 8  # số câu cuối khúc trước đưa kèm để nối mạch (--carry đổi giá trị này từ main())
SHOT, SHOT_N = "tt_concungofficial_20261027_0805", 45
V2_TAG = ""  # hậu tố thư mục khi đổi tham số v2 khỏi mặc định, đặt từ main()


def v2_tag(args) -> str:
    """Hậu tố thư mục cho tham số v2 khác mặc định, để các cấu hình không ghi đè nhau (17/11)."""
    if getattr(args, "method", "") not in CHUNKED:
        return ""
    out = ""
    if args.chunk_seconds != CHUNK_SECONDS:
        out += f"_c{args.chunk_seconds:g}"
    if args.shot != SHOT:
        out += "_noshot" if not args.shot else f"_shot-{args.shot[3:20]}"
    if args.shot and args.shot_n != SHOT_N:
        out += f"_n{args.shot_n}"
    if args.carry != CARRY:
        out += f"_carry{args.carry}"
    return out


def chunk_message(u: dict, idx: list[int], known: dict[int, str], last, done: list, codes: bool = False) -> str:
    brand = card.SHOP_BRAND.get(u["shop"])
    shop = f"Kênh chính hãng của {brand}." if brand else "Kênh bán nhiều hãng (chuỗi cửa hàng hoặc KOL)."
    prods = "; ".join(f"{k} = {v}" for k, v in sorted(known.items())) or "chưa có"
    if not done:
        cur = "đây là khúc đầu"
    else:
        cur = f"{last} ({known.get(last, '')})" if last else "0 (đang ngoài lề)"
    t0, t1 = u["utts"][idx[0]]["start"], u["utts"][idx[-1]]["end"]
    lines = [f"Kênh: {card.channel_of(u['stream_id'])}. {shop}", *([card.BOTH_NOTE] if card.TEXT == "both" else []),
             f"Món đã gặp: {prods}", f"Món đang bán ở cuối khúc trước: {cur}"]
    if codes and code_table(known):  # v2e
        lines.insert(-1, f"Mã giỏ đã gặp (chỉ là gợi ý; vị trí trong giỏ có thể đổi khi host ghim lại, nên cùng mã có "
                         f"thể là món khác): {code_table(known)}")
    if done:
        lines.append("Mấy câu cuối khúc trước (đã gán, chỉ để nối mạch, không gán lại):")
        for i in range(max(0, idx[0] - CARRY), idx[0]):
            x = u["utts"][i]
            lines.append(f"{x['utt_id']} [{card.mmss(x['start'])}] {u['text'].get(x['utt_id'], '')} → {done[i] or 0}")
    lines.append(f"Khúc cần gán ({u['utts'][idx[0]]['utt_id']}–{u['utts'][idx[-1]]['utt_id']}, "
                 f"{card.mmss(t0)}–{card.mmss(t1)}):")
    events = [(u["utts"][i]["start"], f"{u['utts'][i]['utt_id']} [{card.mmss(u['utts'][i]['start'])}] "
               f"{u['text'].get(u['utts'][i]['utt_id'], '')}") for i in idx]
    events += [(t, f"[{card.mmss(t)}] [ghim {g}]") for t, g in u["pins"] if t0 - 1 <= t <= t1]
    lines += [line for _, line in sorted(events, key=lambda e: e[0])]
    lines.append("\nTrả lời bằng json.")
    return "\n".join(lines)


def chunks_of(u: dict, seconds: float = CHUNK_SECONDS) -> list[list[int]]:
    out, cur, start = [], [], None
    for i, x in enumerate(u["utts"]):
        if start is None:
            start = x["start"]
        if x["start"] - start >= seconds and cur:
            out.append(cur)
            cur, start = [], x["start"]
        cur.append(i)
    if cur:
        out.append(cur)
    return out


def shot_messages(shot, n: int, method: str = "v2") -> list[dict]:
    """Ví dụ mẫu từ nhãn người của một cửa sổ train: n câu đầu, đánh số món theo thứ tự xuất hiện."""
    if not shot:
        return []
    idx = list(range(min(n, len(shot["utts"]))))
    order, labels = {}, {}
    names = {p["product_id"]: p["name"] for p in shot["doc"]["products"]}
    for i in idx:
        g = shot["utts"][i].get("product_id")
        if g and g not in order:
            order[g] = len(order) + 1
        labels[shot["utts"][i]["utt_id"]] = order.get(g, 0) if g else 0
    user = chunk_message(shot, idx, {}, None, [])
    answer = {"new_products": [{"id": k, "name": names.get(g, "")} | ({"code": ""} if method in CODED else {})
                               for g, k in order.items()], "labels": labels}
    return [{"role": "user", "content": "Ví dụ (đã gán sẵn để xem cách làm):\n" + user},
            {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)}]


def parse_chunk(content: str, idx: list[int], u: dict, known: dict[int, str]):
    m = re.search(r"\{.*\}", content, re.S)
    try:
        d = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None
    if not isinstance(d, dict) or not isinstance(d.get("labels"), dict):
        return None
    new = {}
    for p in d.get("new_products") or []:
        if isinstance(p, dict) and str(p.get("id", "")).isdigit():
            name, code = str(p.get("name") or "").strip(), str(p.get("code") or "").strip()
            # v2c: mã giỏ đi theo tên, nên danh sách món mang sang khúc sau có mã
            new[int(p["id"])] = f"{name} (mã {code})" if code and code not in name else name
    labels = {}
    for i in idx:
        v = d["labels"].get(u["utts"][i]["utt_id"])
        try:
            v = int(v)
        except (TypeError, ValueError):
            v = None
        labels[i] = v
    for v in set(labels.values()):  # số lạ không khai báo thì coi là món mới không tên
        if v and v not in known and v not in new:
            new[v] = ""
    return labels, new


def labels_to_products(lab: list, names: dict) -> list[dict]:
    out, i = {}, 0
    while i < len(lab):
        k, j = lab[i], i
        while j + 1 < len(lab) and lab[j + 1] == k:
            j += 1
        if k:
            out.setdefault(k, {"name": names.get(k, ""), "segments": []})["segments"].append([i, j])
        i = j + 1
    return [out[k] for k in sorted(out)]


@dataclass
class SegState:
    """Mutable segmentation state carried across 300s chunks for one session."""
    known: dict[int, str] = field(default_factory=dict)
    last: int | None = None
    lab: list = field(default_factory=list)
    usage: collections.Counter = field(default_factory=collections.Counter)
    calls: list = field(default_factory=list)
    n_chunks: int = 0


def run_chunk(u: dict, idx: list[int], state: SegState, args, key: str, shot: list[dict],
              method: str = "v2c", call_fn=None) -> list[int | None]:
    """Segment one chunk of sentence indices `idx`, updating `state` in place.
    Returns the assigned product ids (or None) for the sentences in `idx`."""
    if not idx:
        return []
    caller = call_fn or providers.call
    need = max(idx) + 1
    if len(state.lab) < need:
        state.lab.extend([None] * (need - len(state.lab)))
    orig_idx = list(idx)
    if state.n_chunks and method in ("v2d", "v2e"):  # gối lại OVERLAP_S giây cuối khúc trước, gán lại phần đó
        t_new = u["utts"][idx[0]]["start"]
        back = [i for i in range(idx[0] - 1, -1, -1) if t_new - u["utts"][i]["start"] <= OVERLAP_S][::-1]
        idx = back + orig_idx
        state.last = state.lab[idx[0] - 1] if idx[0] else None
    sys_msg = {"role": "system", "content": system_for(method)}
    msg = chunk_message(u, idx, state.known, state.last, state.lab[:idx[0]] if state.n_chunks else [],
                        codes=method == "v2e")
    body = with_seed(providers.make_body(args, [sys_msg, *shot, {"role": "user", "content": msg}]),
                     getattr(args, "run", 0))
    fallback, t_call = False, time.time()
    try:
        data = caller(args, key, body)
    except RuntimeError as ex:
        if "finish_reason length" not in str(ex) or not providers.can_drop_thinking(args):
            raise
        data = caller(args, key, providers.no_thinking(args, body))
        fallback = True
    content = data["choices"][0]["message"].get("content", "")
    state.usage.update({k: data.get("usage", {}).get(k, 0) or 0 for k in ("prompt_tokens", "completion_tokens")})
    state.usage["fallback"] += fallback
    parsed = parse_chunk(content, idx, u, state.known)
    bad = parsed is None
    if bad:  # không đọc được: giữ món đang chạy cho cả khúc
        parsed = ({i: state.last for i in idx}, {})
    labels, new = parsed
    state.known.update(new)
    prev = state.last
    for i in idx:  # câu bị bỏ sót thì lấy món câu trước
        v = labels.get(i)
        if v is None:
            v = prev
        state.lab[i] = v if v else None
        prev = v
    state.last = prev
    state.n_chunks += 1
    state.calls.append({"chunk": [u["utts"][idx[0]]["utt_id"], u["utts"][idx[-1]]["utt_id"]], "content": content,
                        "seconds": round(time.time() - t_call, 1), "fallback": fallback, "parse_failed": bad,
                        "usage": data.get("usage", {})})
    return [state.lab[i] for i in orig_idx]


def run_unit_chunked(u: dict, args, key: str, shot: list[dict], call_fn=None) -> dict:
    began = time.time()
    state = SegState(lab=[None] * len(u["utts"]))
    for idx in chunks_of(u, args.chunk_seconds):
        run_chunk(u, idx, state, args, key, shot, method=args.method, call_fn=call_fn)
    return {"unit": u["unit"], "model": args.model, "prompt": prompt_for(args.method),
            "seconds": round(time.time() - began, 1),
            "usage": dict(state.usage), "calls": state.calls, "labels": state.lab,
            "names": {str(k): v for k, v in state.known.items()},
            "products": labels_to_products(state.lab, state.known)}


def cmd_run_v2(args) -> None:
    every = load_units("all")
    shot_unit = next((u for u in every if u["unit"] == args.shot), None) if args.shot else None
    if args.shot and not shot_unit:
        sys.exit(f"Không thấy cửa sổ ví dụ {args.shot}")
    if shot_unit and shot_unit["side"] != "train":
        sys.exit("Ví dụ mẫu phải lấy từ phía train")
    shot = shot_messages(shot_unit, args.shot_n, args.method)
    units = [u for u in pick(load_units(args.side), args) if u["unit"] != args.shot]
    folder = seg_dir(args.model, args.thinking, args.method, args.run)
    folder.mkdir(parents=True, exist_ok=True)
    system = system_for(args.method)
    tag = hashlib.sha256((system + json.dumps(shot, ensure_ascii=False) + str(args.chunk_seconds)
                          + (f"carry{CARRY}" if CARRY != 8 else "")
                          + args.thinking + (f"seed{args.run}" if args.run else "")).encode()).hexdigest()[:16]

    def fresh(u):
        path = folder / f"{u['unit']}.json"
        return path.exists() and json.loads(path.read_text(encoding="utf-8")).get("input_hash") == tag

    todo = [u for u in units if not fresh(u)]
    print(f"{len(units)} cửa sổ ({args.side}), gọi {len(todo)} theo khúc {args.chunk_seconds:g}s bằng {args.model}, "
          f"ví dụ {args.shot or 'không'} ({folder.relative_to(ROOT)})", flush=True)
    if not todo:
        return
    key = providers.api_key(args)
    began = time.time()

    def one(u):
        rec = run_unit_chunked(u, args, key, shot)
        rec["input_hash"] = tag
        (folder / f"{u['unit']}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n",
                                                   encoding="utf-8")
        return rec

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(one, u): u["unit"] for u in todo}
        for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            try:
                rec = fut.result()
                print(f"  [{i}/{len(todo)}] {futures[fut]}: {len(rec['products'])} món, {len(rec['calls'])} khúc, "
                      f"{rec['seconds']}s, token ra {rec['usage'].get('completion_tokens', 0):,}"
                      + (f", {rec['usage']['fallback']} khúc gọi lại không suy nghĩ" if rec["usage"].get("fallback")
                         else ""), flush=True)
            except Exception as ex:  # noqa: BLE001
                print(f"  [{i}/{len(todo)}] {futures[fut]} LỖI: {ex}", flush=True)
    print(f"Xong trong {(time.time() - began) / 60:.1f} phút")


# ---------------------------------------------------------------- lượt soát tách (21/11)
# Lỗi đắt nhất của v2/v2c là một món nuốt món khác (prettyskin_0922: combo 28 bị gộp vào combo B3), vì mỗi khúc chỉ
# hỏi "câu này là món nào" và đoạn dài cùng một món thì không ai soát lại. Lượt soát: đoạn liền nhau cùng một món dài
# hơn --split-seconds thì gọi thêm một lần, chỉ đưa đoạn đó (kèm ghim) và hỏi lại từng câu.

SPLIT_TAG = ""  # hậu tố "_split<giây>" của thư mục kết quả soát tách, đặt từ main()
SPLIT_NOTE = """\
Lượt trước gán cả đoạn dưới đây cho một món: {k} = {name}. Đoạn này dài bất thường ({dur}), nên có thể host đã chuyển \
sang món khác giữa chừng mà lượt trước bỏ sót: combo khác thành phần, món lẻ khác combo, host đọc mã giỏ khác, đổi ghim \
rồi nói về món mới. Gán lại từng câu của đoạn theo đúng luật ở trên. Câu vẫn thuộc món {k} thì ghi {k}; quay về món đã \
gặp thì ghi số món đó; món mới thì dùng số từ {nxt} trở lên và khai báo trong new_products; ngoài lề thì 0. Cả đoạn đúng \
là một món thì ghi {k} cho mọi câu, đừng tách cho có."""


def long_runs(lab: list, utts: list[dict], min_s: float) -> list[tuple[int, int]]:
    """Các đoạn liền nhau cùng một món (khác None) dài hơn min_s giây, theo chỉ số câu [a, b]."""
    out, i = [], 0
    while i < len(lab):
        j = i
        while j + 1 < len(lab) and lab[j + 1] == lab[i]:
            j += 1
        if lab[i] is not None and utts[j]["end"] - utts[i]["start"] > min_s:
            out.append((i, j))
        i = j + 1
    return out


def split_message(u: dict, a: int, b: int, k: int, known: dict[int, str]) -> str:
    brand = card.SHOP_BRAND.get(u["shop"])
    shop = f"Kênh chính hãng của {brand}." if brand else "Kênh bán nhiều hãng (chuỗi cửa hàng hoặc KOL)."
    t0, t1 = u["utts"][a]["start"], u["utts"][b]["end"]
    prods = "; ".join(f"{x} = {v}" for x, v in sorted(known.items())) or "chưa có"
    lines = [f"Kênh: {card.channel_of(u['stream_id'])}. {shop}", *([card.BOTH_NOTE] if card.TEXT == "both" else []),
             f"Món đã gặp: {prods}", SPLIT_NOTE.format(k=k, name=known.get(k, ""), dur=f"{(t1 - t0) / 60:.1f} phút",
                               nxt=max(known, default=0) + 1),
             f"Đoạn cần soát ({u['utts'][a]['utt_id']}–{u['utts'][b]['utt_id']}, {card.mmss(t0)}–{card.mmss(t1)}):"]
    events = [(u["utts"][i]["start"], f"{u['utts'][i]['utt_id']} [{card.mmss(u['utts'][i]['start'])}] "
               f"{u['text'].get(u['utts'][i]['utt_id'], '')}") for i in range(a, b + 1)]
    events += [(t, f"[{card.mmss(t)}] [ghim {g}]") for t, g in u["pins"] if t0 - 1 <= t <= t1]
    lines += [line for _, line in sorted(events, key=lambda e: e[0])]
    lines.append("\nTrả lời bằng json.")
    return "\n".join(lines)


def parse_split(content: str, a: int, b: int, u: dict, k: int) -> tuple[dict, dict] | None:
    """→ (nhãn mới theo chỉ số câu, món mới {số: tên}); câu model bỏ sót giữ món k, 0 = ngoài lề (None)."""
    m = re.search(r"\{.*\}", content, re.S)
    try:
        d = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None
    if not isinstance(d, dict) or not isinstance(d.get("labels"), dict):
        return None
    new = {}
    for p in d.get("new_products") or []:
        if isinstance(p, dict) and str(p.get("id", "")).isdigit():
            name, code = str(p.get("name") or "").strip(), str(p.get("code") or "").strip()
            new[int(p["id"])] = f"{name} (mã {code})" if code and code not in name else name
    labels = {}
    for i in range(a, b + 1):
        v = d["labels"].get(u["utts"][i]["utt_id"], k)
        try:
            v = int(v)
        except (TypeError, ValueError):
            v = k
        labels[i] = v or None
    return labels, new


def resplit_product(u: dict, state: SegState, k: int, args, key: str, split_seconds: float = 240,
                    call_fn=None) -> dict:
    """Re-check long contiguous runs (> split_seconds) of a single product `k` in `state`, updating `state` in place."""
    caller = call_fn or providers.call
    method = getattr(args, "method", "v2c")
    sys_msg = {"role": "system", "content": system_for(method)}
    before_known = set(state.known)
    split_calls, total_changed = [], 0
    runs = [(a, b) for a, b in long_runs(state.lab, u["utts"], split_seconds) if state.lab[a] == k]
    for a, b in runs:
        msg = split_message(u, a, b, k, state.known)
        t_call = time.time()
        data = caller(args, key, providers.make_body(args, [sys_msg, {"role": "user", "content": msg}]))
        content = data["choices"][0]["message"].get("content", "")
        state.usage.update({x: data.get("usage", {}).get(x, 0) or 0 for x in ("prompt_tokens", "completion_tokens")})
        parsed = parse_split(content, a, b, u, k)
        changed = 0
        if parsed:
            labels, new = parsed
            state.known.update({x: v for x, v in new.items() if x not in state.known})
            for i, v in labels.items():
                if v is not None and v not in state.known:
                    state.known[v] = ""
                changed += state.lab[i] != v
                state.lab[i] = v
        total_changed += changed
        call_rec = {"run": [u["utts"][a]["utt_id"], u["utts"][b]["utt_id"]], "product": k,
                    "seconds": round(time.time() - t_call, 1), "parse_failed": parsed is None,
                    "changed": changed, "content": content, "usage": data.get("usage", {})}
        split_calls.append(call_rec)
        state.calls.append(call_rec)
    return {"calls": split_calls, "changed": total_changed,
            "new_products": sorted(set(state.known) - before_known)}


def resplit_unit(u: dict, base: dict, args, key: str, call_fn=None) -> dict:
    caller = call_fn or providers.call
    lab = list(base["labels"])
    known = {int(x): v for x, v in base["names"].items()}
    sys_msg = {"role": "system", "content": system_for(args.method)}
    usage, began, calls = collections.Counter(), time.time(), []
    for a, b in long_runs(lab, u["utts"], args.split_seconds):
        k = lab[a]
        msg = split_message(u, a, b, k, known)
        t_call = time.time()
        data = caller(args, key, providers.make_body(args, [sys_msg, {"role": "user", "content": msg}]))
        content = data["choices"][0]["message"].get("content", "")
        usage.update({x: data.get("usage", {}).get(x, 0) or 0 for x in ("prompt_tokens", "completion_tokens")})
        parsed = parse_split(content, a, b, u, k)
        changed = 0
        if parsed:
            labels, new = parsed
            # số món mới trùng món đã gặp thì coi là món đã gặp (model dùng lại số), không đổi tên món cũ
            known.update({x: v for x, v in new.items() if x not in known})
            for i, v in labels.items():
                if v is not None and v not in known:
                    known[v] = ""
                changed += lab[i] != v
                lab[i] = v
        calls.append({"run": [u["utts"][a]["utt_id"], u["utts"][b]["utt_id"]], "product": k,
                      "seconds": round(time.time() - t_call, 1), "parse_failed": parsed is None,
                      "changed": changed, "content": content, "usage": data.get("usage", {})})
    return {"unit": u["unit"], "model": args.model, "prompt": base.get("prompt", "") + "+split",
            "base_hash": base.get("input_hash"), "seconds": round(time.time() - began, 1), "usage": dict(usage),
            "calls": calls, "labels": lab, "names": {str(x): v for x, v in known.items()},
            "products": labels_to_products(lab, known)}


def cmd_resplit(args) -> None:
    global SPLIT_TAG
    SPLIT_TAG = ""
    base_dir = seg_dir(args.model, args.thinking, args.method, args.run)
    SPLIT_TAG = f"_split{args.split_seconds:g}"
    folder = seg_dir(args.model, args.thinking, args.method, args.run)
    folder.mkdir(parents=True, exist_ok=True)
    system = system_for(args.method)
    units = [u for u in pick(load_units(args.side), args) if u["unit"] != args.shot]
    todo, missing = [], []
    for u in units:
        bp = base_dir / f"{u['unit']}.json"
        if not bp.exists():
            missing.append(u["unit"])
            continue
        base = json.loads(bp.read_text(encoding="utf-8"))
        tag = hashlib.sha256((system + SPLIT_NOTE + str(base.get("input_hash")) + f"{args.split_seconds:g}"
                              + args.thinking).encode()).hexdigest()[:16]
        out = folder / f"{u['unit']}.json"
        if out.exists() and json.loads(out.read_text(encoding="utf-8")).get("input_hash") == tag:
            continue
        todo.append((u, base, tag))
    print(f"{len(units)} cửa sổ ({args.side}), soát {len(todo)} (đoạn một món > {args.split_seconds:g}s) từ "
          f"{base_dir.relative_to(ROOT)} → {folder.name}" + (f"; thiếu kết quả gốc: {', '.join(missing)}" if missing
                                                             else ""), flush=True)
    if not todo:
        return
    key = providers.api_key(args)
    began = time.time()

    def one(item):
        u, base, tag = item
        rec = resplit_unit(u, base, args, key)
        rec["input_hash"] = tag
        (folder / f"{u['unit']}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n",
                                                   encoding="utf-8")
        return rec, len(base["products"])

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(one, it): it[0]["unit"] for it in todo}
        for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            try:
                rec, n0 = fut.result()
                print(f"  [{i}/{len(todo)}] {futures[fut]}: soát {len(rec['calls'])} đoạn, đổi "
                      f"{sum(c['changed'] for c in rec['calls'])} câu, món {n0} → {len(rec['products'])}, "
                      f"{rec['seconds']}s", flush=True)
            except Exception as ex:  # noqa: BLE001
                print(f"  [{i}/{len(todo)}] {futures[fut]} LỖI: {ex}", flush=True)
    print(f"Xong trong {(time.time() - began) / 60:.1f} phút")


def load_run(units: list[dict], args, run: int = 0) -> dict[str, list[dict]]:
    folder = seg_dir(args.model, args.thinking, args.method, run)
    out = {}
    for u in units:
        path = folder / f"{u['unit']}.json"
        if path.exists():
            rec = json.loads(path.read_text(encoding="utf-8"))
            if rec.get("products") is not None:
                out[u["unit"]] = rec["products"]
    return out


def vote_labels(labs: list[list], utts: list[dict] | None = None, min_s: float = 0) -> tuple[list, int]:
    """Biểu quyết từng câu qua nhiều lần chạy. Số món mỗi lần chạy khác nhau, nên chọn một lần chạy làm gốc (lần khớp
    nhiều nhất với các lần khác sau khi ghép món một-một theo số câu trùng, như `mapping`), đổi số món các lần khác
    sang số của lần gốc, rồi mỗi câu lấy món được nhiều lần chạy chọn nhất (None cũng là một phiếu; hoà thì theo lần
    gốc). Món của lần khác không ghép được món nào của lần gốc là phiếu riêng. Trả nhãn theo số món của lần gốc (món
    mới thắng thì lấy số tiếp theo) và chỉ số lần gốc. Có utts và min_s thì gộp đoạn ngắn sau cùng."""
    labs = [list(x) for x in labs]
    if len(labs) == 1:
        return labs[0], 0

    def onto(a: list, k: int) -> list:  # nhãn của lần k đổi sang số của a
        mp = mapping(a, labs[k])
        return [None if y is None else (mp[y] if y in mp else ("x", k, y)) for y in labs[k]]

    agree = [sum(sum(x == y for x, y in zip(a, onto(a, k))) for k in range(len(labs)) if k != r)
             for r, a in enumerate(labs)]
    ref = max(range(len(labs)), key=lambda r: (agree[r], -r))
    a = labs[ref]
    votes = [a] + [onto(a, k) for k in range(len(labs)) if k != ref]
    out, fresh = [], {}
    nxt = max([x for x in a if x is not None], default=-1) + 1
    for i in range(len(a)):
        c = collections.Counter(v[i] for v in votes)
        best = max(c.values())
        win = a[i] if c[a[i]] == best else next(x for x, n in c.items() if n == best)
        if isinstance(win, tuple):
            if win not in fresh:
                fresh[win], nxt = nxt, nxt + 1
            win = fresh[win]
        out.append(win)
    if utts is not None and min_s:
        out = merge_short(out, utts, min_s)
    return out, ref


def load_preds(units: list[dict], args) -> dict[str, list[dict]]:
    """Kết quả một lần chạy, hay (--vote N) biểu quyết các lần chạy 0..N-1 (lần nào thiếu cửa sổ đó thì bỏ)."""
    n = getattr(args, "vote", 1) or 1
    if n <= 1:
        return load_run(units, args)
    runs = [load_run(units, args, r) for r in range(n)]
    out = {}
    for u in units:
        got = [r[u["unit"]] for r in runs if u["unit"] in r]
        if not got:
            continue
        labs = [merge_short(assign(p, len(u["utts"])), u["utts"], args.min_run) for p in got]
        lab, ref = vote_labels(labs, u["utts"], args.min_run)
        names = {k + 1: p["name"] for k, p in enumerate(got[ref])}
        out[u["unit"]] = labels_to_products([None if x is None else x + 1 for x in lab], names)
    return out


def tag_of(args) -> str:
    n = getattr(args, "vote", 1) or 1
    fill = getattr(args, "fill", 0) or 0
    return (f"_vote{n}" if n > 1 else "") + (f"_fill{fill:g}" if fill else "")


# ---------------------------------------------------------------- chấm

def gold_labels(u: dict) -> list[str | None]:
    return [x.get("product_id") or None for x in u["utts"]]


def mapping(gold: list[str | None], pred: list[int | None]) -> dict[int, str]:
    """Ghép một-một món đoán với món nhãn theo số câu trùng, nhiều trước."""
    overlap = collections.Counter((p, g) for p, g in zip(pred, gold) if p is not None and g is not None)
    used_p, used_g, out = set(), set(), {}
    for (p, g), _ in overlap.most_common():
        if p not in used_p and g not in used_g:
            used_p.add(p)
            used_g.add(g)
            out[p] = g
    return out


def snap_to_pins(lab: list, utts: list[dict], pins: list, tol: float) -> list:
    """Biên món (câu đầu của một đoạn món) cách lần đổi ghim gần nhất không quá tol giây thì dời về câu đầu tiên bắt
    đầu từ lúc đổi ghim đó; chỉ dời khi các câu bị chuyển đều thuộc đúng hai món ở hai bên biên."""
    if tol <= 0 or not pins:
        return lab
    lab, times = list(lab), [t for t, _ in pins]
    starts = [i for i in range(1, len(lab)) if lab[i] != lab[i - 1] and lab[i] is not None]
    for i in starts:
        t = utts[i]["start"]
        near = [x for x in times if abs(x - t) <= tol]
        if not near:
            continue
        pin = min(near, key=lambda x: abs(x - t))
        j = next((k for k in range(len(utts)) if utts[k]["start"] >= pin - 1), None)
        if j is None or j == i or j == 0:
            continue
        new, old = lab[i], lab[i - 1]
        if j > i and all(lab[k] == new for k in range(i, j)):
            for k in range(i, j):
                lab[k] = old
        elif j < i and all(lab[k] == old for k in range(j, i)):
            for k in range(j, i):
                lab[k] = new
    return lab


VARIANT = ""  # hậu tố thư mục khi đổi --json / --temperature (providers.variant), đặt từ main()
FILL_S = 0.0  # --fill: đặt từ main(), dùng chung cho mọi chỗ gọi pred_labels


def fill_gaps(lab: list, utts: list[dict], max_s: float) -> list:
    """Khoảng câu để ngoài món (None) ngắn hơn max_s giây mà ngay sau là một món thì cho thuộc món đó: nhãn tính món
    từ câu đầu host nhắc tới, LLM hay bắt đầu muộn hơn (17/11: một nửa biên bị sót là loại này)."""
    if max_s <= 0:
        return lab
    lab, i = list(lab), 0
    while i < len(lab):
        if lab[i] is not None:
            i += 1
            continue
        j = i
        while j + 1 < len(lab) and lab[j + 1] is None:
            j += 1
        if j + 1 < len(lab) and utts[j]["end"] - utts[i]["start"] <= max_s:
            for k in range(i, j + 1):
                lab[k] = lab[j + 1]
        i = j + 1
    return lab


MERGE_CODES = False  # --merge-codes: đặt từ main()
_CODE = re.compile(r"\bmã\s*(?:số\s*)?([0-9]+[a-z]?)\b", re.I)


def product_code(name: str) -> str | None:
    """Mã giỏ trong tên món (v2c ghi "(mã 34)"; tên tự có "mã 34" cũng tính). Nhiều mã thì lấy mã cuối."""
    found = _CODE.findall(name or "")
    return found[-1].lower() if found else None


def merge_codes(products: list[dict]) -> list[dict]:
    """22/11 (hướng 1): món khác nhau mà cùng mã giỏ thì gộp làm một (giữ tên món gặp trước). Lỗi thấy ở locknlock_1103:
    Qwen tạo 3 món cùng "mã 34" ở 3 khúc. Rủi ro: host ghim lại làm đổi số vị trí, hai món khác nhau có thể trùng số."""
    out, first = [], {}
    for p in products:
        c = product_code(p.get("name", ""))
        if c and c in first:
            out[first[c]]["segments"] = sorted(out[first[c]]["segments"] + p["segments"])
            continue
        if c:
            first[c] = len(out)
        out.append({**p, "segments": list(p["segments"])})
    return out


def pred_labels(u: dict, products: list[dict], min_s: float = 0, snap: float = 0) -> list:
    if MERGE_CODES:
        products = merge_codes(products)
    lab = merge_short(assign(products, len(u["utts"])), u["utts"], min_s)
    lab = fill_gaps(lab, u["utts"], FILL_S)
    return snap_to_pins(lab, u["utts"], u.get("pins", []), snap)


def pred_starts(u: dict, products: list[dict], min_s: float = 0, snap: float = 0) -> list[float]:
    w0, w1 = u["doc"]["window"]
    lab = pred_labels(u, products, min_s, snap)
    starts, prev = [], None
    for x, k in zip(u["utts"], lab):
        if k is not None and k != prev and w0 + EDGE < x["start"] < w1 - EDGE:
            starts.append(x["start"])
        prev = k
    return starts


def f1s(pred: list[list[float]], gold: list[list[float]], tol: float) -> tuple[float, float, float]:
    m = sum(match_points(p, g, tol) for p, g in zip(pred, gold))
    np_, ng = sum(map(len, pred)), sum(map(len, gold))
    p, r = (m / np_ if np_ else 0), (m / ng if ng else 0)
    return p, r, (2 * p * r / (p + r) if p + r else 0)


def gold_starts(u: dict) -> list[float]:
    """Đầu mỗi đoạn món liền nhau theo câu (như pred_starts), bỏ biên sát mép cửa sổ."""
    w0, w1 = u["doc"]["window"]
    starts, prev = [], None
    for x, g in zip(u["utts"], gold_labels(u)):
        if g is not None and g != prev and w0 + EDGE < x["start"] < w1 - EDGE:
            starts.append(x["start"])
        prev = g
    return starts


def misses_report(units: list[dict], preds: dict, args, tol: float = 30) -> list[str]:
    """Biên bắt đầu món của nhãn không có biên đoán nào trong ±tol giây, chia 3 loại theo câu đầu món nhãn đó:
    gộp (món đoán ở câu đó là món đoán của câu ngay trước, tức LLM nối món trước sang món này), ngoài (LLM để câu đó
    ngoài món), khác (LLM có đổi món nhưng lệch hơn tol giây)."""
    kinds, out = collections.Counter(), []
    for u in units:
        w0, w1 = u["doc"]["window"]
        g, p = gold_labels(u), pred_labels(u, preds[u["unit"]], args.min_run, args.snap)
        ps = pred_starts(u, preds[u["unit"]], args.min_run, args.snap)
        pname = {k: x.get("name", "") for k, x in enumerate(preds[u["unit"]])}
        gname = {x["product_id"]: x.get("name", "") for x in u["doc"]["products"]}
        rows = []
        for i in range(1, len(g)):
            t = u["utts"][i]["start"]
            if g[i] is None or g[i] == g[i - 1] or not (w0 + EDGE < t < w1 - EDGE):
                continue
            if any(abs(t - x) <= tol for x in ps):
                continue
            kind = "ngoài" if p[i] is None else ("gộp" if p[i] == p[i - 1] else "khác")
            kinds[kind] += 1
            prev = next((g[j] for j in range(i - 1, -1, -1) if g[j] is not None), None)
            rows.append(f"    {card.mmss(t)} {u['utts'][i]['utt_id']} {g[i]} {gname.get(g[i], '')[:30]!r} "
                        f"(món trước {prev}) → {kind}"
                        + (f" vào {pname.get(p[i], '')[:30]!r}" if p[i] is not None else ""))
            n = getattr(args, "context", 0) or 0
            if n:  # lời host quanh biên bị sót: nhãn người → món đoán, kèm dòng đổi ghim
                a, b = max(0, i - n), min(len(g) - 1, i + 2 * n)
                ev = [(u["utts"][j]["start"], f"      {'>' if j == i else ' '} {u['utts'][j]['utt_id']} "
                       f"[{card.mmss(u['utts'][j]['start'])}] {g[j] or '-':>4} → {'-' if p[j] is None else p[j] + 1:>3}  "
                       f"{u['text'].get(u['utts'][j]['utt_id'], '')[:110]}") for j in range(a, b + 1)]
                t0, t1 = u["utts"][a]["start"], u["utts"][b]["end"]
                ev += [(t, f"        [{card.mmss(t)}] [ghim {gk}]") for t, gk in u["pins"] if t0 <= t <= t1]
                rows += [line for _, line in sorted(ev, key=lambda e: e[0])]
                used = {p[j] for j in range(a, b + 1) if p[j] is not None}
                rows += [f"        món đoán {k + 1} = {pname.get(k, '')}" for k in sorted(used)] + [""]
        if rows:
            n_miss = sum(1 for r in rows if r.startswith("    ") and not r.startswith("      ") and "→" in r
                         and "món trước" in r)
            out += [f"  {u['unit']}: sót {n_miss}", *rows]
    total = sum(kinds.values())
    return [f"Biên món nhãn bị sót (±{tol:g}s): {total}; " + ", ".join(f"{k} {n}" for k, n in kinds.most_common())
            + " (gộp = nối món trước sang; ngoài = để ngoài món; khác = có đổi món nhưng lệch)", *out]


def cmd_eval(args) -> None:
    units = load_units(args.side)
    preds = load_preds(units, args)
    units = [u for u in units if u["unit"] in preds and u["unit"] != args.skip]
    if not units:
        sys.exit("Chưa có kết quả: chạy `run` trước")
    gold = [gold_starts(u) for u in units]
    rng = random.Random(363)
    sessions = [{"doc": u["doc"], "text": u["text"]} for u in units]
    pins = [tien_ich.pin_changes(u["shop_events"], *u["doc"]["window"]) for u in units]
    codes = [tien_ich.code_changes(s) for s in sessions]
    rows = [("ngẫu nhiên, cùng số biên", [[rng.uniform(*u["doc"]["window"]) for _ in g] for u, g in zip(units, gold)]),
            ("đổi ghim giỏ", pins), ("host đọc mã món khác", codes),
            ("đọc mã + đổi ghim", [sorted(set(a) | set(b)) for a, b in zip(codes, pins)]),
            (f"LLM {args.method}" + (f", biểu quyết {args.vote}" if args.vote > 1 else "")
             + (f", gộp < {args.min_run:g}s" if args.min_run else "")
             + (f", bám ghim {args.snap:g}s" if args.snap else "") + (f", lấp {args.fill:g}s" if args.fill else ""),
             [pred_starts(u, preds[u["unit"]], args.min_run, args.snap) for u in units])]
    singles = []
    if args.vote > 1:  # từng lần chạy trên cùng các cửa sổ, để thấy biểu quyết hơn một lần bao nhiêu
        for r in range(args.vote):
            one = load_run(units, args, r)
            if all(u["unit"] in one for u in units):
                singles.append((r, one))
                rows.append((f"  lần chạy {r}", [pred_starts(u, one[u["unit"]], args.min_run, args.snap)
                                                 for u in units]))
    lines = [f"== Tách món, {SEG_VERSION}, phía {args.side}: {len(units)} cửa sổ, {sum(map(len, gold))} biên bắt đầu "
             f"đoạn món (theo câu, bỏ biên sát mép cửa sổ)", "",
             f"{'':<30}{'số biên':>8}{'±15s P/R/F1':>22}{'±30s P/R/F1':>22}"]
    for name, pred in rows:
        a, b = f1s(pred, gold, 15), f1s(pred, gold, 30)
        lines.append(f"{name:<30}{sum(map(len, pred)):>8}{'':>4}{a[0]:.2f}/{a[1]:.2f}/{a[2]:.2f}{'':>8}"
                     f"{b[0]:.2f}/{b[1]:.2f}/{b[2]:.2f}")
    def sent_match(pr: dict) -> float:
        ok = either = 0
        for u in units:
            g, p = gold_labels(u), pred_labels(u, pr[u["unit"]], args.min_run, args.snap)
            mp = mapping(g, p)
            either += sum(x is not None or y is not None for x, y in zip(g, p))
            ok += sum(x is not None and y is not None and mp.get(y) == x for x, y in zip(g, p))
        return ok / either if either else 0

    c = collections.Counter()
    for u in units:
        g, p = gold_labels(u), pred_labels(u, preds[u["unit"]], args.min_run, args.snap)
        mp = mapping(g, p)
        c["sent"] += len(g)
        c["either"] += sum(x is not None or y is not None for x, y in zip(g, p))
        c["ok"] += sum(x is not None and y is not None and mp.get(y) == x for x, y in zip(g, p))
        c["both_none"] += sum(x is None and y is None for x, y in zip(g, p))
        c["gold_prod"] += len({x for x in g if x})
        c["pred_prod"] += len({x for x in p if x is not None})
        c["matched"] += len(mp)
    lines += ["", f"Khớp từng câu (ghép một-một món đoán với món nhãn theo số câu trùng): {c['ok']}/{c['either']} câu "
              f"có món ở ít nhất một bên ({c['ok'] / c['either']:.0%}); cả hai cùng để ngoài {c['both_none']} câu; "
              f"tổng {c['sent']} câu",
              f"Số món: nhãn {c['gold_prod']}, đoán {c['pred_prod']}, ghép được {c['matched']}"]
    if singles:
        lines.append("Khớp từng câu từng lần chạy: " + ", ".join(f"lần {r} {sent_match(one):.0%}" for r, one in singles))
    if args.misses:
        lines += ["", *misses_report(units, preds, args)]
    text = "\n".join(lines)
    print(text)
    (seg_dir(args.model, args.thinking, args.method) / f"eval_{args.side}{tag_of(args)}.txt").write_text(
        text + "\n", encoding="utf-8")


# ---------------------------------------------------------------- thẻ món trên đoạn đoán

def cards_plan(units: list[dict], preds: dict, min_run: float = 0, snap: float = 0):
    """Món đoán (đầu vào điền thẻ) của từng cửa sổ, món nhãn, và ghép món nhãn → món đoán (một-một theo số câu)."""
    jobs, gold_items, pred_for_gold = [], [], {}
    for u in units:
        products = preds[u["unit"]]
        g, p = gold_labels(u), pred_labels(u, products, min_run, snap)
        mp = mapping(g, p)
        gold_by_id = {x["product_id"]: x for x in u["doc"]["products"]}
        for pid, gp in gold_by_id.items():
            gold_items.append({"key": f"{u['unit']}__{pid}", "side": u["side"], "shop": u["shop"], "gold": gp})
        for k, prod in enumerate(products):
            if k not in p:  # bị gộp hết vào món khác
                continue
            lines = [f"[{card.mmss(u['utts'][i]['start'])}] {u['text'].get(u['utts'][i]['utt_id'], '')}"
                     for i, lab in enumerate(p) if lab == k]
            item = {"key": f"{u['unit']}__m{k + 1:02d}", "stream_id": u["stream_id"], "unit": u["unit"],
                    "side": u["side"], "shop": u["shop"], "lines": lines}
            jobs.append(item)
            if k in mp:
                pred_for_gold[f"{u['unit']}__{mp[k]}"] = item["key"]
    return jobs, gold_items, pred_for_gold


def cards_score(folder: Path, gold_items: list[dict], pred_for_gold: dict):
    """Chấm thẻ đã lưu ở folder; món nhãn không ghép được món đoán nào (hay chưa có thẻ) thì tính thẻ rỗng."""
    empty = {"name": "", "brand": "", "category": "", "list_price": None, "sale_price": None, "claims": []}
    cards = {}
    for gi in gold_items:
        pk = pred_for_gold.get(gi["key"])
        path = folder / f"{pk}.json" if pk else None
        cards[gi["key"]] = json.loads(path.read_text(encoding="utf-8"))["card"] if path and path.exists() else empty
    c, rows = card.score(gold_items, cards)
    return c, rows, sum(gi["key"] not in pred_for_gold for gi in gold_items)


def load_dir(units: list[dict], d: Path) -> dict[str, list[dict]]:
    """Kết quả tách món đã lưu ở thư mục d (bất kỳ model, bản, cách gọi)."""
    out = {}
    for u in units:
        f = d / f"{u['unit']}.json"
        if f.exists():
            rec = json.loads(f.read_text(encoding="utf-8"))
            if rec.get("products") is not None:
                out[u["unit"]] = rec["products"]
    return out


def cmd_cards(args) -> None:
    units = load_units(args.side)
    if args.seg_from:
        # 18/11: tách món của model khác (vd Qwen v2 khúc 300s), điền thẻ bằng --provider (vd DeepSeek)
        seg_folder = card.OUT / args.seg_from
        if not seg_folder.is_dir():
            sys.exit(f"Không thấy {seg_folder.relative_to(ROOT)}")
        preds = load_dir(units, seg_folder)
    else:
        preds = load_preds(units, args)
        seg_folder = seg_dir(args.model, args.thinking, args.method)
    units = [u for u in units if u["unit"] in preds and u["unit"] != args.skip]
    folder = seg_folder / (
        f"cards_{card.PROMPT_VERSION}" + (f"_min{args.min_run:g}" if args.min_run else "")
        + (f"_snap{args.snap:g}" if args.snap else "") + tag_of(args)
        + (f"_card-think-{args.card_thinking}" if args.card_thinking else "")
        + (f"_card-{re.sub(r'[^a-zA-Z0-9.-]+', '-', args.model)}" if args.seg_from else ""))
    folder.mkdir(parents=True, exist_ok=True)
    # suy nghĩ của khâu điền thẻ: mặc định như --thinking (cách chạy 15/11); --card-thinking tách riêng, vd tách món
    # tắt suy nghĩ (cả cửa sổ không vừa 32k nếu bật) nhưng điền thẻ bật như card.py
    card_args = argparse.Namespace(**{**vars(args), "thinking": args.card_thinking or args.thinking})
    jobs, gold_items, pred_for_gold = cards_plan(units, preds, args.min_run, args.snap)
    todo = []
    for it in jobs:
        body = card.body_for(it, card_args)
        same = {k: v for k, v in body.items() if k != "max_tokens"}
        digest = hashlib.sha256(json.dumps(same, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
        path = folder / f"{it['key']}.json"
        if not (path.exists() and json.loads(path.read_text(encoding="utf-8")).get("input_hash") == digest):
            todo.append((it, body, digest, path))
    print(f"{len(jobs)} món đoán ở {len(units)} cửa sổ, gọi {len(todo)} ({folder.relative_to(ROOT)})", flush=True)
    if todo:
        key = providers.api_key(args)

        def one(job):
            it, body, digest, path = job
            data = providers.call(args, key, body)
            content = data["choices"][0]["message"].get("content", "")
            rec = {"key": it["key"], "input_hash": digest, "usage": data.get("usage", {}), "content": content,
                   "card": card.parse_card(content)}
            path.write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for fut in concurrent.futures.as_completed([pool.submit(one, j) for j in todo]):
                try:
                    fut.result()
                except Exception as ex:  # noqa: BLE001
                    print("  LỖI:", ex, flush=True)
    c, rows, missed = cards_score(folder, gold_items, pred_for_gold)
    n = c["n"]
    lines = [f"== Thẻ món trên đoạn LLM tự tách ({args.seg_from or SEG_VERSION} + card {card.PROMPT_VERSION} "
             f"bằng {args.model}), phía {args.side}: "
             f"{n} món nhãn, {missed} món không ghép được món đoán nào (tính sai hết), {len(jobs) - (n - missed)} "
             "món đoán thừa (không tính)",
             f"tên        F1 từ trung bình {c['name_f1_mean']:.2f}; F1 ≥ 0,5: {card.ratio(c['name_ok'], n)}",
             f"brand      đúng {card.ratio(c['brand_ok'], n)}",
             f"ngành      đúng {card.ratio(c['cat_ok'], n)}",
             f"giá bán    đúng {card.ratio(c['sale_price_ok'], n)}; nhãn có giá {c['sale_price_gold']} món, đoán đúng "
             f"{card.ratio(c['sale_price_hit'], c['sale_price_gold'])}; nhãn trống mà đoán ra giá "
             f"{card.ratio(c['sale_price_invented'], n - c['sale_price_gold'])}",
             f"claims     {card.prf(c['claim_tp'], c['claim_pred'], c['claim_gold'])}"]
    text = "\n".join(lines)
    print(text)
    (folder / f"eval_{args.side}.txt").write_text(text + "\n", encoding="utf-8")
    with (folder / f"eval_{args.side}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    global FILL_S, VARIANT, V2_TAG, CARRY, SPLIT_TAG, MERGE_CODES
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "eval", "cards", "resplit"):
        p = sub.add_parser(name)
        p.add_argument("--side", default="test", choices=["train", "test", "all"])
        providers.add_args(p, call=name in ("run", "cards", "resplit"),
                           max_tokens=32768 if name in ("run", "resplit") else 16384)
        if name != "run":
            p.add_argument("--split-seconds", type=float, default=180 if name == "resplit" else 0,
                           help="v2/v2c: lượt soát tách đoạn một món dài hơn chừng này giây (resplit chạy; "
                                "eval/cards đọc thư mục _split<giây>), 0 = không")
        p.add_argument("--method", default="v1", choices=["v1", "v1b", "v2", "v2c", "v2d", "v2e"],
                       help="v1: cả cửa sổ một lượt, trả đoạn; v1b: như v1, prompt sửa lỗi gộp món và bắt đầu muộn; v2: theo khúc, gán từng câu, có ví dụ mẫu; v2c: như v2, thêm mã giỏ và luật combo, tên riêng, quà tặng")
        if name in ("eval", "cards"):
            p.add_argument("--fill", type=float, default=0,
                           help="khoảng để ngoài món ngắn hơn chừng này giây ngay trước một món thì cho vào món đó")
            p.add_argument("--misses", action="store_true", help="eval: liệt kê biên món nhãn bị sót và loại lỗi")
            p.add_argument("--context", type=int, default=0,
                           help="eval --misses: in lời host quanh mỗi biên bị sót (chừng này câu trước, gấp đôi sau)")
            p.add_argument("--vote", type=int, default=1,
                           help="biểu quyết từng câu qua các lần chạy 0..N-1 (chạy bằng run --runs N)")
            p.add_argument("--merge-codes", action="store_true",
                           help="gộp các món đoán cùng mã giỏ thành một món trước khi chấm (hướng 1, 22/11)")
            p.add_argument("--snap", type=float, default=0,
                           help="kéo biên món về lúc đổi ghim gần nhất trong chừng này giây, 0 = không")
            p.add_argument("--skip", default="tt_concungofficial_20261027_0805",
                           help="bỏ cửa sổ này khỏi phần chấm (cửa sổ làm ví dụ mẫu của v2)")
            p.add_argument("--min-run", type=float, default=0,
                           help="gộp đoạn món ngắn hơn chừng này giây vào món đang chạy (luật 30 giây), 0 = không")
        if name == "cards":
            p.add_argument("--seg-from", default="",
                           help="thư mục tách món trong data/llm của model khác, vd qwen3.8-27b/seg_v2_think-disabled_json-on_t0_c300")
            p.add_argument("--card-thinking", default="", choices=["", "default", "enabled", "disabled"],
                           help="suy nghĩ khi điền thẻ, mặc định như --thinking")
        # tham số của v2: run dùng để gọi, eval/cards dùng để tìm đúng thư mục kết quả (hậu tố v2_tag)
        p.add_argument("--chunk-seconds", type=float, default=CHUNK_SECONDS, help="v2: độ dài một khúc")
        p.add_argument("--shot", default=SHOT, help="v2: cửa sổ train làm ví dụ mẫu (bỏ khỏi phần chấm); '' = không dùng")
        p.add_argument("--shot-n", type=int, default=SHOT_N, help="v2: số câu đầu của cửa sổ ví dụ")
        p.add_argument("--carry", type=int, default=CARRY, help="v2: số câu cuối khúc trước đưa kèm")
        if name == "resplit":
            p.add_argument("--sample", type=int, default=0)
            p.add_argument("--seed", type=int, default=363)
            p.add_argument("--sessions", default="")
            p.set_defaults(run=0)
        if name == "run":
            p.add_argument("--runs", type=int, default=1,
                           help="chạy N lần (lần r > 0 gửi seed r, lưu ở thư mục _r<r>) để biểu quyết bằng --vote N")
            p.add_argument("--sample", type=int, default=0)
            p.add_argument("--seed", type=int, default=363)
            p.add_argument("--sessions", default="")
    for p in sub.choices.values():
        card.add_text_arg(p)
    args = ap.parse_args()
    card.TEXT = args.text
    providers.resolve(args)
    FILL_S = getattr(args, "fill", 0) or 0
    MERGE_CODES = getattr(args, "merge_codes", False)
    VARIANT = providers.variant(args)
    V2_TAG = v2_tag(args)
    CARRY = args.carry
    split = getattr(args, "split_seconds", 0) or 0
    SPLIT_TAG = f"_split{split:g}" if split and args.cmd != "resplit" else ""
    if args.cmd == "resplit":
        if args.method not in CHUNKED:
            sys.exit("resplit chỉ dùng cho --method v2 hay v2c")
        return cmd_resplit(args)
    if args.cmd == "run":
        for r in range(args.runs):
            args.run = r
            if args.runs > 1:
                print(f"--- lần chạy {r}", flush=True)
            cmd_run(args)
        return
    {"eval": cmd_eval, "cards": cmd_cards}[args.cmd](args)


if __name__ == "__main__":
    main()
