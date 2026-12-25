"""Khách hỏi gì trong buổi live, host đã trả lời chưa (26/12). Dùng cho báo cáo sau buổi (stream/report_html.py).

LLM đọc comment của từng khúc 5 phút cùng lời host từ lúc đó tới 4 phút sau, trả về các comment cần host trả lời và số của
câu host đã trả lời. Code giữ lại câu trả lời chỉ khi câu đó có thật và nói sau comment.

    ds = hoi_dap.read(comments, lines, args, key)   # comments: [(t, chữ, mã người)], lines: [(start, end, chữ)]
    nhom = hoi_dap.group(ds, args, key)             # câu trùng ý gom lại, code đếm số khách và số câu chưa trả lời
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor

import providers

THINKING = "low"  # mức suy nghĩ; "default" sót nhiều hơn một chút, đắt gấp bốn
BLOCK_S = 300.0   # comment của 5 phút mỗi lượt gọi
BLOCK_N = 60      # phòng đông thì cắt nhỏ hơn: nhiều comment quá một lượt gọi lâu và dễ sót
BEFORE_S = 5.0    # câu host đang nói dở lúc comment tới
AFTER_S = 240.0   # host thường đọc comment trễ, nên xem tới 4 phút sau
HEARD_S, HEARD_N = 120.0, 3  # nghe được dưới 3 câu host trong 2 phút sau comment thì không kết luận là chưa trả lời
KINDS = {"tu_van": "Xin tư vấn", "san_pham": "Hỏi về sản phẩm", "gia": "Giá, ưu đãi, quà", "giao_hang": "Đơn hàng, giao hàng",
         "len_ma": "Xin lên mã, xem món", "khac": "Khác"}

SYSTEM = """Bạn đọc lại một đoạn livestream bán hàng tiếng Việt để tìm câu khách hỏi mà host chưa trả lời.
Lời host do máy chép nên hay sai chữ, thiếu dấu câu, nghe nhầm tên món và con số; hãy đoán theo âm đọc.
Comment viết tắt, thiếu dấu ("srm" = sữa rửa mặt, "ko", "hg", "k" = không, "bn" = bao nhiêu, "sd" = sử dụng).

Việc 1. Tìm các comment CẦN host trả lời: hỏi thông tin; nêu tình trạng để xin tư vấn ("da dầu mụn ạ", "1m65 55kg"); xin lên mã, \
xem món. Một người nhắn tiếp để làm rõ câu trước thì gộp vào câu trước, chỉ ghi comment đầu.
KHÔNG tính: chào, cảm ơn, khen, thả tim, chốt đơn, báo đã mua, nói với người xem khác, tin của chính shop, chữ không rõ ý.
KHÔNG tính câu đùa: trêu hay tán tỉnh host, người mẫu ("em áo đỏ bao nhiêu"), mỉa giá, hỏi chuyện ngoài món hàng ("mấy giờ rồi"); con số gõ theo lời host.

Việc 2. Với mỗi comment đó, tìm câu host TRẢ LỜI nó, chỉ xét câu nói sau comment.
- Có trả lời: lời host cho điều khách hỏi, kể cả "không có", "hết rồi", "tuỳ da", hay chỉ mã / món nên dùng cho đúng tình trạng khách nêu. \
Host không cần gọi tên khách; nói chung cho cả phòng mà trúng điều khách hỏi vẫn là có trả lời. \
Host hỏi lại khách để làm rõ ("size mấy chị", "hiệu gì mẹ") cũng tính là có trả lời.
- Chưa trả lời: host không nhắc tới; chỉ chào tên hay đọc lại câu hỏi rồi thôi; nói về món hay tình trạng khác.
Đừng đoán giùm host: không chỉ ra được câu nào thì ghi null.

Trả về đúng một json, chỉ gồm comment cần trả lời, theo thứ tự:
{"kq": [{"c": số comment, "y": "điều khách hỏi, viết lại rõ, dưới 15 từ", "loai": "tu_van | san_pham | gia | giao_hang | len_ma | khac", \
"h": số câu host trả lời hoặc null}]}
Không có comment nào cần trả lời thì {"kq": []}."""


GROUP_N = 200  # số câu hỏi mỗi lượt gom
GROUP_SYSTEM = """Dưới đây là các câu khách hỏi trong một buổi livestream bán hàng, mỗi dòng một câu, có số.
Gom các câu hỏi CÙNG MỘT Ý vào một nhóm, để chủ shop biết khách hay hỏi gì.
- Cùng ý là một câu trả lời của host dùng được cho cả nhóm: "nam mặc được không", "con trai mặc có cấn không" là một nhóm.
- Hỏi về hai món, hai mã khác nhau thì khác nhóm, trừ khi cùng là xin lên mã, xem mã ("Xin xem mã, lên mã") hoặc xin tư vấn size theo chiều cao cân nặng ("Xin tư vấn size").
- Tên nhóm viết như câu khách hỏi, dưới 10 từ, không nêu tên khách.
- Không lập nhóm "khác": câu nào không giống câu nào thì để một nhóm riêng.
- Có danh sách "nhóm đã có" thì dùng lại đúng tên đó khi trùng ý.
Mỗi câu nằm trong đúng một nhóm. Trả về đúng một json: {"nhom": [{"ten": "...", "c": [số, ...]}]}"""


def mmss(t: float) -> str:
    return f"{int(t) // 60:02d}:{int(t) % 60:02d}"


def blocks(comments: list[tuple], lines: list[tuple]) -> list[dict]:
    """Mỗi khúc 5 phút (nhiều nhất 60 comment): {"c": [(số, t, chữ, người)], "h": [(số, start, end, chữ)]}, số là vị trí trong buổi."""
    out: list[dict] = []
    part = None
    for i, (t, text, who) in enumerate(comments):
        if not str(text).strip():
            continue
        if part != int(t // BLOCK_S) or len(out[-1]["c"]) >= BLOCK_N:
            part = int(t // BLOCK_S)
            out.append({"c": [], "h": []})
        out[-1]["c"].append((i, float(t), " ".join(str(text).split())[:300], who))
    for b in out:
        a, z = b["c"][0][1] - BEFORE_S, b["c"][-1][1] + AFTER_S
        b["h"] = [(i, s, e, x) for i, (s, e, x) in enumerate(lines) if e > a and s < z and (x or "").strip()]
    return out


def user_message(b: dict) -> str:
    """Comment và lời host xếp chung theo giờ, đọc như đang xem live."""
    who: dict = {}
    rows = [(t, 0, f"[{mmss(t)}] C{i} (khách {who.setdefault(w, len(who) + 1)}): {x}") for i, t, x, w in b["c"]]
    rows += [(s, 1, f"[{mmss(s)}] H{i} host: {x}") for i, s, _, x in b["h"]]
    return "\n".join(r[2] for r in sorted(rows, key=lambda r: r[:2]))


def rows(text: str) -> list[dict]:
    """Từng dòng của "kq". Đọc riêng từng dòng vì LLM hay chép nguyên dấu " của comment vào "y", hỏng cả json."""
    if '"kq"' not in (text or ""):
        raise ValueError("no kq in the answer")
    out = []
    for m in re.finditer(r"\{[^{}]*\}", text[text.index('"kq"'):]):
        try:
            out.append(json.loads(m[0]))
        except json.JSONDecodeError:
            get = lambda pat: (re.search(pat, m[0], re.S) or [None, None])[1]
            out.append({"c": get(r'"c"\s*:\s*"?C?(\d+)'), "h": get(r'"h"\s*:\s*"?H?(\d+)'), "loai": get(r'"loai"\s*:\s*"(\w+)"'),
                        "y": (get(r'"y"\s*:\s*"(.*?)"\s*,\s*"(?:loai|h)"') or "").replace('"', "")})
    return out


def parse(text: str, b: dict) -> list[dict]:
    """[{c, t, text, ask, kind, host, host_t, host_text}]; host None = chưa trả lời. Không có kq -> ValueError."""
    cs, hs, out = {c[0]: c for c in b["c"]}, {h[0]: h for h in b["h"]}, {}
    num = lambda v: int(re.sub(r"\D", "", str(v)) or -1) if v is not None else -1  # "C12", 12 -> 12
    for r in rows(text):
        c, h = cs.get(num(r.get("c"))), hs.get(num(r.get("h")))
        if c is None:
            continue
        if h is not None and h[2] < c[1]:  # câu nói xong trước khi khách hỏi
            h = None
        if h is None and sum(c[1] < x[2] and x[1] < c[1] + HEARD_S for x in b["h"]) < HEARD_N:
            continue
        out[c[0]] = {"c": c[0], "t": c[1], "text": c[2], "user": c[3], "ask": str(r.get("y") or "").strip()[:120] or c[2],
                     "kind": r.get("loai") if r.get("loai") in KINDS else "khac",
                     "host": h[0] if h else None, "host_t": h[1] if h else None, "host_text": h[3] if h else ""}
    return [out[k] for k in sorted(out)]


def ask(messages: list[dict], args, key, call, parse_fn):
    """Gọi LLM rồi đọc câu trả lời; đọc không được thì hỏi lại một lần."""
    body = providers.make_body(args, messages)
    for last in (False, True):
        try:
            return parse_fn(call(args, key, body)["choices"][0]["message"]["content"])
        except (ValueError, KeyError, IndexError, TypeError):
            if last:
                raise


def read(comments: list[tuple], lines: list[tuple], args, key: str | None, workers: int = 4, call=None) -> list[dict]:
    """Cả buổi. Khúc nào không có lời host nào (mất tiếng) thì bỏ, vì không thể nói là host chưa trả lời."""
    bs = [b for b in blocks(comments, lines) if b["h"]]

    def one(b: dict) -> list[dict]:
        return ask([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(b)}],
                   args, key, call or providers.call, lambda text: parse(text, b))

    with ThreadPoolExecutor(max(1, workers)) as ex:
        return [x for r in ex.map(one, bs) for x in r]


def group_message(ds: list[dict], names: list[str]) -> str:
    head = "Nhóm đã có:\n" + "\n".join(f"- {n}" for n in names) + "\n\n" if names else ""
    return head + "Câu hỏi:\n" + "\n".join(f"{r['c']}: {r['ask']}" for r in ds)


def parse_groups(text: str, ds: list[dict]) -> dict[str, list[int]]:
    """{tên nhóm: [số comment]}. Câu bị lặp ở hai nhóm thì tính cho nhóm đầu, câu LLM bỏ quên thì đứng riêng."""
    left, out = {r["c"]: r for r in ds}, {}
    found = re.findall(r'"ten"\s*:\s*"(.*?)"\s*,\s*"c"\s*:\s*\[([^\]]*)\]', text or "", re.S)
    if ds and not found:
        raise ValueError("no groups in the answer")
    for name, nums in found:
        mine = [int(n) for n in re.findall(r"\d+", nums) if left.pop(int(n), None)]
        if mine:
            out.setdefault(" ".join(name.split())[:100], []).extend(mine)
    for c, r in left.items():
        out.setdefault(r["ask"], []).append(c)
    return out


def group(ds: list[dict], args, key: str | None, call=None) -> list[dict]:
    """[{name, n, users, missed, rows}] nhiều câu bị bỏ sót nhất trước. Buổi dài thì gom từng 200 câu, giữ tên nhóm đã có."""
    all_: dict[str, list[int]] = {}
    for i in range(0, len(ds), GROUP_N):
        part = ds[i:i + GROUP_N]
        got = ask([{"role": "system", "content": GROUP_SYSTEM}, {"role": "user", "content": group_message(part, list(all_))}],
                  args, key, call or providers.call, lambda text: parse_groups(text, part))
        for name, cs in got.items():
            all_.setdefault(name, []).extend(cs)
    return count(all_, ds)


def count(groups: dict[str, list[int]], ds: list[dict]) -> list[dict]:
    by, out = {r["c"]: r for r in ds}, []
    for name, cs in groups.items():
        rs = sorted((by[c] for c in cs), key=lambda r: r["t"])
        out.append({"name": name, "n": len(rs), "users": len({r.get("user") or r["c"] for r in rs}),
                    "missed": sum(r["host"] is None for r in rs), "rows": rs})
    return sorted(out, key=lambda g: (-g["missed"], -g["n"], g["rows"][0]["t"]))
