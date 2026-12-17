"""Hàm nhỏ dùng chung giữa tách món, chọn clip, model pha và chuỗi offline.

Chỉ thư viện chuẩn, không đọc file cấu hình nào, nên job Spark, ASR live và script offline đều import được.

- Giờ: `hms`, `parse_time`.
- Chấm: `tiou` (độ chồng hai đoạn), `match_points` (ghép biên trong sai số), `EDGE`.
- Tín hiệu đổi món: `pin_changes` (đổi ghim giỏ trong một cửa sổ), `pin_changes_g` (đổi ghim của cả phiên, đánh số
  G theo thứ tự món được ghim lần đầu), `code_changes` (host đọc mã giỏ khác mã trước).
- `features`: đặc trưng chữ của Naive Bayes (mốc so sánh cho PhoBERT).
- `SHOP_BRAND`: kênh của chính một hãng, để thẻ món điền brand.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

EDGE = 5  # giây; biên sát mép cửa sổ gán là do cắt cửa sổ, không tính

# Kênh của chính một hãng (thông tin của shop, không phải đoán): thẻ món ghi "kênh chính hãng X" để LLM điền brand.
SHOP_BRAND = {"cocoon": "Cocoon", "coolmate": "Coolmate", "lemonade": "Lemonade", "locknlock": "LocknLock",
              "philips": "Philips", "prettyskin": "Pretty Skin", "sony": "Sony", "sunhouse": "Sunhouse",
              "vinamilk": "Vinamilk", "yody": "YODY", "anker": "Anker", "ugreen": "Ugreen", "canifa": "Canifa"}

NUMBER = (r"(?:\d+|(?:không|một|mốt|hai|ba|bốn|tư|năm|lăm|sáu|bảy|tám|chín|mười|mươi|linh|lẻ)"
          r"(?:\s+(?:một|mốt|hai|ba|bốn|tư|năm|lăm|sáu|bảy|tám|chín|mười|mươi|linh|lẻ))*)")
CODE = re.compile(rf"(?:mã|link|giỏ|sản phẩm|vị trí)\s+(?:số\s+)?({NUMBER})\b")


def hms(t: float) -> str:
    s = int(t)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"


def parse_time(text: str) -> float:
    """'1:05:00', '65:00' hoặc '3900' → giây."""
    seconds = 0.0
    for part in text.split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def tiou(h1: list | None, h2: list | None) -> float | None:
    if not h1 or not h2:
        return None
    inter = max(0.0, min(h1[1], h2[1]) - max(h1[0], h2[0]))
    union = max(h1[1], h2[1]) - min(h1[0], h2[0])
    return inter / union if union else None


def match_points(a: list[float], b: list[float], tol: float) -> int:
    pairs = sorted((abs(x - y), i, j) for i, x in enumerate(a) for j, y in enumerate(b) if abs(x - y) <= tol)
    used_a, used_b = set(), set()
    for _, i, j in pairs:
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
    return len(used_a)


def utts_of(doc: dict) -> list[dict]:
    return sorted(doc["utterances"], key=lambda u: u["start"])


def pin_changes(events: list[dict], w0: float, w1: float) -> list[float]:
    changes, last = [], None
    for e in events:
        pid = e.get("pop_product_id")
        if pid and pid != last:
            if last is not None and w0 <= e["t"] <= w1:
                changes.append(e["t"])
            last = pid
    return changes


def pin_changes_g(session_dir: Path) -> list[tuple[float, str]]:
    """Các lúc món đang ghim đổi sang món khác: [(t, 'G4'), ...]. Số G đánh theo thứ tự món được ghim lần đầu."""
    path = session_dir / "shop_events.jsonl"
    if not path.exists():
        return []
    order, out, prev = {}, [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        pid = e.get("pop_product_id")
        if not pid:
            continue
        order.setdefault(pid, f"G{len(order) + 1}")
        if pid != prev:
            out.append((e["t"], order[pid]))
        prev = pid
    return out


def code_changes(session: dict) -> list[float]:
    """Host đọc mã món ("mã số một", "mã hai mươi chín", "link số 5"): biên là lúc mã vừa đọc khác mã trước đó."""
    changes, last = [], None
    for u in utts_of(session["doc"]):
        for code in CODE.findall(session["text"].get(u["utt_id"], "").lower()):
            if code != last:
                if last is not None:
                    changes.append(u["start"])
                last = code
    return sorted(set(changes))


def features(text: str, prev: str = "", nxt: str = "") -> list[str]:
    words = re.findall(r"\w+", text.lower())
    out = words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
    if prev or nxt:
        out += [f"p:{w}" for w in re.findall(r"\w+", prev.lower())] + [f"n:{w}" for w in re.findall(r"\w+", nxt.lower())]
    return out
