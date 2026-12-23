"""v2 speech check (22/12): warns when the host says something TikTok Shop or the advertising law does not allow, and
suggests a safer way to say it.

Two readers. Not legal advice.
  - `banned_words.json`: our phrases; each group names the rule it comes from. Free and immediate, but it only knows the
    ways of speaking we wrote down.
  - an LLM (LIVECLIP_SPEECH_LLM=1, off by default) reads what the host said every READ_S seconds, through `llm_gate`
    (job `speech`). Its quote must be in the transcript, else it is dropped.
A finding of one reader is `nghi_ngo` (to be checked), except clear phrases (phone number, Zalo...). A finding of both is
`xac_nhan`. `evidence.by` says who found it: tu_dien, llm or ca_hai.

`evidence.level` says how plainly it was said: 1 = in plain words; 2 = slang every viewer knows ("dép lào" = Zalo), kept
`nghi_ngo` and cancelled when the LLM read it as ordinary talk; 3 = roundabout, found by the LLM only: severity 1, for the
report after the live, not to interrupt the host. The level is how obvious the sentence is, not a guess of whether TikTok
catches it (nobody publishes that), so `evidence.risk` never says "safe". It gives the most points TikTok takes off for
that kind of violation. A sentence the shop marked `bi_phat` (punished) becomes level 1 for that shop from then on.

With LIVECLIP_WORDS=1 the ASR worker also sends each speech segment to `live.words` at once. The alert is then raised
from the segment, and the full sentence that comes 10-15 s later either keeps it (adding `utt_id`) or cancels it
(`huy`), e.g. when the words around it show that the host was saying the opposite. Without that topic the alert waits
for the sentence.

The same group is raised again only after COOLDOWN_S: a host repeats a sentence many times.
`allow` in the JSON: {"<part of stream_id>": ["phrase", ...]} for words that are a shop's own business.

    python stream/speech_moderator.py         # Docker: service `speech_moderator`, profile v2
    python stream/speech_moderator.py --text "kem này trị mụn dứt điểm nha"
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import unicodedata
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
import alerts  # noqa: E402
import common  # noqa: E402
import v2_loop  # noqa: E402

SOURCE = "speech_moderator@1"
WORDS = ROOT / "stream" / "banned_words.json"
TOPICS = [common.TOPIC_SESSIONS, common.TOPIC_WORDS, common.TOPIC_SENTENCES,
          common.TOPIC_COMMENTS, common.TOPIC_VIEWERS]  # last two: room clock only
COOLDOWN_S = 300.0
JOIN_S = 2.0          # a phrase may be cut by the end of a sentence: read the tail of the one before
JOIN_WORDS = 8
NEAR_WORDS = 10       # a "not" phrase counts only this close to the match: sentences run up to 18 s
NUMBER = (r"(?:\d+|(?:(?:một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|mươi|mốt|lăm|tư|vài|mấy|trăm)(?: |$)?)+)")
READ_S = 30.0         # the LLM gets what was said in this many seconds, in one call. Per live hour (23/12): 15 s =
                      # 0.055 USD, 30 s = 0.037, 60 s = 0.023; at 60 s it misses more roundabout sentences
READ_LATE_S = 60.0    # speech older than this is not worth a call (service restarted, or the LLM was down)
GAP = r"(?:\S+ ){0,3}?"
FAR = r"(?:\S+ ){0,8}?"
LEVELS = {1: "Lộ hẳn", 2: "Tiếng lóng", 3: "Nói vòng"}
FINED_EVERY_S = 60.0  # how often the phrases that got this shop a penalty are read again


def normal(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").lower()
    return " ".join(re.sub(r"[^\w%\s]", " ", text).split())


def compile_phrase(p: str) -> re.Pattern:
    p = unicodedata.normalize("NFC", p).replace("{so}", NUMBER).replace("{gap}", GAP).replace("{far}", FAR)
    return re.compile(rf"(?<!\S)(?:{p})(?!\S)")


class Words:
    def __init__(self, path: Path = WORDS):
        data = json.loads(path.read_text(encoding="utf-8"))
        self.version, self.sources, self.allow = data["version"], data["sources"], data.get("allow", {})
        self.groups = {k: {**g, "find": [compile_phrase(p) for p in g["find"]], "not": [compile_phrase(p) for p in g["not"]],
                           "slang": [compile_phrase(p) for p in g.get("slang", [])]}
                       for k, g in data["groups"].items()}

    def search(self, text: str, before: str = "", stream_id: str = "") -> list[tuple[str, str]]:
        """(group, words found), at most one per group. A match must end inside `text`, not only in `before`."""
        now = normal(text)
        tail = " ".join(normal(before).split()[-JOIN_WORDS:])
        full, cut = (f"{tail} {now}", len(tail)) if tail else (now, -1)
        allowed = [normal(p) for part, ps in self.allow.items() if part in stream_id for p in ps]
        out = []
        for name, g in self.groups.items():
            for m in (m for p in [*g["find"], *g["slang"]] for m in p.finditer(full)):
                hit = m.group(0).strip()
                around = " ".join([*full[:m.start()].split()[-NEAR_WORDS:], hit, *full[m.end():].split()[:NEAR_WORDS]])
                if m.end() > cut and not any(a in hit for a in allowed) and not any(n.search(around) for n in g["not"]):
                    out.append((name, hit))
                    break
        return out


    def level(self, group: str, hit: str) -> int:
        g = self.groups[group]
        return 2 if any(p.search(hit) for p in g["slang"]) and not any(p.search(hit) for p in g["find"]) else 1

    def risk(self, group: str, level: int, fined: bool = False) -> str:
        """What the shop is told. Never "safe": nobody outside TikTok knows what its checks miss."""
        g = self.groups[group]
        cost = (f"lỗi này bị trừ tối đa {g['points']} điểm mỗi nội dung" if g.get("points") else
                "trái quy định, chưa thấy số điểm trừ được công bố")
        why = ("shop đã bị phạt vì câu này" if fined else
               {1: "nói thẳng", 2: "ai xem live cũng hiểu, không biết trước có bị bắt hay không",
                3: "phải suy ra mới hiểu, vẫn là vi phạm"}[level])
        return f"{LEVELS[level]}: {why}; {cost}"


class Room(v2_loop.RoomClock):
    words: Words | None = None

    def __init__(self, stream_id: str):
        super().__init__(stream_id)
        if Room.words is None:
            Room.words = Words()
        self.seen: set[tuple] = set()
        self.before = {t: (float("-inf"), "") for t in (common.TOPIC_WORDS, common.TOPIC_SENTENCES)}  # end, text
        self.last: dict[str, float] = {}            # group -> when it was last raised
        self.early: list[dict[str, Any]] = []       # raised from a segment, waiting for the full sentence
        self.found: list[dict[str, Any]] = []       # to write at the next tick
        self.raised: dict[str, dict[str, Any]] = {} # group -> last alert raised
        self.unread: list[dict[str, Any]] = []      # said, not sent to the LLM yet
        self.keep_unread = False                    # set by the service when it has an LLM
        self.reading = False
        self.fined: dict[str, str] = {}             # phrase that got this shop a penalty -> group

    def add(self, topic: str, msg: dict[str, Any], recv: float) -> None:
        t = self.tick(topic, msg, recv)
        if t is None or topic not in self.before:
            return
        text, start, end = str(msg.get("text") or ""), float(msg.get("start") or t), float(msg.get("end") or t)
        if (topic, start, end) in self.seen:
            return
        self.seen.add((topic, start, end))
        near = self.before[topic][1] if -0.5 <= start - self.before[topic][0] <= JOIN_S else ""
        self.before[topic] = (end, text)
        if self.keep_unread and (topic == common.TOPIC_WORDS or self.before[common.TOPIC_WORDS][0] < 0):
            self.unread.append({"start": start, "end": end, "text": text, "utt_id": msg.get("utt_id"),
                                "ts_wall": msg.get("ts_wall"),              # sentences only when there is no live.words
                                "fast": topic == common.TOPIC_WORDS})
        hits = dict(self.words.search(text, near, self.stream_id))
        hits.update({g: p for p, g in self.fined.items() if f" {p} " in f" {normal(text)} "})
        if topic == common.TOPIC_SENTENCES:
            self.settle(hits, msg, start, end)
        for group, hit in hits.items():
            self.raise_(group, hit, {"start": start, "end": end, "text": text, "utt_id": msg.get("utt_id"),
                                     "ts_wall": msg.get("ts_wall"), "fast": topic == common.TOPIC_WORDS}, "tu_dien")

    def raise_(self, group: str, hit: str, line: dict[str, Any], by: str, level: int = 1) -> None:
        old = self.raised.get(group)
        same = bool(old) and old["start"] < line["end"] and old["end"] > line["start"]
        if same and by == "tu_dien" and old.get("refuted"):
            return                                                           # the LLM read these words: ordinary talk
        if same and not old["cancel"]:
            if by not in (old["by"], "ca_hai") and old["by"] != "ca_hai":     # the other reader found it too
                old.update(by="ca_hai", hit=hit if by == "tu_dien" else old["hit"])
                self.again(old)
        elif line["end"] - self.last.get(group, float("-inf")) >= COOLDOWN_S:
            self.last[group] = line["end"]
            f = self.raised[group] = {**line, "group": group, "hit": hit, "by": by, "cancel": False, "said": level}
            self.found.append(f)
            if line["fast"]:
                self.early.append(f)

    def level(self, f: dict[str, Any]) -> int:
        """How plainly it was said: from the dictionary when it matched, else what the LLM answered."""
        return 1 if f["hit"] in self.fined else f["said"] if f["by"] == "llm" else self.words.level(f["group"], f["hit"])

    def again(self, f: dict[str, Any]) -> None:
        if not any(x is f for x in self.found):
            self.found.append(f)

    def settle(self, hits: dict[str, str], msg: dict[str, Any], start: float, end: float) -> None:
        """A full sentence arrived: keep or cancel what was raised from its segments."""
        for f in list(self.early):
            if start >= f["end"] + JOIN_S:                                   # its sentence never came
                self.early = [x for x in self.early if x is not f]
            elif start < f["end"] and end > f["start"]:
                if f["group"] in hits:
                    f.update(utt_id=msg.get("utt_id"), text=msg.get("text"), hit=hits.pop(f["group"]),
                             by="ca_hai" if f["by"] == "llm" else f["by"])
                elif f["by"] != "tu_dien":                                   # the LLM saw the words around it already
                    if end < f["end"] - 0.5:
                        continue
                    f.update(utt_id=msg.get("utt_id"))
                elif end >= f["end"] - 0.5:
                    f["cancel"] = True
                    self.last.pop(f["group"], None)
                else:
                    continue                                                 # the words may be in the next sentence
                self.early = [x for x in self.early if x is not f]
                self.again(f)

    def to_read(self, now: float) -> list[dict[str, Any]]:
        """What to send to the LLM now ([] = nothing yet)."""
        t = self.now_t(now)
        self.unread = [x for x in self.unread if t - x["end"] <= READ_LATE_S * max(self.speed, 1.0)]
        if self.reading or not self.unread:
            return []
        if self.ended_t is None and t - self.unread[0]["start"] < READ_S * max(self.speed, 1.0):
            return []
        lines, self.unread = self.unread, []
        return lines

    def heard(self, lines: list[dict[str, Any]], found: list[dict[str, Any]]) -> int:
        """The LLM's findings on `lines`; returns how many were dropped (bad group, or a quote nobody said).
        Slang the dictionary found but the LLM did not mind ("dép lào quai ngang") is cancelled."""
        bad, flagged = 0, []
        for x in found:
            try:
                line, group, quote = lines[int(x["cau"]) - 1], x["nhom"], normal(x["trich"])
            except (KeyError, IndexError, TypeError, ValueError):
                bad += 1
                continue
            if int(x["cau"]) < 1 or group not in self.words.groups or not quote or quote not in normal(line["text"]):
                bad += 1
                continue
            flagged.append(line)
            self.raise_(group, " ".join(quote.split()[:20]), line, "llm", x["muc"] if x.get("muc") in (1, 2, 3) else 2)
        read = " ".join(normal(x["text"]) for x in lines)
        for f in self.raised.values():
            if (f["by"] == "tu_dien" and not f["cancel"] and self.level(f) == 2 and f["hit"] in read
                    and f["start"] >= lines[0]["start"] and f["end"] <= lines[-1]["end"]
                    and not any(x["start"] < f["end"] and x["end"] > f["start"] for x in flagged)):
                f.update(cancel=True, refuted=True)
                self.last.pop(f["group"], None)
                self.again(f)
        return bad

    def due(self, now: float) -> list[dict[str, Any]]:
        t, out = self.now_t(now), []
        for f in self.found:
            if t - f["end"] > v2_loop.STALE_S * max(self.speed, 1.0):
                continue
            g, level, fined = self.words.groups[f["group"]], self.level(f), f["hit"] in self.fined
            out.append(alerts.make_alert(
                self.stream_id, "tu_cam", f["group"], f["start"], f"{g['title']}: “{f['hit']}”", SOURCE,
                t_end=f["end"], state="huy" if f["cancel"] else
                "xac_nhan" if f["by"] == "ca_hai" or (f["by"] == "tu_dien" and level == 1 and (g["sure"] or fined)) else "nghi_ngo",
                severity={1: g["severity"], 2: min(g["severity"], 2), 3: 1}[level], suggest=g["suggest"],
                evidence={"utt_id": f["utt_id"], "text": f["text"], "match": f["hit"], "group": f["group"], "by": f["by"],
                          "level": level, "points": g.get("points"), "risk": self.words.risk(f["group"], level, fined),
                          "rule": self.words.sources[g["sources"][0]]["name"]},
                ts_wall=f["ts_wall"] or self.wall_of(f["end"], now)))
        self.found = []
        return out


def llm_prompt(words: Words) -> str:
    return (
        "Bạn nghe lời host livestream bán hàng TikTok Shop Việt Nam (máy chép lời, có thể sai chữ, không dấu câu) và chỉ ra "
        "câu nào host nói điều không được nói. Các nhóm:\n"
        + "\n".join(f"- {k}: {g['title']}" for k, g in words.groups.items())
        + "\nKhông tính: nói phủ định; đọc lại comment của khách; bảo hành, giao hàng, đổi trả; khoe hàng bình thường (đẹp, "
          "xịn, rẻ, giảm giá, tặng quà khi mua); xin follow mà không hứa quà; hỏi chiều cao, cân nặng, tuổi để tư vấn; tính "
          "năng của máy móc (diệt khuẩn, khử mùi); nhắc tên hãng của món đang bán hay để tư vấn phối đồ. Không chắc thì bỏ qua.\n"
          "Mỗi câu ghi thêm \"muc\": 1 = nói thẳng; 2 = dùng tiếng lóng, biệt danh ai xem live cũng biết (dép lào = Zalo, sàn cam = "
          "Shopee); 3 = nói vòng, không gọi tên, phải suy ra mới hiểu.\n"
          'Trả JSON: {"loi": [{"cau": số thứ tự, "nhom": "tên nhóm", "muc": 1, "trich": "nguyên văn đoạn sai, ngắn"}]}, không có '
          'thì {"loi": []}.')


class Reader:
    """Sends what the host said to an LLM in the background: a slow or dead LLM never delays the dictionary."""

    def __init__(self, provider: str, model: str, dsn: str | None = None, gate=None):
        import llm_gate
        self.providers = llm_gate.providers
        self.args = argparse.Namespace(
            provider=provider, model=model, thinking="minimal", json="auto", temperature=None, top_p=None, top_k=None,
            base_url=None, key_file=None, workers=None, max_tokens=2000)
        self.providers.resolve(self.args)
        self.gate = gate or llm_gate.LLMGate(dsn=dsn, timeout_s=20, max_concurrent=4)
        self.system = llm_prompt(Words())
        self.pool = ThreadPoolExecutor(4)
        self.jobs: list[tuple[Room, list[dict[str, Any]], Future]] = []

    def ask(self, stream_id: str, lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
        body = self.providers.make_body(self.args, [
            {"role": "system", "content": self.system},
            {"role": "user", "content": "\n".join(f"{i}. {x['text']}" for i, x in enumerate(lines, 1))}])
        text = self.gate.call(self.args, None, body, job="speech", stream_id=stream_id)["choices"][0]["message"]["content"]
        found = json.loads(text[text.index("{"):text.rindex("}") + 1]).get("loi")
        return [x for x in found if isinstance(x, dict)] if isinstance(found, list) else []

    def step(self, rooms: list[Room], now: float) -> str:
        said, wait = [], []
        for room, lines, job in self.jobs:
            if not job.done():
                wait.append((room, lines, job))
                continue
            room.reading = False
            try:
                bad = room.heard(lines, job.result())
                said += [f"{bad} LLM findings dropped"] if bad else []
            except Exception as ex:  # noqa: BLE001
                said.append(f"LLM failed on {len(lines)} lines: {type(ex).__name__}: {str(ex)[:120]}")
        self.jobs = wait
        for room in rooms:
            lines = room.to_read(now)
            if lines:
                room.reading = True
                self.jobs.append((room, lines, self.pool.submit(self.ask, room.stream_id, lines)))
        return ", ".join(said)


FINED = """SELECT DISTINCT a.stream_id, a.evidence->>'group', a.evidence->>'match' FROM alerts a
           JOIN alert_feedback f ON f.stream_id = a.stream_id AND f.alert_id = a.alert_id
           WHERE a.kind = 'tu_cam' AND f.verdict = 'bi_phat'"""


def shop_of(stream_id: str) -> str:
    """tt_<account>_<date>_<time> -> account; rooms opened from a file have no date and are their own shop."""
    return re.sub(r"_\d{8}_\d{4}.*$", "", stream_id)


class Service:
    def __init__(self, producer=None, reader: Reader | None = None) -> None:
        self.rooms = v2_loop.Rooms(self.room)
        self.out = v2_loop.AlertOut(producer)
        self.reader = reader
        self.fined_at = float("-inf")
        self.fined: list[tuple[str, str, str]] = []     # shop, group, phrase

    def learn(self, conn, now: float) -> None:
        """Phrases a shop marked "TikTok phạt câu này" count as said plainly in all its lives. There is no opposite
        list: a phrase that was not punished yet proves nothing."""
        if now - self.fined_at >= FINED_EVERY_S:
            with conn.cursor() as cur:
                cur.execute(FINED)
                self.fined = [(shop_of(s), g, normal(p)) for s, g, p in cur.fetchall()]
            self.fined_at = now
        for r in self.rooms.values():
            r.fined = {p: g for s, g, p in self.fined if p and s == shop_of(r.stream_id) and g in r.words.groups}

    def room(self, stream_id: str) -> Room:
        r = Room(stream_id)
        r.keep_unread = self.reader is not None
        return r

    def flush(self, conn, now: float) -> str:
        self.learn(conn, now)
        active = self.rooms.active(now)
        said = [self.reader.step(active, now)] if self.reader else []
        for r in active:
            for a in r.due(now):
                self.out.put(a)
        n = self.out.flush(conn)
        return ", ".join(x for x in [*said, f"{n} alerts" if n else ""] if x)


def main() -> None:
    ap = v2_loop.cli(__doc__)
    ap.add_argument("--text", help="check one sentence with the dictionary and stop")
    ap.add_argument("--llm", action=argparse.BooleanOptionalAction, help="also read with an LLM",
                    default=os.environ.get("LIVECLIP_SPEECH_LLM", "").strip().lower() in ("1", "true", "on"))
    ap.add_argument("--provider", default=os.environ.get("LIVECLIP_SPEECH_PROVIDER") or "kaggle")
    ap.add_argument("--model", default=os.environ.get("LIVECLIP_SPEECH_MODEL") or "google/gemini-3-flash-preview")
    args = ap.parse_args()
    if args.text:
        w = Words()
        for group, hit in w.search(args.text) or [("", "")]:
            print(f"{w.groups[group]['title']}: {hit}\n  {w.risk(group, w.level(group, hit))}\n  -> {w.groups[group]['suggest']}"
                  if group else "ok")
        return
    svc = Service(v2_loop.alert_producer(args.bootstrap), Reader(args.provider, args.model, args.pg_dsn) if args.llm else None)
    print(f"[speech_moderator] dictionary {Words().version}, LLM {args.model if args.llm else 'off'}", flush=True)
    v2_loop.run("speech_moderator", TOPICS, svc.rooms.add, svc.flush, args.bootstrap, args.pg_dsn, args.lookback_hours, 1.0)


if __name__ == "__main__":
    main()
