"""v2 live coach (22/12): short reminders for the host while the room is live. Rules only, no model.

    nhip / im_lang       the host has said nothing for SILENT_S
    nhip / chua_bao_gia  the same product has been pinned for NO_PRICE_S and no price or offer was said
    xem_tut              viewers over the last 30 s are DROP below the level of the minutes before

A reminder turns to `xong` when its reason is gone. At most MAX_NUDGES new ones per 10 minutes, so that the page does not
become noise; the ones left out are not raised later.

Thresholds are provisional: chosen on the recorded rooms so that no rule fires more than a few times
an hour (stream/v2_check.py coach), not on a seller's judgement. The plan asks for thresholds from each shop's own history.

    python stream/live_coach.py               # Docker: service `live_coach`, profile v2
"""
from __future__ import annotations

import bisect
import collections
import re
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
import alerts  # noqa: E402
import common  # noqa: E402
import v2_loop  # noqa: E402

SOURCE = "live_coach@1"
TOPICS = [common.TOPIC_SESSIONS, common.TOPIC_SENTENCES, common.TOPIC_VIEWERS, common.TOPIC_SHOP_EVENTS]
SILENT_S = 30.0
HOST_GONE_S = 180.0      # longer than this is a break or a stopped ASR, not a pause to remind about
CUT_OFF_S = 60.0         # nothing at all from the room for this long: the connection is down, not the host
NO_PRICE_S = 180.0
NOW_S, BASE_FROM_S, BASE_TO_S = 30.0, 240.0, 60.0   # viewers: last 30 s against 4 min..1 min ago
DROP, BACK, MIN_VIEWERS = 0.30, 0.15, 20
XEM_COOLDOWN_S = 300.0
MAX_NUDGES, NUDGE_WINDOW_S = 4, 600.0
KEEP_S = 900.0

# Gipformer writes numbers as words. "giảm" alone is not an offer: "giảm mụn", "giảm nhạy cảm".
PRICE = re.compile(r"(?<!\w)(?:(?<!đánh )giá(?! đỡ| treo)|nghìn|ngàn|triệu|voucher|vao chơ|sale|xeo|freeship|miễn phí|giảm giá|mã giảm|"
                   r"phần trăm|mua (?:một|hai|ba|\d) tặng|\d+ ?k|\d+[.,]\d{3}|\d+ ?%)(?!\w)", re.I)


class Room(v2_loop.RoomClock):
    def __init__(self, stream_id: str):
        super().__init__(stream_id)
        self.seen: set[tuple[str, int]] = set()
        self.first_heard: float | None = None
        self.heard = 0.0                                                    # end of the last sentence
        self.lags: collections.deque = collections.deque(maxlen=20)         # how late sentences reach us
        self.price_t = float("-inf")
        self.pin: tuple[float, str] | None = None                           # since when, product id
        self.viewers: list[tuple[float, int]] = []
        self.open: dict[str, dict[str, Any]] = {}                           # rule -> alert still true
        self.nudges: collections.deque = collections.deque()
        self.drop_t = float("-inf")
        self.muted: dict[str, float] = {}                                   # rule -> t of the case already handled

    def add(self, topic: str, msg: dict[str, Any], recv: float) -> None:
        t = self.tick(topic, msg, recv)
        seq = int(msg.get("seq") or 0)
        if t is None or (topic, seq) in self.seen:
            return
        self.seen.add((topic, seq))
        if topic == common.TOPIC_SENTENCES:
            end = float(msg.get("end") or t)
            if self.first_heard is None:
                self.first_heard = float(msg.get("start") or t)
            self.lags.append(max(0.0, self.now_t(recv) - end))
            self.heard = max(self.heard, end)
            if PRICE.search(str(msg.get("text") or "")):
                self.price_t = max(self.price_t, end)
        elif topic == common.TOPIC_SHOP_EVENTS and msg.get("pop_product_id"):
            pid = str(msg["pop_product_id"])
            if self.pin is None or self.pin[1] != pid:
                self.pin = (t, pid)
        elif topic == common.TOPIC_VIEWERS and msg.get("viewers") is not None:
            bisect.insort(self.viewers, (t, int(msg["viewers"])))
            while self.viewers[0][0] < self.max_t - KEEP_S:
                self.viewers.pop(0)

    # each rule: None = not true now, else (t it began, t the condition was met, title, suggest, severity, evidence)

    def im_lang(self, t: float) -> tuple | None:
        if self.first_heard is None or t - self.max_t > CUT_OFF_S * self.speed:
            return None
        lag = sorted(self.lags)[int(len(self.lags) * 0.9)] if len(self.lags) >= 5 else 20.0
        quiet = t - lag - self.heard          # what we have not heard yet may still be on its way
        if not SILENT_S <= quiet < HOST_GONE_S:
            return None
        return (self.heard, self.heard + SILENT_S, f"Im lặng hơn {SILENT_S:.0f} giây",
                "Nói tiếp về món đang bán hoặc đọc một câu hỏi của khách", 1, {"rule": "im_lang", "seconds": round(quiet)})

    def chua_bao_gia(self, t: float) -> tuple | None:
        if self.pin is None or self.first_heard is None:
            return None
        since = max(self.pin[0], self.first_heard)
        # the price may have been said just before the product was pinned
        if self.price_t >= since - 10 or t - since < NO_PRICE_S or t - self.heard > HOST_GONE_S:
            return None
        return (since, since + NO_PRICE_S, f"Món đang ghim đã {NO_PRICE_S / 60:.0f} phút chưa nhắc tới giá",
                "Báo giá và ưu đãi của món đang ghim", 2, {"rule": "chua_bao_gia", "seconds": round(t - since),
                                                            "pinned_id": self.pin[1]})

    def levels(self, t: float) -> tuple[float, float] | None:
        now = [v for x, v in self.viewers if t - NOW_S < x <= t]
        base = [v for x, v in self.viewers if t - BASE_FROM_S < x <= t - BASE_TO_S]
        return (statistics.median(base), statistics.median(now)) if now and len(base) >= 3 else None

    def xem_tut(self, t: float) -> tuple | None:
        lv = self.levels(t)
        old = self.open.get("xem_tut")
        if old is not None:                   # still true until viewers are back near the level before the drop
            back = lv is not None and lv[1] >= old["evidence"]["from"] * (1 - BACK)
            return None if back or t - old["t"] > KEEP_S else ()
        if t - self.start_t < BASE_FROM_S:    # viewers are still settling after the opening
            return None
        if lv is None or lv[0] < MIN_VIEWERS or lv[1] > lv[0] * (1 - DROP) or t - self.drop_t < XEM_COOLDOWN_S:
            return None
        pct = round(100 * (lv[1] - lv[0]) / lv[0])
        return (t, t, f"Người xem giảm {-pct}% (từ {lv[0]:.0f} còn {lv[1]:.0f})",
                "Gọi tên người đang xem, nhắc ưu đãi hoặc báo món sắp lên", 2,
                {"from": round(lv[0]), "to": round(lv[1]), "pct": pct})

    def due(self, now: float) -> list[dict[str, Any]]:
        t, out = self.now_t(now), []
        while self.nudges and self.nudges[0] < t - NUDGE_WINDOW_S:
            self.nudges.popleft()
        for rule, fn, kind in (("xem_tut", self.xem_tut, "xem_tut"), ("chua_bao_gia", self.chua_bao_gia, "nhip"),
                               ("im_lang", self.im_lang, "nhip")):
            hit = fn(t) if self.ended_t is None else None
            if rule in self.open and (hit is None or (hit and int(hit[0]) != int(self.open[rule]["t"]))):
                out.append({**self.open.pop(rule), "state": "xong", "t_end": round(t, 1)})
            if not hit or rule in self.open:
                continue
            began, met, title, suggest, severity, evidence = hit
            if self.muted.get(rule) == began:
                continue
            self.muted[rule] = began
            if rule == "xem_tut":
                self.drop_t = t
            if len(self.nudges) >= MAX_NUDGES or t - met > v2_loop.STALE_S * max(self.speed, 1.0):
                continue
            self.nudges.append(t)
            a = alerts.make_alert(self.stream_id, kind, rule, began, title, SOURCE, severity=severity, suggest=suggest,
                                  evidence=evidence, ts_wall=self.wall_of(met, now))
            self.open[rule] = a
            out.append(a)
        return out


class Service:
    def __init__(self, producer=None) -> None:
        self.rooms = v2_loop.Rooms(Room)
        self.out = v2_loop.AlertOut(producer)

    def flush(self, conn, now: float) -> str:
        for r in self.rooms.active(now):
            for a in r.due(now):
                self.out.put(a)
        n = self.out.flush(conn)
        return f"{n} alerts" if n else ""


def main() -> None:
    args = v2_loop.cli(__doc__).parse_args()
    svc = Service(v2_loop.alert_producer(args.bootstrap))
    v2_loop.run("live_coach", TOPICS, svc.rooms.add, svc.flush, args.bootstrap, args.pg_dsn, args.lookback_hours)


if __name__ == "__main__":
    main()
