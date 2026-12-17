"""
Dò kênh live đông người xem trong một danh sách ứng viên (25/11, Daniel: tìm kênh đông để quay tập test mới).

TikTok không có API công khai liệt kê mọi live đang chạy, nên script chỉ hỏi từng kênh trong danh sách. Kênh đang
live thì lấy: số người đang xem (`liveRoomStats.userCount`), tổng lượt vào phòng từ đầu live (`enterCount`), tiêu đề,
giờ bắt đầu, và cờ `has_commerce_goods` (phòng có gắn giỏ hàng, tức đang bán). Kết quả in bảng xếp theo người xem và
ghi thêm vào data/scout/scout.csv để so qua nhiều buổi.

    python collect/scout.py                                   # mọi kênh trong collect/channels*.csv (cả kênh tắt)
    python collect/scout.py --users cerave.vn,hasaki.vn       # vài kênh
    python collect/scout.py --file data/scout/ung_vien.txt    # mỗi dòng một tên kênh (có hoặc không có @)
    python collect/scout.py --every 15 --hours 4              # canh 4 giờ, 15 phút một lượt, cuối in người xem đỉnh

Mỗi kênh một lượt hỏi, kênh đang live thêm một lượt; giữa các lượt nghỉ --gap giây (TikTok trả 429 nếu gọi dồn).
"""

import argparse
import asyncio
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from TikTokLive.client.errors import UserNotFoundError
from TikTokLive.client.web.routes.fetch_room_id_api import FetchRoomIdAPIRoute
from TikTokLive.client.web.web_client import TikTokWebClient

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "data" / "scout" / "scout.csv"
FIELDS = ["checked_at", "unique_id", "nickname", "followers", "verified", "last_live", "live", "viewers", "entered",
          "has_goods", "started", "title", "note"]


def candidates(args) -> list[str]:
    names = []
    if args.users:
        names += args.users.split(",")
    if args.file:
        names += Path(args.file).read_text(encoding="utf-8-sig").split()
    if not names:  # mặc định: mọi kênh từng đưa vào danh sách quay, cả kênh đang tắt
        for f in sorted(HERE.glob("channels*.csv")):
            with f.open(encoding="utf-8-sig") as fh:
                names += [r["unique_id"] for r in csv.DictReader(fh) if (r.get("unique_id") or "").strip()]
    seen, out = set(), []
    for n in names:
        n = n.strip().lstrip("@")
        if n and n.lower() not in seen:
            seen.add(n.lower())
            out.append(n)
    return out


class Prober:
    def __init__(self, gap: float):
        self.web = TikTokWebClient()
        self.gap = gap
        self.next_at = 0.0

    async def wait_turn(self) -> None:
        await asyncio.sleep(max(0.0, self.next_at - time.time()))
        self.next_at = time.time() + self.gap

    async def probe(self, uid: str) -> dict:
        row = {k: "" for k in FIELDS}
        row.update(checked_at=datetime.now().isoformat(timespec="seconds"), unique_id=uid, live=0)
        data = None
        for attempt in range(3):
            await self.wait_turn()
            try:
                data = await FetchRoomIdAPIRoute.fetch_user_room_data(web=self.web, unique_id=uid)
                break
            except UserNotFoundError:
                row["note"] = "not found / never live"
                return row
            except json.JSONDecodeError:  # 429 trả trang HTML
                self.next_at = time.time() + 60 * (attempt + 1)
                row["note"] = "rate limited (429)"
            except Exception as ex:
                row["note"] = f"error {type(ex).__name__}"
                return row
        if data is None:
            return row
        info = data.get("data") or {}
        room = info.get("liveRoom") or {}
        user = info.get("user") or {}
        room_id = user.get("roomId")
        row["note"] = ""  # có câu trả lời thì bỏ ghi chú 429 của lượt trước
        # 25/11: cerave.vn hoá ra là tài khoản cá nhân (108 người theo dõi, live lần cuối 2023): in thông tin tài khoản
        # để biết có đúng kênh shop không
        row.update(nickname=(user.get("nickname") or "")[:30], verified=int(bool(user.get("verified"))),
                   followers=(info.get("stats") or {}).get("followerCount", ""),
                   last_live=datetime.fromtimestamp(room["startTime"]).strftime("%Y-%m-%d") if room.get("startTime") else "")
        if room.get("status") != 2 or not room_id:
            return row
        stats = room.get("liveRoomStats") or {}
        row.update(live=1, viewers=stats.get("userCount", ""), entered=stats.get("enterCount", ""),
                   title=(room.get("title") or "").replace("\n", " ")[:80],
                   started=datetime.fromtimestamp(room["startTime"]).strftime("%H:%M") if room.get("startTime") else "")
        await self.wait_turn()
        try:  # cờ giỏ hàng nằm ở thông tin phòng, phải hỏi thêm một lượt
            detail = await self.web.fetch_room_info(room_id=int(room_id))
            row["has_goods"] = int(bool((detail or {}).get("has_commerce_goods")))
        except Exception as ex:
            # live 18+: phải đăng nhập mới xem, số người xem trả về 0 (collect_live.py cũng bỏ qua loại này)
            age = "AgeRestricted" in type(ex).__name__
            row["note"] = "18+ live, not recordable" if age else f"room info error {type(ex).__name__}"
        return row

    async def close(self) -> None:
        await self.web.close()


def print_table(rows: list[dict]) -> None:
    live = sorted((r for r in rows if r["live"]), key=lambda r: -(r["viewers"] or 0))
    print(f"\n{datetime.now():%H:%M} {len(live)}/{len(rows)} live, sorted by current viewers:")
    print(f"{'channel':28} {'viewers':>8} {'entered':>8} {'goods':>5} {'since':>5}  title")
    for r in live:
        goods = {1: "yes", 0: "no"}.get(r["has_goods"], "?")
        print(f"{r['unique_id']:28} {r['viewers']:>8} {r['entered']:>8} {goods:>5} {r['started']:>5}  {r['title']}")
    off = [r for r in rows if not r["live"] and r["nickname"] != ""]
    if off:
        print("\nNot live now (check the account is really the shop):")
        print(f"{'channel':28} {'nickname':30} {'followers':>10} {'verified':>8} {'last live':>10}")
        for r in sorted(off, key=lambda r: -(r["followers"] or 0)):
            print(f"{r['unique_id']:28} {r['nickname']:30} {r['followers']:>10} {r['verified']:>8} {r['last_live']:>10}")
    bad = [f"{r['unique_id']} ({r['note']})" for r in rows if r["note"]]
    if bad:
        print("Problems:", ", ".join(bad))


def save(rows: list[dict]) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():  # file cũ khác cột (trước 25/11): đổi tên giữ lại, mở file mới
        with OUT.open(encoding="utf-8-sig") as f:
            header = f.readline().strip().split(",")
        if header != FIELDS:
            OUT.rename(OUT.with_name(f"scout_old_{datetime.now():%Y%m%d_%H%M}.csv"))
    new = not OUT.exists()
    with OUT.open("a", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


def print_peaks(history: list[dict]) -> None:
    peak: dict[str, dict] = {}
    for r in history:
        if not r["live"]:
            continue
        p = peak.setdefault(r["unique_id"], {"max": 0, "at": "", "rounds": 0, "goods": 0, "title": ""})
        p["rounds"] += 1
        p["goods"] += r["has_goods"] == 1
        if (r["viewers"] or 0) >= p["max"]:
            p.update(max=r["viewers"] or 0, at=r["checked_at"][11:16], title=r["title"])
    print(f"\nPeak viewers over the watch ({len({r['checked_at'] for r in history})} checks):")
    print(f"{'channel':28} {'peak':>6} {'at':>5} {'live rounds':>11} {'with goods':>10}  title at peak")
    for uid, p in sorted(peak.items(), key=lambda kv: -kv[1]["max"]):
        print(f"{uid:28} {p['max']:>6} {p['at']:>5} {p['rounds']:>11} {p['goods']:>10}  {p['title']}")


async def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--users", help="comma-separated TikTok usernames")
    ap.add_argument("--file", help="text file, one username per line")
    ap.add_argument("--gap", type=float, default=4.0, help="seconds between TikTok requests")
    ap.add_argument("--every", type=float, default=0, help="watch mode: minutes between rounds")
    ap.add_argument("--hours", type=float, default=0, help="watch mode: total hours")
    args = ap.parse_args()
    users = candidates(args)
    print(f"Checking {len(users)} channels, {args.gap:g} s between requests")
    prober = Prober(args.gap)
    history = []
    end = time.time() + args.hours * 3600
    try:
        while True:
            rows = [await prober.probe(u) for u in users]
            save(rows)
            history += rows
            print_table(rows)
            if not args.every or time.time() + args.every * 60 > end:
                break
            await asyncio.sleep(max(0.0, args.every * 60 - 1))
    finally:
        await prober.close()
    if args.every:
        print_peaks(history)
    print(f"\nAppended to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    asyncio.run(main())
