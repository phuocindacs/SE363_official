"""Product list of a TikTok channel, kept in Postgres (`shop_products`) and reused by every later live of that channel.

When the room was opened with it (stream/features.py), or with LIVECLIP_CATALOG=1 for rooms that say nothing, J3 looks for each
product card in this list after the card is made, so the card shows a real product name instead of one guessed from distorted
speech-to-text (llm/danh_muc.py). Off by default.

    # a file from the shop: .json (list of products) or .csv with a header
    python stream/shop_catalog.py load products.csv --channel cerave.vietnam_official
    python stream/shop_catalog.py show --channel cerave.vietnam_official

Columns read: product_id, title (or name), brand, price, original_price (or list_price), product_url (or url). `price` is
the price on the shop page on the day of the load, kept only for reference: the live price often differs.
`load` replaces the list of the channel: products missing from the new file are kept but marked inactive (--add keeps them
active). The list comes from the shop itself; nothing here collects data from TikTok.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import features  # noqa: E402


def enabled(room: dict | None = None) -> bool:
    return features.on("catalog", room)


def channel_of(stream_id: str) -> str:
    """'tt_cerave.vietnam_official_20261225_1423__run1' -> 'cerave.vietnam_official'"""
    base = stream_id.split("__", 1)[0]
    m = re.match(r"tt_(.+)_\d{8}_\d{4}(?:_p\d+)?$", base)
    return m.group(1) if m else base


def pinned_ids(shop_events: list[dict]) -> list[str]:
    out: list[str] = []
    for ev in shop_events:
        pid = str(ev.get("pop_product_id") or "")
        if pid not in ("", "0") and pid not in out:
            out.append(pid)
    return out


def pin_spans(shop_events: list[dict]) -> list[tuple[float, float, str]]:
    """[(from, to, product_id)]: what was pinned on screen and when. A pin lasts until the next pin or unpin. TikTok sends
    the same pin again every few seconds (162 of 169 events in a 30-minute room): still one pin."""
    out, now = [], None
    for ev in sorted(shop_events, key=lambda r: float(r.get("t") or 0)):
        pid = str(ev.get("pop_product_id") or "")
        pid = "" if pid == "0" else pid
        if now and pid == now[1]:
            continue
        if now and (pid or ev.get("action_type") == 2):
            out.append((now[0], float(ev["t"]), now[1]))
            now = None
        if pid:
            now = (float(ev["t"]), pid)
    return out + ([(now[0], float("inf"), now[1])] if now else [])


def pinned_during(spans: list[tuple[float, float, str]], times: list[tuple[float, float]], least: float = 5.0,
                  stale: float = 60.0) -> str | None:
    """The product pinned for the longest time while the host sold this one (`times` = its segments in seconds). None when
    that pin had been up for more than `stale` seconds before the host turned to this product: it was left there from an
    earlier one (0/9 right on the labeled rooms, against 25/36 for the others)."""
    held: dict[str, float] = {}
    for a, b, pid in spans:
        held[pid] = held.get(pid, 0.0) + sum(max(0.0, min(b, e) - max(a, s)) for s, e in times)
    best = max(held, key=held.get, default=None)
    if best is None or held[best] <= least:
        return None
    fresh = any(pid == best and b > s and a < e and a >= s - stale for a, b, pid in spans for s, e in times)
    return best if fresh else None


def _price(v) -> int | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return int(v) if v > 0 else None
    digits = re.sub(r"\D", "", str(v))  # "199.000 đ" -> 199000
    return int(digits) if digits and int(digits) > 0 else None


def clean(raw: list[dict], source: str) -> list[dict]:
    """Rows of a file -> rows of shop_products; no title is skipped, the last duplicate id wins."""
    out: dict[str, dict] = {}
    for r in raw:
        title = " ".join(str(r.get("title") or r.get("name") or "").split())
        if not title:
            continue
        pid = str(r.get("product_id") or "").strip() or "x" + hashlib.sha1(title.lower().encode()).hexdigest()[:12]
        out[pid] = {"product_id": pid, "title": title[:300], "brand": str(r.get("brand") or "").strip(),
                    "price": _price(r.get("price")), "list_price": _price(r.get("original_price") or r.get("list_price")),
                    "url": str(r.get("product_url") or r.get("url") or "").strip(), "source": source}
    return list(out.values())


def read_file(path: Path) -> list[dict]:
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, list):
        raise SystemExit(f"{path}: expected a list of products")
    return data


def save(conn, channel: str, rows: list[dict], add: bool = False) -> int:
    """Upsert the list of a channel. Without `add`, products no longer in the list become inactive."""
    if not rows:
        raise ValueError("no product with a title, the stored list is left as it is")
    common.ensure_schema_updates(conn)
    with conn.cursor() as cur:
        for r in rows:
            cur.execute(
                "INSERT INTO shop_products (channel, product_id, title, brand, price, list_price, url, source, active, "
                "fetched_at) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, TRUE, NOW()) "
                "ON CONFLICT (channel, product_id) DO UPDATE SET title=EXCLUDED.title, brand=EXCLUDED.brand, "
                "price=EXCLUDED.price, list_price=EXCLUDED.list_price, url=EXCLUDED.url, source=EXCLUDED.source, "
                "active=TRUE, fetched_at=NOW()",
                (channel, r["product_id"], r["title"], r["brand"], r["price"], r["list_price"], r["url"], r["source"]))
        if not add:
            cur.execute("UPDATE shop_products SET active = FALSE WHERE channel = %s AND NOT (product_id = ANY(%s))",
                        (channel, [r["product_id"] for r in rows]))
    return len(rows)


def load(conn, channel: str) -> list[dict]:
    """Active products of a channel, in a fixed order; [] when the channel has no list."""
    common.ensure_schema_updates(conn)
    with conn.cursor() as cur:
        cur.execute("SELECT product_id, title, brand, price, list_price FROM shop_products "
                    "WHERE channel = %s AND active ORDER BY product_id", (channel,))
        return [dict(zip(("product_id", "title", "brand", "price", "list_price"), r)) for r in cur.fetchall()]


def channels(conn) -> dict[str, int]:
    """{channel: number of active products} of every list in the database."""
    common.ensure_schema_updates(conn)
    with conn.cursor() as cur:
        cur.execute("SELECT channel, COUNT(*) FROM shop_products WHERE active GROUP BY channel ORDER BY channel")
        return {c: int(n) for c, n in cur.fetchall()}


def for_room(conn, stream_id: str, room: dict | None = None) -> list[dict]:
    """What J3 uses: the list chosen when the room was opened (`room` = sessions.features), else the list of the room's own
    channel. [] when the switch is off, there is no list, or reading it fails (the card is made as usual)."""
    if not enabled(room):
        return []
    try:
        return load(conn, (room or {}).get("shop_list") or channel_of(stream_id))
    except Exception as ex:
        print(f"[J3] shop product list not read for {stream_id}: {type(ex).__name__}: {str(ex)[:150]}", flush=True)
        return []


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("load")
    a.add_argument("file", type=Path)
    a.add_argument("--channel", required=True)
    a.add_argument("--add", action="store_true")
    a = sub.add_parser("show")
    a.add_argument("--channel", required=True)
    args = p.parse_args()
    conn = common.get_pg_conn(autocommit=True)
    try:
        if args.cmd == "load":
            n = save(conn, args.channel.lstrip("@"), clean(read_file(args.file), args.file.name), args.add)
            print(f"{n} products stored for {args.channel}")
        else:
            for r in load(conn, args.channel.lstrip("@")):
                print(r["product_id"], "|", r["title"], "|", r["price"] or "-", "|", r["list_price"] or "-")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
