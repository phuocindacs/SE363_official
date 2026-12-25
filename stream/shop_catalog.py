"""Product list of a TikTok channel, kept in Postgres (`shop_products`) and reused by every later live of that channel.

With LIVECLIP_CATALOG=1, J3 gives the list to the LLM when it makes a product card, so the card picks a real product name
instead of guessing one from distorted speech-to-text (llm/danh_muc.py). Off by default.

    # a file from the shop, or saved by `fetch`: .json (list of products) or .csv with a header
    python stream/shop_catalog.py load products.csv --channel cerave.vietnam_official
    # read a public store page through a third-party reader on Apify (token in APIFY_TOKEN or ~/.apify/token)
    python stream/shop_catalog.py fetch https://shop.tiktok.com/vn/store/<name>/<id> --out products.json --max 200
    python stream/shop_catalog.py show --channel cerave.vietnam_official

Columns read: product_id, title (or name), brand, price, original_price (or list_price), product_url (or url). `price` is
the price on the shop page on the day of the load, kept only for reference: the live price often differs.
`load` replaces the list of the channel: products missing from the new file are kept but marked inactive (--add keeps them
active). TikTok's terms do not allow automated collection without permission, so prefer a list given by the shop.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

ACTOR = "luzivanlt~tiktok-shop-scraper"
STORE = re.compile(r"^https://(?:shop\.tiktok\.com|www\.tiktok\.com/shop)/[a-z]{2}/(?:store|pdp)/\S+$")


def enabled() -> bool:
    return os.environ.get("LIVECLIP_CATALOG", "0").strip().lower() in ("1", "true", "yes", "on")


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


def _price(v) -> int | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return int(v) if v > 0 else None
    digits = re.sub(r"\D", "", str(v))  # "199.000 đ" -> 199000
    return int(digits) if digits and int(digits) > 0 else None


def clean(raw: list[dict], source: str) -> list[dict]:
    """Rows of a file or of the reader -> rows of shop_products; no title is skipped, the last duplicate id wins."""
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


def for_room(conn, stream_id: str) -> list[dict]:
    """What J3 uses: [] when the switch is off, the channel has no list, or reading it fails (the card is made as usual)."""
    if not enabled():
        return []
    try:
        return load(conn, channel_of(stream_id))
    except Exception as ex:
        print(f"[J3] shop product list not read for {stream_id}: {type(ex).__name__}: {str(ex)[:150]}", flush=True)
        return []


def token() -> str:
    t = os.environ.get("APIFY_TOKEN", "").strip()
    f = Path.home() / ".apify" / "token"
    if not t and f.exists():
        t = f.read_text(encoding="utf-8").strip()
    if not t:
        raise SystemExit("No Apify token: put it in ~/.apify/token or APIFY_TOKEN.")
    return t


def fetch(link: str, limit: int, opener=urllib.request.urlopen) -> list[dict]:
    if not STORE.match(link):
        raise SystemExit("Need a store link such as https://shop.tiktok.com/vn/store/<name>/<id>")
    req = urllib.request.Request(
        f"https://api.apify.com/v2/acts/{ACTOR}/run-sync-get-dataset-items?maxItems={int(limit)}",
        data=json.dumps({"startUrls": [{"url": link}], "maxProductsPerShop": int(limit)}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token()}"}, method="POST")
    try:
        with opener(req, timeout=310) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as ex:  # never print the request: it carries the token
        raise SystemExit(f"Apify answered {ex.code}: {ex.read().decode('utf-8', 'replace')[:300]}") from None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("load")
    a.add_argument("file", type=Path)
    a.add_argument("--channel", required=True)
    a.add_argument("--add", action="store_true")
    a = sub.add_parser("fetch")
    a.add_argument("link")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--max", type=int, default=200)
    a = sub.add_parser("show")
    a.add_argument("--channel", required=True)
    args = p.parse_args()
    if args.cmd == "fetch":
        rows = fetch(args.link, args.max)
        args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{len(rows)} products saved to {args.out}")
        return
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
