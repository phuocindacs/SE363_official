"""Optional steps the shop can switch on or off for one room, on the "Mở phòng" form (2/1).

The choice is made when the room opens and never changes after that, so a room is not half with and half without a step.
It travels with the room's `start` event (topic live.sessions, key `features`), J1 stores it in `sessions.features`, and J3
reads it for every product of the room:

    {"catalog": true, "itemize": false, "shop_list": "cerave.vietnam_official"}

A room that says nothing (`sessions.features` is NULL: opened from the command line, or the form shows no switch) follows
docker/.env as before. LIVECLIP_WEB_FEATURES lists the switches the form shows, e.g. `catalog,itemize`; empty (the default)
shows none, so visitors of a shared page cannot turn on a step that costs LLM calls.
"""
from __future__ import annotations

import os

# id -> env var with the default, and what the form says. `cost` is what the step adds per hour of live.
FEATURES: dict[str, dict[str, str]] = {
    "catalog": {"env": "LIVECLIP_CATALOG", "name": "Tên món theo danh mục của shop",
                "about": "Đổi tên trên thẻ thành tên thật trong danh mục. Không chắc thì giữ tên theo lời host và gợi ý "
                         "để bạn chọn.",
                "cost": "khoảng 0,04–0,11 USD mỗi giờ live"},
    "itemize": {"env": "LIVECLIP_ITEMIZE", "name": "Tự tìm món phụ, combo, quà tặng",
                "about": "Không cần biết trước. Host có nói tới thì máy ghi lại dưới thẻ món, không thì thôi.",
                "cost": "khoảng 0,03–0,06 USD mỗi giờ live"},
}


def env_on(fid: str) -> bool:
    return os.environ.get(FEATURES[fid]["env"], "0").strip().lower() in ("1", "true", "yes", "on")


def on(fid: str, room: dict | None = None) -> bool:
    """Is the step on for this room? `room` = sessions.features; what it does not say follows docker/.env."""
    said = (room or {}).get(fid)
    return said if isinstance(said, bool) else env_on(fid)


def shown() -> list[str]:
    """The switches the form shows, in the order of FEATURES."""
    asked = {x.strip().lower() for x in os.environ.get("LIVECLIP_WEB_FEATURES", "").split(",")}
    return [fid for fid in FEATURES if fid in asked]


def choose(asked: dict[str, bool] | None, shop_list: str = "", channel: str = "",
           lists: dict[str, int] | None = None) -> dict | None:
    """What the form sent -> the room's `features`; None when it said nothing (the room follows docker/.env). `lists` = product
    lists in the database {channel: products}; `channel` = the room's own channel when it is known. ValueError carries a
    sentence for the person opening the room."""
    ids = shown()
    hidden = [fid for fid, v in (asked or {}).items() if v and fid not in ids]
    if hidden:
        raise ValueError("Trang này không mở tính năng: " + ", ".join(FEATURES.get(f, {}).get("name", f) for f in hidden) + ".")
    out: dict = {fid: bool(asked[fid]) for fid in ids if fid in (asked or {})}
    if out.get("catalog"):
        want = (shop_list or channel).strip().lstrip("@")
        found = {c.lower(): c for c in lists or {}}.get(want.lower())
        if not want:
            raise ValueError("Chọn danh mục của shop nào, hoặc tắt \"Tên món theo danh mục của shop\".")
        if found is None:
            raise ValueError(f"Kênh @{want} chưa có danh mục sản phẩm. Tắt \"Tên món theo danh mục của shop\" rồi mở lại.")
        out["shop_list"] = found
    return out or None
