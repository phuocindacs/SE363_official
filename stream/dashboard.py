"""Streamlit dashboard for LiveClip-VN online pipeline (Plan Section 8).

Reads exclusively from PostgreSQL (never invokes ML/LLM models).
Only writes `clips.shop_choice` ('keep' | 'drop') when the shop curates clips.

Pages:
  1. Phong dang chay (Active Rooms): summary table + 1-min room_stats charts
  2. Mot phong (Room Detail): phase-colored timeline + product cards + grouped clips (dat -> tam) with mp4 player
  3. Chi phi va do tre (Cost & Latency): llm_calls breakdown + lag_s & product->card->clip->mp4 latency

Run:
    streamlit run stream/dashboard.py --server.port 8501
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
import common  # noqa: E402

st.set_page_config(page_title="LiveClip-VN Online Dashboard", layout="wide")

PHASE_COLOR = {"BAN": "#1f77b4", "GIA_CHOT": "#d62728", "KHAC": "#7f7f7f"}
STATUS_BADGE = {"dat": "ĐẠT", "tam": "TẠM", "khong": "CHƯA ĐẠT"}
FLAG_VI = {
    "tieng_nho": "tiếng gốc rất nhỏ",
    "it_loi": "ít lời nói",
    "nen_to": "nền to (nhạc/ồn)",
    "hinh_den": "có màn đen",
    "dung_hinh": "có đứng hình",
    "ho_manh": "dính chỗ hở mảnh",
    "gia_live": "có nói giá live",
}


def query_df(sql: str, params=None) -> pd.DataFrame:
    with common.get_pg_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params or ())
            cols = [d[0] for d in cur.description] if cur.description else []
            rows = cur.fetchall() if cur.description else []
            return pd.DataFrame(rows, columns=cols)


def set_shop_choice(stream_id: str, clip_id: str, version: int, choice: str) -> None:
    with common.get_pg_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE clips SET shop_choice = %s WHERE stream_id = %s AND clip_id = %s AND version = %s",
                (choice, stream_id, clip_id, int(version)),
            )


def fmt_mmss(sec: float | None) -> str:
    if sec is None:
        return "--:--"
    t = int(round(sec))
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60:02d}:{t % 60:02d}"


def page_active_rooms() -> None:
    st.header("Phòng đang chạy")
    df = query_df("""
        SELECT
            s.stream_id,
            s.shop,
            s.source,
            s.status,
            ROUND(EXTRACT(EPOCH FROM (COALESCE(s.ended_at, NOW()) - s.started_at))::numeric, 0) AS elapsed_s,
            COALESCE(p.n_products, 0) AS products,
            COALESCE(c.n_clips, 0) AS clips,
            ROUND(COALESCE(l.cost_usd, 0)::numeric, 4) AS cost_usd,
            ROUND(COALESCE(st.avg_lag, 0)::numeric, 2) AS avg_lag_s
        FROM sessions s
        LEFT JOIN (
            SELECT stream_id, COUNT(DISTINCT product) AS n_products FROM products GROUP BY stream_id
        ) p ON p.stream_id = s.stream_id
        LEFT JOIN (
            SELECT stream_id, COUNT(*) AS n_clips FROM clips GROUP BY stream_id
        ) c ON c.stream_id = s.stream_id
        LEFT JOIN (
            SELECT stream_id, SUM(COALESCE(cost_usd, 0)) AS cost_usd FROM llm_calls GROUP BY stream_id
        ) l ON l.stream_id = s.stream_id
        LEFT JOIN (
            SELECT stream_id, AVG(lag_s) AS avg_lag FROM sentences WHERE lag_s IS NOT NULL GROUP BY stream_id
        ) st ON st.stream_id = s.stream_id
        ORDER BY s.started_at DESC
    """)
    if df.empty:
        st.info("Chưa có phiên nào trong Postgres. Hãy chạy `stream/replay.py` hoặc live collector.")
        return
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.subheader("Thống kê 1 phút (room_stats)")
    chosen = st.selectbox("Chọn phòng xem biểu đồ", df["stream_id"].tolist())
    stats_df = query_df(
        "SELECT window_start, viewers_avg, comments, likes, gifts, share_ban, share_gia_chot, share_khac "
        "FROM room_stats WHERE stream_id = %s AND window_len = 60 ORDER BY window_start ASC",
        (chosen,),
    )
    if stats_df.empty:
        st.caption("Chưa có dữ liệu room_stats cho phòng này.")
    else:
        stats_df["minute"] = (stats_df["window_start"] / 60.0).round(1)
        c1, c2 = st.columns(2)
        with c1:
            st.caption("Người xem TB & số comment / phút")
            st.line_chart(stats_df.set_index("minute")[["viewers_avg", "comments"]])
        with c2:
            st.caption("Tỉ lệ 3 nhóm pha / phút")
            st.area_chart(stats_df.set_index("minute")[["share_ban", "share_gia_chot", "share_khac"]])


def page_room_detail() -> None:
    st.header("Một phòng")
    sessions = query_df("SELECT stream_id, shop, status FROM sessions ORDER BY started_at DESC")
    if sessions.empty:
        st.info("Chưa có phòng nào.")
        return
    sid = st.selectbox("Chọn phiên", sessions["stream_id"].tolist())

    tab_prods, tab_timeline = st.tabs(["Danh sách món & Clip", "Trục thời gian câu / comment"])

    with tab_prods:
        prods = query_df("""
            SELECT p.product, p.version, p.name AS seg_name, p.segments, p.status, p.opened_t, p.closed_t,
                   c.name AS card_name, c.brand, c.category, c.sale_price, c.list_price, c.claims,
                   c.price_hint, c.price_time
            FROM products p
            LEFT JOIN cards c
              ON c.stream_id = p.stream_id AND c.product = p.product AND c.version = p.version
            WHERE p.stream_id = %s AND p.status != 'superseded'
            ORDER BY COALESCE(p.opened_t, 0) ASC, p.product ASC
        """, (sid,))
        if prods.empty:
            st.info("Chưa tách được món nào cho phòng này.")
        else:
            clips_df = query_df("""
                SELECT clip_id, version, product, "start", "end", seg_no, rank, status, intro, deal,
                       why, flags, lufs_before, lufs_after, file, export_error, shop_choice
                FROM clips
                WHERE stream_id = %s
                ORDER BY product ASC, seg_no ASC,
                         CASE status WHEN 'dat' THEN 0 WHEN 'tam' THEN 1 ELSE 2 END,
                         rank ASC
            """, (sid,))
            for _, row in prods.iterrows():
                title = row["card_name"] or row["seg_name"] or row["product"]
                if row["status"] == "open":
                    st.markdown(f"### {row['product']} — {title} *(đang bán…)*")
                    continue
                price_txt = f" · **{int(row['sale_price']):,}đ**" if pd.notna(row["sale_price"]) and row["sale_price"] else ""
                with st.expander(f"{row['product']} — {title}{price_txt} ({row['status']}, v{row['version']})", expanded=True):
                    claims = row["claims"] if isinstance(row["claims"], list) else (json.loads(row["claims"]) if row["claims"] else [])
                    st.write(f"**Hãng:** {row['brand'] or '–'} | **Ngành:** {row['category'] or '–'} | "
                             f"**Giá gốc:** {int(row['list_price']):,}đ" if pd.notna(row["list_price"]) and row["list_price"] else
                             f"**Hãng:** {row['brand'] or '–'} | **Ngành:** {row['category'] or '–'}")
                    if claims:
                        st.write("**Công dụng:** " + "; ".join(claims))
                    if row["price_hint"]:
                        st.caption(f"Gợi ý giá: {row['price_hint']}")

                    mine = clips_df[(clips_df["product"] == row["product"]) & (clips_df["version"] == row["version"])]
                    if mine.empty:
                        st.caption("Chưa có clip highlight.")
                        continue
                    for seg_no, grp in mine.groupby("seg_no", sort=True):
                        st.markdown(f"**Lần bán {int(seg_no)}**")
                        for _, cl in grp.iterrows():
                            badge = STATUS_BADGE.get(cl["status"], cl["status"])
                            flags = cl["flags"] or []
                            flag_str = " ⚠ " + "; ".join(FLAG_VI.get(f, f) for f in flags) if flags else ""
                            col_info, col_vid, col_act = st.columns([3, 2, 1])
                            with col_info:
                                st.markdown(
                                    f"**[{badge}]** `{cl['clip_id']}` {fmt_mmss(cl['start'])}–{fmt_mmss(cl['end'])} "
                                    f"({cl['end'] - cl['start']:.0f}s, hạng {cl['rank']}){flag_str}"
                                )
                                if cl["why"]:
                                    st.caption(cl["why"])
                                if cl["export_error"]:
                                    st.error(f"Export error: {cl['export_error']}")
                            with col_vid:
                                if cl["file"]:
                                    fpath = common.DATA_DIR / cl["file"]
                                    if fpath.exists():
                                        st.video(str(fpath))
                                    else:
                                        st.caption(f"File missing: {cl['file']}")
                                else:
                                    st.caption("Đang xuất mp4…")
                            with col_act:
                                cur_choice = cl["shop_choice"] or ""
                                if st.button("Giữ", key=f"keep_{sid}_{cl['clip_id']}_{cl['version']}",
                                             type="primary" if cur_choice == "keep" else "secondary"):
                                    set_shop_choice(sid, cl["clip_id"], int(cl["version"]), "keep")
                                    st.rerun()
                                if st.button("Bỏ", key=f"drop_{sid}_{cl['clip_id']}_{cl['version']}",
                                             type="primary" if cur_choice == "drop" else "secondary"):
                                    set_shop_choice(sid, cl["clip_id"], int(cl["version"]), "drop")
                                    st.rerun()

    with tab_timeline:
        sents = query_df(
            'SELECT utt_id, "start", "end", COALESCE(phase_final, phase) AS phase, product, text, lag_s '
            'FROM sentences WHERE stream_id = %s ORDER BY "start" DESC LIMIT 150',
            (sid,),
        )
        if sents.empty:
            st.caption("Chưa có câu transcript.")
        else:
            sents = sents.iloc[::-1]
            for _, r in sents.iterrows():
                color = PHASE_COLOR.get(r["phase"] or "", "#444")
                prod_tag = f" `[{r['product']}]`" if r["product"] else ""
                st.markdown(
                    f"`{fmt_mmss(r['start'])}` <span style='color:{color};font-weight:bold'>"
                    f"{r['phase'] or '?'}</span>{prod_tag}: {r['text']}",
                    unsafe_allow_html=True,
                )


def page_cost_latency() -> None:
    st.header("Chi phí và độ trễ")
    cost_df = query_df("""
        SELECT job, provider, model, COUNT(*) AS calls,
               SUM(tokens_in) AS tokens_in, SUM(tokens_out) AS tokens_out,
               ROUND(SUM(COALESCE(cost_usd, 0))::numeric, 4) AS cost_usd,
               ROUND(AVG(seconds)::numeric, 2) AS avg_s,
               SUM(CASE WHEN error IS NOT NULL THEN 1 ELSE 0 END) AS errors
        FROM llm_calls
        GROUP BY job, provider, model
        ORDER BY cost_usd DESC
    """)
    st.subheader("Chi phí LLM theo job / model")
    if cost_df.empty:
        st.info("Chưa có lời gọi LLM nào trong `llm_calls`.")
    else:
        st.dataframe(cost_df, use_container_width=True, hide_index=True)

    st.subheader("Độ trễ J1 (lag_s) theo phòng")
    lag_df = query_df("""
        SELECT stream_id, COUNT(*) AS sentences,
               ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY lag_s)::numeric, 2) AS p50_s,
               ROUND(PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY lag_s)::numeric, 2) AS p95_s,
               ROUND(MAX(lag_s)::numeric, 2) AS max_s
        FROM sentences
        WHERE lag_s IS NOT NULL
        GROUP BY stream_id
    """)
    if not lag_df.empty:
        st.dataframe(lag_df, use_container_width=True, hide_index=True)

    st.subheader("Độ trễ từ lúc món đóng -> thẻ -> clip -> mp4 (giây)")
    pipe_lat = query_df("""
        SELECT p.stream_id, p.product, p.version,
               ROUND(EXTRACT(EPOCH FROM (ca.created_at - p.updated_at))::numeric, 1) AS card_after_close_s,
               ROUND(EXTRACT(EPOCH FROM (MIN(cl.created_at) - p.updated_at))::numeric, 1) AS clip_after_close_s,
               ROUND(EXTRACT(EPOCH FROM (MAX(cl.exported_at) - p.updated_at))::numeric, 1) AS mp4_after_close_s
        FROM products p
        LEFT JOIN cards ca ON ca.stream_id = p.stream_id AND ca.product = p.product AND ca.version = p.version
        LEFT JOIN clips cl ON cl.stream_id = p.stream_id AND cl.product = p.product AND cl.version = p.version
        WHERE p.status IN ('closed', 'final')
        GROUP BY p.stream_id, p.product, p.version, ca.created_at, p.updated_at
        ORDER BY p.updated_at DESC
        LIMIT 50
    """)
    if not pipe_lat.empty:
        st.dataframe(pipe_lat, use_container_width=True, hide_index=True)


def main() -> None:
    st.sidebar.title("LiveClip-VN")
    page = st.sidebar.radio("Trang", ["Phòng đang chạy", "Một phòng", "Chi phí và độ trễ"])
    auto_refresh = st.sidebar.checkbox("Tự làm mới mỗi 5 giây", value=False)
    if st.sidebar.button("Làm mới ngay"):
        st.rerun()

    try:
        if page == "Phòng đang chạy":
            page_active_rooms()
        elif page == "Một phòng":
            page_room_detail()
        else:
            page_cost_latency()
    except Exception as ex:  # noqa: BLE001
        st.error(f"Database connection or query error: {ex}")

    if auto_refresh:
        time.sleep(5)
        st.rerun()


if __name__ == "__main__":
    main()
