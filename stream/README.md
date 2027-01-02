# LiveClip-VN Online Streaming Pipeline (`stream/`)

Triển khai theo **[ke_hoach_khung_v2.md](ke_hoach_khung_v2.md)** (Kafka KRaft + 4 job PySpark Structured Streaming + Export Worker + Postgres 16 + Streamlit Dashboard + Airflow + Docker). Không dùng RAG và VLM.

## 1. Cấu trúc thư mục

| File | Mốc | Vai trò |
|---|---|---|
| `model/phase.py` (`load_models`, `predict_rows`) | M0.1 | Nạp 5 model PhoBERT một lần để dùng lại trong Spark worker |
| `llm/segment.py` (`SegState`, `run_chunk`, `resplit_product`) | M0.2 | Tách món từng khúc 300s có trạng thái + soát món dài > 240s |
| `pipeline/product_result.py` (`build_product`) | M0.3 | Dựng dòng sản phẩm + clip dùng chung giữa offline & J3 |
| `highlight/hau_ky.py` (`merge_clip_parts`) | M0.4 | Hậu kỳ hỗ trợ nguồn video mảnh 5 phút (`parts.csv`) + `LIVECLIP_TARGET_LUFS` |
| `llm/providers.py` (`google` + env secret overrides) | M0.5 | Gọi thẳng Gemini API (Tier 1) + mount secret read-only trong Docker |
| `docker/compose.yml`, `docker/spark.Dockerfile`, `docker/app.Dockerfile` | M1 | Toàn bộ service Docker (ghim phiên bản) |
| `stream/sql/schema.sql`, `stream/common.py`, `stream/init_topics.py`, `stream/replay.py` | M1 | 8 bảng Postgres (+ `raw_events`), 9 topic Kafka (6 partition, 7 ngày), phát lại phiên |
| `stream/jobs/j1_phase.py` | M2 | Spark J1: gom ngữ cảnh ±2 câu (timeout 20s / `end`), PhoBERT 3 nhóm × 5 model |
| `stream/llm_gate.py`, `stream/jobs/j2_segment.py` | M3 | Lớp gọi LLM dùng chung (trần đồng thời, ưu tiên, circuit breaker fallback, cache) + Spark J2 tách món |
| `stream/jobs/j3_product.py`, `stream/export_worker.py`, `stream/dashboard.py` | M4 | Spark J3 (LightGBM + thẻ món + chấm clip `clip_j2` minimal), worker ffmpeg xuất mp4, Dashboard Streamlit 3 trang |
| `stream/jobs/j4_stats.py`, `stream/session_report.py`, `airflow/dags/*.py` | M5 | Spark J4 (`room_stats` 1 phút / trượt 5 phút), xuất báo cáo cuối phiên, DAG Airflow `online_session` (8/12, image `docker/airflow.Dockerfile`; `stream/airflow_trigger.py` tự gọi khi phòng kết thúc) |
| `stream/registry.py` | 8/12 | Xem / thêm / bật dòng `model_registry` (DAG train ghi model ứng viên ở trạng thái tắt, người bật) |
| `stream/load_test.py` | M6 | Đo tải 1 / 3 / 5 / 10 phòng song song + ước lượng số máy cho 100 phòng |
| `stream/features.py` | 2/1 | Khai báo các tính năng bật tắt theo từng phòng trên form "Mở phòng" |
| `collect/collect_live.py --kafka`, `stream/asr_worker.py` | M7 | Đẩy sự kiện TikTok Live vào Kafka + ASR trực tiếp bằng Gipformer (CPU) |

## 2. Chạy kiểm thử không cần mạng / Kafka / Spark

```bash
.venv/Scripts/python.exe stream/test_m0.py
.venv/Scripts/python.exe stream/test_m1.py
.venv/Scripts/python.exe stream/test_m2.py
.venv/Scripts/python.exe stream/test_m3.py
.venv/Scripts/python.exe stream/test_m4.py
.venv/Scripts/python.exe stream/test_m5.py
.venv/Scripts/python.exe stream/test_m6_m7.py
.venv/Scripts/python.exe stream/test_pg_down.py
.venv/Scripts/python.exe stream/test_asr_launcher.py
.venv/Scripts/python.exe stream/test_claim_sources.py
.venv/Scripts/python.exe stream/test_llm_cost.py
.venv/Scripts/python.exe stream/test_registry.py
.venv/Scripts/python.exe stream/test_khai_mon.py   # khai món trong đoạn (18/12): câu trả lời LLM viết sẵn, 0 lượt gọi
.venv/Scripts/python.exe stream/test_cong_tac.py   # công tắc theo từng phòng (2/1): hai phòng cùng lúc, một bật một tắt
.venv/Scripts/python.exe airflow/test_dags.py   # 2 DAG: render lệnh như Airflow, bash -n, argparse của từng script
.venv/Scripts/python.exe llm/test_providers.py
docker exec liveclip-spark python3 /app/src/stream/test_j4_rooms.py   # cần pyspark: chạy trong container Spark
```

Postgres tắt (2/12): `get_pg_conn` có timeout kết nối `PG_CONNECT_TIMEOUT` (mặc định 3 giây mỗi địa chỉ). Dòng
`model_registry` đọc được, hay đường lùi `DEFAULT_REGISTRY`, nhớ `LIVECLIP_REGISTRY_TTL` giây (mặc định 60). `llm_gate`
ghi `llm_calls` hỏng thì 30 giây sau mới thử ghi lại. Trước đó, Postgres tắt làm mỗi lần kết nối trên Windows chờ
~260 giây: J3 treo vài phút mỗi món và `test_m4.py` treo khi Docker chưa bật. Đổi cấu hình bằng SQL có hiệu lực sau
tối đa 60 giây.

Ba lỗi Tân gặp khi chạy thật 29–30/11 (sửa 2/12):

- **ASR / HLS của phòng live tắt êm** (phòng Olay: TikTok cắt kết nối riêng của worker, worker thoát mã 0, không ai bật
  lại, mất lời host tới khi phòng nối sang `_p2`). `asr_launcher.py` giờ bật lại tiến trình nào thoát trước sự kiện
  `end`: chờ 5 giây, sau mỗi lần chết nhanh (< 30 giây) chờ gấp đôi tới 60 giây, 10 lần chết nhanh liền thì thôi.
  Worker bật lại đánh số câu tiếp (`--seq-file`, `data/stream/logs/asr_<phiên>.seq.json`), không đè `s0001…` của
  phòng; giờ câu vẫn đúng vì worker mới đọc lại đồng hồ so với `t0` (dùng `ffmpeg -reconnect` thì mất đoạn hở khỏi
  đồng hồ, câu sau bị ghi sớm). HLS bật lại thì nối vào playlist cũ (`append_list`, có `#EXT-X-DISCONTINUITY`). Lỗi
  ffmpeg của worker giờ vào log `asr_<phiên>.log` (trước bị nuốt), kèm mã thoát ở dòng `Finished`.
- **J4 bỏ số của phòng mở sau một phòng dài**: `t` là giây tính từ lúc mở phòng, Spark chỉ có một watermark cho cả
  query, nên sau phòng 6,4 giờ mọi tin của phòng mới bị coi là trễ. Bỏ watermark (state ~6 dòng mỗi phòng-phút, vài
  KB, `reset.sh` xoá), đổi checkpoint sang `j4_stats_1m_v2` / `_5m_v2` vì checkpoint cũ giữ watermark kẹt.
  `test_j4_rooms.py` chạy chính `parse_events` + `agg_window` của J4 trên Spark: có watermark cũ thì phòng B mất hết
  dòng, bản hiện tại giữ đủ.
- **CRLF trên Windows** (`core.autocrlf=true` làm hỏng `run_spark_jobs.sh` và model LightGBM): `.gitattributes` giữ LF
  cho `*.sh`, `*.Dockerfile`, `model/stack_g3.txt`. Máy đã clone trước đó: xoá các file này rồi `git checkout -- <file>`.
- **RAM Spark** 7G → 9G trong `docker/compose.yml` (lần chạy 6,4 giờ lên 8,1 GiB).
- **Salt**: container `api` nhận `LIVECLIP_SALT` từ `docker/.env`; trống thì đọc `collect/.salt` (repo mount chỉ đọc nên
  file phải có sẵn, thiếu thì báo rõ thay vì lỗi Read-only). Salt gửi riêng trong nhóm, không lên git.
- **`providers.env_file_path` không tạo thư mục** khoá proxy (thư mục secrets chỉ đọc mà chưa có khoá): giờ tạo, và
  `kaggle b auth` hỏng thì thông báo kèm lý do.

**Câu nguồn cho công dụng (2/12):** J3 chạy `llm/claim_source.py` trên thẻ món (trùng chữ, không gọi LLM), lưu vào cột
mới `cards.claim_sources` (`{claim, ok, t, text}`). Postgres cũ tự thêm cột ở lần ghi/đọc đầu (`common.SCHEMA_UPDATES`).
Trang web: mỗi công dụng có mốc giờ, bấm để nhảy tới câu host nói; công dụng không thấy trong lời host gắn nhãn
"nghe lại" (khoảng một nửa là ý đúng mà chữ ASR méo, nên không ghi là "bịa"). Bảng tải về có cột "Công dụng cần nghe lại".

**Câu báo giá (8/12):** J3 và `pipeline/run_session.py` tìm câu host LLM trích cho giá (`sale_quote`, thẻ v7) trong
lời host của món (`product_result.check_card`, `card.quote_line`, không gọi LLM): thấy thì lưu mốc giờ, trang web có
nút bấm nghe; không thấy thì giữ giá, gắn "nghe lại". Cột mới của `cards`: `sale_quote`, `sale_quote_ok`,
`sale_quote_t`, `prices` (Postgres cũ tự thêm). Món không có giá chắc thì trang hiện `price_hint`.

**Tiền LLM (8/12):** trước 8/12 `llm_gate` tính tiền theo bảng giá riêng, để Gemini 3 Flash 0,15/0,60 USD mỗi triệu
token (vào/ra) trong khi proxy Kaggle tính 0,50/3,00. Vì vậy `llm_calls.cost_usd`, ô "chi phí LLM" trên trang web và
trang chi phí của Streamlit thấp khoảng 4 lần ở mọi lần chạy trước đó. Từ 8/12 gate ghi đúng số tiền proxy báo
(`usage.cost`). Số cũ kiểm và sửa bằng `stream/llm_cost.py`: bộ đệm `data/stream/llm_cache` (J2/J3 chạy `--cache`) giữ
nguyên câu trả lời kèm tiền proxy tính, ghép với từng dòng `llm_calls` theo (khâu, token vào, token ra).

```bash
# máy chạy Docker: xuất llm_calls và nén bộ đệm (PowerShell, ở thư mục repo)
docker exec liveclip-postgres psql -U liveclip -d liveclip -c "\copy (SELECT * FROM llm_calls ORDER BY id) TO '/tmp/llm_calls.csv' WITH CSV HEADER"
docker cp liveclip-postgres:/tmp/llm_calls.csv llm_calls.csv
Compress-Archive -Path data\stream\llm_cache -DestinationPath llm_cache.zip
# so tiền đã ghi với tiền proxy tính, theo từng khâu
.venv/Scripts/python.exe stream/llm_cost.py check --calls llm_calls.csv --cache llm_cache.zip --stream-id <phòng>
# đọc thẳng Postgres đang chạy, ghi báo cáo ra file (DAG online_session làm bước này cho phòng của nó)
.venv/Scripts/python.exe stream/llm_cost.py check --pg-dsn postgresql://liveclip:liveclip@localhost:15432/liveclip --cache data/stream/llm_cache --stream-id <phòng> --out llm_cost.txt
# llm_calls đã bị reset.sh xoá: chỉ dùng bộ đệm, chọn file theo giờ ghi (giờ máy tạo zip)
.venv/Scripts/python.exe stream/llm_cost.py check --cache llm_cache.zip --from "2026-11-29 18:49" --to "2026-11-30 01:14"
# sửa số cũ trong Postgres để trang web hiện đúng (bỏ --apply để xem trước)
.venv/Scripts/python.exe stream/llm_cost.py fix --pg-dsn postgresql://liveclip:liveclip@localhost:15432/liveclip --cache data/stream/llm_cache --apply
```

Bộ đệm LLM (27–28/11, 314 lượt): proxy tính 1,70 USD, bảng cũ ghi 0,39. Tách món có lượt proxy tính thấp hơn
token × giá niêm yết (giảm giá đầu vào lặp lại), nên `fix` ưu tiên số trong bộ đệm, không có mới tính theo bảng.

### Kết quả kiểm chứng offline trên `tt_prettyskin.vietnam_20261027_0922` (27/11)

- **M0.1 (`load_models` + `predict_rows`)**: lệch tối đa `0.000005` (≤ 1e-4) so với `phobert.jsonl` offline.
- **M0.3 (`product_result.build_product`)**: `bang.csv` khớp SHA256 100% với bản offline trước khi tách.
- **M1 (`replay.py`)**: 1.972 tin (939 câu, 59 comment, 862 viewers, 110 shop_events, 2 session events), `t` không giảm, `seq` liên tục 1..1972.
- **M2 (`j1_phase.py`)**: `max_diff = 0.000000` so với `phobert.jsonl` offline.
- **M3 (`j2_segment.py`)**: khớp 758/758 (**100.0%**) câu có món so với `tach_mon.json` offline, 15 món, mọi món đều có đúng 1 `open` và ≥ 1 `close`/`final`.
- **M4 (`j3_product.py`)**: khớp **15/15** món (87 clip) so với `clips.csv` offline.
- **M5 (`j4_stats.py` + Airflow)**: khớp 42/42 phút có comment của `prettyskin_0922`, cả 4 DAG qua kiểm tra cú pháp (8/12: thật ra image Airflow gốc không có thư viện nào script cần, nên chưa task nào chạy được; viết lại thành 2 DAG, xem mục "Airflow (8/12)").

## 3. Chạy bằng Docker Compose

1. Chuẩn bị file môi trường và thư mục chứa secret (ngoài git):
   - Chép `docker/.env.example` thành `docker/.env`.
   - Đặt file khoá API vào thư mục trỏ bởi `LIVECLIP_SECRETS_DIR` (mặc định `data/.secrets/`, đã nằm trong `.gitignore`).
2. Khởi chạy hạ tầng lõi (Kafka + Kafka UI + Postgres):

```bash
docker compose -f docker/compose.yml up -d kafka kafka-ui postgres
```

3. Bật cả stack (topic do `spark` tạo lúc khởi động, `run_spark_jobs.sh` → `init_topics.py`; đợi 4 dòng `Started`
   trong `docker logs liveclip-spark`) rồi phát lại thử `prettyskin_0922`. ×60 chỉ để kiểm kết quả, J1 không theo
   kịp nên pha ra trễ; demo dùng `--speed 5`:

```bash
docker compose -f docker/compose.yml up -d
docker compose -f docker/compose.yml exec ingest python3 /app/src/stream/replay.py --sessions tt_prettyskin.vietnam_20261027_0922 --speed 60
```

4. Các giao diện (cổng host mặc định; trùng cổng thì đổi trong `docker/.env`):
   - Kafka UI: `http://localhost:8088`
   - Spark UI: `http://localhost:4040`
   - Dashboard Streamlit: `http://localhost:8501`
   - Airflow UI: `http://localhost:8081`
   - Kafka từ máy host: `localhost:9092`; Postgres: `localhost:5432`
5. Trong Git Bash, `docker exec ... /app/src/...` phải đặt `MSYS_NO_PATHCONV=1`, không thì đường dẫn bị đổi thành `C:/Program Files/Git/app/...`.
6. So với bản offline: `docker exec -e POSTGRES_DSN=postgresql://liveclip:liveclip@postgres:5432/liveclip liveclip-ingest python3 /app/src/stream/so_offline.py --session <phiên> --offline data/pipeline/<thư mục run_session.py>` → `data/stream/so_offline_<phiên>.md`.
7. Khai món trong đoạn (18/12, mặc định tắt): đặt `LIVECLIP_ITEMIZE=1` trong `docker/.env` rồi tạo lại container
   `spark`, hoặc bật cho từng phòng trên trang web (mục "Bật tắt tính năng theo từng phòng"). Khi đó J3 gọi thêm một lượt Gemini cho mỗi món (`llm/khai_mon.py`, prompt `khai_v6`, job `itemize` trong
   `llm_calls`). Lượt này liệt kê những thứ host bán trong đoạn của món (món chính, món riêng, biến thể, combo, quà
   tặng), kèm câu bắt đầu và lời host, rồi lưu vào `cards.items`. Báo cáo HTML hiện danh sách này dưới thẻ món
   ("Đoạn này host còn bán / nhắc") khi có từ 2 mục trở lên hoặc có một món riêng.
   - Trang phòng live cũng hiện (25/12): món riêng nằm ngay trên thẻ món ("Đoạn này host còn bán"), bấm mốc giờ để tua tới;
     biến thể, combo, quà tặng xếp gọn bên dưới.
   - Lượt này không làm tách món tốt hơn: F1 giữ nguyên. Nó làm lỗi gộp lộ ra trên báo cáo.
   - Tập kiểm tra giữ riêng: 4/5 món bị gộp được khai đúng tên, với mốc trong quãng thật ±30 giây (chỉ tên đoạn: 1/5).
     Trung bình 2,33 mục mỗi món đoán, 7% mục thừa.
   - Tập phát triển: 12/19 món (chỉ tên đoạn: 2/19).
   - Tốn khoảng 0,0015 USD mỗi món.
   - Mặc định tắt vì thêm một lượt gọi mỗi món, dùng chung provider với thẻ món (`LIVECLIP_ITEMIZE_PROVIDER`
     trống thì theo `LIVECLIP_CARD_PROVIDER`).
   - Phòng live thật `tt_cool.coolmate_20261221_0345` (15 phút): 3 món, 3 lượt khai, 0 lỗi, 0,006 USD. Báo cáo hiện mục
     này ở 2 món; đoạn set bộ có thêm "áo khoác gió mã 3" host bán lẻ ngay trong đoạn.
   - Lỗi hay câu trả lời hỏng thì món chỉ không có danh sách; thẻ và clip không đổi.
8. Chấm clip bản `clip_j4` (24/12, mặc định tắt): đặt `LIVECLIP_CLIP_PROMPT=clip_j4` trong `docker/.env` rồi tạo lại
   container `spark`. Vẫn một lượt Gemini mỗi clip như `clip_j2`, thêm hai chỗ (`highlight/README.md`, mục "Chấm clip
   bản clip_j4"): gắn nhãn "có cảnh thử món" trên trang và báo cáo, và chỉ trừ điểm câu lạc đề khi model pha cũng xếp
   câu đó vào nhóm KHAC.
   - Bản `clip_j5` (25/12, cũng mặc định tắt): đặt `LIVECLIP_CLIP_PROMPT=clip_j5`. Cùng câu hỏi với `clip_j4`, nhưng tính một
     điểm trên 100, xếp clip Đạt trước Tạm rồi theo điểm, và ghi rõ từng mục trên trang (`highlight/README.md`, mục "Điểm clip trên 100").
9. Gemini đọc thêm pha (25/12, mặc định tắt): đặt `LIVECLIP_PHASE_LLM=1` trong `docker/.env` rồi tạo lại container
   `spark`. Khi một món bán xong, J3 nhờ Gemini đọc pha của các câu tới lúc đó, mỗi lượt 40 câu (`model/doc_pha.py`, job
   `phase_read` trong `llm_calls`), rồi LightGBM ghép với PhoBERT (`model/stack_g3_gem.*`).
   - Tập kiểm tra giữ riêng: macro-F1 3 nhóm 0,815 → 0,84 (3 lần đọc: 0,842; 0,839; 0,841). Số đầy đủ ở `model/README.md`.
   - Chỉ nhãn pha của câu đổi. Thẻ món và clip giữ nguyên, vì công thức chọn clip không tốt lên theo pha mới.
   - Chạy song song với thẻ và chấm clip; khúc đã đọc không hỏi lại. Tốn khoảng 0,06 USD mỗi 1.000 câu.
   - Lượt gọi lỗi thì câu giữ pha của model thường. `LIVECLIP_PHASE_LLM_PROVIDER` trống thì theo thẻ món.
   - Test: `stream/test_pha_gemini.py`.
   - Phòng live thật `tt_cerave.vietnam_official_20261225_1423` (25 phút), bật cùng lúc `clip_j5`, khai món, dấu câu và
     J3 xử lý 4 món song song: 238/238 câu có pha, 7 món, 17 clip (9 Đạt, 8 Tạm) xuất đủ, 51 lượt gọi AI 0 lỗi, 0,19 USD
     (riêng đọc pha 0,016 USD). Câu nói xong đến lúc có pha: trung vị 12 giây; phát hiện món đến lúc có thẻ: trung vị
     22 giây; hết phòng đến video cuối: 110 giây. Phòng này không có nhãn người nên chỉ cho biết hệ thống chạy ổn, không
     cho biết độ chính xác.
10. Danh mục sản phẩm của shop (26/12, hai bước từ 2/1, mặc định tắt): nạp một lần cho mỗi kênh, các phiên sau của kênh
    dùng lại. Đặt `LIVECLIP_CATALOG=1` trong `docker/.env` rồi tạo lại container `spark`, hoặc bật cho từng phòng trên trang
    web (mục "Bật tắt tính năng theo từng phòng"). Khi đó J3 làm thẻ như thường, rồi hỏi riêng xem món đó có trong danh mục
    của shop không (`llm/danh_muc.py`). Kết quả lưu ở `cards.catalog`.
    - Nạp: `python stream/shop_catalog.py load products.csv --channel <kênh>` (CSV hay JSON, cột `product_id, title, brand,
      price, original_price`). Xem lại: `python stream/shop_catalog.py show --channel <kênh>`.
      Danh sách do shop đưa; hệ thống không tự lấy dữ liệu từ TikTok.
    - Bảng `shop_products` giữ cả giá đang bán và giá gốc trên trang shop, chỉ để tham khảo. LLM không thấy hai giá này,
      vì giá chốt trong live thường khác.
    - Shop đăng một món nhiều lần để chạy khuyến mãi thì chỉ gửi một dòng; các dung tích của một sản phẩm cũng chung một dòng.
      Combo (tên bắt đầu bằng combo, bộ, set, cặp) là một dòng riêng, giữ nguyên tên.
    - Từng bước, sau khi có thẻ:
      1. Danh mục từ 40 dòng trở xuống thì gửi hết. Dài hơn thì lấy 40 dòng gần tên trên thẻ nhất: BM25, cụm 2–4 ký tự
         (TF-IDF) và e5-small, trộn bằng RRF. Phần quà tặng trong tên không dùng để tìm.
      2. Hỏi LLM: trong các dòng này có món đó không. Chỉ chọn khi host có nói một đặc điểm riêng của dòng đó; không thì trả
         lời "không có" và thẻ giữ tên theo lời host.
      3. Câu trên trả lời "không có" thì hỏi thêm một câu để gợi ý tối đa 3 dòng. Gợi ý không tự đổi tên.
      4. Code kiểm số dòng và dung tích; host nói dung tích mà dòng đó không có thì coi như "không có".
      5. Đối chiếu với món TikTok đang ghim lúc host bán (khi danh mục có mã sản phẩm): chỉ báo cho shop, không đổi tên.
         Ghim treo sẵn từ hơn 60 giây trước khi host chuyển sang món này thì bỏ qua.
    - Trang phòng live và báo cáo ghi rõ tên nào theo danh mục, tên nào theo lời host. Shop bấm "Không phải món này" để quay
      về tên theo lời host, hay bấm một gợi ý để lấy tên đó. Lựa chọn lưu ở bảng `name_choices`, áp cho cả các bản sau của món.
    - Thẻ và câu hỏi chấm clip không thấy danh mục, nên bật hay tắt thì hai phần này vẫn như nhau.
    - Danh mục trên 40 dòng cần model `intfloat/multilingual-e5-small` (khoảng 0,5 GB, thêm khoảng 0,9 GB RAM) để ở
      `data/models/multilingual-e5-small`, hoặc trỏ bằng `LIVECLIP_E5_DIR`. Không có model thì vẫn chạy, tìm bằng hai bảng còn
      lại. Tải: `hf download intfloat/multilingual-e5-small --local-dir data/models/multilingual-e5-small`.
    - Số đo (2/1), ba shop có danh mục đủ món (CeraVe, Cocoon, Lemonade), 62 món của các phiên cũ, mỗi món hỏi 5 lượt. Các món
      này cũng dùng khi chọn câu hỏi, nên đây là số kiểm code, chưa phải số trên shop mới:

      | | Danh mục có món đó | Danh mục thiếu món đó |
      |---|---|---|
      | Đổi đúng tên | 78% | - |
      | Giữ tên theo lời host, gợi ý có món đúng | 17% | - |
      | Giữ tên theo lời host, không gợi ý | 4% | 89% |
      | Giữ tên theo lời host, gợi ý thừa | - | 5% |
      | Đổi sang bản khác của cùng món (chai và túi refill) | - | 6% |
      | Đổi sang món khác | 1/310 lượt | 0/310 lượt |

    - Phát lại phiên cũ của ba shop qua cả hệ thống (×5, bốn lượt, 370 lượt gọi 0 lỗi): 35 món cuối cùng thì 29 món lấy đúng
      tên trong danh mục, 5 món giữ tên theo lời host và có gợi ý đúng, 1 món không có gợi ý. Thêm khoảng 0,05 USD mỗi giờ
      live (6–9% tiền LLM của phòng), mỗi lượt hỏi khoảng 1 giây.
    - Danh mục thiếu nhiều món thì ít tác dụng và dễ nhầm hơn, nên nạp đủ món của shop trước khi bật.
    - RAM container `spark` lên 8,35 trên 9 GB khi chạy hai phòng cùng lúc và có nạp model tìm kiếm.
    - Không có danh mục, tắt, hay LLM lỗi thì thẻ giữ tên theo lời host. Test: `stream/test_shop_catalog.py`,
      `stream/test_keep_card.py`.
11. Chạy lại từ đầu một phiên: `bash stream/reset.sh` (dừng `spark`, xoá `data/stream/checkpoints`, xoá các topic `live.*`, `TRUNCATE` các bảng kết quả trừ `model_registry`, bật lại `spark`), đợi 4 job in `Started` rồi replay. Cache LLM ở `data/stream/llm_cache` giữ lại để khỏi gọi lại.

### Chạy thật trong Docker (27/11, prettyskin_0922 ×60)

- Pha J1: 939/939 câu, lệch xác suất so với `phobert.jsonl` ≤ 0,00001.
- **Tốc độ J1 (đo 27/11 tối):** PhoBERT 5 model trên CPU máy này ~1,1 câu/giây (8 luồng; 4 luồng 0,8, 16 luồng 0,8; host và container như nhau: một lượt 1 model 32 câu × 256 token mất ~8 giây). int8 động nhanh 1,6 lần nhưng đổi nhãn 12/96 câu: không dùng. Live thật cần ~0,13 câu/giây mỗi phòng, nên một máy theo kịp ~5–8 phòng.
- J1 giờ chạy PhoBERT trong process driver (`foreachBatch`), nạp model một lần; bước stateful chỉ gom câu + ngữ cảnh ±2 câu (dòng `pending`). Trước đó model nằm trong worker của `applyInPandasWithState` và bị nạp lại mỗi micro-batch. `maxOffsetsPerTrigger` 120 (`J1_MAX_OFFSETS`), `J1_THREADS` 8.
- **Tăng tốc 25/12:** J1 cho PhoBERT đọc mỗi lượt 8 câu thay vì 64. Một câu dài làm cả lượt phải dài theo, nên lượt nhỏ
  nhanh hơn: 48 câu, 5 model, 8 luồng từ 2,0 lên 2,9 câu/giây; 48/48 câu giữ nguyên nhãn, xác suất lệch dưới 0,000001.
  J3 xử lý 4 món cùng lúc (`J3_WORKERS`, đặt 1 là như cũ), và bỏ qua phiên bản món đã bị thay ngay trong cùng một lô.
  Trước đó J3 làm từng món một nên món sau phải chờ món trước, dù mỗi thẻ chỉ mất khoảng 7 giây gọi LLM.
- **Giữ thẻ lúc hết phòng (29/12):** hết phòng, J2 gộp các đoạn dưới `min_run` giây vào món bên cạnh nên đoạn của vài món xê dịch mấy câu, và J3
  hỏi LLM lại thẻ của các món đó (8/30 lượt trong một phòng 30 phút). Nay J3 giữ thẻ đã làm trong live khi ít nhất 2/3 số câu còn trùng, câu thêm
  vào hay bớt đi không nói tới tiền, và câu trích giá của thẻ vẫn còn trong đoạn; thiếu một điều thì hỏi lại như cũ. Các bước kiểm bằng code chạy lại trên
  đoạn mới. J3 khởi động lại giữa phòng thì hỏi lại. Test: `stream/test_keep_card.py`.
- **Tốc độ phát lại khi demo: ×5.** Đo trên 20 phút đầu prettyskin: trễ pha trung vị 22 giây, p90 27 giây, xong cùng lúc phát lại. ×10 không theo kịp (cần 1,3 câu/giây; trễ trung vị ~100 giây, tối đa 213 giây). Đo lại: `bash stream/reset.sh` rồi `replay.py --speed 5 --end 1200`, đọc `sentences.lag_s`.
- Đo tốc độ PhoBERT không cần Kafka: `load_test.py --offline-bench --copies 1 --sample 96 --threads 4 8 12 16`.
- Tách món J2: 17 món (offline 15: tách combo m01 thành 2, thêm kem đêm Retinal), 89,6% câu cùng món.
- Thẻ + clip J3: giá bán khớp ở mọi món hai bên đều có giá (trừ món bị tách), 90 clip (offline 87), 68 clip trùng ±5 giây.
- LLM: proxy Kaggle, ~0,11 USD (tách món lấy từ cache). Export mp4 chạy, dashboard hiện thẻ + clip + nút Giữ/Bỏ.

### Dùng image có sẵn thay vì build (máy khác, 27/11)

Image build sẵn nằm trên Drive `gdrive:LiveClip/docker/`: `liveclip-spark-20261127.tar.gz` (Spark + torch CPU + PySpark) và
`liveclip-app-20261128.tar.gz` (export, ingest, dashboard, api dùng chung; bản 20261127 chưa có FastAPI). Image chỉ có Python và thư viện: code, dữ liệu,
trọng số PhoBERT và khoá đều gắn vào lúc chạy, nên máy mới vẫn cần:

- repo (`git pull`);
- `data/.cache/gdrive_LiveClip_raw/<phiên>/` của phiên muốn phát lại, `data/phase_runs/20261125_0105/runs/g3oof_f*/model` (1,3 GB), `model/stack_g3.*`;
- `data/.secrets/` (khoá proxy Kaggle, token, `rclone.conf`) và `docker/.env` (chép từ `.env.example`, sửa cổng nếu trùng).
  `rclone.conf` gửi riêng, không lên git; từ 9/12 token không hết hạn theo
  tuần.

```bash
rclone copy gdrive:LiveClip/docker/ data/.cache/docker_images/
docker load -i data/.cache/docker_images/liveclip-spark-20261127.tar.gz
docker load -i data/.cache/docker_images/liveclip-app-20261128.tar.gz
docker load -i data/.cache/docker_images/liveclip-airflow-20261208.tar.gz
docker compose -f docker/compose.yml up -d kafka kafka-ui postgres ingest export dashboard api spark airflow
```

Compose thấy image `liveclip-spark:20261127`, `liveclip-app:20261128`, `liveclip-airflow:20261208` đã có nên không build.
Provider LLM trong `docker/.env` nên đặt `kaggleN` (N = 2–6, có `kaggle_N_token.txt` trong thư mục secret): `kaggle`
(tài khoản 1) chỉ đọc khoá proxy có sẵn trong `kaggle_benchmarks.env`, không tự làm mới được. Sửa Dockerfile hay
`requirements` thì build lại (`docker compose -f docker/compose.yml build`) và đổi `LIVECLIP_IMAGE_TAG` trong `docker/.env`.

## Airflow (8/12)

Airflow chỉ điều phối quanh luồng; job Spark và worker vẫn chạy liên tục như service. Trước 8/12 có 4 DAG dùng image
`apache/airflow` gốc: image đó không có `kafka-python`, `psycopg`, `lightgbm`, `kaggle`, `rclone`, nên không task nào
chạy được (chỉ mới qua kiểm cú pháp). Nay còn 2 DAG, chạy bằng image riêng `liveclip-airflow:20261208`
(`docker/airflow.Dockerfile`: Airflow + venv `/opt/liveclip` cùng bản thư viện với image app; task gọi `$LC_PY`).
Code gắn chỉ đọc, `data/` gắn ghi được. Container chạy bằng root như các container khác (8/12: user `airflow` của image không ghi được
`data/stream/report/`, vì thư mục do container root tạo có quyền 755); dựng lại container thì mất lịch sử run trên UI
(DB sqlite nằm trong container), báo cáo trong `data/` vẫn còn. Bước đẩy Drive chép `rclone.conf` ra `/tmp` để rclone
ghi được token mới (thư mục secret chỉ đọc). Bỏ `offline_ingest` (quay đã dừng; ghép mảnh + ASR chạy tay theo phiên) và
`offline_eval_llm` (chọn prompt trên train là việc nghiên cứu, mỗi lần chạy khác lệnh, đã chạy tay và ghi số ở
`llm/README.md`).

| DAG | Khi nào | Làm gì | Ra |
|---|---|---|---|
| `online_session` | tự động khi phòng kết thúc (`airflow_trigger.py`, `replay` = false), hoặc bấm tay theo `stream_id` | kiểm Kafka/Postgres → phát lại phiên với mã phòng mới `<phiên>__af<giờ chạy>` (bỏ qua nếu `replay` = false: phòng live / file mở từ web) → chờ phiên kết thúc, mọi món `final`, mọi clip xuất xong → báo cáo → kiểm tiền LLM của phòng → (tuỳ chọn) đẩy Drive | `data/stream/report/<mã phòng>/`: `bang.md`, `bang.csv`, `clips.csv`, `llm_cost.txt`, `airflow_run.json` |
| `offline_train_phase` (không thuộc bản chính thức, xem `DANH_SACH_FILE_CHINH_THUC.md` nhóm D; 11/12 dời sang `airflow/phu_luc/`, Airflow không nạp: muốn chạy thì chép lại vào `airflow/dags/` rồi restart `airflow`) | bấm tay khi nhãn đổi | `xuat_processed.py` → `phase.py prepare/regroup/pack` (chia như báo cáo) → `kaggle_run.py run --models` (5 PhoBERT bỏ shop, Kaggle T4) → `stack.py cv` (chỉ train + dev) → `stack.py save --out` → `registry.py add` 2 dòng **tắt** | `data/phase_runs/af_<giờ>/`; dòng `phase_g3`, `stack_g3` mới trong `model_registry` |

DAG train không đụng model đang chạy (`model/stack_g3.*`, dòng đang bật) và không chấm test (số test của báo cáo đọc
một lần 25/11; lần train lại xét bằng CV trên train). Bật model mới (cả hai cùng lúc, vì LightGBM học trên xác suất của
chính 5 PhoBERT đó) rồi khởi động lại Spark để J1/J3 nạp file mới:

```bash
.venv/Scripts/python.exe stream/registry.py --pg-dsn postgresql://liveclip:liveclip@localhost:15432/liveclip list
.venv/Scripts/python.exe stream/registry.py --pg-dsn postgresql://liveclip:liveclip@localhost:15432/liveclip activate --name phase_g3 --version phobert_g3x5@af_<giờ>
.venv/Scripts/python.exe stream/registry.py --pg-dsn postgresql://liveclip:liveclip@localhost:15432/liveclip activate --name stack_g3 --version stackF50@af_<giờ>
docker compose -f docker/compose.yml restart spark
```

**Tự chạy khi phòng kết thúc (8/12).** Container `airflow` chạy thêm `stream/airflow_trigger.py` (nhật ký
`data/stream/logs/airflow_trigger.log`): nghe topic `live.sessions`, thấy sự kiện `end` thì gọi
`airflow dags trigger online_session` với `replay` = false và run id `room_end__<mã phòng>`, nên mỗi phòng chỉ một lần
(Airflow từ chối run id trùng; gọi lỗi thì thử lại 15 giây một lần, tối đa 20 lần). Sự kiện `end` đến từ `replay.py`,
`file_room.py` và `collect_live.py` (phòng live mỗi phần `_pN` có `end` riêng, nên mỗi phần một báo cáo). Phòng có mã
chứa `__af` (do chính DAG phát lại) bị bỏ qua, vì lần chạy bấm tay đó đã tự chờ và làm báo cáo. Biến trong
`docker/.env`:

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `LIVECLIP_AUTO_REPORT` | 1 | 0 = tắt tự gọi DAG |
| `LIVECLIP_AUTO_PUSH_DRIVE` | 0 | 1 = lần gọi tự động đẩy báo cáo + clip lên `gdrive:LiveClip/online/<mã phòng>/` (cần `rclone.conf` trong thư mục secret) |
| `LIVECLIP_AUTO_PUSH_VIDEO` | 1 | Khi `LIVECLIP_AUTO_PUSH_DRIVE=1`: live xong thì ghép các mảnh quay thành một `video.mp4` và đẩy kèm comment, ghim lên `gdrive:LiveClip/online/<mã phòng>/raw/` (`collect/save_video.py`, khoảng 0,5 GB mỗi giờ, không xoá gì trên máy; thử với live thật 21/12: phòng 15 phút 227 MB); 0 = chỉ giữ trên máy |
| `LIVECLIP_AUTO_TIMEOUT_MIN` | 180 | Chờ tối đa bao lâu cho món và clip của phòng xong |

Đổi biến thì `docker compose -f docker/compose.yml up -d airflow` (tạo lại container). Thử không cần Kafka:
`.venv/Scripts/python.exe stream/test_airflow_trigger.py`.

Chạy (lần đầu build image, vài phút):

```bash
docker compose -f docker/compose.yml up -d --build airflow
docker exec liveclip-airflow cat /opt/airflow/standalone_admin_password.txt   # mật khẩu user admin của UI (cổng AIRFLOW_PORT, mặc định 8081)
docker exec liveclip-airflow airflow dags trigger online_session --conf '{"stream_id": "tt_prettyskin.vietnam_20261027_0922", "speed": 5}'
docker exec liveclip-airflow airflow dags list-runs -d online_session
```

- Phát lại cùng một phiên lần nữa thì gần như mọi lượt LLM lấy từ bộ đệm `data/stream/llm_cache` (khoá theo nội dung
  prompt, không theo mã phòng) và không ghi vào `llm_calls`: `llm_cost.txt` báo 0 lượt, 0 USD. Muốn đo tiền thì phát
  phiên chưa chạy lần nào, hay dời bộ đệm đi trước.
- `offline_train_phase` cần file token API Kaggle trong thư mục secret (tham số `kaggle_token`, mặc định
  `/run/secrets/kaggle_2_token.txt`). `mode=test` chỉ chạy bước thử của notebook, các bước sau bỏ qua.
- Kiểm không cần Docker: `airflow/test_dags.py` (giả lập 3 tên Airflow, render lệnh bằng Jinja như Airflow, `bash -n`,
  cho chính argparse của từng script đọc tham số, kiểm các nhánh bỏ qua).

## Trang phòng live (web + API, 28/11)

Thay Streamlit cho lúc demo: một trang gom video, lời host tô theo pha, món, thẻ, clip, comment, người xem và độ trễ
từng khâu; cập nhật qua Server-Sent Events, không tải lại trang.

| File | Vai trò |
|---|---|
| `stream/api/server.py` | FastAPI: `/api/rooms`, `/api/rooms/<phiên>/snapshot`, `/api/rooms/<phiên>/stream` (SSE), `/api/clips/choice`; phục vụ clip + ảnh (`/media/clips`), HLS live (`/media/hls`), playlist trên mảnh 5 phút (`/api/rooms/<phiên>/parts.m3u8`), video phát lại (`/media/raw`) |
| `stream/web/index.html`, `app.js`, `style.css` | Trang web (HTML + JS thuần, hls.js từ CDN). Sửa css/js thì tăng `?v=` trong `index.html` |
| `stream/asr_launcher.py` | Nghe `live.sessions`: phòng live bắt đầu thì bật `asr_worker.py` + một ffmpeg chép luồng sang HLS (`data/stream/hls/<phiên>/`), live kết thúc thì tắt; tiến trình nào thoát trước khi live kết thúc thì bật lại (2/12) |
| `stream/export_worker.py` | Xuất clip từ video trên máy khi có (không kéo Drive), tạo ảnh `.jpg` cạnh mp4, bỏ clip của bản món đã bị thay, dùng lại file đã cắt khi bản món mới giữ nguyên đoạn clip, lúc khởi động xuất lại clip chưa có file |

Mở trang: `http://localhost:8700/?room=<phiên>` (Docker: service `api`, cổng `API_PORT`). Chạy trên máy không Docker:

```bash
POSTGRES_DSN=postgresql://liveclip:liveclip@localhost:15432/liveclip .venv/Scripts/python.exe -m uvicorn stream.api.server:app --port 8700
```

Video trong trang: phòng đang live dùng HLS của launcher (trễ vài giây); phòng live đã xong dùng các mảnh `.ts`
(tua được, bấm vào một câu để nhảy tới); phát lại dùng `video.mp4` trong cache, tự khớp giờ với tốc độ phát lại.

**Chạy live thật** (đã thử 28/11 trên CeraVe, 10 phút: 41 câu, 5 món, 6 clip, 0,02 USD):

Cổng Kafka từ máy host là `KAFKA_HOST_PORT` trong `docker/.env` (mặc định 9092). Đặt một lần rồi dùng cho cả hai lệnh:

```bash
KAFKA=localhost:$(grep '^KAFKA_HOST_PORT=' docker/.env | cut -d= -f2)
.venv/Scripts/python.exe stream/asr_launcher.py --bootstrap $KAFKA
.venv/Scripts/python.exe collect/collect_live.py --user cerave.vietnam_official --category my_pham --chunk-seconds 300 --kafka $KAFKA --stop-after-hours 0.5
```

Cách dễ hơn là mở phòng live từ trang web (nút "Mở phòng" → link TikTok): khi đó mọi thứ chạy trong container và
không cần cổng host.

`.venv` cần `kafka-python-ng`, `fastapi`, `uvicorn`, `psycopg[binary]` (bản ghim trong `docker/requirements-stream.txt`).
Gipformer trên CPU chép 10 phút tiếng trong ~49 giây (nhanh ~12 lần thời gian thực).

**Âm lượng (28/11 khuya):** có phòng rất nhỏ tiếng (CeraVe lúc 22h30: −44 LUFS, tiếng nói bình thường −16 đến −25).
VAD khi đó không nghe ra lời: 10 phút live chỉ ra 7 câu, 5 phút thử lại offline ra 1 câu, nên LLM không có gì để tách
món. `asr_worker.py` giờ chuẩn hoá tiếng bằng `dynaudnorm` (ffmpeg, theo thời gian thực) trước VAD: cùng 5 phút ra đủ
lời host; tiếng bình thường không bị hại (10 phút CeraVe ban ngày 2.341 từ so với 2.294 không lọc). Bản HLS cho trang
cũng mã hoá lại tiếng với cùng bộ lọc (−44 → −19 LUFS), hình giữ nguyên. Tắt: `--audio-filter ""`.

**Dấu câu trước khi cắt câu (21/12, mặc định tắt):** Gipformer không ra dấu câu, nên host nói liền không nghỉ thì câu bị
cắt cứng ở 18 giây (phòng midora: 95/98 câu), một câu dính nhiều món. `LIVECLIP_PUNCT=1` thêm dấu bằng `vibert-capu` rồi
cắt như bản offline (`resegment.make_sentences`); không nạp được model thì tự quay về cách cũ.

- Bật: trong `docker/.env` đặt `LIVECLIP_PUNCT=1` và `LIVECLIP_APP_TAG=20261221-punct`, chạy
  `docker compose -f docker/compose.yml build api` (image thêm torch CPU, 3,6 GB), rồi `up -d` lại. Lần đầu tải model về
  `data/.cache/huggingface`.
- Tốc độ: 29 phút midora chạy hết 116 giây (không dấu câu: 58 giây), mỗi lần thêm dấu khoảng 0,4 giây, RAM đỉnh 2 GB.
- Tách món bằng Gemini 3 Flash v2c, F1 biên món (thước của `llm/segment.py eval`):

| Tập | Cắt câu | Món nhận ra | ±10 giây | ±15 giây | ±30 giây |
|---|---|---|---|---|---|
| Phát triển (26 cửa sổ, 1 lần gọi) | 18 giây (đang dùng) | 203/229 | 0,62 | 0,72 | 0,78 |
| | có dấu câu | 198/229 | **0,71** | 0,73 | 0,79 |
| Kiểm tra giữ riêng (9 cửa sổ, trung bình 3 lần gọi) | 18 giây (đang dùng) | 60,3/71 | 0,68 | 0,73 | 0,81 |
| | có dấu câu | 61,3/71 | **0,73** | **0,76** | **0,86** |
| | câu offline, cùng chữ Gipformer | 63,0/71 | 0,71 | 0,76 | 0,84 |

Biên món sát hơn, về ngang câu offline; số món nhận ra không đổi rõ. Chênh lệch so với cắt 18 giây, khoảng 95%: ±10 giây
+0,03 đến +0,14 ở tập phát triển; ở tập kiểm tra ±30 giây −0,002 đến +0,097, nên mới là xu hướng.
Các số trên gộp đoạn món ngắn hơn 30 giây vào món đang chạy.

**Gộp 20 giây khi live (21/12):** luật gộp 30 giây xoá cả món Gemini đã tách đúng mà host chỉ nói 15–30 giây. Docker đặt
`LIVECLIP_SEG_MIN_RUN=20` cho phòng live; đặt 30 để về như cũ. Chuỗi offline (`pipeline/run_session.py`) và dòng
`model_registry` vẫn là 30, vì các số offline đã công bố đo ở mức đó.

| Tập | Cắt câu | Món nhận ra, 30 → 20 giây | ±15 giây | ±30 giây |
|---|---|---|---|---|
| Phát triển | 18 giây | 203 → 205/229 | 0,72 → 0,73 | 0,78 → 0,78 |
| | có dấu câu | 198 → 203/229 | 0,73 → 0,72 | 0,79 → 0,78 |
| Kiểm tra giữ riêng (trung bình 3 lần gọi) | 18 giây | 60,3 → 63,7/71 | 0,73 → 0,74 | 0,81 → 0,80 |
| | có dấu câu | 61,3 → 63,3/71 | 0,76 → 0,75 | 0,86 → 0,84 |

Thêm được món, đổi lại có thêm vài đoạn cắt dư nên F1 ±30 giây giảm nhẹ.

Phòng live thật `tt_cool.coolmate_20261221_0159` (15 phút): 170 câu, trung bình 5,2 giây, 2 câu dài từ 17 giây; câu ra
trễ trung vị 16 giây (hai phòng cắt cũ 32–33 giây); 4 món, 14 clip xuất đủ. Chưa đo lại độ chính xác của pha và clip với
câu cắt kiểu mới.

### Mở phòng từ trang web (28/11)

Nút **Mở phòng** trên trang (`stream/api/manager.py`, chạy trong container `api`):

| Cách | Làm gì | Ghi chú |
|---|---|---|
| Link TikTok live | `collect_live.py --user <kênh> --kafka` (quay mảnh, comment, người xem, ghim); bộ khởi chạy ASR + HLS chạy sẵn trong `api` | Nhận link `tiktok.com/@kênh/live`, `@kênh` hoặc tên kênh; kênh không live thì báo sau vài giây; tự dừng sau 15 phút–3 giờ, hoặc "Đến khi live tắt" (kênh 24/7 thì phải bấm Dừng) |
| Video có sẵn trên máy | `stream/file_room.py`: ASR đọc file theo nhịp (`--readrate` ×1/×5) + phát kèm comment, người xem của phiên nếu có | Liệt kê `video.mp4` trong `data/.cache/gdrive_LiveClip_raw`, `..._raw_chain`, `data/uploads`; chọn được từ phút đến phút |
| Tải video lên / link video | Lưu vào `data/uploads/<phòng>/video.mp4` rồi như trên | Link trỏ thẳng tới mp4/m3u8 (ffmpeg tải về), hoặc link chia sẻ Google Drive (`stream/api/gdrive.py`, 29/11): file phải bật "Bất kỳ ai có đường liên kết"; tải một lần vào `data/uploads/drive_<mã file>/video.mp4`, mã phòng `drive_<mã file>__run_<giờ>`, dán lại link thì dùng bản đã tải; không có comment. Test: `python stream/test_gdrive.py` |

- Danh sách "Phòng do trang này mở" có nút **Dừng** (live: dừng êm, có sự kiện kết thúc).
- Các phòng này là tiến trình con của container `api`: **khởi động lại `api` sẽ tắt chúng** (phòng kẹt "đang chạy" thì
  `UPDATE sessions SET status='ended' ...`). Đừng chạy thêm `asr_launcher.py` trên máy khi `api` đang chạy (ASR sẽ chạy đôi).
- Lần đầu chạy ASR trong container, model Gipformer được tải về `data/.cache/huggingface` (một lần). `file_room.py`
  nạp model xong mới bắt đầu tính giờ, để comment và lời host cùng nhịp.
- Thử 28/11: CeraVe chain phút 120–123 ×5 ra 16 câu, giống chạy trên máy; live CeraVe (video HLS trễ ~1 giây so với
  đồng hồ phòng, pha trễ ~19 giây); file tải lên 1 phút ×5 ra 7 câu.

### Bật tắt tính năng theo từng phòng (2/1)

Form **Mở phòng** có thêm khung "Tính năng thêm". Người mở phòng chọn cho riêng phòng đó, mỗi dòng ghi giá ước tính mỗi giờ live.

| Công tắc | Làm gì | Khi phòng không chọn thì theo |
|---|---|---|
| `catalog` | Tên món theo danh mục của shop, kèm gợi ý (mục 10 ở trên) | `LIVECLIP_CATALOG` |
| `itemize` | Tự tìm món phụ, combo, quà tặng host nói tới trong đoạn bán (mục 7 ở trên) | `LIVECLIP_ITEMIZE` |

- Bật khung này: khai các công tắc muốn hiện trong `docker/.env`, ví dụ `LIVECLIP_WEB_FEATURES=catalog,itemize`, rồi tạo lại
  container `api`. Mặc định để trống: trang không hiện công tắc nào và máy chủ từ chối yêu cầu bật, để người lạ vào trang
  mở công khai không bật được phần tốn tiền. `LIVECLIP_CATALOG`, `LIVECLIP_ITEMIZE` lúc này là giá trị chọn sẵn trên form.
- Danh mục: phòng live và phiên đã quay lấy danh mục của chính kênh đó. Kênh chưa có danh mục thì công tắc bị mờ và ghi lý do.
  Video tải lên không biết thuộc kênh nào nên người mở chọn shop từ danh sách.
- Món phụ, combo, quà tặng: người mở phòng không cần biết trước buổi live có gì. Host không nói tới thì trang không hiện thêm
  gì, chỉ tốn lượt gọi; tắt chỉ để đỡ tiền.
- Lựa chọn chốt lúc mở phòng, phòng đang chạy không đổi được. Trang ghi lại ở thẻ **Hệ thống**, dòng "Tính năng thêm".
- Đường đi: form → `stream/api/server.py` kiểm lại (`features.choose`) → `collect_live.py` hoặc `file_room.py` (`--features`)
  → sự kiện `start` trong `live.sessions` → J1 ghi `sessions.features` → J3 đọc cho từng món. Phòng live bị ngắt rồi nối lại
  (`_p2`) giữ nguyên lựa chọn. Database cũ tự thêm cột khi J1, J3 hay API chạy lần đầu.
- Thêm một công tắc: thêm một mục trong `stream/features.py`, rồi gọi `features.on("<tên>", ctx["features"])` ở chỗ cần.
- Test: `stream/test_cong_tac.py`. Xem trang bằng dữ liệu giả: `python stream/devtools/mock_api.py`.

## 4. Đo tải & ước lượng cho 100 phòng (M6)

Chạy đo tải khi stack Docker đang mở:

```bash
.venv/Scripts/python.exe stream/load_test.py --session tt_prettyskin.vietnam_20261027_0922 --copies 1 3 5 10 --speeds 1 10 --out data/stream/load_test_report.md
```

Chạy benchmark CPU nhanh không cần Kafka/Postgres:

```bash
.venv/Scripts/python.exe stream/load_test.py --session tt_prettyskin.vietnam_20261027_0922 --offline-bench
```

### Số liệu chuẩn tham chiếu (đo 24–27/11)

- Pha 3 nhóm test (3.884 câu): PhoBERT thuần **0,787** macro-F1; PhoBERT + LightGBM **0,815**.
- Tách món Gemini 3 Flash (`v2c`, khúc 300s, soát 240s): test ±15s/±30s F1 **0,73 / 0,84**, ghép **66/71** món.
- Thẻ món Gemini 3 Flash (`v4`): test tên đúng **83–86%**.
- Clip đưa shop (`clip_j2`, tắt suy nghĩ `minimal`): test **3,7 clip/món**, trúng clip người gán ở **94%** món.
- Chi phí 1 phiên 2 giờ (`prettyskin_0922`): ~**0,7 USD** (~0,35 USD/giờ live); 100 phòng song song ước ~**35 USD/giờ** LLM.
- Nút thắt CPU cho 100 phòng: ~13 câu/giây trên 100 phòng (~470 câu/phòng/giờ); với 5 model PhoBERT fp32 trên CPU (~2,6 câu/giây cả cụm 5 model mỗi máy), ở ngưỡng tải 70% cần khoảng **8 máy CPU** (16 GB RAM/máy) hoặc dùng GPU / INT8 quantization khi demo quy mô lớn.
