# Triển khai bản MVP để dùng thử

Mục tiêu: một đường link để tối đa vài người (dưới 5) mở trang, bấm chạy thử và thấy hệ thống hoạt động. Hệ thống chạy trên một máy của nhóm (Docker), mở ra Internet qua Cloudflare Tunnel, có mã truy cập.

## Trạng thái kiểm chứng (đọc trước)

| Phần | Đã kiểm | Ở đâu |
|------|---------|-------|
| Giao diện mới (bố cục, heatmap, màn chào, hộp thoại, mobile) | Có, chụp màn hình bằng Chromium với API giả | `stream/devtools/mock_api.py` |
| Cổng mã truy cập, khoá đăng nhập sai, giới hạn phòng/phút/upload | Có, test tự động | `stream/test_guard.py` |
| `docker/compose.public.yml` ghép đúng (chỉ `api` ra tunnel, cổng khác chỉ 127.0.0.1) | Có, `docker compose config` | trong repo |
| Dự phòng LLM thẻ món có Gemini flash-lite | Có, `stream/test_m3.py` (giả lập) | trong repo |
| Stack thật (Kafka, Spark, PhoBERT, Postgres) với UI mới | Có, chạy thật 20/12 trên video có sẵn: 71 câu, 6 món, 9 clip | `test_report/REPORT.md` |
| Gọi Gemini bằng khoá riêng | **Chưa**: mới chạy qua proxy Kaggle | `test_report/REPORT.md` |
| Cloudflare Tunnel | Một phần: đăng nhập và xem phòng được; quick tunnel không truyền cập nhật trực tiếp (SSE) | `test_report/REPORT.md` |

Cần cập nhật trực tiếp qua link thì dùng named tunnel (bước 5). Làm các bước dưới trước khi cần dùng ít nhất 2 ngày.

## Bước 1. Lấy code mới

```bash
git fetch origin main
```

```bash
git checkout main && git pull
```

Trang web và API đọc code qua `../:/app/src:ro`, nên không cần build lại image; chỉ cần khởi động lại container `api`.

## Bước 2. Khoá Gemini (không đưa vào git)

1. Lấy khoá tại Google AI Studio, bật thanh toán Tier 1 nếu cần quota cao hơn.
2. Lưu khoá vào file một dòng `data/.secrets/gemini_api_key` (không dấu cách, không xuống dòng thừa).
3. Đặt hạn mức chi tiêu hàng ngày trong Google Cloud (ví dụ 5 USD/ngày) để phòng sự cố. Chi phí tham khảo 0,4–0,6 USD mỗi giờ live.

## Bước 3. Cấu hình môi trường

Chép `docker/.env.example` thành `docker/.env` (nếu chưa có) rồi thêm các dòng trong `docker/.env.public.example`:

- `LIVECLIP_ACCESS_CODE`: chuỗi ngẫu nhiên từ 12 ký tự, gửi riêng cho người dùng thử.
- Ba cặp `LIVECLIP_*_PROVIDER=google` và `LIVECLIP_*_MODEL=gemini-3-flash-preview` (không có tiền tố `google/`).
- Giới hạn: tối đa 2 phòng cùng lúc, 30 phút mỗi phòng live.

## Bước 4. Kiểm máy

```bash
python deploy/preflight.py
```

Phải ra "SẴN SÀNG" (không còn mục `FAIL`). Máy cần Docker Compose từ 2.24 và 12 GB RAM cấp cho Docker. Tắt chế độ ngủ của Windows và gắn sạc suốt thời gian dùng thử.

## Bước 5. Bật hệ thống và lấy link

```bash
docker compose -f docker/compose.yml -f docker/compose.public.yml --env-file docker/.env up -d kafka postgres spark export api airflow tunnel
```

Đợi Spark in đủ 4 dòng `Started`:

```bash
docker logs liveclip-spark
```

Lấy link công khai (dạng `https://<ngẫu-nhiên>.trycloudflare.com`):

```bash
docker logs liveclip-tunnel
```

Link này đổi mỗi lần bật lại container `tunnel`. Muốn link cố định, tạo named tunnel trong Cloudflare Zero Trust và đặt `TUNNEL_TOKEN` (xem chú thích trong `docker/compose.public.yml`).

## Bước 6. Kiểm từ ngoài vào

```bash
python deploy/smoke_test.py --base https://<link-của-bạn> --code <mã-truy-cập> --replay
```

`--replay` mở một phòng chạy thử từ video có sẵn và đợi tới khi có món đầu tiên (tối đa 8 phút). Phải ra "ĐẠT". Sau đó tự mở link trên điện thoại (không dùng wifi nhà) để kiểm cả đường mạng ngoài.

## Danh sách kiểm trước giờ thuyết trình

| Mốc | Việc |
|-----|------|
| 2 ngày trước | Chạy đủ bước 4–6; mở bằng điện thoại 4G; chạy một phòng "Chạy thử" tới hết |
| 1 ngày trước | Chốt phòng mẫu đã xong, nhiều món nhất; tải báo cáo Excel kiểm một lần; ghi lại link |
| 1 giờ trước | `python deploy/preflight.py --running`; khởi động lại Docker nếu RAM đầy; đóng ứng dụng nặng |
| Ngay trước | Mở phòng mẫu **đã xong** làm màn hình chính; phòng live chỉ là phần thêm, không phải phần bắt buộc |

Nguyên tắc: buổi thuyết trình luôn có phương án không phụ thuộc mạng bên ngoài. Phòng đã xong đọc từ Postgres và đĩa, không cần TikTok, LLM hay Kafka.

## Khi gặp sự cố

| Triệu chứng | Làm |
|-------------|-----|
| Trang báo "Mất kết nối" | Tự nối lại. Nếu quá 1 phút: F5. Dữ liệu không mất |
| Link tunnel không mở | `docker restart liveclip-tunnel`, lấy link mới trong log, gửi lại |
| Mở kênh TikTok báo `RateLimited` hoặc "18+" | Đợi vài phút hoặc dùng "Video có sẵn"; không thử nhiều kênh liên tiếp |
| Phòng không ra món sau 3 phút | Xem tab "Hệ thống" ở cột phải: lỗi gọi LLM khác 0 nghĩa là khoá Gemini hết quota hoặc sai; xem `docker logs liveclip-spark` |
| Tràn RAM, Spark bị kill | Dừng bớt phòng; `docker compose ... restart spark` |
| Nghi lộ mã truy cập | Đổi `LIVECLIP_ACCESS_CODE`, `docker compose ... up -d api` (cookie cũ hết hiệu lực ngay) |

## Tắt hệ thống

```bash
docker compose -f docker/compose.yml -f docker/compose.public.yml --env-file docker/.env down
```

Dữ liệu Postgres nằm trong volume `pgdata`, không mất khi `down`. Đừng thêm `-v`, lệnh đó xoá volume.

## Giới hạn đã biết

- Một máy, 6–8 phòng là số ước (chưa đo song song). Bản dùng thử giới hạn 2 phòng.
- Phòng mở từ trang là tiến trình con của container `api`: khởi động lại `api` là tắt mọi phòng đang chạy.
- Airflow dùng SequentialExecutor và sqlite trong container.
- Mã truy cập là một mã chung, không phân quyền từng người. Đủ cho nhóm nhỏ, không đủ cho công khai rộng.
- Biểu đồ độ nóng đo mức tương tác (comment và người xem mỗi phút), không phải số đơn hàng; hệ thống không có dữ liệu đơn hàng.
