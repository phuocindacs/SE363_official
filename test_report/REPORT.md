# Báo cáo kiểm thử LiveClip-VN trên máy local

Nhánh `claude/brave-hopper-mixng1` @ 29051d1 cộng các sửa ở lần này. Ngày 20/12/2026. Windows, Docker 29.8.2, 13,6 GB RAM cho Docker. Bản đầy đủ nằm trong `docs/bao_cao/bao_cao.tex`, mục "Kiểm thử trước khi trình bày".

## Tóm tắt

| Bước | Kết quả | Ghi chú |
|---|---|---|
| A preflight | PASS có điều kiện | Chỉ còn mục `gemini_api_key` và provider `google`; chạy bằng proxy Kaggle (`kaggle5`) thay thế. |
| B test không cần stack | PASS | 21 file `stream/test_*.py`; một số SKIP do thiếu trọng số/cache (`logs/B_tests.log`). |
| C UI với mock | PASS | 17/17, không pageerror/console.error (`C_ui_results.json`). |
| D stack thật | PASS | Kafka, PostgreSQL, API, 4 job Spark lên; `export` cần `rclone.conf` giả (remote local). |
| E end-to-end | PASS | 20 phút video ×5: 71 câu, 6 món, 9 clip; món đầu sau 156 giây; clip HTTP 206, 35,8 s; báo cáo CSV/HTML tải được. |
| F LLM thật | PASS một phần | Chạy qua proxy Kaggle (Gemini 3 Flash), chi phí 0,54 USD. Chưa thử khóa Gemini trực tiếp. |
| G chịu lỗi | FAIL | Restart API giữa phòng làm phòng đứng ở 9 câu, vẫn "đang chạy" (`logs/G_restart_api.log`). |
| H bảo vệ truy cập | một phần | Smoke test và `test_guard.py` qua; chưa thử khóa 8 lần sai và phòng thứ ba trên server thật. |
| I tunnel | FAIL một phần | Đăng nhập, snapshot, tệp tĩnh đều chạy; SSE nhận 0 byte trong 40 s qua quick tunnel. |
| J rehearsal | chưa làm | Mới đo một lần: 156 giây tới món đầu. Chưa chạy lặp 3 lần. |

## Lỗi

1. **SSE không đi qua Cloudflare quick tunnel.** Trang không có đường lùi, phòng đang chạy qua link không tự cập nhật. Cách sửa: polling dự phòng trong `stream/web/app.js`, hoặc named tunnel.
2. **Restart API giữa phòng** để lại phòng treo ở trạng thái "đang chạy".
3. Video mẫu không có comment và người xem nên biểu đồ độ nóng trống; clip một phòng cũ (18/12) mất file.

## Đã sửa

- Logo trang đăng nhập (`stream/api/guard.py`) đổi sang logo xanh như trang chính, bỏ logo đỏ giống YouTube.
- Video: thanh điều khiển luôn hiện (phát/dừng, lùi/tiến 10 giây, tiếng, toàn màn hình) thay nút gốc chỉ hiện khi rê chuột; khung video không còn bị cắt (khung dọc cao bằng cả trang); nút "Xem món và clip"; khối món và clip đưa lên trên khoảnh khắc nóng; video live được ghim trên đầu khi cuộn xuống xem clip (clip phát ngay trong thẻ món); thanh tua kéo được (bản trước chỉ có nút ±10 giây, người dùng không tua được); sửa lỗi nền mờ đè lên video (video đen, toàn màn hình đen); video thấp hơn để thấy clip sớm hơn (`stream/web`).

## Cần làm tay / chưa kiểm

- Quyết định cách sửa lỗi SSE (polling hoặc named tunnel).
- Chạy lặp rehearsal 3 lần; thử khóa đăng nhập 8 lần sai trên server thật; live TikTok thật.
