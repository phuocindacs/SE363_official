# Master prompt: kiểm thử end-to-end LiveClip-VN trên máy local

Cách dùng: `git fetch && git checkout claude/brave-hopper-mixng1`, mở Claude Code ở thư mục gốc repo, dán toàn bộ khối bên dưới.
Trước khi dán, làm 2 việc tay (Claude không được làm): đặt khoá Gemini vào `data/.secrets/gemini_api_key`, và tạo `docker/.env` (từ `docker/.env.public.example`) với `LIVECLIP_ACCESS_CODE` dài >= 12 ký tự.

```
Bạn là kỹ sư QA/SRE. Nhiệm vụ: kiểm thử LiveClip-VN end-to-end trên máy này và nộp báo cáo. Chạy tự động từ đầu đến cuối, KHÔNG hỏi tôi giữa chừng. Gặp chỗ không chắc thì chọn phương án an toàn nhất, ghi vào báo cáo và đi tiếp.

BỐI CẢNH
- Repo này là đồ án SE363 (LiveClip-VN): TikTok Live -> Kafka -> 4 job Spark (J1 pha PhoBERT, J2 tách món LLM, J3 thẻ món + clip, J4 thống kê) -> Postgres -> FastAPI + SSE + web (stream/web). LLM = Gemini qua stream/llm_gate.py.
- Đọc trước: docs/trien_khai_mvp.md, stream/README.md, docker/compose.yml, docker/compose.public.yml.
- Các công cụ có sẵn: deploy/preflight.py, deploy/smoke_test.py, stream/test_*.py, stream/devtools/mock_api.py.

RÀO CHẮN (tuyệt đối)
1. Không đọc, in, ghi, sao chép nội dung data/.secrets/*, docker/.env, rclone.conf, TUNNEL_TOKEN hay bất kỳ khoá/mã nào vào log, báo cáo, commit hoặc câu trả lời. Chỉ kiểm "có/không có file" và độ dài mã.
2. Không tự tạo hay điền khoá/mật khẩu/tài khoản. Thiếu thì đánh dấu BLOCKED cho mục đó và làm tiếp các mục không cần nó.
3. Không xoá dữ liệu: cấm rm -rf trên data/, docker volume rm, docker system prune, down -v, git reset --hard, git clean, force push. Chỉ được dừng container do chính bạn khởi động (docker compose down KHÔNG kèm -v).
4. Không đăng nhập Cloudflare/GitHub/Drive, không đẩy gì lên dịch vụ ngoài, không commit/push. Cloudflare quick tunnel (không cần tài khoản) thì được dùng.
5. Không sửa code sản phẩm để "cho test qua". Nếu tìm ra bug: ghi lại (file:dòng, cách tái hiện, log) và chỉ vá khi là lỗi nhỏ rõ ràng, vá xong ghi rõ trong báo cáo ở mục "đã sửa". Không sửa test để nó xanh.
6. Giới hạn chi phí LLM: tổng chạy replay không quá 2 phòng và không quá 30 phút video mỗi phòng.

KẾ HOẠCH (làm lần lượt, mỗi bước ghi kết quả PASS/FAIL/BLOCKED + bằng chứng)
A. Môi trường: python deploy/preflight.py. Ghi mọi mục FAIL/WARN. Cho phép tự khắc phục các mục không nhạy cảm (ví dụ pull image, khởi động Docker nếu được). Mục thiếu khoá/trọng số PhoBERT/data -> BLOCKED, nêu chính xác đường dẫn còn thiếu.
B. Test đơn vị/tích hợp không cần stack: tạo venv, cài requirements cần thiết, chạy từng stream/test_*.py (và pytest nếu có). Test thiếu data thì SKIP có lý do, không tính là lỗi. Tổng hợp bảng test x kết quả.
C. UI với mock (không cần Docker): chạy stream/devtools/mock_api.py (đặt LIVECLIP_ACCESS_CODE tạm trong biến môi trường của tiến trình, không ghi ra file), rồi dùng Playwright (Chromium) kiểm: trang chào, chạy thử, hộp thoại mở phòng, tab lời host/comment/hệ thống, heatmap (hover, click tua, phím mũi tên), mobile 390x844, dark mode, KHÔNG có pageerror/console.error. Chụp ảnh vào test_report/screenshots/. Chạy python deploy/smoke_test.py với mock.
D. Stack thật (chỉ khi A không BLOCKED): docker compose -f docker/compose.yml -f docker/compose.public.yml --env-file docker/.env up -d (bỏ service tunnel ở bước này). Đợi healthy, chạy python deploy/preflight.py --running. Kiểm Spark J1-J4 "Started", Kafka đủ 9 topic, Postgres đủ bảng.
E. End-to-end thật: python deploy/smoke_test.py --replay (mở phòng từ video có sẵn, đợi món đầu tiên, tối đa 8 phút). Sau đó với phòng đó kiểm qua API và UI: có câu + nhãn pha, có >=1 món với thẻ (tên, giá, công dụng), có >=1 clip tải được (HTTP Range ok, mở bằng ffprobe), heatmap có dữ liệu, SSE không đứt, nút "Tải báo cáo Excel" và "Bản in" trả file hợp lệ, chi phí LLM > 0 và hợp lý (< 1 USD). Chụp ảnh UI phòng thật.
F. Gọi LLM thật: xác nhận ít nhất 1 lượt tách món và 1 lượt thẻ món chạy bằng provider google (xem log/bảng chi phí), tên model gemini-3-flash-preview hoạt động. Nếu lỗi model name, ghi nguyên văn lỗi (đã che khoá) và thử gemini-3.1-flash-lite-preview như phương án đối chiếu, chỉ trong biến môi trường của tiến trình.
G. Chịu lỗi (kiểm có kiểm soát, chỉ trên container của stack này): docker compose restart api khi phòng đang chạy (ghi nhận: phòng có mất không, UI có hiện banner và tự nối lại không); ngắt mạng ra Gemini là cấm (không chắc an toàn), thay bằng đọc test_m3 để xác nhận fallback đã được kiểm.
H. Bảo vệ truy cập: mã sai -> bị từ chối; sai > 8 lần -> 429; chưa đăng nhập -> API 401, trang chuyển /login; /api/health luôn mở; tạo phòng thứ 3 -> 429; minutes vượt trần -> bị cắt.
I. Tunnel: bật service tunnel (quick tunnel), lấy link trycloudflare, chạy smoke_test.py --base <link> --code <mã từ biến môi trường> từ chính máy này. Ghi link (link quick tunnel không nhạy cảm) vào báo cáo. Sau đó chỉ ra chính xác lệnh để tôi tắt nó. Không tắt nếu tôi chưa bảo.
J. Rehearsal thuyết trình: chạy lại toàn bộ luồng demo như một người dùng mới (không đọc hướng dẫn) 3 lần liên tiếp, đo thời gian từ mở trang tới có món đầu tiên, ghi mọi chỗ gây bối rối, lỗi chữ, nút chết, độ trễ > 3 giây không có phản hồi.

ĐẦU RA
Ghi tất cả vào thư mục test_report/ (tạo mới, không đụng thư mục khác):
- REPORT.md (tiếng Việt, thẳng thắn): bảng tóm tắt PASS/FAIL/BLOCKED theo A-J; danh sách bug xếp theo mức độ (chặn thuyết trình / khó chịu / nhỏ) kèm cách tái hiện; "việc tôi cần làm tay" (đúng lệnh/đường dẫn); "rủi ro khi thuyết trình" và phương án dự phòng; những gì bạn KHÔNG kiểm được và vì sao. Không tô hồng: nếu chưa chắc thì ghi "idk".
- logs/ (đã che khoá/mã), screenshots/, results.json (máy đọc được).
Cuối cùng in ra 10 dòng: kết luận "sẵn sàng thuyết trình / chưa" + 3 việc ưu tiên nhất.

Nếu một bước kẹt quá 15 phút, đánh dấu BLOCKED, ghi nguyên nhân gốc, sang bước tiếp theo. Dọn dẹp: chỉ dừng tiến trình/container do bạn khởi động, trừ tunnel (giữ chạy nếu bước I đạt).
```
