# Thu thập TikTok Live

Script [collect_live.py](collect_live.py) quay video live và lấy comment cùng lúc, mỗi phiên ra một thư mục đúng cấu trúc trong guideline gán nhãn.

## Cài đặt

Cần Python 3.11+. Không cần cài ffmpeg riêng: nếu máy không có ffmpeg trên PATH, script dùng bản đóng gói của `imageio-ffmpeg`.

```bash
uv venv .venv
```

```bash
uv pip install -r requirements.txt
```

(Hoặc `python -m venv .venv` rồi `pip install -r requirements.txt`. Các lệnh dưới viết cho Windows; trên macOS/Linux thay `.venv/Scripts/python` bằng `.venv/bin/python`.)

## Chạy

Quay một kênh đang live (Ctrl+C để dừng, file vẫn được lưu):

```bash
.venv/Scripts/python collect/collect_live.py --user cocoon.vietnam --category my_pham
```

Canh cả danh sách kênh, kênh nào lên live thì tự quay:

```bash
.venv/Scripts/python collect/collect_live.py --channels collect/channels.csv
```

Các tuỳ chọn hay dùng:

| Tuỳ chọn | Mặc định | Ghi chú |
| --- | --- | --- |
| `--quality` | `hd` | 720p, đủ cho gán nhãn và VLM về sau. `ao` = chỉ audio. Mỗi kênh chỉ mở vài mức (nhiều kênh chỉ có `hd` và `ao`); thiếu mức nào thì lấy mức gần nhất, ưu tiên mức cao hơn |
| `--max-hours` | 6 | Quay tối đa mỗi phiên. Ở chế độ canh, live dài hơn sẽ được cắt thành nhiều thư mục, mất khoảng 1 phút giữa hai thư mục |
| `--poll-min` | 5 | Bao lâu kiểm tra một kênh một lần |
| `--check-gap` | 10 | Giây tối thiểu giữa hai lượt kiểm tra. TikTok trả 429 nếu gọi dồn; nên để số kênh × gap ≤ poll-min × 60 |
| `--max-concurrent` | 3 | Số phiên quay cùng lúc (giới hạn băng thông và ổ đĩa) |
| `--out` | `data/raw` | Thư mục lưu (đã gitignore) |
| `--stop-after-hours` | 0 (không dừng) | Tự dừng sau bấy nhiêu giờ, lưu gọn các phiên đang quay |
| `--check` | | Chỉ in kênh nào đang live rồi thoát, không quay. Dùng để thử máy mới |

Dung lượng đo thử: `hd` khoảng 1,9 Mbps ≈ 850 MB/giờ; `ao` khoảng 126 kbps ≈ 57 MB/giờ.

## Đầu ra mỗi phiên

`data/raw/tt_<username>_<YYYYMMDD_HHMM>/`:

| File | Nội dung |
| --- | --- |
| `video.mp4` | Bản ghi live (`audio.m4a` nếu `--quality ao`) |
| `comments.jsonl` | `comment_id`, `t`, `ts_wall`, `ts_server`, `user_hash`, `text` |
| `shop_events.jsonl` | Sự kiện giỏ hàng; `pop_product_id` là sản phẩm đang được ghim. Chỉ dùng làm tín hiệu tham khảo, **không** dùng làm nhãn |
| `viewers.jsonl` | Số người xem theo thời gian |
| `captions.jsonl` | Phụ đề tự động của TikTok, nếu phiên có bật (thường trống) |
| `meta.json` | Tiêu đề live, `category`, chất lượng, mốc thời gian, lý do kết thúc, cờ `exclude` |
| `ffmpeg.log` | Log lỗi của ffmpeg |

- `t` là số giây tính từ đầu file video, khớp với quy ước của guideline. Sai số khoảng 1–3 giây do CDN đẩy sẵn một đoạn đệm khi mới kết nối. `meta.json → t0_end_check_s` dùng để kiểm tra: bình thường âm 1–3; dương lớn nghĩa là file bị mất đoạn giữa chừng.
- Nếu ffmpeg bị ngắt mà live vẫn chạy, phần sau được lưu sang thư mục `_p2`, `_p3`… để `t` trong mỗi thư mục luôn khớp với video của chính nó.
- `user_hash` là sha256 của user id kèm salt trong `collect/.salt` (tự sinh, đã gitignore). Cả nhóm nên dùng chung một salt, đặt qua biến môi trường `LIVECLIP_SALT`, để cùng một người xem ra cùng một hash. Không lưu tên hay username người comment.
- Live phát lại hoặc video quay sẵn chạy vòng lặp (ca khó #13): đặt `"exclude": true` trong `meta.json`.

## Kiểm tra và dọn dữ liệu đã quay

[sessions.py](sessions.py) chạy được trên Drive (qua rclone, chỉ kéo các file nhỏ về `data/.cache`, không tải video) hoặc trên thư mục local.

Báo cáo chất lượng từng phiên (số giờ, comment/giờ, người xem, số sản phẩm được ghim, khoảng trống comment, độ lệch mốc thời gian) và liệt kê các vấn đề:

```bash
.venv/Scripts/python collect/sessions.py check gdrive:LiveClip/raw
```

Dọn dữ liệu: xoá phiên không có video (trên Drive thì vào thùng rác), bỏ comment tồn đọng, và đánh dấu `exclude` cho phiên không dùng được. Không có `--apply` thì chỉ in ra việc sẽ làm; chạy lại nhiều lần cũng không sao.

```bash
.venv/Scripts/python collect/sessions.py clean gdrive:LiveClip/raw --apply --exclude "tt_<kênh>_<ngày_giờ>=lý do"
```

Khi `check` báo một phiên "dài mà rất ít comment", hãy mở video xem. Phiên Baseus đêm 25/10/2026 là host AI (khung hình có nhãn "AI-generated content") và đã được đánh dấu `exclude`. Ngày 30/10 xem video thì thấy Baseus chạy host AI ở mọi khung giờ, kể cả ban ngày, nên đã loại cả shop (8 phiên). Samsung cũng toàn nội dung AI nên không thêm vào danh sách.

## Dữ liệu trên Google Drive

- Thư mục: [LiveClip](https://drive.google.com/drive/folders/1g7bBulryx94nM286Kl5MByJ9PSIC2-Qn), các phiên nằm trong [LiveClip/raw](https://drive.google.com/drive/folders/1FJfSrWt5Q2JheQ8lgQ7UDHLKrZPn3Dqi).
- Chủ thư mục: tài khoản Drive `phuocnda1107`. Ai chưa mở được thì bấm **Request access** trên Drive.
- Quyền truy cập nên để **Restricted** và thêm từng thành viên, không để "Anyone with the link", vì trong `comments.jsonl` có lời người xem.
- Notebook Kaggle đẩy lên Drive qua rclone (remote `gdrive`, scope `drive.file`). App OAuth đang ở chế độ Testing nên token hết hạn sau 7 ngày: token tạo đêm 24/10/2026, cần làm mới khoảng 31/10/2026 bằng `rclone config reconnect gdrive:` rồi cập nhật secret `GDRIVE_TOKEN`.
- Không ghi client secret, token, salt vào file này hay bất kỳ file nào trong repo.

## Danh sách kênh v2 (bù các ngành còn thiếu)

[channels_v2.csv](channels_v2.csv) giữ lại các kênh của v1 và thêm 20 kênh mỹ phẩm, thực phẩm, điện tử, mẹ và bé (đã kiểm tra là tồn tại ngày 27/10/2026). Coolmate và YODY tạm tắt vì thời trang đã đủ. Có 31 kênh đang bật: mỹ phẩm 8, điện tử 7, thực phẩm 6, mẹ và bé 4, thời trang 2, gia dụng 2, KOL 2.

Với nhiều kênh hơn, nên tăng số suất quay và cắt phiên ngắn lại để kênh live lâu không giữ suất:

```bash
.venv/Scripts/python collect/collect_live.py --channels collect/channels_v2.csv --max-concurrent 6 --max-hours 2 --check-gap 8
```

Cột `hours` (không bắt buộc) giới hạn khung giờ quay của từng kênh, theo giờ Việt Nam: `10-24`, `8-12;19-23`, `20-2` (qua nửa đêm), `7:30-23`. Để trống là quay mọi lúc. Ngoài khung giờ, script không kiểm tra kênh đó; nếu đang quay mà hết khung giờ thì dừng phiên với `end_reason: "window_end"`. Từng dùng cho Baseus (`10-24`) và Vinamilk (`8-24`), vì ban đêm hai kênh này chạy host AI; hiện cả hai đã tắt (Baseus host AI cả ban ngày, thực phẩm bị bỏ). Lệnh `--check` sẽ ghi chú kênh nào đang ngoài khung giờ.

Ngày 29–30/10: tắt 6 kênh thực phẩm (nhóm bỏ ngành thực phẩm), thêm `logitech.vietnam`, `fpt_retail_live` (FPT Shop), `sony.vietnam` (điện tử) và `philipshomeliving_vn` (gia dụng); tắt các kênh điện tử cũ và 2 kênh KOL. `channels_v2.csv` vẫn là danh sách đầy đủ, dùng để tra `shop_group`.

## Danh sách kênh v3 (đợt 3, 30/10)

[channels_v3.csv](channels_v3.csv) có đủ các dòng của v2 nhưng chỉ bật 4 kênh mới: `logitech.vietnam`, `fpt_retail_live`, `sony.vietnam`, `philipshomeliving_vn`. Đợt 3 chỉ để bù số shop cho điện tử và gia dụng, các ngành khác đã đủ. Quay khung 18h–0h (`STOP_AFTER_HOURS = 6`), vì sau 0h nhiều kênh chạy host AI.

Trên Kaggle, notebook mặc định dùng `channels_v3.csv`; nhớ upload `channels_v3.csv` vào Dataset cạnh `collect_live.py` (rồi tạo version mới cho Dataset). Muốn sửa notebook thì sửa thẳng `kaggle_collect.ipynb`.

## Danh sách kênh

[channels.csv](channels.csv) gồm các kênh đã kiểm tra là tồn tại và có live (24/10/2026). Ngành hàng: mỹ phẩm, thời trang, gia dụng, mẹ và bé, điện tử, thực phẩm.

- `shop_group`: các kênh cùng một thương hiệu dùng chung nhóm. Khi chia train và test theo shop, chia theo cột này. Kênh phụ của cùng thương hiệu đang để `enabled=0` để dữ liệu đa dạng hơn.
- `type`: `brand` (kênh chính hãng, host chuyên nghiệp), `kol`, `small` (shop nhỏ). Hiện danh sách nghiêng về `brand`, nên bổ sung thêm shop nhỏ: tìm trong tab LIVE của TikTok với từ khoá ngành hàng, rồi chạy thử `--user` lúc kênh đang live trước khi thêm vào.

## Chạy trên Kaggle, lưu vào Google Drive

Notebook [kaggle_collect.ipynb](kaggle_collect.ipynb) chạy script trên Kaggle và đẩy từng phiên đã quay xong lên Google Drive bằng rclone. Máy Kaggle đặt ở Mỹ, nên phải chạy thử trước: nếu `--check` không thấy kênh nào live vào giờ cao điểm, hoặc toàn báo 429, thì Kaggle không dùng được và nên quay về chạy trên máy của mình.

**1. Lấy token Google Drive (làm một lần trên máy bạn)**

```bash
winget install Rclone.Rclone
```

```bash
rclone config
```

Chọn lần lượt: `n` (remote mới) → tên `gdrive` → storage `drive` → `client_id` và `client_secret` (xem bên dưới) → scope `drive.file` (rclone chỉ thấy file do chính nó tạo, an toàn hơn quyền toàn bộ Drive) → `service_account_file` để trống → advanced config `n` → auto config `y` (trình duyệt mở ra để đăng nhập Google) → shared drive `n` → `y` để lưu.

Về `client_id`: client chung của rclone sẽ ngừng hoạt động trong năm 2026, nên nếu để trống, rclone sẽ hỏi "Continue using the shared client_id anyway?".
- Chạy thử nhanh: trả lời `y`. Có thể đã bị khoá hoặc bị giới hạn lượt bất cứ lúc nào.
- Chạy thật hằng ngày: trả lời `n` và tạo client id riêng theo [hướng dẫn của rclone](https://rclone.org/drive/#making-your-own-client-id), mất khoảng 10–15 phút. Ở màn Data Access nhớ thêm scope `https://www.googleapis.com/auth/drive.file`. Phải bấm **Publish app**: nếu để ở chế độ Testing, token sẽ hết hạn sau 7 ngày. Khi đăng nhập Google, nếu thấy cảnh báo "unverified app" thì chọn tiếp tục, vì đây là app của chính bạn. Dùng client riêng thì thêm 2 secret `GDRIVE_CLIENT_ID` và `GDRIVE_CLIENT_SECRET` trên Kaggle.

```bash
rclone config show gdrive
```

Copy phần JSON một dòng nằm sau `token = `, dạng `{"access_token":"...","refresh_token":"...",...}`.

**2. Tạo notebook trên Kaggle**

- New Notebook → File → Import Notebook → chọn `collect/kaggle_collect.ipynb`. Để notebook ở chế độ **Private**.
- Settings → **Internet: On** (cần xác minh số điện thoại).
- Add-ons → Secrets, thêm và tick dùng cho notebook:
  - `GDRIVE_TOKEN`: dòng JSON vừa copy.
  - `GDRIVE_CLIENT_ID`, `GDRIVE_CLIENT_SECRET`: chỉ khi dùng client id riêng.
  - `LIVECLIP_SALT`: salt chung của nhóm.
  - `SIGN_API_KEY`: không bắt buộc.
- Đưa code lên Kaggle. Repo đang private nên chọn một trong hai cách:
  - Upload `collect_live.py` và `channels.csv` thành một Kaggle Dataset (private), rồi **Add Input** vào notebook. Mỗi lần sửa script thì tạo version mới cho dataset. Cách này không cần token, nên dùng cách này.
  - Hoặc thêm secret `GITHUB_TOKEN` để notebook tự clone repo. Repo thuộc tài khoản `phuocindacs`, nên token fine-grained của thành viên khác sẽ không đọc được; phải dùng token classic quyền `repo` (đọc được mọi repo private của bạn) hoặc nhờ chủ repo tạo token.

**3. Chạy thử:** để `MODE = "test"` rồi chạy từng cell. Notebook in ra kênh nào đang live, quay thử 1 phút kênh đầu tiên và đẩy lên `LiveClip/test` trên Drive.

**4. Chạy thật:** đổi `MODE = "full"` → **Save Version → Save & Run All**, khởi động trước giờ shop live (khoảng 18h). Notebook tự dừng sau `STOP_AFTER_HOURS` giờ (mặc định 11). Phiên nào xong thì sau tối đa 5 phút được đẩy vào `LiveClip/raw`; phiên đẩy lỗi nằm lại trong output của version.

Token Drive chỉ được đưa vào biến môi trường, không ghi vào `/kaggle/working`, nên không lọt vào output của notebook. Muốn thu hồi quyền thì vào Google Account → Security → phần kết nối với ứng dụng bên thứ ba → rclone.

## Lưu ý

- Live không xem lại được và comment chỉ lấy được lúc đang live, nên máy phải chạy liên tục trong khung giờ shop live (thường 19h–23h). Nhớ tắt chế độ sleep của máy.
- TikTokLive cần server ký của Euler Stream. Bản miễn phí có giới hạn lượt; nếu bị chặn, đăng ký key rồi đặt biến môi trường `SIGN_API_KEY`.
- Dữ liệu chỉ dùng cho nghiên cứu trong môn học, không đăng lại video.
