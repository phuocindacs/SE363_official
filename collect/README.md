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
| `engagement.jsonl` | (từ 25/11) Thả tim, quà, chia sẻ, theo dõi: `t`, `ts_wall`, `type` (`like`/`gift`/`share`/`follow`), `count`, `total` (tổng tim của phòng, chỉ có ở `like`), `user_hash`; quà có `gift_id`, `repeat_end`, `diamonds` |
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
- Notebook Kaggle đẩy lên Drive qua rclone (remote `gdrive`, scope `drive.file`). Từ 9/12/2026 app OAuth (project Google Cloud `se363-512616`) đã ở chế độ **In production**, nên refresh token không còn hết hạn sau 7 ngày (trước đó ở Testing phải `rclone config reconnect gdrive:` mỗi tuần). Máy khác dùng chung `rclone.conf` của tài khoản `phuocnda1107` (gửi riêng, không qua git); xem `handoff/2026-12-09-drive-va-bao-cao-mot-file.md`.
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
  - Hoặc thêm secret `GITHUB_TOKEN` để notebook tự clone repo. Repo thuộc tài khoản `vanductan-NLT`, nên token fine-grained của thành viên khác sẽ không đọc được; phải dùng token classic quyền `repo` (đọc được mọi repo private của bạn) hoặc nhờ chủ repo tạo token.

**3. Chạy thử:** để `MODE = "test"` rồi chạy từng cell. Notebook in ra kênh nào đang live, quay thử 1 phút kênh đầu tiên và đẩy lên `LiveClip/test` trên Drive.

**4. Chạy thật:** đổi `MODE = "full"` → **Save Version → Save & Run All**, khởi động trước giờ shop live (khoảng 18h). Notebook tự dừng sau `STOP_AFTER_HOURS` giờ (mặc định 11). Phiên nào xong thì sau tối đa 5 phút được đẩy vào `LiveClip/raw`; phiên đẩy lỗi nằm lại trong output của version.

Token Drive chỉ được đưa vào biến môi trường, không ghi vào `/kaggle/working`, nên không lọt vào output của notebook. Muốn thu hồi quyền thì vào Google Account → Security → phần kết nối với ứng dụng bên thứ ba → rclone.

## Dò kênh đông người xem (25/11)

`collect/scout.py` hỏi từng kênh trong danh sách ứng viên. Kênh đang live thì in số người đang xem, tổng lượt vào
phòng, có gắn giỏ hàng không (`has_commerce_goods`), giờ bắt đầu, tiêu đề, xếp theo người xem, và ghi thêm vào
`data/scout/scout.csv`. TikTok không có API công khai liệt kê mọi live, nên phải tự đưa danh sách ứng viên: mặc định
là mọi kênh trong `collect/channels*.csv`; thêm kênh bằng `--users a,b` hoặc `--file <tệp mỗi dòng một tên>`. Canh
cả buổi tối để lấy số đỉnh: `--every 15 --hours 4`. Live 18+ ghi chú riêng vì không quay được.

Chạy 24/11 22:06 trên 44 kênh cũ: 19 kênh đang live, đông nhất vinamilk 118 và cocoon 117 người, còn lại dưới 75 người.

## Quay liên tục trên Kaggle: vòng tự nối phiên (25/11)

`collect/kaggle_chain.py` (để quay thêm live đông người và một tập test mới). Mỗi phiên Kaggle tối đa
12 giờ, nên notebook gần hết giờ tự gọi API Kaggle đẩy phiên kế tiếp. Hai notebook xen kẽ `liveclip-collect-a` ↔
`liveclip-collect-b`.

- **Nối phiên:** trước giờ dừng 30 phút, phiên đang chạy đẩy notebook còn lại. Phiên mới cài đặt xong thì chờ
  "gậy" `chain/baton.json` trên Drive. Phiên cũ quay tới 11,3 giờ, dừng êm (ffmpeg, remux, `meta.json`), ghi gậy,
  rồi đẩy nốt lên Drive. Phiên mới thấy gậy thì quay tiếp, nên khoảng hở chỉ cỡ vài chục giây. Một live kéo dài qua
  lúc nối phiên sẽ thành 2 thư mục liền nhau (ghép được theo `room_id` trong `meta.json`).
- **Khoá:** Kaggle không cấp Secrets cho lần chạy kích hoạt bằng API, nên khoá nằm trong dataset riêng tư
  `liveclip-chain-creds` (một file JSON gồm token Drive, salt, token API Kaggle, tên chủ). Dataset riêng tư chỉ tài
  khoản đó thấy. Notebook không in khoá ra log.
- **Dữ liệu:** đẩy vào `gdrive:LiveClip/raw_chain`, tách khỏi `raw/` cũ đã gán nhãn. `sessions.py` chạy được trên
  thư mục này: `python collect/sessions.py check gdrive:LiveClip/raw_chain`.
- **Nhật ký:** `gdrive:LiveClip/chain/runs/<run>.json` (trạng thái, số phiên đã đẩy, lần nối, lỗi), xem bằng `status`.
- **Tự dừng:** có cờ `chain/STOP`, Drive còn dưới `MIN_FREE_GB` (30 GB), quá `UNTIL` hoặc quá `MAX_GEN`.

Các bước (mọi lệnh cùng một tài khoản Kaggle; thêm `--token-file ~/.kaggle_2/access_token.txt` trước tên lệnh để
dùng tài khoản thứ hai):

```bash
python collect/kaggle_chain.py creds --kaggle-token ~/.kaggle_boo/access_token.txt   # một lần, và mỗi khi làm mới token Drive
python collect/kaggle_chain.py code             # mỗi khi sửa collect_live.py, channels_v4.csv hay cấu hình
python collect/kaggle_chain.py start --mode test   # thử cả vòng ~40 phút, ghi vào gdrive:LiveClip/chain_test
python collect/kaggle_chain.py status --mode test
python collect/kaggle_chain.py start            # chạy thật
python collect/kaggle_chain.py status
python collect/kaggle_chain.py stop             # phiên đang chạy quay nốt, không nối tiếp; --now: dừng quay ngay
```

Token Kaggle trong khoá phải là **token API tạo ở kaggle.com/settings/api** ("Generate New Token"), lưu ra file ngoài
repo. Đăng nhập kiểu `kaggle auth login` (OAuth) để lại `~/.kaggle/access_token` chỉ sống khoảng 1 giờ, notebook không
tự làm mới được (lần thử đầu 24/11 không nối được phiên vì vậy). `creds` tự kiểm token chạy được khi không có đăng nhập
OAuth rồi mới upload.

Chạy thử trên Kaggle 24/11 (`--mode test`): đời 1 quay 4 phiên, đẩy đời 2 ở phút 8; đời 1 dừng
21:47:04, đời 2 nhận gậy và quay tiếp trong cùng phút; đời 2 đẩy 2 phiên, dừng đúng ở `MAX_GEN`; không phiên nào bị
bỏ lại trên Kaggle. Phiên mở ngay trước giờ dừng cũng được lưu đủ (`end_reason: stopped`) sau khi `collect_live.py`
đổi sang dừng bằng cờ.

**Quay thành mảnh 5 phút (25/11 tối):** `collect_live.py --chunk-seconds 300` chạy một ffmpeg suốt live, muxer segment tự mở file mới `parts/part_00000.ts`… ở khung hình khoá sau mỗi ~5 phút; `parts.csv` ghi tên mảnh, giây bắt đầu, kết thúc. Mảnh nối liền (thử 25/11: hở ≤ 0,001 giây), không còn cắt phiên 2 giờ (trước đó mỗi lần cắt hở ~63 giây). Notebook mỗi phút chuyển các mảnh đã xong lên Drive (video trên Drive trễ ~5–6 phút so với live), mỗi 5 phút chép các file sự kiện; phiên xong thì ghi `meta.json` (có `n_parts`, `max_part_gap_s`). Ghép thành video: `python collect/merge_parts.py gdrive:LiveClip/raw_chain/<phiên> [--from S --to S] [--check]` (tải mảnh cần về `data/.cache`, nối `-c copy`; ghép cả phiên thì `t` của video trùng `t` của comment).

Cấu hình quay (kênh `CHANNELS_FILE = channels_v4.csv`, chất lượng, số live cùng lúc, `RUN_HOURS`, `UNTIL`…) nằm trong
chuỗi `CONFIG` của `kaggle_chain.py`. Sửa xong chạy `code`, phiên kế tiếp sẽ dùng bản mới. `channels_v4.csv`: `roborockmaylausan`; `cerave.vn` đã tắt vì không phải kênh CeraVe (tài khoản cá nhân).
`scout.py` giờ in tên hiển thị, số người theo dõi, lần live gần nhất để kiểm đúng kênh shop trước khi thêm.

Cần biết:
- **Token Drive:** từ 9/12 app OAuth đã ở "In production" (scope `drive.file` không phải xét duyệt, chỉ cần
  trang chủ + chính sách bảo mật, đặt ở `phuocindacs.github.io`), nên refresh token không hết hạn theo tuần. Khi nào
  đổi `rclone.conf` (reconnect, đổi tài khoản) thì chạy lại `kaggle_chain.py creds`.
- **Dung lượng:** `hd` tốn khoảng 850 MB mỗi giờ mỗi kênh. Quay 24/7 nhiều kênh sẽ đầy Drive nhanh: chọn ít kênh,
  hạ `QUALITY`, hoặc đặt `UNTIL`.
- **Điều khoản Kaggle:** chưa kiểm Kaggle có cho chạy nối liên tục kiểu này không. Nên chạy bằng tài khoản Kaggle của chính
  mình, không dùng tài khoản của người khác.
- Test không cần mạng (Drive giả, Kaggle giả, hai đời liên tiếp): `python collect/test_kaggle_chain.py`.

## Lưu ý

- Live không xem lại được và comment chỉ lấy được lúc đang live, nên máy phải chạy liên tục trong khung giờ shop live (thường 19h–23h). Nhớ tắt chế độ sleep của máy.
- TikTokLive cần server ký của Euler Stream. Bản miễn phí có giới hạn lượt; nếu bị chặn, đăng ký key rồi đặt biến môi trường `SIGN_API_KEY`.
- Dữ liệu chỉ dùng cho nghiên cứu trong môn học, không đăng lại video.
