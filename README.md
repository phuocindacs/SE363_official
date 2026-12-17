# SE363 – LiveClip-VN

Đồ án môn SE363 (UIT) · Phát triển ứng dụng trên nền tảng dữ liệu lớn.

Từ một phiên TikTok Live bán hàng tiếng Việt: tách từng sản phẩm, gán pha bán hàng cho từng câu, chọn clip highlight 30–90 giây và điền thẻ sản phẩm.

## Nhóm

| GitHub | MSSV | Họ tên | Phụ trách |
|--------|------|--------|-----------|
| [phuocindacs](https://github.com/phuocindacs) | | | Bước 1, 3 |
| [vanductan-NLT](https://github.com/vanductan-NLT) | | | Bước 2, 4 |

## Pipeline dữ liệu

```
TikTok Live ─▶ [1] Thu thập ─▶ raw (Drive) ─▶ [2] Kiểm tra, dọn ─▶ manifest.csv
                                   │                                    │
                                   └──────▶ [3] ASR ─▶ transcript.json ─┴─▶ [4] Cắt câu ─▶ sentences.json ─▶ (gán nhãn)
```

| Bước | Code | Chạy ở đâu | Đầu vào | Đầu ra |
|------|------|------------|---------|--------|
| 1. Thu thập | `collect/collect_live.py`, `collect/kaggle_collect.ipynb` | Kaggle (CPU) hoặc máy local | Danh sách kênh `collect/channels_v3.csv` | Mỗi phiên một thư mục `tt_<kênh>_<YYYYMMDD_HHMM>/` trên Drive |
| 2. Kiểm tra, dọn | `collect/sessions.py` | Máy local, đọc Drive qua rclone | Thư mục phiên trên Drive | Cờ `exclude` trong `meta.json`, `data/manifest.csv` |
| 3. ASR | `asr/transcribe.py`, `asr/kaggle_asr_1.ipynb` | Kaggle GPU T4 x2 | `video.mp4` của các phiên trong `asr/plan.csv` | `transcript.json` (Silero VAD + PhoWhisper-large) |
| 4. Cắt câu | `asr/resegment.py` | CPU | `transcript.json` + `data/manifest.csv` | `sentences.json` (thêm dấu câu bằng vibert-capu, cắt theo nghĩa) |

Bước 3 chạy song song trên 2 GPU, mỗi GPU một phần của `asr/plan.csv`. Bước 1 và bước 3 đẩy kết quả thẳng lên Google Drive bằng rclone. Bước gán nhãn mô tả ở mục **Gán nhãn** bên dưới; kết quả là bộ dữ liệu processed.

## Dữ liệu

| Bộ | Link | Nội dung |
|----|------|----------|
| Raw | [LiveClip/raw](https://drive.google.com/drive/folders/1FJfSrWt5Q2JheQ8lgQ7UDHLKrZPn3Dqi) | Mỗi phiên: `video.mp4`, `comments.jsonl`, `shop_events.jsonl`, `viewers.jsonl`, `captions.jsonl`, `meta.json`, `transcript.json`, `sentences.json` |
| Processed | [LiveClip/processed_v2/labels](https://drive.google.com/drive/folders/1tbUSWr_Yq1_o0aIWrh998i1p6fJ7unXY) | Nhãn cuối của mỗi phiên, mỗi phiên một file `<phiên>.json` (cửa sổ gán thứ hai có hậu tố `__w2`) |
| Split | [split.csv](https://drive.google.com/file/d/14r2E-L9mK-zWIuNRSnlQqSxIAjlvQYpR/view) | Mỗi phiên (và cửa sổ) một dòng: shop, ngành, số câu, số món, phía `train` / `test` |
| Batches | [batches.csv](https://drive.google.com/file/d/19APu6mE0PSC9nGLyKFC3U3yt3cFVzIqK/view) | 45 phiên đã gán nhãn, mỗi phiên một dòng: shop, ngành, số câu trong cửa sổ gán, cột `use` (`all` dùng cho mọi việc, `phase` chỉ để học nhãn pha). 6 phiên bỏ khi gán (mục "Phiên loại khỏi dữ liệu thô") không có trong file này |
| Manifest | [manifest.csv](https://drive.google.com/file/d/1a-Nh3Pd3rv4kBbB7z5ymCOqiFcCsu-Aa/view) | Mọi phiên đã quay (81 phiên): giờ quay, số comment, số câu, link video, `use` = 1 là dùng được, `use` = 0 kèm lý do ở `exclude_reason` |

### Phiên loại khỏi dữ liệu thô

Đã quay 81 phiên (95,1 giờ). Loại 30 phiên, còn **51 phiên dùng được** của 18 shop (`use = 1` trong `manifest.csv`, lý do ở cột `exclude_reason`). Phiên bị loại không xoá khỏi Drive, chỉ đánh dấu `exclude` trong `meta.json`.

| Số phiên | Phiên | Lý do |
|----------|-------|-------|
| 8 | Baseus (`baseus.vietnam.official_20261025_0201`, `_0850`, `_1043`, `20261027_0034`, `_0236`, `_0437`, `_0639`, `_0841`) | Host AI: khung hình có nhãn "AI-generated content". Xem video thấy host AI ở mọi khung giờ nên loại cả shop |
| 5 | Vinamilk (`vinamilk.official_20261027_0033`, `_0148`, `_0349`, `_0534`, `_0736`) | Host AI, comment gần như toàn của tài khoản trợ lý AI của shop |
| 16 | FPT Shop, các mảnh dưới 4 phút (`fpt_retail_live_20261030_1456`, `_1900`, `_1903`, `_1903_p2`, `_1906`, `_1949` đến `_2014`) | Luồng đứt liên tục (lỗi giải mã) nên mỗi mảnh quá ngắn để gán sản phẩm |
| 1 | `babibo.kid_20261027_0938` | Host nép ngoài khung hình, chỉ đọc lại một đoạn kịch bản chung chung, 0 comment |

Trong 51 phiên dùng được, 6 phiên bỏ tiếp khi gán nhãn (`use = none` trong `batches.csv`), nên không có trong `split.csv`:

| Phiên | Lý do |
|-------|-------|
| `fpt_retail_live_20261030_1418`, `_1428`, `_1436`, `_1447`, `_1934` | 5 mảnh FPT dài nhất, nhưng chữ ASR méo rất nặng |
| `ugreenvietnam_20261027_0034` | Không bán món nào |

Ngành thực phẩm bỏ khỏi phạm vi từ 29/10 vì chỉ có một shop (Vinamilk). Phiên Vinamilk còn lại `vinamilk.official_20261027_0801` giữ lại và chỉ nằm ở phía train.

Thư mục Drive để chế độ Restricted vì `comments.jsonl` có lời người xem. Ai cần dùng thì bấm **Request access**. Dữ liệu chỉ dùng cho nghiên cứu trong môn học, không đăng lại video.

## Gán nhãn

Nhãn gán trên `sentences.json` (đầu ra bước 4), theo 3 tầng từ thô đến chi tiết.

| Tầng | Gán cho | Trả lời |
|------|---------|---------|
| 1. Product segment | Khoảng thời gian + `product_id` | Đang bán sản phẩm nào, từ đâu đến đâu? |
| 2. Pha | Từng câu, một trong 7 nhãn | Câu này đang giới thiệu, demo, nói công dụng, báo giá, kêu chốt, trả lời hay ngoài lề? |
| 3. Highlight + thẻ sản phẩm | Mỗi sản phẩm chọn một khúc liền 30–90 giây trong đoạn bán sản phẩm đó (giây bắt đầu, giây kết thúc) | Nếu chỉ đăng một clip thì cắt đoạn nào? Thẻ ghi gì: giá gốc, giá sale, công dụng chính |

Tầng sau dựa trên tầng trước: câu mang `product_id` của product segment chứa nó, highlight nằm trong segment của sản phẩm đó. Phần không bán giữa hai sản phẩm chỉ có nhãn pha `FILLER`.

**7 nhãn pha:**

| Pha | Là gì | Ví dụ |
|-----|-------|-------|
| `INTRO` | Sản phẩm là gì: tên, brand, loại, thành phần, màu, size, thông số | "Em này là kem chống nắng dạng gel" |
| `DEMO` | Đang thao tác thử trên camera: quẹt, thoa, mặc thử, nấu thử | "Chị quẹt thử lên môi cho mọi người xem nè" |
| `BENEFIT` | Công dụng, hiệu quả, điểm mạnh khi dùng | "Lâu trôi tám tiếng, không khô môi" |
| `PRICE_DEAL` | Có con số giá hoặc ưu đãi cụ thể: giá, voucher, quà tặng, combo | "Giá ngoài 199k, live chỉ 129k" |
| `CTA` | Kêu chốt đơn, ghim giỏ, thúc mua, không kèm số giá | "Chốt nhanh nha cả nhà, ghim giỏ số 5" |
| `QA` | Đọc hoặc trả lời câu hỏi của người xem về sản phẩm | "Bạn Hoa hỏi có màu cam không, có nha em" |
| `FILLER` | Không bán: chào hỏi, minigame, kêu thả tim, chờ, sự cố | "Đợi chị xíu" |

Khi một câu chứa nhiều pha, áp dụng lần lượt, luật đầu tiên khớp thì dừng: (1) có số giá hoặc ưu đãi → `PRICE_DEAL`; (2) đang thao tác trên camera → `DEMO`; (3) đọc hoặc trả lời câu hỏi → `QA`; (4) nói tác dụng → `BENEFIT`; (5) hối thúc mua, không kèm số → `CTA`; (6) mô tả sản phẩm là gì → `INTRO`; (7) còn lại → `FILLER`.

**Đơn vị và cửa sổ gán.** Mỗi câu của `sentences.json` (mã `s0001…`) mang đúng một nhãn pha. Mỗi phiên gán trong một cửa sổ 40 phút, chọn đoạn có nhiều sản phẩm được ghim giỏ khác nhau nhất. Phiên dùng làm test có thêm cửa sổ thứ hai (hậu tố `__w2`).

### Chia train và test

Chia theo `shop_group`: một shop chỉ nằm ở một phía, để model không học thuộc cách nói của chính shop sẽ bị chấm. Phía của từng phiên ghi ở cột cuối `side` của `split.csv`. Sau khi loại phiên (mục "Phiên loại khỏi dữ liệu thô" ở trên) còn 45 phiên, 49 bản nhãn (4 phiên test có thêm cửa sổ thứ hai).

| Phía | Số shop | Số bản nhãn | Số câu | Số món |
|------|---------|-------------|--------|--------|
| `train` | 12 | 36 | 12.226 | 285 |
| `test` | 5 | 9 | 3.884 | 71 |
| `bo` | 2 (cùng shop với test) | 4 | 1.367 | 32 |

- **Shop train:** anker, babibo, canifa, cocoon, concung, coolmate, lemonade, philips, realpewpew, sony, sunhouse, vinamilk.
- **Phiên test:** mỗi phiên người xem video kiểm toàn bộ. Test gồm 5 shop, mỗi shop một phiên, thuộc 5 ngành:

  | Phiên | Shop | Ngành | Cửa sổ | Câu | Món |
  |-------|------|-------|--------|-----|-----|
  | `tt_prettyskin.vietnam_20261027_0922` | prettyskin | mỹ phẩm | 1, 2 | 346, 297 | 7, 9 |
  | `tt_bibomartofficial_20261027_0803` | bibomart | mẹ và bé | 1, 2 | 349, 435 | 13, 8 |
  | `tt_yodyofficial.studio_20261025_1647` | yody | thời trang | 1, 2 | 601, 574 | 3, 3 |
  | `tt_locknlockvietnam_20261025_1103` | locknlock | gia dụng | 1 | 451 | 12 |
  | `tt_ugreenofficial.vn_20261027_0803` | ugreen | điện tử | 1, 2 | 456, 375 | 9, 7 |

- **Phía `bo`:** 4 phiên cùng shop với phiên test nhưng chưa được kiểm toàn bộ bằng video, nên không dùng cho train hay test, để shop test không lọt sang train: `tt_locknlockvietnam_20261025_2237`, `tt_locknlockvietnam_20261027_0932`, `tt_yodyofficial.studio_20261025_0727`, `tt_yodyofficial.studio_20261025_0937`.
- **Chỉ học pha:** 9 phiên gần như không bán hàng (babibo_0730, coolmate_1013, coolmate_2250, sunhouse_2310, philips_1416, philips_1617, sony_1415, realpewpew_0631, realpewpew_0630) chỉ dùng để học nhãn pha, không dùng khi học hay chấm tách món và highlight (cột `use` = `phase` trong `batches.csv`).

## Môi trường

Windows, Python 3.12 trong `.venv` (tạo bằng `uv`), rclone với remote `gdrive`.

```bash
uv venv .venv --python 3.12
```

```bash
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

Bước 3 cài thư viện GPU ngay trong notebook Kaggle. Bước 4 chạy CPU nhưng cần thêm torch và transformers:

```bash
uv pip install --python .venv/Scripts/python.exe torch transformers==5.21.0 huggingface_hub
```

## Chạy pipeline

**1. Thu thập**: canh danh sách kênh, kênh nào lên live thì quay video và lấy comment. Chạy trên Kaggle thì xem [collect/README.md](collect/README.md).

```bash
.venv/Scripts/python collect/collect_live.py --channels collect/channels_v3.csv
```

**2. Kiểm tra, dọn**: báo cáo chất lượng, đánh dấu phiên không dùng được, lập manifest.

```bash
.venv/Scripts/python collect/sessions.py check gdrive:LiveClip/raw
```

```bash
.venv/Scripts/python collect/sessions.py clean gdrive:LiveClip/raw --apply --exclude "tt_<kênh>_<ngày_giờ>=lý do"
```

```bash
.venv/Scripts/python collect/sessions.py manifest gdrive:LiveClip/raw
```

**3. ASR**: chia phiên thành 2 phần theo giờ audio (ghi `asr/plan.csv`), rồi mở `asr/kaggle_asr_1.ipynb` trên Kaggle (GPU T4 x2) và chạy, mỗi GPU một phần. Plan đổi số phần thì sửa dòng `SHARDS` trong notebook.

```bash
.venv/Scripts/python asr/transcribe.py plan gdrive:LiveClip/raw --shards 2
```

**4. Cắt câu**: mọi phiên `use = 1` trong manifest, đẩy `sentences.json` lên Drive.

```bash
.venv/Scripts/python asr/resegment.py corpus --push gdrive:LiveClip/raw
```

## Chạy demo (trang phòng live)

Pipeline online (Kafka, 4 job Spark, Postgres, API + trang web, Airflow) chạy trong Docker trên một máy. Cấu trúc, số đo và cách hoạt động ở [stream/README.md](stream/README.md).

### 1. Chuẩn bị (một lần)

- **Docker Desktop**, cấp cho Docker khoảng 12 GB RAM. Máy 24 GB chạy được nhưng sát giới hạn: tắt bớt trình duyệt và ứng dụng nặng trước khi demo.
- **Image dựng sẵn**: tải 3 file từ [LiveClip/docker](https://drive.google.com/drive/folders/1EFXkw9LvGnU9dOSQUiJ192-rThQ967_o) vào `data/.cache/docker_images/` rồi nạp. Hoặc tự build bằng `docker compose -f docker/compose.yml build` (khoảng 25 phút).

```bash
docker load -i data/.cache/docker_images/liveclip-spark-20261127.tar.gz
```

```bash
docker load -i data/.cache/docker_images/liveclip-app-20261128.tar.gz
```

```bash
docker load -i data/.cache/docker_images/liveclip-airflow-20261208.tar.gz
```

- **Trọng số PhoBERT** (1,3 GB, không có trên git): tải thư mục `phase_runs/20261125_0105` từ [LiveClip/models](https://drive.google.com/drive/folders/1orD6KzxU88it5tLU2souzUdZR5vgrEvR) về `data/phase_runs/20261125_0105`.
- **Cấu hình**: chép `docker/.env.example` thành `docker/.env`, trùng cổng thì đổi trong file này.
- **Khoá gọi LLM** (ngoài git): đặt token API Kaggle vào `data/.secrets/kaggle_N_token.txt` (N = 2–6), rồi sửa `LIVECLIP_SEG_PROVIDER`, `LIVECLIP_CARD_PROVIDER`, `LIVECLIP_CLIP_PROVIDER` thành `kaggleN` cùng số. Giá trị mặc định `kaggle` không có token để tự làm mới khoá.
- **Khoá khác** (gửi riêng trong nhóm, không lên git): `data/.secrets/rclone.conf` để đọc, ghi Drive; `LIVECLIP_SALT` trong `docker/.env` để mở phòng từ link TikTok live.

`data/` phải là thư mục thật trong repo. Junction hoặc symlink trỏ sang nơi khác sẽ thành link hỏng trong container.

### 2. Bật

```bash
docker compose -f docker/compose.yml up -d kafka kafka-ui postgres spark export api airflow
```

Đợi tới khi Spark in đủ 4 dòng `Started` (J1–J4):

```bash
docker logs liveclip-spark
```

### 3. Dùng

Mở http://localhost:8700, bấm **Mở phòng** rồi chọn một trong ba:

- **Link TikTok live**: dán link phòng live hoặc tên kênh, chọn thời gian theo dõi.
- **Video có sẵn trên máy**: phiên đã có trong `data/`, phát ở tốc độ ×1 hoặc ×5, chọn từ phút đến phút.
- **Tải video lên**: file mp4, link mp4/m3u8, hoặc link Google Drive đã bật chia sẻ cho bất kỳ ai có đường liên kết.

Phòng mới hiện video, comment, lời host tô màu theo pha, món, thẻ món và clip. Khi phòng kết thúc, Airflow tự làm báo cáo (đặt `LIVECLIP_AUTO_PUSH_DRIVE=1` để đẩy cả lên Drive). Nút **Tải báo cáo (Excel)** và **Bản in** nằm ở cột "Món và clip".

Trang phụ: Kafka UI http://localhost:8088, Spark UI http://localhost:4040, Airflow http://localhost:8081 (mật khẩu `admin`: `docker exec liveclip-airflow cat /opt/airflow/standalone_admin_password.txt`).

### 4. Tắt và chạy lại

```bash
docker compose -f docker/compose.yml stop
```

Kafka không lưu dữ liệu ra ổ đĩa, nên sau khi tạo lại container thì checkpoint của Spark không còn khớp. Lệnh dưới dọn để chạy lại từ đầu: **xoá checkpoint, topic và các bảng kết quả trong Postgres**, giữ cache LLM.

```bash
bash stream/reset.sh
```

Khởi động lại `api` sẽ tắt các phòng đang chạy. Mỗi giờ live tốn khoảng 0,4 USD gọi LLM.
