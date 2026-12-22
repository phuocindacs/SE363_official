# SE363 – LiveClip-VN

Đồ án môn SE363 (UIT) · Phát triển ứng dụng trên nền tảng dữ liệu lớn.

Từ một phiên TikTok Live bán hàng tiếng Việt: tách từng sản phẩm, gán pha bán hàng cho từng câu, chọn clip highlight 30–90 giây và điền thẻ sản phẩm. Hệ thống chạy được cả trên phiên live thật: Kafka, 4 job Spark, Postgres, trang web phòng live và Airflow làm báo cáo cuối phiên.

**Link nhanh:**
- **Bộ dữ liệu đã chia tập** (pha câu: train / dev / test; LLM: tập phát triển / tập kiểm tra giữ riêng): [LiveClip/dataset](https://drive.google.com/open?id=1Jne8F3ZxREVRpVgzOQialiulmedfeIR2)
- **Video và dữ liệu thô** của từng phiên: [LiveClip/raw](https://drive.google.com/drive/folders/1FJfSrWt5Q2JheQ8lgQ7UDHLKrZPn3Dqi)
- **Báo cáo và clip** các phòng live chạy bằng hệ thống: [LiveClip/online](https://drive.google.com/drive/folders/1A8EPOIMa0OCjv0gyVEJ3m6JrtMJDGhf7)

## Cấu trúc repo

| Thư mục | Làm gì |
|---------|--------|
| `collect/` | Thu thập phiên live: video, comment, người xem, sự kiện ghim giỏ |
| `asr/` | Chép lời host (PhoWhisper-large; Gipformer khi live), thêm dấu câu, cắt câu |
| `model/` | Phân loại pha từng câu: PhoBERT 3 nhóm ×5 + LightGBM |
| `llm/` | Tách món, thẻ món, giám khảo LLM, gọi API và tính tiền |
| `highlight/` | Chọn clip highlight, chấm clip bằng LLM |
| `pipeline/` | Chạy cả chuỗi offline trên một phiên |
| `stream/` | Pipeline online: Kafka, Spark J1–J4, Postgres, API và trang web, báo cáo cuối phiên |
| `airflow/`, `docker/` | DAG báo cáo cuối phiên; cấu hình Docker |
| `video/` | Hàm dùng chung để mở video cho ffmpeg (đọc thẳng trên Drive qua rclone). Xuất clip mp4 nằm ở `stream/export_worker.py` |

## Kết quả chính (cấu hình chốt)

| Phần | Kết quả | Đo trên |
|------|---------|---------|
| Pha từng câu (3 nhóm, macro-F1) | 0,815 | tập test, chữ PhoWhisper |
| | 0,809 | tập test, chữ Gipformer như lúc live |
| Tách món (Gemini 3 Flash), F1 biên món ±15 giây / ±30 giây | 0,73 / 0,84 (cách đổi ghim giỏ: 0,34 / 0,47) | tập kiểm tra giữ riêng |
| Thẻ món: tên đúng | 87% đoạn nhãn, 82% cả chuỗi | tập kiểm tra giữ riêng, 71 món |
| Clip Đạt + Tạm trùng clip đáp án | 94% đoạn nhãn, 82% cả chuỗi | tập kiểm tra giữ riêng, 71 món |
| Tiền LLM khi live | 0,4–0,6 USD mỗi giờ | các phòng live thật 8–12/12 |

**Vì sao 3 nhóm pha:** nhóm bắt đầu với 7 pha (macro-F1 0,61) rồi gộp còn 3 nhóm, vì shop chỉ cần biết host đang giới thiệu món, đang chốt giá hay đang nói chuyện khác. F1 từng pha, thí nghiệm so 3 nhóm với 7 pha và phần thông tin bị mất khi gộp ở [highlight/so_pha.md](highlight/so_pha.md).

Chi tiết từng phần ở README của thư mục tương ứng, nhất là [stream/README.md](stream/README.md) và [model/README.md](model/README.md).

## Nhóm

| GitHub | MSSV | Họ tên | Phụ trách |
|--------|------|--------|-----------|
| [phuocindacs](https://github.com/phuocindacs) | | | Bước 1, 3 |
| [vanductan-NLT](https://github.com/vanductan-NLT) | | | Bước 2, 4 |

## Pipeline dữ liệu

```
TikTok Live ─▶ [1] Thu thập ─▶ raw (Drive) ─▶ [2] Kiểm tra, dọn ─▶ manifest.csv
                                   │                                    │
                                   └──────▶ [3] ASR ─▶ transcript.json ─┴─▶ [4] Cắt câu ─▶ sentences.json ─▶ (nhãn)
```

| Bước | Code | Chạy ở đâu | Đầu vào | Đầu ra |
|------|------|------------|---------|--------|
| 1. Thu thập | `collect/collect_live.py`, `collect/kaggle_collect.ipynb` | Kaggle (CPU) hoặc máy local | Danh sách kênh `collect/channels_v3.csv` | Mỗi phiên một thư mục `tt_<kênh>_<YYYYMMDD_HHMM>/` trên Drive |
| 2. Kiểm tra, dọn | `collect/sessions.py` | Máy local, đọc Drive qua rclone | Thư mục phiên trên Drive | Cờ `exclude` trong `meta.json`, `data/manifest.csv` |
| 3. ASR | `asr/transcribe.py`, `asr/kaggle_asr_1.ipynb` | Kaggle GPU T4 x2 | `video.mp4` của các phiên trong `asr/plan.csv` | `transcript.json` (Silero VAD + PhoWhisper-large) |
| 4. Cắt câu | `asr/resegment.py` | CPU | `transcript.json` + `data/manifest.csv` | `sentences.json` (thêm dấu câu bằng vibert-capu, cắt theo nghĩa) |

Bước 3 chạy song song trên 2 GPU, mỗi GPU một phần của `asr/plan.csv`. Bước 1 và bước 3 đẩy kết quả thẳng lên Google Drive bằng rclone. Nhãn và cách chia tập mô tả ở mục **Nhãn** bên dưới.

## Dữ liệu

| Bộ | Link | Nội dung |
|----|------|----------|
| **Dataset đã chia tập** | [LiveClip/dataset](https://drive.google.com/open?id=1Jne8F3ZxREVRpVgzOQialiulmedfeIR2) | `1_pha_cau_phobert/`: câu kèm pha, chia train / dev / test, hai bộ chữ PhoWhisper và Gipformer. `2_tach_mon_the_mon_llm/`: cửa sổ câu kèm món, đoạn, highlight, giá, công dụng, chia tập phát triển / tập kiểm tra giữ riêng. Có README mô tả từng trường |
| **Video raw** | [LiveClip/raw](https://drive.google.com/drive/folders/1FJfSrWt5Q2JheQ8lgQ7UDHLKrZPn3Dqi) | Mỗi phiên một thư mục: `video.mp4`, `comments.jsonl`, `shop_events.jsonl`, `viewers.jsonl`, `captions.jsonl`, `meta.json`, `transcript.json`, `sentences.json` |
| Manifest | [manifest.csv](https://drive.google.com/file/d/1a-Nh3Pd3rv4kBbB7z5ymCOqiFcCsu-Aa/view) | Mọi phiên đã quay (81 phiên): giờ quay, số comment, số câu, link video, `use` = 1 là dùng được, `use` = 0 kèm lý do ở `exclude_reason` |
| Phòng live | [LiveClip/online](https://drive.google.com/drive/folders/1A8EPOIMa0OCjv0gyVEJ3m6JrtMJDGhf7) | Mỗi phòng live chạy bằng hệ thống: báo cáo HTML, bảng Excel, clip mp4 |

### Phiên loại khỏi dữ liệu thô

Đã quay 81 phiên (95,1 giờ). Loại 30 phiên, còn **51 phiên dùng được** của 18 shop (`use = 1` trong `manifest.csv`, lý do ở cột `exclude_reason`). Phiên bị loại không xoá khỏi Drive, chỉ đánh dấu `exclude` trong `meta.json`.

| Số phiên | Phiên | Lý do |
|----------|-------|-------|
| 8 | Baseus (`baseus.vietnam.official_20261025_0201`, `_0850`, `_1043`, `20261027_0034`, `_0236`, `_0437`, `_0639`, `_0841`) | Host AI: khung hình có nhãn "AI-generated content". Xem video thấy host AI ở mọi khung giờ nên loại cả shop |
| 5 | Vinamilk (`vinamilk.official_20261027_0033`, `_0148`, `_0349`, `_0534`, `_0736`) | Host AI, comment gần như toàn của tài khoản trợ lý AI của shop |
| 16 | FPT Shop, các mảnh dưới 4 phút (`fpt_retail_live_20261030_1456`, `_1900`, `_1903`, `_1903_p2`, `_1906`, `_1949` đến `_2014`) | Luồng đứt liên tục (lỗi giải mã) nên mỗi mảnh quá ngắn để gán sản phẩm |
| 1 | `babibo.kid_20261027_0938` | Host nép ngoài khung hình, chỉ đọc lại một đoạn kịch bản chung chung, 0 comment |

Trong 51 phiên dùng được, 6 phiên bỏ tiếp, không có trong bộ dataset:

| Phiên | Lý do |
|-------|-------|
| `fpt_retail_live_20261030_1418`, `_1428`, `_1436`, `_1447`, `_1934` | 5 mảnh FPT dài nhất, nhưng chữ ASR méo rất nặng |
| `ugreenvietnam_20261027_0034` | Không bán món nào |

Ngành thực phẩm bỏ khỏi phạm vi từ 29/10 vì chỉ có một shop (Vinamilk). Phiên Vinamilk còn lại `vinamilk.official_20261027_0801` giữ lại và chỉ nằm ở phía train.

Các thư mục `LiveClip/dataset`, `LiveClip/raw`, `LiveClip/online` và file `manifest.csv` mở cho mọi người có link (chỉ xem). Bộ `dataset` không có tên hay mã người xem. Thư mục `raw` có lời bình luận của người xem trong `comments.jsonl`, mã người xem đã được băm (`user_hash`). Dữ liệu chỉ dùng cho nghiên cứu trong môn học, không đăng lại video.

## Nhãn

Nhãn đặt trên câu của `sentences.json` (đầu ra bước 4), gồm 3 tầng từ thô đến chi tiết.

| Tầng | Đặt trên | Trả lời |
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

**Đơn vị và cửa sổ nhãn.** Mỗi câu của `sentences.json` (mã `s0001…`) mang đúng một nhãn pha. Mỗi phiên có nhãn trong một cửa sổ 40 phút, chọn đoạn có nhiều sản phẩm được ghim giỏ khác nhau nhất. Phiên dùng làm test có thêm cửa sổ thứ hai (hậu tố `__w2`).

### Chia train và test

Chia theo `shop_group`: một shop chỉ nằm ở một phía, để model không học thuộc cách nói của chính shop sẽ bị chấm. Phía của từng phiên ghi ở cột `phia` của `phien.csv` trong bộ dataset. Sau khi loại phiên (mục "Phiên loại khỏi dữ liệu thô" ở trên) còn 45 phiên, 49 bản nhãn (4 phiên test có thêm cửa sổ thứ hai).

| Phía | Số shop | Số bản nhãn | Số câu | Số món |
|------|---------|-------------|--------|--------|
| `train` | 12 | 36 | 12.226 | 285 |
| `test` | 5 | 9 | 3.884 | 71 |
| `bo` | 2 (cùng shop với test) | 4 | 1.367 | 32 |

- **Shop train:** anker, babibo, canifa, cocoon, concung, coolmate, lemonade, philips, realpewpew, sony, sunhouse, vinamilk.
- **Phiên test** (trong bộ dataset gọi là tập kiểm tra giữ riêng): 5 shop, mỗi shop một phiên, thuộc 5 ngành:

  | Phiên | Shop | Ngành | Cửa sổ | Câu | Món |
  |-------|------|-------|--------|-----|-----|
  | `tt_prettyskin.vietnam_20261027_0922` | prettyskin | mỹ phẩm | 1, 2 | 346, 297 | 7, 9 |
  | `tt_bibomartofficial_20261027_0803` | bibomart | mẹ và bé | 1, 2 | 349, 435 | 13, 8 |
  | `tt_yodyofficial.studio_20261025_1647` | yody | thời trang | 1, 2 | 601, 574 | 3, 3 |
  | `tt_locknlockvietnam_20261025_1103` | locknlock | gia dụng | 1 | 451 | 12 |
  | `tt_ugreenofficial.vn_20261027_0803` | ugreen | điện tử | 1, 2 | 456, 375 | 9, 7 |

- **Phía `bo`:** 4 phiên khác của các shop test. Chúng không dùng cho train, để shop test không lọt sang train, và cũng không đưa vào test: `tt_locknlockvietnam_20261025_2237`, `tt_locknlockvietnam_20261027_0932`, `tt_yodyofficial.studio_20261025_0727`, `tt_yodyofficial.studio_20261025_0937`.
- **Chỉ học pha:** 9 phiên gần như không bán hàng (babibo_0730, coolmate_1013, coolmate_2250, sunhouse_2310, philips_1416, philips_1617, sony_1415, realpewpew_0631, realpewpew_0630) chỉ dùng để học nhãn pha, không dùng khi học hay chấm tách món và highlight (trong bộ dataset: `dung_cho` = `chi_pha`).
- **Pha câu có thêm tập `dev`:** 3 shop phía train (babibo, canifa, lemonade) tách ra làm `dev`, dùng để dừng sớm khi học PhoBERT.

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
- **Khoá khác** (gửi riêng trong nhóm, không lên git): `data/.secrets/rclone.conf` để đọc, ghi Drive; `LIVECLIP_SALT` trong `docker/.env`, hoặc file `collect/.salt`, để mở phòng từ link TikTok live.

`data/` phải là thư mục thật trong repo. Junction hoặc symlink trỏ sang nơi khác sẽ thành link hỏng trong container.

### 2. Bật

```bash
docker compose -f docker/compose.yml up -d kafka kafka-ui postgres spark export api airflow
```

Đợi tới khi Spark in đủ 4 dòng `Started` (J1–J4):

```bash
docker logs liveclip-spark
```

Kiểm container cắt clip đang chạy, lệnh dưới phải ra `true`:

```bash
docker inspect -f "{{.State.Running}}" liveclip-export
```

Nếu ra `false`: `export` đã thoát vì bật lên trước khi Kafka sẵn sàng (`NoBrokersAvailable` trong `docker logs liveclip-export`). Món và thẻ vẫn ra nhưng không có clip mp4. Bật lại bằng lệnh dưới, kể cả khi phòng đang chạy; các clip đang chờ sẽ được cắt bù:

```bash
docker start liveclip-export
```

### 3. Dùng

Mở http://localhost:8700, bấm **Mở phòng** rồi chọn một trong ba:

- **Link TikTok live**: dán link phòng live hoặc tên kênh, chọn thời gian theo dõi.
- **Video có sẵn trên máy**: phiên đã có trong `data/`, phát ở tốc độ ×1 hoặc ×5, chọn từ phút đến phút.
- **Tải video lên**: file mp4, link mp4/m3u8, hoặc link Google Drive đã bật chia sẻ cho bất kỳ ai có đường liên kết.

Đừng dò hay mở nhiều kênh TikTok liền nhau: TikTok sẽ chặn tạm (`RateLimited`), và phòng mở ngay sau đó có thể bị báo nhầm là "live giới hạn 18+". Gặp lỗi này thì chờ vài phút rồi mở lại, hoặc đổi kênh.

Phòng mới hiện video, comment, lời host tô màu theo pha, món, thẻ món và clip. Khi phòng kết thúc, Airflow tự làm báo cáo (đặt `LIVECLIP_AUTO_PUSH_DRIVE=1` để đẩy cả lên Drive). Nút **Tải báo cáo (Excel)** và **Bản in** nằm ở cột "Món và clip".

Trang phụ: Kafka UI http://localhost:8088, Spark UI http://localhost:4040, Airflow http://localhost:8081 (mật khẩu `admin`: `docker exec liveclip-airflow cat /opt/airflow/standalone_admin_password.txt`).

### 4. Tắt và chạy lại

```bash
docker compose -f docker/compose.yml stop
```

Bật lại thì chạy đúng lệnh `up -d` ở mục 2: Compose chờ Kafka và Postgres sẵn sàng rồi mới bật các service còn lại. Nếu bật tay bằng `docker start` hoặc thêm `--no-deps` thì Compose không chờ, phải tự đợi `docker inspect -f "{{.State.Health.Status}}" liveclip-kafka` ra `healthy` trước khi bật `export`.

Kafka không lưu dữ liệu ra ổ đĩa, nên sau khi tạo lại container thì checkpoint của Spark không còn khớp. Lệnh dưới dọn để chạy lại từ đầu: **xoá checkpoint, topic và các bảng kết quả trong Postgres**, giữ cache LLM.

```bash
bash stream/reset.sh
```

Khởi động lại `api` sẽ tắt các phòng đang chạy. Mỗi giờ live tốn khoảng 0,4–0,6 USD gọi LLM, tuỳ host nói nhiều hay ít và bán bao nhiêu món.
