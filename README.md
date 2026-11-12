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
| Processed | [LiveClip/processed/labels](https://drive.google.com/drive/folders/1lygly7YCsoqHjTDYEiIURfrm74AptX5O) | Nhãn cuối của mỗi phiên, mỗi phiên một file `<phiên>.json` (cửa sổ gán thứ hai có hậu tố `__w2`) |
| Split | [split.csv](https://drive.google.com/file/d/1Wmt7DERvHoApOTl882FFu7dmdY5BsgFI/view) | Mỗi phiên (và cửa sổ) một dòng: shop, ngành, số câu, số món, phía `train` / `test` |

Thư mục Drive để chế độ Restricted vì `comments.jsonl` có lời người xem. Ai cần dùng thì bấm **Request access**. Dữ liệu chỉ dùng cho nghiên cứu trong môn học, không đăng lại video.

## Gán nhãn

Nhãn gán trên `sentences.json` (đầu ra bước 4), theo 3 tầng từ thô đến chi tiết.

| Tầng | Gán cho | Trả lời |
|------|---------|---------|
| 1. Product segment | Khoảng thời gian + `product_id` | Đang bán sản phẩm nào, từ đâu đến đâu? |
| 2. Pha | Từng câu, một trong 7 nhãn | Câu này đang giới thiệu, demo, nói công dụng, báo giá, kêu chốt, trả lời hay ngoài lề? |
| 3. Highlight + thẻ sản phẩm | Mỗi sản phẩm một cửa sổ 30–90 giây | Nếu chỉ đăng một clip thì cắt đoạn nào? Thẻ ghi gì: giá gốc, giá sale, công dụng chính |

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

**Chia train và test** theo `shop_group`, để cùng một shop không nằm ở cả hai phía. Phía của từng phiên ghi ở cột cuối của `split.csv`.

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
