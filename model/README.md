# Phân loại pha từng câu bằng PhoBERT

Gán một trong 7 pha (`INTRO`, `DEMO`, `BENEFIT`, `PRICE_DEAL`, `CTA`, `QA`, `FILLER`) cho từng câu của phiên live. Model: `vinai/phobert-base-v2` fine-tune, train trên Kaggle GPU T4. Mọi lệnh chạy ở gốc repo.

| File | Làm gì |
|---|---|
| `phase.py` | `prepare` (câu + nhãn + ngữ cảnh, tách từ, chia train/dev/test theo shop), `pack` (zip cho Kaggle), `train` (GPU), `eval` (báo cáo, không cần torch) |
| `make_phase_nb.py` → `kaggle_phase.ipynb` | Notebook Kaggle GPU. Sửa file `.py` rồi chạy lại, đừng sửa tay notebook |
| `phase_tpu.py` | `train` trên TPU bằng JAX (Kaggle TPU VM v5e-8); phần còn lại dùng chung `phase.py`. Xem mục "Train trên TPU" |
| `make_phase_tpu_nb.py` → `kaggle_phase_tpu.ipynb` | Notebook Kaggle TPU, chạy thẳng train thật (không có bước thử) |
| `test_phase.py` | Chạy thử trên dữ liệu giả, dòng cuối phải là `OK` (chưa bao phủ `phase_tpu.py`) |

## Các bước

1. Cài underthesea vào `.venv` (một lần; đã có trong `requirements.txt`):

   ```bash
   uv pip install --python .venv/Scripts/python.exe -r requirements.txt
   ```

2. Chuẩn bị dữ liệu. Mặc định đọc nhãn ở `data/labels/json` và chữ ở `data/.cache/gdrive_LiveClip_raw/<phiên>/`:

   ```bash
   .venv/Scripts/python model/phase.py prepare --labels data/processed/labels --test-shops bibomart,locknlock,prettyskin,ugreen,yody --dev-shops babibo,lemonade,canifa
   ```

   Nhãn đọc từ `data/processed/labels` (bản processed, link ở README). Shop test theo cách B (chốt 12/11). In số câu theo pha, theo ngành và theo phía train/dev/test.

   Dev chọn tay (13/11), không dùng `auto`: `auto` lấy concung + babibo + lemonade, khiến train không còn câu mẹ và bé nào trong khi test có 784 câu. Lựa chọn tay giữ ít nhất một shop mỗi ngành ở train. Kết quả chạy 13/11: train 10.826 câu / 9 shop, dev 1.400 / 3, test 3.884 / 5 (toàn bộ `reviewed`), bỏ 1.367 câu nháp của shop test. Dev chỉ có 70 câu QA nên chỉ dùng để chọn epoch.

3. Đóng gói rồi upload `data/handoff/kaggle_phase.zip` thành Kaggle Dataset:

   ```bash
   .venv/Scripts/python model/phase.py pack data/phase/split
   ```

4. Trên Kaggle: mở `model/kaggle_phase.ipynb`, làm theo ô đầu notebook (Add Input dataset, GPU T4 x2, Internet On). `MODE = "test"` trước, rồi `"full"` → Save Version.
5. Tải `phase_results.zip` trong Output, giải nén vào máy (vd `data/phase_runs/<ngày>/`), chấm lại hoặc so nhiều lần chạy:

   ```bash
   .venv/Scripts/python model/phase.py eval data/phase/split --pred data/phase_runs/<ngày>/runs/ctx2/pred_test.jsonl
   ```

## Đoạn pha và làm mượt (`smooth.py`)

Model đoán từng câu riêng. Đoạn pha là các câu liền nhau cùng pha. `smooth.py` đo độ vụn của đoạn (số đoạn, biên ±5s/±15s, đoạn khớp tIoU ≥ 0,5) và thử làm mượt bằng Viterbi trên xác suất trong `pred_*.jsonl` (phạt đổi pha λ, hoặc xác suất chuyển pha học từ train). λ chọn trên dev, chấm trên test. Chạy trên CPU, vài giây:

```bash
.venv/Scripts/python model/smooth.py data/phase/split data/phase_runs/<ngày>/runs/ctx2_s1 --out data/phase_runs/<ngày>/smooth
```

Kết quả 13/11 (test cách B, 9 cửa sổ). Nhãn người có khoảng 166 đoạn mỗi cửa sổ 40 phút, đoạn trung vị 8,3 giây: chính người gán cũng đổi pha rất thường xuyên.

| | câu F1 | đoạn / cửa sổ | biên ±5s | biên ±15s | đoạn F1 |
|---|---|---|---|---|---|
| biên ngẫu nhiên, cùng số biên | | 166 | 0,53 | 0,69 | |
| ctx2, không làm mượt | 0,61 | ~194 | 0,71 | 0,78 | 0,44 |
| ctx2, phạt λ = 1 | 0,61 | ~144 | 0,68 | 0,77 | 0,42 |
| ctx0, không làm mượt | 0,59 | ~254 | 0,69 | 0,74 | 0,41 |
| ctx0, phạt λ = 1–1,5 | 0,60–0,61 | 153–191 | 0,68–0,71 | 0,76–0,78 | 0,41–0,43 |

- ctx2 vụn hơn nhãn không nhiều (khoảng 17% đoạn thừa), nên làm mượt không giúp: mọi số đều giảm nhẹ. Dùng ctx2 không làm mượt.
- ctx0 vụn (thừa khoảng 53% đoạn), làm mượt kéo ctx0 lên gần ctx2. Ngữ cảnh ±2 câu đã có tác dụng như làm mượt.
- Xác suất chuyển pha học từ train kém hơn phạt đều.
- Biên ±15s gần mức ngẫu nhiên (0,69) nên ít ý nghĩa với đoạn ngắn như vậy. Nên báo biên ±5s (0,71 so với 0,53 ngẫu nhiên).

## Gộp nhiều lần chạy, chỉnh prior (`ensemble.py`)

Không cần GPU: đọc xác suất trong `pred_dev.jsonl` / `pred_test.jsonl`, trung bình các lần chạy, thử chia cho prior train mũ `a` (chọn trên dev) để bù chuyện train lệch tỉ lệ pha so với test.

```bash
.venv/Scripts/python model/ensemble.py data/phase/split data/phase_runs/<ngày>/runs/ctx2_s1 data/phase_runs/<ngày>/runs/ctx2_s2 data/phase_runs/<ngày>/runs/ctx2_s3 --name ctx2
```

Kết quả 15/11 trên 3 seed ctx2 của lần 13/11: từng seed 0,606 / 0,615 / 0,614; gộp 0,613; gộp + prior (a = 0,3) 0,612. Không thêm được gì: 3 seed gần như đoán giống nhau.

## Chạy Kaggle từ máy bằng CLI (`kaggle_run.py`)

Thay bước 3–5 ở trên: không cần mở web để upload, bấm Save Version hay tải Output. Viết 13/11, chưa chạy với tài khoản thật.

- **Đăng nhập một lần** (Kaggle CLI 2.2.5 đã có trong `requirements.txt`): chạy `.venv/Scripts/kaggle auth login` trong terminal, đăng nhập trên trình duyệt. Token lưu ở `~/.kaggle`, không nằm trong repo. Kiểm bằng `python model/kaggle_run.py whoami`.
- **Cả vòng một lệnh**, sau khi `prepare` + `pack`:

  ```bash
  .venv/Scripts/python model/kaggle_run.py run
  ```

  Lệnh này upload `data/handoff/kaggle_phase.zip` thành version mới của dataset riêng tư `liveclip-phase` (tạo mới nếu chưa có) và chờ dataset xử lý xong. Sau đó nó đẩy `kaggle_phase.ipynb` lên notebook riêng tư `liveclip-phase-gpu` với `MODE = "full"`, GPU T4 x2, Internet on, rồi chạy luôn (tương đương Save & Run All). Cứ 60 giây hỏi trạng thái một lần cho tới khi xong. Cuối cùng kéo `phase_results.zip` và log về `data/phase_runs/<YYYYMMDD_HHMM>/`, giải nén và in `so_sanh/report.txt`.
- **Từng bước**: `data`, `push [--mode test]`, `wait`, `pull`. Muốn dùng dataset hay notebook khác thì thêm `--dataset <slug>` / `--kernel <slug>`.
- File notebook trong repo vẫn để `MODE = "test"`; script chỉ đổi `MODE` trong bản đẩy lên (`data/handoff/kaggle_cli/kernel/`).

## Train trên TPU (Kaggle TPU VM v5e-8, JAX)

Viết 13/11/2026, **chưa chạy lần nào** (không trên TPU, cũng không trên CPU): lần đầu chạy trên Kaggle là lần thử đầu tiên.

- **Cách chạy**: bước 1–3 như trên (`prepare`, `pack`, upload dataset; zip đã kèm `phase_tpu.py`). Trên Kaggle mở `kaggle_phase_tpu.ipynb`, Settings → Accelerator **TPU VM v5e-8**, Internet On, rồi Save Version → Save & Run All. Notebook chạy `ctx2` rồi `ctx0` lần lượt (mỗi lần train dùng cả 8 chip) và ghi `phase_results.zip` như bản GPU; `phase.py eval` đọc được kết quả.
- **Hạn mức**: Kaggle cho TPU tối đa 20 giờ mỗi tuần, 9 giờ mỗi phiên ([trang TPU của Kaggle](https://www.kaggle.com/docs/tpu)).
- **Vì sao JAX, không phải PyTorch trên TPU**: JAX là đường gốc của TPU, cả bước train được jit thành một chương trình XLA; PyTorch trên TPU phải qua lớp riêng, chậm hơn với model nhỏ batch nhỏ như PhoBERT-base. Thêm nữa PyTorch/XLA đã bị Google tuyên bố thay bằng TorchTPU ([Cloud TPU docs](https://docs.cloud.google.com/tpu/docs/pytorch-on-tpu): "TorchTPU replaces PyTorch/XLA", bản 0.2.0 còn mới), và `transformers` 5.x (bản ghim ở đây) đã bỏ Flax. Nên `phase_tpu.py` tự dựng RoBERTa encoder + đầu phân loại bằng JAX, trọng số lấy từ model PyTorch của HF nạp trên CPU; khi lưu thì chép ngược vào model HF (`model/` dùng lại được ở demo).
- **Tự đối chiếu**: lúc bắt đầu, so logits JAX với PyTorch (float32, 8 câu); lệch quá 2e-3 thì dừng, khỏi train cả buổi trên model nối sai. `--no-check` để bỏ.
- **Khác bản GPU** (khi so số):

  | | GPU (`phase.py`) | TPU (`phase_tpu.py`) |
  |---|---|---|
  | Độ chính xác | fp16 autocast + GradScaler | bf16 cho phép nhân ma trận, cộng dồn/LayerNorm/softmax float32, trọng số float32 |
  | Batch | 32 trên 1 GPU | `--batch-size` 32 là batch **toàn cục**, 4 câu mỗi chip; phải chia hết cho 8 |
  | Hình dạng | độ dài chuỗi tuỳ ý theo batch | độ dài làm tròn lên bội của `--bucket` 64; batch cuối thiếu bị bỏ (dưới 32 câu mỗi epoch, trộn lại mỗi epoch) |
  | Còn lại | AdamW 3e-5, warmup 10%, giảm tuyến tính, cắt gradient 1,0, trọng số lớp `sqrt`, chọn epoch theo dev, dừng sớm | giữ nguyên; AdamW viết tay, cùng công thức với `torch.optim.AdamW` |

- **Epoch 1 chậm hơn**: mỗi hình dạng tensor mới (tối đa 4 độ dài × train, 4 × dev/test) phải biên dịch, khoảng nửa đến một phút mỗi hình (ước lượng, chưa đo). Cache biên dịch ở `/tmp/jax_cache` nên cấu hình thứ hai chạy nhanh hơn.
- **Đừng `import jax` trong kernel notebook**: libtpu chỉ cho một process giữ TPU; notebook kiểm TPU bằng process con và chạy train bằng subprocess.
- **Chỗ dễ vỡ lần đầu** (đã nghĩ tới nhưng chưa thử): image TPU của Kaggle không có sẵn JAX (notebook tự cài `jax[tpu]` nếu thiếu `jax`); tên khoá state dict của `transformers` 5.21 khác dự kiến (báo rõ khoá thiếu); HBM đủ chỗ (model 135M tham số, mỗi chip giữ một bản đủ, dư nhiều).
- **Thử logic không cần TPU** (cần venv có `jax`, `torch`, `transformers==5.21.0`, `underthesea` không cần vì dữ liệu đã tách từ):

  ```bash
  python model/phase_tpu.py train data/phase/split --out runs/thu --cpu --limit 200 --epochs 1 --no-save --bootstrap 0
  ```

## Dữ liệu

- Mỗi phiên lấy **một** bản nhãn: `reviewed`, rồi `manual`, rồi `draft` (tên cũ `gold_corrected`, `gold_scratch`, `silver` được đổi tương ứng).
- Chữ câu chọn theo mã trong file nhãn: `s…` đọc `sentences.json`, `u…` (dòng VAD cũ) đọc `transcript.json`.
- Câu chưa có pha (vd câu ASR bịa) bị bỏ.
- Mỗi dòng lưu tối đa 3 câu trước và 3 câu sau trong cùng phiên, kể cả câu ngoài cửa sổ gán. Lúc train chọn số câu bằng `--prev`/`--next`.
- Chia theo `shop_group` của `model/batches.csv`, mỗi shop chỉ ở một phía:
  - shop trong `--test-shops` vào test, và chỉ lấy nhãn người (`manual`/`reviewed`). Nháp của shop test bị bỏ hẳn: không vào test vì chưa qua người, không vào train vì lộ shop. Realpewpew là shop KOL duy nhất: cho vào test thì mất hết nháp của nó ở train.
  - `--dev-shops` (mặc định `auto`) để chọn epoch: tự chọn vài shop khoảng 15% số câu, bỏ qua shop quá lớn. Dev nhận cả nháp.
  - `--train-only-shops` (mặc định `vinamilk,fptshop`) không bao giờ vào test hay dev.
  - còn lại vào train.
- `--allow-draft-test` cho nháp vào test, **chỉ để thử pipeline** khi chưa có nhãn người. Báo cáo sẽ in cảnh báo.
- Kết quả ghi vào `--out` (mặc định `data/phase/split`): `train.jsonl`, `dev.jsonl`, `test.jsonl`, `split.json` (tham số, công cụ tách từ, số câu, danh sách phiên và phía của từng phiên).

## Tách từ: underthesea 9.5.0

PhoBERT học trên chữ đã tách từ (âm tiết trong một từ nối bằng `_`, vd `sản_phẩm`), nên đầu vào phải tách từ giống vậy. Chọn underthesea vì:

- Có wheel sẵn cho Windows Python 3.12 (`.venv`) và Linux Python 3.13 (Kaggle), đã kiểm bằng `uv pip compile` ngày 07/11. Không cần Java. Model tách từ đi kèm gói, chạy offline. Phụ thuộc nhẹ: không kéo torch hay scikit-learn.
- Theo cùng chuẩn VLSP với RDRSegmenter (công cụ PhoBERT dùng khi pre-train), nên nối các từ ghép như RDRSegmenter, vd `nhưng_mà`, `năm_mươi`, `công_nghệ`.
- Nhanh: 483 câu Cocoon mất 0,6 giây; `prepare` 10.042 câu nháp cũ mất 26 giây.

Các lựa chọn khác:

- **VnCoreNLP (RDRSegmenter)**: khớp nhất với PhoBERT, nhưng cần Java, `pyjnius` và tải file jar cùng model. Thêm một bước dễ hỏng trên Kaggle và trên máy nhóm. Lần thử 07/11 bị chặn ở bước tải jar nên chưa so trực tiếp.
- **pyvi**: không còn được bảo trì từ 2019, báo `SyntaxWarning` trên Python 3.12, và ít nối từ hơn (để rời `nhưng mà`, `năm mươi`).

Hạn chế: chữ ASR viết thường, có lỗi chính tả, nên underthesea đôi khi nối sai (vd `video_bầu`, `ghi_mã_số`). Fine-tune bù được phần lớn chỗ lệch này.

Dữ liệu lên Kaggle đã tách từ sẵn, nên notebook không cài underthesea. Lúc chạy demo phải tách từ bằng **đúng** công cụ và phiên bản ghi trong `split.json`. Đổi công cụ thì phải `prepare` và train lại.

## Model

- Đầu vào: `<s> câu đang xét </s></s> các câu trước </s></s> các câu sau </s>`.
  - Câu đang xét đứng đầu, giữ tối đa một nửa `--max-len` (mặc định 256, trần của PhoBERT).
  - Phần còn lại chia đôi cho ngữ cảnh: câu trước giữ đoạn cuối, câu sau giữ đoạn đầu.
  - `--prev 0 --next 0` chỉ dùng câu đang xét.
- Mặc định 2 câu trước, 2 câu sau. Lúc chạy trong live, pha của một câu chỉ có sau khi host nói thêm 2 câu, tức khoảng 10 giây (câu trung vị 4,5 giây). Highlight vốn chỉ chốt sau khi bán xong món nên chờ vậy được. Cần pha ngay thì train với `--next 0`.
- **Comment người xem** (`--cmt N`, từ 15/11): `prepare` lưu cho mỗi câu tối đa 3 comment gần nhất trong khoảng từ 30 giây trước câu tới hết câu (`cmt`, `cmt_raw`; đổi khoảng bằng `--cmt-window`). `train --cmt 3` thêm đuôi `</s></s> comment` trước `</s>` cuối, tối đa 48 token gần nhất; câu không có comment thì đuôi rỗng. Không bật thì đầu vào y như cũ. Lý do: lỗi lớn nhất xoay quanh QA (CTA→QA, QA→FILLER, INTRO→QA), mà 69–70% câu QA có comment trong 30 giây trước, so với 15–29% ở CTA, INTRO. Lúc chạy live các comment này đã có khi câu vừa nói xong.
- Loss có trọng số lớp (`--class-weight sqrt`), vì `DEMO` chỉ chiếm khoảng 4% số câu.
- Mặc định AdamW, lr 3e-5, 5 epoch, batch 32, fp16 trên T4. Chọn epoch theo macro-F1 trên dev, dừng sớm nếu 2 epoch liền không tăng.
  - `--select last`: train đủ `--epochs`, giữ epoch cuối, dev chỉ in ra để xem. Notebook dùng cách này với 3 epoch từ 13/11, vì dev quá nhỏ (70 câu QA): lần chạy 13/11, dev macro-F1 của ctx2 nhảy 0,57 → 0,62 → 0,57 → 0,60 qua các epoch.
  - `--train-frac 0.5`: chỉ lấy 50% số câu train, lấy trọn phiên theo `--seed`; dev và test giữ nguyên. Dùng để vẽ learning curve.
- `train` ghi vào `--out`:
  - `pred_dev.jsonl`, `pred_test.jsonl`: pha dự đoán và xác suất 7 pha.
  - `log.jsonl`, `config.json`, `report.txt`, `report.json`.
  - `model/` (~540 MB). Bỏ qua bằng `--no-save`.
- Notebook (từ 13/11) chạy 12 lần, mỗi GPU lấy lần kế tiếp khi xong lần trước (ước tính của Claude, chưa đo: khoảng 30 phút):
  - `ctx2_s1..3` và `ctx0_s1..3`: ngữ cảnh ±2 câu so với chỉ câu đó, 3 seed mỗi bên. Chỉ seed 1 lưu model.
  - `ctx0_f25_s1..2`, `ctx0_f50_s1..2`: learning curve (25%, 50% số câu train). Nếu F1 còn tăng mạnh từ 50% lên 100% thì thêm dữ liệu còn đáng.
  - `large_ctx0_s1..2`: `vinai/phobert-large`, lr 2e-5.
  - Tên `<cấu hình>_s<seed>` thì `eval` gom các seed: in trung bình ± sd, min–max, F1 từng pha trung bình, và hiệu từng cặp cấu hình kèm khoảng tin cậy bootstrap theo phiên. Test chỉ có 5 phiên nên khoảng tin cậy rộng.

## Đọc báo cáo

- **Tập chấm**: test. Test trống thì chấm dev, nhưng dev đã dùng để chọn epoch nên số đó cao hơn thật.
- **Macro-F1**: trung bình F1 trên các pha có trong nhãn của tập chấm. Kèm khoảng tin cậy 95%, tính bằng bootstrap theo **phiên** vì các câu trong một phiên không độc lập.
- **Mốc so sánh**, đều học trên cùng tập train:
  - đoán hằng (luôn trả pha nhiều nhất);
  - Naive Bayes (đặc trưng ở `pipeline/tien_ich.py`, prior đều), một bản chỉ dùng câu đó, một bản thêm 1 câu trước và 1 câu sau.

  Số 0,48 trong `feasibility.py` chấm kiểu khác: lần lượt bỏ từng shop ra làm test. Vì vậy không so thẳng với số ở đây được, phải so với dòng Naive Bayes trong cùng báo cáo.
- **Hiệu model − Naive Bayes**: kèm khoảng tin cậy. Khoảng nằm hẳn trên 0 thì model hơn rõ. Khoảng chứa 0 thì chưa phân biệt được.
- **Các cột phụ**: F1 từng pha (P/R/F1), ma trận nhầm, macro-F1 theo ngành, bỏ câu `unsure`, và gộp 2 cặp INTRO+BENEFIT, PRICE_DEAL+CTA (2 cặp người gán hay lệch nhau).

## Chạy thử ngày 07/11 trên nháp cũ (chỉ để kiểm pipeline, không phải kết quả)

Lệnh dùng nháp đợt đầu của Claude (40 phiên, dòng `u…`):

```bash
.venv/Scripts/python model/phase.py prepare --labels data/labels/cu/silver --test-shops prettyskin,bibomart,babibo,canifa,philips,sony,ugreen --allow-draft-test --out data/phase/thu_nhap_cu
```

| | train | dev | test |
|---|---|---|---|
| câu | 7.234 | 1.508 | 1.300 |
| phiên / shop | 28 / 8 | 6 / 2 (coolmate, locknlock) | 6 / 5 |
| DEMO | 254 (4%) | 68 (5%) | 50 (4%) |

Kết quả:

- Riêng realpewpew chiếm 3.133 câu train (43%).
- Philips và Sony chưa có nháp cũ nên test chỉ có 5 shop.
- Naive Bayes ±1 câu trên tập test này đạt macro-F1 0,55 [0,47; 0,60].
- `pack` ra zip 1,2 MB.

## Test

```bash
.venv/Scripts/python model/test_phase.py
```

`.venv` không có torch, nên lệnh trên chỉ kiểm `prepare`, `eval`, `pack` và in "bỏ qua train". Muốn kiểm cả train trên CPU (RoBERTa tí hon, khoảng 15 giây), tạo một venv riêng ngoài repo:

```bash
uv venv ../lc-ml --python 3.12
```

```bash
uv pip install --python ../lc-ml/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cpu
```

```bash
uv pip install --python ../lc-ml/Scripts/python.exe "transformers==5.21.0" underthesea==9.5.0
```

```bash
../lc-ml/Scripts/python model/test_phase.py
```

Notebook Kaggle cũng chạy test này trước khi train.

## DEMO từ hình: linear probe trên vector ảnh CLIP (22/11, `model/demo_probe.py`)

Mỗi câu (đúng các câu của `data/phase/split`) lấy trung bình vector CLIP ViT-B/32 (`video/embed.py`, khung mỗi 5 giây,
`data/frames_probe/`) trong [start − 2,5s, end + 2,5s], biến thể `ctx` nối thêm trung bình câu trước + sau; hồi quy
logistic cân lớp (numpy). Độ phạt và biến thể chọn bằng CV để-một-shop-ra trên train; ngưỡng và trọng số ghép với
PhoBERT ctx2 (trung bình 3 seed, lần 13/11) chọn trên dev; test chạy một lần. Kết quả ở `data/demo_probe/`.

- CV train (213 câu DEMO / 10.826): F1 DEMO tốt nhất 0,07 (`ctx`, λ 0,1). Ảnh gần như không đoán được DEMO ở shop chưa thấy.
- Test (171 câu DEMO / 3.884), ngưỡng chọn trên dev: **PhoBERT 0,374**, ảnh 0,081, ghép 0,377. Theo shop: locknlock
  0,27 / 0,28 / 0,27; yody 0,44 / 0,19 / 0,44; prettyskin 0,27 / 0 / 0,29; ugreen 0 / 0,03 / 0.
- **Kết luận: vector ảnh toàn khung + probe tuyến tính không giúp DEMO** (vector CLIP mô tả cả cảnh/shop chứ không bắt
  thao tác tay; 2% câu là DEMO; mỗi shop quay một kiểu). Phát hiện phụ có ích: **hạ ngưỡng DEMO của PhoBERT** (ngưỡng
  0,07 chọn trên dev thay vì lấy pha xác suất cao nhất) nâng DEMO F1 test từ 0,33 lên 0,37 mà không train lại.
- Hướng còn lại nếu làm tiếp DEMO: đặc trưng cục bộ (cắt vùng tay/sản phẩm, model hành động trên đoạn video), hay
  fine-tune VLM trên khung DEMO của train (Kaggle GPU); hoặc chỉ dùng thao tác mỹ phẩm VLM đọc được ("thoa", P 0,40)
  làm bằng chứng cho phần lý do highlight.

## Fine-tune VLM cho DEMO (22/11, `model/demo_vlm.py`)

Hướng này nảy ra sau khi probe CLIP ở trên không giúp (số đó có cả test), tức là thử sau khi đã
xem test. Mọi lựa chọn (3 epoch cố định, ngưỡng, trọng số ghép) đều không nhìn test; test chấm một lần.

- **Model:** Qwen3-VL-2B-Instruct + LoRA r16 (peft 0.22.0, gắn cả phần chữ `q/k/v/o_proj` lẫn khối ảnh `qkv/proj`),
  fp16 + gradient checkpointing trên T4. Hỏi "host có đang thử/dùng sản phẩm trước camera không", lấy logit hai token
  đầu của "Có"/"Không" ở vị trí cuối, CE hai lớp; điểm = xác suất "Có".
- **Đầu vào:** tối đa 4 khung (mỗi 5 giây, 252×448, `data/frames_probe/`) đều trong [start − 2,5s, end + 2,5s] của
  câu. Biến thể `img` chỉ có hình, `imgtext` thêm lời host của câu.
- **Dữ liệu:** cùng câu và cùng chia với PhoBERT (`data/phase/split`): train 10.826 câu / 213 DEMO (cocoon 113),
  dev 1.400 / 83 (lemonade, canifa), test 3.884 / 171 (yody 117). Mỗi epoch lấy mọi câu DEMO + 4 lần câu khác (một
  nửa từ INTRO/BENEFIT).
- **Chạy:** `python model/demo_vlm.py pack` → `python model/kaggle_run.py run --job demo [--mode test]` (notebook
  `kaggle_demo_vlm.ipynb`, sinh từ `make_demo_vlm_nb.py`; 2 biến thể × 2 seed chia 2 GPU T4, ~27 phút train + ~15
  phút chấm mỗi lần, cả notebook 1 giờ 43 phút) → `python model/demo_vlm.py eval data/demo_vlm/<giờ>`. Kết quả lần
  đầu ở `data/demo_vlm/20261122_1322/` (`report.txt`).

Kết quả test (F1 DEMO, ngưỡng chọn trên dev, VLM lấy trung bình xác suất 2 seed; ghép = hồi quy logistic 2 đặc trưng
trên logit PhoBERT ctx2 và VLM, khớp trên dev):

| | test | locknlock (34) | prettyskin (12) | ugreen (8) | yody (117) |
| --- | --- | --- | --- | --- | --- |
| PhoBERT ctx2 (ngưỡng 0,07) | 0,374 | 0,27 | 0,27 | 0 | 0,44 |
| VLM `img` | 0,228 | 0,11 | 0,22 | 0 | 0,25 |
| ghép PhoBERT + `img` | 0,380 | 0,09 | 0,31 | 0 | 0,47 |
| VLM `imgtext` | **0,393** | 0,30 | 0,30 | 0 | 0,44 |
| ghép PhoBERT + `imgtext` | **0,413** | 0,13 | 0,36 | 0 | 0,50 |
| VLM `text` (chỉ lời host, không khung) | 0,351 | 0,18 | 0,30 | 0,18 | 0,43 |
| ghép PhoBERT + `text` | **0,428** | 0,26 | 0,31 | 0,15 | 0,51 |

- Biến thể `text` chạy sau (cùng ngày, `data/demo_vlm/20261122_1430/`, `report.txt` ở đó có đủ 3 biến thể; train
  ~11 phút mỗi lần vì không có hình, LoRA chỉ phần chữ).
- Từng seed `text`: 0,329 và 0,391. Bootstrap: `text` − PhoBERT −0,010 [−0,056, +0,101]; **ghép PhoBERT + `text` −
  PhoBERT +0,053 [+0,012, +0,078]**, cách duy nhất có khoảng không chứa 0.
- Từng seed `imgtext`: 0,299 và 0,361 (một seed lẻ thua PhoBERT; trung bình 2 seed mới hơn). `img`: 0,232, 0,241.
- Bootstrap theo phiên (test chỉ có 5 phiên, 2.000 lần, ngưỡng cố định): `imgtext` − PhoBERT +0,027 [+0,001,
  +0,074]; ghép − PhoBERT +0,026 [−0,091, +0,091]. Chỉ 5 phiên nên khoảng rất rộng; ghép chưa phân biệt được với PhoBERT.
- **Đọc:** hình một mình (`img`) vẫn kém PhoBERT, nhưng khá hơn hẳn probe CLIP (0,08), nghĩa là fine-tune có học được
  chút thao tác. `imgtext` ngang hay nhỉnh hơn PhoBERT và precision 0,45. Chưa tách được phần hơn là nhờ hình hay nhờ
  model ngôn ngữ lớn hơn PhoBERT đọc lời host: cần thêm biến thể chỉ chữ (cùng Qwen3-VL, không khung) để biết.
- **Sau khi có `text`:** `imgtext` − `text` = +0,04 nhưng hai seed cùng biến thể đã lệch nhau 0,06, nên **hình đóng góp
  rất ít hoặc chưa đo được**. Phần hơn chủ yếu đến từ việc ghép thêm một model đọc chữ thứ hai (Qwen) với PhoBERT.
  Nếu dùng: ghép PhoBERT + Qwen3-VL `text` (rẻ hơn, không cần khung hình). Nút thắt là ít câu DEMO train (213, nửa
  là cocoon) chứ không phải lệch lớp (đã lấy mẫu lại + chọn ngưỡng trên dev). ugreen 8 câu DEMO cả ba đều 0.
  Chạy thật tốn 2 lần gọi VLM 2B mỗi câu (2 seed), nặng hơn PhoBERT nhiều.
- **Quyết định: không gom thêm DEMO ở bản này.** DEMO tùy cách bán của từng shop: 5 trên 17 shop không có câu nào
  (concung, sunhouse, vinamilk, babibo, bibomart), còn yody và cocoon chiếm 230/467 câu. Gom thêm từ các shop hay demo sẽ
  làm train lệch về thời trang và mỹ phẩm. Hệ thống dùng 3 nhóm pha nên DEMO nằm trong BAN, và highlight gần như
  không đổi khi gộp (`highlight/README.md`, thí nghiệm ở `highlight/so_pha.md`). Nếu sau này cần lại pha DEMO riêng thì phải gán thêm câu DEMO ở nhiều shop khác nhau.

## PhoBERT 3 nhóm (24/11, nhánh ba-lop)

`phase.py regroup` đổi nhãn của `data/phase/split` (đúng các câu, cách chia 13/11) sang 3 nhóm: BAN = INTRO + DEMO +
BENEFIT, GIA_CHOT = PRICE_DEAL + CTA, KHAC = QA + FILLER → `data/phase/split_g3`; train/eval đọc bộ nhãn từ
`split.json`. ctx2, 3 epoch, 3 seed trên Kaggle (`data/phase_runs/20261124_0252`). Test:

| | macro-F1 | acc | BAN | GIA_CHOT | KHAC |
| --- | --- | --- | --- | --- | --- |
| PhoBERT 3 nhóm (3 seed) | **0,783 ± 0,003** | 79% | 0,79 | 0,83 | 0,73 |
| PhoBERT 7 pha rồi cộng xác suất theo nhóm (`merge_classes.py`) | 0,79 | 79% | 0,80 | 0,84 | 0,73 |
| Naive Bayes 3 nhóm ±1 câu | 0,72 | 73% | 0,74 | 0,79 | 0,63 |

Train thẳng 3 nhóm không hơn train 7 pha rồi gộp: không cần model riêng, giữ 7 pha vẫn ra được số 3 nhóm. Số 3 nhóm
cao hơn 7 pha (0,61) phần lớn vì ít lớp (đoán bừa 3 lớp ~0,33); kappa 7 pha 0,60, gộp 3 nhóm 0,69.

**24/11 Daniel chốt 3 nhóm cho hệ thống** (pipeline và highlight mặc định `--groups 3`, model là lần `20261124_0252`).
0,78 cao hơn 0,61 phần lớn vì bài toán ít lớp hơn, không phải model tốt hơn; DEMO vẫn yếu (0,33)
nhưng nằm trong BAN cùng INTRO, BENEFIT.

## PhoBERT + LightGBM (25/11, `model/stack.py`)

Câu hỏi của Daniel: đưa xác suất PhoBERT vào một model ML (LightGBM) cùng các thông tin PhoBERT không thấy thì có hơn
không. Cách làm:

1. **Dự đoán chéo** (Kaggle, `data/phase_runs/20261125_0018`, ~1 giờ): PhoBERT 3 nhóm ctx2 seed 1
   train 5 lần, mỗi lần bỏ một phần shop train ra (`phase.py train --holdout-shops`, ghi `pred_oof.jsonl`): realpewpew
   | coolmate + philips | sunhouse + anker | concung + sony | cocoon + vinamilk (shop cùng ngành chia ra các phần khác
   nhau). Mỗi câu train có xác suất từ model chưa thấy shop của nó; câu dev, test lấy trung bình 5 model.
2. **LightGBM** trên 6 bộ đặc trưng cộng dồn: A xác suất của câu; B + 3 câu trước, 3 câu sau, trung bình các câu
   trước; C + chữ (số, từ giá, từ kêu chốt, từ hỏi đáp, tốc độ nói); D + comment trước và trong câu; E + đổi ghim; F +
   vị trí trong món do Gemini tách (không dùng nhãn món). Trọng số lớp căn bậc hai như PhoBERT.
3. **Chọn trên train:** CV bỏ từng shop ra trên train + dev (12 shop, 12.226 câu); test chạy một lần.

CV (PhoBERT dự đoán chéo: 0,786), hiệu so với PhoBERT trên cùng câu, khoảng tin cậy theo phiên:

| bộ | 50 vòng | 100 vòng | 300 vòng |
| --- | --- | --- | --- |
| A | | +0,001 | −0,004 |
| B | | −0,004 | −0,008 |
| C | | −0,002 | −0,008 |
| D | +0,010 | +0,007 | +0,001 |
| E | +0,010 | +0,007 | +0,001 |
| F | **+0,013 [+0,005, +0,022]** | +0,010 [+0,001, +0,019] | +0,003 |

(Cột 50 vòng thêm sau khi thấy 100 vòng hơn 300, vẫn chỉ trên train.) Chọn F, 50 vòng. Test (chạy một lần):

| test, 3.884 câu | macro-F1 | BAN | GIA_CHOT | KHAC |
| --- | --- | --- | --- | --- |
| PhoBERT 3 nhóm train cả train (24/11), seed 1 / 2 / 3 | 0,782 / 0,786 / 0,781 | 0,78 | 0,83 | 0,73 |
| PhoBERT trung bình 5 model bỏ shop (cùng đầu vào với LightGBM) | 0,787 | 0,78 | 0,84 | 0,74 |
| **PhoBERT + LightGBM (F, 50 vòng)** | **0,815** | 0,81 | 0,87 | 0,77 |

Hiệu so với trung bình 5 model +0,028 [+0,010, +0,051]; so với từng seed train cả train +0,029 đến +0,034 (khoảng
dưới từ +0,011). Theo ngành: thời trang (yody) 0,71 → 0,78, các ngành khác +0,01–0,03. KHAC: P 0,65 → 0,82, R 0,85 →
0,73. Đóng góp trong model cuối (gain): A 73%, B 17%, F 4%, D 3%, C 2%, E 0%.

Đọc kết quả: hơn rõ trên test, nhưng phần lớn nhờ LightGBM đọc lại xác suất của chính PhoBERT và câu lân cận, học
từ xác suất dự đoán chéo (đúng tình huống shop lạ: PhoBERT đoán KHAC quá tay, train 44% câu KHAC, test 27%). Comment,
ghim, chữ, vị trí trong món góp khoảng 9%. CV chỉ +0,013 nên mức thật có lẽ +0,01–0,03. **25/11 Daniel chốt dùng làm model pha** (xem đoạn cuối mục này). Trước đó lúc
chạy cần xác suất của cả 5 model PhoBERT (hoặc model train cả train, chưa thử ghép), model LightGBM lưu lại, và vị trí
trong món (có sau khi tách món).

Có hơn đều không (`stack.py check`, cùng cấu hình, test dùng lại file dự đoán đã ghi): CV bỏ từng shop hơn PhoBERT ở
10/12 shop (thua realpewpew −0,003, sony −0,006; kiểm dấu p 0,04), phần lớn +0,00–0,03, canifa +0,09; test hơn ở cả 5
phiên (bibomart +0,013, ugreen +0,011, prettyskin +0,018, locknlock +0,034, yody +0,066; p 0,06 vì chỉ 5
phiên). Hơn đều nhưng nhỏ, trừ thời trang (canifa, yody). Lệnh chạy lại:

```bash
.venv/Scripts/python model/stack.py cv --run 20261125_0018
```

```bash
.venv/Scripts/python model/stack.py test --run 20261125_0018 --set F --rounds 50
```

```bash
.venv/Scripts/python model/stack.py check --run 20261125_0018 --set F --rounds 50
```

**Đưa vào pipeline (25/11).** `stack.py save --run 20261125_0018 --set F --rounds 50` train model cuối trên train +
dev (đúng model đã chấm test) và lưu `model/stack_g3.txt` (LightGBM, 268 KB) + `model/stack_g3.json` (bộ đặc trưng),
kèm dự đoán test `data/phase_runs/20261125_0018/runs/stackF50_s1/pred_test.jsonl` cho `highlight/chon_hl.py`.
`pipeline/run_session.py` lấy xác suất PhoBERT của 5 model bỏ shop, tách món, rồi dùng `stack.unit_features` (cùng
hàm lúc train; tách hàm xong dự đoán test giống hệt bản trước) với vị trí trong món của chính lần chạy. Thử trên
prettyskin_0922 cả phiên (dùng lại tách món và thẻ đã lưu, không gọi API): 643 câu PhoBERT + LightGBM, 296 câu ngoài
cửa sổ nhãn vẫn Naive Bayes; 3/15 clip đổi. Highlight test gần như không đổi (`highlight/README.md`). Test nhỏ:
`model/test_stack.py`.

**Chạy PhoBERT cho phiên mới (25/11).** Lần đầu train 5 model với `--no-save` nên không còn trọng số. Chọn trên dev
(`stack.py source`, LightGBM học lại chỉ trên train): lúc chạy dùng trung bình 5 model bỏ shop (stack 0,770 trên dev)
hơn dùng 1 model train cả train (0,744; hiệu −0,027 [−0,048, +0,005]); trung bình 5 PhoBERT cũng hơn 1 PhoBERT (0,724 so
với 0,704). Nên train lại 5 model có lưu trọng số fp16 (`phase.py train --save-fp16`, ~270 MB mỗi model, Kaggle,
`data/phase_runs/20261125_0105`, tải bằng `kaggle_run.py pull --models`). Lần này là bản chính: nhãn trùng lần
trước 99,3% câu; LightGBM train lại trên dự đoán chéo mới, cùng cấu hình F / 50 vòng, test 0,815 so với trung bình 5
PhoBERT 0,785 (+0,030 [+0,013, +0,054]); hơn ở 5/5 phiên test, CV bỏ từng shop 8/12 shop (lần trước 10/12). Model
`model/stack_g3.*` lưu từ lần này.

`phase.py predict --runs <thư mục lần train>... --sessions <phiên> --out <file>` chạy PhoBERT cho phiên bất kỳ (CPU
được; ngữ cảnh, tách từ như prepare; nhiều --runs thì trung bình). Kiểm trên ugreen (phiên test): 831 câu có nhãn chênh
tối đa 0,0009 so với dự đoán trên Kaggle, trùng nhãn 100%; CPU máy này ~8 phút cho 1.272 câu × 5 model (~13 câu/giây
mỗi model). Cài cho `.venv` (một lần):

```bash
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cpu
```

```bash
uv pip install --python .venv/Scripts/python.exe "transformers==5.21.0"
```

Trọng số (1,3 GB) nằm ở `data/phase_runs/20261125_0105/runs/g3oof_f*/model/`, không đưa lên git; máy khác tải từ Drive
(`rclone copy gdrive:LiveClip/models/phase_runs/20261125_0105 data/phase_runs/20261125_0105`), hoặc bằng
`python model/kaggle_run.py --token-file <token của tài khoản đã train> pull --job phase --models`.

**Chữ Gipformer (25/11).** Cùng cách làm trên chữ Gipformer (`phase.py regroup data/phase/split_gip` →
`data/phase/split_gip_g3`, 5 model bỏ shop có trọng số, Kaggle, `data/phase_runs/20261125_0146`; LightGBM cùng
cấu hình F / 50 vòng, `stack.py --split data/phase/split_gip_g3 test ...`). Test, 3.880 câu chung với bản PhoWhisper
(`stack.py compare`, khoảng tin cậy theo phiên):

| | PhoWhisper | Gipformer | Gipformer − PhoWhisper |
| --- | --- | --- | --- |
| PhoBERT, trung bình 5 model | 0,785 | 0,793 | +0,008 [−0,001, +0,021] |
| PhoBERT + LightGBM | 0,815 | 0,813 | −0,002 [−0,019, +0,015] |

Trên chữ Gipformer LightGBM hơn PhoBERT +0,020 [+0,002, +0,036], 4/5 phiên test. Hai bộ chữ ngang nhau cho pha, nên
chạy live bằng Gipformer (CPU) không mất gì ở khâu pha; trọng số Gipformer có sẵn ở
`data/phase_runs/20261125_0146/runs/g3oof_f*/model`. Pipeline mặc định vẫn PhoWhisper. Vị trí trong món (bộ F) của bản
Gipformer vẫn lấy từ tách món Gemini trên chữ PhoWhisper (chưa chạy Gemini trên chữ Gipformer; bộ F chỉ góp ~4%).

## Gemini đọc thêm pha (25/12, `model/doc_pha.py`)

Câu hỏi: một LLM đọc chữ theo đúng định nghĩa 7 pha thì có giúp gì cho PhoBERT + LightGBM không?

Cách làm: Gemini 3 Flash (suy nghĩ `minimal`) đọc từng khúc 40 câu, trả một pha cho mỗi câu. Pha của câu, của 2 câu
trước và 2 câu sau thành bộ đặc trưng G, thêm vào bộ A–F. LightGBM giữ nguyên tham số và 50 vòng.

Train + dev, bỏ từng shop ra (12 shop, 12.226 câu), macro-F1 3 nhóm:

| Cách | macro-F1 | BAN | GIA_CHOT | KHAC |
|---|---|---|---|---|
| PhoBERT + LightGBM | 0,799 | 0,78 | 0,80 | 0,81 |
| Gemini một mình | 0,784 | 0,73 | 0,82 | 0,81 |
| **Ghép cả ba** | **0,842** | 0,83 | 0,85 | 0,85 |

Test (5 shop, 3.884 câu), chạy sau khi đã khoá prompt và tham số; Gemini đọc 3 lần để xem có may rủi không:

| Cách | macro-F1 | BAN | GIA_CHOT | KHAC | hơn [95%] | shop hơn / kém |
|---|---|---|---|---|---|---|
| PhoBERT + LightGBM | 0,815 | 0,81 | 0,87 | 0,77 | | |
| Gemini một mình | 0,783 | 0,77 | 0,85 | 0,73 | −0,033 [−0,047; −0,022] | 0 / 4 |
| **Ghép, lần 1** | **0,842** | 0,84 | 0,90 | 0,79 | +0,027 [+0,016; +0,035] | 5 / 0 |
| Ghép, lần 2 | 0,839 | 0,84 | 0,90 | 0,78 | +0,024 [+0,012; +0,033] | 4 / 0 |
| Ghép, lần 3 | 0,841 | 0,84 | 0,90 | 0,79 | +0,026 [+0,012; +0,034] | 4 / 1 |

- Gemini một mình kém PhoBERT + LightGBM, nhưng hai bên sai ở những câu khác nhau nên ghép lại thì hơn cả hai.
- Đọc nhiều lượt hay cho suy nghĩ kỹ hơn chỉ thêm dưới 0,01 trên train + dev, nên giữ một lượt.
- **Clip không tốt lên theo.** Trên train + dev, cắt clip bằng pha mới thì số món có clip trùng clip người chọn không
  tăng. Đưa cả pha đúng hoàn toàn vào công thức cắt clip cũng gần như vậy: chỗ giới hạn clip là mốc món và công thức,
  không phải pha. Vì vậy khi chạy live chỉ nhãn pha của câu dùng bản ghép, còn clip vẫn cắt như cũ.

Tốn khoảng 0,06 USD mỗi 1.000 câu. Mặc định tắt, bật bằng `LIVECLIP_PHASE_LLM=1` (xem `stream/README.md`). Làm lại:

```bash
.venv/Scripts/python model/doc_pha.py run --provider kaggle     # đọc train, dev, test → data/phase/gemini_pha/
.venv/Scripts/python model/stack.py cv   --run 20261125_0105 --gem data/phase/gemini_pha --sets F --rounds 50
.venv/Scripts/python model/stack.py save --run 20261125_0105 --gem data/phase/gemini_pha --set F --rounds 50
```
