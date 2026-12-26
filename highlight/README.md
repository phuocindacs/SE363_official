# Highlight kèm lý do

Khâu "extraction + explanation" của đề tài: mỗi món một clip 30–90 giây và câu giải thích vì sao chọn. `chon_hl.py` làm đúng luật chọn clip của người gán (mục 4.3 quy trình v4) bằng một công thức chấm điểm, không train model:

1. **Ứng viên:** mọi cửa sổ bắt đầu và kết thúc ở biên câu, dài 30–90 giây, nằm trọn trong một đoạn của món. Đoạn dưới 30 giây thì lấy cả đoạn (`short`).
2. **Điểm** = tổng có trọng số của: số giây `DEMO`, số giây `BENEFIT` (nhân xác suất pha), có câu báo giá, số comment, bắt đầu ở đầu đoạn món (đầu đoạn đầu tiên cao hơn), gần đầu đoạn, tránh `FILLER` ở hai đầu, không cắt ngang câu báo giá, độ dài.
3. **`weak_hl`:** dưới 8 giây demo + công dụng và không báo giá.
4. **Lý do:** ghép từ thành phần có trong clip: có demo, nêu công dụng, báo giá (mốc giờ, số câu, câu trích chắc nhất), số comment. Không gán tay, kiểm được bằng nhãn pha.

Trọng số chỉnh trên train (món và pha theo nhãn, dò từng trọng số, mục tiêu Hit@0.5), lưu `highlight/weights.json`. Pha dự đoán lấy từ PhoBERT ctx2 (trung bình 3 seed, `data/phase_runs/20261113_1802/runs/ctx2_s*/pred_test.jsonl`), tách món dự đoán từ Qwen cấu hình chốt. Từ 18/11 mặc định là v2 khúc 300 giây (`data/llm/qwen3.8-27b/seg_v2_think-disabled_json-on_t0_c300`, cấu hình chốt khi live; test công thức 39%, 60 giây đầu 34%, 9 món Qwen không ra); trước đó khúc 10 phút (`seg_v2_think-disabled_json-on_t0`, 45%); bản đọc cả cửa sổ (v1) chọn bằng `--qwen seg_v1_think-disabled_json-on_t0`.

```bash
.venv/Scripts/python highlight/chon_hl.py tune
```

```bash
.venv/Scripts/python highlight/chon_hl.py eval --side test
```

```bash
.venv/Scripts/python highlight/chon_hl.py show --side test --phase phobert --n 10
```

Test: `highlight/test_hl.py`. Đặt tên `chon_hl.py` vì `select.py` trùng module `select` của Python.

## Kết quả (17/11)

Nhãn: 46% clip bắt đầu trong 5 giây đầu đoạn món, 72% trong 30 giây, nên "60 giây đầu" là mốc mạnh. Train 251 món (weak_hl 92), test 71 món (weak_hl 13, có alt 33).

Hit@tIoU ≥ 0,5 so với highlight nhãn (trong ngoặc: khớp highlight hoặc alt), tIoU trung bình:

| | train, món + pha nhãn | test, món + pha nhãn | test, món nhãn + pha PhoBERT | test, món Qwen v1 + pha PhoBERT | test, **món Qwen v2** + pha PhoBERT |
|---|---|---|---|---|---|
| **công thức** | **78% (80%)**, 0,69 | **59% (75%)**, 0,52 | **63% (76%)**, 0,55 | **39% (54%)**, 0,34 | **45% (59%)**, 0,37 |
| 60 giây đầu | 63% (67%), 0,55 | 51% (58%), 0,44 | 51% (58%), 0,44 | 37% (48%), 0,31 | 35% (46%), 0,32 |
| ngẫu nhiên | 50% (53%), 0,47 | 42% (49%), 0,36 | 42% (49%), 0,36 | 28% (34%), 0,26 | 27% (32%), 0,26 |
| chỉ pha | 71% (73%), 0,62 | 52% (68%), 0,49 | 55% (70%), 0,50 | 32% (48%), 0,30 | 37% (54%), 0,34 |
| chỉ comment | 49% (53%), 0,46 | 37% (42%), 0,35 | 37% (42%), 0,35 | 24% (30%), 0,23 | 28% (35%), 0,23 |

weak_hl (P/R): test pha nhãn 0,64/0,54; pha PhoBERT 1,00/0,54 (7 đoán, 13 nhãn).

- **Công thức hơn mọi mốc ở mọi tầng**, kể cả 60 giây đầu (test +8 đến +12 điểm khi món đúng).
- **PhoBERT không làm hại highlight:** pha PhoBERT ra 63% so với pha nhãn 59% (71 món, 1 món = 1,4 điểm: ngang nhau). DEMO yếu (F1 0,33) không thành vấn đề ở mức cửa sổ.
- **Qwen v2 (theo khúc) ra 45%, hơn v1 39%:** trên test v2 sót ít món hơn (8 so với 13 món nhãn không ra món nào). Test nhỏ, coi là v2 không kém v1; vẫn hơn 60 giây đầu 10 điểm.
- **Tách món là chỗ mất nhiều nhất:** món Qwen v1 kéo xuống 39%. 13/71 món nhãn Qwen không ra món nào (tính trượt); trên 58 món ghép được khoảng 48%, vì clip phải nằm trong đoạn Qwen tách, đoạn lệch hay gộp thì clip lệch theo.
- Comment không giúp (dò trọng số đưa về 0), khớp nhận xét cũ.
- Train cao hơn test nhiều (78% so với 59%) ở cả mốc 60 giây đầu (63% so với 51%): highlight test khó hơn, không chỉ do chỉnh trọng số.

## Lý do kèm giá và công dụng từ thẻ món (17/11)

`show` và `export` đọc thẻ món của LLM (`--cards`, mặc định `deepseek-flash/v3`, cấu hình chốt cho thẻ món; khoá `<cửa sổ>__<món nhãn>`) rồi thêm vào lý do: giá bán (kèm giá gốc nếu cao hơn), báo lúc nào và **trong hay ngoài clip** (theo `price_time`), giá chưa rõ thì chép `price_hint`, và tối đa 2 công dụng (`claims`). Ví dụ:

> Clip 1:05:52–1:06:35: nêu công dụng 1:06:16 (2 câu…); báo giá 1:05:52 (3 câu…); 1 comment trong clip; giá 232k (gốc 363,7k) (báo lúc 1:04:30, ngoài clip); công dụng chính: dạng lỏng pha sẵn siêu tiện lợi; …

`export --side test` ghi mỗi món một dòng cho shop (tên, brand, ngành, giá, claims, clip, weak_hl, lý do) ra `data/highlight/bang_test_phobert.csv` (pha PhoBERT, món theo nhãn). Không đổi điểm Hit@0.5.

Trên test (thẻ DeepSeek): 20/71 món có giá bán; clip chứa câu báo giá ở 12 món, 8 món giá báo ngoài clip; 18 món chỉ có `price_hint`. Hướng sau: thêm đặc trưng "clip chứa `price_time` của thẻ" khi chấm cửa sổ (cần thẻ cho đủ món train để chỉnh trọng số; hiện DeepSeek mới chạy 40/285 món train).

Chưa làm: lý do khi món do Qwen tách (thẻ món theo món đoán, cần chạy `segment.py cards` với DeepSeek, tốn tiền), chạy theo live (chấm khi món vừa xong), so với LLM tự chọn clip.

## Pha có giúp highlight không (24/11, `eval --phase-off`)

`--phase-off` cho mọi câu xác suất 7 pha bằng nhau, giữ nguyên trọng số và các tín hiệu khác (vị trí đầu món, độ dài,
comment). Trọng số chỉnh trên train **có** pha nên bản không pha bị thiệt một chút (chưa chỉnh lại riêng).

| Hit@0.5 (hoặc alt) | có pha | không pha |
| --- | --- | --- |
| train, món nhãn, pha nhãn | 78% (80%) | 68% (71%) |
| test, món nhãn, pha nhãn | 59% (75%) | 61% (69%) |
| test, món nhãn, pha PhoBERT | 63% (76%) | 61% (69%) |
| test, món Qwen, pha PhoBERT | 44% (59%) | 38% (49%) |
| weak_hl recall test (món nhãn) | 0,54 | 0,23 |

Test 71 món: 2 điểm ≈ 1 món, 6 điểm ≈ 4 món, nên ở Hit@0.5 pha chỉ giúp ít hoặc chưa đo được; rõ hơn ở "hoặc alt"
(+7 đến +10) và ở cờ weak_hl. Train +10 nhưng trọng số chỉnh trên chính train. Công thức chỉ dùng 4 pha (DEMO,
BENEFIT, PRICE_DEAL, FILLER); INTRO, CTA, QA chỉ là "không phải 4 pha kia". Pha còn dùng để viết lý do ("có thoa thử",
"báo giá") và cờ weak_hl.

Mô phỏng PhoBERT chỉ phân biệt nhóm (`eval --phase-group 5|3`: xác suất nhóm chia đều cho các pha trong nhóm, giữ
trọng số), test Hit@0.5 (hoặc alt):

| | 7 pha | 5 nhóm | 3 nhóm | không pha |
| --- | --- | --- | --- | --- |
| món nhãn | 63% (76%) | 65% (72%) | 65% (75%) | 61% (69%) |
| món Qwen | 44% (59%) | 48% (59%) | 42% (55%) | 38% (49%) |

Mọi cột 7/5/3 chênh trong mức nhiễu (≤ 4 món): highlight không cần phân biệt pha chi tiết. Cái mất khi gộp 3 nhóm nằm
ở phần lý do (không còn tách "có thử sản phẩm", "nêu công dụng", "có câu hỏi") và ở cờ weak_hl, không ở Hit@0.5.

## Chấm clip theo thang điểm: LLM chấm, người kiểm một mẫu (25/11, `cham_clip.py`)

Cách mới (`thang_diem_clip_v1.md`): đưa mọi clip đạt, nên phải biết từng clip có đạt không. Daniel chọn cách 2:
Gemini 3 Flash (proxy Kaggle) chấm 5 tiêu chí cho mọi clip, người chấm một mẫu nhỏ để đo LLM khớp người tới đâu.

- `cham_clip.py clips --side train`: mọi clip không trùng nhau của từng món nhãn (như `topk` với k = 99, công thức
  3 nhóm, pha nhãn phía train) → `data/highlight/clips_train.json`: 826 clip, 251 món, 3,3 clip/món, 275 clip trùng clip
  người gán (tIoU ≥ 0,5).
- `cham_clip.py judge`: prompt `clip_j1` (5 tiêu chí của thang điểm, lời host quanh clip, câu trong clip đánh "»"), lưu ở
  `data/llm/google-gemini-3-flash-preview/clip_judge_clip_j1/`. Mức (đạt / tạm / không) tính từ tiêu chí bằng luật
  cố định `levels`, giống bảng "Điểm và ngưỡng", nên đổi ngưỡng không phải chấm lại. Thử 35 clip: JSON sạch 35/35, lý do
  hợp lý; khoảng 2.000 token ra mỗi clip (Gemini suy nghĩ ngầm), chấm hết 826 clip ước vài USD.
- `cham_clip.py trang --n 25`: 25 clip train (10 hạng 1, 8 hạng 2, 7 hạng 3+, rải 9 shop, seed 363) →
  `handoff/cham_clip.html` (mở offline, có link video tua sẵn) và `data/labels/kiem/cham_clip_items.json`. Người chấm
  trả lời 2 câu cảm nhận (đăng làm clip giới thiệu / chốt deal được không) rồi 5 tiêu chí 0–2. LLM đã chấm sẵn 25 clip
  này.
- `cham_clip.py tinh <file người> [file người khác]`: từng tiêu chí người với LLM (trùng hẳn, lệch ≤ 1, kappa), mức tính
  từ tiêu chí, ngưỡng điểm có khớp cảm nhận chung của người không, và người với người.

Chưa làm (chờ người chấm mẫu): chấm hết 826 clip train, chọn ngưỡng, sửa `chon_hl.py` sang "mọi clip đạt, không có thì
clip tốt nhất". Trên 35 clip thử, LLM cho "đạt" loại giới thiệu 67–87% clip: có vẻ dễ dãi, chờ số so với người.

## Pha PhoBERT + LightGBM (25/11, Daniel chốt)

Pha 3 nhóm mặc định giờ là PhoBERT + LightGBM (`model/stack.py`, macro-F1 test 0,815 so với PhoBERT 0,78):
`chon_hl.py` đọc dự đoán test ở `data/phase_runs/20261125_0105/runs/stackF50_s1` (lần có trọng số, 25/11), pipeline tính ngay sau bước tách món.
Số PhoBERT thuần: thêm `--phase-run 20261124_0252` (file báo cáo có hậu tố `_g3_g3ctx2`). Highlight gần như không đổi
(test, công thức, Hit@1 / Hit@3):

| | món nhãn | món Gemini | món Gemini từ 3 phút |
| --- | --- | --- | --- |
| PhoBERT | 63% / 87% | 54% / 72% | 37% / 70% |
| PhoBERT + LightGBM (lần 20261125_0018) | 66% / 86% | 54% / 72% | 37% / 70% |
| PhoBERT + LightGBM (lần 20261125_0105, bản chính, có trọng số) | 66% / 85% | 55% / 70% | 40% / 67% |

Đúng như đã thấy khi gộp 3 nhóm: highlight không nhạy với độ chính xác của pha; cái được là nhãn pha đúng hơn trong
bảng cho shop.

## Mặc định 3 nhóm (24/11, Daniel chốt)

Từ 24/11 hệ thống dùng pha 3 nhóm (BAN / GIA_CHOT / KHAC): `chon_hl.py` và `pipeline/run_session.py` mặc định
`--groups 3` (trọng số `weights_g3.json`, PhoBERT lần `20261124_0252`, không có `weak_hl`).

Vì sao 3 nhóm:

- **Đủ cho việc shop cần:** cắt clip, xem món nào đã báo giá và lúc nào nói ngoài lề, tô màu lời host trên trang. Cả ba
  chỉ cần biết host đang giới thiệu món, đang chốt giá hay đang nói chuyện khác.
- **Clip gần như không đổi:** Hit@0.5 trên món nhãn đều 63% với 7 pha và 3 nhóm; trên món máy tách chênh vài điểm,
  trong mức nhiễu (bảng ở mục "Nhánh ba-lop").
- **Nhãn pha hiện cho shop ít sai hơn:** macro-F1 0,78 so với 0,61 của 7 pha. Phần lớn chênh lệch là do bài ít lớp hơn,
  không phải do model giỏi hơn.
- **Không phụ thuộc pha hiếm:** DEMO chỉ có ở một số shop (số theo shop ở `model/README.md`).

Cái mất: pha không còn tách riêng đoạn thử món và đoạn nêu công dụng. Bù lại, lượt LLM chấm clip chỉ ra câu host thử món
và câu nêu công dụng làm bằng chứng (`cham_clip.py`, prompt `clip_j2`).

Kiểm lại 22/12: đưa nhãn 7 pha cho LLM không làm phần giải thích clip chi tiết hơn 3 nhóm, kể cả với nhãn đáp án. Bảng số
và giới hạn ở [so_pha.md](so_pha.md).

Các bảng trước mục này chạy 7 pha: muốn ra lại thì thêm `--groups 7` (vd `eval --side test --groups 7` → `eval_test.md`;
mặc định giờ ghi `eval_test_g3.md`; `topk`, `loss`, `viewers`, `viewgate` cũng thêm `_g3` vào tên file).
Top 3 clip với 3 nhóm (`topk --side test` → `topk_test_g3.md`), công thức, Hit@1 / Hit@3 / Hit@3 hoặc alt: món nhãn
63% / 87% / 93%, món Gemini 54% / 72% / 80%; món từ 3 phút trên món Gemini 37% / 70% / 87% (60 giây nối nhau 33% / 40%,
ngẫu nhiên 17% / 43%). `--phase-group`, `--phase-off` chỉ chạy với `--groups 7`. Chữ Gipformer
(`--text gip`) chưa có PhoBERT 3 nhóm: dùng `--groups 7 --phase-run 20261121_1728`. Kiểm 24/11: mặc định mới ra đúng
số 3 nhóm đã báo (test công thức: món nhãn 63%, alt 75%; món Gemini 54%, alt 63%), `--groups 7` ra đúng bảng cũ
(63% / 52%).

## Nhánh ba-lop (24/11): pha 3 nhóm thật, highlight do LLM

PhoBERT train thẳng trên 3 nhóm (`data/phase_runs/20261124_0252`, xem `model/README.md`). Công thức 3 nhóm
(`chon_hl.py --groups 3`, trọng số chỉnh trên train ở `weights_g3.json`: train 79% với nhóm theo nhãn; không có
weak_hl, lý do không viết bằng luật). `highlight/llm_hl.py` cho Claude Sonnet 5 (Kaggle Model Proxy) viết lý do cho clip
công thức (explain) hoặc tự chọn clip + lý do (pick); prompt h2 sửa sau khi đọc 6 món train (lý do hay nói "host thoa
thử/cho xem" dù chỉ có lời; câu thừa về mở/kết). Test chạy một lần (`eval_llm_test.md`):

| Hit@0.5 (hoặc alt) | công thức 7 pha | công thức 3 nhóm | Sonnet chọn | 60 giây đầu | ngẫu nhiên |
| --- | --- | --- | --- | --- | --- |
| món nhãn, pha PhoBERT | 63% (76%) | 63% (75%) | **72% (82%)** | 51% (58%) | 42% (49%) |
| món Qwen, pha PhoBERT | 44% (59%) | 38% (52%) | 39% (56%) | 35% (46%) | 27–28% (32%) |

- Từng món, Sonnet chọn so với công thức 3 nhóm: món nhãn thắng 14 thua 8 (sign test p 0,29), món Qwen 8/7: nhỉnh
  hơn khi món đúng nhưng chưa chắc; khi món do Qwen tách thì ngang, vì lỗi tách món lấn hết.
- Sonnet trả sai mã câu 1/135 lần (lùi về công thức).
- Kiểm bịa (`llm_hl.py check`; Qwen trường đang hỏng 24/11 đêm, trả "!!!!" và lỗi 500, nên giám khảo là DeepSeek
  flash, khác model viết): ý có trong lời host 96–98%, lý do không ý nào bịa 80–88% (explain nhãn 83%, Qwen 88%; pick
  nhãn 80%, Qwen 84%). Ý bị đánh không có: có ý thêm thật (giá cũ, công nghệ không nói trong clip), có ý giám khảo khắt
  khe ("đây là đoạn yếu").
- Chi phí Sonnet cả bước 24/11 (thẻ 2 bộ + highlight 4 bộ + thử train): 5,15 USD.

### Món do Gemini 3 Flash tách (24/11, khi Qwen trường hỏng)

`llm_hl.py --tier gemini` (thẻ Sonnet trên món Gemini v2c + soát 240s). Test, Hit@0.5 (hoặc alt):

| tầng món | công thức 3 nhóm | Sonnet tự chọn | 60 giây đầu | ngẫu nhiên | món không ra |
|---|---|---|---|---|---|
| món nhãn | 63% (75%) | 72% (82%) | 51% (58%) | 42% (49%) | 0 |
| món Qwen | 38% (52%) | 39% (56%) | 35% (46%) | 28% (32%) | 7 |
| **món Gemini** | **54% (63%)** | **52% (66%)** | 44% (54%) | 41% (49%) | 5 |

Tách món tốt hơn kéo highlight lên ~15 điểm; trên món LLM tách thì Sonnet tự chọn vẫn chưa hơn công thức.
Cả phiên prettyskin_0922 (2 giờ, `run_session.py --groups 3 --seg-provider kaggle2 --seg-model
google/gemini-3-flash-preview --card-provider kaggle2 --hl pick --hl-provider kaggle2`): 15 món (Qwen 18/11: 11 món,
m01 gộp 5 đoạn), 9,5 phút; m01 vẫn gộp combo Retinol 4 đoạn. Ra `data/pipeline/…_g3_hl-pick_seg-gemini-3-flash-preview/bang.md`.

### Vì sao highlight tụt khi dùng món Qwen (24/11, `chon_hl.py loss`)

Công thức 7 pha + PhoBERT, test, cấu hình tách món chính (Qwen v2c + soát 240s). Chấm từng món nhãn ở hai tầng (đoạn
món theo nhãn và theo Qwen), món trúng ở tầng nhãn mà trượt ở tầng Qwen xếp vào lý do đầu tiên khớp. Bảng ở
`highlight/loss_test_qwen3.8-27b.txt`.

- Trúng với món nhãn 45/71 (63%), với món Qwen 31/71 (44%): mất 18, được 4 (món nhãn trượt mà món Qwen trúng).
- Mất 18 món: Qwen không ra món 6 (gộp vào món khác 3, câu không vào món nào hoặc rải ra nhiều món 3); highlight nhãn
  phần lớn nằm ngoài đoạn món Qwen 5; đầu món lệch quá 15 giây 3; đầu món lệch dưới 15 giây nhưng clip chọn khác 4.
- Hai lý do đầu (11/18) là lỗi biên/ghép món, không sửa được ở khâu highlight. Lý do cuối do công thức thưởng clip bắt
  đầu ngay câu đầu món (`start`, `early`): đầu món lệch 10 giây là clip lệch theo.

**Mặc định đổi sang Gemini 3 Flash (24/11 tối, Daniel chốt).** `chon_hl.py eval|loss` đọc tách món từ `--seg`
(thư mục trong `data/llm`, mặc định `google-gemini-3-flash-preview/seg_v2c_t0_c300_split240`); số cũ của Qwen chạy
lại bằng `--qwen seg_v2c_think-disabled_json-on_t0_c300_split240`. Test, công thức 7 pha + PhoBERT: món Gemini 52%
(alt 65%), 5 món không ra; món Qwen 44% (59%), 7 món. `loss` trên món Gemini: trúng 37/71 (món nhãn 45), mất 10
(gộp vào món khác 4, câu không vào món nào 1, đầu món lệch > 15s 3, món Gemini trùm món khác 1, khác 1), được 2;
bảng ở `highlight/loss_test_google-gemini-3-flash-preview.txt`. Lỗi còn lại chủ yếu là gộp món.

### Top 3 clip mỗi món và thang điểm v1 (24/11 tối)

Theo ý Daniel: shop cần mỗi món vài clip để duyệt, không cần đoán trúng đúng một clip người chọn. Thang điểm nháp ở
`highlight/thang_diem_clip_v1.md` (4 tiêu chí: nhận ra món, lý do để mua, trọn ý, sạch; thêm giá cho loại "chốt deal";
ngưỡng đạt; chờ nhóm sửa). `chon_hl.py topk`: mỗi món 3 clip điểm cao nhất, bỏ clip chồng tIoU ≥ 0,3 với clip đã lấy
(k và ngưỡng đặt trước, không chỉnh trên test). Test (`highlight/topk_test.md`):

| món | cách | Hit@1 | Hit@3 | Hit@3 hoặc alt |
|---|---|---|---|---|
| nhãn, 71 | công thức | 63% | **86%** | 90% |
| nhãn, 71 | đoạn 60s nối nhau từ đầu món | 51% | 72% | 76% |
| nhãn, 71 | ngẫu nhiên | 49% | 75% | 87% |
| nhãn, món ≥ 3 phút (30) | công thức / 60s nối nhau / ngẫu nhiên | 37% / 33% / 27% | **77%** / 50% / 57% | 87% / 60% / 80% |
| Gemini tách, 71 | công thức | 52% | **72%** | 77% |
| Gemini tách, 71 | 60s nối nhau / ngẫu nhiên | 44% / 32% | 59% / 58% | 68% / 63% |
| Gemini tách, món ≥ 3 phút (30) | công thức / 60s nối nhau / ngẫu nhiên | 40% / 33% / 17% | **73%** / 40% / 43% | 87% / 60% / 57% |

Train (món + pha nhãn): công thức Hit@3 90%. Món ngắn thì 3 clip gần phủ hết món nên Hit@3 dễ cao (ngẫu nhiên có alt
87%); số đáng tin là món ≥ 3 phút, ở đó công thức hơn hai mốc rõ.

### Số người xem và comment (24/11 tối, `chon_hl.py viewers`)

`viewers.jsonl` có số người đang xem mỗi 2–5 giây (RoomUserSeqEvent), trung vị 9 người/phiên; không có lượt thích,
quà, chia sẻ (`collect_live.py` không nghe các sự kiện đó, đã ngừng quay 31/10). Với mỗi món nhãn, xếp clip người gán
trong mọi clip ứng viên theo từng đặc trưng (0,5 = không có tín hiệu):

| đặc trưng | train (219 món) | test (67 món) |
|---|---|---|
| người xem trung bình trong clip | 0,51 | 0,47 |
| người xem cuối − đầu clip | 0,51 | 0,54 |
| người xem 30s sau clip − cuối clip | 0,48 | 0,47 |
| số comment trong clip (+10s) | 0,51 | 0,49 |
| comment/phút trong clip | 0,47 | 0,48 |
| comment 30s sau clip | 0,49 | 0,49 |
| điểm công thức (trọng số chỉnh trên train) | 0,82 | 0,80 |

Không có tín hiệu: live ít người xem (trung vị 9), 50% clip người gán (test 61%) không có comment nào. Lưu ý nhãn
highlight do người chọn theo nội dung, nên phép đo này chỉ nói người xem/comment không giúp đoán clip người chọn; muốn
biết clip "được khán giả thích" thì cần số liệu khác (vd lượt xem khi đăng lại clip).

Chia theo độ đông (`--min-viewers/--max-viewers`, train): cửa sổ trung vị < 30 người (50 món) và ≥ 30 người (169
món) đều ~0,5; cửa sổ đông nhất trong dữ liệu (≥ 80 người, 84 món: cocoon, concung, realpewpew) người xem trung bình
0,49, tăng trong clip 0,54, comment 0,51. Kết luận chỉ đúng cho live đến ~170 người xem; kênh vài nghìn người (vd
CeraVe) chưa có dữ liệu.

### Lọc theo phân vị người xem của phiên (ý Daniel 24/11, `chon_hl.py viewgate`)

Ý tưởng: chuẩn hoá số người xem theo chính phiên (phân vị = tỉ lệ thời gian của phiên có ít người xem hơn), đoạn dưới
phân vị q thì không tính là highlight; chuẩn hoá nên dùng được cho live 10 người lẫn vài nghìn người. Đo trên món nhãn
(phân vị tính trên cả phiên, tức offline):

| | train (251 món) | test (71 món) |
|---|---|---|
| phân vị trung bình của clip người gán (mọi ứng viên) | 0,50 (0,48) | 0,51 (0,54) |
| clip người gán dưới p25 / dưới trung vị | 24% / 51% | 21% / 45% |
| món weak_hl so với món khác: phân vị TB, AUC | 0,49 / 0,51, 0,52 | 0,42 / 0,54, 0,62 (chỉ 13 món weak) |
| Hit@1 (alt), không lọc → lọc p25, bỏ hẳn | 80% → 65% (31 món không còn clip) | 76% → 66% (6 món) |
| Hit@1 (alt), lọc p25, món trống thì lấy lại mọi ứng viên | 80% → 77% | 76% → 75% |

Clip người gán rải đều theo phân vị người xem (đúng 1/4 nằm dưới p25), nên lọc chỉ làm mất clip tốt. Số người xem tăng
dần theo phiên (10% đầu phiên phân vị TB 0,40, đoạn 70–80% phiên 0,63), nên lọc theo phân vị sẽ cắt có hệ thống các món
bán đầu phiên. Chọn trên train: không lọc. Có thể ghi phân vị người xem lúc clip diễn ra vào bảng cho shop tham khảo.

## Mọi clip LLM cho đạt thay cho top 3 (26/11)

`cham_clip.py so --side train|test` (kết quả `data/highlight/so_chon_<phía>.md`). Ứng viên của mỗi món là mọi clip
không chồng nhau xếp theo công thức (`cham_clip.py clips`); LLM (Gemini 3 Flash, prompt `clip_j2`) chấm từng clip.
Cách mới (`chon_hl.passing_clips`): đưa mọi clip đạt ít nhất một loại (Giới thiệu hoặc Chốt deal), xếp theo điểm LLM;
món không có clip đạt thì đưa 1 clip tốt nhất nhãn "tạm, chưa đạt". Train dùng pha nhãn, test dùng pha PhoBERT +
LightGBM; cả hai dùng món nhãn. Trúng = có clip đưa ra chồng clip người gán (hoặc alt) tIoU ≥ 0,5.

| | train: clip/món | LLM cho đạt | LLM cho rớt | trúng | test: clip/món | LLM cho đạt | LLM cho rớt | trúng |
|---|---|---|---|---|---|---|---|---|
| top 1 công thức | 1,00 | 69% | 4% | 82% | 1,00 | 65% | 10% | 73% |
| top 3 công thức (cũ) | 2,07 | 52% | 11% | 89% | 2,31 | 55% | 9% | 92% |
| công thức, cùng số clip với cách mới | 1,55 | 68% | 4% | 87% | 2,00 | 63% | 6% | 87% |
| **mọi clip đạt, không có thì 1 clip tạm (mới)** | 1,55 | 88% | 1% | 82% | 2,00 | 93% | 1% | 83% |
| mới + luôn thêm top 1 công thức | 1,71 | 80% | 2% | 88% | 2,23 | 84% | 4% | 87% |

Clip trùng clip người gán (tIoU ≥ 0,5) mà LLM cho đạt: train 188/275 (68%), test 61/93 (66%).

- Cách mới đưa ít clip hơn top 3 (test 142 so với 164) mà tỉ lệ clip đạt 93% so với 55%. Tỉ lệ này do chính LLM chấm
  nên cách mới gần như đạt theo định nghĩa; trên 22 clip Tân chấm, clip LLM cho đạt loại Giới thiệu đúng 78%, nên đạt
  thật ước khoảng 0,93 × 0,78 ≈ 73%, top 3 khoảng 0,55 × 0,78 ≈ 43% (thô, giả định LLM sai như nhau ở hai cách).
- Đổi lại, trúng clip người gán thấp hơn: test 83% so với 92% (top 3) và 87% (công thức cùng số clip), tức khoảng
  3–6 món trên 71. Clip người gán thường ở đầu món, công thức được chỉnh để trúng nó; LLM chấm theo thang điểm (tên
  món, công dụng, trọn ý), nên hai thước đo không trùng nhau.
- Món có ≥ 1 clip đạt: test 61/71, train 205/251; 10 món test, 46 món train nhận clip tạm.
- Phân bố số clip: phần lớn món 1 clip; món rất dài nhiều clip (yody_1647 p01 áo gió, cả cửa sổ 40 phút, 19 clip đạt).
  Không giới hạn số clip theo ý Daniel 25/11; shop có thể cần xem 19 clip của một món.
- Mỗi clip ứng viên tốn một lời gọi LLM (~3.900 token ra, ~1 cent; test 352 clip ~4 USD).

## Đưa shop mọi clip đạt + tạm (27/11, Daniel chốt)

`pipeline/run_session.py` mặc định `--clips judged`: mỗi món lấy mọi clip không chồng nhau theo công thức
(`chon_hl.top_clips(..., 99, 0.3)`), LLM chấm từng clip (`cham_clip.judge_jobs`, Gemini 3 Flash qua proxy
`--clip-provider`, prompt `clip_j2`, cache ở `<thư mục phiên>/clip_judge_clip_j2/`), rồi `chon_hl.shop_clips` đưa mọi
clip **đạt hoặc tạm**, gom theo đoạn bán món (lần 1, lần 2… khi host quay lại món), trong đoạn thì đạt trước, tạm sau,
cùng mức theo hạng công thức. Món không có clip đạt hay tạm vẫn có 1 clip (hạng 1, ghi "chưa đạt"). Không giới hạn số
clip, shop tự chọn. Ra thêm `clips.csv` (mỗi clip một dòng) và danh sách clip trong `bang.md`; clip chính của dòng món
là clip mức cao nhất, cùng mức thì hạng công thức cao nhất. `--clips best` = 1 clip công thức như trước, không gọi LLM.

Số clip mỗi món nếu đưa đạt + tạm (món nhãn): train trung vị 2, TB 2,5, tối đa 18; test trung vị 3, TB 4,0, tối đa 39
(món bán gần cả cửa sổ). Chạy thử prettyskin_0922 cả phiên (2 giờ, 15 món): 99 clip ứng viên, 90 clip đưa shop,
LLM chấm ~3 phút, ~1,1 USD (vào 148 nghìn, ra 343 nghìn token). Nhận xét LLM đôi khi nhắc mã câu (s0036) và chữ ASR
méo; chưa sửa prompt (sửa thì phải chấm lại).

## Chấm clip bản clip_j4 (24/12, mặc định tắt)

`clip_j4` là `clip_j2` thêm hai chỗ, vẫn một lượt gọi mỗi clip:

- LLM trả thêm `canh_thu`: các câu host nói trong lúc đang thử món. Chỉ để gắn nhãn "có cảnh thử món", không cộng điểm.
- LLM hay kể câu kêu chốt, câu giá, câu tư vấn là lạc đề. Code chỉ giữ câu lạc đề mà model pha 3 nhóm cũng xếp vào KHAC.

Đo trên tập kiểm tra giữ riêng (336 clip, 71 món), trung bình 6 lượt chấm. Mức "đúng" của clip là đa số của ba LLM khác
(Claude Sonnet 5, gpt-oss-120b, DeepSeek V4.1 Flash); cảnh thử món và clip người chọn lấy theo nhãn người.

| | clip_j2 | clip_j4 |
|---|---|---|
| Bắt cảnh thử món, F1 | 0,66 | **0,81** |
| Clip đạt, F1 | 0,61 | **0,77** |
| Tìm được bao nhiêu clip đạt | 46% | **71%** |
| Clip cho đạt là đúng | **90%** | 83% |
| Món có clip đạt trùng clip người chọn | 40/71 | **51/71** |

- Được nhiều clip đạt hơn nhưng độ chính xác giảm thật (90% xuống 83%).
- Bản này được chọn sau khi đã xem kết quả tập kiểm tra một lần, rồi so lại trên tập phát triển, nên số trên có thể hơi
  lạc quan.
- Bật: `run_session.py --clip-prompt clip_j4`, hoặc `LIVECLIP_CLIP_PROMPT=clip_j4` khi chạy live. Test:
  `stream/test_clip_j4.py`.

## Điểm clip trên 100: bản clip_j5 (25/12, mặc định tắt)

`clip_j5` hỏi Gemini y hệt `clip_j4`, không thêm lượt gọi. Chỉ đổi cách tính: một điểm trên 100 thay cho 5 tiêu chí 0–2 và
hai loại Giới thiệu / Chốt deal.

| Mục | Tối đa | Cách tính |
|---|---|---|
| Lý do để mua | 40 | mỗi công dụng cụ thể 10, thử món có kết quả tính bằng 2 công dụng |
| Nhận ra món | 20 | nói tên trong 10 giây đầu 20, nói muộn 10, chỉ đọc mã 5 |
| Trọn ý | 20 | mở trọn 10, kết trọn 10 |
| Đúng món | 20 | trừ 2 điểm mỗi giây lạc đề |

- **Đạt:** từ 60 điểm và có ít nhất 2 lý do để mua. **Chưa đạt:** dưới 30 điểm, hoặc không biết đang bán gì. Còn lại **Tạm**.
- Giá không cộng điểm, chỉ ghi chú "có báo giá".
- Clip xếp trong cả món: Đạt trước, rồi Tạm, cùng mức thì theo điểm (điểm cao mà chỉ có một lý do để mua vẫn là Tạm, nên
  không được đứng trên clip Đạt). Trang phòng live và báo cáo ghi hạng, điểm từng mục, và clip còn thiếu gì để Đạt.

- **Cắt im lặng ở hai đầu** (`trim_silence`, 26/12): trước một khoảng trống từ 8 giây mà không có câu nào được LLM dẫn làm bằng
  chứng thì bỏ phần đó, clip bắt đầu ở câu sau; cuối clip cũng vậy. Có cảnh thử món thì giữ, vì host im lúc đó là đang thử. Clip
  còn lại phải từ 15 giây. Dựa vào giờ câu nên không tốn lượt gọi nào; điểm tính lại, hai clip gần trùng nhau thì giữ một.

  | | Trước | Sau |
  |---|---|---|
  | Train + dev: clip bị cắt có chạm clip người chọn, độ trùng trung bình (49 clip) | 0,395 | **0,483** |
  | Train + dev: clip đứng đầu trùng clip người ≥ 0,5 | 63,5% | 63,2% |
  | Train + dev: clip không đáng đăng vẫn được Đạt | 26% | 27% |
  | Kiểm tra: độ trùng trung bình của clip bị cắt (11 clip) | 0,480 | **0,657** |
  | Kiểm tra: clip đứng đầu trùng clip người ≥ 0,5 | 63,3% | 63,3% |

  Khoảng 11% số clip bị cắt, trung bình bỏ 32 giây. Im lặng ở giữa clip thì chưa động tới.

Vì sao đổi: so với nhãn người về clip không đáng đăng, thang cũ cho đạt cả nhiều clip chỉ đọc tên và giá, vì bốn tiêu chí
nặng như nhau. Trong bốn tiêu chí, chỉ "lý do để mua" tách rõ được hai nhóm.

| Clip máy trùng sát clip người chọn (tIoU ≥ 0,7) | clip_j4 | clip_j5 |
|---|---|---|
| Train + dev, 98 clip đáng đăng: được Đạt | 81% | 81% |
| Train + dev, 65 clip không đáng đăng: vẫn được Đạt | 67% | **30%** |
| Kiểm tra, 29 clip đáng đăng: được Đạt | 90% | 88% |
| Kiểm tra, 7 clip không đáng đăng: vẫn được Đạt | 71% | 57% |

- Trọng số đặt theo lẽ thường, không dò. Ngưỡng 60 và 30 chọn trên train + dev. Tập kiểm tra chỉ có 7 clip không đáng đăng
  nên mới cho thấy cùng chiều, chưa kết luận chắc.
- Clip đứng đầu trùng clip người chọn: ngang cách xếp cũ (train + dev 64% so với 66%, kiểm tra 68% so với 67%). Đổi để thứ
  tự giải thích được, không phải để chọn trúng hơn. Xếp Đạt trước rồi mới tới điểm cũng ngang (64,0% so với 64,1%, train + dev).
- **Chạy lại có ra giống không:** bản này hỏi Gemini ở nhiệt độ 0. Chấm lại 819 clip train + dev, số clip đổi giữa Đạt và
  không Đạt còn 1,7% (để mặc định là 6,3%), chất lượng ngang (F1 so hội đồng LLM 0,761 cả hai). Clip quanh 60 điểm vẫn có
  thể đổi mức nếu tên món đưa vào câu hỏi khác đi giữa hai lần chạy.
- Bật: `run_session.py --clip-prompt clip_j5`, hoặc `LIVECLIP_CLIP_PROMPT=clip_j5` khi chạy live. Test:
  `stream/test_clip_j5.py`. Đã chạy một phòng live thật 25 phút (25/12, `stream/README.md`, mục 9).

## LLM chấm clip không suy nghĩ (27/11)

`cham_clip.py --thinking minimal` (proxy gửi `reasoning_effort: minimal`, Gemini 3 Flash trả 0 token suy nghĩ), kết
quả ở `clip_judge_clip_j2_think-minimal/`; bản suy nghĩ cũ giữ ở `clip_judge_clip_j2/` (`--thinking default`).
Từ 27/11 minimal là mặc định của `cham_clip.py` và `pipeline/run_session.py --clip-thinking`.

| | suy nghĩ (cũ) | minimal |
|---|---|---|
| token ra mỗi clip | ~3.400 (92% suy nghĩ) | ~260 |
| tiền mỗi clip (ước theo giá Gemini 3 Flash) | ~1,1 cent | ~0,25 cent |
| prettyskin_0922 cả phiên (99 clip) | 1,10 USD, 3 phút | ~0,16 USD, 26 giây |
| 22 clip Tân, Giới thiệu: LLM cho đạt / Tân cũng đạt / Tân đạt mà LLM sót | 9 / 7 / 3 | 6 / 6 / 4 |
| 22 clip Tân, Chốt deal | 5 / 3 / 2 | 4 / 3 / 2 |
| test 352 clip: đạt / tạm / không | 132 / 149 / 71 | 112 / 150 / 90 |
| test: clip đưa shop (đạt + tạm) mỗi món, trúng clip người gán | 3,97, 94% | 3,73, 94% |

Hai bản cùng mức ở 246/352 clip (70%); phần khác chủ yếu lệch một nấc (đạt ↔ tạm 61, tạm ↔ không 40), chỉ 5 clip
đổi đạt ↔ không. Bản minimal khắt khe hơn một chút. Trên 22 clip Tân thì minimal không cho đạt sai clip nào (6/6),
đổi lại sót thêm 1 clip; mẫu nhỏ nên coi là ngang nhau. Tiền giờ chủ yếu ở phần đưa vào (lời host quanh clip).

## Tên món đưa LLM chấm clip (27/11)

Tiêu chí 1 ("nhận ra món") so lời host với tên món đưa vào prompt. Từ khi thẻ món đổi sang Gemini v4 (tên dài, đủ chi
tiết), món combo m01 của prettyskin_0922 từ 7 clip đạt xuống 0 (tên "combo Pretty Skin phục hồi và trẻ hoá: toner rau
má, serum B5, kem dưỡng B5 và retinol 10ml", host chỉ nói "combo B5", "retinol").

- Test 352 clip (món nhãn): tên nhãn so với tên thẻ Gemini v4 (`cham_clip.py --names google-gemini-3-flash-preview/v4`):
  đạt 112 / 110, tạm 150 / 154, không 90 / 88, trúng clip người gán 94% / 96%; cùng mức 255/352 (72%).
- Độ lệch tự nhiên: chấm lại y hệt đầu vào lần hai (`--rep 2`, 308 clip gọi được, còn lại lỗi proxy): cùng mức
  249/308 (81%). Đổi tên lệch hơn mức này một chút, nhưng tổng số clip đạt không đổi.
- prettyskin_0922 (pipeline): tên tách món (ngắn) so với tên thẻ: đạt 37 / 35, tạm 50 / 52, không 12 / 12; cùng mức
  63/99; m01 đạt 5 / 0.

Chọn: `run_session.py --clip-name seg` (mặc định) = tên ngắn của bước tách món; tên thẻ dài chỉ để hiện cho shop.
Tổng thể ngang nhau, nhưng tên ngắn không làm món combo nhiều thành phần bị rớt cả loạt, và có sẵn ngay khi món mở.
LLM chấm lệch ~19% giữa hai lần chạy, phần lớn là đạt ↔ tạm (cả hai đều đưa shop, chỉ đổi thứ tự).

