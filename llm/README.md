# Trích thẻ món bằng LLM

Khâu "understanding" của đồ án: từ lời host khi bán một món, điền thẻ sản phẩm gồm tên, brand, ngành, giá gốc, giá bán, claims và mốc câu báo giá. Ghim giỏ không có tên lẫn giá (1.634 sự kiện ở 81 phiên đều trống), nên thông tin phải lấy từ lời host.

Thầy cho dùng API LLM hoặc tự fine-tune (Daniel hỏi 15/11). Bản đầu dùng DeepSeek `deepseek-flash` qua API dạng OpenAI. Tra tài liệu 15/11:
- base `https://api.deepseek.com`, endpoint `/chat/completions`;
- có chế độ trả JSON, nhưng prompt phải có chữ "json" và ví dụ; khi không ra được JSON hợp lệ thì nội dung trả về rỗng, nên code tự thử lại.

`card.py` chỉ dùng thư viện chuẩn, đổi model hay nhà cung cấp bằng `--model` và `--base-url`.

## Khoá API

Đặt biến môi trường `DEEPSEEK_API_KEY`, hoặc lưu khoá vào `~/.deepseek/api_key` (ngoài repo). Đừng ghi khoá vào file nào trong repo.

## LLM của trường (`--provider uit-qwen`, thêm 17/11)

DeepSeek tốn tiền khi thử nhiều lần, nên thêm `llm/providers.py`: `card.py` và `segment.py` nhận `--provider`.

| `--provider` | Model | Base URL | Suy nghĩ mặc định |
| --- | --- | --- | --- |
| `deepseek` (mặc định, như cũ) | `deepseek-flash` | `https://api.deepseek.com` | bật (của DeepSeek) |
| `uit-qwen` | `qwen3.8-27b` | `https://llm.uit.edu.vn/qwen/v1` | **bật** (`chat_template_kwargs.enable_thinking`) |
| `uit-gemma` | `gemma-4-26b` | `https://llm.uit.edu.vn/gemma/v1` | không gửi gì |

- Khoá LLM trường (một khoá cho cả 2 model): biến `UIT_LLM_API_KEY` hoặc file `~/.uit_llm/api_key`, ngoài repo.
- Chỉ vào được từ mạng UIT (ở nhà thì VPN trường). Ở ngoài, máy chủ trả 302 về trang chủ trường; code báo lỗi rõ thay vì đi theo.
- Mỗi request tối đa 32.768 token **tính cả câu hỏi, suy nghĩ và trả lời**, tối đa 20 phút. Code tự hạ `max_tokens` cho vừa (ước lượng trước, rồi đọc số token thật nếu máy chủ báo vượt). Vì vậy `segment.py` bản v1 (cả cửa sổ 40 phút một lượt) còn ít chỗ để suy nghĩ; nên dùng `--method v2` (khúc 10 phút).
- Suy nghĩ tách ra `reasoning_content` (hoặc lấy từ `<think>…</think>` nếu máy chủ không tách), lưu ở khoá `reasoning` trong file câu trả lời; `content` chỉ còn json.
- Qwen khuyên không chạy greedy khi suy nghĩ, nên dùng temperature 0.6, top_p 0.95, top_k 20: chạy lại sẽ lệch chút ít. Không gửi `response_format` json (sợ ràng buộc json bó cả phần suy nghĩ); code tự tìm json trong câu trả lời.
- Mặc định 4 request song song (`--workers`); máy chủ dùng chung cả trường, đừng mở quá nhiều.
- Kết quả lưu theo tên model: `data/llm/qwen3.8-27b/...`, không lẫn với DeepSeek.

Kiểm kết nối và khoá trước (liệt kê model, gọi thử 1 câu, báo phần suy nghĩ có tách riêng không):

```bash
.venv/Scripts/python llm/providers.py ping --provider uit-qwen
```

```bash
.venv/Scripts/python llm/card.py run --provider uit-qwen --side train --sample 40
```

```bash
.venv/Scripts/python llm/card.py eval --provider uit-qwen --side train
```

```bash
.venv/Scripts/python llm/segment.py run --provider uit-qwen --method v2 --side train
```

`eval` cũng phải có `--provider uit-qwen` (hoặc `--model qwen3.8-27b`) để đọc đúng thư mục.

**Thẻ món, Qwen so với DeepSeek (17/11, prompt v3, chấm trên nhãn hiện tại: brand kênh một hãng đã điền theo kênh, nên số DeepSeek khác bảng 15/11 bên dưới):**

| Trường | DeepSeek train 40 | Qwen train 40 | DeepSeek test 71 | Qwen test 71 |
|---|---|---|---|---|
| Tên F1 | 0,65 | 0,60 | 0,65 | 0,66 |
| Brand | 85% | 80% | 83% | 82% |
| Ngành | 100% | 98% | 96% | 96% |
| Giá bán (nhãn có giá), bịa giá | 7/10, 7% | 7/10, 7% | 14/18, 6% | 13/18, 4% |
| Giá gốc (nhãn có giá) | 2/5 | 2/5 | 10/11 | 9/11 |
| Claims F1 | 0,58 | 0,61 | 0,58 | 0,50 |

Qwen ngang DeepSeek trừ claims trên test. Chậm hơn nhiều: trung vị ~4,5 phút/món (suy nghĩ ~4.000 token), 2/111 món hết trần 16.384 token lần đầu (chạy lại thì ra). Nhóm chọn: Qwen để thử prompt, DeepSeek chạy một lần lấy số báo cáo.

## Chạy

```bash
.venv/Scripts/python llm/card.py show tt_cocoon.vietnam_20261025_0636 p02
```

```bash
.venv/Scripts/python llm/card.py run --side train --limit 40
```

```bash
.venv/Scripts/python llm/card.py eval --side train
```

- `show` in prompt và đầu vào của một món kèm nhãn, không gọi API.
- `run` gọi API cho từng món (8 luồng). Câu trả lời lưu ở `data/llm/<model>/<PROMPT_VERSION>/<đơn vị>__<món>.json`; chạy lại chỉ gọi những món chưa có hoặc có đầu vào đã đổi.
- `eval` chấm từng trường, ghi `eval_<side>.txt` và `eval_<side>.csv` (từng món, nhãn cạnh câu trả lời, mở bằng Excel).
- Sửa prompt thì đổi `PROMPT_VERSION` để kết quả cũ không lẫn với mới.
- Thử prompt trên **train**, chốt xong mới chạy **test** (71 món, shop test cách B). Đừng sửa prompt theo lỗi trên test.

## Đầu vào và cách chấm

- Đầu vào: lời host trong các đoạn (`segments`) của món theo nhãn cuối ở `data/processed`, tức là tách món đúng lấy từ nhãn, cộng tên kênh (để áp luật brand kênh một hãng). Không gửi comment. Số đo này là riêng khâu trích; khi ghép pipeline thật, đoạn món sẽ do khâu tách món đoán.
- Tên: F1 theo từ, bỏ phần trong ngoặc của nhãn (vd "(mã 1)"). Báo trung bình và tỉ lệ F1 ≥ 0,5.
- Brand: so sau khi bỏ dấu, viết thường, bỏ khoảng trắng; cùng trống tính là đúng.
- Giá: đúng tuyệt đối. Tách riêng món nhãn có giá (đoán đúng bao nhiêu) và món nhãn không có giá (đoán bịa ra giá bao nhiêu).
- Claims: ghép một-một claim đoán với claim nhãn theo F1 từ, cặp ≥ 0,5 là khớp; báo P/R/F1.

Test (không cần khoá): `python llm/test_card.py`.

## Kết quả thử prompt (15/11, 40 món train rút ngẫu nhiên `--sample 40`, seed 363)

| | v1 | v2, có suy nghĩ | v2, tắt suy nghĩ |
|---|---|---|---|
| Tên, F1 từ trung bình | 0,69 | 0,69 | 0,63 |
| Brand đúng | 57% | **72%** | 65% |
| Giá bán đúng khi nhãn có giá | 9/10 | 7/10 | 6/10 |
| Bịa giá khi nhãn trống | 17% | **3%** | 17% |
| Claims F1 | 0,55 | 0,58 | 0,54 |
| Token ra mỗi món | ~4.500 | ~3.900 | ~90 |

- v2 thêm thông tin kênh (`SHOP_BRAND`: kênh chính hãng X), luật "mã số, size không phải giá; giá ước chừng thì null", và giữ tên dòng hay model.
- Max tokens 4.096 thì 9/40 món hết chỗ giữa lúc suy nghĩ, nên mặc định nâng lên 16.384. Vẫn có 1 món Anker suy nghĩ quá 16.384.
- 3 món v2 trả sai giá đều là ca khó: số ASR nghe méo, giá do người xem báo trong comment.
- Brand kênh một hãng: nhãn theo B11 để trống ở anker, ugreen, canifa, sunhouse_0115 (host không gọi tên hãng), còn v2 ghi hãng của kênh. Phần lệch này là do quy ước gán nhãn, không phải model sai.
- **v3** thêm `price_hint`: chữ tự do kèm mốc [mm:ss], dùng khi giá không ra một con số chắc hay có nhiều giá; `sale_price` vẫn chỉ ghi khi chắc. Trên 40 món: 17 món có `price_hint`, 13 trong số đó nhãn trống giá. Ví dụ món "đầu sáu" ra "khoảng đầu sáu (17:25); giá đang là bảy trăm rưỡi (17:41); chốt đầu sáu (17:50)". Các trường khác ngang v2: tên 0,65, brand 68%, bịa giá 7%, claims 0,58. `price_hint` không chấm tự động được, `eval` in ra cạnh note của nhãn để đọc tay.
- **Dao động giữa các lần chạy:** lần chạy v3 đầu bị lộ ví dụ (ví dụ trong prompt trùng mốc giờ của một món train, đã sửa). Riêng lần đó tên đạt 0,71, brand 70%, tức cùng một prompt mà mỗi lần chạy lệch khoảng ±0,03–0,05 trên 40 món. Hiệu nhỏ hơn mức đó giữa các prompt thì chưa kết luận được.
- Giữ chế độ suy nghĩ: mỗi món mất 10–40 giây, nhưng thẻ món chỉ cần ra sau khi bán xong món (trung vị 2,1 phút), nên kịp.

## Kết quả test (15/11, prompt v3 chốt trên train, chạy một lần, 71 món shop test cách B)

Chạy 2,9 phút, 225 nghìn token vào, 256 nghìn token ra, 0 lỗi. Tách món lấy từ nhãn.

| Trường | Kết quả |
|---|---|
| Tên | F1 từ trung bình 0,65; F1 ≥ 0,5 ở 55/71 món (77%) |
| Ngành | 68/71 (96%) |
| Giá bán | đúng 64/71 (90%); nhãn có giá: 14/18 (78%); nhãn trống mà đoán ra giá: 3/53 (6%) |
| Giá gốc | đúng 66/71 (93%); nhãn có giá: 10/11 |
| Claims | P 0,54, R 0,62, F1 0,58 |
| Brand | 43/71 (61%); kênh một hãng 34/50 (68%), kênh nhiều hãng (Bibomart) 9/21 (43%). **Chấm lại 17/11 sau khi sửa luật B11** (nhãn kênh một hãng tự điền brand): 59/71 (83%), kênh một hãng 50/50; train 34/40 (85%); end-to-end 50/71 (70%, trước 51%) |
| `price_hint` | 19 món có, 17 trong số đó nhãn trống giá |

Đọc lỗi:
- **Brand kênh một hãng:** cả 16 món ugreen nhãn để trống theo B11 (host không gọi tên hãng), model ghi "Ugreen" theo thông tin kênh. Bỏ ugreen thì kênh một hãng đúng 34/34.
- **Brand ở Bibomart (12 món lệch):**
  - Khoảng 7 món nhãn để trống vì người gán không chắc, model đoán tên hãng từ chữ ASR méo: "Yuukit", "Juju" (cùng một kẹo mút), "Marta", "Honey", "Dr. Baby".
  - Sai thật: Nature's Way → "Bio Coast"; bỏ sót Arla và một món Metacare.
  - Metacare → "Nutricare": Metacare là một dòng của hãng Nutricare.
  - Goby → "Gooby": chỉ lệch chính tả.
- **Giá:**
  - Có 3 món locknlock nhãn trống giá mà model ghi giá (150k, 119k, 700k). Chưa nghe lại, nên chưa biết host có nói thật hay model bịa.
  - Yody p03: nhãn ghi 529k (giá ghim), model ghi 399k theo câu host nói "đầu bốn" (luật C18).
  - Prettyskin p01: giá 250k host nói ở câu nằm ngoài các đoạn món, nên model không thấy.
  - Bibomart: 2 món tã có 2 giá (tã dán, tã quần) hoặc số ASR méo.

## Tách món bằng LLM (`segment.py`, 15/11)

Đưa cả cửa sổ 40 phút (mã câu, mốc giờ, lời host, dòng `[ghim Gk]` lúc đổi ghim; không có comment), luật tách món lấy từ mục 4.1 của quy trình v4. LLM trả về danh sách món kèm các đoạn [câu đầu, câu cuối]. Bản này đọc cả cửa sổ một lượt, tức là được nhìn cả phần sau (offline); lúc chạy live phải cắt thành từng khúc.

```bash
.venv/Scripts/python llm/segment.py run --side test --thinking disabled
```

```bash
.venv/Scripts/python llm/segment.py eval --side test --thinking disabled --min-run 30
```

```bash
.venv/Scripts/python llm/segment.py cards --side test --thinking disabled --min-run 30
```

- **Bật suy nghĩ thì không dùng được:** 3/4 cửa sổ chạm trần 32.768 token; nâng lên 65.536 thì sau hơn 10 phút 3 cửa sổ vẫn chưa xong. Tắt suy nghĩ thì 9 cửa sổ chạy trong vài giây, mỗi cửa sổ khoảng 20 nghìn token vào.
- **`--min-run 30`:** đoạn món ngắn hơn 30 giây thì trả về món đang chạy trước nó (luật 30 giây làm sau). LLM hay tạo món mỗi lần host nhắc món theo comment vài giây. Đã thử 20, 30, 45 giây trên 4 cửa sổ train; 30 tốt nhất, khớp luật.

Biên bắt đầu đoạn món (F1, mọi mốc tính lại trên cùng nhãn cuối):

| | train (27 cửa sổ, 310 biên) ±15s / ±30s | test (9 cửa sổ, 90 biên) ±15s / ±30s |
|---|---|---|
| ngẫu nhiên, cùng số biên | 0,20 / 0,33 | 0,12 / 0,24 |
| đổi ghim giỏ | 0,38 / 0,49 | 0,34 / 0,47 |
| đọc mã + đổi ghim | 0,37 / 0,48 | 0,30 / 0,41 |
| LLM | 0,69 / 0,74 | |
| **LLM + gộp đoạn < 30s** | **0,71 / 0,78** | **0,58 / 0,72** |

- Khớp từng câu (ghép một-một món đoán với món nhãn): train 68%, test 66%. Test có 71 món nhãn, đoán ra 73, ghép được 60.
- Lỗi chính: gộp nhiều món liền nhau thành một (Vinamilk 05:57–23:50 nuốt 4 món), và tạo món ở các đoạn ngoài lề dài. 11 món test bị sót: 4 ở Bibomart (bỉm, sữa đổi nhanh), 3 ở prettyskin (bộ vitamin K, serum B5), 3 ở locknlock, 1 ở ugreen.

**End-to-end trên test** (tách món bằng LLM rồi điền thẻ bằng card v3; món nhãn không ghép được món đoán nào thì tính sai hết):

| Trường | Tách món từ nhãn | Tách món bằng LLM |
|---|---|---|
| Tên, F1 từ | 0,65 | 0,48 (0,57 nếu chỉ tính 60 món ghép được) |
| Giá bán đúng khi nhãn có giá | 14/18 | 9/18 |
| Bịa giá khi nhãn trống | 6% | 8% |
| Claims F1 | 0,58 | 0,49 |
| Brand đúng | 61% | 51% |
| Ngành đúng | 96% | 83% |

Giá tụt nhiều nhất: đoạn đoán ra cắt mất câu báo giá, hoặc gộp hai món nên lẫn giá.

### seg_v2: theo khúc (15/11)

`segment.py run --method v2`: cắt cửa sổ thành khúc 10 phút, chạy lần lượt, mỗi khúc mang theo danh sách món đã gặp, món đang bán ở cuối khúc trước và 8 câu cuối khúc trước; LLM gán số món cho **từng câu** (0 là ngoài lề); kèm ví dụ mẫu là 45 câu đầu của phiên Con Cưng 0805 (train, có nhãn người), cửa sổ này bị bỏ khỏi phần chấm. Khúc nào suy nghĩ chạm trần 32.768 token thì gọi lại riêng khúc đó không suy nghĩ. Đây là cách chạy được theo live.

So trên cùng 26 cửa sổ train (bỏ Con Cưng 0805), đều gộp đoạn < 30s:

| | Biên F1 ±15s / ±30s | Khớp câu | Thời gian một cửa sổ |
|---|---|---|---|
| v1: cả cửa sổ một lượt, không suy nghĩ | 0,70 / 0,77 | 68% | vài giây (không chạy được theo live) |
| v2: theo khúc, bật suy nghĩ | 0,68 / 0,76 | 69% | 5–10 phút (15 khúc phải gọi lại không suy nghĩ) |
| v2: theo khúc, tắt suy nghĩ | 0,65 / 0,73 | 65% | vài giây |

- Chia nhóm: 18 cửa sổ dễ v1 0,75/0,80, 76% so với v2 0,74/0,80, 76%; 8 cửa sổ khó (Con Cưng, Cocoon, Vinamilk…) v1 0,64/0,73, 54% so với v2 0,59/0,70, 56%. Suy nghĩ, gán từng câu và ví dụ mẫu đều không tăng độ chính xác; lần đầu thấy v2 0,74/0,80 là vì 8 cửa sổ khó bị lỗi nên không được chấm.
- Bám ghim (`--snap`): làm biên kém đi (v1 0,70 → 0,66 ở ±15s với 15 giây, 0,60 với 30 giây). Host nói về món trước rồi vài giây sau mới ghim, nhãn tính biên từ câu nói đầu tiên. Để tắt.
- `deepseek-flash` theo trang Models & Pricing ngày 15/11 là DeepSeek-V4.1-Flash-1017; API chỉ trả về tên chung.

### Qwen của trường: biểu quyết nhiều lần, prompt v1b (17/11)

Tách món v1 (cả cửa sổ một lượt), tắt suy nghĩ (cả cửa sổ ~13 nghìn token, bật suy nghĩ thì không vừa 32k), gộp đoạn < 30s. Mỗi cửa sổ 20–135 giây, 27 cửa sổ train ~8 phút một lần chạy.

- `run --runs N`: chạy N lần, lần r > 0 gửi `seed r`, lưu ở thư mục `_r<r>`. `eval/cards --vote N`: biểu quyết từng câu (chọn lần chạy khớp các lần khác nhất làm gốc, đổi số món các lần khác sang số của nó, mỗi câu lấy món đa số).
- `--method v1b`: prompt v1 sửa 2 loại lỗi thấy trên train: món cùng loại khác dòng/khác mã là món riêng (củ sạc Anker 100W 4 cổng và 20W), món bắt đầu từ câu sớm nhất, đổi ghim thường đi cùng đổi món.
- `eval --misses`: liệt kê biên món nhãn bị sót (±30s), chia "gộp" (nối món trước sang) và "ngoài" (để ngoài món, bắt đầu muộn).
- `eval --fill S` (lấp khoảng ngoài món ngắn trước một món): làm kém đi ở mọi ngưỡng (train ±15s 0,70 → 0,68 với 30s, 0,54 với 300s). Để tắt.

| Biên F1 ±15s / ±30s, khớp câu | train (26 cửa sổ, 286 biên) | test (9 cửa sổ, 90 biên) |
|---|---|---|
| DeepSeek v1, 1 lần | 0,70 / 0,77, 68% | 0,58 / 0,72, 66% |
| Qwen v1, 1 lần | 0,68 / 0,74, 70% (5 lần: 0,67–0,70) | **0,71 / 0,78, 80%** |
| Qwen v1, biểu quyết 3 / 5 | 0,70 / 0,76, 71% / 0,69 / 0,76, 72% | |
| Qwen v1b, 1 lần | 0,69–0,71 / 0,77, 70–73% | 0,67–0,69 / 0,78–0,79, 78–80% |
| Qwen v1b, biểu quyết 3 | 0,71 / 0,78, 73% | 0,65 / 0,75, 80% |

Đọc kết quả:
- **Qwen tách món trên test hơn DeepSeek rõ** (0,71 so với 0,58 ở ±15s, khớp câu 80% so với 66%), trên train ngang. Test chỉ 90 biên nên chênh dưới ~0,05 là nhiễu.
- **Biểu quyết không đáng:** train +0,01–0,02, test −0,03 (bỏ bớt biên, recall 0,60 → 0,58). Mỗi lần chạy lệch nhau ít (±0,02), lỗi lặp lại giống nhau giữa các lần.
- **v1b:** tăng trên train (biên sót 80 → 68), trên test ngang v1. Prompt viết từ lỗi của train nên phần tăng ở train không tính được.
- Lỗi còn lại chủ yếu là "gộp" (test 19/25 biên sót): món liền nhau cùng loại (sữa Metacare, Pediasure ở Bibomart).

**End-to-end trên test (17/11): Qwen tách món v1 (tắt suy nghĩ, 1 lần) + điền thẻ card v3 (bật suy nghĩ, `cards --card-thinking default`)**, so với DeepSeek chạy cả hai khâu tắt suy nghĩ (15/11, chấm lại trên nhãn hiện tại):

| Trường | DeepSeek | Qwen | Tách món từ nhãn (Qwen) |
|---|---|---|---|
| Món nhãn không ghép được / món đoán thừa | 11 / 13 | 12 / 8 | – |
| Tên F1 | 0,48 | 0,52 | 0,66 |
| Brand | 70% | 73% | 82% |
| Ngành | 83% | 79% | 96% |
| Giá bán (nhãn có giá), bịa giá | 9/18, 8% | 11/18, 8% | 13/18, 4% |
| Claims F1 | 0,49 | 0,48 | 0,50 |

Qwen nhỉnh hơn ở tên, brand, giá; claims ngang. Hai bên không cùng điều kiện (DeepSeek điền thẻ không suy nghĩ), và 71 món nên chênh 1–2 món giá là nhiễu. 3/67 món điền thẻ hết trần 16.384 token lần đầu, chạy lại với `--max-tokens 30000` thì ra. Khoảng cách lớn nhất vẫn là tách món: ~12 món nhãn không ghép được món đoán nào, tính sai hết.

**DeepSeek tách món đổi cách gọi cho giống Qwen (17/11, test, v1 tắt suy nghĩ, gộp < 30s).** `--json off` bỏ ép json, `--temperature` đổi nhiệt độ; kết quả lưu ở thư mục thêm hậu tố (`seg_v1_think-disabled_json-off`, `..._json-off_t0.6`), không ghi đè bản cũ. Mỗi cấu hình ~187 nghìn token vào, ~2,3 nghìn token ra, 6 giây.

| test, 90 biên | Biên ±15s / ±30s | Khớp câu | Món đoán / ghép được |
|---|---|---|---|
| DeepSeek, ép json, t=0 (15/11) | 0,58 / 0,72 | 66% | 73 / 60 |
| DeepSeek, không ép json, t=0 | 0,60 / 0,69 | 73% | 65 / 58 |
| DeepSeek, không ép json, t=0,6 | 0,60 / 0,70 | 68% | 68 / 54 |
| Qwen, không ép json, t=0,6 | **0,71 / 0,78** | **80%** | 67 / 59 |

Cách gọi không giải thích được khoảng cách: bỏ ép json chỉ tăng khớp câu, biên gần như không đổi. Qwen hơn là do model. Theo từng cửa sổ, phần chênh dồn ở locknlock (±15s 0,47 so với 0,73; ±30s 0,73 so với 0,85: DeepSeek tìm đúng chỗ đổi món nhưng đặt biên lệch 15–30 giây) và prettyskin w2 (0,37 so với 0,59); ugreen, bibomart ngang nhau.

### Lưới cấu hình gọi Qwen cho tách món (17/11, `llm/seg_grid.py`)

Chọn theo train, test chỉ để báo cáo. Cấu hình temperature > 0 chạy 3 lần (seed 0–2). Train 26 cửa sổ (bỏ Con Cưng 0805), test 9.

| Cấu hình | lần | train ±15s | train ±30s | train khớp câu | test ±15s | test ±30s | test khớp câu |
|---|---|---|---|---|---|---|---|
| mặc định: không ép json, t0.6 p0.95 | 3/3 | 0.68 (0.67–0.70) | 0.74 (0.72–0.75) | 68% (64%–71%) | 0.67 (0.64–0.71) | 0.77 (0.75–0.78) | 79% (78%–80%) |
| ép json, t0.6 p0.95 | 3/3 | 0.69 (0.67–0.72) | 0.75 (0.73–0.77) | 67% (65%–71%) | 0.66 (0.65–0.68) | 0.76 (0.74–0.79) | 80% (77%–82%) |
| không ép json, t0 | 1/1 | 0.72 | 0.78 | 71% | 0.65 | 0.75 | 78% |
| ép json, t0 | 1/1 | 0.73 | 0.79 | 72% | 0.66 | 0.75 | 79% |
| không ép json, t0.7 p0.8 (Qwen khuyên khi tắt suy nghĩ) | 3/3 | 0.69 (0.68–0.70) | 0.74 (0.73–0.76) | 68% (67%–70%) | 0.62 (0.58–0.65) | 0.71 (0.70–0.74) | 78% (77%–79%) |
| ép json, t0.7 p0.8 | 3/3 | 0.69 (0.66–0.70) | 0.74 (0.72–0.76) | 67% (65%–70%) | 0.65 (0.63–0.67) | 0.75 (0.73–0.77) | 81% (81%–82%) |

- **Chọn: ép json, temperature 0** (tốt nhất trên train 0,73/0,79, 72%; chạy lại ra y như cũ nên chỉ cần 1 lần). Trên test được **0,66 / 0,75, khớp câu 79%**. Cùng cấu hình đó DeepSeek được 0,58 / 0,72, 66%: so cùng điều kiện, Qwen vẫn hơn.
- Trên test các cấu hình gần nhau (±15s 0,62–0,67, ±30s 0,71–0,77); ép json hay không gần như không đổi gì.
- **Số 0,71 / 0,78 báo trước đó là một lần chạy may** của cấu hình mặc định; 3 lần chạy trung bình 0,67 / 0,77. Bảng end-to-end ở trên dùng đúng lần chạy đó.
- Khoá LLM trường giới hạn **40 request cùng lúc** (HTTP 429 "Too many concurrent requests"); `providers.call_api` chờ 5–60 giây rồi thử lại, tối đa 30 lần. Lưới chạy 2 cấu hình song song.

```bash
.venv/Scripts/python llm/segment.py run --provider uit-qwen --side test --thinking disabled --json on --temperature 0
```

```bash
.venv/Scripts/python llm/segment.py eval --provider uit-qwen --side test --thinking disabled --json on --temperature 0 --min-run 30
```

## Thống kê mọi kết quả (`thong_ke.ipynb`, 17/11)

`llm/thong_ke.ipynb` (sinh từ `llm/make_thong_ke_nb.py`, logic ở `llm/thong_ke.py`) chấm lại **từ câu trả lời gốc đã lưu** ở `data/llm/<model>/` so với nhãn hiện tại, không gọi API: thẻ món theo model/prompt/chế độ suy nghĩ/cách gọi; tách món theo cấu hình (trung bình, thấp nhất–cao nhất qua các lần chạy), từng lần chạy, biểu quyết, mốc không dùng LLM, so từng cửa sổ hai cấu hình; cả chuỗi; token. Cần kernel: `uv pip install ipykernel`. Không có Jupyter thì `python llm/thong_ke.py` in các bảng chính. Chạy thêm cấu hình mới thì chỉ cần chạy lại notebook: thư mục mới được tự nhận theo tên.

### Tách món theo khúc với Qwen (seg_v2, cách chạy được khi live, 17/11)

Cấu hình chốt (tắt suy nghĩ, ép json, t0), khúc 10 phút, ví dụ mẫu Con Cưng 0805 (bỏ khỏi phần chấm). Mỗi lần gọi ghi thời gian vào `calls[].seconds` (notebook mục 2.6).

| | train ±15s / ±30s, khớp câu | test ±15s / ±30s, khớp câu |
|---|---|---|
| Qwen v1 (cả cửa sổ một lượt) | 0,73 / 0,79, 72% | 0,66 / 0,75, 79% |
| **Qwen v2 (theo khúc)** | 0,66 / 0,72, 69% | 0,70 / 0,78, 76% |
| DeepSeek v2 tắt suy nghĩ (15/11) | 0,65 / 0,73, 65% | – |

- **Độ trễ:** trung vị 69–83 giây/khúc, p90 98–119 giây. Một khúc train 889 giây là lúc chờ 429 (thời gian có tính cả lúc chờ máy chủ). Khúc 10 phút xong sau ~1,5–2 phút: chạy kịp khi live.
- **Điểm:** trên train (286 biên) v2 kém v1 ~0,07 (precision 0,78 → 0,65: tạo thêm biên), giống DeepSeek (v1 0,70 → v2 0,65); trên test (90 biên) v2 lại hơn 0,04, trong mức nhiễu. Ước chạy theo live mất ~0,05 ở ±15s so với đọc cả cửa sổ.
- **Bật suy nghĩ theo khúc: không dùng được.** Chạy 45 phút không xong cửa sổ test nào (khúc có suy nghĩ chạy tới giới hạn 20 phút), lại làm đầy 40 chỗ của khoá (request bỏ dở vẫn chạy trên máy chủ) nên lượt khác bị 429. Đã dừng.

## Chấm thẻ món theo nghĩa (`judge.py`, 17/11)

Cách chấm trùng từ của `card.py eval` khắt khe ("toner B3" so với "nước hoa hồng B3" bị F1 0,33). `llm/judge.py` cho Qwen trường (tắt suy nghĩ, ép json, t0, miễn phí) chấm từng món: tên **đúng / gần đúng / sai**, và từng claim có cùng ý với claim bên kia không (P, R theo nghĩa). Kết quả ở `data/llm/<thẻ>/judge_qwen3.8-27b/`, bảng ở `data/llm/judge_test.txt`.

```bash
.venv/Scripts/python llm/judge.py run --cards deepseek-flash/v3 --side test
```

```bash
.venv/Scripts/python llm/judge.py report --side test --show
```

Test, 71 món, món theo nhãn:

| Thẻ | tên đúng | tên đúng + gần đúng | tên sai | tên F1 trùng từ | claims F1 theo nghĩa (P/R) | claims F1 trùng từ |
|---|---|---|---|---|---|---|
| DeepSeek v3 | 63% | 99% | 1 | 0,65 | **0,81** (0,81/0,81) | 0,58 |
| Qwen v3 | 56% | 100% | 0 | 0,66 | **0,80** (0,82/0,78) | 0,50 |

Đọc tay (`--show`):
- Người chấm khá khắt khe với "gần đúng": vừa bắt lỗi thật (bộ vitamin C thay vì K, sắt "cho mẹ" thay vì cho bé, sai hãng DHA, Nubone sai bước) vừa trừ cả chỗ chỉ thiếu chi tiết phụ (thiếu "tã dán", "3 size", gọi "ly" thay vì "bình"). Đọc 26 món "gần đúng" của DeepSeek: ~12 sai chi tiết đáng kể, ~14 chấp nhận được, nên tên dùng được thật vào khoảng **80%**, nằm giữa 63% và 99%.
- Claims chấm theo nghĩa hợp lý ở mẫu đọc tay (6 món): 0,81 thay vì 0,58.
- **Theo nghĩa, claims của Qwen ngang DeepSeek** (0,80 so với 0,81): khoảng cách 0,58 với 0,50 lúc trước chủ yếu do cách viết. Người chấm là Qwen nên có thể thiên vị thẻ Qwen, nhưng nó lại chấm tên của Qwen thấp hơn (56% so với 63%).

### Lưới tham số v2 (17–18/11, `seg_grid.py run --method v2`, chọn theo số gộp train + test)

| Cấu hình | lần | gộp ±15s | gộp ±30s | gộp khớp câu | train ±15s | train ±30s | train khớp câu | test ±15s | test ±30s | test khớp câu |
|---|---|---|---|---|---|---|---|---|---|---|
| khúc 600s, ví dụ Con Cưng 45 câu, mang 8 câu (chốt) | 1/1 | 0.67 | 0.74 | 71% | 0.66 | 0.72 | 69% | 0.70 | 0.78 | 76% |
| khúc 300s | 1/1 | 0.67 | 0.74 | 70% | 0.65 | 0.71 | 67% | 0.74 | 0.82 | 75% |
| khúc 900s | 1/1 | 0.69 | 0.76 | 71% | 0.68 | 0.75 | 67% | 0.72 | 0.80 | 79% |
| không ví dụ mẫu | 1/1 | 0.69 | 0.76 | 72% | 0.68 | 0.75 | 69% | 0.69 | 0.77 | 77% |
| mang 0 câu khúc trước | 1/1 | 0.69 | 0.76 | 73% | 0.68 | 0.73 | 70% | 0.74 | 0.84 | 81% |
| mang 20 câu khúc trước | 1/1 | 0.67 | 0.75 | 73% | 0.66 | 0.73 | 70% | 0.68 | 0.82 | 79% |
| không ép json, t0 | 1/1 | 0.69 | 0.76 | 73% | 0.69 | 0.75 | 70% | 0.72 | 0.80 | 79% |

Độ trễ mỗi khúc (test, trung vị / lâu nhất): khúc 300s 39 / 62 giây; 600s 83 / 124 giây; 900s 101 / 159 giây; không ví dụ hay đổi số câu mang theo không đổi độ trễ (~80 giây, phần lớn là thời gian sinh câu trả lời).

- Mọi cấu hình nằm trong 0,67–0,69 (±15s) và 0,74–0,76 (±30s) trên số gộp (376 biên): chênh ≤ 0,02, trong mức nhiễu. Không tham số nào đổi kết quả rõ.
- **Khúc 300s giữ nguyên điểm (0,67 / 0,74) mà mỗi khúc chỉ ~40 giây:** thẻ món ra sau ~3–6 phút thay vì ~6–12 phút. Nên dùng cho live.
- Bỏ ví dụ mẫu và bỏ câu mang theo không làm kém đi (0,69 / 0,76). Chưa thử kết hợp với khúc 300s (khúc ngắn có thể cần câu mang theo hơn).

### Cả chuỗi theo cấu hình chốt (18/11): Qwen v2 khúc 300s tách món + DeepSeek card v3 điền thẻ

`segment.py cards --provider deepseek --seg-from qwen3.8-27b/seg_v2_think-disabled_json-on_t0_c300 --min-run 30` (thẻ ở thư mục con `cards_v3_min30_card-deepseek-flash`). 71 thẻ, ~227 nghìn token vào, ~247 nghìn token ra.

| Test, 71 món nhãn | Qwen v2 300s + DeepSeek (chốt) | Qwen v1 t0,6 + Qwen thẻ (17/11) | DeepSeek v1 + DeepSeek thẻ không suy nghĩ (15/11) |
|---|---|---|---|
| món nhãn không ghép được / món đoán thừa | 9 / 9 | 12 / 8 | 11 / 13 |
| tên F1 trùng từ | 0,52 | 0,52 | 0,48 |
| brand | 73% | 73% | 70% |
| ngành | 85% | 79% | 83% |
| giá bán (nhãn có giá), bịa | 11/18, 6% | 11/18, 8% | 9/18, 8% |
| claims F1 trùng từ | 0,48 | 0,48 | 0,49 |

Cấu hình chốt ngang hay nhỉnh hơn các cách trước ở mọi mục. Khoảng cách với thẻ trên món đúng (tên 0,65, giá 14/18) vẫn do tách món: 9 món nhãn không có món đoán nào.

### v2c và lượt soát tách món (20–21/11)

Lỗi soi được trên `pipeline/run_session.py` prettyskin_0922: một món nuốt nhiều combo (m01 tên chung "Combo trị nám Pretty Skin" gộp combo B5, mờ nám, đầy đủ). **Ý tưởng đến từ việc soi một phiên test**; cấu hình chọn chỉ theo train, test chạy một lần.

- `--method v2c`: như v2, thêm luật mã giỏ (`code` mang theo tên món sang khúc sau), combo khác thành phần là món khác, tên món đủ riêng (không đặt tên cả dòng hàng), quà tặng/so sánh vẫn thuộc món đang bán.
- `segment.py resplit --split-seconds S`: sau khi tách, mỗi đoạn liền nhau một món dài hơn S giây gọi Qwen thêm một lần, chỉ đưa đoạn đó (kèm ghim) và hỏi lại từng câu ("cả đoạn là một món thì đừng tách cho có"). Ghi ở thư mục `…_split<S>`; `eval`/`cards` đọc bằng `--split-seconds S`. Mỗi cửa sổ 0–5 lượt gọi. Test `llm/test_segment.py`.

Qwen trường, tắt suy nghĩ, ép json, t=0, khúc 300s, gộp < 30s:

| cấu hình | train ±15s | ±30s | khớp câu | ghép / đoán (nhãn 229) | test ±15s | ±30s | khớp câu | ghép / đoán (nhãn 71) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v2 | 0.65 | 0.71 | 67% | 186 / 224 | 0.74 | 0.82 | 75% | 62 / 71 |
| v2 + soát 180s | 0.65 | 0.72 | 67% | 192 / 231 | | | | |
| v2c | 0.66 | 0.74 | 65% | 192 / 238 | 0.69 | 0.77 | 76% | 62 / 71 |
| v2c + soát 120s | 0.66 | 0.74 | 67% | 195 / 241 | | | | |
| v2c + soát 180s | 0.66 | 0.74 | 67% | 194 / 240 | | | | |
| **v2c + soát 240s** (chọn theo train) | 0.67 | 0.75 | 67% | 195 / 242 | 0.69 | 0.79 | 76% | **64 / 73** |

- Mọi cấu hình chênh nhau 1–3 điểm trên train, trong mức nhiễu (test 90 biên, 1 biên ≈ 1 điểm). v2c hơn v2 trên train nhưng kém trên test ở ±15s: coi như ngang. Lượt soát thêm 2–6 món ghép được ở train, 2 món ở test, không tách bừa (nhiều đoạn soát không đổi câu nào).
- prettyskin_0922 cửa sổ 1 sau soát: combo B3 dừng đúng 25,4 phút như nhãn, combo 28 tách thành món riêng (25,4–30,8), combo B5 bắt đầu 11,6 (nhãn 11,3). Còn: lần quay lại combo 28 (33,5–36,3) vẫn gán combo B3; đoạn retinal 8,3–11,6 thành ngoài lề.
- Tách món bằng lời host có vẻ gần trần của cách làm này (~0,67 / 0,75 train). Muốn hơn nữa cần tín hiệu khác (hình, ghim theo mã sản phẩm).

Cả chuỗi theo cấu hình mới (test, 71 món; `segment.py cards --provider deepseek --seg-from qwen3.8-27b/seg_v2c_think-disabled_json-on_t0_c300_split240 --min-run 30`, một thẻ món đoán thừa phải chạy lại với `--max-tokens 32768`):

| tách món | món không ra | tên F1 | brand | ngành | giá (nhãn có giá) | bịa giá | claims F1 | highlight Hit@0,5 (hoặc alt) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v2 khúc 300s (18/11) | 9 | 0.52 | 73% | 85% | 11/18 | 6% | 0.48 | 39% (54%) |
| v2c + soát 240s (21/11) | 7 | 0.56 | 77% | 87% | 10/18 | 9% | 0.48 | 44% (59%) |

Highlight: `highlight/chon_hl.py eval --side test` (mặc định `--qwen` đã đổi sang thư mục mới); 60 giây đầu 35%, ngẫu nhiên 27%. `pipeline/run_session.py` mặc định v2c + `--split-seconds 240` (lượt soát chạy sau cả cửa sổ, nên khi chạy theo live phải tính lại cách soát).

## A/B chữ ASR: PhoWhisper và Gipformer (21–22/11)

Gipformer = `g-group-ai-lab/gipformer1.5-68M-rnnt` (Zipformer RNN-T 68M, ONNX, MIT), chạy CPU trên từng dòng VAD của
`transcript.json`, chữ chia vào câu cũ theo ký tự (`asr/gipformer_vad.py` → `sentences_gip.json` cạnh `sentences.json`,
giữ utt_id/start/end nên nhãn dùng nguyên). Chạy 45 cửa sổ nhãn ± 60s: 16.701 câu, 12 câu rỗng, ~x10 thời gian thực
mỗi tiến trình 4 luồng. Chữ thường, **không dấu câu** (bản PhoWhisper có dấu từ vibert-capu): A/B lệch ở điểm này.
Mọi khâu thêm `--text gip`, thư mục kết quả hậu tố `_gip`; kết quả PhoWhisper giữ nguyên. Cùng nhãn, cùng cấu hình.

| khâu (test, trừ chỗ ghi train) | PhoWhisper | Gipformer |
| --- | --- | --- |
| PhoBERT ctx2 macro-F1, 3 seed, 3.880 câu chung | 0.611 ± 0.005 | 0.619 ± 0.005 (hiệu +0.008 [−0.009, +0.033]) |
| tách món v2c + soát 240s, train ±15s / ±30s, ghép | 0.67 / 0.75, 195/229 | 0.67 / 0.72, 195/229 |
| tách món, test ±15s / ±30s, khớp câu, ghép | 0.69 / 0.79, 76%, 64/71 | 0.71 / 0.81, 72%, 62/71 |
| thẻ trên đoạn nhãn: tên F1 (≥0,5), brand, giá 18 món, bịa giá, claims | 0.65 (77%), 83%, 14/18, 6%, 0.58 | 0.63 (82%), 79%, 14/18, 2%, 0.55 |
| cả chuỗi (tách Qwen + thẻ): tên, brand, giá, claims | 0.56, 77%, 10/18, 0.48 | 0.55, 70%, 11/18, 0.53 |
| highlight Hit@0,5 (alt), pha PhoBERT cùng bộ chữ | 44% (59%), 7 món không ra | 45% (65%), 9 món không ra |

Kết luận: **ngang nhau ở mọi khâu** (chênh trong mức nhiễu, có chỉ số bên này hơn, có chỉ số bên kia hơn). Gipformer
nghe tiếng Việt thường và số đúng hơn (soi tay, `data/asr_thu/`), nhưng tên hãng tiếng Anh vẫn méo, mà tên món là chỗ
ASR ảnh hưởng nhiều nhất. Lợi thật của Gipformer là chạy CPU (~x10–19 thời gian thực, 68M tham số), không cần GPU khi live.
Ý tưởng chưa thử: đưa cả hai bộ chữ cho LLM (`gip: … | pw: …`) để LLM chọn tên hãng.

Ghép hai bộ chữ (`--text both`, 22/11): mỗi câu "gip: … | pw: …" kèm một câu dặn LLM (gip đúng hơn tiếng Việt thường,
pw đúng hơn tên hãng; câu dặn rút ra khi soi lỗi ở phiên test nên có thiên lệch). Thẻ DeepSeek trên đoạn món nhãn, test,
chấm theo nghĩa (`judge.py`, Qwen trường): tên đúng PhoWhisper 63%, Gipformer 61%, ghép 68%; đúng + gần đúng 99–100% cả
ba; claims F1 nghĩa 0.81 / 0.82 / 0.80. Từng món: ghép đúng mà PhoWhisper sai 12, ngược lại 9 (ròng +3/71, kiểm dấu
không có ý nghĩa). Token vào tăng ~50%. Kết luận: không đáng thêm một ASR chạy song song; không dùng. Qwen tách món trên
chữ ghép chạy dở rồi dừng.

### Chấm tên món bằng 2 giám khảo, 2 cách chấm (22/11)

`judge.py run --judge-provider kaggle` (Claude Sonnet 5 qua Kaggle Benchmarks Model Proxy, không gửi temperature) và
`--rubric j2`: giám khảo trả từng tiêu chí (loại hàng, hãng, chi tiết phân biệt món, cùng món), code ghép đúng / gần
đúng / sai bằng `name_rule`. Báo cáo thêm 2 độ đo không dùng LLM: độ giống ký tự của tên (bỏ dấu, bỏ ngoặc) và tỉ lệ con
số/đơn vị của tên người mà máy có ghi. Thẻ DeepSeek trên đoạn món nhãn, test 71 món. Chi phí Claude: 2,89 USD / 426 lượt.

| tên đúng | PhoWhisper | Gipformer | ghép |
| --- | --- | --- | --- |
| Qwen j1 | 63% | 61% | 68% |
| Qwen j2 | 54% | 68% | 62% |
| Claude j1 | 79% | 86% | 92% |
| Claude j2 | 62% | 69% | 73% |
| j2 tiêu chí (Claude): loại / hãng / chi tiết | 97% / 94% / 59% | 99% / 95% / 62% | 100% / 95% / 66% |
| con số trong tên (không LLM) | 60% | 73% | 60% |

Hai giám khảo đồng ý 82% với j2, 76% với j1 (chấm theo tiêu chí ổn định hơn). Claude j1 dễ dãi. 3/4 cách chấm xếp
PhoWhisper thấp nhất; so từng món với PhoWhisper, ghép thắng 11–12 thua 2–5 (Claude, kiểm dấu p 0,02–0,08), Gipformer
thắng 13–16 thua 6–8 (p 0,05–0,38). Khác nhau chủ yếu ở chi tiết phân biệt món (số, dê/bò, size), loại và hãng gần như
luôn đúng. Sửa kết luận trên (chấm j1 bằng Qwen thấy ngang): với tên món, chữ Gipformer hay ghép có vẻ tốt hơn
PhoWhisper chừng 7–11 điểm, nhưng 71 món nên chưa chắc chắn; cần người chấm một mẫu để kiểm giám khảo.

### Người chấm tay (`cham_tay.py`, trang `handoff/cham_ten_mon.html`)

30 món test (một nửa là món Qwen j2 và Claude j2 chấm lệch nhau), mỗi món các cặp tên + hãng khác nhau của 3 bộ chữ,
giấu nguồn. `cham_tay.py trang` sinh trang offline; người chấm bấm Copy kết quả, lưu thành
`data/labels/kiem/cham_ten_ratings_<tên>.json`, rồi `cham_tay.py tinh <file> [file người khác]`.

**Bản 2 (24/11).** Daniel chấm 4 món đầu của bản 1 thì thấy gần như tên nào cũng "gần đúng". Lý do: bản 1 chỉ hiện tên
máy ghi, giấu ô hãng của thẻ (giám khảo LLM thì thấy cả hai), nên tên không có chữ hãng bị trừ; người chấm cũng phải tự
cân một nhãn chung. Bản 2:
- hiện cả "Hãng máy ghi"; hãng máy trùng hệt hãng người gán thì trang tự chọn Đúng (người chấm đổi được, file kết quả
  ghi `brand_auto`); người gán không ghi hãng thì bỏ qua tiêu chí hãng;
- người chấm 4 tiêu chí như giám khảo j2 (loại hàng, hãng, chi tiết phân biệt, cùng món), trang tự ra Đúng / Gần đúng /
  Sai bằng đúng luật `judge.name_rule`. Kết quả lưu từng tiêu chí, nên đổi luật ghép sau này không phải chấm lại;
- mô tả thêm không cộng không trừ; thêm câu "tên nào dùng tốt nhất" mỗi món (không bắt buộc), `tinh` đếm bộ chữ thắng;
- `tinh` so nhãn và từng tiêu chí với Qwen, Claude, Gemini (j2), nhãn với j1, và người với người.

Cùng 30 món, cùng thứ tự như bản 1 (`tao` giữ map cũ, `--new` để rút lại); 78 cặp tên + hãng. Kết quả bản 1 không dùng
lại được (trang lưu khoá khác, `cham_ten_v2`). Thử `tinh` với hai giám khảo đóng vai người chấm: Gemini j2 và Claude j2
khớp nhãn 68% trên 90 cặp (món, bộ chữ) của mẫu này, lệch chủ yếu ở chi tiết phân biệt (64%), loại hàng 94%.

## Sửa tách món đêm 22/11 (Daniel giao chạy qua đêm: hướng 1, 2, 3)

Lỗi soi ở test (`segment.py eval --misses --context N`): Qwen tạo nhiều món cùng mã giỏ (locknlock "mã 34" ×3); chỗ
host nói rõ "qua mã ba tư" ngay đầu khúc 300s vẫn bị gán món cũ; còn lại là ASR méo tên và luật prompt đánh đổi.
Chọn theo train, test chạy một lần cho cấu hình chọn.

- **Hướng 1, gộp món đoán cùng mã giỏ** (`eval --merge-codes`, offline): **loại**. Train v2c + soát 240s: ghép
  195 → 183/229, ±15s 0,67 → 0,66, khớp câu 67% → 66%; v2c không soát: 192 → 180. Cùng số mã thường là món khác (host
  ghim lại đổi vị trí). (Test cũng giảm: 64 → 62.) Vì vậy hướng 3 chỉ đưa mã làm gợi ý, không ép.
- **Hướng 2, khúc gối** (`--method v2d`): mỗi khúc gối lại 60s cuối khúc trước và gán lại phần đó, thêm luật "món
  cuối khúc trước chỉ là kết quả tạm, host nói chuyển món thì đổi ngay".
- **Hướng 3, bảng mã đã gặp** (`--method v2e`): như v2d, thêm dòng "Mã giỏ đã gặp: mã 34 → món 2, 5; …" (ghi rõ chỉ là
  gợi ý) vào mỗi khúc.
- **Hướng 4, tín hiệu hình** (`video/embed.py`: CLIP ViT-B/32 trên CPU, 19.130 khung mỗi 5 giây của 45 cửa sổ, 14
  phút; `video/cuts.py`: mốc "hình đổi" = đỉnh của 1 − cos giữa trung bình k khung trước và sau). Đo offline trên train
  (286 biên): tốt nhất k=2, phân vị 0,9: F1 ±15s 0,26 so với ngẫu nhiên cùng số mốc 0,20, đổi ghim 0,40; hình đổi ∪ đổi
  ghim 0,39 (không hơn ghim). Theo shop: cocoon 0,40 (ngẫu nhiên 0,18), coolmate 0,46 (0,29); anker, concung, sunhouse
  kém hơn ngẫu nhiên (hình đứng yên hay đổi góc). Thử luôn `--method v2f` (v2c + dòng "[hình đổi]" như dòng ghim, dặn
  chỉ là gợi ý) trên train.

Kết quả train (26 cửa sổ, 229 món, Qwen trường tắt suy nghĩ, ép json, t=0, khúc 300s, gộp < 30s); hiệu so với
v2c + soát 240s kèm khoảng 95% bootstrap ghép cặp theo cửa sổ:

| cấu hình | ±15s / ±30s | khớp câu | ghép / đoán | F1 ±15s − v2c+soát | ghép − v2c+soát |
| --- | --- | --- | --- | --- | --- |
| v2c | 0.66 / 0.74 | 65% | 192 / 238 | | |
| **v2c + soát 240s** (đang dùng) | 0.67 / 0.75 | 67% | 195 / 242 | | |
| v2c + soát + gộp trùng mã (hướng 1) | 0.66 / 0.74 | 66% | 183 / 224 | | |
| v2d khúc gối 60s (hướng 2) | 0.66 / 0.74 | 67% | 186 / 233 | −0.009 [−0.033, +0.017] | −9 [−18, −1] |
| v2d + soát | 0.65 / 0.73 | 67% | 187 / 235 | | |
| v2e khúc gối + bảng mã (hướng 3) | 0.68 / 0.75 | 68% | 191 / 235 | +0.011 [−0.018, +0.049] | −4 [−13, +5] |
| v2e + soát | 0.67 / 0.74 | 69% | 193 / 237 | −0.003 [−0.036, +0.036] | −2 [−12, +9] |
| v2f mốc hình đổi (hướng 4) | 0.66 / 0.75 | 66% | 189 / 231 | −0.007 [−0.035, +0.023] | −6 [−13, +2] |
| v2f + soát | 0.65 / 0.74 | 67% | 190 / 234 | | |

**Kết luận: giữ v2c + soát 240s**, không chạy test cho cấu hình nào mới (không cấu hình nào hơn trên train; test giữ
nguyên số đã báo). v2d ghép ít hơn thật (khoảng tin cậy dưới 0). Mọi cách sửa bằng prompt hay tín hiệu phụ (mã giỏ,
khúc gối, hình đổi) đều cho kết quả trong khoảng ±0,02 F1 và ±10 món: tách món theo lời host bằng Qwen 27B có vẻ đã
chạm trần ~0,67 / 0,75 trên train. Muốn hơn nữa cần thay đổi lớn hơn (model lớn hơn hay fine-tune trên nhãn, hoặc
tín hiệu hình tốt hơn CLIP độ đổi thô, vd đọc ô thông tin món).

## Thẻ món bằng Claude Sonnet 5 (24/11, nhánh ba-lop)

`card.py run --provider kaggle` (Kaggle Model Proxy, prompt v3 như DeepSeek; `providers.py` tự lấy khoá mới khi khoá
1 giờ hết hạn). Test, chấm bằng cùng script:

| | tên F1 từ | brand | ngành | giá đúng (nhãn có giá) | bịa giá (nhãn trống) | claims F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Sonnet, món nhãn | 0,63 | 82% | 99% | 12/18 | 6/53 (11%) | 0,55 |
| DeepSeek, món nhãn | 0,65 | 83% | 96% | 14/18 | 3/53 (6%) | 0,58 |
| Sonnet, cả chuỗi (Qwen v2c + soát 240s) | 0,57 | 76% | 90% | 10/18 | 8/53 (15%) | 0,48 |
| DeepSeek, cả chuỗi | 0,56 | 77% | 87% | 10/18 | 5/53 (9%) | 0,48 |

Ngang nhau trong mức nhiễu; Sonnet bịa giá nhiều hơn khi nhãn không có giá (prompt v3 chỉnh theo DeepSeek).

**Chấm tên theo nghĩa bằng Gemini 3 Flash (24/11 chiều).** Qwen trường hỏng cả ngày, Claude chấm Claude thì thiên vị,
nên thử Gemini làm giám khảo j2 (`judge.py run --judge-provider kaggle --judge-model google/gemini-3-flash-preview
--rubric j2`). Kiểm giám khảo trước trên 3 bộ thẻ DeepSeek đã có điểm Qwen j2 và Claude j2 (PhoWhisper, Gipformer,
ghép; 213 lượt, `judge.py agree`, bảng ở `data/llm/judge_agree_j2_test.txt`):

| cặp giám khảo | khớp đúng/gần đúng/sai | kappa | khớp chi tiết phân biệt |
| --- | --- | --- | --- |
| Gemini / Qwen | 87% | 0,74 | 83% |
| Claude / Qwen | 82% | 0,62 | 69% |
| Gemini / Claude | 78% | 0,53 | 65% |

Tên đúng theo Gemini: PhoWhisper 56%, Gipformer 68%, ghép 61% (Qwen 54% / 68% / 62%). Gemini gần Qwen hơn cả
Claude gần Qwen, nên dùng thay Qwen được. Thẻ test món nhãn, giám khảo Gemini j2:

| thẻ | tên đúng | đúng + gần đúng | chi tiết đúng | con số trong tên (không LLM) | claims F1 nghĩa |
| --- | --- | --- | --- | --- | --- |
| DeepSeek v3 | 56% | 99% | 59% | 60% | 0,84 |
| Sonnet v3 | 42% | 99% | 42% | 42% | 0,86 |

Từng món: DeepSeek hơn 17, Sonnet hơn 7 (kiểm dấu p 0,06). Sonnet viết tên chung chung, bỏ dung tích, vị, mã
(vd "kẹo mút hỗ trợ sức khỏe cho bé" so với "kẹo mút Yuukit vị kiwi/việt quất hộp 20 cái"), độ đo không dùng LLM cũng
thấy vậy. Loại hàng và hãng ngang nhau; claims Sonnet nhỉnh hơn chút. Prompt v3 chỉnh theo DeepSeek; muốn dùng Sonnet
cho thẻ thì phải dặn giữ chi tiết phân biệt món (chọn trên train). Gemini 3 Flash vẫn suy nghĩ ngầm trên proxy nên
`judge.py` cho giám khảo Kaggle `max_tokens` 8192 (2048 có lúc cắt cụt json); câu trả lời hỏng thì lần chạy sau chấm lại.

## Tách món bằng Gemini 3 Flash (24/11, nhánh ba-lop, khi Qwen trường hỏng)

Máy chủ Qwen trường hỏng từ ~2:50 ngày 24/11 (trả "!!!!", bật suy nghĩ thì rỗng). Trên Kaggle Model Proxy,
`qwen/qwen3-next-80b-a3b-instruct` có trong danh sách nhưng gọi báo 404; Gemini 3 Flash gọi được. Chạy cùng cấu hình
online (v2c, khúc 300s, soát 240s), không gửi temperature (proxy), qua tài khoản Kaggle thứ hai (`--provider kaggle2`).
Chọn trên train (soát 240s thêm +0,01, giữ cho giống cấu hình Qwen), test chạy một lần.

| | train ±15s / ±30s F1 | train ghép | test ±15s / ±30s F1 | test ghép |
|---|---|---|---|---|
| Qwen v2c + soát 240s | 0,67 / 0,75 | 195/229 | 0,69 / 0,79 | 64/71 |
| Gemini v2c | 0,74 / 0,80 | 208/229 | 0,74 / 0,85 | 65/71 |
| **Gemini v2c + soát 240s** | **0,75 / 0,81** | **210/229** | **0,73 / 0,84** | **66/71** |

Thẻ Sonnet trên món Gemini (cả chuỗi test): tên F1 0,53, brand 75%, ngành 93%, giá 11/18 (bịa 15%), claims 0,48;
món Qwen: 0,57, 76%, 90%, 10/18, 0,48. Tách tốt hơn nhưng thẻ ngang.

Chi phí: Gemini tách cả train ~2,5 USD (~0,1 USD/cửa sổ 40 phút). Proxy Kaggle là công cụ benchmark; dùng Gemini cho
bản chạy thật thì phải gọi API Google riêng. Lệnh xem model và hạn mức: `llm/providers.py kaggle-models [--provider kaggle2]`.
Kết quả: `data/llm/google-gemini-3-flash-preview/seg_v2c_t0_c300{,_split240}/`.

**Gemini 3.1 Flash-Lite (24/11 tối), chỉ train.** Lý do thử: Free tier của API Google cho Gemini 3 Flash chỉ 20
lượt/ngày (một phiên live 2 giờ cần ~30), Flash-Lite 500 lượt/ngày. Cùng cấu hình, `--provider kaggle --model
google/gemini-3.1-flash-lite-preview`; proxy nhận `reasoning_effort` nên thêm `--thinking enabled` (= medium; mặc định
Flash-Lite không suy nghĩ). Train, gộp < 30s:

| | ±15s / ±30s F1 | khớp câu | ghép | giây/khúc (trung vị) |
|---|---|---|---|---|
| Qwen v2c + soát 240s | 0,67 / 0,75 | 67% | 195/229 | 35 |
| Flash-Lite, không suy nghĩ | 0,69 / 0,75 | 67% | 201/229 | 2,8 |
| Flash-Lite, không suy nghĩ + soát 240s | 0,66 / 0,73 | 65% | 200/229 | |
| Flash-Lite, suy nghĩ medium (+ soát 240s ngang) | 0,67 / 0,75 | 68% | 192/229 | 5,3 |
| Gemini 3 Flash + soát 240s | **0,75 / 0,81** | **76%** | **210/229** | 15 |

Flash-Lite ngang Qwen, kém Gemini 3 Flash rõ; không chạy test. Dùng được làm dự phòng miễn phí khi Qwen trường hỏng
(nhanh, 500 lượt/ngày), không thay được Gemini 3 Flash.

## Thẻ món prompt v4 + Gemini 3 Flash (27/11)

Prompt v4 (`card.py --prompt v4`) chỉ đổi luật `name`: giữ mọi chi tiết phân biệt món (dung tích, vị, size, công suất,
quy cách, đối tượng dùng), ví dụ lấy từ lỗi thật của Sonnet v3. Chọn trên 40 món train (`--sample 40`, seed 363), chấm
tên bằng 2 giám khảo j2 (Gemini 3 Flash và Claude Sonnet 5, mỗi giám khảo chấm cả thẻ của mình lẫn của model kia):

| thẻ (train 40 món) | tên đúng (Claude chấm) | tên đúng (Gemini chấm) | chi tiết đúng (Gemini) | giá đúng (nhãn có giá) | bịa giá |
|---|---|---|---|---|---|
| DeepSeek v3 | 52% | 55% | 56% | 7/10 | 2/30 |
| Sonnet v3 | 42% | 48% | 53% | 7/10 | 2/30 |
| Sonnet v4 | 55% | 68% | 79% | 6/10 | 2/30 |
| Gemini v3 | 68% | 62% | 60% | 6/10 | 2/30 |
| **Gemini v4** | **78%** | **80%** | 80% | 7/10 | 1/30 |

Cả hai giám khảo cùng xếp Gemini v4 đầu, nên không phải giám khảo thiên vị model nhà. Test chạy một lần cho Gemini v4
(71 món nhãn):

| thẻ (test 71 món) | tên đúng (Claude) | tên đúng (Gemini) | sai | hãng | ngành | giá đúng (nhãn có giá) | bịa giá | claims F1 nghĩa |
|---|---|---|---|---|---|---|---|---|
| DeepSeek v3 | 62% | 56% | 1–2 | 94% | 96% | 14/18 | 3/53 | 0,82–0,84 |
| Sonnet v3 | 56% | 42% | 1–2 | 91–94% | 99% | 12/18 | 6/53 | 0,86 |
| **Gemini v4** | **86%** | **83%** | 0–1 | 99–100% | 99% | 12/18 | 3/53 | 0,85–0,87 |

Tên dài hơn nên F1 trùng từ thấp hơn (0,62 so với 0,65); giá kém DeepSeek 2 món. Gemini v4 ~0,6 cent mỗi món (test
71 món: vào 178 nghìn, ra 113 nghìn token), khoảng nửa Sonnet. Từ 27/11 `pipeline/run_session.py` mặc định thẻ món
Gemini 3 Flash v4 (`--card-provider`, `--card-model`, `--card-prompt`). `judge.py` sửa: proxy Kaggle tài khoản 2, 3
cũng không gửi `response_format` (trước đó báo 400 "failed to convert config").

## Giá món: prompt v5, v6 (27/11)

Gemini v4 trên toàn train (285 món): giá đúng 57/76, bịa 17/209. Đọc 36 món sai trên train: nhiều bậc số lượng thì lấy
bậc rẻ nhất (4 món Con Cưng, nhãn lấy bậc mua ít nhất), giá ước chừng ("khoảng tầm bốn trăm", "đầu hai", "dưới 2,7
triệu") vẫn ghi thành số (~8 món), có giá lẻ mà lấy giá combo; còn lại là giá nói ngoài đoạn món (C27), số ASR nghe
méo (1.706.000 / 1.760.000) hay nhãn ước chừng mà vẫn ghi số, prompt không sửa được. v5 viết lại luật `sale_price`
(bậc mua ít nhất, giá lẻ, liệt kê dấu hiệu ước chừng); v6 = v5 + "có thêm con số chắc chắn thì ghi số đó" (v5 khắt
khe quá). Chọn trên train, test chạy một lần cho v6:

| Gemini 3 Flash | train: giá đúng (nhãn có giá) | train: bịa giá | train: đúng cả trống | test: giá đúng | test: bịa | test: đúng cả trống | test: tên đúng (Gemini j2) |
|---|---|---|---|---|---|---|---|
| v4 | 57/76 | 17/209 | 87% | 12/18 | 3/53 | 87% | 83% |
| v5 | 52/76 | 6/209 | 89% | – | – | – | – |
| **v6** | 54/76 | 5/209 | 91% | 12/18 | **1/53** | **90%** | 80% |
| DeepSeek v3 (test) | – | – | – | 14/18 | 3/53 | 90% | 56% |

Số train lạc quan vì đã đọc lỗi train khi viết v5/v6. Trên test v6 không bắt thêm giá đúng nhưng bịa ít hơn, đúng cả
trống ngang DeepSeek; tên ngang v4 (lệch 2 món). `pipeline/run_session.py` mặc định `--card-prompt v6`. Chưa thử:
`--text both` (Gipformer nghe số tốt hơn), đưa câu báo giá ngoài đoạn món (cùng mã ghim) vào thẻ.

## Thẻ Gemini v6 trên bộ chữ khác (27/11, chỉ train)

Thử vì Tân chấm tên thẻ DeepSeek (26/11) thấy chữ ghép / Gipformer nhỉnh hơn, và Gipformer có vẻ nghe số tốt hơn.
`card.py --prompt v6 --text "" | gip | both`, 285 món train, tên chấm bằng Gemini j2:

| bộ chữ | giá đúng (nhãn có giá) | bịa giá | đúng cả trống | tên đúng | tên sai | hãng đúng | token vào |
|---|---|---|---|---|---|---|---|
| **PhoWhisper** | 54/76 | 5/209 | 91% | 82% | 8 | 92% | 658 nghìn |
| Gipformer | 53/76 | 5/209 | 90% | 81% | 11 | 92% | 642 nghìn |
| ghép hai bộ | 51/76 | 7/209 | 89% | 83% | 6 | 94% | 899 nghìn |

Ngang nhau trong mức nhiễu (lệch 1–3 món), chữ ghép tốn thêm ~40% token vào. Không chạy test; giữ PhoWhisper.
Với Gemini v6, đổi bộ chữ không sửa được giá: phần còn sai chủ yếu là chọn giá nào giữa nhiều giá host nói và giá
nói ngoài đoạn món, không phải ASR nghe sai số.

## Prompt v7: con số cụ thể + trích dẫn giá (27/11, ý Daniel)

v7 = v6 nhưng (1) "khoảng / tầm" kèm một con số cụ thể ("tầm bảy trăm mốt", "khoảng 251k một gói") thì vẫn ghi số,
chỉ mức làm tròn để ước lượng ("khoảng tầm bốn trăm", "đầu hai", "dưới 3 triệu") mới để trống: nhãn ghi theo C18 nên
~7 món train v6 bị tính thiếu giá; viết "con số cụ thể", không viết "số lẻ" (LLM dễ hiểu thành chẵn / lẻ); (2) thẻ
thêm `sale_quote` (câu host báo giá, nguyên văn, kèm mốc) và `prices` (mọi mức giá host nói, loại chot / goc / voucher /
bac / bien_the / uoc_chung, kèm câu trích). `card.quote_grounded` kiểm câu trích có thật trong lời host (tỉ lệ chữ
khớp ≥ 0,7, không dựa vào mốc giờ). `card.py eval` thêm "giá nhãn có trong thẻ" (ô giá, giá gốc, prices, số trong
price_hint) và `card.py baseline` (mốc không LLM).

| Gemini 3 Flash | train: giá đúng | train: bịa | test: giá đúng | test: bịa | test: giá nhãn có trong thẻ | test: tên F1 từ |
|---|---|---|---|---|---|---|
| luôn để trống (mốc) | 0/76 | 0/209 | 0/18 | 0/53 | – | – |
| v6 | 54/76 | 5/209 | 12/18 | 1/53 | 15/18 | 0,56 |
| **v7** | **64/76** | 13/209 | **14/18** | 3/53 | **16/18** | 0,60 |
| DeepSeek v3 | – | – | 14/18 | 3/53 | – | 0,65 |

Câu trích khớp lời host: train 83/83, test 20/20, nên "bịa giá" của v7 không phải LLM bịa số: đó là câu host có nói
thật mà nhãn để trống. 13 ca train: ~6 host nói giá rõ ("lon nhỏ thì sẽ có giá là ba trăm bốn mươi sáu ngàn", "số
mười tám là một trăm mười") mà nhãn trống; ~4 ước chừng v7 vẫn ghi số ("khoảng gầm là bốn trăm rưỡi"); ~3 chữ ASR
méo. Chọn v7 trên train (giá đúng +10, bịa +8, đúng cả trống ngang 91%), test một lần. Pipeline mặc định
`--card-prompt v7`; `bang.md` có dòng "giá lấy từ câu" (hay "ghi chú giá" khi không có giá), `bang.csv` thêm cột câu
báo giá, ghi chú giá, các mức giá (`pipeline/product_result.py`).


## Câu nguồn cho claims (`claim_source.py`, 2/12)

Mỗi claim của thẻ tìm 1–3 câu liền nhau trong lời host của món trùng chữ nhiều nhất. Điểm là trung bình của phần tiếng
và phần cặp tiếng liền nhau của claim có trong cửa sổ (bỏ hư từ). Dưới 0,4 thì gắn cờ "không thấy trong lời host".
Chỉ dùng code, không gọi LLM, không đổi prompt thẻ v7, nên mọi số chấm thẻ ở trên giữ nguyên. Trước khi so, cả claim
và lời host qua cùng bước chuẩn hoá: số bằng chữ đổi ra chữ số ("một trăm bốn mươi oát" → "140 w", "hai mươi nghìn mi
li ampe" → "20000 mah"), bỏ dấu ngăn nghìn, gộp vài chữ kỹ thuật ASR hay nghe méo ("tay si", "taxi" → type-C;
"lining" → lightning; "u vê" → UV). Các luật chuẩn hoá này rút ra khi đọc lỗi trên train.

Không có nhãn "claim này host có nói không", nên dùng claim người gán làm mẫu dương (người viết từ lời host). Mẫu âm
là claim người gán của món khác: dễ = món cùng ngành, khác shop; khó = món khác trong cùng cửa sổ. Mẫu âm có nhiễu,
vì hai món cùng loại có thể chung một ý đúng.

| cấu hình mix, 3 câu, ngưỡng 0,4 | train | test (một lần) |
|---|---|---|
| claim người có nguồn | 427/460 (93%) | 143/151 (95%) |
| claim của món khác cùng cửa sổ vẫn "có nguồn" | 40/454 (9%) | 22/150 (15%) |
| claim món khác shop vẫn "có nguồn" | 12/474 (3%) | – (test mỗi ngành một shop) |
| **claim thẻ Gemini v7 có nguồn** | 573/658 (87%) | 165/186 (89%) |
| món có ≥ 1 claim bị cờ | 63/285 (22%) | 18/71 (25%) |
| thẻ v6, giám khảo j2 nói claim cùng ý nhãn: có nguồn / bị cờ | 74% / 51% | 84% / 45% |

Chọn trên train: mọi cách tính (tiếng, cặp tiếng, trung bình; 1/2/3/5 câu; có/không dấu; có/không idf) đều AUC khó
0,95–0,96, chênh trong mức nhiễu. Giữ trung bình, 3 câu, có dấu, không idf (khỏi mang bảng idf theo pipeline). Ngưỡng
0,4 gần ngưỡng Youden 0,37 so với mẫu âm khó.

Đọc kết quả:
- Claim máy có nguồn gần bằng claim người (87–89% so với 93–95%), nên LLM ít thêm ý host không nói.
- **Cờ không có nghĩa là LLM bịa.** Claim bị cờ chỉ khớp nhãn ít hơn (45–51% so với 74–84%). Đọc tay thì khoảng một
  nửa là claim đúng mà chữ khác: ASR méo, nhất là Anker ("sạc mắc xếp" = MagSafe; điện tử train chỉ 65% có nguồn),
  hoặc host diễn đạt khác ("75 giờ" và host nói "75 tiếng", "tăng cân" và "tăng ki", "inox 304" đọc kiểu khác). Nửa
  còn lại là ý chung chung hay không phải công dụng ("miễn phí vận chuyển", "bảo hành 2 năm", "cho cả nam và nữ").
  Vì vậy chữ trên trang cho shop nên là "chưa thấy trong lời host, nghe lại để chắc", và claim có nguồn thì kèm mốc
  giờ để bấm nghe lại.
- Các lỗi đọc thấy trên test (tiếng/giờ, "ba lẻ bốn") **chưa sửa**, để số test còn sạch. Muốn sửa thì kiểm trên train
  rồi ghi lại là đã xem lỗi test.

```
python llm/claim_source.py eval --side train      # lưới + ngưỡng, ghi data/llm/claim_source_train.{txt,csv}
python llm/claim_source.py eval --side test       # cấu hình đã chọn
python llm/claim_source.py show --side train      # in claim bị cờ kèm đoạn gần nhất
python llm/test_claim_source.py
```

Dùng trong code: `claim_source.claim_sources(lines, claims)`, với `lines` cùng dạng "[mm:ss] lời host" như đầu vào
thẻ. Mỗi claim trả về {claim, score, ok, time, text}. Chưa nối vào pipeline và trang web.
