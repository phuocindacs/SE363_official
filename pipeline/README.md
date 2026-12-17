# Chạy cả chuỗi cho một phiên (offline)

`pipeline/run_session.py` nối các khâu đã chốt ngày 18/11 thành một lệnh, chạy trên một phiên đã quay mà **không cần nhãn**:

| Khâu | Cách làm | Ghi chú |
|---|---|---|
| Câu | `sentences.json` (PhoWhisper + vibert-capu, có sẵn trên Drive) | phiên mới phải chạy `asr/transcribe.py` và `asr/resegment.py` trước |
| Pha từng câu | **3 nhóm** BAN / GIA_CHOT / KHAC (Daniel chốt 24/11; `--groups 7` để chạy 7 pha như trước). **PhoBERT + LightGBM** (25/11): xác suất của 5 model PhoBERT bỏ shop (lần `20261125_0105`; câu trong cửa sổ nhãn dùng dự đoán sẵn, câu train lấy model chưa thấy shop đó; câu khác chạy 5 model ngay trên máy bằng `phase.py predict`, cache ở `phobert.jsonl`, `--no-predict` để tắt) được LightGBM `model/stack_g3.*` chỉnh lại, dùng thêm câu lân cận, chữ, comment, ghim và vị trí trong món của chính lần tách món này (nên chạy sau bước tách món). Câu chưa có dự đoán PhoBERT thì Naive Bayes học từ nhãn train. `--no-stack`: PhoBERT thuần (lần `20261124_0252`) | cần trọng số ở `data/phase_runs/20261125_0105/runs/g3oof_f*/model` và torch CPU trong `.venv` (`model/README.md`); CPU ~13 câu/giây mỗi model, phiên 2 giờ ~900 câu ~6 phút. Thiếu thì câu đó dùng NB. Test macro-F1 3 nhóm: PhoBERT + LightGBM 0,815, PhoBERT 0,78, NB 0,72 (7 pha: 0,61 / 0,52). Câu của shop train/dev: LightGBM đã học trên chính các câu đó, số pha trên các phiên này lạc quan |
| Tách món | **Gemini 3 Flash** (chốt 24/11), v2c theo khúc **300 giây** + soát đoạn > 240s, gộp đoạn < 30s; `--seg-provider uit-qwen` để dùng Qwen3.8-27B trường | thử nghiệm qua proxy Kaggle (10 USD/ngày mỗi tài khoản); demo thật gọi API Google Tier 1, ~0,2 USD/giờ live |
| Thẻ món | DeepSeek `deepseek-flash`, card v3 (`--card-provider uit-qwen` để dùng Qwen) | mỗi món một lời gọi, tốn ít tiền |
| Highlight + lý do | `highlight/chon_hl.py` (công thức theo luật 4.3, trọng số 3 nhóm chỉnh trên train ở `weights_g3.json`, không còn cờ `weak_hl`); `--hl explain` / `--hl pick` để LLM viết lý do / tự chọn clip | công thức không gọi LLM; với 3 nhóm, lý do theo luật để trống (chấm clip theo xếp hạng top 3 và thang điểm `highlight/thang_diem_clip_v1.md`) |

```bash
.venv/Scripts/python pipeline/run_session.py tt_prettyskin.vietnam_20261027_0922
```

```bash
.venv/Scripts/python pipeline/run_session.py tt_cocoon.vietnam_20261025_0636 --start 180 --end 2580
```

Kết quả ở `data/pipeline/<phiên>__<từ>-<đến>/`:
- `bang.md`: đọc nhanh, mỗi món một mục (tên, giá, các đoạn bán, clip, lý do);
- `bang.csv`: cùng nội dung, mở bằng Excel;
- `tach_mon.json` (câu trả lời của LLM tách món từng khúc, thời gian từng khúc), `the/<món>.json` (thẻ món), `ket_qua.json`.

Chạy lại thì dùng lại tách món và thẻ đã có (theo mã đầu vào); `--dry` chỉ in kế hoạch.

Chưa có: chạy theo live (bộ phát lại theo tốc độ thật), PhoBERT dự đoán cho phiên bất kỳ (cần GPU hoặc tải trọng số về và cài torch), cập nhật thẻ khi món quay lại (hiện mỗi món một thẻ, gom mọi đoạn của món).

## Cột người xem (24/11)

`bang.csv` có thêm 4 cột, `bang.md` thêm một dòng mỗi món, kèm chú thích ở đầu `bang.md` và file `bang_chu_thich.txt`:

- `người xem TB lúc bán món`, `người xem TB trong clip`: số người đang xem TikTok gửi về khi quay (RoomUserSeqEvent,
  2–5 giây một lần), lấy mẫu mỗi 5 giây rồi lấy trung bình trong khoảng (món nhiều đoạn: trung bình theo thời lượng).
- `lúc bán món đông hơn % thời gian phiên`, `clip đông hơn % thời gian phiên`: phân vị trong chính phiên đó, X% số mốc
  5 giây của cả phiên có ít người xem hơn (bằng nhau tính nửa). 50% là mức trung vị của phiên; không so giữa các phiên.

Tính sau khi phiên kết thúc (cần cả phiên). Chỉ để tham khảo, không dùng để chọn hay loại clip: đo trên nhãn 24/11 không
có tín hiệu (`highlight/README.md`), người xem tăng dần theo phiên và phụ thuộc lượng TikTok đẩy vào.
