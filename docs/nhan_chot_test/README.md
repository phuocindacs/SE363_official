# Nhãn chốt của tập test (31/12/2026)

Hai người gán đã bàn lại các câu lệch nhau trên 9 cửa sổ test (3.884 câu) và chốt một nhãn cho mỗi câu.
Thư mục này giữ nhãn chốt và số liệu tính thử. **Chưa thay nhãn trong bộ dataset trên Drive, chưa đổi số trong README và báo cáo, chưa train lại model.**

## File

- `pha.csv`: mỗi câu một dòng.
  - `cua_so`, `utt_id`: ghép với bộ dataset (cửa sổ thứ hai có hậu tố `__w2`).
  - `phuoc_2412`, `tan_2412`: nhãn mỗi người nộp ngày 24/12, trước khi bàn.
  - `nhan_goc`: nhãn tháng 11, đang dùng trong dataset.
  - `nhan_chot`: nhãn cuối.
  - `nguon`: `giu_nhan_goc`, `chot_dot_1` (218 câu) hoặc `chot_dot_2` (375 câu).
- `mon_doi.csv`: 6 đoạn đổi món (83 câu). Đoạn không có trong file giữ món như nhãn gốc.

Không kèm lời thoại; lấy từ bộ dataset theo `utt_id`.

## Hai người gán giống nhau tới đâu

Đo trên bộ nộp 24/12, trước khi bàn. Việc chốt nhãn không làm đổi các số này.

| Thước đo | Kết quả | Mốc |
|---|---|---|
| Pha, 7 nhãn, Cohen's kappa | 0,62 [0,58; 0,66] | đạt 0,60, chưa tới 0,70 |
| Pha, 3 nhóm, Cohen's kappa | 0,74 [0,69; 0,79] | qua 0,70 |
| Biên món, F1 lệch ≤ 15 giây | 0,80 | đạt 0,80 |
| Đoạn món, F1 IoU ≥ 0,5 | 0,83 | đạt 0,80 |
| Highlight, F1 IoU ≥ 0,5 | 0,69 | chỉ báo số |

Khoảng tin cậy 95% lấy mẫu lại theo cửa sổ. Hai người đều đã duyệt một phần 9 cửa sổ này hồi tháng 11, nên đây không phải lần đầu thấy dữ liệu.

## Nhãn thay đổi

246 câu đổi pha (6,3%), trong đó 146 câu đổi cả nhóm.

| Pha | Nhãn gốc | Nhãn chốt |
|---|---|---|
| INTRO | 655 | 549 |
| DEMO | 171 | 265 |
| BENEFIT | 461 | 421 |
| PRICE_DEAL | 181 | 189 |
| CTA | 1370 | 1347 |
| QA | 871 | 946 |
| FILLER | 175 | 167 |

## Điểm hệ thống khi chấm bằng nhãn chốt

Cùng kết quả đoán, chỉ đổi nhãn chấm. Cột nhãn gốc ra đúng số đang ghi trong README.

| Thước đo | Nhãn gốc | Nhãn chốt |
|---|---|---|
| PhoBERT 7 pha, macro-F1 (trung bình 3 seed) | 0,612 | 0,616 |
| PhoBERT 3 nhóm, macro-F1 (trung bình 3 seed) | 0,783 | 0,782 |
| PhoBERT + LightGBM 3 nhóm, macro-F1 | 0,815 | 0,811 |
| Riêng DEMO, PhoBERT 7 pha, F1 | 0,33 | 0,37 |
| Tách món Gemini, F1 biên ±15 giây | 0,727 | 0,720 |
| Tách món Gemini, F1 biên ±30 giây | 0,845 | 0,847 |

## Giới hạn

- Bước chốt có AI gợi ý và điền nhãn, hai người duyệt lại.
- So từng người với nhãn chốt không phải số độc lập, vì chính hai người quyết nhãn đó.
- Luật "tay chỉ đúng bộ phận thì tính DEMO" mới chỉ áp cho tập test. Tập train và dev vẫn theo nhãn cũ.
- Chưa chấm lại với nhãn chốt: bản chữ Gipformer, thẻ món, clip highlight.
