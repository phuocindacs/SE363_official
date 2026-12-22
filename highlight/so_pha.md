# 3 nhóm pha hay 7 pha: gộp lại có mất thông tin shop cần không? (22/12)

**Kết luận.** Trên tập test, đưa nhãn 7 pha cho LLM không làm phần giải thích clip chi tiết hơn 3 nhóm, kể cả khi dùng nhãn đáp án. Clip shop nhận được cũng gần như không đổi. Cái mất khi gộp là nhãn riêng cho đoạn thử món (DEMO): với nhãn đáp án, 7 pha giúp LLM chỉ ra clip có thử món tốt hơn (F1 0,90 so với 0,78).

## 1. Độ đúng của nhãn pha

Cùng 9 cửa sổ test, 5 shop không có trong train, 3.884 câu.

| 7 pha (PhoBERT, trung bình 3 seed) | F1 | 3 nhóm (PhoBERT + LightGBM, đang dùng) | F1 |
|---|---|---|---|
| INTRO | 0,62 | BAN (INTRO + DEMO + BENEFIT) | 0,81 |
| DEMO | 0,33 | | |
| BENEFIT | 0,65 | | |
| PRICE_DEAL | 0,82 | GIA_CHOT (PRICE_DEAL + CTA) | 0,87 |
| CTA | 0,82 | | |
| QA | 0,66 | KHAC (QA + FILLER) | 0,77 |
| FILLER | 0,38 | | |
| **macro-F1** | **0,61** | **macro-F1** | **0,815** |

Hai số macro-F1 không so thẳng được: phần lớn chênh lệch là do bài ít lớp hơn. Cộng xác suất 7 pha thành 3 nhóm, không train lại, đã được 0,79 (`model/README.md`).

DEMO yếu nhất vì hiếm và tùy shop: 467 trên 16.110 câu (2,9%), 5 trên 17 shop không có câu nào, hai shop yody và cocoon chiếm 230 câu.

## 2. Thí nghiệm

Hệ thống không đưa nhãn pha vào prompt nào. Ở đây nhãn được gắn thêm cạnh mỗi câu để xem LLM có dùng được phần chi tiết của 7 pha không. Clip và prompt giống nhau, chỉ khác nhãn:

| Mã | Nhãn trong prompt |
|---|---|
| K | không có, như hệ thống đang chạy |
| P3, P3b | 3 nhóm do máy đoán; P3b là chạy lại y nguyên để đo dao động của LLM |
| P7 | 7 pha do máy đoán |
| G3, G7 | 3 nhóm và 7 pha theo nhãn đáp án, tức mức tốt nhất nếu model pha đoán đúng hết |

- **LLM:** Gemini 3 Flash chấm 336 clip ứng viên (prompt `clip_j2`) và viết giải thích cho 120 clip, mỗi ý kèm mã câu.
- **Giám khảo:** Claude Sonnet 5, không biết bản nào của điều kiện nào. Kiểm từng ý có trong lời host không, rồi so từng cặp hai lần với thứ tự đổi chỗ.
- **Khoảng tin cậy 95%:** bootstrap theo cửa sổ.
- Prompt thử trên 2 phiên train. Thước đo chính và ba điều kiện ở mục 4 đặt trước khi chạy test.

## 3. Kết quả

| | K | P3 | P3b | P7 | G3 | G7 |
|---|---|---|---|---|---|---|
| Ý đúng mỗi clip | 7,47 | 7,47 | 7,59 | 7,38 | 7,53 | 7,49 |
| Ý sai | 4,2% | 4,2% | 4,0% | 5,6% | 5,1% | 5,1% |
| Món có clip trùng clip nhãn | 59/71 | 58/71 | 59/71 | 58/71 | 59/71 | 58/71 |
| Báo đúng clip có thử món (F1) | 0,66 | 0,72 | 0,74 | 0,73 | 0,78 | 0,90 |

| So trực tiếp | Điểm bên sau (50% là ngang nhau) | Ý đúng mỗi clip |
|---|---|---|
| P3 và P7 | 49% [45; 52] | −1,1% [−4,8; +2,0] |
| G3 và G7 | 49% [41; 57] | −0,4% [−4,6; +3,9] |
| P3 và P3b (dao động) | 55% [51; 60] | +1,7% [−1,7; +4,5] |

LLM đã đọc nguyên lời host, còn nhãn pha chỉ tóm tắt lại chính lời đó. Đây là cách hiểu hợp lý nhất cho kết quả trên, chưa kiểm riêng.

## 4. Có đáng giữ 7 pha không

| Điều kiện đặt trước cho P7 so với P3 | Kết quả | |
|---|---|---|
| Ý đúng tăng từ 10%, khoảng tin cậy không chứa 0 | −1,1% [−4,8; +2,0] | không đạt |
| Được chọn nhiều hơn, cận dưới trên 50% | 49% [45; 52] | không đạt |
| Ý sai không tăng quá 2 điểm phần trăm | +1,4 | đạt |

Vì vậy hệ thống giữ 3 nhóm. Phần mất (đoạn nào host thử món) được bù bằng lượt chấm clip, trong đó LLM chỉ ra câu host thử món. Không có nhãn pha, cách này đạt F1 0,66: đúng 96% khi báo có thử, nhưng chỉ bắt được 51% số clip có thử. Nếu sau này shop cần lọc riêng clip thử món thì nhãn DEMO chính xác sẽ có ích.

## 5. Giới hạn

- Test chỉ có 5 shop. Chạy lại y nguyên P3 đã lệch tới 55%, nên chênh cỡ 5 điểm phần trăm không có ý nghĩa.
- Chỉ 19 trong 120 clip được giải thích có thử món, quá ít để kết luận riêng cho nhóm này: G7 được chọn 67%, nhưng P3b cũng được chọn 66%. Số này xem thêm sau khi có bảng chính.
- 71 trong 95 clip ứng viên có thử món là của yody.
- Giám khảo là LLM, chưa có người chấm lại.
- P3 có thêm bước LightGBM, P7 thì không. So G3 với G7 không bị ảnh hưởng bởi điều này.
- F1 0,90 của G7 là mức trần, vì nhãn trong prompt chính là đáp án.
- Lượt khai món trong đoạn cũng đã thử với 6 điều kiện: số món bị sót được khai ra là 3–4 trên 5 ở mọi điều kiện, còn mục thừa của G7 cao hơn G3 (14% so với 6%). Code chấm phần này chưa có trong repo.

Chạy lại: `python highlight/so_pha.py` (các bước ở đầu file; cần dữ liệu ở `data/`).
