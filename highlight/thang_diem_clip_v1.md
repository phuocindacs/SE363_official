# Thang điểm clip highlight v1 (bản nháp, chờ Daniel và Tân sửa)

## Mục đích

Một clip highlight là đoạn 30–90 giây cắt từ live mà **người không xem live vẫn hiểu là món gì và thấy có lý do để mua**.

Shop không cần máy đoán trúng đúng clip một người đã chọn. Shop cần mỗi món có các clip để duyệt, clip nào cũng có điểm và lý do. Vì vậy hệ thống làm như sau (Daniel đổi 25/11: không cắt ở top 3):

1. Với mỗi món, cắt **mọi clip không trùng nhau** (hai clip chồng nhau quá 30% thì bỏ clip điểm thấp hơn) và xếp theo điểm.
2. Chấm từng clip theo thang dưới đây. **Clip nào đạt thì đưa hết**, xếp từ điểm cao xuống; shop tự chọn clip để đăng.
3. Món không có clip nào đạt: vẫn đưa **clip điểm cao nhất**, gắn nhãn "tạm, chưa đạt" (thay cờ `weak_hl`), để món nào cũng có ít nhất một highlight (Daniel lo không có HL, 25/11).

Số clip mỗi món vì vậy tùy món: món ngắn thường 1–2 clip, món dài nhiều hơn. Đo trên train (món nhãn, công thức 3 nhóm, chưa có ngưỡng): cắt hết thì trung bình 3,1 clip mỗi món, món từ 3 phút 6,5 clip. Vì vậy **ngưỡng "đạt" là thứ quyết định**: không có ngưỡng thì máy đưa gần như cả món.

Ràng buộc giữ như luật 4.3, không chấm điểm: dài 30–90 giây, nằm trọn trong đoạn của chính món đó, cắt theo biên câu. Món bán dưới 30 giây thì clip là cả đoạn món (cờ `short`).

## Hai loại clip

Giá trong live thường chỉ có hiệu lực lúc live. Clip có câu "giá live hôm nay 329k" mà đăng sau buổi live thì dễ sai giá. Vì vậy tách hai loại:

| Loại | Dùng để | Chấm |
|---|---|---|
| **Giới thiệu** | Đăng lâu dài (video TikTok, trang sản phẩm) | Tiêu chí 1–4; không cộng điểm giá |
| **Chốt deal** | Đăng ngay trong lúc live hoặc trong ngày | Tiêu chí 1, 3, 4 và 5; tiêu chí 2 tính nửa điểm |

Mỗi loại xếp hạng và lọc ngưỡng riêng. Nếu nhóm thấy phức tạp quá thì chỉ giữ loại Giới thiệu.

## Các tiêu chí (mỗi tiêu chí 0–2 điểm)

### 1. Nhận ra món

- **2**: tên món (hoặc tên + mã) được nói trong khoảng 10 giây đầu clip.
- **1**: có nói tên nhưng muộn, hoặc chỉ nói "món này", "mã 34", người xem phải đoán.
- **0**: cả clip không nhắc tên hay mã món.

Máy đo bằng: chữ trong tên thẻ món hoặc mã giỏ xuất hiện ở các câu đầu clip.

### 2. Lý do để mua (công dụng, thử, so sánh)

- **2**: có ít nhất 2 công dụng cụ thể (vd "thấm hút 12 tiếng", "pin 20.000 mAh sạc được 4 lần"), hoặc host thử trên camera và nói kết quả.
- **1**: chỉ 1 công dụng, hoặc khen chung chung ("dùng rất thích", "xịn lắm").
- **0**: chỉ đọc tên, giá, mã; không nói món dùng để làm gì.

Máy đo bằng: số giây câu `BENEFIT`/`DEMO` (PhoBERT), số claims của thẻ món rơi vào clip.

### 3. Trọn ý

- **2**: mở ở câu bắt đầu một ý (thường là câu giới thiệu món), kết ở câu kết ý; không cắt giữa đoạn báo giá hay giữa một công dụng.
- **1**: đầu hoặc cuối hụt một chút (vd mở bằng "rồi, cái này nữa nè").
- **0**: mở hoặc kết giữa chừng một ý; người xem không hiểu đoạn đầu hay đoạn cuối nói gì.

Máy đo bằng: câu đầu clip là câu đầu món hoặc câu `INTRO`; câu ngay sau clip không còn là `PRICE_DEAL` (`cut_price` của công thức).

### 4. Sạch, đúng món

- **2**: cả clip nói về món này.
- **1**: có đến khoảng 10 giây lạc đề: đọc tên người comment, chào người mới vào, tán gẫu, nhắc món khác.
- **0**: lạc đề hơn 10 giây, hoặc nửa clip là món khác.

Máy đo bằng: số giây câu `FILLER`/`QA` không về món; câu thuộc món khác.

### 5. Giá và kêu chốt (chỉ loại Chốt deal)

- **2**: có giá cụ thể kèm ưu đãi hoặc lời kêu chốt (vd "giá gốc 450k, live còn 279k, chốt mã 12").
- **1**: có giá hoặc ưu đãi nhưng mơ hồ ("giá rất tốt", "đang giảm sâu"), hoặc chỉ kêu chốt mà không có giá.
- **0**: không có giá, không kêu chốt.

Máy đo bằng: câu `PRICE_DEAL`/`CTA` trong clip, giá của thẻ món có `price_time` nằm trong clip.

### (Không chấm) Hình ảnh, comment

- **Hình**: món có lên hình, có cầm, có thử không. Người chấm nên xem video, nhưng **máy chưa đo được** (VLM ra ngang ngẫu nhiên, đo 13–15/11), nên không đưa vào điểm. Người chấm ghi chú nếu hình làm clip hỏng (món không lên hình, host quay đi chỗ khác).
- **Comment**: 58% số phút trong live không có comment, highlight chọn theo comment ngang ngẫu nhiên (đo 31/10, 17/11). Không chấm.

## Điểm và ngưỡng

| Loại | Điểm tối đa | Đạt | Tạm | Không |
|---|---|---|---|---|
| Giới thiệu (1 + 2 + 3 + 4) | 8 | ≥ 6, và tiêu chí 1, 2 không có 0 | 4–5 | ≤ 3, hoặc tiêu chí 1 hay 2 bằng 0 |
| Chốt deal (1 + ½·2 + 3 + 4 + 5) | 9 | ≥ 6,5, và tiêu chí 1, 5 không có 0 | 4,5–6 | còn lại |

Người chấm trên trang chấm clip trả lời ba mức: **đăng được / tạm / không**, và tick từng tiêu chí. Như vậy vừa kiểm được ngưỡng ở trên có khớp cảm nhận của người không, vừa biết clip hỏng ở tiêu chí nào.

**"Đạt" trông như thế nào (ví dụ dựng theo kiểu lời host gặp trong dữ liệu, loại Giới thiệu):**

| Clip (lời host, rút gọn) | 1 Nhận ra món | 2 Lý do mua | 3 Trọn ý | 4 Sạch | Tổng | Mức |
|---|---|---|---|---|---|---|
| "Đây là serum B5 nhà Pretty Skin nè… cấp ẩm, phục hồi da sau mụn… mình thoa thử lên tay, thấm nhanh, không bết…" (hết ý thì dừng) | 2 | 2 | 2 | 2 | 8 | **Đạt** |
| "Rồi tới em serum này… dùng thích lắm mọi người… chào bạn Lan mới vào, bạn Hoa hỏi ship không, có ship nha…" | 1 | 1 | 1 | 1 | 4 | Tạm |
| "Mã 12 nha, ai lấy mã 12 thì chốt, còn ít lắm, nhanh tay…" | 1 | 0 | 1 | 2 | 4 | Không (tiêu chí 2 bằng 0; hợp với loại Chốt deal hơn) |

Người chấm **không cần tự cộng điểm hay nhớ ngưỡng**: chỉ trả lời theo cảm giác "clip này shop đăng được không", rồi tick tiêu chí. Ngưỡng điểm ở bảng trên là phỏng đoán ban đầu; chấm tay khoảng 40 clip train xong thì chỉnh ngưỡng cho khớp với chỗ người chấm nói "đăng được".

Ngưỡng của máy (công thức hay LLM) chọn trên train hoặc trên phần chấm tay của train. Không chọn trên test.

## Đo thế nào

| Số đo | Cần gì | Ý nghĩa |
|---|---|---|
| Độ chính xác: % clip máy đưa ra mà người chấm thấy đạt | Trang chấm clip | Shop có phải lọc nhiều clip dở không. Số chính |
| Độ phủ: % món có ít nhất 1 clip đạt trong các clip máy đưa ra; % món mà clip người gán (hoặc `alt`) nằm trong các clip đưa ra (tIoU ≥ 0,5) | Trang chấm clip; nhãn có sẵn | Máy có bỏ sót clip tốt không |
| Số clip mỗi món, % thời lượng món bị đưa ra | Chỉ cần chạy máy | Luôn báo kèm độ phủ: đưa cả món thì độ phủ 100% mà vô dụng |
| Hit@1 (clip điểm cao nhất trùng clip người gán) | Nhãn có sẵn | Thứ hạng có đúng không: clip tốt nhất có đứng đầu không |
| % món "không có clip đạt" đúng | Nhãn `weak_hl` cũ và trang chấm | Ngưỡng có loại đúng các món không đáng đăng không |
| Đồng thuận người–người | Hai người chấm cùng một bộ | Trần của bài toán |

Lưu ý: 70% món train và 58% món test bán dưới 3 phút. Món ngắn thì vài clip đã phủ hết món, độ phủ dễ cao. Báo riêng số cho món từ 3 phút trở lên.

**Ngưỡng của máy.** Máy chưa chấm được thang điểm này trực tiếp, nên cần một ngưỡng trên điểm công thức (hoặc điểm LLM chấm theo thang). Chọn ngưỡng trên phần chấm tay của train sao cho độ chính xác đủ cao (vd ≥ 70% clip đưa ra là đạt), rồi mới chạy test. Trước khi có chấm tay, có thể tạm lấy clip có điểm ≥ một tỉ lệ của clip tốt nhất cùng món.

## Đã chốt (Daniel, 25/11)

1. Giữ cả hai loại clip (Giới thiệu và Chốt deal).
2. Độ dài 30–90 giây cho cả hai loại.
3. Ngưỡng "đạt": giữ bảng trên làm điểm bắt đầu, chỉnh lại sau khi chấm tay clip train (xem ví dụ ở mục Điểm và ngưỡng). Người chấm chỉ cần trả lời "đăng được / tạm / không".
4. Không thêm tiêu chí: trong các video đã xem không thấy host nói bậy hay nhắc đối thủ.
5. Không giới hạn số clip mỗi món. Món không có clip đạt vẫn đưa clip tốt nhất, nhãn "tạm, chưa đạt".

Việc tiếp: trang chấm clip (khoảng 40 clip train để chỉnh ngưỡng, rồi một phần test để báo số), sửa `chon_hl.py` từ top k sang "mọi clip đạt + clip tốt nhất nếu không có", tiêu chí 2 đo bằng nhóm BAN + claims của thẻ (pha giờ là 3 nhóm).

## Lịch sử thay đổi

- v1 (24/11/2026, Claude soạn theo ý Daniel): bản nháp đầu.
- v1, sửa 25/11/2026 (Daniel): bỏ top 3, đưa mọi clip đạt ngưỡng, xếp theo điểm, shop tự chọn; số đo đổi sang độ chính xác / độ phủ / số clip mỗi món; thêm câu hỏi 5.
- v1, sửa 25/11/2026 (Daniel trả lời 5 câu hỏi): giữ 2 loại, 30–90 giây, không thêm tiêu chí, không giới hạn số clip; món không có clip đạt vẫn đưa clip tốt nhất (nhãn "tạm"); thêm ví dụ thế nào là đạt; ngưỡng chỉnh sau khi chấm tay train.
