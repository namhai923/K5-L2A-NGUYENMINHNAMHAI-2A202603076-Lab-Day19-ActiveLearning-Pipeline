# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO), giữ nguyên cho mọi vòng. Cả bốn lần train/đánh giá chạy trên CPU laptop (i7-8650U), cùng cấu hình 50 epoch, ảnh 640, `freeze=23`.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh test từ R04, R05, R06. 84 box `car`, 7 box `truck`, 10 box `pedestrian`.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Giữ gợi ý của `al.py init`: lấy lần lượt từ từng đoạn ghi nên có 2–3 ảnh cho cả 7 đoạn của pool (R01–R03, R07–R10), ảnh cùng đoạn cách nhau ít nhất 3 giây. Tôi muốn tập train đầu có đủ bối cảnh (đường phố, bóng cây, ngược sáng) thay vì dồn vào bốn đoạn lớn có 60 ảnh. Sau khi gán, vòng 0 có 32 `car`, 8 `truck`, 4 `pedestrian`, nên `pedestrian` ít ngay từ đầu.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) `d19_012`: xe bị cắt ở mép trái có hai box chồng nhau (`car` và `truck`), tôi giữ `car` vì nhìn được là xe con. `d19_191`: xe tải chở khung/giá phía sau, nhìn từ đuôi vẫn thấy thân xe nên gán một box `truck`, cạnh trên kéo xuống đỉnh khung chứ không ôm lên tới đèn giao thông; bỏ box `car` trùng.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.700 | 0.816 | 0.792 | 0.804 | 0.872 | 0.465 | 0.763 |
| round0 | 20 | 0.670 | 0.832 | 0.782 | 0.806 | 0.905 | 0.512 | 0.594 |
| round1 | 35 | 0.690 | 0.814 | 0.822 | 0.818 | 0.898 | 0.493 | 0.680 |
| round2 | 50 | 0.698 | 0.773 | 0.842 | 0.806 | 0.901 | 0.500 | 0.694 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 75 / 0 / 0 / 1 / 1 | `d19_075` (độ bất định 0,93): model gợi ý lẫn 2 `car` và 3 `truck`, ranh giới car/truck chưa rõ. `d19_012`: model đặt cả `car` lẫn `truck` lên cùng một xe ở mép ảnh. |
| round2 | 15 / 15 | 45 / 1 / 0 / 0 / 2 | `d19_191` (0,77): xe tải có khung lưới phía sau, model ra ba box `car`/`truck` chồng nhau trên cùng một xe. `d19_172` (0,76): 5 `car` và 1 `pedestrian`, độ tin cậy nằm quanh 0,5. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Sau round2, mAP50 0,698 so với baseline 0,700, coi như ngang nhau. `car` tăng 0,872 → 0,901 và `truck` 0,465 → 0,500, nhưng `pedestrian` giảm 0,763 → 0,694. Recall tăng 0,792 → 0,842, precision giảm 0,816 → 0,773: model bắt được nhiều vật hơn nhưng cũng báo nhầm nhiều hơn. Round0 tụt xuống 0,670 rồi mỗi vòng sau hồi lại một ít.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? `truck` tăng nhiều nhất (+0,035) nhưng vẫn thấp nhất (0,500), vì car/truck dễ lẫn (van, pickup, xe có khung) và test chỉ có 7 box. `pedestrian` kém đi vì tập train rất ít người (4 box ở vòng 0); train lại head trên dữ liệu gần như chỉ có xe làm model quên một phần những gì COCO đã biết về người.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) Bỏ sót: `d19_042` mất cả `car` (cao 19 px), `truck` (21 px) và `pedestrian` (28 px), không có dự đoán nào gần đó. Giả thuyết: vật nhỏ, sát ngưỡng 16 px, và tập train có ít vật nhỏ như vậy. Nhận nhầm: `d19_037` có một `car` cao 93 px bị đoán là `truck` với độ tin cậy 0,90 (IoU 0,90, chỉ sai lớp). Giả thuyết: xe dạng van/SUV lớn, đúng vùng ranh giới car/truck mà model phân vân suốt các vòng.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 tôi chọn theo thời gian và đoạn ghi, không nhìn nội dung. Model chọn ảnh đông xe (6–11 box có độ tin cậy ≥ 0,05) và có nhiều box quanh 0,5, phần lớn là xe đỗ chồng nhau và ca car/truck mơ hồ. Ảnh model chọn ít phải sửa: chỉ 2 thay đổi ở round1 và 3 ở round2, nhưng đó lại đúng là những ca khó.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Test chỉ có 7 `truck` và 10 `pedestrian`, đúng/sai 1–2 box là AP50 lớp đó đổi vài điểm, nên chênh 0,002 mAP50 giữa round2 và baseline không có ý nghĩa. Ba đoạn test (R04–R06) không có trong pool nên kết quả đo cả độ lệch miền, và tôi chỉ chạy một seed.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Dừng ở round2 vì đã đủ hai vòng bắt buộc và mAP50 chỉ còn tăng 0,008 mỗi vòng. Có thêm hai giờ tôi sẽ làm round3 (model đã chọn sẵn 15 ảnh), thêm ảnh có người đi bộ để kéo `pedestrian` lên, thử `freeze` thấp hơn trên một tập validation riêng (không dùng test), và chạy lại vài seed để xem chênh lệch có thật không.
