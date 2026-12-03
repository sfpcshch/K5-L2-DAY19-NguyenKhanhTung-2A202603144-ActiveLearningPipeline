# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (cố định cho cả `baseline`, `round0`, `round1`, `round2`; giữ nguyên cấu hình train 50 epoch, `imgsz=640`, `batch=8`, `freeze=23`, `AdamW`, `lr0=0.001`, `seed=19`).
- **Số ảnh test và số box theo từng lớp (`car`, `truck`, `pedestrian`):**
  - Bộ test cố định gồm **30 ảnh** (từ 3 đoạn ghi `R04`, `R05`, `R06` — mỗi đoạn 10 ảnh), tổng cộng **99 box**: `car`: **77**, `truck`: **11**, `pedestrian`: **11** (trong đó có 4 ảnh không có vật nào đạt ngưỡng chiều cao ≥ 16 px là `d19_035.jpg`, `d19_068.jpg`, `d19_139.jpg`, `d19_267.jpg`, vẫn được duyệt đầy đủ 30/30 ảnh).
  - Tập train tích lũy qua các vòng từ pool: `round0` có 20 ảnh (`car`: 31, `truck`: 5, `pedestrian`: 6; tổng 42 box), `round1` thêm 15 ảnh (`car`: 64, `truck`: 2, `pedestrian`: 5; tổng 71 box), `round2` thêm 15 ảnh (`car`: 39, `truck`: 6, `pedestrian`: 4; tổng 49 box) — tổng cộng 50 ảnh / 162 box ở `round2`.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Sử dụng `python3 tools/al.py init --seed 42` để lấy mẫu phân tầng trải đều trên cả 7 đoạn ghi của tập pool (`R01`: 3, `R02`: 3, `R03`: 3, `R07`: 3, `R08`: 3, `R09`: 3, `R10`: 2 ảnh) đồng thời đảm bảo khoảng cách thời gian giữa hai ảnh cùng đoạn ghi ≥ 3 giây. Cách chọn này giúp tập train ban đầu bao phủ đa dạng bối cảnh ánh sáng, góc đường, nắng gắt/ngược sáng và mật độ phương tiện trước khi bước vào chọn mẫu theo độ bất định.
- **Quy ước tôi tự thêm khi gán nhãn:**
  - **Xe motorhome / RV thân cao** (`d19_272.jpg`): Gán là `truck` theo nhóm xe chuyên dụng thân cao hơn cabin xe con, không gán `car`.
  - **Van chở hàng thân kín có giá nóc và không cửa kính bên** (`d19_024.jpg`, `d19_084.jpg`, `d19_008.jpg`): Phân loại nhất quán là `truck`; các xe pickup thùng thấp tiêu chuẩn (kể cả có giá chữ A/thanh chở đồ như `d19_037.jpg`, `d19_184.jpg`, `d19_220.jpg`, `d19_129.jpg`, `d19_286.jpg`) gán là `car`.
  - **Rơ-moóc che khuất xe kéo hoặc chỉ thấy khung lưới phía sau** (`d19_220.jpg` chỉ gán phần pickup phía trước; `d19_007.jpg`, `d19_047.jpg`, `d19_157.jpg`, `d19_286.jpg` bỏ toàn bộ rơ-moóc vì không thấy đủ phần xe kéo để nhận diện độc lập).
  - **Loá nắng / phản chiếu tròn trên kính lái ở mép phải camera** (`d19_278.jpg`, `d19_101.jpg`, `d19_245.jpg`) và **xe buýt/shuttle** (`d19_084.jpg`, `d19_184.jpg`, `d19_093.jpg`), **người đang đạp xe** (`d19_253.jpg`): Loại bỏ nhất quán theo đúng guideline.

## 2. Kết quả từng phase

Bảng số liệu tổng hợp từ `results/summary.md` (`python3 tools/al.py summary`), toàn bộ đo trên cùng bộ test cố định 30 ảnh (`test_sha256` khớp `labels/test.sha256`):

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.695 | 0.796 | 0.788 | 0.792 | 0.906 | 0.363 | 0.817 |
| round0 | 20 | 0.729 | 0.847 | 0.727 | 0.783 | 0.910 | 0.553 | 0.726 |
| round1 | 35 | 0.791 | 0.851 | 0.808 | 0.829 | 0.951 | 0.577 | 0.844 |
| round2 | 50 | 0.803 | 0.810 | 0.859 | 0.833 | 0.941 | 0.653 | 0.814 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 62 / 2 / 1 / 6 / 4 | `d19_238.jpg` (uncertainty 0,9556), `d19_271.jpg` (0,9531), `d19_097.jpg` (0,9192): mật độ xe đỗ/dừng đèn đỏ chồng lớp, xe bị cột đèn hoặc cây chia đôi (`d19_012.jpg`) và sự xuất hiện của rơ-moóc lưới đen (`d19_286.jpg`) hoặc xe bị che một phần ở rìa khung hình khiến điểm tin cậy rơi quanh 0,5. |
| round2 | 15 / 15 | 40 / 1 / 2 / 6 / 5 | `d19_025.jpg` (0,9152), `d19_119.jpg` (0,8464), `d19_057.jpg` và `d19_061.jpg` (0,5000, 0 box): ở `d19_025.jpg` model xuất ra nhiều box chồng nhau giữa pickup trắng, xe tải thùng phía sau và sedan đen (đoán nhầm `truck` thành `car` và gộp box trùng); ở `d19_101.jpg`/`d19_245.jpg` model phân vân trước đốm lóa nắng trên kính; hai ảnh `d19_057.jpg`/`d19_061.jpg` được chọn theo cơ chế `max_empty=2` cho ảnh có 0 dự đoán. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:**
  - `mAP50` tăng liên tục qua cả 3 bước: `0.695` (`baseline`) → `0.729` (`round0`, +0.034) → `0.791` (`round1`, +0.096) → `0.803` (`round2`, +0.108). `Recall` cải thiện mạnh từ `0.788` (và `0.727` ở `round0`) lên `0.859` ở `round2`, đưa `F1` từ `0.792` lên `0.833`.
  - Theo từng lớp (`baseline` → `round2`): `car` tăng từ `0.906` lên `0.941` (đạt đỉnh `0.951` ở `round1`); `truck` tăng mạnh nhất từ `0.363` lên `0.653` (+0.290); `pedestrian` dao động từ `0.817` → `0.726` (`round0`) → `0.844` (`round1`) → `0.814` (`round2`).
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất (`truck`, +0.290 AP50 từ `0.363` lên `0.653`):** Baseline COCO thường xuyên gán nhầm pickup tiêu chuẩn thành `truck` (`FP = 9` trên 11 GT ở `baseline`, Precision chỉ `0.400`), trong khi định nghĩa của bài lab xếp pickup thùng thấp vào `car` và chỉ xếp xe tải thùng, xe chuyên dụng, van thân kín vào `truck`. Sau khi được học lại nhãn nhất quán ở `round0–round2` (đồng thời loại bỏ các rơ-moóc giả), `FP` của `truck` giảm từ `9` xuống còn `2` (`Precision` tăng từ `0.400` lên `0.750`).
  - **Cải thiện ít nhất / dao động nhẹ (`pedestrian`, `0.817` → `0.814` AP50):** Tập train chỉ có tổng cộng 15 box `pedestrian` (6 ở `round0`, 5 ở `round1`, 4 ở `round2`) và kích thước người nhỏ, mảnh hoặc đứng trong bóng râm. Ở `round0` chỉ có 6 mẫu `pedestrian` nên `AP50` tụt tạm thời xuống `0.726`, sau khi `round1` bổ sung thêm người đi bộ từ các ảnh bất định (`d19_015.jpg`, `d19_121.jpg`, `d19_238.jpg`, `d19_286.jpg`) `AP50` phục hồi lên `0.844`, và ở `round2` ổn định ở `0.814` (Recall `0.636`, tương đương `baseline` nhưng `FP = 2` so với `1`).
- **Lỗi theo ID ảnh (model `round2` trên bộ test):**
  - **Ví dụ bỏ sót (FN):** Trong `d19_042.jpg`, nhãn thật có người đi bộ `pedestrian` tại `[368.9, 133.1, 379.7, 165.0]` (`h = 31.9 px`) nhưng không xuất hiện trong `results/round2/test_predictions.csv` ở ngưỡng `conf >= 0.25`. **Giả thuyết:** Người đi bộ mặc đồ tối màu, dáng mảnh (~11 px chiều rộng) đứng trong vùng bóng râm đậm sát biển báo giao thông đỏ nên đặc trưng cạnh/tương phản yếu với đầu phát hiện đóng băng backbone (`freeze=23`) khi dữ liệu train chỉ có 15 mẫu `pedestrian`. Ngoài ra ở `d19_024.jpg`, van chở hàng thân kín `[38.9, 145.3, 82.0, 172.5]` bị bỏ sót ở lớp `truck` (FN `truck`) do model dự đoán thành `car` (`conf = 0.778`), cho thấy ranh giới thị giác giữa SUV/van chở người và van chở hàng thân kín vẫn còn nhầm lẫn khi số mẫu van kín trong train ít.
  - **Ví dụ nhận nhầm (FP):** Trong `d19_184.jpg`, `results/round2/test_predictions.csv` dự đoán nhầm `truck` với `conf = 0.612` tại `[0.1, 130.2, 25.7, 173.4]` (hiện rõ khung đỏ trên góc trái của `results/round2/preview.jpg`). **Giả thuyết:** Vật thể này là phần đuôi của xe buýt/shuttle trắng bị cắt ở mép trái ảnh (bị loại khỏi nhãn theo guideline), nhưng vì bị cắt mất hàng cửa kính dài đặc trưng và chỉ còn mảng thân trắng cao, model `round2` nhầm thành xe tải thùng kín (`truck`) do tập train chưa có đủ negative sample là xe buýt bị cắt mép. Tương tự, ở `d19_253.jpg` (cũng hiển thị trong `results/round2/preview.jpg`), model dự đoán nhầm `pedestrian` (`conf = 0.659`) lên người đang **đạp** xe đạp ở `[440.3, 123.0, 466.4, 181.3]` vì trọng số gốc COCO `person` kích hoạt mạnh trên thân người và trong 50 ảnh train không có mẫu cyclist âm tính để triệt tiêu phản ứng này.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - Vòng 0 trải đều theo đoạn ghi và thời gian nên chứa nhiều khung hình thoáng, ít vật thể (3 ảnh 0 box, trung bình `2.1 box/ảnh`). Ngược lại, active learning ở `round1` và `round2` tập trung mạnh vào các cảnh giao lộ đông xe chồng lấp, xe bị che một phần, van/pickup/rơ-moóc và bóng râm tương phản cao (nhiều nhất ở `R07`, `R08`, `R03`, trung bình `4.73 box/ảnh` ở `round1` và `3.27 box/ảnh` ở `round2`), giúp mô hình nhận thêm đúng những trường hợp ranh giới dễ sai nhất thay vì lặp lại các đoạn đường vắng.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**
  - Hai lớp thiểu số `truck` (`GT = 11` box) và `pedestrian` (`GT = 11` box) có kích thước mẫu rất nhỏ: chỉ cần thay đổi 1–2 dự đoán TP/FP đã làm `AP50` hoặc `Precision/Recall` biến động ~9–18%, nên khó tách bạch hoàn toàn cải thiện thực sự với nhiễu thống kê trên từng lớp riêng lẻ.
  - Ba đoạn ghi test (`R04`, `R05`, `R06`) đều là điều kiện ban ngày, một phần đặc thù tuyến đường (ví dụ đoạn có nhiều motorhome ở `d19_272.jpg` hay xe kéo rơ-moóc ở `d19_037.jpg`, `d19_220.jpg`), nên kết quả chưa đại diện cho ban đêm, trời mưa hoặc bối cảnh đô thị đông người đi bộ.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - Tôi dừng ở **`round2`** (tổng 50 ảnh train) theo đúng phạm vi chính của bài lab vì đã đạt mức tăng rõ rệt từ baseline (`mAP50` `0.695` → `0.803`, `F1` `0.792` → `0.833`) và xu hướng bão hòa nhẹ ở `car`/`pedestrian` khi chỉ train đầu phát hiện (`freeze=23`).
  - Nếu có thêm hai giờ, tôi sẽ: (1) thực hiện tiếp `round3` trên 15 ảnh model đã gợi ý trong `selections/round3.txt` (giữ nguyên bộ test), đồng thời kiểm tra ảnh chứa xe buýt, rơ-moóc và cyclist để model học rõ negative examples cho các lớp bị loại trừ; (2) mở rộng thử nghiệm trong nhánh thí nghiệm riêng bằng cách rã đông một phần backbone/neck (giảm `freeze` sau khi vượt mốc 65–80 ảnh) và bổ sung kiểm chứng định tính trên các cụm xe van thân kín và người đi bộ trong bóng râm.
