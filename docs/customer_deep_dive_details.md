# Customer Deep Dive: Chi Tiết Phân Tích & Quyết Định Kỹ Thuật (4 Câu Hỏi Chốt)

> Tài liệu kỹ thuật chuyên sâu lưu trữ toàn bộ phân tích chi tiết, số liệu định lượng và lý do ra quyết định Feature Engineering cho 4 câu hỏi chốt trong module Customer Deep Dive.

---

## 1. Q-F: Tính Liên Tục Của Nhóm Khách Hàng Tần Suất Cao (Frequency Continuity)

### Câu hỏi đặt ra:
- Household có $F$ cao mua liên tục qua các tuần, hay chỉ mua dồn trong một giai đoạn ngắn?
- $F$ có đáng tin cậy để làm feature độc lập trong mô hình hay bắt buộc phải đi kèm độ phủ (`weekly_coverage`) và độ dài hoạt động (`span_days`)?

### Phân tích định lượng (Dunnhumby, $N=2,500$ households):
- Ngưỡng $F$ cao (Top 20%): $F \ge 1.52$ ngày mua/tuần ($N = 500$ hộ).
- Phân loại 3 mẫu hình mua sắm:
  1. **`liên tục`**: **460 hộ (92.0%)**
     - Median $F = 1.94$ ngày/tuần.
     - Median `weekly_coverage` = **89.5%** số tuần trong toàn bộ vòng đời.
     - Median `span_days` = 700 ngày (hoạt động bền bỉ suốt 2 năm).
     - Median `max_window_share` = 25.2% (phân bổ đều qua 4 quý).
  2. **`trung gian`**: **37 hộ (7.4%)**
     - Median $F = 1.68$ ngày/tuần.
     - Median `weekly_coverage` = 64.7% số tuần.
     - Median `span_days` = 699 ngày.
  3. **`mua dồn`**: **Chỉ 3 hộ (0.6%)**
     - Hộ có `span_days < 91` ngày hoặc `max_window_share >= 50%` số ngày mua tập trung trong 1 cửa sổ 13 tuần.

### Đánh giá quan hệ với Nhãn Propensity ($H = 7$ ngày):
- Nhóm $F$ cao có xác suất phát sinh giao dịch trong 7 ngày tới cực kỳ cao và ổn định ($>85\%$).
- $F$ phản ánh cam kết dài hạn và nhịp mua sắm hàng tiêu dùng thiết yếu (staples) của hộ gia đình.

### Quyết định Feature Modeling:
- $F$ **đủ điều kiện làm feature độc lập** mà không sợ bị bóp méo bởi hiện tượng mua dồn dập ngắn hạn.
- Để phòng ngừa 8% trường hợp trung gian/mua dồn, feature pipeline sẽ bổ sung:
  1. `weekly_coverage`: Tỷ lệ % số tuần có phát sinh giao dịch kể từ lần mua đầu tiên đến cutoff.
  2. `short_span_flag`: Cờ nhị phân đánh dấu hộ gia đình có `span_days < 28` ngày.

---

## 2. Q-CV: Giải Phẫu Biến Thiên Nhịp Mua (Regularity Diagnostics)

### Câu hỏi đặt ra:
- $CV > 1.0$ là do mua thất thường thật, do có quá ít lần mua, hay do có khoảng nghỉ dài (kỳ nghỉ hè, công tác, du lịch)?
- Thiết kế feature đo lường độ đều đặn như thế nào để không phạt nhầm khách hàng trung thành?

### Phân tích định lượng:
- Toàn bộ dữ liệu có 1,267 hộ (50.7%) có $CV > 1.0$.
- Phân tách theo 3 nguyên nhân:
  1. **`thất thường thật`**: **737 hộ (58.2%)**
     - $CV_{\text{ipt}}$ median = 1.25.
     - Khi loại bỏ gap dài nhất, $CV_{\text{drop\_max}}$ median vẫn ở mức 1.15 ($> 1.0$).
     - Nhịp mua hoàn toàn ngẫu nhiên, không theo lịch trình tuần/tháng cố định.
  2. **`do nghỉ dài (Vacation / Long Break Bias)`**: **451 hộ (35.6%)**
     - **Phát hiện cốt lõi**: Những hộ này vốn mua sắm rất đều đặn, nhưng bị 1-2 khoảng nghỉ dài (gap $> 2 \times \text{median IPT}$) làm độ lệch chuẩn mẫu $\sigma$ tăng vọt, kéo $CV = \sigma / \mu > 1.0$.
     - Khi loại bỏ duy nhất 1 khoảng nghỉ dài nhất, $CV_{\text{drop\_max}}$ của họ giảm mạnh từ **1.16 xuống 0.86** (chuyển hẳn sang nhóm mua đều đặn!).
  3. **`ít lần mua`**: **79 hộ (6.2%)**
     - Số khoảng cách mua $n_{\text{gaps}} < 10$ (median chỉ 4 gaps).
     - Phương sai của $CV$ rất lớn do cỡ mẫu quá nhỏ (noisy estimation).

### Đánh giá quan hệ với Nhãn Propensity ($H = 7$ ngày):
- Nếu chỉ dựa vào $CV$ thông thường, mô hình sẽ đánh giá thấp nhóm `do nghỉ dài` (tưởng rằng họ là khách vãng lai thất thường), dẫn đến dự báo sai tỷ lệ quay lại sau kỳ nghỉ.

### Quyết định Feature Modeling:
- **Tuyệt đối không dùng $CV$ thô đơn độc**.
- Xây dựng bộ feature đo độ đều đặn gồm:
  1. `cv_drop_max`: Hệ số biến thiên sau khi loại bỏ 1 khoảng cách lớn nhất (đo nhịp sinh hoạt thực tế).
  2. `robust_cv`: Hệ số biến thiên theo phân vị $\text{IQR} / \text{median\_ipt}$ (miễn nhiễm với kỳ nghỉ).
  3. `has_long_break`: Cờ nhị phân đánh dấu hộ có kỳ nghỉ dài ($gap > 2 \times IPT$).
  4. Ngưỡng tin cậy: Chỉ tính $CV$ khi số lần mua $n \ge 10$; dưới 10 lần gán giá trị khuyết (missing) và dùng imputation riêng.

---

## 3. Q-M: Phân Rã Phương Sai Doanh Thu Hàng Tuần (Spend Decomposition)

### Câu hỏi đặt ra:
- Khác biệt `spend_per_week` giữa các hộ đến chủ yếu từ $F$, số trip mỗi ngày mua, hay từ `spend_per_trip`?
- Biến `spend_per_week` có thừa thông tin so với $F$ không? Có nên loại bỏ để tránh đa cộng tuyến?

### Cơ sở toán học:
Đẳng thức chi tiêu:
$$\text{spend\_per\_week} = F \times \left(\frac{\text{n\_trips}}{\text{n\_purchase\_days}}\right) \times \text{spend\_per\_trip}$$
Lấy logarit tự nhiên:
$$\ln(\text{spend\_per\_week}) = \ln(F) + \ln(\text{trips\_per\_day}) + \ln(\text{spend\_per\_trip})$$
Khai triển phương sai:
$$\text{Var}(\ln Y) = \text{Cov}(\ln F, \ln Y) + \text{Cov}(\ln \text{tpd}, \ln Y) + \text{Cov}(\ln \text{spt}, \ln Y)$$
Tỷ lệ đóng góp phương sai (Variance Share):
$$\text{Share}_k = \frac{\text{Cov}(\ln X_k, \ln Y)}{\text{Var}(\ln Y)}, \quad \sum \text{Share}_k = 100.0\%$$

### Kết quả thực nghiệm ($N = 2,476$ hộ span $\ge 28$ ngày):
- **Đóng góp của $F$**: **$69.72\%$** (Tương quan Spearman với spend/tuần: $\rho = +0.771$).
- **Đóng góp của `spend_per_trip`**: **$26.80\%$** ($\rho = +0.470$).
- **Đóng góp của `trips_per_day`**: **$3.47\%$** ($\rho = +0.166$).
- Tương quan giữa $F$ và `spend_per_trip`: $\rho = -0.134$ (gần như độc lập/trực giao).

### Quy tắc quyết định (Decision Rule):
- Tỷ lệ đóng góp của $F \ge 60\%$ ($69.72\%$), chứng tỏ biến `spend_per_week` bị chi phối phần lớn bởi tần suất đi chợ.
- Nếu giữ cả `spend_per_week`, $F$ và `spend_per_trip`, mô hình sẽ bị **đa cộng tuyến nghiêm trọng**.
- **Quyết định**: **Loại bỏ `spend_per_week`**. Giữ cặp biến trực giao:
  1. $F$ (`n_purchase_days / weeks`): Đại diện cho nhịp độ ghé thăm.
  2. `spend_per_trip`: Đại diện cho độ sâu giỏ hàng (giá trị mỗi chuyến đi chợ).

---

## 4. Q-IPT: Hành Vi Khách Hàng Có Nhịp Mua Dài (IPT > 14 Ngày)

### Câu hỏi đặt ra:
- Khách hàng có khoảng cách mua trung vị $> 14$ ngày thực chất mua sắm như thế nào?
- Diễn giải nhãn Propensity ($H = 7$ ngày) thế nào để không phạt nhầm khách hàng trung thành có nhịp mua thưa?

### Phân tích định lượng theo 3 Band IPT:
1. **Band $\le 7$ ngày (Trụ cột doanh số)**:
   - **1,573 hộ (62.9%)**, mang lại **82.3% tổng doanh thu**.
   - Median $F = 1.39$ ngày/tuần; weekly coverage = 72.8%.
2. **Band $8–14$ ngày**:
   - **539 hộ (21.6%)**, mang lại **12.8% tổng doanh thu**.
   - Median $F = 0.63$ ngày/tuần; weekly coverage = 46.5%.
3. **Band $> 14$ ngày**:
   - **385 hộ (15.4%)**, chỉ đóng góp **4.9% tổng doanh thu**.
   - Median $F = 0.26$ ngày/tuần; weekly coverage = 22.0%.

### Phân loại 385 hộ trong nhóm $> 14$ ngày:
- **`lịch sử ngắn` (24.4% - 94 hộ)**: Khách hàng chỉ xuất hiện vài lần rồi rời bỏ (churn), số ngày mua $< 10$ ngày hoặc span $< 28$ ngày.
- **`mua bổ sung (Fill-in / Secondary shopper)` (21.6% - 83 hộ)**: Spend/trip $\le \$18.4$ (median $\$13.8$). Họ trung thành với siêu thị khác, chỉ ghé Dunnhumby mua món tiện ích.
- **`mua dự trữ (Pantry Stockers)` (19.7% - 76 hộ)**: Spend/trip $\ge \$40.6$ (median **$\$54.7$**). Nhịp mua thưa nhưng mỗi lần chất đầy xe hàng.
- **`khác` (34.3% - 132 hộ)**: Nhịp mua tản mạn.

### Cách đọc Nhãn Propensity ($H = 7$ ngày):
- Với horizon $H = 7$, nhóm $> 14$ ngày có tỷ lệ nhãn âm (Label = 0) rất cao ($75–85\%$).
- **Lưu ý cốt tử**: Nhãn 0 ở nhóm này **không đồng nghĩa với việc họ rời bỏ siêu thị**, mà phản ánh **nhịp sinh học mua sắm tự nhiên của họ thưa hơn 7 ngày**.

### Quyết định Feature Modeling & Handoff sang Module 02/03:
- Tạo feature `lapse_ratio = recency / median_ipt`: Chuẩn hóa thời gian chưa mua theo nhịp cá nhân của từng hộ.
- Chuyển tiếp sang phân tích giỏ hàng/ngành hàng: Nhóm `mua dự trữ` mua ngành hàng gì (đồ hộp, đồ khô, sữa)? Nhóm `mua bổ sung` có thiên về đồ uống/snack hay không?
