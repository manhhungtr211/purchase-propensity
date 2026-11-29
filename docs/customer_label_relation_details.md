# Customer vs Target (Biến – Label): Chi Tiết Phân Tích & Đặc Tả Kỹ Thuật

> Tài liệu kỹ thuật chuyên sâu lưu trữ toàn bộ phân tích chi tiết, số liệu định lượng, kiểm định phân tầng và lý do ra quyết định Feature Engineering cho phần Customer vs Target (Q4, Q5, Q6).

> **Ghi chú cấu hình Recency Bins**: Hiện đang sử dụng 4 bin Recency (1–7, 8–14, 15–30, 31+) để khớp với các kết quả phân tầng sơ bộ đã chạy; lưới chuẩn 5 bin (1–3, 4–7, 8–14, 15–30, 31+) sẽ được cập nhật đồng bộ ở giai đoạn Feature Store toàn diện.

---

## 0. Bước 0: Xác Thực Quy Tắc Giao Dịch Hợp Lệ (Purchase Rule Impact)

### Vấn đề kỹ thuật:
So sánh tác động giữa quy tắc cũ `(QUANTITY > 0) & (SALES_VALUE >= 0)` và quy tắc chuẩn hóa `SALES_VALUE > 0` trên toàn bộ tập dữ liệu Dunnhumby.

### Kết quả thực nghiệm định lượng:
- **Quy mô dòng giao dịch**:
  - Tổng số dòng thô: 2,595,732 dòng.
  - Số dòng hợp lệ theo quy tắc cũ: 2,581,266 dòng (99.44%).
  - Số dòng hợp lệ theo quy tắc mới: 2,576,882 dòng (99.27%).
  - Dòng hàng quà tặng/khuyến mãi 0 đồng (`QUANTITY > 0 & SALES_VALUE == 0`): **4,451 dòng**.
  - Dòng điều chỉnh phí/giá không tăng số lượng (`QUANTITY <= 0 & SALES_VALUE > 0`): **67 dòng**.
- **Quy mô giỏ hàng (Baskets)**:
  - Tổng số giỏ hàng thô: 276,484 giỏ.
  - Số giỏ hàng theo quy tắc cũ: 275,889 giỏ.
  - Số giỏ hàng theo quy tắc mới: 275,542 giỏ.
  - Giỏ hàng rác (chỉ gồm hàng 0 đồng, không tạo doanh thu): **350 giỏ**.
- **Tính ổn định của Nhãn trên lưới 81 cutoffs ($DAY \in [140, 700]$, bước nhảy 7 ngày)**:
  - Tổng số quan sát hộ $\times$ cutoff: **202,237 quan sát**.
  - Tổng số nhãn bị lật trạng thái: **12 nhãn (tỷ lệ 0.0059% - dưới 6 phần triệu)**.
  - Số lượt lật từ $1 \rightarrow 0$: 11 lượt (do hộ chỉ nhận quà 0đ trong tuần $H=7$).
  - Số lượt lật từ $0 \rightarrow 1$: 1 lượt.

### Kết luận Outlier / Data Quality:
Việc chuyển sang `SALES_VALUE > 0` làm sạch triệt để các giao dịch khuyến mãi ảo, loại bỏ 350 giỏ hàng rác nhưng bảo toàn **99.994%** tính ổn định của nhãn mục tiêu, loại bỏ hoàn toàn rủi ro xáo trộn mô hình.

---

## 1. Q1: Lưới Cơ Sở Recency × Frequency (Baseline R × F)

### Câu hỏi đặt ra:
- Chỉ riêng hai chiều mua gần đây ($Recency$) và cường độ mua sắm trung bình ($F_c$) đã giải thích xác suất quay lại trong 7 ngày tới đến đâu?
- Tại sao ma trận $R \times F$ trở thành mốc kỳ vọng chuẩn (Expected Baseline) bắt buộc cho toàn bộ các phân tích feature sâu hơn?

### Cấu trúc và số liệu định lượng ma trận $R \times F$ (Cells):
- **Quy mô panel**: 202,237 lượt (hộ × cutoff) trên 81 cutoffs ($DAY \in [140, 700]$).
- **Tỷ lệ quay lại chung toàn panel**: **53.11%** (107,402 nhãn dương / 202,237 quan sát).
- **Phân tầng 4 bin Recency $\times$ 5 khoảng số $F$ + Nhóm lịch sử ngắn**:

| Tầng Recency | Tần suất $F$ (lần/tuần) | Số dòng ($n$) | Số hộ ($n_{hh}$) | Nhãn dương ($n_{pos}$) | Tỷ lệ quay lại (%) | Tỷ trọng panel (%) | Đáng tin (≥50 hộ) | Nguồn kỳ vọng |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1–7d | ≤ 0.30 | 5,502 | 997 | 1,687 | **30.66%** | 2.72% | Có | cell |
| 1–7d | 0.30–0.57 | 13,859 | 1,440 | 5,984 | **43.18%** | 6.85% | Có | cell |
| 1–7d | 0.57–0.96 | 23,733 | 1,515 | 14,363 | **60.52%** | 11.74% | Có | cell |
| 1–7d | 0.96–1.52 | 31,525 | 1,351 | 24,111 | **76.48%** | 15.59% | Có | cell |
| 1–7d | > 1.52 | 35,969 | 896 | 32,979 | **91.69%** | 17.79% | Có | cell |
| 1–7d | Lịch sử ngắn (<28d) | 97 | 81 | 60 | **61.86%** | 0.05% | Có | cell |
| 8–14d | ≤ 0.30 | 4,943 | 988 | 1,356 | **27.43%** | 2.44% | Có | cell |
| 8–14d | 0.30–0.57 | 8,967 | 1,332 | 3,508 | **39.12%** | 4.43% | Có | cell |
| 8–14d | 0.57–0.96 | 10,317 | 1,291 | 5,835 | **56.56%** | 5.10% | Có | cell |
| 8–14d | 0.96–1.52 | 6,559 | 949 | 4,499 | **68.59%** | 3.24% | Có | cell |
| 8–14d | > 1.52 | 3,518 | 487 | 2,601 | **73.93%** | 1.74% | Có | cell |
| 8–14d | Lịch sử ngắn (<28d) | 43 | 39 | 25 | **58.14%** | 0.02% | Không (<50 hộ) | r_margin (51.35%) |
| 15–30d | ≤ 0.30 | 6,038 | 1,061 | 1,330 | **22.03%** | 2.99% | Có | cell |
| 15–30d | 0.30–0.57 | 7,163 | 1,209 | 2,398 | **33.48%** | 3.54% | Có | cell |
| 15–30d | 0.57–0.96 | 4,533 | 913 | 2,064 | **45.53%** | 2.24% | Có | cell |
| 15–30d | 0.96–1.52 | 1,777 | 450 | 925 | **52.05%** | 0.88% | Có | cell |
| 15–30d | > 1.52 | 705 | 179 | 335 | **47.48%** | 0.35% | Có | cell |
| 15–30d | Lịch sử ngắn (<28d) | 35 | 32 | 8 | **22.86%** | 0.02% | Không (<50 hộ) | r_margin (35.26%) |
| 31+d | ≤ 0.30 | 23,920 | 1,466 | 2,497 | **10.44%** | 11.83% | Có | cell |
| 31+d | 0.30–0.57 | 10,411 | 903 | 2,065 | **19.83%** | 5.15% | Có | cell |
| 31+d | 0.57–0.96 | 1,818 | 324 | 396 | **21.81%** | 0.90% | Có | cell |
| 31+d | 0.96–1.52 | 559 | 129 | 120 | **21.54%** | 0.28% | Có | cell |
| 31+d | > 1.52 | 190 | 45 | 24 | **12.63%** | 0.09% | Không (<50 hộ) | r_margin (13.79%) |
| 31+d | Lịch sử ngắn (<28d) | 56 | 48 | 0 | **0.00%** | 0.03% | Không (<50 hộ) | r_margin (13.79%) |

### Đánh giá 5 bước:
1. **Mô tả**: Tỷ lệ quay lại phân cực cực đại từ **10.44%** (ở ô Recency 31+, $F \le 0.30$) lên tới **91.69%** (ở ô Recency 1–7, $F > 1.52$). Biên độ trải rộng lên đến **81.25 điểm %**.
2. **Vì sao**: $R$ phản ánh khoảng thời gian trôi qua kể từ lần tương tác gần nhất; $F_c$ phản ánh tần suất nhu cầu tích lũy. Sự giao thoa của hai yếu tố này tạo nên năng lực giải thích gần như áp đảo về hành vi quay lại trong ngắn hạn (7 ngày).
3. **Liên quan label**: Hai ô cực biên (R 1–7d, F > 1.52) và (R 31+d, F ≤ 0.30) chiếm tới 29.6% toàn bộ panel và phân tách nhãn gần như hoàn hảo (91.7% dương vs 10.4% dương).
4. **Insight**: **Lưới $R \times F$ là cấu trúc xác suất tiên nghiệm mạnh nhất**. Bất kỳ đặc trưng nào khác muốn được công nhận là có giá trị thực sự (Insight) thì hiệu ứng của nó phải vượt lên trên hoặc độc lập với kỳ vọng đã được tính sẵn bởi $R \times F$.
5. **Hành động**: Lưu trữ ma trận $R \times F$ làm bảng kỳ vọng dùng chung (`expected_rf`). Bắt buộc mọi câu hỏi tiếp theo (Q5 Spend, Q6 Band IPT, Q7 Danh mục, Q8 Khuyến mãi) phải đo lường bằng hàm `excess_over_rf`.

---

## 2. Q4: Tần Suất ($F$) vs Return Rate & Phân Tầng Recency (Kiểm Định F Trá Hình)

### Câu hỏi đặt ra:
- Tần suất mua sắm $F$ có năng lực dự báo độc lập hay chỉ là biến phản ánh lại độ tươi mới (Recency trá hình)?
- Nếu trong từng tầng Recency, tỷ lệ quay lại phẳng (chênh lệch $< 1$ điểm %), $F$ sẽ bị coi là dư thừa thông tin.

### Phân tích định lượng đơn biến ($F$ Bins):
- Lưới 5 khoảng số thực tế của $F$ (lần mua/tuần) trên hộ có tenure $\ge 28$ ngày:
  1. `≤ 0.30 lần/tuần`: $n = 40,403$, Tỷ lệ quay lại = **16.97%**
  2. `0.30–0.57 lần/tuần`: $n = 40,400$, Tỷ lệ quay lại = **34.96%**
  3. `0.57–0.96 lần/tuần`: $n = 40,401$, Tỷ lệ quay lại = **54.10%**
  4. `0.96–1.52 lần/tuần`: $n = 40,420$, Tỷ lệ quay lại = **71.60%**
  5. `> 1.52 lần/tuần`: $n = 40,382$, Tỷ lệ quay lại = **87.97%**
  6. `Lịch sử ngắn (<28d)`: $n = 231$, Tỷ lệ quay lại = **49.35%**
- **Biên độ đơn biến**: Trải rộng từ 16.97% đến 87.97% (**chênh lệch 71.00 điểm %**).

### Kiểm định phân tầng $F \times \text{Recency}$ (Rate within Strata):
| Tần suất $F$ (lần/tuần) | Recency 1–7d | Recency 8–14d | Recency 15–30d | Recency 31+d |
| :--- | :---: | :---: | :---: | :---: |
| `≤ 0.30` | 30.66% | 27.43% | 22.03% | 10.44% |
| `0.30–0.57` | 43.18% | 39.12% | 33.48% | 19.83% |
| `0.57–0.96` | 60.52% | 56.56% | 45.53% | 21.81% |
| `0.96–1.52` | 76.48% | 68.59% | 52.05% | 21.54% |
| `> 1.52` | **91.69%** | **73.93%** | **47.48%** | 12.48% |
| `Lịch sử ngắn (<28d)` | 61.86% | 58.14% | 22.86% | N/A |

### Đánh giá 5 bước:
1. **Mô tả**: Tỷ lệ quay lại tăng đơn điệu và rất dốc theo cả hai chiều: theo $F$ và theo Recency.
2. **Vì sao**: $F$ phản ánh mật độ tiêu dùng thói quen (habitual grocery shopping); Recency phản ánh độ trễ của chuyến đi gần nhất.
3. **Liên quan label**: Trong cùng tầng `recency 1–7d`, sự khác biệt giữa nhóm $F$ thấp nhất và cao nhất lên tới **+61.03 điểm %** (từ 30.7% lên 91.7%). Trong tầng `recency 8–14d`, độ chênh lệch là **+46.50 điểm %**.
4. **Insight**: **Bác bỏ hoàn toàn giả thuyết $F$ là recency trá hình**. $F$ chứa đựng lượng thông tin dự báo bổ sung khổng lồ không thể thay thế bởi Recency.
5. **Hành động**: Bắt buộc đưa `F_c` và `F_bin` làm feature cốt lõi bậc 1 trong mọi pipeline mô hình hóa.

---

## 3. Q5: Giá Trị Đơn Hàng (Spend/trip) Trong Cùng Tầng $F$

### Câu hỏi đặt ra:
- Mua nhiều tiền mỗi chuyến có đồng nghĩa với việc sẽ quay lại siêu thị sớm trong 7 ngày tới?
- Trong cùng một mức tần suất $F$, biến `spend_per_trip` đóng góp thêm bao nhiêu năng lực phân tách?

### Phân tích định lượng so với Baseline chung & Baseline $R \times F$:
- Baseline toàn tập: **53.11%**
- So sánh tỷ lệ quan sát thực tế và kỳ vọng theo $R \times F$:

| Phân vị Spend/trip | Số quan sát ($n$) | Tỷ lệ thực tế | Kỳ vọng ($R \times F$) | Chênh lệch chung | Chênh lệch ($R \times F$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Q1 (≤ $15.26)` | 40,448 | 46.52% | 48.61% | -6.59% | **-2.08%** |
| `Q2 ($15.26–$22.85)` | 40,450 | 54.87% | 55.60% | +1.75% | **-0.74%** |
| `Q3 ($22.85–$30.86)` | 40,447 | 54.64% | 54.65% | +1.53% | **-0.01%** |
| `Q4 ($30.86–$44.28)` | 40,446 | 56.57% | 55.82% | +3.46% | **+0.75%** |
| `Q5 (> $44.28)` | 40,446 | 52.96% | 50.88% | -0.15% | **+2.07%** |

> **Phát hiện cốt lõi từ Excess $R \times F$**: Khi chỉ nhìn độ chênh lệch chung, Spend/trip có vẻ biến thiên tới 10.05 pp (-6.59% đến +3.46%). Tuy nhiên, sau khi kiểm soát theo ma trận $R \times F$, độ chênh lệch thuần túy của Spend/trip chỉ còn dao động trong khoảng **-2.08% đến +2.07%** (biên độ chỉ 4.15 pp). Điều này chứng minh Spend/trip là **Secondary Feature** bổ trợ, không mang năng lực phân tách độc lập lớn ngoài $R \times F$.

### Ma trận phân tầng Spend/trip $\times F$:
- Trong nhóm $F \le 0.30$: Spend tăng từ Q1 $\rightarrow$ Q5 chỉ làm tỷ lệ quay lại nhích từ 14.65% lên 17.61% (biên độ **+2.96 điểm %**).
- Trong nhóm $F \in [0.57, 0.96]$: Spend tăng từ Q1 $\rightarrow$ Q5 làm tỷ lệ quay lại nhích từ 49.3% lên 58.7% (biên độ **+9.4 điểm %**).
- Trong nhóm $F > 1.52$: Spend tăng từ Q1 $\rightarrow$ Q5 chỉ làm tỷ lệ quay lại nhích từ 85.27% lên 91.58% (biên độ **+6.31 điểm %**).

### Đánh giá 5 bước:
1. **Mô tả**: Tỷ lệ quay lại theo Spend/trip có dạng phi tuyến hình chữ U ngược, đạt đỉnh ở Q4 và suy giảm ở Q5.
2. **Vì sao**: **Hiệu ứng dự trữ giỏ hàng (pantry-loading)**: Khi mua một giỏ hàng rất lớn ($> \$44$), hộ gia đình đã tích trữ đủ thực phẩm và đồ dùng thiết yếu, khiến khoảng cách đến lần mua tiếp theo bị giãn dài.
3. **Liên quan label**: Trong cùng tầng $F$, spend/trip chỉ giải thích được biến thiên 3–9 điểm %, quá nhỏ bé so với biên độ 60+ điểm % của $F$.
4. **Insight**: Spend/trip đại diện cho sứ mệnh giỏ hàng (giỏ mua bổ sung lặt vặt vs giỏ mua trữ hàng tuần), không phải thước đo cam kết trung thành.
5. **Hành động**: Định vị `spend_per_trip` là **Secondary Feature**; tận dụng tốt nhất trong các mô hình cây phi tuyến tính hoặc làm biến tương tác với $F$.

---

## 4. Q6: Nhóm Nhịp Mua Tự Nhiên (Band IPT) vs Target

### Câu hỏi đặt ra:
- Nhóm nhịp mua tự nhiên $\le 7$ ngày, $8–14$ ngày, $> 14$ ngày phân tách tỷ lệ quay lại như thế nào?
- Việc hộ gia đình có $IPT > 14$ ngày nhận nhãn 0 có phải là tín hiệu rời bỏ (churn)?

### Phân tích định lượng so với Baseline chung & Baseline $R \times F$:
| Nhóm Nhịp Mua (IPT Band) | Số lượng ($n$) | Tỷ lệ trong Panel | Tỷ lệ thực tế | Kỳ vọng ($R \times F$) | Chênh lệch chung | Chênh lệch ($R \times F$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`≤ 7 ngày`** | **122,376** | **60.51%** | **68.62%** | **68.05%** | **+15.51%** | **+0.57%** |
| **`8–14 ngày`** | **42,654** | **21.09%** | **38.25%** | **38.23%** | **-14.86%** | **+0.02%** |
| **`> 14 ngày`** | **33,877** | **16.75%** | **20.37%** | **22.04%** | **-32.74%** | **-1.67%** |
| **`null (< 2 lần mua)`**| **3,330** | **1.65%** | **6.70%** | **11.01%** | **-46.42%** | **-4.31%** |

> **Phát hiện cốt lõi từ Excess $R \times F$**: Tỷ lệ quay lại 68.62% của nhóm $\le 7$ ngày gần như hoàn toàn trùng khớp với tỷ lệ kỳ vọng 68.05% từ phân tầng $R \times F$ (chênh lệch chỉ +0.57 pp). Điều này chứng minh $R \times F$ đã hấp thụ hầu như toàn bộ nhịp độ tự nhiên của nhóm này. Riêng nhóm `null` có độ chênh lệch âm sâu (-4.31 pp so với $R \times F$) do khách hàng mới mua 1 lần thiếu đà quay lại so với khách hàng mua thưa thông thường.

### Đánh giá 5 bước:
1. **Mô tả**: Nhóm $\le 7$ ngày có tỷ lệ quay lại cao vượt trội (68.62%), trong khi nhóm $> 14$ ngày rơi xuống 20.37% và nhóm null chỉ đạt 6.70%.
2. **Vì sao**: Cửa sổ nhãn $H = 7$ ngày trùng khớp với chu kỳ mua sắm của nhóm $\le 7$ ngày. Đối với nhóm $> 14$ ngày, nhịp sinh học tự nhiên của họ vốn là 2–4 tuần mới đi siêu thị một lần.
3. **Liên quan label**: Nhóm $\le 7$ ngày cung cấp tới **78.1%** tổng số nhãn dương ($Target = 1$) của toàn hệ thống.
4. **Insight**: Nhãn 0 ở nhóm $> 14$ ngày không phải là dấu hiệu rời bỏ hay mất khách; đó chỉ là do nhịp mua tự nhiên chưa tới kỳ phát sinh giao dịch.
5. **Hành động**: Bắt buộc tạo feature phân nhóm `ipt_band_c` và feature tỷ số trễ tương đối `lapse_ratio = recency_days / median_ipt`. Đối với kinh doanh, không áp dụng các chương trình kích cầu chu kỳ tuần cho nhóm $> 14$ ngày.

---

## 5. Bảng Đặc Tả Toàn Diện Feature Khách Hàng (Customer Feature Specification)

| Tên Feature | Định nghĩa / Công thức kỹ thuật | Kỷ luật As-of Cutoff | Xử lý Missing / Outlier | Phân loại & Vai trò trong Model |
| :--- | :--- | :--- | :--- | :--- |
| `recency_days` | $c - \max(DAY < c)$ | Chỉ tính trên $DAY < c$ | Luôn có giá trị vì hộ đủ điều kiện phải có $DAY < c$ | **Model Feature (Core)**: Đo độ tươi mới tuyệt đối |
| `recency_bin` | Bins: $[1–7], [8–14], [15–30], [31+]$ | Chỉ tính trên $DAY < c$ | Nhóm $31+$ gom toàn bộ đuôi dài | **Segmenter / Baseline Grid**: Trục phân tầng chuẩn |
| `tenure_days` | $c - \min(DAY)$ | $c - \text{first\_purchase\_day}$ | Luôn $\ge 1$ ngày | **Control Variable**: Tuổi thọ tài khoản để chuẩn hóa |
| `F_c` | $\frac{N_{\text{purchase\_days}}}{(\text{tenure} / 7.0)}$ | Chỉ tính trên $DAY < c$ | Khi tenure $< 28$ ngày, gán cờ `is_short_history` | **Model Feature (Core 1)**: Đo nhịp độ mua hàng tuần |
| `F_bin` | 5 khoảng số: $\le 0.30$, $0.30–0.57$, $0.57–0.96$, $0.96–1.52$, $> 1.52$ + `Lịch sử ngắn (<28d)` | Chỉ tính trên $DAY < c$ | Tách riêng nhóm tenure $< 28$d | **Model Feature / Interaction**: Trục phân tầng $R \times F$ |
| `spend_per_trip` | $\frac{\sum \text{SALES\_VALUE}}{N_{\text{trips}}}$ | Chỉ tính trên $DAY < c$ | $N_{\text{trips}} \ge 1$ do đã lọc $DAY < c$ | **Secondary Feature**: Bổ trợ phi tuyến tính / tương tác |
| `spend_bin` | 5 phân vị giỏ hàng: Q1 $\rightarrow$ Q5 | Chỉ tính trên $DAY < c$ | Phân vị làm tròn ngưỡng tiền tự nhiên | **Assortment / Mission Feature**: Nhận diện giỏ hàng lớn |
| `median_ipt` | $\text{median}(\text{diff}(DAY_{\text{distinct}}))$ | Chỉ tính trên $DAY < c$ | Gán NaN nếu $N_{\text{purchase\_days}} < 2$ | **Cadence Feature**: Nhịp sinh học chu kỳ tự nhiên |
| `ipt_band_c` | Phân nhóm: $\le 7$, $8–14$, $> 14$, `null` | Chỉ tính trên $DAY < c$ | Nhóm `null` thể hiện hộ mới / mua 1 lần | **Model Feature (Cadence Alignment)**: Trục xác suất tiên nghiệm |
| `lapse_ratio_c` | $\frac{\text{recency}}{\text{median\_ipt}}$ | Chỉ tính trên $DAY < c$ | Gán null nếu `median_ipt` null | **Model Feature (Advanced)**: Đo độ trễ tương đối theo nhịp riêng |
