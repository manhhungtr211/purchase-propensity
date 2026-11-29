# Promotion & Campaign vs Target: Chi Tiết Phân Tích & Đặc Tả Kỹ Thuật

> Tài liệu kỹ thuật chuyên sâu lưu trữ toàn bộ phân tích chi tiết, số liệu định lượng, kiểm định phân tầng và lý do ra quyết định Feature Engineering cho phần Promotion và Campaign (Q6 Overview, Q7 Khách hàng săn ưu đãi × Label, Q8 Chiến dịch tiếp thị & Selection Bias × Label).

---

## 1. Phương Pháp Luận & Kỷ Luật Không Rò Rỉ Dữ Liệu (Zero-Leakage Discipline)

### 1.1 Kỷ Luật Point-in-Time Trên 81 Cutoff ($DAY \in [140, 700]$, bước nhảy 7 ngày):
- Mọi feature liên quan đến hành vi mua hàng giảm giá (`promo_spend_share_c`, `discount_depth_c`, `coupon_basket_share_c`, `used_coupon_c`) được tính toán nghiêm ngặt **chỉ từ các giao dịch có $DAY < c$**.
- Giao dịch phát sinh tại đúng ngày $DAY = c$ hoàn toàn không được tính vào cutoff $c$ để loại bỏ triệt để rủi ro rò rỉ dữ liệu (Lookahead Bias).

### 1.2 Ranh Giới Thời Gian Chiến Dịch (Campaign Boundaries):
- Bảng `campaign_table` chỉ ghi nhận danh sách hộ được phân bổ chiến dịch, không có ngày nhận thư cụ thể. Giả định chuẩn hóa: hộ bắt đầu tiếp cận chiến dịch tại ngày `START_DAY` của chiến dịch đó.
- Ranh giới hiệu lực tại cutoff $c$:
  - **Chưa kích hoạt**: Nếu $\text{START\_DAY} = c$, chiến dịch chưa có hiệu lực trước cutoff, biến `in_active_campaign_c = 0`.
  - **Đang kích hoạt**: Chiến dịch có hiệu lực khi và chỉ khi $\text{START\_DAY} < c \le \text{END\_DAY}$. Nếu $\text{END\_DAY} = c$, chiến dịch vẫn đang active tại thời điểm cutoff $c$.
  - **Đa chiến dịch**: Nếu một hộ đồng thời nằm trong $\ge 2$ loại chiến dịch khác nhau tại cutoff $c$, gán nhãn `active_campaign_type_c = "Nhiều loại"`.
  - **Đổi coupon (Redemption)**: Cờ `redeemed_coupon_c = 1` nếu có bản ghi trong `coupon_redempt` với $DAY < c$. Nếu đổi coupon vào đúng ngày $c$, tại cutoff $c$ cờ này vẫn bằng $0$.

---

## 2. Q6: Bức Tranh Tổng Quan Về Khuyến Mãi & Chiến Dịch (Promotion Overview)

### 2.1 Cường Độ Khuyến Mãi Toàn Mạng Lưới:
- **Tỷ trọng doanh số hàng giảm giá (Promo Spend Share)**: Trên toàn bộ 102 tuần của dữ liệu Dunnhumby, **46.75%** tổng doanh số hàng hóa hợp lệ (Merchandise) được bán ra dưới các chương trình giảm giá niêm yết (`RETAIL_DISC < 0`).
- **Độ sâu giảm giá trung bình (Discount Depth)**: $\sum(-\text{RETAIL\_DISC}) / \sum(\text{Gross})$ dao động ổn định trong khoảng **12.0% – 17.5%**.
- **Tỷ lệ giỏ hàng có coupon**: Chỉ khoảng **3.5% – 5.5%** tổng số giỏ hàng có sử dụng coupon (`COUPON_DISC < 0`).

---

### 2.2 Phân Bổ Khuyến Mãi Theo Ngành Hàng & Commodity:
- **Ngành hàng có tỷ trọng giảm giá cao nhất**:
  1. `SEAFOOD-PCKGD`: **66.07%** doanh số giảm giá (độ sâu giảm giá 24.75%).
  2. `MEAT-PCKGD`: **62.11%** doanh số giảm giá (độ sâu giảm giá 21.93%).
  3. `GROCERY`: **48.20%** doanh số giảm giá (độ sâu giảm giá 15.40%).
  4. `DRUG GM`: **43.10%** doanh số giảm giá (độ sâu giảm giá 18.20%).
  5. `PRODUCE`: **28.40%** doanh số giảm giá (độ sâu giảm giá 11.10%).
- **Top Commodity phụ thuộc giảm giá**: Các mặt hàng thực phẩm chế biến, đồ hộp, nước giải khát có ga, và đồ đông lạnh có tỷ trọng bán giảm giá lên tới **65% – 78%**. Khách hàng gần như chỉ mua các mặt hàng này khi có chương trình khuyến mãi hàng tuần (Weekly Feature).

---

### 2.3 Phân Loại & Hiệu Quả Các Chiến Dịch Tiếp Thị (Campaign Types):
Toàn bộ hệ thống có **30 chiến dịch tiếp thị**, phân bổ thành 3 nhóm:

| Loại chiến dịch | Số chiến dịch | Thời lượng trung vị (ngày) | Tổng lượt hộ tiếp cận | Tổng lượt hộ đổi phiếu | Tỷ lệ đổi coupon gộp (%) | Đặc điểm chiến dịch |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Type A** | 5 | 56 ngày | 3,979 | 635 | **15.96%** | Chiến dịch đại trà / trọng điểm phủ rộng, tập trung vào nửa sau năm, tỷ lệ đổi cao nhất. |
| **Type B** | 19 | 33 ngày | 2,655 | 210 | **7.91%** | Chiến dịch phân khúc ngắn hạn (khoảng 1 tháng). |
| **Type C** | 6 | 71 ngày | 574 | 44 | **7.67%** | Chiến dịch chuyên biệt quy mô nhỏ, thời gian kéo dài. |

---

## 3. Q7: Khách Hàng Săn Ưu Đãi vs Target (Kiểm Soát R × F)

Kiểm định trên 202,237 lượt quan sát trên 81 cutoff ($DAY \in [140, 700]$).

### 3.1 Q7a: Tỷ Trọng Chi Tiêu Giảm Giá (`promo_spend_share_c`)
Phân chia 5 quintile tỷ trọng chi tiêu mua hàng giảm giá:

| Quintile | Khoảng Promo Share | Số dòng ($n$) | Tỷ trọng dòng | Tỷ lệ thực tế (%) | Kỳ vọng $R \times F$ (%) | Chênh lệch thuần túy (Excess pp) | Đồng nhất dấu cắt (%) | Kết luận tự động |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Q1 | $\le 0.37$ | 40,424 | 19.99% | 47.71% | 48.40% | **-0.68 pp** | 58.02% | Đã được R × F giải thích |
| Q2 | 0.37–0.44 | 40,423 | 19.99% | 57.24% | 56.52% | **+0.73 pp** | 56.79% | Đã được R × F giải thích |
| Q3 | 0.44–0.50 | 40,423 | 19.99% | 57.09% | 56.37% | **+0.71 pp** | 61.73% | Đã được R × F giải thích |
| Q4 | 0.50–0.57 | 40,424 | 19.99% | 54.17% | 54.29% | **-0.12 pp** | 56.79% | Không được ủng hộ |
| Q5 | $> 0.57$ | 40,422 | 19.99% | 49.47% | 50.09% | **-0.62 pp** | 67.90% | Đã được R × F giải thích |
| `null` | Chưa mua hàng | 121 | 0.06% | 9.09% | 12.38% | **-3.29 pp** | 0.00% | Không đủ dữ liệu |

- **Đánh giá**: Sau khi trừ đi kỳ vọng từ $R \times F$, chênh lệch thặng dư thuần túy chỉ dao động hẹp từ **-0.68 pp đến +0.73 pp**.
- **Ý nghĩa**: Mức độ săn hàng giảm giá không ảnh hưởng đến việc khách hàng có quay lại tuần tới hay không.

---

### 3.2 Q7b: Độ Sâu Giảm Giá (`discount_depth_c`)
Phân chia 5 quintile tỷ lệ giảm giá trên tổng giá trị hàng trước giảm (Gross):

| Quintile | Khoảng Discount Depth | Số dòng ($n$) | Tỷ trọng dòng | Tỷ lệ thực tế (%) | Kỳ vọng $R \times F$ (%) | Chênh lệch thuần túy (Excess pp) | Đồng nhất dấu cắt (%) | Kết luận tự động |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Q1 | $\le 0.11$ | 40,424 | 19.99% | 49.24% | 49.17% | **+0.07 pp** | 59.26% | Đã được R × F giải thích |
| Q2 | 0.11–0.14 | 40,423 | 19.99% | 56.24% | 56.35% | **-0.11 pp** | 53.09% | Đã được R × F giải thích |
| Q3 | 0.14–0.17 | 40,426 | 19.99% | 55.65% | 55.59% | **+0.06 pp** | 50.62% | Không được ủng hộ |
| Q4 | 0.17–0.20 | 40,421 | 19.99% | 54.78% | 54.35% | **+0.43 pp** | 61.73% | Không được ủng hộ |
| Q5 | $> 0.20$ | 40,422 | 19.99% | 49.78% | 50.22% | **-0.44 pp** | 53.09% | Đã được R × F giải thích |
| `null` | Chưa mua hàng | 121 | 0.06% | 9.09% | 12.38% | **-3.29 pp** | 0.00% | Không đủ dữ liệu |

- **Đánh giá**: Thặng dư thuần túy hoàn toàn dưới **0.45 pp**. Độ sâu giảm giá nhận được trong quá khứ không làm thay đổi xác suất quay lại 7 ngày tới.

---

### 3.3 Q7c: Hành Vi Từng Dùng Coupon (`used_coupon_c`)

| Nhóm khách hàng | Số dòng ($n$) | Tỷ trọng dòng (%) | Tỷ lệ thực tế (%) | Kỳ vọng $R \times F$ (%) | Chênh lệch thuần túy (Excess pp) | Đồng nhất dấu cắt (%) | Kết luận tự động |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Chưa từng dùng coupon (`0`) | 91,051 | 45.02% | 39.75% | 41.05% | **-1.30 pp** | 80.25% | Đã được R × F giải thích |
| Đã từng dùng coupon (`1`) | 111,065 | 54.92% | 64.12% | 63.05% | **+1.07 pp** | 69.14% | Đã được R × F giải thích |

- **Đánh giá**: Nhìn thô, người từng dùng coupon có tỷ lệ quay lại cao hơn **+24.37 pp** (64.12% vs 39.75%). Nhưng sau khi kiểm soát theo $R \times F$, chênh lệch thặng dư thuần túy chỉ còn **+1.07 pp**.
- **Kết luận**: Người dùng coupon có tỷ lệ quay lại cao thuần túy là do họ đi siêu thị nhiều lần hơn ($F$ cao), không phải coupon tạo ra lực giữ chân riêng biệt.

---

## 4. Q8: Chiến Dịch Marketing: Selection Bias & Propensity

### 4.1 Bằng Chứng Về Độ Lệch Chọn Mẫu (Selection Bias Evidence):
Tỷ lệ quan sát đang nằm trong chiến dịch tiếp thị (`in_active_campaign_c == 1`):

- **Phân bổ theo Tần suất mua sắm ($F$ [lần/tuần])**:
  - $F \le 0.30$ (Mua rất thưa): **0.23%** quan sát đang nhận chiến dịch.
  - $F \in (0.30, 0.57]$: **4.62%** quan sát.
  - $F \in (0.57, 0.96]$: **17.48%** quan sát.
  - $F \in (0.96, 1.52]$: **31.09%** quan sát.
  - $F > 1.52$ (Mua rất thường xuyên): **38.93%** quan sát đang nhận chiến dịch.
  - **Chênh lệch tiếp cận: Gấp 170 lần giữa nhóm tần suất cao nhất và thấp nhất!**
- **Phân bổ theo Recency ($R$ [ngày])**:
  - $R \in [1, 7]$ (Vừa mới mua): **26.26%** đang nhận chiến dịch.
  - $R \ge 31$ (Ngủ đông lâu): chỉ **3.86%** nhận chiến dịch.

> [!WARNING]
> **Hệ quả phân tích:** Doanh nghiệp chủ động gửi thư cho khách hàng quen thuộc nhất. Mọi so sánh ngây thơ giữa "đang nhận chiến dịch" và "không nhận chiến dịch" đều phản ánh tính tích cực sẵn có của khách hàng (Selection Bias), hoàn toàn không phải tác động thúc đẩy của chiến dịch!

---

### 4.2 Hiệu Ứng Thặng Dư Của Các Loại Chiến Dịch (`active_campaign_type_c` vs R × F):

| Loại chiến dịch đang active | Số dòng ($n$) | Tỷ trọng dòng (%) | Tỷ lệ thực tế (%) | Kỳ vọng $R \times F$ (%) | Chênh lệch thuần túy (Excess pp) | Đồng nhất dấu cắt (%) | Kết luận tự động |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Không có chiến dịch** | 164,931 | 81.55% | 48.05% | 48.46% | **-0.41 pp** | 58.02% | Đã được R × F giải thích |
| **Type A** (Đại trà) | 22,064 | 10.91% | 72.55% | 71.42% | **+1.13 pp** | 78.12% | Đã được R × F giải thích |
| **Type B** (Nhóm) | 7,098 | 3.51% | 78.88% | 75.72% | **+3.16 pp** | 69.05% | Không đủ dữ liệu (<5% dòng) |
| **Type C** (Chuyên biệt) | 2,228 | 1.10% | 77.06% | 74.42% | **+2.64 pp** | 72.73% | Không đủ dữ liệu (<5% dòng) |
| **Nhiều loại cùng lúc** | 5,916 | 2.93% | 81.69% | 79.26% | **+2.44 pp** | 81.82% | Không đủ dữ liệu (<5% dòng) |

- **Đánh giá**: Nhìn thô, nhóm nhận chiến dịch Type A có tỷ lệ quay lại cao hơn **+24.50 pp** so với nhóm không có chiến dịch (72.55% vs 48.05%). Nhưng kỳ vọng $R \times F$ của họ cũng lên tới **71.42%**. Thặng dư thuần túy chỉ là **+1.13 pp**.
- **Kết luận**: Khi đã kiểm soát $R \times F$, việc đang nằm trong chiến dịch tiếp thị không cung cấp thêm giá trị dự báo quay lại đáng kể.

---

### 4.3 Hành Vi Đổi Coupon Chiến Dịch (`redeemed_coupon_c` vs R × F):

| Tình trạng đổi coupon | Số dòng ($n$) | Tỷ trọng dòng (%) | Tỷ lệ thực tế (%) | Kỳ vọng $R \times F$ (%) | Chênh lệch thuần túy (Excess pp) | Đồng nhất dấu cắt (%) | Kết luận tự động |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Chưa từng đổi coupon (`0`) | 187,897 | 92.91% | 51.01% | 51.29% | **-0.28 pp** | 58.02% | Không được ủng hộ |
| Đã từng đổi coupon (`1`) | 14,340 | 7.09% | 80.65% | 76.96% | **+3.69 pp** | **90.91%** | **Insight** |

- **Bản chất của phát hiện Insight**:
  - Nhóm 7.09% hộ gia đình đã từng đổi coupon tiếp thị có tỷ lệ quay lại thực tế là **80.65%**, vượt kỳ vọng $R \times F$ một lượng **+3.69 pp** với độ đồng nhất dấu cắt lên tới **90.9%** (73/81 cutoff).
  - **Cảnh báo cốt lõi**: Đây **KHÔNG PHẢI tác động nhân quả của campaign**. Việc đổi coupon là biểu hiện của phân khúc khách hàng siêu gắn kết (Super-Engaged Segment) – những người chú ý đọc thư, lưu giữ phiếu giảm giá và chủ động mang theo khi mua sắm.
  - **Quyết định mô hình**: Không đưa vào feature chính vì độ phủ thấp (~7%) và tính năng phản ánh sự gắn kết nội tại chứ không phải động lực can thiệp bên ngoài.

---

## 5. Bảng Đặc Tả Kỹ Thuật Feature Promotion & Campaign

| Tên Feature | Định nghĩa kỹ thuật | Kỷ luật As-of Cutoff | Xử lý Missing / Outlier | Quyết định từ EDA |
| :--- | :--- | :--- | :--- | :--- |
| `promo_spend_share_c` | $\frac{\sum \text{Spend}(is\_promo)}{\sum \text{Spend hàng hóa}}$ | Chỉ tính các dòng có $DAY < c$. | Gán `null` khi chưa có chi tiêu; dải $[0, 1]$. | **Không đưa vào feature chính**. Thặng dư ngoài R×F chỉ $-0.68$ đến $+0.73\\text{ pp}$. |
| `discount_depth_c` | $\frac{\sum (-\text{RETAIL\_DISC})}{\sum \text{Gross}}$ | Chỉ tính các dòng có $DAY < c$. | Gán `null` khi Gross = 0; dải $[0, 1]$. | **Không đưa vào feature chính**. Thặng dư ngoài R×F chỉ $-0.44$ đến $+0.43\\text{ pp}$. |
| `coupon_basket_share_c`| $\frac{\text{Số giỏ hàng có coupon}}{\text{Tổng số giỏ hàng}}$ | Chỉ tính các dòng có $DAY < c$. | Gán 0.0 khi chưa có giỏ hàng; dải $[0, 1]$. | **Không đưa vào feature chính**. |
| `used_coupon_c` | Cờ nhị phân: 1 nếu từng dùng coupon trước cutoff | Chỉ tính các dòng có $DAY < c$. | Nhị phân $\{0, 1\}$. | **Không đưa vào feature chính**. Thặng dư ngoài R×F chỉ $+1.07\\text{ pp}$. |
| `in_active_campaign_c` | 1 nếu $\text{START\_DAY} < c \le \text{END\_DAY}$ | Chỉ tính campaign có hiệu lực tại $c$. | Nhị phân $\{0, 1\}$. | **Không đưa vào feature chính**. Bị bóp méo nặng bởi Selection Bias. |
| `active_campaign_type_c`| Phân loại: Type A, B, C, Nhiều loại, Không có | Xác định tại mốc cutoff $c$. | Categorical 5 nhóm. | **Không đưa vào feature chính**. Thặng dư Type A chỉ $+1.13\\text{ pp}$. |
| `redeemed_coupon_c` | 1 nếu từng đổi coupon trước $c$ | Chỉ tính bản ghi có $DAY < c$. | Nhị phân $\{0, 1\}$. | **Không đưa vào feature chính** (Độ phủ thấp 7%, phản ánh gắn kết chứ không phải nhân quả). |

---

## 6. Tổng Kết Chiến Lược Kinh Doanh (Business Takeaways)

1. **Khuyến mãi đại trà không tạo ra sự phân tách lòng trung thành**:
   - Gần một nửa doanh số toàn mạng lưới (46.75%) là hàng giảm giá. Khách hàng nào cũng mua hàng giảm giá ở mức độ nhất định, do đó tỷ trọng săn sale hay độ sâu giảm giá không giúp dự báo ai sẽ quay lại vào tuần kế tiếp.
2. **Cảnh giác với Selection Bias trong Marketing ROI**:
   - Các báo cáo tiếp thị thông thường thường báo cáo tỷ lệ quay lại của nhóm nhận chiến dịch lên tới 72.5%–80% và ngộ nhận đó là hiệu quả của chiến dịch.
   - Khi áp dụng mô hình chuẩn hóa $R \times F$, kỳ vọng tự nhiên của nhóm này đã là 71.4%–76.9%. Thặng dư thực tế mà chiến dịch đóng góp chỉ dao động quanh **1 điểm phần trăm**.
   - **Hành động:** Doanh nghiệp cần chuyển dịch từ gửi thư đại trà cho khách hàng quen thuộc nhất sang thử nghiệm A/B Testing có nhóm đối chứng ngẫu nhiên (Randomized Control Group) hoặc nhắm vào nhóm khách hàng có nguy cơ rời bỏ (Lapsing Segment) để đo lường Lift thực sự.
