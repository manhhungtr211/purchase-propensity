# Báo Cáo Chi Tiết: Phần 4 (Basket Analytics) và Phần 5 (Temporal Analytics)

Tài liệu này tổng hợp đầy đủ các kết quả tính toán định lượng, bảng phân phối, kiểm định kỳ vọng $R \times F$, giải thích nguyên nhân và hàm ý kinh doanh / mô hình cho Phần 4 (Giỏ hàng) và Phần 5 (Động thái thời gian và chu kỳ mua sắm).

---

## 1. Phần 4: Giỏ Hàng (Basket Analytics)

### Q4a: Phân Bổ Quy Mô Giỏ Hàng (Basket Size Bands)

Phân tích 251,066 lượt mua hàng hóa (merchandise baskets) với tổng chi tiêu **$7,381,574** qua 5 khoảng số lượng sản phẩm (`n_products`):

| Khoảng sản phẩm (Band) | Số giỏ hàng (`n_baskets`) | % Lượt mua (`pct_baskets`) | Tổng chi tiêu (`total_spend`) | % Doanh số (`pct_spend`) | Trung vị chi tiêu (`median_spend`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1–2 SP** | 68,696 | 27.36% | $402,453.21 | 5.45% | $3.79 |
| **3–5 SP** | 58,644 | 23.36% | $714,806.72 | 9.68% | $10.06 |
| **6–10 SP** | 47,475 | 18.91% | $1,065,565.56 | 14.44% | $19.86 |
| **11–20 SP** | 40,867 | 16.28% | $1,699,552.39 | 23.02% | $38.52 |
| **21+ SP** | 35,384 | 14.09% | $3,499,196.47 | 47.40% | $87.09 |

**Nhận định cốt lõi**:
- **Sự bất đối xứng sâu sắc giữa lượt mua và doanh số**: Giỏ hàng nhỏ (1–5 món) chiếm quá nửa số lượt giao dịch (**50.72%**) nhưng chỉ tạo ra **15.14%** doanh thu bán lẻ.
- Ngược lại, chỉ 14.09% lượt mua thuộc nhóm giỏ lớn (21+ món) nhưng đóng góp tới **47.40%** tổng doanh thu (gần một nửa).
- Siêu thị phục vụ hai hành vi tách biệt: *Quick trip / Mua vặt* (nhanh, rẻ, ghé thường xuyên) và *Stock-up trip / Đi chợ tuần* (giỏ lớn, đầy xe đẩy).

---

### Q4b: Quy Mô Giỏ Hàng Trung Bình vs Nhãn Quay Lại (`median_products_per_day_c`)

Phân tích 5 quintiles theo quy mô giỏ trung bình của hộ gia đình trước cutoff qua 81 mốc:

| Phân vị (Quintile) | Số dòng quan sát | Số hộ gia đình | Tỷ lệ thực tế (`observed`) | Tỷ lệ kỳ vọng $R \times F$ (`expected`) | Chênh lệch thuần túy (`excess_pp`) | Tỷ lệ cùng dấu (`same_sign_share`) | Kết luận tự động (`verdict`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Q1 (≤4.00 SP)** | 40,448 | 1,125 | 46.35% | 48.70% | −2.34 pp | 92.6% | Đã được R × F giải thích |
| **Q2 (4.00–5.50 SP)** | 40,457 | 1,030 | 53.86% | 54.55% | −0.68 pp | 58.0% | Không được ủng hộ |
| **Q3 (5.50–8.00 SP)** | 40,466 | 1,313 | 59.51% | 59.13% | +0.38 pp | 56.8% | Đã được R × F giải thích |
| **Q4 (8.00–12.00 SP)** | 40,419 | 1,127 | 57.05% | 55.89% | +1.16 pp | 70.4% | Đã được R × F giải thích |
| **Q5 (>12.00 SP)** | 40,447 | 922 | 51.28% | 49.03% | +2.25 pp | 81.5% | Không được ủng hộ |

**Kết luận**:
- Toàn bộ chênh lệch thô biến thiên dạng chữ U ngược (46.35% → 59.51% → 51.28%) được giải thích trọn vẹn bởi $R \times F$. Chênh lệch thuần túy sau khi kiểm soát $R \times F$ chỉ từ −2.34 pp đến +2.25 pp (dưới ngưỡng ý nghĩa 3.0 pp).
- **Quyết định**: Không đưa vào nhóm feature chính của mô hình.

---

### Q4c: Hiện Tượng Tích Trữ (Pantry-Loading: `last_basket_ratio_c` & `last_spend_ratio_c`)

So sánh quy mô chuyến mua sắm ngay trước cutoff so với trung vị cá nhân:

| Phân khoảng tỷ số | Số dòng | Số hộ | Tỷ lệ thực tế | Kỳ vọng $R \times F$ | Excess Last Basket | Excess Last Spend | Kết luận tự động |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **< 0.5 (Rất nhỏ)** | 33,524 | 2,410 | 53.14% | 53.49% | −0.36 pp | −0.16 pp | Không được ủng hộ |
| **0.5–1.0 (Hơi nhỏ/bằng)** | 33,269 | 2,439 | 52.57% | 52.09% | +0.48 pp | +0.61 pp | Không được ủng hộ |
| **1.0–1.5 (Hơi lớn)** | 33,267 | 2,376 | 56.67% | 55.18% | +1.49 pp | +0.99 pp | Đã được R × F giải thích |
| **1.5–2.5 (Lớn)** | 32,214 | 2,345 | 56.79% | 56.50% | +0.29 pp | +0.62 pp | Đã được R × F giải thích |
| **> 2.5 (Rất lớn)** | 33,046 | 2,202 | 57.45% | 58.29% | −0.84 pp | **−1.33 pp** | Đã được R × F giải thích |
| **null (<3 ngày mua)** | 7,827 | 462 | 11.65% | 15.54% | **−3.89 pp** | **−3.89 pp** | **Insight** (Khách mới chưa có nhịp mua) |

**Hàm ý kinh doanh**:
- Khi khách hàng vừa có một chuyến mua sắm vượt 2.5 lần bình thường, lượng hàng tích trữ trong nhà làm giãn nhẹ chu kỳ mua sắm (excess âm từ −0.84 pp đến −1.33 pp).
- **Quy tắc CRM Cool-down**: Không nên gửi thông điệp push sale dồn dập ngay sau đơn hàng lớn, mà hãy tôn trọng chu kỳ tiêu dùng tự nhiên.

---

## 2. Phần 5: Tính Ổn Định Thời Gian & Động Thái Chu Kỳ (Temporal Analytics)

### Q5a: Tính Ổn Định Nhãn Qua 81 Cutoff

- Số hộ gia đình hoạt động mỗi tuần (`weekly active households`) nhanh chóng đạt trạng thái ổn định từ tuần 20 (Day 140) ở mức **~1.322 hộ/tuần** (chiếm khoảng 53% tổng số 2.500 hộ, hoàn toàn tương thích với tỷ lệ quay lại 53,1% trong 7 ngày). Tuần 1 và tuần 102 được loại khỏi thống kê chu kỳ vì không đủ 7 ngày (tuần 102 chỉ có 4 ngày 708–711).
- Tỷ lệ quay lại 7 ngày qua 81 mốc cutoff độc lập:
  - Median: **53.14%** (Mean: 53.11%)
  - Min: 49.24% (Day 700), Max: 56.77% (Day 371)
  - Dải p10–p90: 51.5% đến 54.8% (biên độ dao động chỉ 3.3 pp)
  - Kiểm định Robust MAD ($|z| > 3.5$): **0 cutoff bất thường**.
- **Kết luận**: Khung nhãn và dữ liệu hoàn toàn ổn định, không có hiện tượng gián đoạn hay sốc hệ thống.

---

### Q5b: Xu Hướng Chu Kỳ Mua Sắm Gần Đây (`recent_ipt_ratio_c` — PHÁT HIỆN ĐẮT GIÁ)

Đo lường bằng tỷ số `mean(3 gap gần nhất) / median(các gap trước đó)`:

| Phân nhóm xu hướng | Số dòng | Số hộ | Tỷ lệ thực tế | Kỳ vọng $R \times F$ | Chênh lệch thuần túy (`excess_pp`) | Tỷ lệ cùng dấu (`same_sign`) | Kết luận tự động |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **< 0.75 (Tăng tốc)** | 32,135 | 2,206 | **64.55%** | 57.54% | **+7.01 pp** | **96.3%** (78/81) | **INSIGHT** |
| **0.75–1.25 (Ổn định)** | 49,449 | 2,262 | **68.28%** | 64.57% | **+3.71 pp** | **96.3%** (78/81) | **INSIGHT** |
| **1.25–2.0 (Chậm lại)** | 42,012 | 2,254 | 62.53% | 62.14% | +0.40 pp | 59.3% (48/81) | Đã được R × F giải thích |
| **> 2.0 (Chậm hẳn)** | 47,708 | 2,199 | **43.89%** | 51.14% | **−7.25 pp** | **100.0%** (81/81) | **INSIGHT** |
| **null (<8 gaps)** | 30,933 | 1,392 | 18.40% | 20.95% | −2.55 pp | 96.3% (78/81) | Đã được R × F giải thích |

**Phát hiện đắt giá**:
- **Biên độ chênh lệch thuần túy lên tới 14.26 pp** (+7.01 pp ở nhóm tăng tốc vs −7.25 pp ở nhóm chậm hẳn) nằm ngoài khả năng nắm bắt của $R \times F$ tích lũy.
- Nhóm `> 2.0 (Chậm hẳn)` là **tín hiệu cảnh báo sớm nguy cơ rời bỏ (Early Churn Warning)**: Dù $R \times F$ vẫn đánh giá khách có xác suất 51.14%, thực tế chỉ 43.89% quay lại (100% cutoff đều có excess âm).
- **Quyết định mô hình**: Trở thành **FEATURE CỐT LÕI BẬC 1** của mô hình dự báo propensity.

---

### Q5c: Mức Độ Trễ Hạn Tương Đối (`lapse_ratio_c = recency / median_ipt`)

| Khoảng bội số trễ hạn | Số dòng | Số hộ | Tỷ lệ thực tế | Kỳ vọng $R \times F$ | Chênh lệch thuần túy (`excess_pp`) | Tỷ lệ cùng dấu | Kết luận tự động |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **≤ 1 (Đúng hạn)** | 103,350 | 2,488 | 62.71% | 62.68% | +0.03 pp | 55.6% | Đã được R × F giải thích |
| **1–2 (Hơi trễ)** | 39,707 | 2,481 | 58.62% | 57.26% | +1.36 pp | 67.9% | Đã được R × F giải thích |
| **2–4 (Trễ vừa)** | 26,818 | 2,436 | 47.13% | 45.83% | +1.30 pp | 66.7% | Đã được R × F giải thích |
| **> 4 (Trễ nhiều)** | 29,032 | 1,989 | 22.25% | 24.92% | −2.66 pp | 85.2% | Đã được R × F giải thích |
| **null (<2 ngày mua)** | 3,330 | 227 | 6.70% | 11.00% | −4.30 pp | 81.4% | Không đủ dữ liệu (1.6% dòng) |

**Hàm ý**:
- Tỷ lệ quay lại giảm dốc từ 62.71% xuống 22.25%. $R \times F$ đã nắm bắt gần như toàn bộ biến thiên này.
- **Quyết định**: Sử dụng làm trục phân loại hành vi cốt lõi trong **Phần 8: Phân Đoạn Khách Hàng (Customer Segmentation vs Label)**.
