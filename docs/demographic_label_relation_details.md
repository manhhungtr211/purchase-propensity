# Báo Cáo Chi Tiết: Phần 6 (Demographic Analytics vs Label)

Tài liệu này tổng hợp toàn diện các kết quả tính toán định lượng, phân tích thiên lệch chọn lọc (selection bias), phân bổ chân dung 801 hộ gia đình hội viên và kiểm chứng mối liên hệ giữa các thuộc tính nhân khẩu học với nhãn quay lại 7 ngày sau khi kiểm soát đường chuẩn $R \times F$.

---

## 1. Q9a: Độ Phủ Dữ Liệu & Thiên Lệch Chọn Lọc (Selection Bias)

### Bảng thống kê độ phủ và tỷ lệ quay lại

| Phân nhóm dữ liệu | Số hộ gia đình (`n_hh`) | Tỷ lệ hộ (%) | Số dòng quan sát (`n_rows`) | Tỷ trọng dòng (`row_share`) | Tỷ lệ quay lại thô (`observed`) | Kỳ vọng $R \times F$ (`expected`) | Chênh lệch thuần túy (`excess_pp`) | Tỷ lệ cùng dấu (`same_sign`) | Kết luận tự động (`verdict`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Có demographic** | 801 | 32.04% | 64,881 | 32.08% | **76.57%** | 71.93% | **+4.64 pp** | **98.8%** (80/81) | **Insight (Proxy hội viên)** |
| **Không có demographic** | 1,699 | 67.96% | 137,356 | 67.92% | **42.03%** | 44.22% | **−2.19 pp** | 98.8% (80/81) | **Đã được R × F giải thích** |

### So sánh phân bổ hành vi ($F$ và Recency) chứng minh Selection Bias

1. **Phân bổ theo tầng tần suất mua hàng ($F\_bin$)**:
   - Nhóm mua rất thường xuyên ($F > 1.52$ lần/tuần): chiếm **38.1%** ở nhóm có demographic vs chỉ **11.4%** ở nhóm không có demographic (chênh lệch gấp **3.3 lần**).
   - Nhóm mua thường xuyên ($0.96 < F \le 1.52$): chiếm **34.6%** ở nhóm có demo vs **15.4%** ở nhóm không có demo (gấp **2.2 lần**).
   - Nhóm ghé rất thưa ($F \le 0.30$ lần/tuần): chỉ chiếm **3.0%** ở nhóm có demo vs **28.0%** ở nhóm không có demo (gấp **9.3 lần**).
2. **Phân bổ theo tầng Recency**:
   - Khách ghé trong 1–7 ngày gần nhất: chiếm tới **76.5%** ở nhóm có demo vs **42.1%** ở nhóm không có demo.
   - Khách không ghé trên 30 ngày (Recency 31+): chỉ chiếm **3.6%** ở nhóm có demo vs **26.3%** ở nhóm không có demo.

**Ý nghĩa cốt lõi**:
- Dữ liệu nhân khẩu học xuất phát từ việc khách hàng đăng ký thông tin hội viên thân thiết (loyalty enrollment). Do đó, những hộ có dữ liệu vốn đã là khách hàng trung thành, gắn bó và ghé siêu thị thường xuyên nhất.
- Bất kỳ phân tích nào trên 801 hộ này **chỉ có giá trị nội suy cho nhóm khách hàng thân thiết**, không mang tính đại diện cho toàn bộ 2,500 khách hàng của siêu thị.
- Cờ `has_demographic` là một biến số độc lập hữu ích (+4.64 pp excess, ổn định 98.8% cutoff), đại diện cho mức độ cam kết của hội viên.

---

## 2. Q9b: Chân Dung 801 Hộ Gia Đình Thân Thiết

| Thuộc tính | Phân nhóm (`level`) | Số hộ gia đình (`n_hh`) | Tỷ trọng trong tập demo (%) | Quy tắc sắp xếp |
| :--- | :--- | :---: | :---: | :--- |
| **Độ tuổi (`age`)** | 19–34 tuổi | 188 | 23.5% | Tự nhiên (Ordered) |
| | 35–44 tuổi | 194 | 24.2% | Tự nhiên (Ordered) |
| | 45–54 tuổi | 288 | **36.0%** | Tự nhiên (Ordered) |
| | 55+ tuổi | 131 | 16.4% | Tự nhiên (Ordered) |
| **Thu nhập (`income`)** | <$35K | 212 | **26.5%** | Tự nhiên (Ordered) |
| | $35–49K | 172 | 21.5% | Tự nhiên (Ordered) |
| | $50–74K | 192 | 24.0% | Tự nhiên (Ordered) |
| | $75–124K | 130 | 16.2% | Tự nhiên (Ordered) |
| | $125K+ | 95 | 11.9% | Tự nhiên (Ordered) |
| **Nhà ở (`homeowner`)** | Sở hữu (Homeowner) | 515 | **64.3%** | Giảm dần theo số lượng |
| | Không rõ (Unknown) | 233 | 29.1% | Giảm dần theo số lượng |
| | Thuê (Renter) | 53 | 6.6% | Giảm dần theo số lượng |
| **Hôn nhân (`marital`)** | Không rõ (U) | 344 | **42.9%** | Giảm dần theo số lượng |
| | Đã kết hôn (A) | 340 | 42.4% | Giảm dần theo số lượng |
| | Chưa kết hôn / Độc thân (B)| 117 | 14.6% | Giảm dần theo số lượng |
| **Cơ cấu hộ (`hh_comp`)** | 2 người lớn, không con | 255 | **31.8%** | Giảm dần theo số lượng |
| | Độc thân (Single) | 239 | 29.8% | Giảm dần theo số lượng |
| | Gia đình có con | 234 | 29.2% | Giảm dần theo số lượng |
| | Không rõ | 73 | 9.1% | Giảm dần theo số lượng |
| **Quy mô hộ (`hh_size`)**| 1 người | 255 | 31.8% | Tự nhiên (Ordered) |
| | 2 người | 318 | **39.7%** | Tự nhiên (Ordered) |
| | 3 người | 109 | 13.6% | Tự nhiên (Ordered) |
| | 4+ người | 119 | 14.9% | Tự nhiên (Ordered) |
| **Con cái (`kids`)** | Không/không rõ | 558 | **69.7%** | Tự nhiên (Ordered) |
| | 1 con | 114 | 14.2% | Tự nhiên (Ordered) |
| | 2+ con | 129 | 16.1% | Tự nhiên (Ordered) |

---

## 3. Q9c: Kiểm Định 26 Phân Nhóm Nhân Khẩu Học vs Kỳ Vọng $R \times F$

Kiểm định trên toàn bộ 64,881 dòng thuộc tập có demographic:

| Thuộc tính | Phân nhóm (`level`) | Số hộ | Tỷ lệ thực tế | Kỳ vọng $R \times F$ | Excess pp | Same-sign | Kết luận tự động |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Độ tuổi** | 19–34 | 188 | 75.47% | 71.16% | +4.31 pp | 88.9% | Insight (Nhóm có demo) |
| | 35–44 | 194 | 77.14% | 72.44% | +4.69 pp | 92.6% | Insight (Nhóm có demo) |
| | 45–54 | 288 | 77.07% | 72.55% | +4.52 pp | 97.5% | Insight (Nhóm có demo) |
| | 55+ | 131 | 76.21% | 70.94% | +5.28 pp | 95.1% | Insight (Nhóm có demo) |
| **Thu nhập** | <$35K | 212 | 76.57% | 72.32% | +4.24 pp | 90.1% | Insight (Nhóm có demo) |
| | $35–49K | 172 | 75.85% | 71.31% | +4.54 pp | 90.1% | Insight (Nhóm có demo) |
| | $50–74K | 192 | 77.75% | 72.24% | +5.51 pp | 100.0% | Insight (Nhóm có demo) |
| | $75–124K | 130 | 74.73% | 70.68% | +4.05 pp | 90.1% | Insight (Nhóm có demo) |
| | $125K+ | 95 | 78.02% | 73.28% | +4.74 pp | 84.0% | Insight (Nhóm có demo) |
| **Nhà ở** | Sở hữu | 515 | 76.26% | 71.31% | +4.95 pp | 98.8% | Insight (Nhóm có demo) |
| | Thuê | 53 | 81.48% | 77.21% | +4.27 pp | 74.1% | Không ổn định |
| | Không rõ | 233 | 76.15% | 72.12% | +4.03 pp | 93.8% | Insight (Nhóm có demo) |
| **Hôn nhân** | A (Married) | 340 | 76.20% | 71.46% | +4.74 pp | 98.8% | Insight (Nhóm có demo) |
| | B (Single) | 117 | 75.97% | 71.45% | +4.53 pp | 85.2% | Insight (Nhóm có demo) |
| | U (Unknown) | 344 | 77.15% | 72.57% | +4.58 pp | 96.3% | Insight (Nhóm có demo) |
| **Cơ cấu hộ** | Độc thân | 239 | 76.67% | 71.78% | +4.89 pp | 93.8% | Insight (Nhóm có demo) |
| | 2 người lớn, không con | 255 | 76.04% | 71.52% | +4.53 pp | 93.8% | Insight (Nhóm có demo) |
| | Có con | 234 | 76.32% | 71.82% | +4.50 pp | 92.6% | Insight (Nhóm có demo) |
| | Không rõ | 73 | 78.91% | 74.27% | +4.64 pp | 79.0% | Không ổn định |
| **Quy mô hộ** | 1 người | 255 | 77.97% | 72.76% | +5.21 pp | 95.1% | Insight (Nhóm có demo) |
| | 2 người | 318 | 75.74% | 71.46% | +4.28 pp | 96.3% | Insight (Nhóm có demo) |
| | 3 người | 109 | 77.23% | 73.24% | +3.99 pp | 85.2% | Insight (Nhóm có demo) |
| | 4+ người | 119 | 75.19% | 70.24% | +4.96 pp | 87.7% | Insight (Nhóm có demo) |
| **Con cái** | Không/không rõ | 558 | 76.79% | 72.04% | +4.75 pp | 98.8% | Insight (Nhóm có demo) |
| | 1 con | 114 | 76.29% | 72.61% | +3.68 pp | 86.4% | Insight (Nhóm có demo) |
| | 2+ con | 129 | 75.88% | 70.89% | +5.00 pp | 91.4% | Insight (Nhóm có demo) |

### Kết luận phân tích Q9c
1. **Tính đồng nhất cao độ (High Uniformity)**: Toàn bộ 26 phân nhóm đều hội tụ quanh mức **+4.0 đến +5.5 pp**. Không có phân nhóm nào tách biệt hay vượt trội quá 1.5 pp so với mức nền của nhóm hội viên (+4.64 pp).
2. **Hành vi quyết định sự quay lại**: Khi hai khách hàng có cùng tần suất $F$ và nhịp $R$, dù một người trẻ thu nhập thấp hay người trung niên thu nhập cao, xác suất quay lại siêu thị trong 7 ngày tới là như nhau.
3. **Quyết định mô hình**: **Loại bỏ toàn bộ các thuộc tính nhân khẩu học chi tiết khỏi mô hình propensity 7 ngày**. Chỉ giữ lại cờ nhị phân `has_demographic` (0/1).
