import json

nb_path = "notebooks/eda.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Cell 98: Code cell for Phần 7
cell_98_code = """## Phần 7: Outlier ảnh hưởng thế nào đến nhãn
from propensity.eda.outlier_label import (
    outlier_flags,
    outlier_label_impact,
    sensitivity_without,
    excess_with_finer_f,
    flag_overlap,
    fig_outlier_impact,
)
from propensity.viz.slide_style import save_slide

of = outlier_flags(panel, df_raw, prod, cutoffs)
panel = join_features(panel, of)
FLAGS = [
    "flag_heavy_spend",
    "flag_extreme_basket",
    "flag_extreme_freq",
    "flag_fuel_mostly",
    "flag_many_returns",
    "flag_extreme_ratio",
    "flag_no_trend",
]
ol_impact = outlier_label_impact(panel, FLAGS)
ol_sens = sensitivity_without(panel, FLAGS)
display(ol_impact)
display(ol_sens)

chk = {f: excess_with_finer_f(panel, f) for f in ["flag_heavy_spend", "flag_extreme_freq"]}
ovl = flag_overlap(panel, "flag_extreme_ratio")
display(chk, ovl)

artifact = tuple(f for f, r in chk.items() if abs(r["excess_10bins"]) < 3)
notes = {f: "do ô F cao nhất chia thô" for f in artifact}
if ovl > 0.8:
    notes["flag_extreme_ratio"] = "trùng nhóm thưa hẳn (S10)"

fig_s15 = fig_outlier_impact(ol_impact, notes=notes, artifact_flags=artifact)
save_slide(fig_s15, "S15_outlier_label")
display(fig_s15)
"""

nb["cells"][98]["source"] = [line + "\n" for line in cell_98_code.split("\n")]
if nb["cells"][98]["source"]:
    nb["cells"][98]["source"][-1] = nb["cells"][98]["source"][-1].rstrip("\n")

# Cell 99: Markdown analysis
cell_99_md = """### Phân Tích Chi Tiết Phần 7: Outlier Ảnh Hưởng Thế Nào Đến Nhãn (Độ Nhạy & Thiết Kế Slide S15)

#### 1. Đánh giá hai nghi vấn kiểm tra (Validation of Outlier Artifacts)
1. **Nghi vấn sai lệch do chia ô $F$ thô (`excess_with_finer_f`)**:
   - `flag_extreme_freq` (Mua cực kỳ thường xuyên): Với bảng chuẩn 5 nhóm $F$, phần chênh đạt **+5,22 điểm %** (do ô $> 1,52$ gom chung toàn bộ khách mua từ 1,52 ngày/tuần trở lên, làm mức dự đoán trung bình của ô bị kéo thấp). Khi chia $F$ mịn thành 10 nhóm, phần chênh lập tức **sụp đổ xuống còn +2,03 điểm %** (nằm hoàn toàn trong vùng không đáng kể $\pm 3$ điểm).
   - **Kết luận**: Tín hiệu dương của nhóm tần suất cực cao là **sai lệch do cách đo (binning artifact)**, không phải insight mới. Biểu đồ S15 tô màu xám `GRAY_BAR` kèm viền nét đứt và chú giải rõ: *"do ô F cao nhất chia thô"*.
   - `flag_heavy_spend` (Chi tiêu rất cao): Với 10 nhóm $F$, phần chênh vẫn duy trì ở mức **+3,55 điểm %** (trên ngưỡng 3 điểm).
2. **Nghi vấn trùng lặp tín hiệu S10 (`flag_overlap`)**:
   - `flag_extreme_ratio` (Giãn nhịp bất thường): Có **67,6%** số lượt quan sát nằm trong nhóm *"Chậm hẳn (> 2.0)"*. Đây là nhóm khách hàng đang giãn nhịp nghiêm trọng với tỷ lệ quay lại thực tế chỉ **13,1%** so với kỳ vọng **24,7%** (lệch âm sâu **−11,6 điểm %**).

#### 2. Kết quả kiểm định độ nhạy (`ol_sens`) & độ vững kết luận
- **Phát hiện S10 (nhóm thưa hẳn quay lại kém hơn 7,3 điểm) hoàn toàn bất biến**: Khi loại bỏ từng cờ bất thường, mức lệch của nhóm thưa hẳn chỉ xê dịch từ **−0,36 điểm đến +0,36 điểm**.
- **Tỷ lệ quay lại chung rất ổn định**: Bỏ các nhóm đuôi thật chỉ làm tỷ lệ chung dịch chuyển từ **−1,78 điểm đến +0,69 điểm**.
- **Cờ "Trả hàng nhiều" (`flag_many_returns`)**: Dữ liệu Dunnhumby không có dòng nào có giá trị âm (`SALES_VALUE < 0`), được tự động loại bỏ khỏi hình mà không gây lỗi.

#### 3. Nguyên tắc xử lý mô hình (Model Treatment)
1. **Không loại bỏ bất kỳ quan sát nào**: Dữ liệu phản ánh hành vi mua sắm thực tế, không có lỗi ghi nhận.
2. **Kỹ thuật chuẩn hóa**: Áp dụng $\ln(1+x)$ hoặc winsorization ở ngưỡng $p99$ cho các biến doanh số/giỏ hàng.
3. **Bổ sung cờ nhị phân**: Giữ lại `flag_extreme_ratio` và `flag_heavy_spend` làm feature chỉ báo bổ sung."""

nb["cells"][99]["source"] = [line + "\n" for line in cell_99_md.split("\n")]
if nb["cells"][99]["source"]:
    nb["cells"][99]["source"][-1] = nb["cells"][99]["source"][-1].rstrip("\n")

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print("Updated notebooks/eda.ipynb successfully!")
