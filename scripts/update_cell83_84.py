import json

nb_path = "notebooks/eda.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

cell_83_code = """from propensity.features.temporal import temporal_features, trend_bin
from propensity.eda.propensity_rates import excess_by_strata

pdays = lines[["household_key", "DAY"]].drop_duplicates()
tf = temporal_features(pdays, cutoffs)
panel = join_features(panel, tf)

panel["ipt_trend_bin"] = trend_bin(panel["recent_ipt_ratio_c"])
q5b_excess = add_verdicts(excess_over_rf(panel, "ipt_trend_bin"))

fig_q5b = plot_rate_and_excess(q5b_excess, title="Q5b: Khách Chậm Nhịp Mua Quay Lại Thấp Hơn Kỳ Vọng 7,3 Điểm % (IPT Trend Ratio)")
save_fig(fig_q5b, "part5", "customer_q5b_ipt_trend_excess.png")
display(fig_q5b)

display(q5b_excess[["ipt_trend_bin", "n_rows", "n_households", "observed", "expected", "excess_pp", "same_sign_share", "verdict", "verdict_reason"]])

# Kiểm tra phân tầng theo F_bin để xác thực tín hiệu ở nhóm mua nhiều
trend_col = q5b_excess.columns[0]
q5b_by_f = excess_by_strata(panel, trend_col, strata_col="F_bin")
display(q5b_by_f[q5b_by_f[trend_col].astype(str) == "> 2.0 (Chậm hẳn)"])
display(q5b_excess[q5b_excess[trend_col].astype(str) == "null"][["n_rows", "n_households"]])
"""

cell_84_md = """### Phân Tích Chi Tiết Q5b: Xu Hướng Chu Kỳ Mua Sắm (IPT Trend Ratio — PHÁT HIỆN ĐẮT GIÁ)

1. **Mô tả (Description)**:
   - `recent_ipt_ratio_c = mean(3 gap gần nhất) / median(các gap trước đó)` đo lường xem khách đang tăng tốc hay giảm tốc so với chính họ.
   - Nhóm **"< 0.75 (Tăng tốc)"** (32,135 dòng, 2,206 hộ): Tỷ lệ quay lại thực tế đạt **64.55%** vs kỳ vọng $R \\times F$ là 57.54%, tạo ra mức chênh lệch dương vượt trội **+7.01 pp**, cùng dấu dương ở **96.3%** cutoff (78/81 mốc) -> **INSIGHT**!
   - Nhóm **"0.75–1.25 (Ổn định)"** (49,449 dòng, 2,262 hộ): Thực tế đạt **68.28%** vs kỳ vọng 64.57%, excess **+3.71 pp**, cùng dấu ở **96.3%** cutoff -> **INSIGHT**!
   - Nhóm **"1.25–2.0 (Chậm lại)"** (42,012 dòng): Thực tế 62.53% vs kỳ vọng 62.14%, excess **+0.40 pp** -> Đã được R × F giải thích.
   - Nhóm **"> 2.0 (Chậm hẳn)"** (47,708 dòng, 2,199 hộ): Thực tế tụt xuống **43.89%** vs kỳ vọng 51.14%, tạo ra mức chênh lệch âm cực sâu **−7.25 pp**, cùng dấu âm ở **100.0%** cutoff (81/81 mốc không ngoại lệ!) -> **INSIGHT**!
   - **Kiểm định phân tầng theo tần suất $F$ (`F_bin`)**:
     - Nhóm $F$ cao (`0.96–1.52 lần/tuần`): Nhóm chậm hẳn có excess **−11.40 pp**, cùng dấu âm ở **100.0%** cutoff.
     - Nhóm $F$ rất cao (`> 1.52 lần/tuần`): Nhóm chậm hẳn có excess **−6.81 pp**, cùng dấu âm ở **100.0%** cutoff.
     - Cả 2 nhóm $F$ cao nhất đều lệch sâu dưới −3 điểm và cùng chiều âm ở 100% mốc (vượt xa ngưỡng 80%). Do đó, banner slide chính thức mang thông điệp: **"kể cả khách vốn mua nhiều"**!
     - Nhóm `null` (30,933 dòng, 1,392 hộ) là khách có <8 khoảng cách IPT lịch sử để tính tỷ số gia tốc.
2. **Vì sao (Why)**:
   - $R \\times F$ chỉ là giá trị trung bình tính gộp trên toàn bộ lịch sử (cumulative average). Một khách hàng từng có tần suất cao ($F > 1.5$) nhưng trong 3 lần mua gần nhất các khoảng cách giãn gấp đôi bình thường (`ratio > 2.0`), thì trung bình toàn bộ $F$ vẫn còn cao nhưng hành vi thực tế đã bị suy thoái nghiêm trọng!
   - Tỷ số IPT Trend bắt trọn gia tốc hành vi (acceleration / deceleration), phản ánh sự thay đổi nhịp sống của hộ gia đình trước khi các chỉ số tích lũy dài hạn kịp phản ánh.
3. **Liên quan đến label (Relation to label)**:
   - Tạo ra biên độ chênh lệch thuần túy ngoài $R \\times F$ lên tới **14.26 pp** (+7.01 pp ở nhóm tăng tốc so với −7.25 pp ở nhóm chậm hẳn).
   - Đây là biến số mạnh nhất từ trước đến nay chứng minh được năng lực dự báo vượt trội độc lập với $R \\times F$.
4. **Insight**:
   - **Model & Business Insight (Early Warning of Churn)**:
     - Nhóm "Chậm hẳn" (`ratio > 2.0`) là tín hiệu cảnh báo sớm nguy cơ rời bỏ (early churn indicator). Khách chưa hẳn đã dừng hẳn (Recency vẫn chưa quá lớn), nhưng chu kỳ mua đã bị gãy — **kể cả đối với những khách hàng vốn mua rất nhiều**.
5. **Hành động (Action)**:
   - **Đưa ngay `recent_ipt_ratio_c` vào Feature Store làm FEATURE CỐT LÕI BẬC 1 của mô hình dự báo propensity.**
   - Trong kinh doanh: Xây dựng kịch bản "Chiến dịch giữ chân sớm (Early Retention Workflow)": Khi một khách hàng quen có tỷ số IPT Trend vượt 1.5, tự động kích hoạt khảo sát trải nghiệm hoặc ưu đãi cá nhân hóa ngay lập tức, thay vì đợi đến khi khách chuyển sang Recency > 30 ngày (lúc đó đã quá muộn).

> **Card Biến Q5b: Xu hướng chu kỳ gần đây (`recent_ipt_ratio_c`)**
> - Độ phủ: 84.70% dòng quan sát có ≥8 gaps lịch sử (15.30% null, 1,392 hộ)
> - Excess ngoài $R \\times F$: Nhóm tăng tốc (<0.75): **+7.01 pp** | Nhóm chậm hẳn (>2.0): **−7.25 pp** (Biên độ thuần túy: **14.26 pp**)
> - Phân tầng $F$: Ở cả 2 nhóm $F$ cao nhất (0.96–1.52 và >1.52), mức lệch âm sâu −11.40 pp và −6.81 pp ở 100% cutoff (**kể cả khách vốn mua nhiều**)
> - Độ ổn định: Cùng dấu ở 96.3% (tăng tốc) và 100.0% cutoff (chậm hẳn)
> - Kết luận tự động: **Insight (Cả nhóm Tăng tốc và Chậm hẳn đều là Insight độc lập)**
> - Quyết định: **FEATURE CỐT LÕI BẬC 1 CHO MÔ HÌNH & HỆ THỐNG CẢNH BÁO RỜI BỎ SỚM.**
"""

nb["cells"][83]["source"] = [line + "\n" for line in cell_83_code.splitlines()]
nb["cells"][84]["source"] = [line + "\n" for line in cell_84_md.splitlines()]

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print("Updated Cell 83 and 84 in notebooks/eda.ipynb successfully")
