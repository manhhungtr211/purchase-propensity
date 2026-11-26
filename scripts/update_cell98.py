import json

nb_path = "notebooks/eda.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

cell_98_code = """# 1. Lõi câu chuyện (Core Story): V1, V2, V3
from propensity.viz.slide_style import set_slide_style, save_slide
from propensity.eda.slide_figures import fig_v1, fig_v3, fig_s9_collapse

# V1 · S8_rf_heatmap: Mua gần đây × Mua thường xuyên
fig_v1_out = fig_v1(base_rf.cells)
save_slide(fig_v1_out, "S8_rf_heatmap")
display(fig_v1_out)

# V3 · S10_trend_excess: Xu hướng nhịp mua (Cảnh báo sớm)
fig_v3_out = fig_v3(q5b_excess)
save_slide(fig_v3_out, "S10_trend_excess")
display(fig_v3_out)

# V2 · S9_raw_vs_rf: Ba ví dụ chênh lệch thô sụp đổ sau khi tính nhịp mua (R × F)
s9_specs = [
    (q3d_excess, "fuel_bin",
     ("Chưa mua xăng", "Đã mua xăng"),
     ("Chưa mua xăng", "Đã mua xăng"), "Đổ xăng"),
    (q3b_excess, "entropy_bin",
     ("Q1 (≤1.63)", "Q5 (>2.23)"),
     ("Ít loại (Q1)", "Nhiều loại (Q5)"), "Mua nhiều loại hàng"),
    (q7c_excess, "used_coupon_bin",
     ("Chưa từng dùng", "Đã từng dùng"),
     ("Chưa từng dùng", "Đã từng dùng"), "Dùng coupon hãng"),
]
fig_s9_out = fig_s9_collapse(s9_specs)
save_slide(fig_s9_out, "S9_raw_vs_rf")
display(fig_s9_out)
"""

nb["cells"][98]["source"] = [line + "\n" for line in cell_98_code.splitlines()]

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print("Updated Cell 98 in notebooks/eda.ipynb successfully")
