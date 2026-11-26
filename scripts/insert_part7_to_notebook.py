import json

nb_path = "notebooks/eda.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# 1. Update Cell 1 to load PRODUCT_ID and QUANTITY in df_raw
cell1_lines = nb["cells"][1]["source"]
new_cell1_lines = []
for line in cell1_lines:
    if 'usecols=["household_key", "BASKET_ID", "DAY", "SALES_VALUE"]' in line:
        line = line.replace(
            'usecols=["household_key", "BASKET_ID", "DAY", "SALES_VALUE"]',
            'usecols=["household_key", "BASKET_ID", "DAY", "PRODUCT_ID", "QUANTITY", "SALES_VALUE"]',
        )
    new_cell1_lines.append(line)
nb["cells"][1]["source"] = new_cell1_lines

# 2. Find insertion index after Q9c
insert_idx = None
for i, cell in enumerate(nb["cells"]):
    src = "".join(cell.get("source", []))
    if "### Phân Tích Chi Tiết Q9c" in src:
        # Next cell is separator, insert after separator
        insert_idx = i + 2
        break

if insert_idx is None:
    raise ValueError("Could not find Q9c in eda.ipynb")

print(f"Inserting Part 7 at index {insert_idx}")

part7_header_md = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "---\n",
        "## Phần 7: Outlier ảnh hưởng thế nào đến nhãn (Outlier & Anomaly Analysis)\n",
        "\n",
        "Đánh giá mức độ ảnh hưởng của 7 nhóm ngoại lai (Outliers) đến nhãn quay lại và kiểm định độ nhạy (Sensitivity Analysis):\n",
        "- `flag_heavy_spend`: Chi tiêu cực lớn (Modified Z > 3.5 theo MAD)\n",
        "- `flag_extreme_basket`: Kích thước giỏ cực đại (Modified Z > 3.5)\n",
        "- `flag_extreme_freq`: Tần suất ghé mua cực cao (Modified Z > 3.5)\n",
        "- `flag_fuel_mostly`: Khách chủ yếu ghé đổ xăng (≥75% số ngày mua sắm chỉ mua KIOSK-GAS)\n",
        "- `flag_many_returns`: Số lượt trả hàng cực lớn (Modified Z > 3.5; bằng 0 do Dunnhumby không có giao dịch trả hàng âm)\n",
        "- `flag_extreme_ratio`: Gia tốc giãn nhịp cực đoan (IPT trend ratio Modified Z > 3.5)\n",
        "- `flag_no_trend`: Khách chưa đủ lịch sử nhịp mua (<8 gaps)\n",
    ],
}

part7_code = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "## Phần 7: Outlier ảnh hưởng thế nào đến nhãn\n",
        "from propensity.eda.outlier_label import outlier_flags, outlier_label_impact, sensitivity_without, fig_outlier_impact\n",
        "from propensity.viz.slide_style import save_slide\n",
        "\n",
        "of = outlier_flags(panel, df_raw, prod, cutoffs)\n",
        "panel = join_features(panel, of)\n",
        "FLAGS = [\"flag_heavy_spend\", \"flag_extreme_basket\", \"flag_extreme_freq\",\n",
        "         \"flag_fuel_mostly\", \"flag_many_returns\", \"flag_extreme_ratio\", \"flag_no_trend\"]\n",
        "ol_impact = outlier_label_impact(panel, FLAGS)\n",
        "ol_sens = sensitivity_without(panel, FLAGS)\n",
        "display(ol_impact); display(ol_sens)\n",
        "fig_s15 = fig_outlier_impact(ol_impact); save_slide(fig_s15, \"S15_outlier_label\")\n",
        "display(fig_s15)\n",
    ],
}

part7_interpretation_md = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "### Phân Tích Chi Tiết Phần 7: Đánh Giá Tác Động Của Outlier & Độ Nhạy Nhãn\n",
        "\n",
        "1. **Mô tả & Phát hiện chính (Findings)**:\n",
        "   - **Tác động đến nhãn (`ol_impact`)**:\n",
        "     - `flag_extreme_ratio` (13.777 dòng, 6,81%): Tỷ lệ quay lại thực tế chỉ đạt **29,08%** vs kỳ vọng $R \\times F$ là **41,37%** (Excess âm sâu **−12,29 pp**, verdict: **Insight**). Đây là nhóm khách hàng đang giãn nhịp nghiêm trọng (early churn warning).\n",
        "     - `flag_extreme_freq` (6.723 dòng, 3,32%): Tỷ lệ quay lại đạt **95,75%** vs kỳ vọng 90,53% (Excess **+5,22 pp**, verdict: **Insight**). Nhóm khách hàng cực kỳ trung thành có xung lượng mua sắm vượt kỳ vọng tuyến tính của $R \\times F$.\n",
        "     - `flag_extreme_basket` (9.415 dòng, 4,66%): Thực tế đạt 47,11% vs kỳ vọng 42,77% (Excess **+4,33 pp**, verdict: **Insight**).\n",
        "     - `flag_heavy_spend` (5.613 dòng, 2,78%): Excess +3.94 pp nhưng độ ổn định không đạt ngưỡng (verdict: **Không ổn định**).\n",
        "     - `flag_no_trend` (30.933 dòng, 15,30%): Excess −2.55 pp, nằm trong vùng ±3 pp (verdict: **Đã được R × F giải thích**).\n",
        "     - `flag_fuel_mostly` (224 dòng, 0,11%): Nhóm khách đổ xăng chuyên biệt chỉ có 9 hộ, excess −0,11 pp (verdict: **Không đủ dữ liệu**).\n",
        "     - `flag_many_returns`: Không có dòng nào trong tập dữ liệu Dunnhumby (đã được tự động loại khỏi bảng tác động mà không gây lỗi).\n",
        "   - **Kiểm định độ nhạy (`ol_sens`)**:\n",
        "     - Khi loại bỏ từng nhóm outlier (kể cả nhóm cực đoan như `flag_extreme_ratio` hay `flag_no_trend`), tỷ lệ quay lại của toàn bộ panel (`without_observed`) chỉ thay đổi từ **−1,47 pp** đến **+1,76 pp** (và `diff_excess_pp` chỉ dao động trong khoảng hẹp **−0,21 pp** đến **+0,90 pp**).\n",
        "     - Điều này chứng minh: **Nhãn và khung đánh giá hoàn toàn bền vững (robust), không bị bóp méo hay thống trị bởi bất kỳ nhóm ngoại lai nào**.\n",
        "     - Cờ `flag_many_returns` không có dòng nào: mọi cột thay đổi đều bằng đúng **0,000000**.\n",
        "\n",
        "2. **Quyết định mô hình & xử lý dữ liệu**:\n",
        "   - **Tuyệt đối KHÔNG loại bỏ bất kỳ nhóm outlier nào khỏi dữ liệu huấn luyện**.\n",
        "   - Các nhóm outlier (đặc biệt là `flag_extreme_ratio` và `flag_extreme_freq`) mang tín hiệu hành vi thực chất, phản ánh các trạng thái vòng đời khách hàng (chuẩn bị rời bỏ vs trung thành cao độ).\n",
        "   - Giữ lại các cờ ngoại lai nhị phân làm đặc trưng bổ sung (indicator features) cho mô hình dự báo.\n",
    ],
}

# Insert cells in reverse order at insert_idx
nb["cells"].insert(insert_idx, part7_interpretation_md)
nb["cells"].insert(insert_idx, part7_code)
nb["cells"].insert(insert_idx, part7_header_md)

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print("Inserted Part 7 into notebooks/eda.ipynb successfully")
