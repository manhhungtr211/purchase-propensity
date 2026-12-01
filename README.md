# Propensity VSF

Dự đoán một hộ gia đình (household) **có mua bất kỳ thứ gì trong 7 ngày tới** hay không, trên dữ liệu bán lẻ Dunnhumby — The Complete Journey.

- Một dòng dữ liệu = 1 hộ × 1 mốc `cutoff_day`. Mốc chạy từ ngày 140 đến 700, cách nhau 7 ngày.
- Feature chỉ dùng giao dịch có `DAY < cutoff_day`. Nhãn = có mua trong `[cutoff_day, cutoff_day + 6]`.
- Chia theo thời gian: train (cutoff 140–532), val (539–616), test (623–700).

## Cấu trúc thư mục

```
data/
  raw/Dunnhumby/        8 bảng CSV gốc
  processed/            baskets_df.parquet, household_day_df.parquet (đã join, đã lọc)
notebooks/              luồng phân tích, chạy theo số thứ tự
reports/training/       kết quả train: rules/, registry/ (v001…), feature_selection/, shap/, optuna.db
src/propensity/         code dùng chung (notebook chỉ gọi hàm)
tests/                  unit test cho src
scripts/                script dựng slide (build_deck.py, deck_data.py) và script phụ
```

### `src/propensity`

| Gói | Nội dung |
|---|---|
| `config/` | Cấu hình dùng chung. `time` (cửa sổ dự đoán, lưới cutoff), `data` (loader), `features` (danh sách cột feature theo nhóm), `modeling` (split, preprocess, tham số model), `base` (mặc định đọc CSV). |
| `data/` | Đọc và dựng dữ liệu. `loader` dựng/đọc `baskets_df`, `household_day_df` và các bảng hộ; `csv`, `purchases` (lọc dòng mua hợp lệ); `schema/` (spec 8 bảng); `overview/` (tổng quan bảng, khóa, thời gian, chất lượng); `qc/` (biểu đồ thiếu, trùng, outlier, độ phủ). |
| `features/` | Feature và nhãn theo mốc cutoff, không rò rỉ: `point_in_time_features`, `point_in_time_labels`, cùng `basket`, `category`, `temporal`. |
| `modeling/` | `pipeline` (feature → nhãn → split → train → đánh giá), `rule_based` (baseline R/F/R×F), `boosters` (LightGBM/XGBoost/CatBoost), `optuna_tuning` + `search` (random search, TPE), `feature_selection` (lọc tương quan), `shap_analysis` + `shap_plots`, `registry` (lưu version), `evaluation` (đánh giá theo nhóm khách hàng). |
| `eda/` | Hàm vẽ và bảng cho EDA: phân phối chung (`plot_category_distribution`, `plot_numeric_distribution`, `plot_temporal_distribution`), các phân tích khách hàng, giỏ hàng, ngành hàng, khuyến mãi; `style` là bảng màu và style chung. |

## Notebooks

| Notebook | Câu hỏi |
|---|---|
| `01_data_understanding` | Cấu trúc 8 bảng, khóa, độ phủ thời gian, thiếu, trùng, outlier, phân phối cơ bản. |
| `02_dunnhumby_eda` | Hành vi mua: nhịp quay lại, tần suất, chi tiêu, giỏ hàng, ngành hàng, nhân khẩu học, campaign; tỷ lệ mua theo từng nhóm. |
| `03_baseline` | Rule R / F / R×F và 3 model tham số mặc định trên 175 feature (FS_001). |
| `04_training` | Tuning: random search → TPE, chọn cấu hình đơn giản nhất trong 1 sai số chuẩn (`best_tpe`). |
| `05_correlation` | Lọc tương quan Spearman 0.95 / 0.90 / 0.85 (FS_002–FS_004), train lại và so với FS_001. |
| `06_shap` | SHAP trên FS_004, chọn top-20 feature (FS_005), train lại và so sánh. |
| `07_evaluate` | So sánh mọi model trên test; Top-20 SHAP so với baseline theo từng mốc cutoff và theo nhóm số giỏ hàng. |

Notebook 03 → 07 đọc/ghi `reports/training/`; bước nào đã có trong registry thì bỏ qua.

## Cài đặt và chạy

Python 3.11+.

```powershell
uv sync --extra viz --extra ml --extra dev
```

```powershell
uv run pytest
```

```powershell
uv run python scripts/build_deck.py
```

## Nguyên tắc

- Không dùng dữ liệu sau `cutoff_day` để tạo feature; `test` không tham gia chọn model.
- Phân biệt số dòng giao dịch, số giỏ và số hộ khi tính tỷ lệ.
- Outlier được điều tra trước khi xử lý; `QUANTITY` của xăng có đơn vị khác, phân tích riêng.
- Chênh lệch theo nhóm, tương quan và SHAP chỉ mô tả, không phải quan hệ nhân quả (nhất là khuyến mãi).
