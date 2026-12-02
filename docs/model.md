# Mô hình propensity giải thích (`src/propensity/modeling/`)

Mô hình chính là cây tăng cường (LightGBM, XGBoost, CatBoost) trên bảng hộ × mốc cutoff, so với ba baseline luật không học (R, F, R×F). Toàn bộ code là của dự án; ba thư viện được gọi qua API sklearn/native, không sửa thuật toán. Notebook chỉ gọi hàm: `03_baseline` → `04_training` → `05_correlation` → `06_shap` → `07_evaluate`.

Giao thức split, metric và kết quả nằm ở `docs/eval.md`; dữ liệu ở `docs/data.md`.

---

## 1. Luồng tổng thể

```
baskets_df, household_day_df (+ bảng hộ: demographic, campaign, coupon_redempt)
    |
    v
PointInTimeFeatureExtractor          # 175 feature / (hộ, cutoff), chỉ dùng DAY < cutoff
PointInTimeLabelExtractor            # target = có mua trong [cutoff, cutoff + 6]
    |
    v
build_training_frame                 # join 1-1 trên (household_key, cutoff_day)
    |
    v
split_by_cutoff                      # train <= 532 < val <= 616 < test
    |
    +--> rule_based: fit_rule trên train -> predict_rule           (baseline R / F / R×F)
    |
    v
select_model_columns                 # X = mọi cột trừ khóa, target, split
    |
    v
fit_by_type                          # LightGBM / XGBoost / CatBoost, early stopping trên val
    |
    v
predict_proba -> evaluate, evaluate_by_cutoff
    |
    v
save_run                             # reports/training/registry/v###
```

Hàm gộp: `pipeline.run_training_pipeline` (một lần train) và `pipeline.build_split_parts` (feature → nhãn → join → split, dùng chung cho mô hình, baseline luật và tuning).

---

## 2. Feature (`src/propensity/features/`, cột trong `config/features.py`)

175 feature (FS_001), chia nhóm:

| Nhóm | Số cột | Ví dụ |
|---|---|---|
| Core RFM & nhịp mua | 10 | `recency_c`, `tenure_c`, `n_purchase_days_c`, `F_c`, `median_ipt_c`, `cv_ipt_c`, `lapse_ratio_c` |
| Trend | 2 | `recent_ipt_ratio_c`, `overdue_days_c` |
| Window (đếm, tỷ lệ, độ dao động) | 133 | `n_days_{7..180}d_c`, `spend_{d}d_c`, `basket_ratio_14_60_c`, `weekly_frequency_cv_4w_c`, `max_inactive_weeks_c` |
| Extended (giỏ, ngành) | 12 | `median_basket_spend_c`, `perishable_spend_share_c`, `dept_entropy_c`, `n_stores_c` |
| Coupon | 5 | `used_coupon_ever_c`, `days_since_last_coupon_c` |
| Household | 8 | `has_demographic`, `age_ord`, `income_ord`, `household_size`, `hh_comp` |
| Campaign | 5 | `n_campaigns_received_c`, `in_active_campaign_c`, `n_redemptions_c` |

- Cửa sổ ngày: 7, 14, 30, 60, 90, 120, 150, 180, phủ `[cutoff - W, cutoff - 1]`.
- Cửa sổ tuần: 4, 8, 12, 16 tuần và toàn lịch sử, đếm lùi từ cutoff; chỉ dùng số tuần đầy đủ mà hộ đã có.
- Hộ không có hồ sơ nhân khẩu học: các cột hộ để null, `has_demographic = 0`. Mô hình cây tự xử lý null; không có bước điền giá trị (`apply_preprocessor = False`).
- Hậu tố `_c` nghĩa là tính tại cutoff.

---

## 3. Module và hàm

### `rule_based.py`: baseline luật
- `fit_rule(train, config)`: chia train thành nhóm (R, F hoặc ô R×F) và tính tỷ lệ mua mỗi nhóm. Ngưỡng F là quantile của train.
- `predict_rule(model, frame)`: điểm của dòng = tỷ lệ của nhóm nó. Ô R×F có < 30 dòng train lùi về nhóm R, rồi về tỷ lệ chung; giá trị thiếu là một nhóm riêng.
- `run_rule_baselines`: dựng feature một lần, fit và đánh giá R, F, R×F trên cùng split và metric với mô hình.

Không học gì ngoài bảng tỷ lệ

### `model.py`: LightGBM và đánh giá
- `fit_model(train, val, config)`: `LGBMClassifier` fit trên train, early stopping theo `binary_logloss` của val. Trả `TrainedModel` (model + danh sách cột đúng thứ tự).
- `predict_proba(model, frame)`: xác suất lớp 1.
- `evaluate(frame, y_prob)`: ROC-AUC, PR-AUC, log loss, Brier, Precision@10%, Lift@10%, bảng calibration và gains.
- `evaluate_by_cutoff`: cùng metric theo từng cutoff.

### `boosters.py`: XGBoost, CatBoost và dispatch
- `fit_by_type(train, val, config)`: chọn trainer theo `config.model_type` (`lightgbm`, `xgboost`, `catboost`).
- `fit_xgboost`: cây histogram, categorical native, early stopping theo `logloss` của val.
- `fit_catboost`: cây đối xứng; cột `category` được khai báo là categorical của CatBoost.
- `feature_importance`: gain (LightGBM, XGBoost) hoặc `PredictionValuesChange` (CatBoost). Hai thang khác nhau: chỉ so trong cùng một thuật toán.
- `save_model_file`: `model.txt` / `model.json` / `model.cbm`.

Tham số mặc định (`config/modeling.py`), cả ba: learning rate 0.05, tối đa 2,000 cây, early stopping 50 vòng, `random_state = 42`.

| | LightGBM | XGBoost | CatBoost |
|---|---|---|---|
| độ sâu / lá | `num_leaves = 31` | `max_depth = 6` | `depth = 6` |
| điều chuẩn | `min_child_samples = 100`, `reg_lambda = 1.0` | `min_child_weight = 5`, `reg_lambda = 1.0` | `l2_leaf_reg = 3.0`, `random_strength = 1.0` |
| lấy mẫu | `subsample = 0.8`, `colsample_bytree = 0.8` | `subsample = 0.8`, `colsample_bytree = 0.8` | `rsm = 0.8` |

### `search.py` + `optuna_tuning.py`: tuning
- `search.StableTuner`: bộ tuning tổng quát (không import `propensity`). Nhận `fit_fn(params)` và `score_fn(model)`, chạy Optuna (random hoặc TPE), lưu thêm độ dao động của metric qua các nhóm val.
- `optuna_tuning.run_study`: một study / (mô hình, sampler, bộ feature), tên `<model>__<sampler>__<hash>`, lưu trong SQLite `reports/training/optuna.db`. TPE chép các trial random vào làm lịch sử.
- `select_top_trials`: bỏ trial có `val_cutoff_std` quá cao so với median và trial gần trùng.
- `pick_one_se`: trial ít cây nhất trong 1 SE của trial tốt nhất (SE = `val_cutoff_std` / sqrt(số mốc val)).

Kết quả đã chọn: LightGBM trial 23 (23 cây, lr 0.187, `num_leaves = 51`, `min_child_samples = 482`), XGBoost trial 0 (29 cây), CatBoost trial 0 (71 cây). Cả ba đều không tốt hơn tham số mặc định trên test (xem `docs/eval.md`).

`random_search.py` là phiên bản grid ngẫu nhiên cũ (`t001.csv`), không dùng trong notebook hiện tại.

### `feature_selection.py`: lọc tương quan
- `compute_correlation(train)`: |Spearman| của từng feature với nhãn và giữa các feature, chỉ trên train.
- `select_by_correlation(tables, threshold)`: duyệt feature theo |tương quan với nhãn| giảm dần; giữ feature nếu |tương quan| với mọi feature đã giữ < ngưỡng. Cột categorical luôn giữ.
- Ngưỡng 0.95 / 0.90 / 0.85 cho FS_002 / FS_003 / FS_004 (99 / 78 / 61 feature). File: `reports/training/feature_selection/`.

### `shap_analysis.py` + `shap_plots.py`: giải thích
- `shap_values`: TreeSHAP native của từng thư viện (không cần gói `shap`), trên thang log-odds; kiểm tra `base + tổng đóng góp == raw margin` (sai lệch tối đa ≤ 3.5e-06).
- `global_importance`, `group_importance`, `compare_models`: tỷ trọng mean |SHAP| theo feature, theo nhóm, và đối chiếu top-k giữa ba mô hình.
- FS_005 = 20 feature xuất hiện trong top-20 của nhiều mô hình nhất trên FS_004. Danh sách: `reports/training/shap/FS_004/top20_shap_features.json`.

Kết quả trên FS_004 (LightGBM): `n_days_60d_c` chiếm 35.5% tổng mean |SHAP|; top-10 feature 71.5%; nhóm Window 72.2%, Core 15.9%, Household 8.2%, Coupon 0.2%.

### `dataset.py`, `split.py`, `preprocess.py`
- `split.temporal_split`: split theo cột thời gian và mốc biên, kiểm tra cửa sổ nhãn không chồng sang split sau. Không phụ thuộc Dunnhumby.
- `dataset.build_training_frame`, `split_by_cutoff`, `summarize_splits`: bản bọc cho dự án.
- `preprocess.select_model_columns`: tạo `X`, `y`. `fit_preprocessor` / `apply_preprocessor` chưa viết (placeholder).

### `registry.py`: lưu kết quả
- `save_run`: mỗi lần train ghi `v###/` (model, `manifest.json`, predictions, metrics, calibration, gains, metric theo mốc) và một dòng `index.csv`, kèm hash code, config và bộ feature.
- `feature_sets.csv`: đặt tên `FS_###` cho mỗi bộ cột feature, ghi bộ cha.
- `find_runs`, `compare_runs`, `feature_diff`: tra cứu và so sánh run.

### `evaluation.py`: đánh giá theo nhóm
- `baskets_before_cutoff`: số giỏ của hộ có `DAY < cutoff` (không rò nhãn).
- `segment_metrics`: metric theo nhóm số giỏ (1–20, 21–50, 51–100, 101–200, 201+).
- `feature_groups`, `plot_segment_auc`: gán nhóm feature, vẽ ROC-AUC theo nhóm.

---

## 4. Điểm cần nhớ

- Tín hiệu gần như nằm hết ở nhịp mua gần đây (số ngày có mua trong 14 / 60 ngày, độ đều theo tuần). Rút từ 175 xuống 20 feature chỉ mất ≈ 0.001 ROC-AUC.
- Bước nhảy thật là từ luật sang mô hình (+0.022 ROC-AUC so với R×F trên test). Đổi thuật toán, tuning hay bộ feature thay đổi < 0.002, nhỏ hơn độ dao động giữa các mốc (≈ 0.009): không có cơ sở chọn mô hình ML này hơn mô hình kia chỉ dựa vào metric.
- Tuning chọn theo log loss của val và luật 1 SE ưu tiên ít cây, nên mô hình sau TPE nhỏ hơn nhiều (23–71 cây so với 132–358) nhưng không chính xác hơn.
- `apply_preprocessor` đang tắt: nếu thêm mô hình không phải cây (ví dụ hồi quy logistic) cần viết `fit_preprocessor` trên train trước.
- Mô hình đo khả năng dự đoán, không đo tác động. Feature coupon/campaign có SHAP nhỏ và không được hiểu là hiệu quả khuyến mãi.
