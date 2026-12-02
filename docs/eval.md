# Evaluation protocol (Dunnhumby, purchase propensity 7 ngày)

Áp dụng cho mọi mô hình trong registry (`reports/training/registry/`) và ba baseline luật:
- baseline luật (không học): Recency (R), Frequency (F), R×F — tra tỷ lệ mua của train theo nhóm;
- mô hình: LightGBM, XGBoost, CatBoost, với tham số mặc định và sau tuning, trên các bộ feature FS_001–FS_005.

R×F là baseline chính: mô hình phải thắng nó mới có giá trị. Lựa chọn mô hình, tham số và feature chỉ dùng `train` và `val`; `test` chỉ đọc để báo cáo.

## Data
- **Nguồn:** `data/processed/baskets_df.parquet` và `household_day_df.parquet` (xem `docs/data.md`), cộng `hh_demographic`, `campaign_table`, `campaign_desc`, `coupon_redempt` cho nhóm feature hộ/campaign.
- **Lần mua:** giỏ có ít nhất một dòng `SALES_VALUE > 0`. Giỏ chỉ có xăng vẫn tính.
- **Dòng:** một hộ tại một mốc `cutoff_day` (khóa `household_key`, `cutoff_day`).
- **Nhãn:** `target = 1` nếu hộ có ít nhất một lần mua trong `[cutoff_day, cutoff_day + 6]` (H = 7), ngược lại 0 (`features/point_in_time_labels.py`).
- **Feature:** chỉ dùng ngày `DAY < cutoff_day` (`features/point_in_time_features.py`). Nhân khẩu học không có ngày nên coi như biết trước mọi mốc.
- **Hộ đủ điều kiện:** ngày mua đầu tiên `< cutoff_day`.
- **Không dùng làm input:** `household_key`, `cutoff_day`, `target`, `split` (`PreprocessConfig.exclude_columns`).

## Lưới cutoff và split (`config/time.py`, `config/modeling.py`, `modeling/split.py`)
- **Lưới:** cutoff 140, 147, …, 700 (bước 7, 81 mốc). Bỏ giai đoạn đầu khi số hộ hoạt động còn tăng; mốc cuối 700 có cửa sổ nhãn 700–706 nằm trọn trong dữ liệu (ngày cuối 711).
- **Split theo mốc, không xáo ngẫu nhiên:**
  - train: cutoff ≤ 532;
  - val: 532 < cutoff ≤ 616;
  - test: cutoff > 616 (623–700).
- **Không chồng nhãn:** cửa sổ nhãn của mốc cuối mỗi split (532 → 532–538, 616 → 616–622) kết thúc trước mốc đầu của split sau; `SplitConfig` kiểm tra điều này.
- **Số dòng** (`registry/v001/split_summary.csv`):

  | Split | Dòng | Hộ | Mốc | Cutoff | Tỷ lệ nhãn 1 |
  |---|---|---|---|---|---|
  | train | 142,267 | 2,498 | 57 | 140–532 | 52.87% |
  | val | 29,977 | 2,499 | 12 | 539–616 | 53.96% |
  | test | 29,993 | 2,500 | 12 | 623–700 | 53.41% |

- **Cùng một hộ xuất hiện ở cả ba split** (ở các mốc khác nhau). Split theo thời gian, không theo hộ: câu hỏi là dự đoán tuần tới của khách hiện có, không phải khách mới.
- **Fit trên train duy nhất:** bảng tỷ lệ của baseline luật, ngưỡng tần suất (quantile), lọc tương quan feature.

## Metric (`modeling/model.py`, `modeling/search.py::binary_metrics`)
- **Đơn vị:** dòng hộ × mốc; báo cáo trên cả split và theo từng mốc.
- **ROC-AUC** (chính): khả năng xếp hộ sẽ mua trên hộ không mua.
- **PR-AUC**, **log loss**, **Brier**: chất lượng xác suất.
- **Precision@10%** và **Lift@10%** = tỷ lệ mua của 10% dòng điểm cao nhất / tỷ lệ mua chung của split. Lift tối đa ≈ 1 / 0.534 ≈ 1.87 trên test.
- **Bảng phụ:** calibration 10 bin, gains theo decile (`calibration.csv`, `gains.csv` trong mỗi run).
- **Theo mốc:** `evaluate_by_cutoff` cho cùng các metric trên từng cutoff (`metrics_by_cutoff.csv`); ROC-AUC là NaN nếu một mốc chỉ có một lớp.
- **Theo nhóm khách:** `modeling/evaluation.py::segment_metrics` trên test, nhóm theo số giỏ hộ có trước mốc (chỉ ngày `< cutoff`): 1–20, 21–50, 51–100, 101–200, 201+ giỏ.

## Baseline luật (`modeling/rule_based.py`)
- **R:** nhóm theo `recency_c` (số ngày từ lần mua cuối), mép 1, 2, 3, 5, 7, 10, 14, 21, 30, 45, 60, 90, 120, 180 ngày; nhóm cuối là > 180.
- **F:** nhóm theo `F_c` (số ngày mua / tuần), 5 nhóm theo quantile của train.
- **R×F:** ô R × F; ô có < 30 dòng train lùi về nhóm R, rồi về tỷ lệ chung.
- **Điểm của một dòng** = tỷ lệ mua của train trong nhóm của nó; dùng làm cả điểm xếp hạng lẫn xác suất.
- Kết quả: `reports/training/rules/{r,f,rxf}/`.

## Huấn luyện, early stopping và chọn tham số (`config/modeling.py`, `modeling/optuna_tuning.py`)
- **Huấn luyện:** fit trên train, early stopping trên log loss của val (50 vòng, tối đa 2,000 cây), `random_state = 42`, khôi phục số cây tốt nhất.
- **Tuning:** Optuna random search rồi TPE (TPE nạp lại các trial random làm lịch sử). Số trial random / TPE: LightGBM 30 / 30, XGBoost 20 / 20, CatBoost 10 / 10. Lưu trong `reports/training/optuna.db`, chạy lại không tạo trial trùng.
- **Metric chọn:** log loss trên val. Mỗi trial lưu thêm độ lệch chuẩn của metric qua 12 mốc val (`val_cutoff_std`).
- **Chọn trial:** bỏ trial không ổn định (std quá cao so với median) và trial gần trùng; rồi lấy trial **ít cây nhất** nằm trong 1 sai số chuẩn của trial tốt nhất, SE = `val_cutoff_std` / sqrt(12).
- **Lọc tương quan:** Spearman trên train, ngưỡng 0.95 / 0.90 / 0.85 (FS_002 / FS_003 / FS_004). Xét feature theo |tương quan với nhãn| giảm dần, chỉ giữ feature có |tương quan| với mọi feature đã giữ dưới ngưỡng.
- **SHAP top-20 (FS_005):** TreeSHAP trên 20,004 dòng val (đều theo mốc) của ba mô hình FS_004 mặc định; lấy 20 feature có mặt trong top-20 của nhiều mô hình nhất, hòa thì theo hạng trung bình.
- **Test** chỉ đọc sau khi mọi lựa chọn đã cố định. Không train lại trên train + val.

## Kết quả test (seed 42)

| Mô hình | Feature | ROC-AUC | PR-AUC | Log loss | Lift@10% |
|---|---|---|---|---|---|
| Rule R | — | 0.7491 | 0.7194 | 0.5805 | 1.450 |
| Rule F | — | 0.7709 | 0.7530 | 0.5680 | 1.649 |
| Rule R×F | — | 0.8113 | 0.8187 | 0.5280 | 1.734 |
| LightGBM mặc định (v001) | 175 | 0.8334 | 0.8562 | 0.4995 | 1.821 |
| XGBoost mặc định (v002) | 175 | 0.8337 | 0.8565 | 0.4992 | 1.820 |
| CatBoost mặc định (v003) | 175 | 0.8338 | 0.8560 | 0.4992 | 1.820 |
| LightGBM sau TPE (v004) | 175 | 0.8328 | 0.8555 | 0.5005 | 1.817 |
| LightGBM, tương quan 0.85 (v015) | 61 | 0.8329 | 0.8552 | 0.5004 | 1.818 |
| LightGBM, top-20 SHAP (v021) | 20 | 0.8325 | 0.8549 | 0.5008 | 1.819 |

- **Theo mốc test** (12 mốc, notebook 07 mục 5): ROC-AUC của LightGBM top-20 SHAP thắng R×F ở 12/12 mốc, chênh +0.0105 đến +0.0300 (trung bình +0.0211). Mọi mô hình cùng chạm đáy ở mốc 693 (tỷ lệ mua 49.2%), không thấy suy giảm dần về cuối test. Độ lệch chuẩn ROC-AUC qua mốc ≈ 0.009 cho mọi mô hình.
- **Theo nhóm số giỏ:** code đã có (notebook 07 mục 6, ghi `reports/training/evaluate/segment_baskets_test.csv`) nhưng chưa có kết quả chạy trong repo: **UNVERIFIED**.

## Báo cáo
- Mỗi lần train là một version `v###` trong `reports/training/registry/` với `manifest.json` (config, feature, hash code/dữ liệu, metric) và một dòng trong `index.csv`; không sửa tay.
- Bộ feature có tên `FS_###` trong `feature_sets.csv`, kèm bộ cha và cách chọn.
- Mỗi bảng ghi rõ split, bộ feature và seed.
- **Giới hạn, nêu cùng mọi kết quả:**
  - một bộ dữ liệu, offline, một seed (42); chưa có khoảng tin cậy hay bootstrap cho chênh lệch giữa mô hình;
  - chênh lệch giữa các mô hình ML (< 0.002 ROC-AUC) nhỏ hơn độ dao động giữa các mốc (≈ 0.009), nên không xếp hạng được chúng;
  - val (cutoff 539–616) và test (623–700) là các giai đoạn khác nhau;
  - `DAY` là ngày tương đối, không kiểm tra được mùa vụ theo lịch;
  - SHAP, tương quan và chênh lệch theo nhóm chỉ là mô tả, không phải nhân quả (nhất là coupon, campaign).
