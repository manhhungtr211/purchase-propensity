# Purchase Propensity: dự đoán hộ gia đình có mua trong 7 ngày tới

Dự đoán xác suất một hộ gia đình (household) **mua bất kỳ sản phẩm nào trong 7 ngày tới**, trên dữ liệu bán lẻ Dunnhumby — The Complete Journey (2.500 hộ, 711 ngày giao dịch). Mỗi dòng là một hộ tại một mốc `cutoff_day`; feature chỉ lấy từ giao dịch trước mốc, nhãn lấy từ 7 ngày bắt đầu tại mốc. Mô hình chính là cây tăng cường (LightGBM, XGBoost, CatBoost) trên 175 feature hành vi mua. Mô hình được so với ba baseline không học (Recency, Frequency, R×F), rồi rút gọn dần bằng lọc tương quan và SHAP xuống còn 20 feature. Đánh giá chia theo thời gian, báo cáo theo từng mốc cutoff và theo nhóm khách hàng.

## Cách tiếp cận

- **Bài toán:** phân loại nhị phân. Nhãn = 1 nếu hộ có ít nhất một giao dịch hợp lệ trong `[cutoff_day, cutoff_day + 6]`.
- **Panel:** mốc cutoff từ ngày 140 đến 700, bước 7 ngày (bỏ giai đoạn đầu khi số hộ hoạt động còn đang tăng). Tổng 202.237 dòng hộ × mốc.
- **Feature (175, FS_001):** tính từ giao dịch có `DAY < cutoff_day`. Gồm nhịp mua (recency, tần suất, khoảng cách giữa hai lần mua và độ dao động của nó), cửa sổ gần đây (số ngày/giỏ trong 14, 30, 60… ngày), giỏ hàng và ngành hàng, coupon, campaign, nhân khẩu học (hộ không có hồ sơ có cờ riêng).
- **Baseline:** tra tỷ lệ mua của train theo nhóm Recency (R), Frequency (F) và ô R×F.
- **Mô hình:** LightGBM, XGBoost, CatBoost với tham số mặc định, sau đó tuning random search → TPE (Optuna). Cấu hình được chọn là trial ít cây nhất nằm trong 1 sai số chuẩn của trial tốt nhất trên `val`.
- **Rút gọn feature:** lọc tương quan Spearman trên `train` ở ngưỡng 0.95 / 0.90 / 0.85 (FS_002–FS_004: 99 / 78 / 61 feature). Sau đó lấy 20 feature đồng thuận cao nhất của SHAP trên FS_004 (FS_005).
- **Split theo thời gian:** train cutoff 140–532 (142.267 dòng), val 539–616 (29.977 dòng), test 623–700 (29.993 dòng, 53,4% nhãn 1). `test` không tham gia chọn mô hình hay ngưỡng.
- **Đánh giá:** ROC-AUC, PR-AUC, log loss, Lift@10% (tỷ lệ mua của 10% hộ điểm cao nhất so với tỷ lệ chung). Thêm ROC-AUC theo từng mốc cutoff của test và theo nhóm số giỏ hàng đã có trước mốc (1–20, 21–50, 51–100, 101–200, 201+ giỏ).

## Kết quả (test, seed 42)

| Mô hình | Feature | ROC-AUC | PR-AUC | Log loss | Lift@10% |
|---|---|---|---|---|---|
| Rule R (recency) | — | 0.7491 | 0.7194 | 0.5805 | 1.450 |
| Rule F (frequency) | — | 0.7709 | 0.7530 | 0.5680 | 1.649 |
| Rule R×F | — | 0.8113 | 0.8187 | 0.5280 | 1.734 |
| LightGBM mặc định | 175 | 0.8334 | 0.8562 | 0.4995 | 1.821 |
| XGBoost mặc định | 175 | 0.8337 | 0.8565 | 0.4992 | 1.820 |
| CatBoost mặc định | 175 | 0.8338 | 0.8560 | 0.4992 | 1.820 |
| LightGBM sau TPE | 175 | 0.8328 | 0.8555 | 0.5005 | 1.817 |
| LightGBM, lọc tương quan 0.85 | 61 | 0.8329 | 0.8552 | 0.5004 | 1.818 |
| LightGBM, top-20 SHAP | 20 | 0.8325 | 0.8549 | 0.5008 | 1.819 |

ROC-AUC test theo bộ feature (tham số mặc định):

| Bộ feature | Số feature | LightGBM | XGBoost | CatBoost |
|---|---|---|---|---|
| FS_001 (đầy đủ) | 175 | 0.8334 | 0.8337 | 0.8338 |
| FS_002 (tương quan 0.95) | 99 | 0.8331 | — | — |
| FS_003 (tương quan 0.90) | 78 | 0.8334 | 0.8334 | 0.8332 |
| FS_004 (tương quan 0.85) | 61 | 0.8329 | 0.8327 | 0.8334 |
| FS_005 (top-20 SHAP) | 20 | 0.8325 | 0.8321 | 0.8326 |
| FS_001, sau TPE | 175 | 0.8328 | 0.8331 | 0.8330 |

Đọc kết quả:

- Bước nhảy duy nhất là từ rule sang mô hình: +0,022 ROC-AUC so với R×F, PR-AUC tăng từ 0,819 lên 0,856.
- Sau đó gần như phẳng. Tuning TPE không cải thiện, ba thuật toán chênh nhau dưới 0,001. Rút từ 175 xuống 20 feature chỉ mất khoảng 0,001.
- Số ngày có mua trong 60 ngày gần nhất một mình chiếm khoảng 35% đóng góp SHAP; nhóm feature cửa sổ gần đây chiếm khoảng 72%.
- Kết quả theo từng mốc cutoff và theo nhóm số giỏ hàng nằm ở `notebooks/07_evaluate.ipynb` (mục 5 và 6).

Mọi chênh lệch theo nhóm, tương quan và SHAP chỉ mang tính mô tả, không phải quan hệ nhân quả (nhất là với khuyến mãi và campaign).

## Cấu trúc dự án

| Thư mục / file | Nội dung |
|---|---|
| `docs/` | tài liệu, slide HTML (`index.html`) |
| `notebooks/` | notebook phân tích, chạy theo số thứ tự 01 → 07 |
| `src/` | code lõi (gói `propensity`); notebook chỉ gọi hàm |
| `sample_data/` | dữ liệu mẫu nhỏ (100 hộ) để chạy thử notebook khi chưa có dữ liệu đầy đủ |
| `pyproject.toml` | khai báo gói và các dependency |
| `README.md` | mô tả repo |

Chi tiết `src/` và `notebooks/`:

```
src/propensity/
  config/
    time.py                  cửa sổ dự đoán (H = 7) và lưới cutoff 140…700
    data.py                  tên file, cột và quy tắc của loader
    features.py              danh sách cột feature theo nhóm, tham số cửa sổ
    modeling.py              split train/val/test, preprocess, tham số model
    base.py                  mặc định đọc CSV (token NA)
  data/
    loader.py                dựng và đọc baskets_df, household_day_df; bảng hộ (demographic, campaign, coupon)
    csv.py, purchases.py     đọc CSV theo spec; lọc dòng mua hợp lệ
    schema/                  spec 8 bảng Dunnhumby, suy luận vai trò cột
    overview/                tổng quan bảng: cấu trúc, khóa, độ phủ thời gian, chất lượng, phân phối
    qc/                      biểu đồ QC: thiếu, trùng, outlier, độ phủ entity theo kỳ
  features/
    point_in_time_features.py  175 feature theo từng mốc cutoff, chỉ dùng DAY < cutoff
    point_in_time_labels.py    nhãn mua trong [cutoff, cutoff + H - 1]
    basket.py, category.py, temporal.py  hàm phụ về giỏ hàng, ngành hàng, nhịp mua
  modeling/
    pipeline.py              feature → nhãn → split → train → đánh giá → lưu
    dataset.py, split.py, preprocess.py  dựng bảng train, chia theo thời gian, ma trận model
    rule_based.py            baseline R / F / R×F
    model.py, boosters.py    LightGBM, XGBoost, CatBoost
    optuna_tuning.py, search.py, random_search.py  random search → TPE, chọn theo 1 sai số chuẩn
    feature_selection.py     lọc tương quan trên train
    shap_analysis.py, shap_plots.py  TreeSHAP của model đã lưu, beeswarm, nhóm feature
    registry.py              lưu mỗi lần train thành một version (v001…) và index.csv
    evaluation.py            đánh giá theo nhóm khách hàng (số giỏ trước mốc), biểu đồ ROC-AUC theo nhóm
  eda/
    plot_category_distribution.py, plot_numeric_distribution.py, plot_temporal_distribution.py
                             biểu đồ phân phối dùng chung
    customer_*, category_group_recency*, basket_temporal_plots.py, promotion*.py, univariate_plots.py
                             phân tích hành vi mua và tỷ lệ nhãn theo nhóm
    style.py                 bảng màu và style biểu đồ
notebooks/
  01_data_understanding      cấu trúc 8 bảng, khóa, độ phủ, thiếu, trùng, outlier
  02_dunnhumby_eda           hành vi mua và tỷ lệ mua theo nhóm
  03_baseline                rule R / F / R×F và 3 model mặc định (FS_001)
  04_training                tuning random search → TPE
  05_correlation             lọc tương quan (FS_002–FS_004), train lại, so với FS_001
  06_shap                    SHAP trên FS_004, top-20 (FS_005), train lại
  07_evaluate                so sánh mọi model; theo mốc cutoff; theo nhóm số giỏ hàng
sample_data/
  raw/Dunnhumby/             8 bảng CSV, cùng cột với dữ liệu gốc
  processed/                 baskets_df.parquet, household_day_df.parquet dựng từ raw mẫu
scripts/
  build_deck.py, deck_data.py  dựng slide HTML (docs/index.html) từ kết quả
  build_sample_data.py       cắt sample_data/ từ data/raw/Dunnhumby
tests/                       pytest
```

Không đưa vào git: `data/`, `reports/`, `sample_data/reports/`, `tests/`, `scripts/` (xem `.gitignore`).

## Cài đặt

Python 3.11 trở lên. Dùng [uv](https://docs.astral.sh/uv/):

```powershell
uv sync --extra viz --extra ml --extra dev
```

`ml` gồm LightGBM, XGBoost, CatBoost, scikit-learn và Optuna. Notebook import `propensity` từ gói đã cài, nên chạy notebook bằng kernel của môi trường `.venv` này.

## Dữ liệu mẫu

`sample_data/` là tập con của dữ liệu gốc để chạy thử toàn bộ luồng mà không cần 8 file đầy đủ (khoảng 800 MB):

- 100 hộ, chọn đều 10 hộ trong mỗi nhóm thập phân vị theo số giỏ (có cả hộ mua ít và mua nhiều), giữ toàn bộ lịch sử ngày 1–711 của các hộ đó: 99.205 dòng giao dịch.
- Các bảng khác lọc theo các hộ đó: `product` (22.319 sản phẩm đã mua), `hh_demographic` (29 hộ có hồ sơ), `campaign_table`, `coupon_redempt`, `coupon` (sản phẩm và campaign liên quan); `campaign_desc` giữ đủ 30 campaign.
- `causal_data` chỉ giữ 100 sản phẩm được mua nhiều nhất, tại các cửa hàng của tập mẫu (213.365 dòng).
- `processed/` dựng bằng chính loader của dự án.
- Tổng khoảng 13 MB.

Chạy trên dữ liệu mẫu: trong cell đầu tiên của mỗi notebook, đổi

```python
USE_SAMPLE = True
```

Đường dẫn lấy từ `propensity.config.paths.project_paths(sample=USE_SAMPLE)`. Với dữ liệu mẫu, kết quả train ghi vào `sample_data/reports/training/` nên không lẫn vào registry thật trong `reports/training/`. Con số trên tập mẫu không so được với kết quả ở trên: 100 hộ là quá ít, chỉ dùng để kiểm tra code chạy được.

Dựng lại tập mẫu (cần dữ liệu đầy đủ trong `data/raw/Dunnhumby/`):

```powershell
uv run python scripts/build_sample_data.py --households 100 --seed 42 --causal-products 100
```

## Tái tạo kết quả

Chạy từ thư mục gốc của repo.

| Bước | Lệnh hoặc notebook | Đầu ra |
|---|---|---|
| 1 | Đặt 8 file CSV của Dunnhumby vào `data/raw/Dunnhumby/` (hoặc dùng `sample_data/`, xem mục trên) | |
| 2 | `uv run python -c "from propensity.data import build_and_save_processed_tables as b; b()"` | `data/processed/baskets_df.parquet`, `household_day_df.parquet` |
| 3 | `notebooks/01_data_understanding.ipynb`, `02_dunnhumby_eda.ipynb` (tùy chọn) | biểu đồ EDA |
| 4 | `notebooks/03_baseline.ipynb` | `reports/training/rules/`, registry `v001–v003` |
| 5 | `notebooks/04_training.ipynb` | `reports/training/optuna.db`, bản `best_tpe` |
| 6 | `notebooks/05_correlation.ipynb` | `reports/training/feature_selection/`, FS_002–FS_004 |
| 7 | `notebooks/06_shap.ipynb` | `reports/training/shap/FS_004/`, FS_005 |
| 8 | `notebooks/07_evaluate.ipynb` | bảng so sánh, `reports/training/evaluate/` |
| 9 | `uv run python scripts/build_deck.py` | `docs/index.html` |

Notebook 03–07 đọc và ghi `reports/training/`. Bước nào đã có trong registry thì bỏ qua, nên chạy lại không tạo run trùng.

## Test

```powershell
uv run pytest
```

## Dữ liệu

Dunnhumby — The Complete Journey: 2.500 hộ, khoảng 2,6 triệu dòng giao dịch, kèm sản phẩm, nhân khẩu học (chỉ 801 hộ có hồ sơ), campaign, coupon và trưng bày/quảng cáo. Dữ liệu đầy đủ không đi kèm repo; tải từ Dunnhumby Source Files và tuân theo điều khoản sử dụng của Dunnhumby. `sample_data/` là tập con của dữ liệu này nên cũng chịu cùng điều khoản.

Lưu ý khi dùng dữ liệu:

- Ngày là số tương đối (`DAY` 1–711), không phải ngày lịch.
- `QUANTITY` của xăng đo theo đơn vị khác; không cộng gộp với hàng thường.
- Bảng `coupon.csv` có khoảng 4% dòng trùng hoàn toàn; cần bỏ trùng trước khi join.
