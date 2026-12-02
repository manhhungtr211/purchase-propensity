# Data Card — Dunnhumby The Complete Journey

- **Domain:** bán lẻ thực phẩm (grocery), giao dịch theo hộ gia đình.
- **Nguồn:** Dunnhumby Source Files — *The Complete Journey*. Dữ liệu đầy đủ không đi kèm repo.
- **Điều khoản:** dùng theo điều khoản sử dụng của Dunnhumby tại thời điểm tải. Repo không cấp lại quyền nào trên dữ liệu; `sample_data/` là tập con nên chịu cùng điều khoản. Quyền dùng thương mại: chưa kiểm tra, coi như chỉ dùng cho nghiên cứu/học tập.
- **Vị trí:** `data/raw/Dunnhumby/` (đầy đủ, không đưa vào git), `sample_data/raw/Dunnhumby/` (100 hộ).
- **Bảng đã xử lý:** `data/processed/baskets_df.parquet`
- **Notebook:** `notebooks/01_data_understanding.ipynb` (cấu trúc, khóa, chất lượng), `notebooks/02_dunnhumby_eda.ipynb` (hành vi mua, tỷ lệ nhãn theo nhóm).
- **Nguồn số liệu bên dưới:** `data/processed/data_overview/*.csv`, `data/processed/data_quality/*.csv` (xuất từ `propensity.data.overview` / `propensity.data.qc`) và một lần đọc trực tiếp hai file parquet đã xử lý. Mọi số đếm là trên toàn bộ dữ liệu, không lấy mẫu.

## Files (8 bảng gốc)

| file | size | rows | cols | grain |
|---|---|---|---|---|
| transaction_data.csv | 141,742,346 B | 2,595,732 | 12 | BASKET_ID + PRODUCT_ID |
| causal_data.csv | 695,858,427 B | 36,786,524 | 5 | PRODUCT_ID + STORE_ID + WEEK_NO |
| product.csv | 6,429,896 B | 92,353 | 7 | PRODUCT_ID |
| coupon.csv | 2,822,804 B | 124,548 | 3 | COUPON_UPC + PRODUCT_ID + CAMPAIGN |
| hh_demographic.csv | 44,349 B | 801 | 8 | household_key |
| campaign_table.csv | 95,874 B | 7,208 | 3 | CAMPAIGN + household_key |
| coupon_redempt.csv | 54,108 B | 2,318 | 4 | household_key + DAY + COUPON_UPC + CAMPAIGN |
| campaign_desc.csv | 540 B | 30 | 4 | CAMPAIGN |

## Schema chính

`transaction_data`: `household_key`, `BASKET_ID`, `DAY`, `PRODUCT_ID`, `QUANTITY`, `SALES_VALUE`, `STORE_ID`, `RETAIL_DISC`, `TRANS_TIME`, `WEEK_NO`, `COUPON_DISC`, `COUPON_MATCH_DISC`.

- `product`: `PRODUCT_ID`, `MANUFACTURER`, `DEPARTMENT`, `BRAND`, `COMMODITY_DESC`, `SUB_COMMODITY_DESC`, `CURR_SIZE_OF_PRODUCT`.
- `hh_demographic`: `household_key` + 7 thuộc tính dạng nhãn (`AGE_DESC`, `MARITAL_STATUS_CODE`, `INCOME_DESC`, `HOMEOWNER_DESC`, `HH_COMP_DESC`, `HOUSEHOLD_SIZE_DESC`, `KID_CATEGORY_DESC`). Không có ngày; coi như biết trước mọi cutoff.
- `campaign_desc`: `CAMPAIGN`, `DESCRIPTION` (3 loại), `START_DAY`, `END_DAY`.
- `causal_data`: `PRODUCT_ID`, `STORE_ID`, `WEEK_NO`, `display`, `mailer`.
- Spec đầy đủ (kiểu, vai trò cột): `src/propensity/data/schema/dunnhumby.py`.

## Verified stats (bảng gốc)

- **Thời gian:** `DAY` 1–711 (711 ngày, là chỉ số tương đối, không phải ngày lịch); `WEEK_NO` 1–102; `TRANS_TIME` HHMM 0000–2359, không có giờ sai định dạng. Campaign chạy từ ngày 224 đến 719.
- **Thực thể trong transaction:** 2,500 hộ, 276,484 giỏ, 92,339 sản phẩm, 582 cửa hàng.
- **Thiếu:** 0 ô null ở cả 8 bảng (sau khi coi các token rỗng/`NA`/`null`... là thiếu). 15 sản phẩm có ngành hàng rỗng.
- **Trùng:**
  - `transaction`: không trùng khóa (BASKET_ID, PRODUCT_ID).
  - `coupon`: 5,164 dòng trùng hoàn toàn (4.15%), 1,824 nhóm khóa trùng, tối đa 19 dòng/khóa. Bỏ trùng trước khi join.
  - `causal`: 15,245 dòng thừa trên khóa (PRODUCT_ID, STORE_ID, WEEK_NO), tối đa 2 dòng/khóa.
- **Toàn vẹn tham chiếu:** không có khóa ngoại lỗi (sản phẩm trong transaction/coupon đều có trong `product`; campaign, redemption đều khớp). 1,699 / 2,500 hộ (68.0%) **không có hồ sơ nhân khẩu học**; chỉ 801 hộ có.
- **Quy tắc giao dịch (cần xem lại, không phải lỗi):**

  | rule | rows | share |
  |---|---|---|
  | discount lớn hơn sales | 80,888 | 3.12% |
  | `QUANTITY == 0` | 14,466 | 0.56% |
  | `QUANTITY > 0` nhưng `SALES_VALUE == 0` | 4,451 | 0.17% |
  | `QUANTITY == 0` nhưng `SALES_VALUE != 0` | 67 | 0.003% |
  | trường discount mang dấu dương | 36 | 0.001% |
  | `QUANTITY` hoặc `SALES_VALUE` âm (trả hàng) | 0 | 0 |

- **Xăng:** dòng xăng (`DEPARTMENT = KIOSK-GAS`, `COMMODITY_DESC = FUEL` hoặc `SUB_COMMODITY_DESC = GASOLINE-REG UNLEADED`) ghi `QUANTITY` theo phần nghìn gallon, không cùng đơn vị với hàng thường. Không cộng gộp số lượng xăng với số lượng món.

## Prediction framing

- **Đơn vị dự đoán:** hộ × mốc `cutoff_day`. Câu hỏi: hộ có mua **bất kỳ thứ gì** trong 7 ngày `[cutoff_day, cutoff_day + 6]` không. Không dự đoán ngành hàng cụ thể.
- **Giao dịch hợp lệ:** dòng có `SALES_VALUE > 0` (`propensity.data.purchases.valid_purchase_lines`). Dòng 0 đồng (quà tặng) bị loại; trong dữ liệu không có dòng âm. Giỏ chỉ có xăng vẫn là một lần mua hợp lệ.
- **Hộ đủ điều kiện ở một cutoff:** ngày mua đầu tiên `< cutoff_day`. Hộ chưa từng mua trước mốc không có dòng.
- Chi tiết lưới cutoff, split và metric: `docs/eval.md`.

## Cleaned data (bảng đã xử lý)

Nguồn: `propensity.data.loader.build_baskets_and_household_days` (`src/propensity/data/loader.py`), quy tắc trong `src/propensity/config/data.py`.

- **`baskets_df`** (một dòng / giỏ hợp lệ): 275,542 giỏ (gốc 276,484; 942 giỏ chỉ có dòng `SALES_VALUE <= 0` bị bỏ), 2,500 hộ, `DAY` 1–711. Cột: `household_key`, `BASKET_ID`, `DAY`, `STORE_ID`, `inter_shopping_day_gap`, `basket_spend`, `basket_items`, `n_departments`, `has_perishable`, `perishable_spend`, `private_spend`, `is_gas_only`, `used_coupon`, `coupon_discount`.
  - `basket_items`: mỗi dòng xăng tính là 1 món (một lần đổ xăng), không dùng `QUANTITY` của xăng.
  - `private_spend`: thương hiệu `Private`, không tính xăng.
  - `has_perishable`: giỏ có ít nhất một dòng thuộc 14 ngành tươi sống (PRODUCE, MEAT, DELI, SEAFOOD, ...).
- **`household_day_df`** (hộ × ngày × ngành hàng): 639,477 dòng.
- **Phân phối giỏ:**
  - chi tiêu/giỏ: median 17.18, p90 70.79, p99 174.25, max 961.49;
  - số món/giỏ: median 6, p90 32, p99 79, max 350;
  - số ngành/giỏ: median 2, p90 5, max 11;
  - giỏ chỉ có xăng 8.70%; giỏ dùng coupon 5.01%.
- **Số ngày có mua / hộ** (cả 711 ngày): median 70, p10 17, p90 189, min 1, max 521.
- **Ngày mua đầu tiên / hộ:** median 69, p99 118; 12 hộ mua lần đầu từ ngày 140 trở đi (vào panel muộn).
- **Panel huấn luyện** (cutoff 140–700, bước 7): 202,237 dòng hộ × mốc; tỷ lệ nhãn 1 là 52.9% (train), 54.0% (val), 53.4% (test).

## Lưu ý 

- Ngày là chỉ số tương đối; mọi phân tích mùa vụ chỉ theo ngày trong tuần / tuần thứ, không theo tháng lịch.
- 68% hộ không có nhân khẩu học: feature nhân khẩu học để null kèm cờ `has_demographic`, không điền giá trị.
- `causal_data` (trưng bày, mailer) ở mức sản phẩm × cửa hàng × tuần, không gắn với hộ; hiện không dùng làm feature.
- Coupon và campaign chỉ cho thấy liên hệ mô tả, không phải tác động nhân quả.
- Outlier (giỏ rất lớn, hộ mua rất nhiều) được giữ nguyên; không cắt bỏ.
