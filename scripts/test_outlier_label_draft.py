import time
import numpy as np
import pandas as pd

from propensity.eda.customer_label_relation import build_customer_cutoff_panel
from propensity.features.category import CategoryConfig, merch_lines
from propensity.features.temporal import temporal_features, trend_bin
from propensity.features.basket import basket_features, basket_table, day_basket_table
from propensity.eda.propensity_rates import rf_baseline, join_features, asof_aggregate

t0 = time.time()
print("1. Loading raw tables...", flush=True)
tx = pd.read_csv("data/raw/Dunnhumby/transaction_data.csv")
prod = pd.read_csv("data/raw/Dunnhumby/product.csv")

cat_cfg = CategoryConfig()
lines = merch_lines(tx, prod, cat_cfg)

print("2. Building customer panel...", flush=True)
panel = build_customer_cutoff_panel(tx)
base_rf = rf_baseline(panel)
panel["expected_rf"] = base_rf.panel["expected_rf"]
cutoffs = sorted(panel["cutoff_day"].unique().tolist())

pdays = lines[["household_key", "DAY"]].drop_duplicates()
tf = temporal_features(pdays, cutoffs)
panel = join_features(panel, tf)
panel["ipt_trend_bin"] = trend_bin(panel["recent_ipt_ratio_c"])

baskets = basket_table(lines)
day_tbl = day_basket_table(baskets, lines=lines)
bf = basket_features(day_tbl, cutoffs)
panel = join_features(panel, bf)

print(f"Panel ready: {len(panel)} rows in {time.time()-t0:.1f}s", flush=True)

# Test Modified Z-score helper
def modified_z_score(series: pd.Series) -> pd.Series:
    clean = series.dropna()
    if len(clean) == 0:
        return pd.Series(0.0, index=series.index)
    med = float(clean.median())
    mad = float((clean - med).abs().median())
    if mad == 0.0 or np.isnan(mad):
        return pd.Series(0.0, index=series.index)
    res = 0.6745 * (series - med) / mad
    return res.fillna(0.0)

# Flag 1: heavy spend
z_spend = modified_z_score(panel["spend_per_trip"])
f_heavy_spend = (z_spend > 3.5).astype(int)

# Flag 2: extreme basket
z_basket = modified_z_score(panel["median_products_per_day_c"])
f_extreme_basket = (z_basket > 3.5).astype(int)

# Flag 3: extreme freq
z_freq = modified_z_score(panel["F_c"])
f_extreme_freq = (z_freq > 3.5).astype(int)

# Flag 6: extreme ratio
z_ratio = modified_z_score(panel["recent_ipt_ratio_c"])
f_extreme_ratio = ((z_ratio > 3.5) & panel["recent_ipt_ratio_c"].notna()).astype(int)

# Flag 7: no trend
f_no_trend = panel["recent_ipt_ratio_c"].isna().astype(int)

# Flag 4: fuel mostly (3 out of 4 days only kiosk gas)
# Merge tx with prod to get DEPARTMENT
tx_prod = tx.merge(prod[["PRODUCT_ID", "DEPARTMENT"]], on="PRODUCT_ID", how="left")
valid_tx = tx_prod[tx_prod["SALES_VALUE"] > 0].copy()
valid_tx["non_gas"] = (valid_tx["DEPARTMENT"] != "KIOSK-GAS").astype(int)
day_gas = valid_tx.groupby(["household_key", "DAY"], as_index=False)["non_gas"].max()
day_gas["is_gas_only"] = (day_gas["non_gas"] == 0).astype(int)

# as-of aggregate fuel mostly
def fuel_agg(sub: pd.DataFrame) -> pd.DataFrame:
    if sub.empty:
        return pd.DataFrame(columns=["household_key", "flag_fuel_mostly"])
    grp = sub.groupby("household_key", as_index=False).agg(
        n_days=("is_gas_only", "count"),
        n_gas_days=("is_gas_only", "sum"),
    )
    grp["flag_fuel_mostly"] = ((grp["n_days"] > 0) & ((grp["n_gas_days"] / grp["n_days"]) >= 0.75)).astype(int)
    return grp[["household_key", "flag_fuel_mostly"]]

fuel_flags = asof_aggregate(day_gas, cutoffs, agg_fn=fuel_agg)
panel_fuel = panel[["household_key", "cutoff_day"]].merge(fuel_flags, on=["household_key", "cutoff_day"], how="left")
f_fuel_mostly = panel_fuel["flag_fuel_mostly"].fillna(0).astype(int)

# Flag 5: many returns
returns_tx = tx[(tx["SALES_VALUE"] < 0) | (tx["QUANTITY"] < 0)]
if len(returns_tx) == 0:
    f_many_returns = pd.Series(0, index=panel.index, dtype=int)
else:
    # aggregate returns count as-of cutoff
    pass

flags_df = pd.DataFrame({
    "flag_heavy_spend": f_heavy_spend,
    "flag_extreme_basket": f_extreme_basket,
    "flag_extreme_freq": f_extreme_freq,
    "flag_fuel_mostly": f_fuel_mostly,
    "flag_many_returns": f_many_returns,
    "flag_extreme_ratio": f_extreme_ratio,
    "flag_no_trend": f_no_trend,
})

print("Flags summary:")
for col in flags_df.columns:
    count = flags_df[col].sum()
    pct = count / len(flags_df) * 100
    print(f"  {col}: {count:,} rows ({pct:.2f}%)")
