import time
import pandas as pd
from propensity.eda.customer_label_relation import build_customer_cutoff_panel
from propensity.features.category import CategoryConfig, merch_lines
from propensity.features.temporal import temporal_features, trend_bin
from propensity.features.basket import basket_features, basket_table, day_basket_table
from propensity.eda.propensity_rates import rf_baseline, join_features
from propensity.eda.outlier_label import (
    outlier_flags,
    outlier_label_impact,
    sensitivity_without,
    fig_outlier_impact,
)
from propensity.viz.slide_style import save_slide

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

print("3. Computing outlier_flags...", flush=True)
of = outlier_flags(panel, tx, prod, cutoffs)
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

print("4. Computing outlier_label_impact...", flush=True)
ol_impact = outlier_label_impact(panel, FLAGS)
print(ol_impact[["flag", "n_rows", "pct_rows", "observed", "expected", "excess_pp", "verdict"]].to_string())

print("5. Computing sensitivity_without...", flush=True)
ol_sens = sensitivity_without(panel, FLAGS)
print(ol_sens[["flag", "removed_rows", "removed_pct", "diff_observed_pp", "diff_expected_pp", "diff_excess_pp"]].to_string())

print("6. Plotting fig_outlier_impact...", flush=True)
fig_s15 = fig_outlier_impact(ol_impact)
png, svg = save_slide(fig_s15, "S15_outlier_label")
print(f"Saved: {png} and {svg}")
print(f"Total time: {time.time()-t0:.1f}s")
