from pathlib import Path
import pandas as pd
import numpy as np

from propensity.eda.customer_label_relation import CustomerLabelConfig, build_customer_cutoff_panel
from propensity.features.category import CategoryConfig, merch_lines
from propensity.features.temporal import temporal_features, trend_bin
from propensity.eda.propensity_rates import rf_baseline, join_features
from propensity.eda.outlier_label import (
    outlier_flags,
    outlier_label_impact,
    sensitivity_without,
    excess_with_finer_f,
    flag_overlap,
    fig_outlier_impact,
)
from propensity.viz.slide_style import save_slide

# Load baseline panel as built in prior notebook cells
raw_path = Path("data/raw/Dunnhumby/transaction_data.csv")
df_raw = pd.read_csv(raw_path)
prod = pd.read_csv("data/raw/Dunnhumby/product.csv")

cfg_cust = CustomerLabelConfig()
panel = build_customer_cutoff_panel(df_raw, cfg_cust)
rf = rf_baseline(panel)
panel = rf.panel
cutoffs = sorted(panel["cutoff_day"].unique().tolist())

lines = merch_lines(df_raw, prod, CategoryConfig())
pdays = lines[["household_key", "DAY"]].drop_duplicates()
tf = temporal_features(pdays, cutoffs)
panel = join_features(panel, tf)
panel["ipt_trend_bin"] = trend_bin(panel["recent_ipt_ratio_c"])

print("--- EXECUTING CELL 98 CODE ---")
of = outlier_flags(panel, df_raw, prod, cutoffs)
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
ol_impact = outlier_label_impact(panel, FLAGS)
ol_sens = sensitivity_without(panel, FLAGS)
print("\n--- ol_impact ---")
print(ol_impact.to_string())
print("\n--- ol_sens ---")
print(ol_sens.to_string())

chk = {f: excess_with_finer_f(panel, f) for f in ["flag_heavy_spend", "flag_extreme_freq"]}
ovl = flag_overlap(panel, "flag_extreme_ratio")
print("\n--- chk ---")
print(chk)
print("\n--- ovl ---")
print(ovl)

artifact = tuple(f for f, r in chk.items() if abs(r["excess_10bins"]) < 3)
notes = {f: "do ô F cao nhất chia thô" for f in artifact}
if ovl > 0.8:
    notes["flag_extreme_ratio"] = "trùng nhóm thưa hẳn (S10)"

print("\n--- artifact ---", artifact)
print("--- notes ---", notes)

fig_s15 = fig_outlier_impact(ol_impact, notes=notes, artifact_flags=artifact)
png_path, svg_path = save_slide(fig_s15, "S15_outlier_label")
print(f"\nSaved slide successfully to: {png_path} and {svg_path}")
