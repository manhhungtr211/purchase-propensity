"""Generate visual comparison chart and print summary table for all runs and rules."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from propensity.modeling.registry import list_versions

ROOT = Path.cwd().parent if Path.cwd().name == "scripts" else Path.cwd()
RUNS_DIR = ROOT / "reports" / "training" / "runs"
RULES_DIR = ROOT / "reports" / "training" / "rules"
OUT_IMG = ROOT / "reports" / "training" / "model_comparison.png"


def load_all_metrics() -> pd.DataFrame:
    records = []
    # 1. Rules
    for r in ["r", "f", "rxf"]:
        p = RULES_DIR / r / "metrics.csv"
        if p.is_file():
            df = pd.read_csv(p)
            for _, row in df.iterrows():
                d = row.to_dict()
                d["version"] = f"rule_{r}"
                d["model_name"] = f"Rule: {r.upper()}"
                d["category"] = "Baseline"
                d["n_features"] = 1 if r in ["r", "f"] else 2
                d["pipeline_seconds"] = 1.5
                records.append(d)

    # 2. ML Runs
    for v in list_versions(RUNS_DIR):
        p = RUNS_DIR / v / "metrics.csv"
        m_p = RUNS_DIR / v / "manifest.json"
        if p.is_file() and m_p.is_file():
            m = json.loads(m_p.read_text(encoding="utf-8"))
            cfg = m.get("train_config", {}).get("config", {})
            model_type = cfg.get("model_type", "unknown")
            pipeline_sec = m.get("timing", {}).get("pipeline_seconds", np.nan)
            n_features = m.get("features", {}).get(
                "n_features", len(m.get("features", {}).get("columns", []))
            )
            df = pd.read_csv(p)
            for _, row in df.iterrows():
                d = row.to_dict()
                d["version"] = v
                d["model_name"] = f"{v} ({model_type})"
                d["category"] = "Machine Learning"
                d["n_features"] = n_features
                d["pipeline_seconds"] = pipeline_sec
                records.append(d)

    return pd.DataFrame(records)


def main() -> None:
    all_metrics = load_all_metrics()
    if all_metrics.empty:
        print("Chưa có kết quả run nào trong reports/training.")
        return

    test_df = all_metrics[all_metrics["split"] == "test"].sort_values("roc_auc").copy()

    # Print summary table
    print("\n" + "=" * 90)
    print("BẢNG SO SÁNH KẾT QUẢ TRÊN TẬP TEST (N = 29,993)")
    print("=" * 90)
    cols = [
        "category",
        "model_name",
        "n_features",
        "roc_auc",
        "pr_auc",
        "lift_top",
        "precision_top",
        "log_loss",
        "pipeline_seconds",
    ]
    summary = test_df[cols].rename(
        columns={
            "category": "Nhóm",
            "model_name": "Mô hình",
            "n_features": "Features",
            "roc_auc": "ROC-AUC",
            "pr_auc": "PR-AUC",
            "lift_top": "Lift@Top10%",
            "precision_top": "Prec@Top10%",
            "log_loss": "LogLoss",
            "pipeline_seconds": "Time (s)",
        }
    )
    print(summary.to_string(index=False))
    print("=" * 90)

    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")

    models = test_df["model_name"].tolist()
    y_pos = np.arange(len(models))
    colors = ["#94A3B8" if cat == "Baseline" else "#1E40AF" for cat in test_df["category"]]

    # 1. ROC-AUC
    ax1 = axes[0, 0]
    bars1 = ax1.barh(y_pos, test_df["roc_auc"], color=colors, height=0.6, edgecolor="white")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(models, fontsize=11, fontweight="500")
    ax1.set_xlim(0.70, max(test_df["roc_auc"]) + 0.03)
    ax1.set_title("ROC-AUC (Test set) — Khả năng xếp hạng tổng thể", fontsize=12, fontweight="bold", pad=10)
    rxf_roc = test_df[test_df["model_name"].str.contains("RXF|rxf", case=False)]["roc_auc"].values
    if len(rxf_roc) > 0:
        ax1.axvline(x=rxf_roc[0], color="#DC2626", linestyle="--", linewidth=1.2, label=f"R x F = {rxf_roc[0]:.4f}")
    for bar in bars1:
        w = bar.get_width()
        ax1.text(w + 0.002, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", fontsize=9.5, fontweight="bold")
    ax1.legend(loc="lower right", frameon=True, facecolor="#F8FAFC")
    ax1.grid(axis="x", linestyle=":", alpha=0.6)

    # 2. PR-AUC
    ax2 = axes[0, 1]
    bars2 = ax2.barh(y_pos, test_df["pr_auc"], color=colors, height=0.6, edgecolor="white")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([])
    ax2.set_xlim(0.65, max(test_df["pr_auc"]) + 0.03)
    ax2.set_title("PR-AUC (Test set) — Độ phân tách khách hàng mua", fontsize=12, fontweight="bold", pad=10)
    rxf_pr = test_df[test_df["model_name"].str.contains("RXF|rxf", case=False)]["pr_auc"].values
    if len(rxf_pr) > 0:
        ax2.axvline(x=rxf_pr[0], color="#DC2626", linestyle="--", linewidth=1.2, label=f"R x F = {rxf_pr[0]:.4f}")
    for bar in bars2:
        w = bar.get_width()
        ax2.text(w + 0.002, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", fontsize=9.5, fontweight="bold")
    ax2.legend(loc="lower right", frameon=True, facecolor="#F8FAFC")
    ax2.grid(axis="x", linestyle=":", alpha=0.6)

    # 3. Lift@Top 10%
    ax3 = axes[1, 0]
    bars3 = ax3.barh(y_pos, test_df["lift_top"], color=colors, height=0.6, edgecolor="white")
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(models, fontsize=11, fontweight="500")
    ax3.set_xlim(1.3, max(test_df["lift_top"]) + 0.1)
    ax3.set_title("Lift @ Top 10% (Test set) — Hiệu quả chọn nhóm ưu tiên", fontsize=12, fontweight="bold", pad=10)
    rxf_lift = test_df[test_df["model_name"].str.contains("RXF|rxf", case=False)]["lift_top"].values
    if len(rxf_lift) > 0:
        ax3.axvline(x=rxf_lift[0], color="#DC2626", linestyle="--", linewidth=1.2, label=f"R x F = {rxf_lift[0]:.3f}x")
    for bar in bars3:
        w = bar.get_width()
        ax3.text(w + 0.008, bar.get_y() + bar.get_height() / 2, f"{w:.4f}x", va="center", fontsize=9.5, fontweight="bold")
    ax3.legend(loc="lower right", frameon=True, facecolor="#F8FAFC")
    ax3.grid(axis="x", linestyle=":", alpha=0.6)

    # 4. Log Loss
    ax4 = axes[1, 1]
    bars4 = ax4.barh(y_pos, test_df["log_loss"], color=colors, height=0.6, edgecolor="white")
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels([])
    ax4.set_xlim(0.45, max(test_df["log_loss"]) + 0.04)
    ax4.set_title("Log Loss (Test set) — Độ chuẩn hóa (Thấp hơn là tốt hơn)", fontsize=12, fontweight="bold", pad=10)
    rxf_loss = test_df[test_df["model_name"].str.contains("RXF|rxf", case=False)]["log_loss"].values
    if len(rxf_loss) > 0:
        ax4.axvline(x=rxf_loss[0], color="#DC2626", linestyle="--", linewidth=1.2, label=f"R x F = {rxf_loss[0]:.4f}")
    for bar in bars4:
        w = bar.get_width()
        ax4.text(w + 0.002, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", fontsize=9.5, fontweight="bold")
    ax4.legend(loc="upper right", frameon=True, facecolor="#F8FAFC")
    ax4.grid(axis="x", linestyle=":", alpha=0.6)

    plt.suptitle("So Sánh Hiệu Quả Các Lần Train & Baseline Trên Tập Test (N = 29,993)", fontsize=15, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    OUT_IMG.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_IMG, dpi=200, bbox_inches="tight")
    print(f"\nĐã xuất biểu đồ thành công: {OUT_IMG}")


if __name__ == "__main__":
    main()
