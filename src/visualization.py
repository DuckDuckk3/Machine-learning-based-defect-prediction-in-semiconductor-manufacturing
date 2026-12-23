from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve


def apply_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "serif",
            "font.serif": ["Noto Serif", "DejaVu Serif", "Times New Roman"],
            "axes.edgecolor": "#222222",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E5E7EB",
            "grid.linewidth": 0.6,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
        }
    )


def plot_class_distribution(y: pd.Series, out_path: Path) -> None:
    apply_plot_style()
    counts = y.value_counts().sort_index()
    labels = ["PASS (0)", "FAIL (1)"]
    values = [int(counts.get(0, 0)), int(counts.get(1, 0))]
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    bars = ax.bar(labels, values, color=["#1F4E79", "#C0392B"], edgecolor="#111111", linewidth=0.6)
    for bar, val in zip(bars, values):
        pct = val / sum(values) * 100.0
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(values) * 0.02,
            f"{val} ({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylabel("Number of Observations")
    ax.set_title("SECOM Class Distribution")
    ax.set_ylim(0, max(values) * 1.15)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_missingness_distribution(missing_frac: pd.Series, out_path: Path) -> None:
    apply_plot_style()
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    ax.hist(missing_frac.values * 100.0, bins=25, color="#2C6E91", edgecolor="white")
    for thresh in [20, 40, 50]:
        ax.axvline(thresh, color="#C0392B", linestyle="--", linewidth=1.0, label=f"{thresh}% threshold")
    ax.set_xlabel("Missing Values per Feature (%)")
    ax.set_ylabel("Number of Features")
    ax.set_title("Missing-Value Distribution Across Raw Sensors")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_feature_distributions(X: pd.DataFrame, feature_names: List[str], out_path: Path) -> None:
    apply_plot_style()
    cols = feature_names[:6]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.8))
    for ax, col in zip(axes.ravel(), cols):
        vals = X[col].dropna().to_numpy()
        ax.hist(vals, bins=30, color="#3B6978", edgecolor="white")
        ax.set_title(col)
        ax.set_ylabel("Count")
    for ax in axes.ravel()[len(cols):]:
        ax.axis("off")
    fig.suptitle("Sample Sensor Distributions (Highest Variance)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_correlation_heatmap(X: pd.DataFrame, feature_names: List[str], out_path: Path) -> None:
    apply_plot_style()
    subset = X[feature_names].corr()
    fig, ax = plt.subplots(figsize=(8.0, 6.8))
    sns.heatmap(
        subset,
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title(f"Correlation Matrix (Top {len(feature_names)} High-Variance Features)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_temporal_fail_rate(y: pd.Series, timestamps: pd.Series, out_path: Path) -> None:
    apply_plot_style()
    df = pd.DataFrame({"timestamp": timestamps, "fail": y}).dropna()
    weekly = df.set_index("timestamp").resample("W")["fail"].agg(["count", "sum", "mean"])
    weekly = weekly[weekly["count"] > 0]
    fig, ax1 = plt.subplots(figsize=(8.5, 4.2))
    ax1.bar(weekly.index, weekly["count"], width=5, color="#D1DCE5", edgecolor="#7F8C8D", label="Units produced")
    ax1.set_ylabel("Weekly Units")
    ax2 = ax1.twinx()
    ax2.plot(weekly.index, weekly["mean"] * 100.0, color="#C0392B", marker="o", linewidth=1.8, label="Fail rate (%)")
    ax2.axhline(y.mean() * 100.0, color="#444444", linestyle="--", linewidth=1.0, label="Overall fail rate")
    ax2.set_ylabel("Fail Rate (%)")
    ax1.set_title("Weekly Production Volume and Fail Rate Over Time")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", frameon=True)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_roc_pr_curves(
    y_true: np.ndarray,
    model_probs: Dict[str, np.ndarray],
    title_prefix: str,
    out_path: Path,
) -> None:
    apply_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3))
    base_rate = float(np.mean(y_true))
    for name, probs in model_probs.items():
        if len(np.unique(y_true)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true, probs)
        roc_val = roc_auc_score(y_true, probs)
        axes[0].plot(fpr, tpr, linewidth=1.6, label=f"{name} (AUC={roc_val:.3f})")

        prec, rec, _ = precision_recall_curve(y_true, probs)
        ap_val = average_precision_score(y_true, probs)
        axes[1].plot(rec, prec, linewidth=1.6, label=f"{name} (AP={ap_val:.3f})")

    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#666666", linewidth=1.0)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title(f"{title_prefix} — ROC Curves")
    axes[0].legend(loc="lower right", frameon=True)

    axes[1].axhline(base_rate, linestyle="--", color="#666666", linewidth=1.0, label=f"Base rate ({base_rate:.3f})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title(f"{title_prefix} — Precision-Recall Curves")
    axes[1].legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_rolling_origin_auc(block_df: pd.DataFrame, out_path: Path) -> None:
    apply_plot_style()
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    for model_name, grp in block_df.groupby("model"):
        grp_sorted = grp.sort_values("block")
        mean_auc = grp_sorted["roc_auc"].mean()
        ax.plot(
            grp_sorted["block_label"],
            grp_sorted["roc_auc"],
            marker="o",
            linewidth=1.8,
            label=f"{model_name} (mean={mean_auc:.3f})",
        )
    ax.axhline(0.5, linestyle="--", color="#444444", linewidth=1.0, label="Chance (0.50)")
    ax.set_ylabel("ROC-AUC")
    ax.set_ylim(0.15, 0.95)
    ax.set_title("Rolling-Origin Temporal Evaluation (Development Window)")
    ax.legend(frameon=True)
    plt.setp(ax.get_xticklabels(), rotation=18, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_confusion_matrix_grid(
    matrices: List[Tuple[str, np.ndarray]],
    out_path: Path,
) -> None:
    apply_plot_style()
    n = len(matrices)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.3))
    if n == 1:
        axes = [axes]
    for ax, (title, cm) in zip(axes, matrices):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred PASS", "Pred FAIL"],
            yticklabels=["True PASS", "True FAIL"],
            ax=ax,
        )
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_bar_importance(
    names: List[str],
    values: np.ndarray,
    title: str,
    xlabel: str,
    out_path: Path,
    top_n: int = 15,
) -> None:
    apply_plot_style()
    order = np.argsort(values)[::-1][:top_n][::-1]
    sel_names = [names[i] for i in order]
    sel_vals = values[order]
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.barh(sel_names, sel_vals, color="#1F4E79", edgecolor="#111111", linewidth=0.5)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_feature_selection_curve(fs_df: pd.DataFrame, out_path: Path) -> None:
    apply_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2))
    for model_name, grp in fs_df.groupby("model"):
        g = grp.sort_values("n_features")
        axes[0].plot(g["n_features"], g["pr_auc"], marker="o", linewidth=1.6, label=model_name)
        axes[1].plot(g["n_features"], g["roc_auc"], marker="o", linewidth=1.6, label=model_name)
    axes[0].set_xlabel("Number of Retained Features")
    axes[0].set_ylabel("PR-AUC (Average Precision)")
    axes[0].set_title("Validation PR-AUC vs Feature Count")
    axes[0].legend(frameon=True)
    axes[1].set_xlabel("Number of Retained Features")
    axes[1].set_ylabel("ROC-AUC")
    axes[1].set_title("Validation ROC-AUC vs Feature Count")
    axes[1].legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_temporal_shift_summary(drift_df: pd.DataFrame, out_path: Path, top_n: int = 15) -> None:
    apply_plot_style()
    top = drift_df.sort_values("psi", ascending=False).head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    colors = ["#C0392B" if v >= 0.25 else "#2C6E91" for v in top["psi"]]
    ax.barh(top["feature"], top["psi"], color=colors, edgecolor="#111111", linewidth=0.4)
    ax.axvline(0.25, linestyle="--", color="#222222", linewidth=1.0, label="PSI = 0.25 (material drift)")
    ax.set_xlabel("Population Stability Index (PSI)")
    ax.set_title(f"Top {top_n} Sensors by Train-to-Test Distribution Shift (PSI)")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)