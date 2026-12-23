import json
from typing import Dict

import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, NEAR_CONSTANT_DOMINANCE, TABLES_DIR
from src.visualization import (
    plot_class_distribution,
    plot_correlation_heatmap,
    plot_feature_distributions,
    plot_missingness_distribution,
    plot_temporal_fail_rate,
)


def run_stage1_eda(X: pd.DataFrame, y: pd.Series, timestamps: pd.Series, metadata: Dict) -> Dict:
    missing_counts = X.isna().sum()
    missing_frac = missing_counts / len(X)
    row_missing = X.isna().sum(axis=1)

    nunique_non_null = X.nunique(dropna=True)
    variances = X.var(axis=0, skipna=True)
    constant_features = X.columns[nunique_non_null <= 1].tolist()

    near_constant_features = []
    for col in X.columns:
        vals = X[col].dropna()
        if len(vals) == 0:
            continue
        top_freq = float(vals.value_counts(normalize=True).iloc[0])
        if 1 < vals.nunique() and top_freq >= NEAR_CONSTANT_DOMINANCE:
            near_constant_features.append(col)

    skewness = X.skew(axis=0, skipna=True)
    q1 = X.quantile(0.25)
    q3 = X.quantile(0.75)
    iqr = q3 - q1
    outlier_counts = ((X < (q1 - 3.0 * iqr)) | (X > (q3 + 3.0 * iqr))).sum()
    outlier_pct = outlier_counts / X.notna().sum().replace(0, np.nan) * 100.0

    feature_audit = pd.DataFrame(
        {
            "feature": X.columns,
            "missing_count": missing_counts.values,
            "missing_pct": (missing_frac * 100.0).values,
            "n_unique": nunique_non_null.values,
            "mean": X.mean(skipna=True).values,
            "std": X.std(skipna=True).values,
            "min": X.min(skipna=True).values,
            "median": X.median(skipna=True).values,
            "max": X.max(skipna=True).values,
            "variance": variances.values,
            "skewness": skewness.values,
            "extreme_iqr3_outliers": outlier_counts.values,
            "extreme_iqr3_outlier_pct": outlier_pct.fillna(0.0).values,
            "is_constant": X.columns.isin(constant_features),
            "is_near_constant_99pct": X.columns.isin(near_constant_features),
        }
    )
    feature_audit.to_csv(TABLES_DIR / "stage1_feature_audit.csv", index=False)

    non_const = feature_audit[~feature_audit["is_constant"] & (feature_audit["missing_pct"] < 50.0)]
    top_var_cols = non_const.sort_values("variance", ascending=False)["feature"].head(20).tolist()
    corr_matrix = X[non_const["feature"].tolist()].corr()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    high_corr_pairs = []
    for col in upper.columns:
        hits = upper[col][upper[col].abs() >= 0.95].dropna()
        for idx, val in hits.items():
            high_corr_pairs.append({"feature_a": idx, "feature_b": col, "pearson_r": float(val)})
    high_corr_df = pd.DataFrame(high_corr_pairs)
    if len(high_corr_df) > 0:
        high_corr_df = high_corr_df.sort_values("pearson_r", key=np.abs, ascending=False)
    high_corr_df.to_csv(TABLES_DIR / "stage1_high_corr_pairs_r95.csv", index=False)

    df_time = pd.DataFrame({"timestamp": timestamps, "target_fail": y})
    monthly = (
        df_time.set_index("timestamp")
        .resample("ME")["target_fail"]
        .agg(n_units="count", n_fail="sum", fail_rate="mean")
        .reset_index()
    )
    monthly.to_csv(TABLES_DIR / "stage1_monthly_distribution.csv", index=False)

    weekly = (
        df_time.set_index("timestamp")
        .resample("W")["target_fail"]
        .agg(n_units="count", n_fail="sum", fail_rate="mean")
        .reset_index()
    )
    weekly.to_csv(TABLES_DIR / "stage1_weekly_distribution.csv", index=False)

    summary = {
        **metadata,
        "n_features_with_any_missing": int((missing_counts > 0).sum()),
        "n_features_missing_gt_20pct": int((missing_frac > 0.20).sum()),
        "n_features_missing_gt_40pct": int((missing_frac > 0.40).sum()),
        "n_features_missing_gt_50pct": int((missing_frac > 0.50).sum()),
        "max_row_missing": int(row_missing.max()),
        "median_row_missing": float(row_missing.median()),
        "n_constant_features": len(constant_features),
        "constant_features": constant_features,
        "n_near_constant_99pct_features": len(near_constant_features),
        "n_high_corr_pairs_abs_r_ge_095": len(high_corr_pairs),
    }

    with open(TABLES_DIR / "stage1_dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    pd.DataFrame(
        [{"metric": k, "value": v} for k, v in summary.items() if not isinstance(v, list)]
    ).to_csv(TABLES_DIR / "stage1_dataset_summary.csv", index=False)

    plot_class_distribution(y, FIGURES_DIR / "stage1_class_distribution.png")
    plot_missingness_distribution(missing_frac, FIGURES_DIR / "stage1_missingness.png")
    plot_feature_distributions(X, top_var_cols[:6], FIGURES_DIR / "stage1_feature_distributions.png")
    plot_correlation_heatmap(X, top_var_cols[:20], FIGURES_DIR / "stage1_correlation_heatmap.png")
    plot_temporal_fail_rate(y, timestamps, FIGURES_DIR / "stage1_temporal_fail_rate.png")

    return summary