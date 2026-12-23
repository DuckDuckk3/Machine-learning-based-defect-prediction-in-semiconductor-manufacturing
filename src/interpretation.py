from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance

from src.config import FIGURES_DIR, RANDOM_STATE, TABLES_DIR
from src.visualization import apply_plot_style, plot_bar_importance


def _extract_positive_shap_matrix(shap_values) -> np.ndarray:
    if isinstance(shap_values, list):
        return np.asarray(shap_values[1], dtype=float)
    arr = np.asarray(shap_values, dtype=float)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def get_pipeline_feature_names(pipeline) -> List[str]:
    names = list(pipeline.named_steps["prep"].get_feature_names_out())
    if "selector" in pipeline.named_steps:
        idx = pipeline.named_steps["selector"].selected_indices_
        names = [names[i] for i in idx]
    return names


def transform_without_clf(pipeline, X: pd.DataFrame) -> np.ndarray:
    Xt = pipeline.named_steps["prep"].transform(X)
    if "selector" in pipeline.named_steps:
        Xt = pipeline.named_steps["selector"].transform(Xt)
    return Xt


def run_exp5_interpretation(
    best_model_name: str,
    best_pipeline,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    rolling_feature_tracker: List[Dict],
) -> Dict:
    apply_plot_style()
    feature_names = get_pipeline_feature_names(best_pipeline)
    X_train_t = transform_without_clf(best_pipeline, X_train)
    X_test_t = transform_without_clf(best_pipeline, X_test)
    clf = best_pipeline.named_steps["clf"]

    result = {
        "best_model": best_model_name,
        "n_features_explained": len(feature_names),
        "method": "",
        "top_features": [],
    }

    if best_model_name in ("RandomForest", "XGBoost"):
        explainer = shap.TreeExplainer(clf)
        raw_shap = explainer.shap_values(X_test_t)
        shap_mat = _extract_positive_shap_matrix(raw_shap)
        mean_abs = np.mean(np.abs(shap_mat), axis=0)
        result["method"] = "SHAP TreeExplainer"

        imp_df = pd.DataFrame(
            {"feature": feature_names, "mean_abs_shap": mean_abs}
        ).sort_values("mean_abs_shap", ascending=False)
        imp_df.to_csv(TABLES_DIR / "exp5_shap_global_importance.csv", index=False)
        result["top_features"] = imp_df.head(15).to_dict(orient="records")

        plot_bar_importance(
            feature_names,
            mean_abs,
            f"EXP5 Global SHAP Importance ({best_model_name}, Future Hold-Out)",
            "Mean |SHAP Value|",
            FIGURES_DIR / "exp5_shap_global_bar.png",
            top_n=15,
        )

        plt.figure(figsize=(8.0, 5.4))
        shap.summary_plot(
            shap_mat,
            X_test_t,
            feature_names=feature_names,
            max_display=15,
            show=False,
        )
        plt.title(f"EXP5 SHAP Beeswarm ({best_model_name}, Future Hold-Out)")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "exp5_shap_beeswarm.png", dpi=220, bbox_inches="tight")
        plt.close()

        probs_test = best_pipeline.predict_proba(X_test)[:, 1]
        y_arr = y_test.to_numpy()
        fail_indices = np.where(y_arr == 1)[0]
        pass_indices = np.where(y_arr == 0)[0]
        cases = []
        if len(fail_indices) > 0:
            tp_local = int(fail_indices[np.argmax(probs_test[fail_indices])])
            cases.append(("highest_risk_fail", tp_local))
        if len(pass_indices) > 0:
            fp_local = int(pass_indices[np.argmax(probs_test[pass_indices])])
            cases.append(("highest_risk_pass", fp_local))

        for label, row_i in cases:
            contrib = pd.DataFrame(
                {
                    "feature": feature_names,
                    "feature_value": X_test_t[row_i],
                    "shap_value": shap_mat[row_i],
                }
            )
            contrib["abs_shap"] = contrib["shap_value"].abs()
            contrib.sort_values("abs_shap", ascending=False).head(15).to_csv(
                TABLES_DIR / f"exp5_local_explanation_{label}.csv", index=False
            )
            top_c = contrib.sort_values("abs_shap", ascending=False).head(10).iloc[::-1]
            fig, ax = plt.subplots(figsize=(7.2, 4.2))
            colors = ["#C0392B" if v > 0 else "#1F4E79" for v in top_c["shap_value"]]
            ax.barh(top_c["feature"], top_c["shap_value"], color=colors)
            ax.axvline(0.0, color="#111111", linewidth=0.8)
            ax.set_xlabel("SHAP Contribution (+ increases FAIL log-odds/prob)")
            ax.set_title(f"EXP5 Local Explanation: {label} (row={row_i}, p={probs_test[row_i]:.3f})")
            fig.tight_layout()
            fig.savefig(FIGURES_DIR / f"exp5_local_{label}.png", dpi=220)
            plt.close(fig)

    else:
        perm = permutation_importance(
            best_pipeline,
            X_test,
            y_test,
            scoring="average_precision",
            n_repeats=10,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        result["method"] = "Model-agnostic Permutation Importance (AP) + KernelSHAP"
        imp_df = pd.DataFrame(
            {
                "feature": list(X_test.columns),
                "perm_mean": perm.importances_mean,
                "perm_std": perm.importances_std,
            }
        ).sort_values("perm_mean", ascending=False)
        imp_df.to_csv(TABLES_DIR / "exp5_permutation_importance.csv", index=False)
        result["top_features"] = imp_df.head(15).to_dict(orient="records")
        plot_bar_importance(
            imp_df["feature"].tolist(),
            imp_df["perm_mean"].to_numpy(),
            "EXP5 Permutation Importance (MLP, Future Hold-Out)",
            "Mean Drop in Average Precision",
            FIGURES_DIR / "exp5_permutation_bar.png",
            top_n=15,
        )

    if rolling_feature_tracker:
        pd.DataFrame(rolling_feature_tracker).to_csv(
            TABLES_DIR / "exp4_temporal_top_feature_stability.csv", index=False
        )

    return result