import argparse
import json
import platform
import time
from typing import Dict, List, Optional

import imblearn
import joblib
import matplotlib
import numpy as np
import pandas as pd
import scipy
import shap
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit

from src.config import (
    CORRELATION_REDUNDANCY_THRESHOLD,
    DATA_PROCESSED_DIR,
    FEATURE_SELECTION_K_VALUES,
    FIGURES_DIR,
    MISSING_THRESHOLD_SENSITIVITY,
    MODEL_NAMES,
    MODELS_DIR,
    PRIMARY_MISSING_THRESHOLD,
    RANDOM_CV_REPEATS,
    RANDOM_CV_SPLITS,
    RANDOM_STATE,
    TABLES_DIR,
    ensure_directories,
)
from src.data_loader import load_secom_dataset
from src.eda import run_stage1_eda
from src.evaluation import (
    compute_all_metrics,
    compute_covariate_shift_table,
    concept_drift_interaction_test,
    friedman_wilcoxon_tests,
    hanley_mcneil_auc_se,
    paired_bootstrap_auc_diff,
    random_inspection_benchmark,
    select_f2_threshold,
)
from src.feature_selection import TopKFeatureSelector
from src.interpretation import get_pipeline_feature_names, run_exp5_interpretation
from src.models import build_pipeline, get_param_grid
from src.splitting import make_chronological_split, make_random_stratified_split, make_rolling_origin_splits
from src.visualization import (
    plot_confusion_matrix_grid,
    plot_feature_selection_curve,
    plot_roc_pr_curves,
    plot_rolling_origin_auc,
    plot_temporal_shift_summary,
)


def record_environment() -> Dict:
    env = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "scikit_learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "imbalanced_learn": imblearn.__version__,
        "shap": shap.__version__,
        "random_state": RANDOM_STATE,
    }
    with open(TABLES_DIR / "software_versions.json", "w", encoding="utf-8") as f:
        json.dump(env, f, indent=2)
    return env


def tune_model_on_dev(
    model_name: str,
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    imbalance_strategy: str = "class_weight",
    selector=None,
    missing_threshold: float = PRIMARY_MISSING_THRESHOLD,
    impute_strategy: str = "median",
    add_missing_indicators: bool = False,
    corr_threshold: Optional[float] = None,
) -> Dict:
    tscv = TimeSeriesSplit(n_splits=4)
    grid = get_param_grid(model_name)
    records = []
    best_score = -1.0
    best_params = grid[0]

    for params in grid:
        fold_aps = []
        fold_aucs = []
        for tr_i, va_i in tscv.split(X_dev):
            X_tr, y_tr = X_dev.iloc[tr_i], y_dev.iloc[tr_i]
            X_va, y_va = X_dev.iloc[va_i], y_dev.iloc[va_i]
            if len(np.unique(y_tr)) < 2 or len(np.unique(y_va)) < 2:
                continue
            eff_strategy = "none" if (model_name == "MLP" and imbalance_strategy == "class_weight") else imbalance_strategy
            fold_selector = clone(selector) if selector is not None else None
            pipe = build_pipeline(
                model_name=model_name,
                imbalance_strategy=eff_strategy,
                y_train=y_tr.to_numpy(),
                params=params,
                missing_threshold=missing_threshold,
                impute_strategy=impute_strategy,
                add_missing_indicators=add_missing_indicators,
                corr_threshold=corr_threshold,
                selector=fold_selector,
            )
            pipe.fit(X_tr, y_tr)
            probs = pipe.predict_proba(X_va)[:, 1]
            m = compute_all_metrics(y_va.to_numpy(), probs, threshold=0.5)
            fold_aps.append(m["pr_auc"])
            fold_aucs.append(m["roc_auc"])
        mean_ap = float(np.nanmean(fold_aps)) if fold_aps else np.nan
        mean_auc = float(np.nanmean(fold_aucs)) if fold_aucs else np.nan
        records.append(
            {
                "model": model_name,
                "params": json.dumps(params),
                "mean_cv_pr_auc": mean_ap,
                "mean_cv_roc_auc": mean_auc,
            }
        )
        if np.isfinite(mean_ap) and mean_ap > best_score:
            best_score = mean_ap
            best_params = params

    return {"best_params": best_params, "best_cv_pr_auc": best_score, "records": records}


def get_oof_probs_time_series(
    model_name: str,
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    imbalance_strategy: str,
    params: Dict,
    missing_threshold: float = PRIMARY_MISSING_THRESHOLD,
    impute_strategy: str = "median",
    add_missing_indicators: bool = False,
    corr_threshold: Optional[float] = None,
    selector=None,
):
    tscv = TimeSeriesSplit(n_splits=5)
    oof_y: List[np.ndarray] = []
    oof_p: List[np.ndarray] = []
    for tr_i, va_i in tscv.split(X_dev):
        X_tr, y_tr = X_dev.iloc[tr_i], y_dev.iloc[tr_i]
        X_va, y_va = X_dev.iloc[va_i], y_dev.iloc[va_i]
        if len(np.unique(y_tr)) < 2:
            continue
        eff_strategy = "none" if (model_name == "MLP" and imbalance_strategy == "class_weight") else imbalance_strategy
        fold_selector = clone(selector) if selector is not None else None
        pipe = build_pipeline(
            model_name=model_name,
            imbalance_strategy=eff_strategy,
            y_train=y_tr.to_numpy(),
            params=params,
            missing_threshold=missing_threshold,
            impute_strategy=impute_strategy,
            add_missing_indicators=add_missing_indicators,
            corr_threshold=corr_threshold,
            selector=fold_selector,
        )
        pipe.fit(X_tr, y_tr)
        oof_p.append(pipe.predict_proba(X_va)[:, 1])
        oof_y.append(y_va.to_numpy())
    if not oof_y:
        raise ValueError("No valid time-series folds produced out-of-fold predictions.")
    return np.concatenate(oof_y), np.concatenate(oof_p)


def main(tuning_mode: str = "dev_rolling_cv") -> None:
    ensure_directories()
    record_environment()

    print("[Stage 1] Loading and verifying SECOM dataset...")
    X, y, timestamps, metadata = load_secom_dataset(sort_chronologically=True)
    summary = run_stage1_eda(X, y, timestamps, metadata)
    print(
        f"Verified {summary['n_observations']} rows x {summary['n_features']} features | "
        f"PASS={summary['n_pass']} | FAIL={summary['n_fail']} ({summary['fail_rate']*100:.2f}%) | "
        f"Missing={summary['missing_pct']:.2f}% | Constant={summary['n_constant_features']}"
    )

    print("[Stage 3] Building chronological splits (executed before Stage 2 to prevent leakage)...")
    split = make_chronological_split(y, timestamps)
    split["stats_df"].to_csv(TABLES_DIR / "stage3_chronological_split_summary.csv", index=False)
    if split["warning"]:
        print(f"WARNING: {split['warning']}")

    np.savez(
        DATA_PROCESSED_DIR / "split_indices.npz",
        train_idx=split["train_idx"],
        val_idx=split["val_idx"],
        dev_idx=split["dev_idx"],
        test_idx=split["test_idx"],
    )

    X_train, y_train = X.iloc[split["train_idx"]], y.iloc[split["train_idx"]]
    X_val, y_val = X.iloc[split["val_idx"]], y.iloc[split["val_idx"]]
    X_dev, y_dev = X.iloc[split["dev_idx"]], y.iloc[split["dev_idx"]]
    X_test, y_test = X.iloc[split["test_idx"]], y.iloc[split["test_idx"]]

    print("[Stage 2] Preprocessing sensitivity analysis (imputation, indicators, missingness thresholds)...")
    prep_rows = []
    for miss_thr in MISSING_THRESHOLD_SENSITIVITY:
        for strategy in ["median", "mean"]:
            for add_ind in ([False, True] if miss_thr == PRIMARY_MISSING_THRESHOLD else [False]):
                pipe = build_pipeline(
                    model_name="XGBoost",
                    imbalance_strategy="class_weight",
                    y_train=y_train.to_numpy(),
                    missing_threshold=miss_thr,
                    impute_strategy=strategy,
                    add_missing_indicators=add_ind,
                )
                t0 = time.perf_counter()
                pipe.fit(X_train, y_train)
                dt = time.perf_counter() - t0
                n_kept = len(get_pipeline_feature_names(pipe))
                p_val = pipe.predict_proba(X_val)[:, 1]
                p_oof_y, p_oof = get_oof_probs_time_series(
                    model_name="XGBoost",
                    X_dev=X_dev,
                    y_dev=y_dev,
                    imbalance_strategy="class_weight",
                    params={},
                    missing_threshold=miss_thr,
                    impute_strategy=strategy,
                    add_missing_indicators=add_ind,
                )
                m = compute_all_metrics(p_oof_y, p_oof, threshold=0.5)
                prep_rows.append(
                    {
                        "missing_threshold": miss_thr,
                        "impute_strategy": strategy,
                        "add_missing_indicators": add_ind,
                        "n_features_retained": n_kept,
                        "fit_time_s": dt,
                        "dev_oof_pr_auc": m["pr_auc"],
                        "dev_oof_roc_auc": m["roc_auc"],
                        "val_slice_pr_auc": compute_all_metrics(y_val.to_numpy(), p_val)["pr_auc"]
                        if len(np.unique(y_val)) == 2
                        else np.nan,
                    }
                )
    pd.DataFrame(prep_rows).to_csv(TABLES_DIR / "stage2_preprocessing_sensitivity.csv", index=False)

    print("[Stage 4 / EXP1] Baseline model comparison (no resampling, default configs)...")
    exp1_rows = []
    exp1_test_probs = {}
    exp1_cms = []
    for name in MODEL_NAMES:
        pipe = build_pipeline(model_name=name, imbalance_strategy="none", y_train=y_train.to_numpy())
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_s = time.perf_counter() - t0
        p_val = pipe.predict_proba(X_val)[:, 1]
        p_test = pipe.predict_proba(X_test)[:, 1]
        exp1_test_probs[name] = p_test

        m_val = compute_all_metrics(y_val.to_numpy(), p_val, threshold=0.5)
        m_test = compute_all_metrics(y_test.to_numpy(), p_test, threshold=0.5)
        exp1_rows.append({"model": name, "split": "val_10pct", "fit_time_s": fit_s, **m_val})
        exp1_rows.append({"model": name, "split": "test_30pct_default_0.5", "fit_time_s": fit_s, **m_test})
        exp1_cms.append((f"{name} (thr=0.5)", np.array([[m_test["tn"], m_test["fp"]], [m_test["fn"], m_test["tp"]]])))
    pd.DataFrame(exp1_rows).to_csv(TABLES_DIR / "exp1_baseline_comparison.csv", index=False)
    plot_roc_pr_curves(y_test.to_numpy(), exp1_test_probs, "EXP1 baseline", FIGURES_DIR / "exp1_roc_pr_curves.png")
    plot_confusion_matrix_grid(exp1_cms, FIGURES_DIR / "exp1_confusion_matrices.png")

    print("[Stage 5 / EXP2] Class imbalance strategies (none vs class_weight vs smote)...")
    exp2_rows = []
    best_imb_by_model = {}
    for name in MODEL_NAMES:
        strategies = ["none", "smote"] if name == "MLP" else ["none", "class_weight", "smote"]
        best_ap = -1.0
        best_strat = "none"
        for strat in strategies:
            oof_y, oof_p = get_oof_probs_time_series(name, X_dev, y_dev, strat, {})
            thr, _ = select_f2_threshold(oof_y, oof_p)
            m_oof = compute_all_metrics(oof_y, oof_p, threshold=thr)

            pipe = build_pipeline(model_name=name, imbalance_strategy=strat, y_train=y_dev.to_numpy())
            t0 = time.perf_counter()
            pipe.fit(X_dev, y_dev)
            fit_s = time.perf_counter() - t0
            p_test = pipe.predict_proba(X_test)[:, 1]
            m_test = compute_all_metrics(y_test.to_numpy(), p_test, threshold=thr)
            exp2_rows.append({"model": name, "strategy": strat, "eval_type": "dev_oof_f2_thr", "fit_time_s": fit_s, **m_oof})
            exp2_rows.append({"model": name, "strategy": strat, "eval_type": "test_30pct_f2_thr", "fit_time_s": fit_s, **m_test})
            if np.isfinite(m_oof["pr_auc"]) and m_oof["pr_auc"] > best_ap:
                best_ap = m_oof["pr_auc"]
                best_strat = strat
        best_imb_by_model[name] = best_strat
    pd.DataFrame(exp2_rows).to_csv(TABLES_DIR / "exp2_imbalance_experiments.csv", index=False)

    print("[Stage 6 / EXP3] Feature selection vs full retained feature set...")
    exp3_rows = []
    for name in MODEL_NAMES:
        strat = best_imb_by_model[name]
        oof_y, oof_p = get_oof_probs_time_series(name, X_dev, y_dev, strat, {})
        m_full = compute_all_metrics(oof_y, oof_p, threshold=select_f2_threshold(oof_y, oof_p)[0])
        pipe_full = build_pipeline(model_name=name, imbalance_strategy=strat, y_train=y_dev.to_numpy())
        t0 = time.perf_counter()
        pipe_full.fit(X_dev, y_dev)
        fit_full = time.perf_counter() - t0
        exp3_rows.append(
            {
                "model": name,
                "selector": "full_no_corr_filter",
                "n_features": len(get_pipeline_feature_names(pipe_full)),
                "fit_time_s": fit_full,
                **m_full,
            }
        )
        for k in FEATURE_SELECTION_K_VALUES:
            selector = TopKFeatureSelector(k=k, method="mutual_info", random_state=RANDOM_STATE)
            pipe_k = build_pipeline(
                model_name=name,
                imbalance_strategy=strat,
                y_train=y_dev.to_numpy(),
                corr_threshold=CORRELATION_REDUNDANCY_THRESHOLD,
                selector=clone(selector),
            )
            t0 = time.perf_counter()
            pipe_k.fit(X_dev, y_dev)
            fit_k = time.perf_counter() - t0
            n_kept_k = len(get_pipeline_feature_names(pipe_k))

            oof_y_k, oof_p_k = get_oof_probs_time_series(
                model_name=name,
                X_dev=X_dev,
                y_dev=y_dev,
                imbalance_strategy=strat,
                params={},
                corr_threshold=CORRELATION_REDUNDANCY_THRESHOLD,
                selector=selector,
            )
            m_k = compute_all_metrics(oof_y_k, oof_p_k, threshold=select_f2_threshold(oof_y_k, oof_p_k)[0])
            exp3_rows.append(
                {
                    "model": name,
                    "selector": f"corr95_MI_top_{k}",
                    "n_features": n_kept_k,
                    "fit_time_s": fit_k,
                    **m_k,
                }
            )
    exp3_df = pd.DataFrame(exp3_rows)
    exp3_df.to_csv(TABLES_DIR / "exp3_feature_selection.csv", index=False)
    plot_feature_selection_curve(exp3_df, FIGURES_DIR / "exp3_feature_selection_curve.png")

    print("[Stage 7] Controlled hyperparameter tuning on development window...")
    tuned_params = {}
    all_tuning_records = []
    for name in MODEL_NAMES:
        res = tune_model_on_dev(name, X_dev, y_dev, imbalance_strategy=best_imb_by_model[name])
        tuned_params[name] = res["best_params"]
        all_tuning_records.extend(res["records"])
    pd.DataFrame(all_tuning_records).to_csv(TABLES_DIR / "stage7_tuning_search_log.csv", index=False)
    with open(TABLES_DIR / "stage7_selected_configs.json", "w", encoding="utf-8") as f:
        json.dump({"imbalance_strategy": best_imb_by_model, "best_params": tuned_params}, f, indent=2)

    print("[Stage 8 / EXP4] Temporal generalization (rolling-origin vs 5x5 random CV and drift tests)...")
    rolling_splits = make_rolling_origin_splits(split["dev_idx"], timestamps, y)
    rolling_rows = []
    rolling_feature_tracker = []
    for name in MODEL_NAMES:
        strat = best_imb_by_model[name]
        for rs in rolling_splits:
            X_tr, y_tr = X.iloc[rs["train_idx"]], y.iloc[rs["train_idx"]]
            X_te, y_te = X.iloc[rs["test_idx"]], y.iloc[rs["test_idx"]]
            pipe = build_pipeline(
                model_name=name,
                imbalance_strategy=strat,
                y_train=y_tr.to_numpy(),
                params=tuned_params[name],
            )
            pipe.fit(X_tr, y_tr)
            probs = pipe.predict_proba(X_te)[:, 1]
            m = compute_all_metrics(y_te.to_numpy(), probs, threshold=0.5)
            rolling_rows.append(
                {
                    "model": name,
                    "block": rs["block"],
                    "block_label": rs["block_label"],
                    "n_train": rs["n_train"],
                    "n_test": rs["n_test"],
                    "n_test_fail": rs["n_test_fail"],
                    "roc_auc": m["roc_auc"],
                    "pr_auc": m["pr_auc"],
                }
            )
            if name in ("RandomForest", "XGBoost"):
                f_names = get_pipeline_feature_names(pipe)
                fi = pipe.named_steps["clf"].feature_importances_
                top_idx = np.argsort(fi)[::-1][:10]
                for rank, fi_i in enumerate(top_idx, start=1):
                    rolling_feature_tracker.append(
                        {"model": name, "block": rs["block"], "rank": rank, "feature": f_names[fi_i], "importance": float(fi[fi_i])}
                    )
    rolling_df = pd.DataFrame(rolling_rows)
    rolling_df.to_csv(TABLES_DIR / "exp4_rolling_origin_results.csv", index=False)
    plot_rolling_origin_auc(rolling_df, FIGURES_DIR / "exp4_rolling_origin_auc.png")

    rand_auc_by_model = {m: [] for m in MODEL_NAMES}
    rand_ap_by_model = {m: [] for m in MODEL_NAMES}
    for rep in range(RANDOM_CV_REPEATS):
        skf = StratifiedKFold(n_splits=RANDOM_CV_SPLITS, shuffle=True, random_state=RANDOM_STATE + rep)
        for name in MODEL_NAMES:
            rep_aucs, rep_aps = [], []
            for tr_i, va_i in skf.split(X_dev, y_dev):
                pipe = build_pipeline(
                    model_name=name,
                    imbalance_strategy=best_imb_by_model[name],
                    y_train=y_dev.iloc[tr_i].to_numpy(),
                    params=tuned_params[name],
                )
                pipe.fit(X_dev.iloc[tr_i], y_dev.iloc[tr_i])
                probs = pipe.predict_proba(X_dev.iloc[va_i])[:, 1]
                m = compute_all_metrics(y_dev.iloc[va_i].to_numpy(), probs)
                rep_aucs.append(m["roc_auc"])
                rep_aps.append(m["pr_auc"])
            rand_auc_by_model[name].append(float(np.mean(rep_aucs)))
            rand_ap_by_model[name].append(float(np.mean(rep_aps)))

    rand_summary_rows = []
    for name in MODEL_NAMES:
        roll_mean_auc = float(rolling_df[rolling_df["model"] == name]["roc_auc"].mean())
        cv_mean_auc = float(np.mean(rand_auc_by_model[name]))
        rand_summary_rows.append(
            {
                "model": name,
                "random_cv_roc_auc_mean": cv_mean_auc,
                "random_cv_roc_auc_std": float(np.std(rand_auc_by_model[name])),
                "random_cv_pr_auc_mean": float(np.mean(rand_ap_by_model[name])),
                "random_cv_pr_auc_std": float(np.std(rand_ap_by_model[name])),
                "rolling_origin_roc_auc_mean": roll_mean_auc,
                "optimism_gap_auc": cv_mean_auc - roll_mean_auc,
            }
        )
    pd.DataFrame(rand_summary_rows).to_csv(TABLES_DIR / "exp4_random_vs_temporal_summary.csv", index=False)
    stats_tests = friedman_wilcoxon_tests(rand_auc_by_model)
    with open(TABLES_DIR / "exp4_statistical_tests.json", "w", encoding="utf-8") as f:
        json.dump(stats_tests, f, indent=2)

    r_tr, r_te = make_random_stratified_split(y)
    rand_holdout_rows = []
    for name in MODEL_NAMES:
        pipe = build_pipeline(
            model_name=name,
            imbalance_strategy=best_imb_by_model[name],
            y_train=y.iloc[r_tr].to_numpy(),
            params=tuned_params[name],
        )
        pipe.fit(X.iloc[r_tr], y.iloc[r_tr])
        p_te = pipe.predict_proba(X.iloc[r_te])[:, 1]
        m_r = compute_all_metrics(y.iloc[r_te].to_numpy(), p_te, threshold=0.5)
        rand_holdout_rows.append({"model": name, "protocol": "random_stratified_70_30", **m_r})
    pd.DataFrame(rand_holdout_rows).to_csv(TABLES_DIR / "exp4_random_holdout_benchmark.csv", index=False)

    print("[Stage 8 / Final hold-out] Evaluating untouched chronological 30% future hold-out once...")
    final_rows = []
    final_test_probs = {}
    final_pipelines = {}
    final_cms = []
    val_slice_probs = {}

    for name in MODEL_NAMES:
        strat = best_imb_by_model[name]
        if tuning_mode == "val_slice":
            pipe_cal = build_pipeline(
                model_name=name,
                imbalance_strategy=strat,
                y_train=y_train.to_numpy(),
                params=tuned_params[name],
            )
            pipe_cal.fit(X_train, y_train)
            pv = pipe_cal.predict_proba(X_val)[:, 1]
            thr, val_f2 = select_f2_threshold(y_val.to_numpy(), pv)
            val_slice_probs[name] = pv
            fit_pipe = pipe_cal
        else:
            oof_y, oof_p = get_oof_probs_time_series(name, X_dev, y_dev, strat, tuned_params[name])
            thr, val_f2 = select_f2_threshold(oof_y, oof_p)
            fit_pipe = build_pipeline(
                model_name=name,
                imbalance_strategy=strat,
                y_train=y_dev.to_numpy(),
                params=tuned_params[name],
            )
            fit_pipe.fit(X_dev, y_dev)
            pipe_v = build_pipeline(
                model_name=name,
                imbalance_strategy=strat,
                y_train=y_train.to_numpy(),
                params=tuned_params[name],
            )
            pipe_v.fit(X_train, y_train)
            val_slice_probs[name] = pipe_v.predict_proba(X_val)[:, 1]

        p_test = fit_pipe.predict_proba(X_test)[:, 1]
        final_test_probs[name] = p_test
        final_pipelines[name] = fit_pipe
        joblib.dump(fit_pipe, MODELS_DIR / f"final_{name.lower()}.joblib")

        m_test = compute_all_metrics(y_test.to_numpy(), p_test, threshold=thr)
        auc_se = hanley_mcneil_auc_se(y_test.to_numpy(), m_test["roc_auc"])
        triage = random_inspection_benchmark(y_test.to_numpy(), (p_test >= thr).astype(int))
        final_rows.append(
            {
                "model": name,
                "tuning_mode": tuning_mode,
                "imbalance_strategy": strat,
                "cal_f2_score": val_f2,
                "auc_se_hanley_mcneil": auc_se,
                **m_test,
                **triage,
            }
        )
        final_cms.append((f"{name} (thr={thr:.3f})", np.array([[m_test["tn"], m_test["fp"]], [m_test["fn"], m_test["tp"]]])))

    final_df = pd.DataFrame(final_rows)
    final_df.to_csv(TABLES_DIR / "final_chronological_holdout_results.csv", index=False)
    plot_roc_pr_curves(
        y_test.to_numpy(), final_test_probs, "Final chronological 30% hold-out", FIGURES_DIR / "final_holdout_roc_pr.png"
    )
    plot_confusion_matrix_grid(final_cms, FIGURES_DIR / "final_holdout_confusion_matrices.png")

    boot_rows = []
    for i in range(len(MODEL_NAMES)):
        for j in range(i + 1, len(MODEL_NAMES)):
            a, b = MODEL_NAMES[i], MODEL_NAMES[j]
            b_res = paired_bootstrap_auc_diff(y_test.to_numpy(), final_test_probs[a], final_test_probs[b])
            boot_rows.append({"model_a": a, "model_b": b, **b_res})
    pd.DataFrame(boot_rows).to_csv(TABLES_DIR / "final_holdout_paired_bootstrap.csv", index=False)

    print("[Stage 8 / EXP5] Selecting best model using pre-specified rolling and calibration criteria...")
    roll_means = rolling_df.groupby("model")["roc_auc"].mean().to_dict()
    cal_f2_map = dict(zip(final_df["model"], final_df["cal_f2_score"]))
    best_model_name = max(MODEL_NAMES, key=lambda m: (roll_means.get(m, 0.0), cal_f2_map.get(m, 0.0)))
    print(f"Selected model for interpretation: {best_model_name} (mean rolling AUC={roll_means[best_model_name]:.3f})")

    exp5_res = run_exp5_interpretation(
        best_model_name=best_model_name,
        best_pipeline=final_pipelines[best_model_name],
        X_train=X_dev if tuning_mode != "val_slice" else X_train,
        X_test=X_test,
        y_test=y_test,
        rolling_feature_tracker=rolling_feature_tracker,
    )
    with open(TABLES_DIR / "exp5_interpretation_summary.json", "w", encoding="utf-8") as f:
        json.dump(exp5_res, f, indent=2, default=str)

    kept_cols = final_pipelines[best_model_name].named_steps["prep"].corr_kept_cols_
    drift_df = compute_covariate_shift_table(X_dev, X_test, kept_cols)
    drift_df.to_csv(TABLES_DIR / "exp4_covariate_shift_ks_psi.csv", index=False)
    plot_temporal_shift_summary(drift_df, FIGURES_DIR / "exp4_covariate_shift_psi.png", top_n=15)

    concept_res = concept_drift_interaction_test(
        val_slice_probs[best_model_name],
        y_val.to_numpy(),
        final_test_probs[best_model_name],
        y_test.to_numpy(),
    )
    concept_summary = {
        "n_sensors_tested": int(len(drift_df)),
        "pct_ks_significant_005": float(drift_df["ks_significant_005"].mean() * 100.0) if len(drift_df) > 0 else np.nan,
        "pct_psi_ge_025": float(drift_df["material_drift_psi_ge_025"].mean() * 100.0) if len(drift_df) > 0 else np.nan,
        "concept_drift_interaction": concept_res,
    }
    with open(TABLES_DIR / "exp4_drift_decomposition_summary.json", "w", encoding="utf-8") as f:
        json.dump(concept_summary, f, indent=2, default=str)

    print(f"Completed all stages. Tables saved to {TABLES_DIR}, figures to {FIGURES_DIR}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tuning-mode", choices=["dev_rolling_cv", "val_slice"], default="dev_rolling_cv")
    args = parser.parse_args()
    main(tuning_mode=args.tuning_mode)