from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import friedmanchisquare, hypergeom, ks_2samp, norm, wilcoxon
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import BOOTSTRAP_ITERATIONS, MAX_THRESHOLD_PRED_RATE, MIN_THRESHOLD_PRED_RATE, RANDOM_STATE


def compute_all_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    has_both = len(np.unique(y_true)) == 2
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else np.nan
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else np.nan
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else np.nan

    return {
        "threshold": float(threshold),
        "precision_fail": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_fail": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_fail": float(f1_score(y_true, y_pred, zero_division=0)),
        "f2_fail": float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_prob)) if has_both else np.nan,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)) if has_both else np.nan,
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if has_both else np.nan,
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if has_both else np.nan,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "specificity": specificity,
        "fpr": fpr,
        "fnr": fnr,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "flagged_count": int(tp + fp),
        "flagged_rate": float((tp + fp) / len(y_true)),
    }


def select_f2_threshold(
    y_val: np.ndarray,
    y_prob_val: np.ndarray,
    beta: float = 2.0,
    min_flag_rate: float = MIN_THRESHOLD_PRED_RATE,
    max_flag_rate: float = MAX_THRESHOLD_PRED_RATE,
) -> Tuple[float, float]:
    y_val = np.asarray(y_val).astype(int)
    y_prob_val = np.asarray(y_prob_val).astype(float)
    if len(np.unique(y_val)) < 2:
        return 0.5, np.nan

    quantiles = np.unique(np.quantile(y_prob_val, np.linspace(0.01, 0.99, 197)))
    best_thr = 0.5
    best_score = -1.0
    for thr in quantiles:
        pred = (y_prob_val >= thr).astype(int)
        flag_rate = float(pred.mean())
        if flag_rate < min_flag_rate or flag_rate > max_flag_rate:
            continue
        score = float(fbeta_score(y_val, pred, beta=beta, zero_division=0))
        if score > best_score:
            best_score = score
            best_thr = float(thr)

    if best_score < 0:
        for thr in np.linspace(0.001, 0.999, 250):
            score = float(fbeta_score(y_val, (y_prob_val >= thr).astype(int), beta=beta, zero_division=0))
            if score > best_score:
                best_score = score
                best_thr = float(thr)

    return best_thr, best_score


def hanley_mcneil_auc_se(y_true: np.ndarray, auc_val: float) -> float:
    n1 = int(np.sum(y_true == 1))
    n0 = int(np.sum(y_true == 0))
    if n1 == 0 or n0 == 0 or np.isnan(auc_val):
        return float("nan")
    q1 = auc_val / (2.0 - auc_val)
    q2 = (2.0 * auc_val * auc_val) / (1.0 + auc_val)
    var = (
        auc_val * (1.0 - auc_val)
        + (n1 - 1) * (q1 - auc_val * auc_val)
        + (n0 - 1) * (q2 - auc_val * auc_val)
    ) / (n1 * n0)
    return float(np.sqrt(max(var, 0.0)))


def paired_bootstrap_auc_diff(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    n_boot: int = BOOTSTRAP_ITERATIONS,
    random_state: int = RANDOM_STATE,
) -> Dict:
    rng = np.random.default_rng(random_state)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        diffs.append(roc_auc_score(yt, prob_a[idx]) - roc_auc_score(yt, prob_b[idx]))
    if len(diffs) < 100:
        return {"diff": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_two_sided": np.nan}
    diffs_arr = np.asarray(diffs)
    p_pos = float(np.mean(diffs_arr >= 0.0))
    p_neg = float(np.mean(diffs_arr <= 0.0))
    return {
        "diff": float(roc_auc_score(y_true, prob_a) - roc_auc_score(y_true, prob_b)),
        "ci_low": float(np.quantile(diffs_arr, 0.025)),
        "ci_high": float(np.quantile(diffs_arr, 0.975)),
        "p_two_sided": float(min(1.0, 2.0 * min(p_pos, p_neg))),
    }


def random_inspection_benchmark(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    n_total = int(len(y_true))
    n_defects = int(np.sum(y_true == 1))
    n_flagged = int(np.sum(y_pred == 1))
    k_caught = int(np.sum((y_true == 1) & (y_pred == 1)))
    if n_flagged == 0 or n_defects == 0:
        return {
            "expected_caught_random": 0.0,
            "actual_caught": k_caught,
            "precision_lift_vs_base": np.nan,
            "p_value_hypergeom": 1.0,
            "break_even_cost_ratio": np.nan,
        }
    expected = n_flagged * (n_defects / n_total)
    p_val = float(hypergeom.sf(k_caught - 1, M=n_total, n=n_defects, N=n_flagged))
    prec_model = k_caught / n_flagged
    base_rate = n_defects / n_total
    exempted = n_total - n_flagged
    missed = n_defects - k_caught
    break_even = float(exempted / missed) if missed > 0 else float("inf")
    return {
        "expected_caught_random": float(expected),
        "actual_caught": k_caught,
        "precision_lift_vs_base": float(prec_model / base_rate),
        "p_value_hypergeom": p_val,
        "exempted_units": exempted,
        "missed_defects": missed,
        "break_even_cost_ratio": break_even,
    }


def compute_psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> float:
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) < 20 or len(cur) < 20:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    eps = 1e-6
    ref_pct = np.clip(ref_counts / max(ref_counts.sum(), 1), eps, 1.0)
    cur_pct = np.clip(cur_counts / max(cur_counts.sum(), 1), eps, 1.0)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def compute_covariate_shift_table(
    X_ref: pd.DataFrame,
    X_cur: pd.DataFrame,
    feature_names: List[str],
) -> pd.DataFrame:
    rows = []
    for col in feature_names:
        r = X_ref[col].dropna().to_numpy(dtype=float)
        c = X_cur[col].dropna().to_numpy(dtype=float)
        if len(r) < 10 or len(c) < 10:
            continue
        ks_stat, ks_p = ks_2samp(r, c)
        psi_val = compute_psi(r, c)
        rows.append(
            {
                "feature": col,
                "ks_stat": float(ks_stat),
                "ks_p_value": float(ks_p),
                "ks_significant_005": bool(ks_p < 0.05),
                "psi": float(psi_val),
                "material_drift_psi_ge_025": bool(psi_val >= 0.25) if np.isfinite(psi_val) else False,
            }
        )
    return pd.DataFrame(rows)


def concept_drift_interaction_test(
    score_val: np.ndarray,
    y_val: np.ndarray,
    score_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict:
    s = np.concatenate([score_val, score_test]).astype(float)
    y = np.concatenate([y_val, y_test]).astype(float)
    p = np.concatenate([np.zeros(len(y_val)), np.ones(len(y_test))])
    std_s = np.std(s)
    if std_s < 1e-12 or np.sum(y) < 5:
        return {"odds_ratio": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_value": np.nan, "pooled_defects": int(np.sum(y))}

    z_s = (s - np.mean(s)) / std_s
    Z = np.column_stack([np.ones(len(y)), z_s, p, z_s * p])

    def neg_log_lik(beta):
        eta = np.clip(Z @ beta, -30.0, 30.0)
        return float(np.sum(np.log1p(np.exp(eta)) - y * eta) + 1e-6 * np.sum(beta * beta))

    def grad(beta):
        eta = np.clip(Z @ beta, -30.0, 30.0)
        mu = 1.0 / (1.0 + np.exp(-eta))
        return Z.T @ (mu - y) + 2e-6 * beta

    res = minimize(neg_log_lik, np.zeros(4), jac=grad, method="BFGS")
    beta = res.x
    eta = np.clip(Z @ beta, -30.0, 30.0)
    mu = 1.0 / (1.0 + np.exp(-eta))
    w = np.clip(mu * (1.0 - mu), 1e-8, None)
    info = Z.T @ (w[:, None] * Z) + 2e-6 * np.eye(4)
    cov = np.linalg.pinv(info)
    se = float(np.sqrt(max(cov[3, 3], 1e-12)))
    b3 = float(beta[3])
    z_stat = b3 / se
    p_val = float(2.0 * norm.sf(abs(z_stat)))
    return {
        "interaction_coef": b3,
        "odds_ratio": float(np.exp(b3)),
        "ci_low": float(np.exp(b3 - 1.96 * se)),
        "ci_high": float(np.exp(b3 + 1.96 * se)),
        "p_value": p_val,
        "pooled_defects": int(np.sum(y)),
    }


def friedman_wilcoxon_tests(scores_by_model: Dict[str, List[float]]) -> Dict:
    models = list(scores_by_model.keys())
    arrays = [np.asarray(scores_by_model[m], dtype=float) for m in models]
    stat, p_val = friedmanchisquare(*arrays)
    pairwise = []
    n_pairs = len(models) * (len(models) - 1) // 2
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            diff = arrays[i] - arrays[j]
            if np.allclose(diff, 0.0):
                w_stat, p_raw = 0.0, 1.0
            else:
                w_stat, p_raw = wilcoxon(diff)
            pairwise.append(
                {
                    "model_a": models[i],
                    "model_b": models[j],
                    "wilcoxon_stat": float(w_stat),
                    "p_raw": float(p_raw),
                    "p_bonferroni": float(min(1.0, p_raw * n_pairs)),
                }
            )
    return {
        "friedman_stat": float(stat),
        "friedman_p": float(p_val),
        "pairwise": pairwise,
    }