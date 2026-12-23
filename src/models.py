from typing import Dict, List, Optional

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from src.config import RANDOM_STATE
from src.preprocessing import SECOMPreprocessor


def build_estimator(
    model_name: str,
    params: Optional[Dict] = None,
    use_class_weight: bool = False,
    y_train: Optional[np.ndarray] = None,
    random_state: int = RANDOM_STATE,
):
    cfg = dict(params or {})

    if model_name == "RandomForest":
        base = {
            "n_estimators": 300,
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "max_features": "sqrt",
            "random_state": random_state,
            "n_jobs": -1,
        }
        base.update(cfg)
        if use_class_weight:
            base["class_weight"] = "balanced_subsample"
        return RandomForestClassifier(**base)

    if model_name == "XGBoost":
        base = {
            "n_estimators": 200,
            "learning_rate": 0.05,
            "max_depth": 4,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.0,
            "reg_lambda": 1.0,
            "eval_metric": "logloss",
            "tree_method": "hist",
            "random_state": random_state,
            "n_jobs": -1,
        }
        base.update(cfg)
        if use_class_weight and y_train is not None:
            n_pos = int(np.sum(y_train == 1))
            n_neg = int(np.sum(y_train == 0))
            base["scale_pos_weight"] = float(n_neg / max(n_pos, 1))
        return XGBClassifier(**base)

    if model_name == "MLP":
        if use_class_weight:
            raise ValueError("scikit-learn MLPClassifier does not support native class_weight.")
        base = {
            "hidden_layer_sizes": (64, 32),
            "activation": "relu",
            "alpha": 1e-2,
            "learning_rate_init": 1e-3,
            "batch_size": 32,
            "max_iter": 250,
            "early_stopping": True,
            "validation_fraction": 0.15,
            "n_iter_no_change": 15,
            "random_state": random_state,
        }
        base.update(cfg)
        return MLPClassifier(**base)

    raise ValueError(f"Unsupported model name: {model_name}")


def build_pipeline(
    model_name: str,
    imbalance_strategy: str = "none",
    y_train: Optional[np.ndarray] = None,
    params: Optional[Dict] = None,
    missing_threshold: float = 0.50,
    impute_strategy: str = "median",
    add_missing_indicators: bool = False,
    near_constant_dominance: Optional[float] = None,
    corr_threshold: Optional[float] = None,
    selector=None,
    random_state: int = RANDOM_STATE,
) -> ImbPipeline:
    use_scale = model_name == "MLP"
    steps: List = [
        (
            "prep",
            SECOMPreprocessor(
                missing_threshold=missing_threshold,
                impute_strategy=impute_strategy,
                add_missing_indicators=add_missing_indicators,
                remove_constant=True,
                near_constant_dominance=near_constant_dominance,
                corr_threshold=corr_threshold,
                scale=use_scale,
            ),
        )
    ]

    if selector is not None:
        steps.append(("selector", selector))

    use_class_weight = imbalance_strategy == "class_weight"
    if imbalance_strategy == "smote":
        k_neighbors = 5
        if y_train is not None:
            n_pos = int(np.sum(y_train == 1))
            k_neighbors = max(1, min(5, n_pos - 1))
        steps.append(("smote", SMOTE(k_neighbors=k_neighbors, random_state=random_state)))

    clf = build_estimator(
        model_name=model_name,
        params=params,
        use_class_weight=use_class_weight,
        y_train=y_train,
        random_state=random_state,
    )
    steps.append(("clf", clf))
    return ImbPipeline(steps=steps)


def get_param_grid(model_name: str) -> List[Dict]:
    if model_name == "RandomForest":
        return [
            {"n_estimators": 300, "max_depth": 10, "min_samples_split": 5, "min_samples_leaf": 3, "max_features": "sqrt"},
            {"n_estimators": 300, "max_depth": 20, "min_samples_split": 5, "min_samples_leaf": 5, "max_features": "sqrt"},
            {"n_estimators": 500, "max_depth": 15, "min_samples_split": 10, "min_samples_leaf": 4, "max_features": "sqrt"},
            {"n_estimators": 300, "max_depth": None, "min_samples_split": 5, "min_samples_leaf": 3, "max_features": 0.1},
        ]
    if model_name == "XGBoost":
        return [
            {"n_estimators": 150, "learning_rate": 0.03, "max_depth": 3, "subsample": 0.8, "colsample_bytree": 0.6, "reg_alpha": 0.5, "reg_lambda": 2.0},
            {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3, "subsample": 0.8, "colsample_bytree": 0.6, "reg_alpha": 0.5, "reg_lambda": 2.0},
            {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 5, "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 0.1, "reg_lambda": 1.0},
            {"n_estimators": 300, "learning_rate": 0.03, "max_depth": 4, "subsample": 0.7, "colsample_bytree": 0.5, "reg_alpha": 1.0, "reg_lambda": 3.0},
        ]
    if model_name == "MLP":
        return [
            {"hidden_layer_sizes": (64, 32), "alpha": 1e-3, "learning_rate_init": 1e-3, "batch_size": 32, "activation": "relu"},
            {"hidden_layer_sizes": (128, 64), "alpha": 1e-3, "learning_rate_init": 1e-3, "batch_size": 32, "activation": "relu"},
            {"hidden_layer_sizes": (128, 64), "alpha": 1e-2, "learning_rate_init": 5e-4, "batch_size": 32, "activation": "relu"},
            {"hidden_layer_sizes": (64,), "alpha": 1e-2, "learning_rate_init": 1e-3, "batch_size": 64, "activation": "tanh"},
        ]
    raise ValueError(f"Unsupported model name: {model_name}")