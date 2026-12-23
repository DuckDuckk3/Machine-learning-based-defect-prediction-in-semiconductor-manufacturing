import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif

from src.config import RANDOM_STATE


class TopKFeatureSelector(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        k: int = 30,
        method: str = "mutual_info",
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.k = k
        self.method = method
        self.random_state = random_state

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=int)
        n_features = X_arr.shape[1]
        k_eff = min(self.k, n_features)

        if self.method == "mutual_info":
            scores = mutual_info_classif(X_arr, y_arr, random_state=self.random_state)
        elif self.method == "rf_importance":
            rf = RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced_subsample",
                random_state=self.random_state,
                n_jobs=-1,
            )
            rf.fit(X_arr, y_arr)
            scores = rf.feature_importances_
        else:
            raise ValueError(f"Unsupported feature selection method: {self.method}")

        self.scores_ = np.asarray(scores, dtype=float)
        self.selected_indices_ = np.argsort(self.scores_)[::-1][:k_eff]
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        return X_arr[:, self.selected_indices_]