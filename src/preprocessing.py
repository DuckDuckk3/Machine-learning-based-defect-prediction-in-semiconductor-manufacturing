from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


class SECOMPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        missing_threshold: float = 0.50,
        impute_strategy: str = "median",
        add_missing_indicators: bool = False,
        remove_constant: bool = True,
        near_constant_dominance: Optional[float] = None,
        corr_threshold: Optional[float] = None,
        scale: bool = False,
    ) -> None:
        self.missing_threshold = missing_threshold
        self.impute_strategy = impute_strategy
        self.add_missing_indicators = add_missing_indicators
        self.remove_constant = remove_constant
        self.near_constant_dominance = near_constant_dominance
        self.corr_threshold = corr_threshold
        self.scale = scale

    def fit(self, X, y=None):
        df = self._to_dataframe(X)
        self.raw_feature_names_ = list(df.columns)

        miss_frac = df.isna().mean(axis=0)
        keep_mask = miss_frac <= self.missing_threshold
        self.missing_kept_cols_ = df.columns[keep_mask].tolist()
        df_kept = df[self.missing_kept_cols_]

        self.indicator_cols_: List[str] = []
        if self.add_missing_indicators:
            self.indicator_cols_ = df_kept.columns[df_kept.isna().any(axis=0)].tolist()

        self.imputer_ = SimpleImputer(strategy=self.impute_strategy, keep_empty_features=True)
        arr_imp = self.imputer_.fit_transform(df_kept)
        df_imp = pd.DataFrame(arr_imp, columns=self.missing_kept_cols_, index=df_kept.index)

        keep_var_cols = list(df_imp.columns)
        if self.remove_constant:
            stds = df_imp.std(axis=0, ddof=0)
            keep_var_cols = stds[stds > 0.0].index.tolist()
        if self.near_constant_dominance is not None:
            filtered = []
            for col in keep_var_cols:
                top_freq = float(df_imp[col].value_counts(normalize=True).iloc[0])
                if top_freq < self.near_constant_dominance:
                    filtered.append(col)
            keep_var_cols = filtered
        self.variance_kept_cols_ = keep_var_cols

        df_var = df_imp[self.variance_kept_cols_]
        self.corr_kept_cols_ = list(self.variance_kept_cols_)
        if self.corr_threshold is not None and df_var.shape[1] > 1:
            corr = df_var.corr().abs().fillna(0.0)
            upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
            to_drop = {col for col in upper.columns if (upper[col] >= self.corr_threshold).any()}
            self.corr_kept_cols_ = [c for c in self.variance_kept_cols_ if c not in to_drop]

        df_final = df_var[self.corr_kept_cols_]
        self.scaler_ = None
        if self.scale:
            self.scaler_ = StandardScaler()
            self.scaler_.fit(df_final.to_numpy(dtype=np.float64))

        self.output_feature_names_ = list(self.corr_kept_cols_) + [
            f"MissingInd_{c}" for c in self.indicator_cols_
        ]
        return self

    def transform(self, X):
        df = self._to_dataframe(X, fallback_cols=self.raw_feature_names_)
        df_kept = df[self.missing_kept_cols_]
        ind_arr = None
        if self.add_missing_indicators and self.indicator_cols_:
            ind_arr = df_kept[self.indicator_cols_].isna().astype(np.float64).to_numpy()

        arr_imp = self.imputer_.transform(df_kept)
        df_imp = pd.DataFrame(arr_imp, columns=self.missing_kept_cols_, index=df_kept.index)
        arr_final = df_imp[self.corr_kept_cols_].to_numpy(dtype=np.float64)

        if self.scaler_ is not None:
            arr_final = self.scaler_.transform(arr_final)

        if ind_arr is not None:
            arr_final = np.hstack([arr_final, ind_arr])
        return arr_final

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.array(self.output_feature_names_, dtype=object)

    @staticmethod
    def _to_dataframe(X, fallback_cols: Optional[List[str]] = None) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        cols = fallback_cols if fallback_cols is not None else [f"Sensor_{i + 1:03d}" for i in range(X.shape[1])]
        return pd.DataFrame(X, columns=cols)