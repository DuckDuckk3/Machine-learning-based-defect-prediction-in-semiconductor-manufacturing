import re
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.config import SECOM_DATA_FILE, SECOM_LABELS_FILE, SECOM_NAMES_FILE


def load_secom_dataset(
    data_path: Path = SECOM_DATA_FILE,
    labels_path: Path = SECOM_LABELS_FILE,
    names_path: Path = SECOM_NAMES_FILE,
    sort_chronologically: bool = True,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series, Dict]:
    missing_files = [str(p) for p in [data_path, labels_path] if not p.exists()]
    if missing_files:
        raise FileNotFoundError(
            f"Missing SECOM raw files: {missing_files}. "
            "Download from https://archive.ics.uci.edu/dataset/179/secom "
            "and place them into data/raw/."
        )

    X = pd.read_csv(data_path, sep=r"\s+", header=None, na_values=["NaN", "nan", ""])
    X.columns = [f"Sensor_{i + 1:03d}" for i in range(X.shape[1])]
    X = X.apply(pd.to_numeric, errors="raise")

    raw_labels = pd.read_csv(
        labels_path,
        sep=r"\s+",
        header=None,
        names=["raw_label", "timestamp_str"],
        quotechar='"',
    )
    if len(X) != len(raw_labels):
        raise ValueError(
            f"Row count mismatch: secom.data has {len(X)} rows, "
            f"secom_labels.data has {len(raw_labels)} rows."
        )

    unique_raw = sorted(raw_labels["raw_label"].unique().tolist())
    if unique_raw != [-1, 1]:
        raise ValueError(f"Unexpected label values: {unique_raw}. Expected [-1, 1].")

    y = raw_labels["raw_label"].map({-1: 0, 1: 1}).astype(int)
    y.name = "target_fail"

    timestamps = pd.to_datetime(
        raw_labels["timestamp_str"].astype(str).str.strip('"'),
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )
    if timestamps.isna().any():
        fallback = pd.to_datetime(
            raw_labels["timestamp_str"].astype(str).str.strip('"'),
            dayfirst=True,
            errors="coerce",
        )
        timestamps = timestamps.fillna(fallback)
    timestamps.name = "timestamp"

    is_monotonic_raw = bool(timestamps.is_monotonic_increasing)
    out_of_order_count = int((timestamps.diff().dropna() < pd.Timedelta(0)).sum())
    duplicate_timestamps = int(timestamps.duplicated().sum())

    names_summary = ""
    if names_path.exists():
        text = names_path.read_text(encoding="utf-8", errors="ignore")
        names_summary = re.sub(r"\s+", " ", text).strip()[:600]

    if sort_chronologically and not is_monotonic_raw:
        order = np.argsort(timestamps.to_numpy(), kind="mergesort")
        X = X.iloc[order].reset_index(drop=True)
        y = y.iloc[order].reset_index(drop=True)
        timestamps = timestamps.iloc[order].reset_index(drop=True)

    metadata = {
        "n_observations": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_pass": int((y == 0).sum()),
        "n_fail": int((y == 1).sum()),
        "fail_rate": float(y.mean()),
        "total_cells": int(X.size),
        "missing_cells": int(X.isna().sum().sum()),
        "missing_pct": float(X.isna().sum().sum() / X.size * 100.0),
        "duplicate_rows_features": int(X.duplicated().sum()),
        "timestamp_missing": int(timestamps.isna().sum()),
        "timestamp_min": str(timestamps.min()),
        "timestamp_max": str(timestamps.max()),
        "timestamp_monotonic_raw": is_monotonic_raw,
        "out_of_order_steps_raw": out_of_order_count,
        "duplicate_timestamps": duplicate_timestamps,
        "names_file_present": bool(names_path.exists()),
        "names_excerpt": names_summary,
    }
    return X, y, timestamps, metadata