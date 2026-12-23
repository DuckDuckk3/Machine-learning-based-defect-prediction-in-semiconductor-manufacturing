from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from src.config import (
    INITIAL_ROLLING_RATIO,
    MIN_RECOMMENDED_VAL_FAILS,
    N_ROLLING_BLOCKS,
    RANDOM_STATE,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)


def make_chronological_split(
    y: pd.Series,
    timestamps: pd.Series,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
) -> Dict:
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1.0.")

    n = len(y)
    train_end = int(np.floor(n * train_ratio))
    val_end = int(np.floor(n * (train_ratio + val_ratio)))

    train_idx = np.arange(0, train_end)
    val_idx = np.arange(train_end, val_end)
    dev_idx = np.arange(0, val_end)
    test_idx = np.arange(val_end, n)

    stats = []
    for name, idx in [
        ("train_60pct", train_idx),
        ("val_10pct", val_idx),
        ("dev_70pct", dev_idx),
        ("test_30pct", test_idx),
    ]:
        y_sub = y.iloc[idx]
        t_sub = timestamps.iloc[idx]
        stats.append(
            {
                "partition": name,
                "start_idx": int(idx[0]),
                "end_idx": int(idx[-1]),
                "n_units": int(len(idx)),
                "n_pass": int((y_sub == 0).sum()),
                "n_fail": int((y_sub == 1).sum()),
                "fail_rate_pct": float(y_sub.mean() * 100.0),
                "start_time": str(t_sub.min()),
                "end_time": str(t_sub.max()),
            }
        )

    val_fails = int((y.iloc[val_idx] == 1).sum())
    warning_msg = ""
    if val_fails < MIN_RECOMMENDED_VAL_FAILS:
        warning_msg = (
            f"Validation slice has only {val_fails} FAIL observations "
            f"(< {MIN_RECOMMENDED_VAL_FAILS}). Single-slice tuning and F2 threshold "
            "selection have high variance; use dev_rolling_cv out-of-fold calibration "
            "inside the 70% development window while keeping the 30% hold-out untouched."
        )

    return {
        "train_idx": train_idx,
        "val_idx": val_idx,
        "dev_idx": dev_idx,
        "test_idx": test_idx,
        "stats_df": pd.DataFrame(stats),
        "val_fails": val_fails,
        "warning": warning_msg,
    }


def make_rolling_origin_splits(
    dev_indices: np.ndarray,
    timestamps: pd.Series,
    y: pd.Series,
    initial_ratio: float = INITIAL_ROLLING_RATIO,
    n_blocks: int = N_ROLLING_BLOCKS,
) -> List[Dict]:
    n_total = len(y)
    init_end = min(int(np.floor(n_total * initial_ratio)), len(dev_indices) // 2)
    remainder = dev_indices[init_end:]
    block_chunks = np.array_split(remainder, n_blocks)

    splits = []
    seen_end = init_end
    for i, test_block in enumerate(block_chunks, start=1):
        tr_idx = dev_indices[:seen_end]
        seen_end += len(test_block)
        t_start = timestamps.iloc[test_block].min()
        t_end = timestamps.iloc[test_block].max()
        splits.append(
            {
                "block": i,
                "train_idx": tr_idx,
                "test_idx": test_block,
                "n_train": int(len(tr_idx)),
                "n_test": int(len(test_block)),
                "n_train_fail": int(y.iloc[tr_idx].sum()),
                "n_test_fail": int(y.iloc[test_block].sum()),
                "block_label": f"B{i}: {t_start.strftime('%d %b')}-{t_end.strftime('%d %b')}\n(n={len(test_block)}, f={int(y.iloc[test_block].sum())})",
            }
        )
    return splits


def make_random_stratified_split(
    y: pd.Series,
    test_ratio: float = TEST_RATIO,
    random_state: int = RANDOM_STATE,
) -> Tuple[np.ndarray, np.ndarray]:
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_ratio, random_state=random_state)
    train_idx, test_idx = next(splitter.split(np.zeros(len(y)), y.to_numpy()))
    return train_idx, test_idx