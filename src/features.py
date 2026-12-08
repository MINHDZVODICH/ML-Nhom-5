"""Shared data loading, fold splitting, and leak-free in-fold feature engineering.

SHARED MODULE — Do not modify during individual model optimization so every
team member trains and evaluates on identical folds and feature contracts.
"""

from dataclasses import dataclass
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.model_selection import StratifiedKFold

from .config import (
    BOOL_COLS,
    CAT_COLS,
    DEFAULT_DATA_DIR,
    FLOAT_COLS,
    FLOAT_COLS_1D,
    FLOAT_COLS_2D,
    HIGH_CARDINALITY,
    ID_COL,
    INNER_TE_SEED,
    INNER_TE_SPLITS,
    INT_COLS,
    N_SPLITS,
    ORIGINAL_FILENAME,
    PROB_EPS,
    SPLIT_SEED,
    TARGET,
)


@dataclass(frozen=True)
class FeatureConfig:
    """Toggle feature groups and target-encoding parameters."""

    integers: bool = False
    floats: bool = False
    original: bool = False
    logit_te: bool = False
    smooth_low: float = 20.0
    smooth_high: float = 20.0


V1_CONFIG = FeatureConfig()
# Selected by Fold-1 forward selection (feature_ablation_v2.txt / feature_selection.py).
V2_CONFIG = FeatureConfig(integers=True, floats=True, logit_te=True, smooth_high=50.0)


def find_data_dir() -> Path:
    """Locate train.csv and test.csv locally or inside Kaggle input directories."""
    candidates = [
        DEFAULT_DATA_DIR,
        Path("data"),
        Path("/kaggle/input/playground-series-s6e11"),
        Path("/kaggle/input/datasets/tnghonglm/read-csv"),
    ]
    kaggle_root = Path("/kaggle/input")
    kaggle_dirs = (p.parent for p in kaggle_root.rglob("train.csv")) if kaggle_root.exists() else ()
    for path in chain(candidates, kaggle_dirs):
        if (path / "train.csv").is_file() and (path / "test.csv").is_file():
            return path
    raise FileNotFoundError("Missing train.csv and test.csv. Pass --data-dir explicitly.")


def normalize_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Convert boolean flags to numeric 0/1 while preserving missing entries as NaN."""
    out = df.copy()
    for col in BOOL_COLS:
        out[col] = out[col].astype(np.float32 if out[col].isna().any() else np.int8)
    return out


# Backward-compatible alias for existing callers/notebooks.
add_features = normalize_flags


def load_data(data_dir: str | Path | None = None) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Return (X, y, X_test) in CSV row order with unified CategoricalDtype columns."""
    path = Path(data_dir) if data_dir is not None else find_data_dir()
    train = normalize_flags(pd.read_csv(path / "train.csv"))
    test = normalize_flags(pd.read_csv(path / "test.csv"))
    for col in CAT_COLS:
        categories = (
            pd.Index(train[col].dropna().unique())
            .union(test[col].dropna().unique())
            .sort_values()
        )
        dtype = pd.CategoricalDtype(categories)
        train[col] = train[col].astype(dtype)
        test[col] = test[col].astype(dtype)
    X = train.drop(columns=[ID_COL, TARGET])
    return X, train[TARGET].astype(int), test.loc[:, X.columns]


def get_folds(y, n_splits: int = N_SPLITS, seed: int = SPLIT_SEED):
    """Yield positional (train_idx, val_idx) pairs shared across all models."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(y, y)


def build_digit_keys(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Decompose the 6 float columns into 36 digit keys (-1 for missing, abs for negatives)."""
    keys: dict[str, np.ndarray] = {}
    for col in FLOAT_COLS:
        values = np.abs(df[col].to_numpy(dtype=np.float64, na_value=np.nan))
        missing = ~np.isfinite(values)
        values[missing] = 0.0
        integer = np.floor(values + 1e-9).astype(np.int64)
        digits = {"int": integer}
        if col in FLOAT_COLS_2D:
            scaled = np.rint(values * 100).astype(np.int64)
            safe = np.where(values > 0, values, 1.0)
            exponent = np.floor(np.log10(safe))
            lead = np.floor(safe / np.power(10.0, exponent) + 1e-9).astype(np.int64)
            digits.update(
                cents=scaled % 100,
                tenths=scaled // 10 % 10,
                hundredths=scaled % 10,
                ones=integer % 10,
                tens=integer // 10 % 10,
                lead=np.where(values > 0, lead, 0),
            )
        else:
            scaled = np.rint(values * 10).astype(np.int64)
            digits.update(tenths=scaled % 10, ones=integer % 10, tens=integer // 10 % 10)
        for suffix, digit in digits.items():
            keys[f"{col}__{suffix}"] = np.where(missing, -1, digit)
    return keys


def _float_extra_features(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Build magnitude, hundreds-digit, and rounding-flag features for float columns."""
    features: dict[str, np.ndarray] = {}
    for col in FLOAT_COLS:
        values = np.abs(frame[col].to_numpy(dtype=np.float64, na_value=np.nan))
        valid = np.isfinite(values)
        positive = valid & (values > 0)
        scaled = np.rint(values * 100)
        features[f"{col}__hundreds"] = np.where(valid, np.floor(values + 1e-9) // 100 % 10, -1)
        features[f"{col}__exp10"] = np.where(
            positive, np.floor(np.log10(np.where(positive, values, 1.0))), np.nan
        )
        features[f"{col}__round00"] = np.where(valid, scaled % 100 == 0, np.nan)
        features[f"{col}__round99"] = np.where(valid, scaled % 100 == 99, np.nan)
    return features


def load_original(
    path: str | Path, X: pd.DataFrame, X_test: pd.DataFrame
) -> tuple[pd.DataFrame, int]:
    """Load external source rows while excluding exact feature matches with competition data."""
    original = normalize_flags(pd.read_csv(path, usecols=[*X.columns, TARGET]))
    if not original[TARGET].isin([0, 1]).all() or original.empty:
        raise ValueError("Original dataset must contain non-empty binary is_fraud labels.")
    dtypes = {col: str if col in CAT_COLS else np.float64 for col in X.columns}

    def row_hash(frame: pd.DataFrame) -> pd.Series:
        return pd.util.hash_pandas_object(frame.loc[:, X.columns].astype(dtypes), index=False)

    hashes = row_hash(original)
    matched = hashes.isin(row_hash(X)) | hashes.isin(row_hash(X_test))
    return original.loc[~matched].reset_index(drop=True), int(matched.sum())


def _encode_key(keys, labels, config: FeatureConfig, inner_splits=(), counts: bool = False):
    """Cross-fit smoothed target encoding and optional log1p frequency counts."""
    train_key, *others = (np.asarray(k) for k in keys)
    sizes = np.cumsum([len(train_key), *(len(k) for k in others)])[:-1]
    all_codes, unique = pd.factorize(np.concatenate([train_key, *others]), use_na_sentinel=False)
    train_code, *other_codes = np.split(all_codes, sizes)

    def fit_table(codes: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        count = np.bincount(codes, minlength=len(unique))
        hits = np.bincount(codes, weights=y, minlength=len(unique))
        smooth = config.smooth_high if np.count_nonzero(count) >= HIGH_CARDINALITY else config.smooth_low
        return (hits + smooth * y.mean()) / (count + smooth), count

    def transform_codes(rate: np.ndarray, count: np.ndarray, codes: np.ndarray):
        te = rate[codes]
        if config.logit_te:
            te = logit(np.clip(te, PROB_EPS, 1.0 - PROB_EPS))
        log_count = np.log1p(count[codes]).astype(np.float32) if counts else None
        return te.astype(np.float32), log_count

    full_rate, full_count = fit_table(train_code, labels)
    encoded = [transform_codes(full_rate, full_count, codes) for codes in other_codes]
    if inner_splits:
        oof_te = np.empty(len(labels), dtype=np.float32)
        oof_count = np.empty_like(oof_te) if counts else None
        for fit_idx, hold_idx in inner_splits:
            fold_rate, fold_count = fit_table(train_code[fit_idx], labels[fit_idx])
            fold_te, fold_logcount = transform_codes(fold_rate, fold_count, train_code[hold_idx])
            oof_te[hold_idx] = fold_te
            if counts:
                oof_count[hold_idx] = fold_logcount
        encoded.insert(0, (oof_te, oof_count))
    return encoded


def add_fold_features(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    *,
    config: FeatureConfig = V2_CONFIG,
    original: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build leak-free fold features using inner 5-fold OOF TE on outer-train."""
    if config.smooth_low <= 0 or config.smooth_high <= 0:
        raise ValueError("TE smoothing parameters must be positive.")
    if config.original and (original is None or original.empty):
        raise ValueError("Original TE requires a non-empty dataframe from load_original().")

    frames = (X_tr, X_val, X_test)
    digits = [build_digit_keys(frame) for frame in frames]
    added: list[dict[str, np.ndarray]] = [{}, {}, {}]
    labels = np.asarray(y_tr, dtype=np.float64)
    inner_splits = list(get_folds(labels, INNER_TE_SPLITS, seed=INNER_TE_SEED))

    def append_te(name: str, key_arrays, counts: bool = False) -> None:
        encodings = _encode_key(key_arrays, labels, config, inner_splits, counts=counts)
        for col_map, (te, log_count) in zip(added, encodings, strict=True):
            col_map[f"te_{name}"] = te
            if counts:
                col_map[f"logcount_{name}"] = log_count

    for name in digits[0]:
        append_te(name, [key_map[name] for key_map in digits])

    if config.integers:
        for col in INT_COLS:
            append_te(col, [frame[col] for frame in frames], counts=True)
        for col_map, frame in zip(added, frames, strict=True):
            col_map["card_age_months__mod12"] = frame["card_age_months"] % 12
            col_map["customer_age__mod10"] = frame["customer_age"] % 10

    if config.floats:
        for col in FLOAT_COLS:
            append_te(f"{col}__exact", [frame[col] for frame in frames])
        for col_map, frame in zip(added, frames, strict=True):
            col_map.update(_float_extra_features(frame))

    if config.original:
        original_y = original[TARGET].to_numpy(dtype=np.float64)
        for col in X_tr.columns:
            keys = [original[col], *(frame[col] for frame in frames)]
            for col_map, (te, _) in zip(added, _encode_key(keys, original_y, config), strict=True):
                col_map[f"orig_te_{col}"] = te

    return tuple(
        pd.concat([frame, pd.DataFrame(col_map, index=frame.index)], axis=1)
        for frame, col_map in zip(frames, added, strict=True)
    )
