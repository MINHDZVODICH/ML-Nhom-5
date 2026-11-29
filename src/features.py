"""Shared data loading, fold indices, and leak-free fold features for S6E11."""

from dataclasses import dataclass
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.model_selection import StratifiedKFold

BOOL_COLS = [
    "is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
    "billing_shipping_mismatch", "is_ai_generated_scam_attempt",
]
CAT_COLS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
FLOAT_COLS_2D = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"]
FLOAT_COLS_1D = ["velocity_score", "merchant_risk_score"]
FLOAT_COLS = FLOAT_COLS_2D + FLOAT_COLS_1D
INT_COLS = [
    "customer_age", "card_age_months", "time_of_day_hour", "day_of_week",
    "txn_count_last_24h", "cvv_retry_count", "prior_disputes",
]
TARGET = "is_fraud"
PROB_EPS = 1e-6
HIGH_CARDINALITY = 256
ORIGINAL_FILENAME = "credit_card_fraud_2026.csv"


@dataclass(frozen=True)
class FeatureConfig:
    integers: bool = False
    floats: bool = False
    original: bool = False
    logit_te: bool = False
    smooth_low: float = 20.0
    smooth_high: float = 20.0


V1_CONFIG = FeatureConfig()
# Selected by the Fold-1 comparison in feature_ablation_v2.txt.
V2_CONFIG = FeatureConfig(integers=True, floats=True, logit_te=True, smooth_high=50.0)


def find_data_dir() -> Path:
    candidates = [
        Path("data"),
        Path("/kaggle/input/playground-series-s6e11"),
        Path("/kaggle/input/datasets/tnghonglm/read-csv"),
    ]
    kaggle_dirs = (p.parent for p in Path("/kaggle/input").rglob("train.csv"))
    for path in chain(candidates, kaggle_dirs):
        if (path / "train.csv").is_file() and (path / "test.csv").is_file():
            return path
    raise FileNotFoundError("Không tìm thấy cặp train.csv và test.csv. Dùng --data-dir.")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Convert boolean flags to numeric 0/1 and preserve missing flags as NaN."""
    out = df.copy()
    for col in BOOL_COLS:
        out[col] = out[col].astype(np.float32 if out[col].isna().any() else np.int8)
    return out


def load_data(data_dir: str | Path | None = None) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Return (X, y, X_test) in CSV order, with shared categorical dtypes."""
    path = Path(data_dir) if data_dir is not None else find_data_dir()
    train = add_features(pd.read_csv(path / "train.csv"))
    test = add_features(pd.read_csv(path / "test.csv"))
    for col in CAT_COLS:
        categories = pd.Index(train[col].dropna().unique()).union(test[col].dropna().unique()).sort_values()
        dtype = pd.CategoricalDtype(categories)
        train[col] = train[col].astype(dtype)
        test[col] = test[col].astype(dtype)
    X = train.drop(columns=["id", TARGET])
    return X, train[TARGET].astype(int), test.loc[:, X.columns]


def get_folds(y, n_splits: int, seed: int = 42):
    """Yield positional (train, validation) indices shared by all models."""
    return StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(y, y)


def _build_digit_keys(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Use the magnitude of signed values for digits and -1 for missing keys."""
    keys = {}
    for col in FLOAT_COLS:
        values = np.abs(df[col].to_numpy(dtype=np.float64, na_value=np.nan))
        missing = ~np.isfinite(values)
        values[missing] = 0
        integer = np.floor(values + 1e-9).astype(np.int64)
        digits = {"int": integer}
        if col in FLOAT_COLS_2D:
            scaled = np.rint(values * 100).astype(np.int64)
            safe = np.where(values > 0, values, 1.0)
            exponent = np.floor(np.log10(safe))
            lead = np.floor(safe / np.power(10.0, exponent) + 1e-9).astype(np.int64)
            digits.update(cents=scaled % 100, tenths=scaled // 10 % 10, hundredths=scaled % 10,
                          ones=integer % 10, tens=integer // 10 % 10, lead=np.where(values > 0, lead, 0))
        else:
            scaled = np.rint(values * 10).astype(np.int64)
            digits.update(tenths=scaled % 10, ones=integer % 10, tens=integer // 10 % 10)
        for suffix, digit in digits.items():
            keys[f"{col}__{suffix}"] = np.where(missing, -1, digit)
    return keys


def _float_features(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    features = {}
    for col in FLOAT_COLS:
        values = np.abs(frame[col].to_numpy(dtype=np.float64, na_value=np.nan))
        valid = np.isfinite(values)
        positive = valid & (values > 0)
        scaled = np.rint(values * 100)
        features[f"{col}__hundreds"] = np.where(valid, np.floor(values + 1e-9) // 100 % 10, -1)
        features[f"{col}__exp10"] = np.where(positive, np.floor(np.log10(np.where(positive, values, 1))), np.nan)
        features[f"{col}__round00"] = np.where(valid, scaled % 100 == 0, np.nan)
        features[f"{col}__round99"] = np.where(valid, scaled % 100 == 99, np.nan)
    return features


def load_original(path: str | Path, X: pd.DataFrame, X_test: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Load the public labeled source, excluding exact competition row matches."""
    original = add_features(pd.read_csv(path, usecols=[*X.columns, TARGET]))
    if not original[TARGET].isin([0, 1]).all() or original.empty:
        raise ValueError("Dữ liệu gốc phải có nhãn nhị phân is_fraud.")
    dtypes = {col: str if col in CAT_COLS else np.float64 for col in X.columns}

    def row_hash(frame):
        rows = frame.loc[:, X.columns].astype(dtypes)
        return pd.util.hash_pandas_object(rows, index=False)

    hashes = row_hash(original)
    matched = hashes.isin(row_hash(X)) | hashes.isin(row_hash(X_test))
    return original.loc[~matched].reset_index(drop=True), int(matched.sum())


def _encode_key(keys, labels, config, inner_splits=(), counts=False):
    """Factorize keys once, then estimate rates/counts on each fit partition."""
    train_key, *others = (np.asarray(k) for k in keys)
    sizes = np.cumsum([len(train_key), *(len(k) for k in others)])[:-1]
    all_codes, unique = pd.factorize(np.concatenate([train_key, *others]), use_na_sentinel=False)
    train_code, *other_codes = np.split(all_codes, sizes)

    def fit(codes, y):
        count = np.bincount(codes, minlength=len(unique))
        hits = np.bincount(codes, weights=y, minlength=len(unique))
        smooth = config.smooth_high if np.count_nonzero(count) >= HIGH_CARDINALITY else config.smooth_low
        return (hits + smooth * y.mean()) / (count + smooth), count

    def encode(rate, count, codes):
        te = rate[codes]
        if config.logit_te:
            te = logit(np.clip(te, PROB_EPS, 1 - PROB_EPS))
        return te.astype(np.float32), np.log1p(count[codes]).astype(np.float32) if counts else None

    rate, count = fit(train_code, labels)
    result = [encode(rate, count, codes) for codes in other_codes]
    if inner_splits:
        oof = np.empty(len(labels), dtype=np.float32)
        logcount = np.empty_like(oof) if counts else None
        for fit_idx, hold_idx in inner_splits:
            fold_rate, fold_count = fit(train_code[fit_idx], labels[fit_idx])
            fold_te, fold_logcount = encode(fold_rate, fold_count, train_code[hold_idx])
            oof[hold_idx] = fold_te
            if counts:
                logcount[hold_idx] = fold_logcount
        result.insert(0, (oof, logcount))
    return result


def add_fold_features(X_tr, y_tr, X_val, X_test, *, config=V2_CONFIG, original=None):
    """Build v2 features using outer-train labels and five inner folds (seed 123).

    Pass the data frame returned by load_original when config.original is enabled.
    Each returned frame preserves its input row order and index.
    """
    if config.smooth_low <= 0 or config.smooth_high <= 0:
        raise ValueError("TE smoothing must be positive")
    if config.original and (original is None or original.empty):
        raise ValueError("Original TE requires a nonempty public source from load_original")

    frames = (X_tr, X_val, X_test)
    digits = [_build_digit_keys(frame) for frame in frames]
    added = [{}, {}, {}]
    labels = np.asarray(y_tr, dtype=np.float64)
    splits = list(get_folds(labels, 5, seed=123))

    def add_te(name, keys, counts=False):
        encodings = _encode_key(keys, labels, config, splits, counts)
        for columns, (te, logcount) in zip(added, encodings, strict=True):
            columns[f"te_{name}"] = te
            if counts:
                columns[f"logcount_{name}"] = logcount

    for name in digits[0]:
        add_te(name, [keys[name] for keys in digits])

    if config.integers:
        for col in INT_COLS:
            add_te(col, [frame[col] for frame in frames], counts=True)
        for columns, frame in zip(added, frames, strict=True):
            columns["card_age_months__mod12"] = frame["card_age_months"] % 12
            columns["customer_age__mod10"] = frame["customer_age"] % 10

    if config.floats:
        for col in FLOAT_COLS:
            add_te(f"{col}__exact", [frame[col] for frame in frames])
        for columns, frame in zip(added, frames, strict=True):
            columns.update(_float_features(frame))

    if config.original:
        original_y = original[TARGET].to_numpy(dtype=np.float64)
        for col in X_tr.columns:
            keys = [original[col], *(frame[col] for frame in frames)]
            for columns, (te, _) in zip(added, _encode_key(keys, original_y, config), strict=True):
                columns[f"orig_te_{col}"] = te

    return tuple(pd.concat([frame, pd.DataFrame(columns, index=frame.index)], axis=1)
                 for frame, columns in zip(frames, added, strict=True))


def add_fold_digit_te(X_tr, y_tr, X_val, X_test, smooth: float = 20.0):
    """Notebook-compatible wrapper for the 36 v1 digit encodings."""
    config = FeatureConfig(smooth_low=smooth, smooth_high=smooth)
    return add_fold_features(X_tr, y_tr, X_val, X_test, config=config)
