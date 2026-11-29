"""The 60-column v1 feature contract, with nested cross-fitted target encoding.

An encoder fits on ONE outer training fold. Neither validation nor test data
is accepted by fit_transform. Persist this object alongside that fold's models.
Minh's v2 factory can implement the same fit_transform(X, y)/transform(X) API.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

BOOL_COLS = [
    "is_foreign_transaction", "is_new_merchant", "used_vpn",
    "ip_country_mismatch", "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]
CAT_COLS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
FLOAT_COLS_2D = [
    "amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd",
]
FLOAT_COLS_1D = ["velocity_score", "merchant_risk_score"]
BASE_COLS = [
    "amount_usd", "hours_since_last_txn", "txn_count_last_24h",
    "distance_from_home_km", "card_age_months", "customer_age",
    "account_balance_usd", "cvv_retry_count", "velocity_score",
    "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes",
    *CAT_COLS, *BOOL_COLS,
]
NUM_COLS = [c for c in BASE_COLS if c not in CAT_COLS and c not in BOOL_COLS]
MISSING_CATEGORY = "__MISSING__"
UNKNOWN_CATEGORY = "__UNKNOWN__"


def validate_feature_columns(frame: pd.DataFrame) -> None:
    missing = sorted(set(BASE_COLS) - set(frame.columns))
    extra = sorted(set(frame.columns) - set(BASE_COLS))
    if missing or extra:
        raise ValueError(f"Feature schema mismatch: missing={missing}, extra={extra}")


def build_digit_keys(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Keep the notebook's 36 keys; missing/negative values get separate buckets."""
    keys: dict[str, np.ndarray] = {}
    for col, digits in [(c, 2) for c in FLOAT_COLS_2D] + [(c, 1) for c in FLOAT_COLS_1D]:
        vals = frame[col].to_numpy(dtype=np.float64)
        finite = np.isfinite(vals)
        valid = finite & (vals >= 0)
        scale = 10 ** digits
        if np.any(np.abs(vals[finite]) > np.iinfo(np.int64).max / scale / 2):
            raise ValueError(f"Values in {col} are too large for digit encoding")
        safe = np.where(valid, vals, 0.0)
        integer = np.floor(safe + 1e-9).astype(np.int64)
        scaled = np.rint(safe * scale).astype(np.int64)
        parts = {"int": integer, "ones": integer % 10, "tens": (integer // 10) % 10}
        if digits == 2:
            parts.update(cents=scaled % 100, tenths=(scaled // 10) % 10, hundredths=scaled % 10)
            positive = np.where(safe > 0, safe, 1.0)
            exp10 = np.floor(np.log10(positive))
            parts["lead"] = np.where(
                safe > 0, np.floor(positive / (10.0 ** exp10) + 1e-9), 0,
            ).astype(np.int64)
        else:
            parts["tenths"] = scaled % 10
        for suffix, values in parts.items():
            values = values.copy()
            values[~finite] = -1
            values[finite & ~valid] = -2
            keys[f"{col}__{suffix}"] = values
    return keys


class DigitTargetEncoder:
    version = "v1_60_columns"

    def __init__(self, smooth: float = 20.0, inner_folds: int = 5, seed: int = 123):
        self.smooth = smooth
        self.inner_folds = inner_folds
        self.seed = seed

    def _base(self, frame: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        validate_feature_columns(frame)
        out = frame.loc[:, BASE_COLS].copy()
        for col in NUM_COLS:
            out[col] = pd.to_numeric(out[col], errors="raise").replace([np.inf, -np.inf], np.nan)
        for col in BOOL_COLS:
            values = out[col].astype("string").str.lower().map(
                {"true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0}
            )
            invalid = out[col].notna() & values.isna()
            if invalid.any():
                raise ValueError(f"Invalid boolean values in {col}")
            out[col] = values.fillna(-1).astype(np.int8)
        if fit:
            self.categories_ = {}
        for col in CAT_COLS:
            values = out[col].astype("string").fillna(MISSING_CATEGORY)
            if fit:
                self.categories_[col] = sorted(set(values) | {MISSING_CATEGORY, UNKNOWN_CATEGORY})
            categories = self.categories_[col]
            values = values.where(values.isin(categories), UNKNOWN_CATEGORY)
            out[col] = pd.Categorical(values, categories=categories)
        return out

    def _table(self, keys: np.ndarray, y: np.ndarray) -> pd.Series:
        stats = pd.DataFrame({"key": keys, "y": y}).groupby("key", sort=False)["y"].agg(["sum", "count"])
        return (stats["sum"] + self.smooth * float(y.mean())) / (stats["count"] + self.smooth)

    @staticmethod
    def _map(keys: np.ndarray, table: pd.Series, prior: float) -> np.ndarray:
        return pd.Series(keys).map(table).fillna(prior).to_numpy(dtype=np.float32)

    @staticmethod
    def _finish(frame: pd.DataFrame) -> pd.DataFrame:
        cols = frame.select_dtypes(include=["number"]).columns
        frame[cols] = frame[cols].astype(np.float32)
        return frame

    def fit_transform(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> pd.DataFrame:
        if self.smooth <= 0:
            raise ValueError("smooth must be positive")
        out = self._base(X, fit=True)
        target = np.asarray(y, dtype=np.float64)
        if len(target) != len(out) or not np.isin(target, [0, 1]).all():
            raise ValueError("Target must be a row-aligned binary vector")
        if set(np.unique(target)) != {0, 1}:
            raise ValueError("Both classes are required for target encoding")
        k = min(self.inner_folds, int(np.bincount(target.astype(int)).min()))
        if k < 2:
            raise ValueError("Not enough minority samples for cross-fitted encoding")
        splits = list(StratifiedKFold(k, shuffle=True, random_state=self.seed).split(out, target))
        keys = build_digit_keys(out)
        self.prior_ = float(target.mean())
        self.tables_ = {}
        for name, values in keys.items():
            encoded = np.empty(len(out), dtype=np.float32)
            for train_idx, valid_idx in splits:
                table = self._table(values[train_idx], target[train_idx])
                encoded[valid_idx] = self._map(values[valid_idx], table, float(target[train_idx].mean()))
            out[f"te_{name}"] = encoded
            self.tables_[name] = self._table(values, target)
        self.feature_names_ = list(out.columns)
        if len(self.feature_names_) != 60:
            raise AssertionError(f"v1 requires 60 columns, got {len(self.feature_names_)}")
        return self._finish(out)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "tables_"):
            raise RuntimeError("Fit the encoder on a training fold first")
        out = self._base(X)
        for name, values in build_digit_keys(out).items():
            out[f"te_{name}"] = self._map(values, self.tables_[name], self.prior_)
        return self._finish(out.loc[:, self.feature_names_])


def create_v1_features(seed: int = 123) -> DigitTargetEncoder:
    return DigitTargetEncoder(seed=seed)
