"""Six diverse GBDTs and the requested CatBoost Fold-1 search space."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

MODEL_NAMES = ("lgb_l2", "lgb_l3", "lgb_et", "xgb_d2", "xgb_lg", "cat_shallow")
PROB_EPS = 1e-6


@dataclass(frozen=True)
class ModelSettings:
    iterations: int = 8000
    learning_rate: float = 0.025
    early_stopping: int = 150
    device: str = "cuda"
    lgb_device: str = "cpu"
    threads: int = 8
    lgb_et_leaves: int = 4


def catboost_candidates() -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = [
        {"name": "baseline_d4_ctr4", "eligible": False,
         "params": {"grow_policy": "SymmetricTree", "depth": 4, "max_ctr_complexity": 4}}
    ]
    for depth in (2, 3):
        for ctr in (1, 2):
            candidates.append({
                "name": f"symmetric_d{depth}_ctr{ctr}", "eligible": True,
                "params": {"grow_policy": "SymmetricTree", "depth": depth, "max_ctr_complexity": ctr},
            })
    for leaves in (3, 4):
        for ctr in (1, 2):
            candidates.append({
                "name": f"lossguide_l{leaves}_ctr{ctr}", "eligible": True,
                "params": {"grow_policy": "Lossguide", "depth": 6,
                           "max_leaves": leaves, "max_ctr_complexity": ctr},
            })
    return candidates


def build_model(
    name: str, settings: ModelSettings, seed: int = 42,
    cat_params: dict[str, Any] | None = None,
):
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown model: {name}")
    if name.startswith("lgb_"):
        params = dict(
            objective="binary", metric="auc", n_estimators=settings.iterations,
            learning_rate=settings.learning_rate, num_leaves=3,
            min_child_samples=50, max_bin=511, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.70, reg_alpha=2.0, reg_lambda=10.0,
            n_jobs=settings.threads, random_state=seed, verbosity=-1,
            device_type=settings.lgb_device,
        )
        if name == "lgb_l2":
            params["num_leaves"] = 2
        elif name == "lgb_et":
            if settings.lgb_et_leaves not in (3, 4):
                raise ValueError("LGB_ET must use 3 or 4 leaves")
            params.update(num_leaves=settings.lgb_et_leaves, extra_trees=True)
        return LGBMClassifier(**params)
    if name.startswith("xgb_"):
        params = dict(
            objective="binary:logistic", n_estimators=settings.iterations,
            learning_rate=settings.learning_rate, max_depth=2,
            min_child_weight=20, subsample=0.8, colsample_bytree=0.70,
            reg_alpha=2.0, reg_lambda=10.0, max_bin=512, tree_method="hist",
            device=settings.device, enable_categorical=True, eval_metric="auc",
            early_stopping_rounds=settings.early_stopping,
            n_jobs=settings.threads, random_state=seed, grow_policy="depthwise",
        )
        if name == "xgb_lg":
            params.update(grow_policy="lossguide", max_depth=0, max_leaves=3)
        return XGBClassifier(**params)
    params = dict(
        iterations=settings.iterations, learning_rate=0.03, depth=2,
        grow_policy="SymmetricTree", max_ctr_complexity=1,
        l2_leaf_reg=10.0, border_count=254, loss_function="Logloss",
        eval_metric="AUC", task_type="GPU" if settings.device == "cuda" else "CPU",
        thread_count=settings.threads, random_seed=seed,
        allow_writing_files=False, verbose=False,
    )
    if settings.device == "cuda":
        params["devices"] = "0"
    params.update(cat_params or {})
    return CatBoostClassifier(**params)


def catboost_frame(X: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    out = X.copy()
    cats = [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(X[c]) or pd.api.types.is_string_dtype(X[c])]
    for col in cats:
        out[col] = X[col].astype("string").fillna("__MISSING__").astype(str)
    return out, cats


def fit_model(name: str, model, X_train, y_train, X_valid, y_valid, settings: ModelSettings):
    """Only training/validation data from train.csv may reach this function."""
    if name.startswith("lgb_"):
        model.fit(
            X_train, y_train, eval_set=[(X_valid, y_valid)], eval_metric="auc",
            callbacks=[lgb.early_stopping(settings.early_stopping, first_metric_only=True, verbose=False)],
        )
    elif name.startswith("xgb_"):
        model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)
    else:
        train_cat, cats = catboost_frame(X_train)
        valid_cat, _ = catboost_frame(X_valid)
        model.fit(
            train_cat, y_train, cat_features=cats, eval_set=(valid_cat, y_valid),
            early_stopping_rounds=settings.early_stopping, use_best_model=True,
        )
    return model


def predict_probability(name: str, model, X: pd.DataFrame) -> np.ndarray:
    if name == "cat_shallow":
        X, _ = catboost_frame(X)
    probabilities = np.asarray(model.predict_proba(X)[:, 1], dtype=np.float64)
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError(f"Invalid probabilities returned by {name}")
    return probabilities


def best_iteration(name: str, model) -> int:
    if name == "cat_shallow":
        return int(model.get_best_iteration()) + 1
    if name.startswith("xgb_"):
        return int(model.best_iteration) + 1
    return int(model.best_iteration_)
