"""Model 4/6 (Tường): Shallow Depth-wise XGBoost (max_depth=2)."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit, logit
from xgboost import XGBClassifier

from ..config import DEFAULT_OUTPUT_DIR, N_SPLITS, SPLIT_SEED
from ..cv_runner import run_single_model_cv
from ..features import V2_CONFIG, add_fold_features, load_data

MODEL_NAME = "xgb_d2"
MEMBER = "Tường"

ZERO_VAR_COLS = [
    "hours_since_last_txn__hundreds",
    "distance_from_home_km__hundreds",
    "velocity_score__hundreds",
    "velocity_score__round99",
    "merchant_risk_score__round99",
]


def build_model(
    *,
    seed: int = SPLIT_SEED,
    device: str = "cpu",
    jobs: int = 6,
    rounds: int = 5000,
    patience: int = 100,
    max_depth: int = 2,
    min_child_weight: float = 25,
    colsample_bytree: float = 0.65,
    reg_alpha: float = 3.0,
    reg_lambda: float = 15.0,
    learning_rate: float = 0.035,
) -> XGBClassifier:
    """Build a shallow histogram XGBoost classifier."""
    return XGBClassifier(
        max_depth=max_depth,
        n_estimators=rounds,
        learning_rate=learning_rate,
        max_bin=512,
        min_child_weight=min_child_weight,
        subsample=0.8,
        colsample_bytree=colsample_bytree,
        reg_alpha=reg_alpha,
        reg_lambda=reg_lambda,
        tree_method="hist",
        enable_categorical=True,
        device=device,
        n_jobs=jobs,
        eval_metric="auc",
        early_stopping_rounds=patience,
        random_state=seed,
    )


def train(
    X,
    y,
    X_test,
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    n_splits: int = N_SPLITS,
    seeds: tuple[int, ...] = (42, 2024, 2026),
    device: str = "cpu",
    jobs: int = 6,
    rounds: int = 5000,
    patience: int = 100,
):
    """Train XGBoost depth-2 across folds/seeds and export oof/test .npy."""
    start = perf_counter()

    def predict_fold(train_idx, val_idx, seed, fold):
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
        X_tr, X_val, X_te = add_fold_features(
            X.iloc[train_idx], y_tr, X.iloc[val_idx], X_test, config=V2_CONFIG
        )
        drop_cols = [c for c in ZERO_VAR_COLS if c in X_tr.columns]
        if drop_cols:
            X_tr = X_tr.drop(columns=drop_cols)
            X_val = X_val.drop(columns=drop_cols)
            X_te = X_te.drop(columns=drop_cols)

        configs = [
            dict(max_depth=2, min_child_weight=25, colsample_bytree=0.65, reg_alpha=3.0, reg_lambda=15.0, learning_rate=0.035),
        ]
        val_logits = np.zeros(len(X_val), dtype=np.float64)
        te_logits = np.zeros(len(X_te), dtype=np.float64)
        for idx, cfg in enumerate(configs):
            model = build_model(seed=seed + idx * 17, device=device, jobs=jobs, rounds=rounds, patience=patience, **cfg)
            model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
            val_p = np.clip(model.predict_proba(X_val)[:, 1], 1e-6, 1.0 - 1e-6)
            te_p = np.clip(model.predict_proba(X_te)[:, 1], 1e-6, 1.0 - 1e-6)
            val_logits += logit(val_p) / len(configs)
            te_logits += logit(te_p) / len(configs)
        return expit(val_logits), expit(te_logits)

    result = run_single_model_cv(
        MODEL_NAME, y, len(X_test), predict_fold, output_dir=output_dir, n_splits=n_splits, seeds=seeds
    )
    print(f"[{MODEL_NAME}] Finished in {perf_counter() - start:.1f}s", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-splits", type=int, choices=[5, 10], default=N_SPLITS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 2024, 2026])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=5000)
    parser.add_argument("--patience", type=int, default=100)
    args = parser.parse_args()
    X, y, X_test = load_data(args.data_dir)
    train(
        X,
        y,
        X_test,
        output_dir=args.output_dir,
        n_splits=args.n_splits,
        seeds=tuple(dict.fromkeys(args.seeds)),
        device=args.device,
        jobs=args.jobs,
        rounds=args.rounds,
        patience=args.patience,
    )


if __name__ == "__main__":
    main()
