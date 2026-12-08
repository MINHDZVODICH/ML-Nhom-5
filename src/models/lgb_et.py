"""Model 3/6 (Tường): Shallow LightGBM with Extra Trees (3 leaves)."""

import argparse
from pathlib import Path
from time import perf_counter

import lightgbm as lgb

from ..config import DEFAULT_OUTPUT_DIR, N_SPLITS, SPLIT_SEED
from ..cv_runner import run_single_model_cv
from ..features import V2_CONFIG, add_fold_features, load_data

MODEL_NAME = "lgb_et"
MEMBER = "Tường"


def build_model(
    *,
    seed: int = SPLIT_SEED,
    device: str = "cpu",
    jobs: int = 6,
    rounds: int = 5000,
) -> lgb.LGBMClassifier:
    """Build the 3-leaf Extra Trees LightGBM classifier."""
    return lgb.LGBMClassifier(
        n_estimators=rounds,
        learning_rate=0.04,
        num_leaves=3,
        extra_trees=True,
        max_bin=255 if device == "gpu" else 511,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=2.0,
        reg_lambda=10.0,
        random_state=seed,
        n_jobs=jobs,
        verbosity=-1,
        device_type=device,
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
    """Train LightGBM Extra Trees across folds/seeds and export oof/test .npy."""
    start = perf_counter()

    def predict_fold(train_idx, val_idx, seed, fold):
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
        X_tr, X_val, X_te = add_fold_features(
            X.iloc[train_idx], y_tr, X.iloc[val_idx], X_test, config=V2_CONFIG
        )
        model = build_model(seed=seed, device=device, jobs=jobs, rounds=rounds)
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_val, y_val)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(patience, verbose=False)],
        )
        return model.predict_proba(X_val)[:, 1], model.predict_proba(X_te)[:, 1]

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
    parser.add_argument("--device", choices=["cpu", "gpu", "cuda"], default="cpu")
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
