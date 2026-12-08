"""Model 1/6 (Minh): Explainable Boosting Machine (EBM / GAM)."""

import argparse
from pathlib import Path
from time import perf_counter

from interpret.glassbox import ExplainableBoostingClassifier
from joblib import parallel_config
from scipy.special import expit
from threadpoolctl import threadpool_limits

from ..config import DEFAULT_OUTPUT_DIR, N_SPLITS, SPLIT_SEED
from ..cv_runner import run_single_model_cv, to_logits
from ..features import V2_CONFIG, add_fold_features, load_data

MODEL_NAME = "ebm"
MEMBER = "Minh"

ZERO_VARIANCE_COLS = (
    "hours_since_last_txn__hundreds",
    "distance_from_home_km__hundreds",
    "velocity_score__hundreds",
    "velocity_score__round99",
    "merchant_risk_score__round99",
)


def _drop_zero_variance(frame):
    drop_cols = [col for col in ZERO_VARIANCE_COLS if col in frame.columns]
    return frame.drop(columns=drop_cols) if drop_cols else frame


def build_model(
    *,
    interactions: int = 25,
    max_bins: int = 512,
    max_interaction_bins: int = 64,
    outer_bags: int = 4,
    learning_rate: float = 0.03,
    max_rounds: int = 5000,
    max_leaves: int = 2,
    min_samples_leaf: int = 50,
    jobs: int = -1,
    seed: int = SPLIT_SEED,
) -> ExplainableBoostingClassifier:
    """Build a regularized EBM classifier on filtered v2 features."""
    return ExplainableBoostingClassifier(
        interactions=interactions,
        max_bins=max_bins,
        max_interaction_bins=max_interaction_bins,
        outer_bags=outer_bags,
        learning_rate=learning_rate,
        max_rounds=max_rounds,
        max_leaves=max_leaves,
        min_samples_leaf=min_samples_leaf,
        n_jobs=jobs,
        random_state=seed,
    )


def train(
    X,
    y,
    X_test,
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    n_splits: int = N_SPLITS,
    jobs: int = -1,
):
    """Train v3 Dual-Complexity Multi-Seed EBM Bagging Ensemble in logit space."""
    start = perf_counter()

    def predict_fold(train_idx, val_idx, seed, fold):
        y_tr = y.iloc[train_idx]
        X_tr, X_val, X_te = add_fold_features(
            X.iloc[train_idx], y_tr, X.iloc[val_idx], X_test, config=V2_CONFIG
        )
        X_tr, X_val, X_te = _drop_zero_variance(X_tr), _drop_zero_variance(X_val), _drop_zero_variance(X_te)

        rich_gam = build_model(
            interactions=25,
            max_bins=512,
            max_interaction_bins=64,
            outer_bags=4,
            learning_rate=0.03,
            max_rounds=5000,
            max_leaves=2,
            min_samples_leaf=50,
            jobs=jobs,
            seed=seed,
        )
        compact_gam = build_model(
            interactions=10,
            max_bins=512,
            max_interaction_bins=32,
            outer_bags=4,
            learning_rate=0.04,
            max_rounds=3000,
            max_leaves=3,
            min_samples_leaf=50,
            jobs=jobs,
            seed=seed + 1982,
        )
        with threadpool_limits(limits=1, user_api="blas"), parallel_config(prefer="threads"):
            rich_gam.fit(X_tr, y_tr)
            val_a = rich_gam.predict_proba(X_val)[:, 1]
            test_a = rich_gam.predict_proba(X_te)[:, 1]

            compact_gam.fit(X_tr, y_tr)
            val_b = compact_gam.predict_proba(X_val)[:, 1]
            test_b = compact_gam.predict_proba(X_te)[:, 1]

        val_prob = expit(0.60 * to_logits(val_a, len(val_idx)) + 0.40 * to_logits(val_b, len(val_idx)))
        test_prob = expit(0.60 * to_logits(test_a, len(X_test)) + 0.40 * to_logits(test_b, len(X_test)))
        return val_prob, test_prob

    result = run_single_model_cv(
        MODEL_NAME, y, len(X_test), predict_fold, output_dir=output_dir, n_splits=n_splits
    )
    print(f"[{MODEL_NAME}] Finished in {perf_counter() - start:.1f}s", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-splits", type=int, choices=[5, 10], default=N_SPLITS)
    parser.add_argument("--jobs", type=int, default=-1)
    args = parser.parse_args()
    X, y, X_test = load_data(args.data_dir)
    train(X, y, X_test, output_dir=args.output_dir, n_splits=args.n_splits, jobs=args.jobs)


if __name__ == "__main__":
    main()
