"""Shared CV runner and atomic logit-space probability serialization.

SHARED MODULE — Ensures every base model preserves CSV row order, validates
probability bounds, and aggregates multi-fold / multi-seed predictions in logit space.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from .config import N_SPLITS, PROB_EPS, SPLIT_SEED
from .features import get_folds


def to_logits(probabilities: np.ndarray, n_rows: int) -> np.ndarray:
    """Validate finite probabilities in [0, 1] and convert to clipped log-odds."""
    values = np.asarray(probabilities, dtype=np.float64)
    if values.shape != (n_rows,) or not np.all(np.isfinite(values) & (values >= 0) & (values <= 1)):
        raise ValueError(f"Expected shape ({n_rows},) of finite probabilities in [0, 1].")
    return logit(np.clip(values, PROB_EPS, 1.0 - PROB_EPS))


def save_arrays(output_dir: str | Path, arrays: dict[str, np.ndarray]) -> None:
    """Write .npy arrays atomically via a temporary staging directory."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target_dir) as staging:
        stage_path = Path(staging)
        for filename, values in arrays.items():
            np.save(stage_path / filename, values)
        for filename in arrays:
            (stage_path / filename).replace(target_dir / filename)


def run_single_model_cv(
    model_name: str,
    y,
    n_test: int,
    predict_fold,
    *,
    output_dir: str | Path,
    n_splits: int = N_SPLITS,
    seeds: tuple[int, ...] = (SPLIT_SEED,),
) -> tuple[np.ndarray, np.ndarray]:
    """Run stratified CV for one model, averaging test and multi-seed OOF in logit space."""
    oof_logit = np.zeros(len(y), dtype=np.float64)
    test_logit = np.zeros(n_test, dtype=np.float64)
    for seed in seeds:
        for fold, (train_idx, val_idx) in enumerate(get_folds(y, n_splits=n_splits, seed=seed), start=1):
            val_prob, test_prob = predict_fold(train_idx, val_idx, seed, fold)
            fold_val_logit = to_logits(val_prob, len(val_idx))
            oof_logit[val_idx] += fold_val_logit / len(seeds)
            test_logit += to_logits(test_prob, n_test) / (n_splits * len(seeds))
            fold_auc = roc_auc_score(y.iloc[val_idx], fold_val_logit)
            print(f"[{model_name}] Seed {seed} | Fold {fold}/{n_splits} | ROC-AUC: {fold_auc:.8f}", flush=True)

    oof_prob = expit(oof_logit)
    test_prob = expit(test_logit)
    save_arrays(output_dir, {f"oof_{model_name}.npy": oof_prob, f"test_{model_name}.npy": test_prob})
    print(f"[{model_name}] Overall OOF ROC-AUC: {roc_auc_score(y, oof_prob):.8f}", flush=True)
    return oof_prob, test_prob
