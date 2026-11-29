"""Train on shared positional folds and publish probability pairs for stacking."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from .features import PROB_EPS, get_folds


def probability_logits(values, n_rows):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (n_rows,) or not np.all(np.isfinite(values) & (values >= 0) & (values <= 1)):
        raise ValueError(f"Expected {n_rows} finite probabilities")
    return logit(np.clip(values, PROB_EPS, 1 - PROB_EPS))


def save_arrays(output_dir, arrays):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as directory:
        staging = Path(directory)
        for name, values in arrays.items():
            np.save(staging / name, values)
        for name in arrays:
            (staging / name).replace(output_dir / name)


def run_cv(y, n_test, names, predict_fold, *, n_splits, seeds, output_dir):
    """Consume (name, val_probability, test_probability) from each fold fit."""
    oof = {name: np.zeros(len(y), dtype=np.float64) for name in names}
    test = {name: np.zeros(n_test, dtype=np.float64) for name in names}
    for seed in seeds:
        for fold, (train, val) in enumerate(get_folds(y, n_splits, seed), start=1):
            print(f"Seed {seed} | Fold {fold}/{n_splits}", flush=True)
            seen = set()
            for name, val_prob, test_prob in predict_fold(train, val, seed):
                if name not in oof or name in seen:
                    raise ValueError(f"Unexpected prediction for {name}")
                seen.add(name)
                val_logit = probability_logits(val_prob, len(val))
                oof[name][val] += val_logit / len(seeds)
                test[name] += probability_logits(test_prob, n_test) / (n_splits * len(seeds))
                print(f"  {name}: ROC-AUC {roc_auc_score(y.iloc[val], val_logit):.8f}", flush=True)
            if seen != set(names):
                raise ValueError(f"Missing fold predictions: {set(names) - seen}")
    arrays = {}
    for name in names:
        arrays[f"oof_{name}.npy"] = expit(oof[name])
        arrays[f"test_{name}.npy"] = expit(test[name])
        print(f"OOF {name}: {roc_auc_score(y, oof[name]):.8f}", flush=True)
    save_arrays(output_dir, arrays)
    return arrays
