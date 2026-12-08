"""Independent pre-submission verification for outputs/*.npy and submission.csv.

IMMUTABLE TEST MODULE — Do not modify during model optimization.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.config import (
    DEFAULT_DATA_DIR,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SUBMISSION_PATH,
    ID_COL,
    SELECTED_MODELS,
    TARGET,
)


def _require_competition_data():
    train_csv = DEFAULT_DATA_DIR / "train.csv"
    sample_csv = DEFAULT_DATA_DIR / "sample_submission.csv"
    if not train_csv.is_file() or not sample_csv.is_file():
        pytest.skip("Competition CSV files not present in data/.")
    return train_csv, sample_csv


def test_all_present_model_predictions_obey_oof_and_test_contract():
    train_csv, sample_csv = _require_competition_data()
    y = pd.read_csv(train_csv, usecols=[TARGET])[TARGET].to_numpy(dtype=int)
    n_test = len(pd.read_csv(sample_csv, usecols=[ID_COL]))

    checked = 0
    for model in SELECTED_MODELS:
        oof_path = DEFAULT_OUTPUT_DIR / f"oof_{model}.npy"
        test_path = DEFAULT_OUTPUT_DIR / f"test_{model}.npy"
        if not oof_path.is_file() and not test_path.is_file():
            continue
        assert oof_path.is_file() and test_path.is_file(), f"Incomplete OOF/test pair for {model}"
        oof = np.load(oof_path, allow_pickle=False)
        pred = np.load(test_path, allow_pickle=False)
        assert oof.shape == (len(y),) and pred.shape == (n_test,)
        assert oof.dtype == pred.dtype == np.float64
        assert np.all(np.isfinite(oof) & (oof > 0.0) & (oof < 1.0))
        assert np.all(np.isfinite(pred) & (pred > 0.0) & (pred < 1.0))
        assert float(np.std(pred)) > 1e-4, f"Degenerate constant test predictions for {model}"
        assert roc_auc_score(y, oof) > 0.90, f"Unexpectedly low OOF ROC-AUC for {model}"
        checked += 1

    if checked == 0:
        pytest.skip("No trained model outputs found in outputs/.")


def test_submission_csv_matches_kaggle_s6e11_format():
    _, sample_csv = _require_competition_data()
    if not DEFAULT_SUBMISSION_PATH.is_file():
        pytest.skip("submission.csv has not been generated yet.")

    sample = pd.read_csv(sample_csv)
    sub = pd.read_csv(DEFAULT_SUBMISSION_PATH)
    assert list(sub.columns) == [ID_COL, TARGET]
    assert len(sub) == len(sample)
    assert sub[ID_COL].equals(sample[ID_COL])
    probs = sub[TARGET].to_numpy(dtype=np.float64)
    assert np.all(np.isfinite(probs) & (probs > 0.0) & (probs < 1.0))
    assert 0.005 < float(probs.mean()) < 0.05, f"Suspicious mean fraud probability: {probs.mean()}"
