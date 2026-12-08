"""Independent tests for Stage 3 immutable Kaggle S6E11 benchmark evaluator.

IMMUTABLE TEST MODULE — Do not modify during model optimization.
"""

import numpy as np
import pytest

from src.evaluate import evaluate_oof, score_predictions, validate_probabilities


def test_validate_probabilities_rejects_nan_and_boundary_values():
    with pytest.raises(ValueError):
        validate_probabilities(np.array([0.5, np.nan]), 2)
    with pytest.raises(ValueError):
        validate_probabilities(np.array([0.0, 0.5]), 2)
    with pytest.raises(ValueError):
        validate_probabilities(np.array([0.5, 1.0]), 2)
    with pytest.raises(ValueError):
        validate_probabilities(np.array([0.2, 0.8]), 3)


def test_operating_point_respects_fpr_limit_and_ties():
    y = np.array([1, 1, 0, 0, 0])
    prob = np.array([0.9, 0.8, 0.8, 0.6, 0.1])
    metrics = score_predictions(y, prob)
    assert metrics["recall_at_fpr_0_005"] == 0.5
    assert metrics["fpr_at_threshold"] == 0.0
    assert metrics["threshold_at_fpr_0_005"] == 0.9


def test_evaluate_oof_returns_s6e11_benchmark_and_gap():
    rng = np.random.default_rng(42)
    y = rng.permutation([0, 1] * 50)
    prob = np.clip(0.15 + 0.7 * y + rng.normal(0, 0.05, len(y)), 1e-4, 1 - 1e-4)
    report = evaluate_oof(y, prob, train_roc_auc=0.995)
    assert report["competition"] == "playground-series-s6e11"
    assert report["primary_metric"] == "roc_auc"
    assert len(report["fold_roc_auc"]) == 5
    assert report["benchmark_score"] > 0.95
    assert np.isclose(report["generalization_gap"], 0.995 - report["benchmark_score"])
