"""Independent tests for Stage 1 feature selection (Lecture 07).

IMMUTABLE TEST MODULE — Do not modify during model optimization.
"""

import numpy as np
import pandas as pd

from src.feature_selection import (
    compute_filter_scores,
    detect_high_collinearity,
    detect_near_zero_variance,
)


def test_unsupervised_detectors_find_constant_and_collinear_columns():
    rng = np.random.default_rng(42)
    x = rng.normal(size=200)
    frame = pd.DataFrame({"const": np.ones(200), "x": x, "x_copy": x * 2.0 + 1.0, "noise": rng.normal(size=200)})
    assert detect_near_zero_variance(frame) == ["const"]
    pairs = detect_high_collinearity(frame, threshold=0.98)
    assert len(pairs) == 1
    assert {pairs[0]["col_a"], pairs[0]["col_b"]} == {"x", "x_copy"}


def test_supervised_filter_ranks_signal_above_noise():
    rng = np.random.default_rng(7)
    y = pd.Series(rng.integers(0, 2, size=500))
    frame = pd.DataFrame(
        {
            "strong_signal": y * 3.0 + rng.normal(0, 0.3, size=500) + 5.0,
            "pure_noise": rng.uniform(0, 10, size=500),
            "cat_signal": pd.Categorical(np.where(y == 1, "high", "low")),
        }
    )
    scores = compute_filter_scores(frame, y, sample_size=500, seed=7)
    assert scores.iloc[0]["feature"] in {"strong_signal", "cat_signal"}
    assert scores.iloc[-1]["feature"] == "pure_noise"
