"""Independent contract tests for all 6 standalone model modules, CV runner, and stacking.

IMMUTABLE TEST MODULE — Do not modify during model optimization.
"""

from importlib import import_module

import numpy as np
import pandas as pd
import pytest

from src.config import CAT_COLS, FLOAT_COLS, INT_COLS, MODEL_OWNERS, SELECTED_MODELS
from src.cv_runner import run_single_model_cv
from src.models.nn_v2 import TabularEncoder
from src.stacking import fit_meta, load_predictions, nested_stack


@pytest.mark.parametrize("model_name", SELECTED_MODELS)
def test_each_model_module_exposes_standard_contract(model_name):
    module = import_module(f"src.models.{model_name}")
    assert module.MODEL_NAME == model_name
    assert module.MEMBER == MODEL_OWNERS[model_name]
    assert callable(module.build_model)
    assert callable(module.train)


def test_cv_runner_preserves_oof_order_and_averages_test_logits(tmp_path):
    y = pd.Series([0, 1] * 6, index=np.arange(12) + 30)
    test_probs = iter([0.1, 0.8])

    def predict_fold(train_idx, val_idx, seed, fold):
        assert not np.intersect1d(train_idx, val_idx).size
        return np.where(y.iloc[val_idx], 0.8, 0.1), np.array([next(test_probs)])

    run_single_model_cv("demo", y, 1, predict_fold, output_dir=tmp_path, n_splits=2, seeds=(42,))
    np.testing.assert_allclose(np.load(tmp_path / "oof_demo.npy"), [0.1, 0.8] * 6)
    np.testing.assert_allclose(np.load(tmp_path / "test_demo.npy"), [0.4])


def test_nn_encoder_preserves_log_odds_and_unknown_bucket():
    train = pd.DataFrame({col: [1.01, 2.02, 8.08] for col in list(FLOAT_COLS) + list(INT_COLS)})
    for col in CAT_COLS:
        train[col] = ["a", "b", "a"]
    train["te_amount_usd__int"] = [0.1, 0.25, 0.9]
    logits = train.assign(te_amount_usd__int=np.log([1 / 9, 1 / 3, 9]))

    raw_enc = TabularEncoder(logit_te=False).fit(train)
    logit_enc = TabularEncoder(logit_te=True).fit(logits)
    raw_num, raw_cat = raw_enc.transform(train)
    logit_num, logit_cat = logit_enc.transform(logits)
    np.testing.assert_allclose(raw_num, logit_num, atol=1e-6)
    np.testing.assert_array_equal(raw_cat, logit_cat)

    eval_row = train.iloc[:1].assign(merchant_category="unknown", amount_usd=7.02)
    _, encoded = raw_enc.transform(eval_row)
    assert encoded[0, 0] == 0


def test_stacking_simplex_and_nested_cv_contract(tmp_path):
    rng = np.random.default_rng(7)
    y = rng.permutation([0, 1] * 24)
    signal = 0.2 + y * 0.6
    oof = np.column_stack([signal, rng.uniform(0.1, 0.9, len(y))])
    test = np.array([[0.8, 0.5], [0.2, 0.5]])
    result = nested_stack(oof, test, y, n_splits=3, inner_splits=2)
    assert set(result["candidates"]) == {"slsqp", "logistic_l2", "hill_climb"}
    assert result["test"][0] > result["test"][1]

    y2 = np.array([0, 1] * 10)
    sig2 = 5.0 * (2 * y2 - 1)
    weights, bias = fit_meta("slsqp", np.column_stack([sig2, -sig2]), y2)
    np.testing.assert_allclose(weights, [1.0, 0.0], atol=1e-6)
    assert bias == 0.0

    np.save(tmp_path / "oof_only.npy", np.array([0.2, 0.8]))
    with pytest.raises(FileNotFoundError):
        load_predictions(tmp_path, n_train=2, n_test=1)
