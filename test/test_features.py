"""Independent tests for shared feature engineering and leakage prevention.

IMMUTABLE TEST MODULE — Do not modify during model optimization.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.config import BOOL_COLS, CAT_COLS, FLOAT_COLS, INT_COLS
from src.features import (
    FeatureConfig,
    add_fold_features,
    build_digit_keys,
    get_folds,
    load_data,
    load_original,
)


def test_shared_folds_match_stratified_kfold_seed_42():
    y = pd.Series([0, 1] * 10, index=np.arange(50, 70))
    expected = StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)
    for (tr, val), (ref_tr, ref_val) in zip(get_folds(y, 5), expected, strict=True):
        np.testing.assert_array_equal(tr, ref_tr)
        np.testing.assert_array_equal(val, ref_val)


def test_digit_keys_handle_negative_and_missing_values():
    frame = pd.DataFrame({c: [-123.49, np.nan, 0.0] for c in FLOAT_COLS})
    keys = build_digit_keys(frame)
    np.testing.assert_array_equal(keys["amount_usd__int"], [123, -1, 0])
    np.testing.assert_array_equal(keys["amount_usd__cents"], [49, -1, 0])
    np.testing.assert_array_equal(keys["amount_usd__lead"], [1, -1, 0])
    assert len(keys) == 36


def test_train_te_and_counts_do_not_leak_row_labels():
    train = pd.DataFrame({c: np.zeros(20) for c in FLOAT_COLS + INT_COLS})
    train.index += 30
    train.iloc[1] = 9
    labels = pd.Series([0, 1] * 10, index=train.index)
    validation = train.iloc[[1, 0]].copy()
    validation.iloc[1] = 19
    test = validation.iloc[::-1]

    tr, va, te = add_fold_features(
        train, labels, validation, test, config=FeatureConfig(integers=True, floats=True)
    )
    np.testing.assert_allclose(tr.loc[31, "te_customer_age"], 0.5)
    np.testing.assert_allclose(tr.loc[31, "logcount_customer_age"], 0.0)
    np.testing.assert_allclose(va["te_customer_age"], [11 / 21, 0.5])
    np.testing.assert_allclose(te["te_customer_age"], [0.5, 11 / 21])
    np.testing.assert_allclose(va["logcount_customer_age"], [np.log(2), 0.0])
    np.testing.assert_array_equal(tr.index, train.index)
    np.testing.assert_array_equal(te.index, test.index)
    assert tr.shape[1] == train.shape[1] + 36 + 16 + 30


def test_adaptive_smoothing_and_logit_te():
    train = pd.DataFrame({col: np.arange(300, dtype=float) for col in FLOAT_COLS})
    train["amount_usd"] = train["amount_usd"] % 2
    y = pd.Series([0, 1] * 150)
    validation = train.iloc[[1]]
    config = FeatureConfig(logit_te=True, smooth_low=10, smooth_high=50)
    _, val, _ = add_fold_features(train, y, validation, validation, config=config)

    np.testing.assert_allclose(val["te_amount_usd__int"], np.log(31))
    np.testing.assert_allclose(val["te_distance_from_home_km__int"], np.log(26 / 25), rtol=1e-6)


def test_load_data_and_original_deduplication(tmp_path):
    base = (
        dict.fromkeys(FLOAT_COLS + INT_COLS, 0)
        | dict.fromkeys(BOOL_COLS, False)
        | dict.fromkeys(CAT_COLS, "a")
    )
    pd.DataFrame([base | {"id": 7, "is_fraud": 1}]).to_csv(tmp_path / "train.csv", index=False)
    test_row = base | {"merchant_category": "b", BOOL_COLS[0]: True}
    pd.DataFrame([test_row | {"id": 2}, test_row | {"id": 1, BOOL_COLS[0]: np.nan}]).to_csv(
        tmp_path / "test.csv", index=False
    )
    orig_path = tmp_path / "original.csv"
    pd.DataFrame(
        [
            base | {"transaction_id": 1, "is_fraud": 0},
            test_row | {"transaction_id": 2, "is_fraud": 1},
            base | {"transaction_id": 3, "is_fraud": 1, "merchant_category": "c"},
        ]
    ).to_csv(orig_path, index=False)

    train, labels, test = load_data(tmp_path)
    assert list(labels) == [1]
    assert train["merchant_category"].dtype == test["merchant_category"].dtype
    assert list(train["merchant_category"].cat.categories) == ["a", "b"]
    original, excluded = load_original(orig_path, train, test)
    assert excluded == 2
    assert list(original["merchant_category"]) == ["c"]
