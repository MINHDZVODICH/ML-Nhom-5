import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.features import (
    BOOL_COLS, CAT_COLS, FLOAT_COLS, INT_COLS, FeatureConfig, _build_digit_keys,
    add_fold_digit_te, add_fold_features, get_folds,
    load_data, load_original,
)


def test_shared_folds_match_notebook_positions():
    y = pd.Series([0, 1] * 10, index=np.arange(50, 70))
    expected = StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)
    for (tr, val), (ref_tr, ref_val) in zip(get_folds(y, 5), expected, strict=True):
        np.testing.assert_array_equal(tr, ref_tr)
        np.testing.assert_array_equal(val, ref_val)


def test_digit_keys_use_magnitude_and_a_distinct_missing_bucket():
    frame = pd.DataFrame({c: [-123.49, np.nan, 0.0] for c in FLOAT_COLS})
    keys = _build_digit_keys(frame)
    np.testing.assert_array_equal(keys['amount_usd__int'], [123, -1, 0])
    np.testing.assert_array_equal(keys['amount_usd__cents'], [49, -1, 0])
    np.testing.assert_array_equal(keys['amount_usd__lead'], [1, -1, 0])
    assert len(keys) == 36


def test_train_encodings_and_counts_exclude_the_encoded_rows():
    train = pd.DataFrame({c: np.zeros(20) for c in FLOAT_COLS + INT_COLS})
    train.index += 30
    train.iloc[1] = 9
    labels = pd.Series([0, 1] * 10, index=train.index)
    validation = train.iloc[[1, 0]].copy()
    validation.iloc[1] = 19
    test = validation.iloc[::-1]
    tr, va, te = add_fold_features(
        train, labels, validation, test, config=FeatureConfig(integers=True, floats=True),
    )
    col = 'te_customer_age'
    np.testing.assert_allclose(tr.loc[31, col], 0.5)
    np.testing.assert_allclose(tr.loc[31, 'logcount_customer_age'], 0.0)
    np.testing.assert_allclose(va[col], [11 / 21, 0.5])
    np.testing.assert_allclose(te[col], [0.5, 11 / 21])
    np.testing.assert_allclose(va['logcount_customer_age'], [np.log(2), 0])
    np.testing.assert_array_equal(tr.index, train.index)
    np.testing.assert_array_equal(te.index, test.index)
    assert 'te_amount_usd__exact' in tr
    assert tr.shape[1] == train.shape[1] + 36 + 16 + 30


def test_v1_wrapper_preserves_36_digit_encodings():
    frame = pd.DataFrame({c: [0, 1] * 10 for c in FLOAT_COLS})
    y = pd.Series([0, 1] * 10)
    train, val, test = add_fold_digit_te(frame, y, frame, frame)
    assert list(train.filter(like='te_').columns) == list(val.filter(like='te_').columns)
    assert train.shape[1] == test.shape[1] == len(FLOAT_COLS) + 36
    np.testing.assert_allclose(val['te_amount_usd__int'].iloc[:2], [10 / 30, 20 / 30])


def test_shared_data_loader_and_original_overlap(tmp_path):
    example = dict.fromkeys(FLOAT_COLS + INT_COLS, 0) | dict.fromkeys(BOOL_COLS, False) | dict.fromkeys(CAT_COLS, 'a')
    pd.DataFrame([example | {'id': 7, 'is_fraud': 1}]).to_csv(tmp_path / 'train.csv', index=False)
    test_example = example | {'merchant_category': 'b', BOOL_COLS[0]: True}
    pd.DataFrame([
        test_example | {'id': 2},
        test_example | {'id': 1, BOOL_COLS[0]: np.nan},
    ]).to_csv(tmp_path / 'test.csv', index=False)
    original_path = tmp_path / 'original.csv'
    pd.DataFrame([
        example | {'transaction_id': 1, 'is_fraud': 0},
        test_example | {'transaction_id': 2, 'is_fraud': 1},
        example | {'transaction_id': 3, 'is_fraud': 1, 'merchant_category': 'c'},
    ]).to_csv(original_path, index=False)

    train, labels, test = load_data(tmp_path)
    assert list(labels) == [1]
    assert train['merchant_category'].dtype == test['merchant_category'].dtype
    assert list(train['merchant_category'].cat.categories) == ['a', 'b']
    assert train.columns.equals(test.columns)
    original, excluded = load_original(original_path, train, test)
    assert excluded == 2
    assert list(original['merchant_category']) == ['c']


def test_smoothing_uses_fit_cardinality_and_logit_te():
    train = pd.DataFrame({col: np.arange(300, dtype=float) for col in FLOAT_COLS})
    train['amount_usd'] = train['amount_usd'] % 2
    y = pd.Series([0, 1] * 150)
    validation = train.iloc[[1]]
    config = FeatureConfig(logit_te=True, smooth_low=10, smooth_high=50)
    _, val, _ = add_fold_features(train, y, validation, validation, config=config)

    np.testing.assert_allclose(val['te_amount_usd__int'], np.log(31))
    np.testing.assert_allclose(val['te_distance_from_home_km__int'], np.log(26 / 25), rtol=1e-6)
