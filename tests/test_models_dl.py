import numpy as np
import pandas as pd

from src.features import CAT_COLS, FLOAT_COLS, INT_COLS
from src.models_dl import TabularEncoder


def test_nn_encoder_scales_log_odds_once_and_reserves_unknown_index():
    train = pd.DataFrame({col: [1.01, 2.02, 8.08] for col in FLOAT_COLS + INT_COLS})
    for col in CAT_COLS:
        train[col] = ['a', 'b', 'a']
    train['te_amount_usd__int'] = [0.1, 0.25, 0.9]
    logits = train.assign(te_amount_usd__int=np.log([1 / 9, 1 / 3, 9]))
    raw_encoder = TabularEncoder(logit_te=False).fit(train)
    logit_encoder = TabularEncoder(logit_te=True).fit(logits)

    raw_numeric, raw_cat = raw_encoder.transform(train)
    logit_numeric, logit_cat = logit_encoder.transform(logits)
    expected = np.log([1 / 9, 1 / 3, 9])
    expected = (expected - expected.mean()) / expected.std()
    te_col = raw_encoder.numeric_columns.index('te_amount_usd__int')
    np.testing.assert_allclose(raw_numeric[:, te_col], expected, atol=1e-6)
    np.testing.assert_allclose(raw_numeric, logit_numeric, atol=1e-6)
    np.testing.assert_array_equal(raw_cat, logit_cat)

    evaluation = train.iloc[:1].assign(merchant_category='unknown', amount_usd=7.02)
    _, encoded = raw_encoder.transform(evaluation)
    assert encoded[0, 0] == 0
    assert encoded[0, raw_encoder.vocab_columns.index('amount_usd__cents')] == raw_cat[1, raw_encoder.vocab_columns.index('amount_usd__cents')]
