import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from src.features import BOOL_COLS, CAT_COLS, FLOAT_COLS, INT_COLS, add_fold_features, get_folds
from src.models_additive import build_spline_lr, train_additive


def test_additive_full_cv_writes_ordered_probabilities(tmp_path):
    rng = np.random.default_rng(42)
    labels = rng.permutation([0, 1] * 60)
    X = pd.DataFrame({col: rng.random(len(labels)) for col in FLOAT_COLS})
    X['amount_usd'] += labels * 5
    for col in INT_COLS + BOOL_COLS:
        X[col] = 0
    for col in CAT_COLS:
        X[col] = pd.Categorical(np.where(labels, 'fraud', 'normal'))
    X.index += 200
    y = pd.Series(labels, index=X.index)
    test = X.iloc[np.r_[np.flatnonzero(labels)[0], np.flatnonzero(labels == 0)[0]]]

    train_additive(X, y, test, output_dir=tmp_path, n_splits=2, jobs=1)

    for model in ('ebm', 'spline_lr'):
        oof = np.load(tmp_path / f'oof_{model}.npy')
        pred = np.load(tmp_path / f'test_{model}.npy')
        assert oof.shape == (len(X),) and pred.shape == (len(test),)
        assert oof.dtype == pred.dtype == np.float64
        assert ((0 < oof) & (oof < 1)).all() and ((0 < pred) & (pred < 1)).all()
        assert roc_auc_score(y, oof) > 0.95
        assert pred[0] > pred[1]

    fold_predictions = []
    for tr_idx, val_idx in get_folds(y, 2):
        tr, _, te = add_fold_features(X.iloc[tr_idx], y.iloc[tr_idx], X.iloc[val_idx], test)
        model = build_spline_lr(tr.columns, logit_te=True).fit(tr, y.iloc[tr_idx])
        fold_predictions.append(model.predict_proba(te)[:, 1])
    expected = expit(logit(np.clip(fold_predictions, 1e-6, 1 - 1e-6)).mean(axis=0))
    np.testing.assert_allclose(np.load(tmp_path / 'test_spline_lr.npy'), expected)
