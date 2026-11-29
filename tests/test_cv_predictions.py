import numpy as np
import pandas as pd

from src.cv_predictions import run_cv


def test_cv_preserves_oof_positions_and_averages_test_logits(tmp_path):
    y = pd.Series([0, 1] * 6, index=np.arange(12) + 30)
    test_prob = iter([0.1, 0.8])

    def predict_fold(train, validation, seed):
        assert not np.intersect1d(train, validation).size
        yield 'model', np.where(y.iloc[validation], 0.8, 0.1), np.array([next(test_prob)])

    run_cv(y, 1, ['model'], predict_fold, n_splits=2, seeds=[42], output_dir=tmp_path)

    np.testing.assert_allclose(np.load(tmp_path / 'oof_model.npy'), [0.1, 0.8] * 6)
    np.testing.assert_allclose(np.load(tmp_path / 'test_model.npy'), [0.4])
