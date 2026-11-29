import numpy as np
import pytest

from src.stacking import fit_meta, load_predictions, nested_stack, score_probabilities


def test_nested_stack_scores_every_candidate_and_predicts_in_test_order():
    rng = np.random.default_rng(7)
    y = rng.permutation([0, 1] * 24)
    signal = 0.2 + y * 0.6
    oof = np.column_stack([signal, rng.uniform(0.1, 0.9, len(y))])
    test = np.array([[0.8, 0.5], [0.2, 0.5]])
    result = nested_stack(oof, test, y, n_splits=3, inner_splits=2)
    assert set(result['candidates']) == {'slsqp', 'logistic_l2', 'hill_climb'}
    assert len(result['outer_selection']) == 3
    assert result['nested_oof'].shape == (len(y),)
    assert result['test'][0] > result['test'][1]


def test_slsqp_on_logit_matrix_obeys_simplex_and_prefers_correct_signal():
    y = np.array([0, 1] * 10)
    signal = 5 * (2 * y - 1)
    weights, bias = fit_meta('slsqp', np.column_stack([signal, -signal]), y)
    np.testing.assert_allclose(weights, [1, 0], atol=1e-6)
    assert bias == 0


def test_operating_point_respects_fpr_limit_and_counts_ties():
    y = np.array([1, 1, 0, 0, 0])
    prob = np.array([0.9, 0.8, 0.8, 0.6, 0.1])
    metrics = score_probabilities(y, prob)
    assert metrics['recall_at_fpr_0_005'] == 0.5
    assert metrics['fpr_at_threshold'] == 0.0
    assert metrics['threshold_at_fpr_0_005'] == 0.9


def test_load_predictions_rejects_missing_pairs(tmp_path):
    np.save(tmp_path / 'oof_single.npy', np.array([0.2, 0.8]))
    with pytest.raises(FileNotFoundError, match='test_single'):
        load_predictions(tmp_path, n_train=2, n_test=1)
