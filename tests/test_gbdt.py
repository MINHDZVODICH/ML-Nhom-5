"""Meaningful leakage, checkpoint, aggregation and submission contract checks."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.model_selection import StratifiedKFold

from scripts import run_gbdt
from src.features import BASE_COLS, BOOL_COLS, CAT_COLS, DigitTargetEncoder, build_digit_keys
from src.models_gbdt import MODEL_NAMES, ModelSettings, build_model, catboost_candidates, predict_probability


def toy_data(n=240):
    rng = np.random.default_rng(19)
    data = {c: rng.uniform(1, 100, n) for c in BASE_COLS if c not in CAT_COLS + BOOL_COLS}
    for col in BOOL_COLS:
        data[col] = rng.integers(0, 2, n).astype(bool)
    for col in CAT_COLS:
        data[col] = rng.choice(["a", "b", "c"], n)
    X = pd.DataFrame(data).loc[:, BASE_COLS]
    y = pd.Series((X.amount_usd > X.amount_usd.median()).astype(np.int8))
    return X, y


class FeaturesTest(unittest.TestCase):
    def test_cross_fitting_excludes_each_rows_label(self):
        X, y = toy_data()
        X["amount_usd"] = np.arange(len(X), dtype=float) + 1000.12
        encoded = DigitTargetEncoder().fit_transform(X, y)
        self.assertEqual(encoded.shape, (len(X), 60))
        splits = StratifiedKFold(5, shuffle=True, random_state=123)
        for train_idx, valid_idx in splits.split(X, y):
            np.testing.assert_allclose(encoded["te_amount_usd__int"].iloc[valid_idx], y.iloc[train_idx].mean())

    def test_unknown_categories_and_missing_digit_keys(self):
        X, y = toy_data()
        encoder = DigitTargetEncoder()
        encoder.fit_transform(X, y)
        original_categories = list(encoder.categories_[CAT_COLS[0]])
        future = X.iloc[:3].copy()
        future.loc[future.index[0], CAT_COLS[0]] = "test_only_category"
        future.loc[future.index[0], "amount_usd"] = np.nan
        future.loc[future.index[1], "amount_usd"] = -4.3
        result = encoder.transform(future)
        self.assertEqual(list(encoder.categories_[CAT_COLS[0]]), original_categories)
        self.assertEqual(result[CAT_COLS[0]].iloc[0], "__UNKNOWN__")
        keys = build_digit_keys(future)
        self.assertEqual(keys["amount_usd__int"][0], -1)
        self.assertEqual(keys["amount_usd__cents"][1], -2)
        self.assertTrue(np.isfinite(result.filter(like="te_").to_numpy()).all())

    def test_target_column_is_never_accepted_as_a_feature(self):
        X, y = toy_data()
        X["is_fraud"] = y
        with self.assertRaises(ValueError):
            DigitTargetEncoder().fit_transform(X, y)


class GridTest(unittest.TestCase):
    def test_requested_model_and_catboost_variants(self):
        settings = ModelSettings(device="cpu", iterations=8)
        self.assertEqual(build_model("lgb_l2", settings).get_params()["num_leaves"], 2)
        self.assertEqual(build_model("lgb_l3", settings).get_params()["num_leaves"], 3)
        self.assertTrue(build_model("lgb_et", settings).get_params()["extra_trees"])
        self.assertEqual(build_model("lgb_et", replace(settings, lgb_et_leaves=3)).get_params()["num_leaves"], 3)
        self.assertEqual(build_model("xgb_d2", settings).get_params()["max_depth"], 2)
        xgb = build_model("xgb_lg", settings).get_params()
        self.assertEqual((xgb["grow_policy"], xgb["max_leaves"], xgb["max_depth"]), ("lossguide", 3, 0))
        candidates = catboost_candidates()
        self.assertEqual(len(candidates), 9)
        shallow = [c for c in candidates if c["eligible"]]
        self.assertEqual(len(shallow), 8)
        self.assertTrue(all(c["params"]["max_ctr_complexity"] in (1, 2) for c in shallow))


class PipelineTest(unittest.TestCase):
    def test_train_without_test_then_predict_logit_probabilities_and_resume(self):
        X, y = toy_data(600)
        train = X.copy()
        train.insert(0, "id", np.arange(len(X)))
        train["is_fraud"] = y
        with tempfile.TemporaryDirectory(prefix="gbdt_contract_") as directory:
            root = Path(directory)
            train_file = root / "train.csv"
            test_file = root / "test.csv"
            output = root / "outputs"
            submission_dir = root / "submission"
            train.to_csv(train_file, index=False)
            common = ["--train-file", str(train_file), "--output-dir", str(output),
                      "--device", "cpu", "--iterations", "8", "--early-stopping", "3",
                      "--threads", "2", "--folds", "2"]
            original_reader = pd.read_csv

            def only_train(path, *args, **kwargs):
                self.assertEqual(Path(path).resolve(), train_file.resolve(), "Training tried to read a non-train dataset")
                return original_reader(path, *args, **kwargs)

            # No test.csv exists at this point. Guard every CSV read, including tuning.
            with patch("scripts.run_gbdt.pd.read_csv", side_effect=only_train):
                run_gbdt.main(["tune-catboost", *common, "--skip-reference"])
                run_gbdt.main(["train", *common])
                with patch("scripts.run_gbdt.fit_model", side_effect=AssertionError("Resume unexpectedly fitted a model")):
                    run_gbdt.main(["train", *common])
            for name in MODEL_NAMES:
                oof = np.load(output / f"oof_{name}.npy", allow_pickle=False)
                self.assertEqual(oof.shape, (len(X),))
                self.assertTrue(np.isfinite(oof).all())
                self.assertTrue(((oof >= 0) & (oof <= 1)).all())
            test = X.iloc[:31].copy()
            test.insert(0, "id", np.arange(9000, 9031))
            test = test.sample(frac=1, random_state=7).reset_index(drop=True)
            test.loc[0, CAT_COLS[0]] = "unknown_at_training"
            test.to_csv(test_file, index=False)
            # Inference does not need train.csv or the original data.
            train_file.rename(root / "train_hidden.csv")
            run_gbdt.main(["predict", "--test-file", str(test_file), "--output-dir", str(output),
                           "--submission-dir", str(submission_dir)])
            result = pd.read_csv(submission_dir / "submission.csv")
            self.assertEqual(list(result.columns), ["id", "is_fraud"])
            np.testing.assert_array_equal(result.id, test.id)
            self.assertTrue(((result.is_fraud > 0) & (result.is_fraud < 1)).all())
            self.assertGreater(result.is_fraud.nunique(), 1)
            # Verify that a model's saved predictions are mean LOGIT, not mean probability.
            fold_predictions = []
            for fold in (1, 2):
                folder = output / "folds" / "seed_42" / f"fold_{fold:02d}"
                encoder = joblib.load(folder / "features.joblib")
                model = joblib.load(folder / "xgb_d2.joblib")
                fold_predictions.append(predict_probability("xgb_d2", model, encoder.transform(test.drop(columns="id"))))
            expected = expit(np.mean(logit(np.clip(fold_predictions, 1e-6, 1 - 1e-6)), axis=0))
            np.testing.assert_allclose(np.load(output / "test_xgb_d2.npy"), expected, rtol=0, atol=1e-12)
            matrix = np.column_stack([np.load(output / f"test_{name}.npy") for name in MODEL_NAMES])
            np.testing.assert_allclose(result.is_fraud, expit(logit(matrix).mean(axis=1)), atol=1e-10)
            metadata = json.loads((submission_dir / "submission_metadata.json").read_text())
            self.assertFalse(metadata["test_used_for_fitting"])
            self.assertFalse(metadata["original_dataset_used_for_fitting"])
            # A controlled asymmetric case distinguishes the aggregation spaces:
            # sigmoid((logit(.1) + logit(.8))/2) = .4, whereas mean(.1,.8)=.45.
            calls = 0

            def known_fold_probabilities(name, model, features):
                nonlocal calls
                value = 0.1 if calls < len(MODEL_NAMES) else 0.8
                calls += 1
                return np.full(len(features), value)

            with patch("scripts.run_gbdt.predict_probability", side_effect=known_fold_probabilities):
                run_gbdt.main(["predict", "--test-file", str(test_file), "--output-dir", str(output),
                               "--submission-dir", str(submission_dir)])
            for name in MODEL_NAMES:
                np.testing.assert_allclose(np.load(output / f"test_{name}.npy"), 0.4, rtol=0, atol=1e-12)
            np.testing.assert_allclose(pd.read_csv(submission_dir / "submission.csv").is_fraud, 0.4, rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
