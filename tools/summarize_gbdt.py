"""Verify the real full-run outputs, then generate a concise results report."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models_gbdt import MODEL_NAMES


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--submission-dir", type=Path, default=ROOT / "submission")
    parser.add_argument("--test-file", type=Path, default=ROOT / "data/test.csv")
    parser.add_argument("--train-file", type=Path, help="Optional relocated train.csv for scoring the saved OOF blend")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/GBDT_RESULTS.md")
    parser.add_argument("--location", help="Optional description of the execution environment")
    args = parser.parse_args()
    manifest = read_json(args.output_dir / "training_manifest.json")
    if manifest["state"] != "complete":
        raise RuntimeError("Full training is not complete; refusing to write a success report")
    config = manifest["config"]
    location = args.location or (
        f"Current machine; XGBoost/CatBoost device={config['settings']['device']}; "
        f"LightGBM device={config['settings']['lgb_device']}"
    )
    names = config["models"]
    if set(names) != set(MODEL_NAMES):
        raise AssertionError("Expected all six requested GBDTs")
    metadata = read_json(args.submission_dir / "submission_metadata.json")
    if metadata["training_signature"] != manifest["signature"]:
        raise AssertionError("Submission belongs to a different training run")
    if metadata["test_used_for_fitting"] or metadata["original_dataset_used_for_fitting"]:
        raise AssertionError("Only train.csv may be used for fitting")
    test_ids = pd.read_csv(args.test_file, usecols=["id"])["id"].to_numpy()
    saved_test_ids = np.load(args.output_dir / "test_ids.npy", allow_pickle=False)
    np.testing.assert_array_equal(saved_test_ids, test_ids)
    train_ids = np.load(args.output_dir / "train_ids.npy", allow_pickle=False)
    if len(train_ids) != config["rows"]:
        raise AssertionError("Wrong number of training IDs")
    prediction_logit = np.zeros(len(test_ids), dtype=np.float64)
    oof_logit = np.zeros(len(train_ids), dtype=np.float64)
    for name in names:
        for prefix, count in (("oof", len(train_ids)), ("test", len(test_ids))):
            path = args.output_dir / f"{prefix}_{name}.npy"
            values = np.load(path, allow_pickle=False)
            if values.dtype != np.float64 or values.shape != (count,):
                raise AssertionError(f"Wrong dtype/shape: {path}")
            if not np.isfinite(values).all() or not np.all((values >= 0) & (values <= 1)):
                raise AssertionError(f"Invalid probabilities: {path}")
            if prefix == "test":
                prediction_logit += metadata["ensemble_weights"][name] * logit(values)
            else:
                oof_logit += metadata["ensemble_weights"][name] * logit(np.clip(values, 1e-6, 1 - 1e-6))
        if manifest["oof_metrics"][name]["oof_coverage_per_row"] != len(config["seeds"]):
            raise AssertionError(f"Incomplete OOF coverage: {name}")
    submission = pd.read_csv(args.submission_dir / "submission.csv")
    if list(submission.columns) != ["id", "is_fraud"]:
        raise AssertionError("CSV must have exactly id,is_fraud")
    np.testing.assert_array_equal(submission["id"].to_numpy(), test_ids)
    if not submission.is_fraud.between(0, 1, inclusive="neither").all():
        raise AssertionError("CSV must contain interior probabilities, not class labels")
    if submission.is_fraud.nunique() <= 2:
        raise AssertionError("CSV unexpectedly contains two or fewer unique scores")
    np.testing.assert_allclose(submission.is_fraud, expit(prediction_logit), rtol=0, atol=1e-10)
    ensemble_oof_metrics = None
    train_file = args.train_file or Path(config["train_file"])
    if train_file.is_file():
        checksum = hashlib.sha256()
        with train_file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(2 ** 20), b""):
                checksum.update(chunk)
        if checksum.hexdigest() != config["train_sha256"]:
            raise AssertionError("Training data changed since fitting; refusing to score mismatched OOF predictions")
        labels = pd.read_csv(train_file, usecols=["id", "is_fraud"])
        np.testing.assert_array_equal(labels.id.to_numpy(), train_ids)
        ensemble_oof_metrics = {
            "roc_auc": float(roc_auc_score(labels.is_fraud, oof_logit)),
            "average_precision": float(average_precision_score(labels.is_fraud, oof_logit)),
        }
    tuning = args.output_dir / "tuning"
    search = read_json(tuning / "catboost_search.json")
    best = read_json(tuning / "catboost_best.json")
    references = read_json(tuning / "fold1_references.json")
    baseline = next(r for r in search if not r["eligible"])
    feature_note = (
        "This run uses the supplied v1 features. Full v2 training on Kaggle remains a separate step after Minh supplies v2."
        if config["feature_factory"] == "src.features:create_v1_features"
        else f"Custom feature factory used: `{config['feature_factory']}`."
    )
    lines = [
        "# GBDT results", "", f"Verified: {datetime.now().isoformat(timespec='seconds')}", "",
        f"Execution: {location}.",
        f"Features: `{config['feature_factory']}`; {config['folds']}-fold, seeds {config['seeds']}.",
        f"Training rows: {config['rows']:,}; test rows: {len(test_ids):,}.",
        "Only train.csv was used for fitting. Original data was excluded; test was used only for inference.",
        feature_note,
        "", f"## CatBoost Fold-1 ablation ({best['folds']}-fold split, seed {best['seed']})", "",
        "| Candidate | ROC-AUC | Average precision | Best iteration | Seconds |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in search:
        if row["status"] == "ok":
            lines.append(f"| {row['name']} | {row['roc_auc']:.8f} | {row['average_precision']:.8f} | {row['best_iteration']} | {row['seconds']:.1f} |")
        else:
            lines.append(f"| {row['name']} | Failed; see search JSON | | | |")
    lines += ["", f"Selected: `{best['name']}`, parameters `{json.dumps(best['params'], sort_keys=True)}`.",
              f"Fold-1 AUC change vs CatBoost baseline: {best['roc_auc'] - baseline['roc_auc']:+.8f}.",
              "", "Same-fold references:", ""]
    for name, row in references.items():
        lines.append(f"- `{name}`: AUC {row['roc_auc']:.8f}; AP {row['average_precision']:.8f}.")
    lines += ["", "The ablation scores were used for selection and are exploratory, not an independent holdout score.",
              "", "## Full OOF results", "", "| Model | OOF ROC-AUC | OOF AP | Mean fold AUC | Fold AUC std |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for name in names:
        row = manifest["oof_metrics"][name]
        lines.append(f"| {name} | {row['roc_auc']:.8f} | {row['average_precision']:.8f} | {row['fold_auc_mean']:.8f} | {row['fold_auc_std']:.8f} |")
    if ensemble_oof_metrics:
        lines += ["", f"Fixed logit blend of saved OOF: AUC {ensemble_oof_metrics['roc_auc']:.8f}; AP {ensemble_oof_metrics['average_precision']:.8f}."]
    else:
        lines += ["", "OOF blend score skipped because training labels were not available at the recorded path."]
    lines += ["", "These are OOF scores computed from train.csv, not Kaggle leaderboard scores.",
              "", "## Verified submission", "", "File: `submission/submission.csv`.",
              f"Columns: `id,is_fraud`; rows: {len(submission):,}; original test ID order preserved.",
              f"Probability range: {submission.is_fraud.min():.10f} to {submission.is_fraud.max():.10f}.",
              f"Unique probabilities: {submission.is_fraud.nunique():,}.",
              f"Fold predictions are averaged in logit space; model weights: `{json.dumps(metadata['ensemble_weights'], sort_keys=True)}`.",
              "All 12 OOF/test NPY files passed float64, shape, finite-value and probability-range checks.",
              "CSV probabilities match recomputation from saved model outputs within CSV rounding precision.", ""]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"verified": True, "report": str(args.report), "training_rows": len(train_ids),
                      "submission_rows": len(submission), "unique_probabilities": int(submission.is_fraud.nunique()),
                      "selected_catboost": best["name"], "oof_metrics": manifest["oof_metrics"],
                      "ensemble_oof_metrics": ensemble_oof_metrics}, indent=2))


if __name__ == "__main__":
    main()
