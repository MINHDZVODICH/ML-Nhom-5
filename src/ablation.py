"""Run the S6E11 feature ablation on the first shared outer fold."""

import argparse
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from lightgbm import LGBMClassifier, early_stopping
from sklearn.metrics import roc_auc_score

from .features import (
    HIGH_CARDINALITY, ORIGINAL_FILENAME, V1_CONFIG, add_fold_features,
    find_data_dir, get_folds, load_data, load_original,
)

ORIGINAL_SOURCE = "https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026"


def run_ablation(data_dir, original_path, report_path, jobs):
    X, y, X_test = load_data(data_dir)
    tr_idx, val_idx = next(get_folds(y, 5))
    X_tr, X_val, y_tr, y_val = X.iloc[tr_idx], X.iloc[val_idx], y.iloc[tr_idx], y.iloc[val_idx]
    original, excluded = load_original(original_path, X, X_test) if original_path.is_file() else (None, 0)
    results = {}

    with report_path.open("w", encoding="utf-8", buffering=1) as report:
        def log(message):
            print(message, flush=True)
            print(message, file=report)

        log("FEATURE ABLATION V2 — Kaggle S6E11")
        log(f"Train: {len(X):,} rows, {X.shape[1]} features, {y.sum():,} fraud ({y.mean():.4%})")
        log(f"Test: {len(X_test):,} rows. Fold 1: {len(tr_idx):,} fit / {len(val_idx):,} validation.")
        log("Outer: StratifiedKFold(5, shuffle=True, seed=42). Inner TE: 5 folds, seed=123.")
        log("OOF train rates/counts use inner-fit rows; validation rates/counts use outer-train rows.")
        log("Unseen keys use fit prior and count=0. NaN digit bucket=-1; signed digits use magnitude.")
        log(f"High-cardinality threshold: {HIGH_CARDINALITY} distinct keys in the fit partition.")
        log(f"Original source: {ORIGINAL_SOURCE}")
        if original is None:
            log("Group 4 skipped: original CSV unavailable.")
        else:
            log(f"Original TE: {len(original):,} source rows retained; {excluded:,} exact competition matches excluded.")
        log(f"LightGBM {version('lightgbm')}; scikit-learn {version('scikit-learn')}; jobs={jobs}.")
        log("CPU notebook settings: num_leaves=3, n_estimators=5000, learning_rate=0.04, "
            "max_bin=511, min_child_samples=50, subsample=0.8 (freq=1), colsample_bytree=0.70, "
            "reg_alpha=2, reg_lambda=10, seed=42, early_stopping=100.")
        log("Experiment | Columns | Best iteration | Fold-1 ROC-AUC | Delta vs v1 | Seconds")

        def score(config, name):
            if config in results:
                return results[config]
            start = perf_counter()
            tr, val, _ = add_fold_features(
                X_tr, y_tr, X_val, X_test.iloc[:0], config=config, original=original,
            )
            model = LGBMClassifier(
                num_leaves=3, n_estimators=5000, learning_rate=0.04, min_child_samples=50,
                max_bin=511, subsample=0.8, subsample_freq=1, colsample_bytree=0.70,
                reg_alpha=2.0, reg_lambda=10.0, random_state=42, n_jobs=jobs, verbosity=-1,
            )
            model.fit(tr, y_tr, eval_set=[(val, y_val)], eval_metric="auc",
                      callbacks=[early_stopping(100, verbose=False)])
            auc = roc_auc_score(y_val, model.predict_proba(val)[:, 1])
            delta = auc - results.get(V1_CONFIG, auc)
            log(f"{name} | {tr.shape[1]} | {model.best_iteration_} | {auc:.8f} | {delta:+.8f} | {perf_counter() - start:.1f}")
            results[config] = auc
            return auc

        winner = V1_CONFIG
        score(winner, "v1: raw digit TE")
        groups = {"integers": "G1: integer TE/count/mod", "floats": "G2: exact float TE/digits/flags"}
        if original is not None and not original.empty:
            groups["original"] = "G4: original TE"

        isolated = {group: score(replace(V1_CONFIG, **{group: True}), name) for group, name in groups.items()}
        for group in sorted(isolated, key=isolated.get, reverse=True):
            if isolated[group] <= results[V1_CONFIG]:
                continue
            trial = replace(winner, **{group: True})
            active = "+".join(name for name in groups if getattr(trial, name))
            if score(trial, active) > results[winner]:
                winner = trial

        selected_groups = winner
        for low, high in [(20, 20), (10, 20), (20, 50), (10, 50)]:
            for use_logit in (False, True):
                trial = replace(selected_groups, logit_te=use_logit, smooth_low=low, smooth_high=high)
                representation = "logit" if use_logit else "raw"
                if score(trial, f"G3: {representation}, smooth low/high={low}/{high}") > results[winner]:
                    winner = trial

        log(f"Selected: {winner}")
        log(f"Selected ROC-AUC: {results[winner]:.8f} (delta vs v1: {results[winner] - results[V1_CONFIG]:+.8f}).")
        log("Selection: strict measured gain on Fold 1. This fold also selects the feature configuration.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--original-data", type=Path)
    parser.add_argument("--report", type=Path, default=Path("feature_ablation_v2.txt"))
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    data_dir = args.data_dir or find_data_dir()
    if args.original_data is not None and not args.original_data.is_file():
        parser.error(f"original CSV not found: {args.original_data}")
    run_ablation(data_dir, args.original_data or data_dir / ORIGINAL_FILENAME, args.report, args.jobs)


if __name__ == "__main__":
    main()
