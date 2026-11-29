"""Train EBM and spline logistic regression on the shared S6E11 folds."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from interpret.glassbox import ExplainableBoostingClassifier
from joblib import parallel_config
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from .features import (
    CAT_COLS, FLOAT_COLS, INT_COLS, ORIGINAL_FILENAME, PROB_EPS, V2_CONFIG,
    add_fold_features, find_data_dir, get_folds, load_data, load_original,
)


def build_ebm(interactions: int, jobs: int):
    return ExplainableBoostingClassifier(
        interactions=interactions, max_bins=256, max_interaction_bins=32,
        outer_bags=4, learning_rate=0.04, max_rounds=3_000, n_jobs=jobs, random_state=42,
    )


def _logit_te(values):
    return logit(np.clip(values, PROB_EPS, 1.0 - PROB_EPS))


def build_spline_lr(columns, logit_te: bool):
    categorical = CAT_COLS + INT_COLS
    te_columns = [col for col in columns if col.startswith(("te_", "orig_te_"))]
    numeric = [col for col in columns if col not in categorical + FLOAT_COLS + te_columns]
    te_steps = [] if logit_te else [FunctionTransformer(_logit_te)]
    preprocessor = ColumnTransformer([
        ("spline", make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            SplineTransformer(n_knots=10, degree=3, knots="quantile", include_bias=False, sparse_output=True),
        ), FLOAT_COLS),
        ("onehot", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("te", make_pipeline(*te_steps, StandardScaler()), te_columns),
        ("numeric", make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
        ), numeric),
    ], sparse_threshold=1.0)
    return make_pipeline(preprocessor, LogisticRegression(C=1.0, solver="lbfgs", max_iter=600))


def train_additive(X, y, X_test, *, output_dir, config=V2_CONFIG, original=None, n_splits=5, jobs=4):
    names = ("ebm_0", "ebm_10", "spline_lr")
    oof = {name: np.full(len(X), np.nan, dtype=np.float64) for name in names}
    test_logit = {name: np.zeros(len(X_test), dtype=np.float64) for name in names}
    start = perf_counter()
    print(f"CV: {n_splits} folds, seed=42 | {config}", flush=True)
    print(f"InterpretML {version('interpret-core')} | scikit-learn {version('scikit-learn')}", flush=True)

    for fold, (tr_idx, val_idx) in enumerate(get_folds(y, n_splits), start=1):
        fold_start = perf_counter()
        y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
        tr, val, test = add_fold_features(
            X.iloc[tr_idx], y_tr, X.iloc[val_idx], X_test, config=config, original=original,
        )
        print(f"Fold {fold}/{n_splits} | {tr.shape[1]} columns | features {perf_counter() - fold_start:.1f}s", flush=True)
        models = (build_ebm(0, jobs), build_ebm(10, jobs), build_spline_lr(tr.columns, config.logit_te))
        def fit_predict(name, model):
            model_start = perf_counter()
            with parallel_config(prefer="threads"):
                model.fit(tr, y_tr)
                val_prob = model.predict_proba(val)[:, 1]
                test_prob = model.predict_proba(test)[:, 1]
            val_prob = np.clip(val_prob, PROB_EPS, 1.0 - PROB_EPS)
            auc = roc_auc_score(y_val, val_prob)
            print(f"  {name}: ROC-AUC {auc:.8f} | {perf_counter() - model_start:.1f}s", flush=True)
            return val_prob, _logit_te(test_prob)

        with threadpool_limits(limits=1, user_api="blas"), ThreadPoolExecutor(max_workers=3) as pool:
            for name, (val_prob, fold_test_logit) in zip(names, pool.map(fit_predict, names, models), strict=True):
                oof[name][val_idx] = val_prob
                test_logit[name] += fold_test_logit / n_splits

    scores = {name: roc_auc_score(y, preds) for name, preds in oof.items()}
    for name, auc in scores.items():
        print(f"OOF {name}: {auc:.8f}", flush=True)
    winner = max(("ebm_0", "ebm_10"), key=scores.get)
    files = {
        "oof_ebm.npy": oof[winner], "test_ebm.npy": expit(test_logit[winner]),
        "oof_spline_lr.npy": oof["spline_lr"], "test_spline_lr.npy": expit(test_logit["spline_lr"]),
    }
    for name, probs in files.items():
        if not np.all((probs > 0) & (probs < 1)):
            raise ValueError(f"{name} contains invalid probabilities")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as staging_dir:
        staging_dir = Path(staging_dir)
        for name, probs in files.items():
            np.save(staging_dir / name, probs)
        for name in files:
            (staging_dir / name).replace(output_dir / name)
    print(f"Saved {winner} and spline_lr to {output_dir} | total {perf_counter() - start:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--original-data", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--n-splits", type=int, choices=[5, 10], default=5)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    data_dir = args.data_dir or find_data_dir()
    X, y, X_test = load_data(data_dir)
    original = None
    if V2_CONFIG.original:
        original, _ = load_original(args.original_data or data_dir / ORIGINAL_FILENAME, X, X_test)
    train_additive(X, y, X_test, output_dir=args.output_dir, original=original,
                   n_splits=args.n_splits, jobs=args.jobs)


if __name__ == "__main__":
    main()
