"""Model 2/6 (Minh): Regularized Spline + OneHot + Logit-TE Logistic Regression."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from ..config import CAT_COLS, DEFAULT_OUTPUT_DIR, FLOAT_COLS, FLOAT_COLS_2D, INT_COLS, N_SPLITS, PROB_EPS
from ..cv_runner import run_single_model_cv, to_logits
from ..features import V2_CONFIG, add_fold_features, build_digit_keys, load_data

MODEL_NAME = "spline_lr"
MEMBER = "Minh"

ZERO_VARIANCE_COLS = frozenset(
    {
        "hours_since_last_txn__hundreds",
        "distance_from_home_km__hundreds",
        "velocity_score__hundreds",
        "velocity_score__round99",
        "merchant_risk_score__round99",
    }
)
SKEWED_FLOAT_INDICES = tuple(list(FLOAT_COLS).index(c) for c in FLOAT_COLS_2D)
DIGIT_OHE_SUFFIXES = ("__cents", "__tens", "__ones", "__lead", "__tenths", "__hundredths")


def _to_logit(values: np.ndarray) -> np.ndarray:
    return logit(np.clip(values, PROB_EPS, 1.0 - PROB_EPS))


def _log_transform_skewed(values: np.ndarray) -> np.ndarray:
    out = np.asarray(values, dtype=np.float64).copy()
    out[:, SKEWED_FLOAT_INDICES] = np.log1p(np.maximum(out[:, SKEWED_FLOAT_INDICES], 0.0))
    return out


def _append_digit_categories(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    digit_keys = {
        f"digit_{name}": vals
        for name, vals in build_digit_keys(frame).items()
        if name.endswith(DIGIT_OHE_SUFFIXES)
    }
    cols = list(digit_keys)
    return pd.concat([frame, pd.DataFrame(digit_keys, index=frame.index)], axis=1), cols


def build_model(
    columns,
    *,
    logit_te: bool = True,
    C: float = 0.05,
    n_knots: int = 10,
    degree: int = 3,
    extra_cat_cols: list[str] | None = None,
    max_iter: int = 1000,
) -> Pipeline:
    """Build a regularized Spline-LR pipeline on filtered v2 features."""
    extra_cats = list(extra_cat_cols or [])
    categorical = list(CAT_COLS) + list(INT_COLS) + extra_cats
    float_cols = list(FLOAT_COLS)
    te_columns = [col for col in columns if col.startswith(("te_", "orig_te_")) and col not in ZERO_VARIANCE_COLS]
    numeric = [
        col
        for col in columns
        if col not in categorical + float_cols + te_columns and col not in ZERO_VARIANCE_COLS
    ]
    te_steps = [] if logit_te else [FunctionTransformer(_to_logit)]

    preprocessor = ColumnTransformer(
        [
            (
                "spline",
                make_pipeline(
                    SimpleImputer(strategy="median", keep_empty_features=True),
                    FunctionTransformer(_log_transform_skewed),
                    SplineTransformer(
                        n_knots=n_knots,
                        degree=degree,
                        knots="quantile",
                        include_bias=False,
                        sparse_output=True,
                    ),
                ),
                float_cols,
            ),
            ("onehot", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("te", make_pipeline(*te_steps, StandardScaler()), te_columns),
            (
                "numeric",
                make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()),
                numeric,
            ),
        ],
        sparse_threshold=1.0,
    )
    return make_pipeline(preprocessor, LogisticRegression(C=C, solver="lbfgs", max_iter=max_iter))


def train(
    X,
    y,
    X_test,
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    n_splits: int = N_SPLITS,
):
    """Train v3 Dual-Representation Spline-LR (compact + digit-OHE logit ensemble)."""
    start = perf_counter()

    def predict_fold(train_idx, val_idx, seed, fold):
        y_tr = y.iloc[train_idx]
        X_tr, X_val, X_te = add_fold_features(
            X.iloc[train_idx], y_tr, X.iloc[val_idx], X_test, config=V2_CONFIG
        )
        X_tr_d, digit_cols = _append_digit_categories(X_tr)
        X_val_d, _ = _append_digit_categories(X_val)
        X_te_d, _ = _append_digit_categories(X_te)

        compact = build_model(X_tr.columns, logit_te=V2_CONFIG.logit_te, C=0.05, n_knots=10)
        digit_rich = build_model(
            X_tr_d.columns, logit_te=V2_CONFIG.logit_te, C=0.02, n_knots=20, extra_cat_cols=digit_cols
        )
        with threadpool_limits(limits=1, user_api="blas"):
            compact.fit(X_tr, y_tr)
            val_a = compact.predict_proba(X_val)[:, 1]
            test_a = compact.predict_proba(X_te)[:, 1]

            digit_rich.fit(X_tr_d, y_tr)
            val_b = digit_rich.predict_proba(X_val_d)[:, 1]
            test_b = digit_rich.predict_proba(X_te_d)[:, 1]

        val_prob = expit(0.5 * to_logits(val_a, len(val_idx)) + 0.5 * to_logits(val_b, len(val_idx)))
        test_prob = expit(0.5 * to_logits(test_a, len(X_test)) + 0.5 * to_logits(test_b, len(X_test)))
        return val_prob, test_prob

    result = run_single_model_cv(
        MODEL_NAME, y, len(X_test), predict_fold, output_dir=output_dir, n_splits=n_splits
    )
    print(f"[{MODEL_NAME}] Finished in {perf_counter() - start:.1f}s", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-splits", type=int, choices=[5, 10], default=N_SPLITS)
    args = parser.parse_args()
    X, y, X_test = load_data(args.data_dir)
    train(X, y, X_test, output_dir=args.output_dir, n_splits=args.n_splits)


if __name__ == "__main__":
    main()
