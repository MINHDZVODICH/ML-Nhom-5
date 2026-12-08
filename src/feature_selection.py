"""Stage 1: Feature Selection following Lecture 07 (Unsupervised, Filter, Wrapper).

SHARED MODULE — Combines:
1. Unsupervised checks: missing rate, near-zero variance, high collinearity pairs.
2. Supervised Filter methods: Mutual Information (Information Gain), Spearman's Rho, Chi-square.
3. Supervised Wrapper method: Forward group selection on Fold 1 (LightGBM 3-leaf probe).
"""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from scipy.stats import spearmanr
from sklearn.feature_selection import chi2, mutual_info_classif
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from .config import (
    BOOL_COLS,
    CAT_COLS,
    DEFAULT_OUTPUT_DIR,
    INT_COLS,
    N_SPLITS,
    ORIGINAL_FILENAME,
    SPLIT_SEED,
)
from .features import (
    V1_CONFIG,
    V2_CONFIG,
    add_fold_features,
    find_data_dir,
    get_folds,
    load_data,
    load_original,
)


def detect_near_zero_variance(frame: pd.DataFrame, threshold: float = 1e-8) -> list[str]:
    """Return numeric columns whose variance on the fit fold is at or below threshold."""
    numeric = frame.select_dtypes(include=[np.number])
    variances = numeric.var(axis=0, ddof=0)
    return [col for col, var in variances.items() if not np.isfinite(var) or var <= threshold]


def detect_high_collinearity(
    frame: pd.DataFrame, threshold: float = 0.98
) -> list[dict[str, float | str]]:
    """Return numeric column pairs whose absolute Pearson correlation exceeds threshold."""
    numeric = frame.select_dtypes(include=[np.number]).fillna(0.0)
    corr = numeric.corr().abs()
    cols = list(corr.columns)
    pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(corr.iat[i, j])
            if np.isfinite(val) and val >= threshold:
                pairs.append({"col_a": cols[i], "col_b": cols[j], "abs_corr": round(val, 6)})
    pairs.sort(key=lambda item: item["abs_corr"], reverse=True)
    return pairs


def compute_filter_scores(
    X_fit: pd.DataFrame,
    y_fit: pd.Series,
    *,
    sample_size: int = 50_000,
    seed: int = SPLIT_SEED,
) -> pd.DataFrame:
    """Rank features using Lecture 07 Filter criteria: Mutual Info, Spearman's Rho, Chi-square."""
    y_arr = np.asarray(y_fit, dtype=int)
    if len(y_arr) > sample_size:
        idx, _ = train_test_split(
            np.arange(len(y_arr)), train_size=sample_size, stratify=y_arr, random_state=seed
        )
        X_sub = X_fit.iloc[idx]
        y_sub = y_arr[idx]
    else:
        X_sub = X_fit
        y_sub = y_arr

    encoded_cols: dict[str, np.ndarray] = {}
    discrete_mask = []
    for col in X_sub.columns:
        if isinstance(X_sub[col].dtype, pd.CategoricalDtype):
            encoded_cols[col] = X_sub[col].cat.codes.to_numpy(dtype=np.float64)
            discrete_mask.append(True)
        else:
            vals = pd.to_numeric(X_sub[col], errors="coerce").to_numpy(dtype=np.float64)
            median = float(np.nanmedian(vals)) if np.isfinite(vals).any() else 0.0
            encoded_cols[col] = np.where(np.isfinite(vals), vals, median)
            discrete_mask.append(col in BOOL_COLS or col in INT_COLS)
    encoded = pd.DataFrame(encoded_cols, index=X_sub.index)

    mi_scores = mutual_info_classif(
        encoded.to_numpy(),
        y_sub,
        discrete_features=np.asarray(discrete_mask, dtype=bool),
        random_state=seed,
    )

    spearman_scores = []
    for col in encoded.columns:
        rho = spearmanr(encoded[col].to_numpy(), y_sub).statistic
        spearman_scores.append(abs(float(rho)) if np.isfinite(rho) else 0.0)

    chi2_map: dict[str, float] = {}
    non_neg_cols = [c for c in encoded.columns if (encoded[c].to_numpy() >= 0).all()]
    if non_neg_cols:
        chi_vals, _ = chi2(encoded[non_neg_cols].to_numpy(), y_sub)
        for col, val in zip(non_neg_cols, chi_vals, strict=True):
            chi2_map[col] = float(val) if np.isfinite(val) else 0.0

    table = pd.DataFrame(
        {
            "feature": encoded.columns,
            "mutual_info": mi_scores,
            "abs_spearman": spearman_scores,
            "chi2": [chi2_map.get(c, np.nan) for c in encoded.columns],
        }
    )
    return table.sort_values("mutual_info", ascending=False).reset_index(drop=True)


def run_forward_wrapper_selection(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test_empty: pd.DataFrame,
    *,
    original: pd.DataFrame | None = None,
    jobs: int = 6,
) -> dict:
    """Wrapper Forward Selection over feature groups on Fold 1 using a fixed 3-leaf LGB probe."""
    results = {}
    history = []

    def probe(config, label: str) -> float:
        if config in results:
            return results[config]
        start = perf_counter()
        tr, val, _ = add_fold_features(X_tr, y_tr, X_val, X_test_empty, config=config, original=original)
        model = LGBMClassifier(
            num_leaves=3,
            n_estimators=5000,
            learning_rate=0.04,
            min_child_samples=50,
            max_bin=511,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.70,
            reg_alpha=2.0,
            reg_lambda=10.0,
            random_state=SPLIT_SEED,
            n_jobs=jobs,
            verbosity=-1,
        )
        model.fit(
            tr,
            y_tr,
            eval_set=[(val, y_val)],
            eval_metric="auc",
            callbacks=[early_stopping(100, verbose=False)],
        )
        auc = float(roc_auc_score(y_val, model.predict_proba(val)[:, 1]))
        results[config] = auc
        history.append(
            {
                "experiment": label,
                "n_features": int(tr.shape[1]),
                "best_iteration": int(model.best_iteration_),
                "fold1_roc_auc": round(auc, 8),
                "delta_vs_v1": round(auc - results.get(V1_CONFIG, auc), 8),
                "seconds": round(perf_counter() - start, 1),
            }
        )
        return auc

    winner = V1_CONFIG
    probe(winner, "v1: digit TE baseline")
    groups = {"integers": "G1: integer TE/count/mod", "floats": "G2: exact float TE/digits/flags"}
    if original is not None and not original.empty:
        groups["original"] = "G4: original dataset TE"

    isolated = {g: probe(replace(V1_CONFIG, **{g: True}), label) for g, label in groups.items()}
    for group in sorted(isolated, key=isolated.get, reverse=True):
        if isolated[group] <= results[V1_CONFIG]:
            continue
        trial = replace(winner, **{group: True})
        active = "+".join(name for name in groups if getattr(trial, name))
        if probe(trial, f"forward:{active}") > results[winner]:
            winner = trial

    selected_groups = winner
    for low, high in [(20, 20), (10, 20), (20, 50), (10, 50)]:
        for use_logit in (False, True):
            trial = replace(selected_groups, logit_te=use_logit, smooth_low=low, smooth_high=high)
            rep = "logit" if use_logit else "raw"
            if probe(trial, f"G3:{rep} smooth={low}/{high}") > results[winner]:
                winner = trial

    return {
        "selected_config": asdict(winner),
        "selected_roc_auc": round(results[winner], 8),
        "history": history,
    }


def run_feature_selection(
    data_dir: Path | None = None,
    *,
    output_path: Path = DEFAULT_OUTPUT_DIR / "feature_selection.json",
    run_wrapper: bool = False,
    original_path: Path | None = None,
    jobs: int = 6,
) -> dict:
    """Execute Stage 1 diagnostics on Fold 1 outer-train (leak-free) and write JSON report."""
    resolved_dir = data_dir or find_data_dir()
    X, y, X_test = load_data(resolved_dir)
    tr_idx, val_idx = next(get_folds(y, n_splits=N_SPLITS, seed=SPLIT_SEED))
    X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
    X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

    tr_v2, _, _ = add_fold_features(X_tr, y_tr, X_val.iloc[:1], X_test.iloc[:0], config=V2_CONFIG)
    zero_var = detect_near_zero_variance(tr_v2)
    collinear = detect_high_collinearity(tr_v2, threshold=0.98)
    filter_df = compute_filter_scores(tr_v2, y_tr)

    report = {
        "n_raw_features": int(X.shape[1]),
        "n_v2_features": int(tr_v2.shape[1]),
        "active_config": asdict(V2_CONFIG),
        "unsupervised": {
            "missing_values_train": int(X_tr.isna().sum().sum()),
            "near_zero_variance": zero_var,
            "high_collinearity_pairs_ge_0_98": collinear,
        },
        "supervised_filter_top20": filter_df.head(20).round(6).to_dict(orient="records"),
        "supervised_filter_bottom10": filter_df.tail(10).round(6).to_dict(orient="records"),
    }

    if run_wrapper:
        orig_csv = original_path or (resolved_dir / ORIGINAL_FILENAME)
        original = load_original(orig_csv, X, X_test)[0] if orig_csv.is_file() else None
        report["wrapper_forward_selection"] = run_forward_wrapper_selection(
            X_tr, y_tr, X_val, y_val, X_test.iloc[:0], original=original, jobs=jobs
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR / "feature_selection.json")
    parser.add_argument("--run-wrapper", action="store_true", help="Also re-run Fold-1 forward wrapper.")
    parser.add_argument("--original-data", type=Path)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    report = run_feature_selection(
        args.data_dir,
        output_path=args.output,
        run_wrapper=args.run_wrapper,
        original_path=args.original_data,
        jobs=args.jobs,
    )
    print(f"Features: {report['n_raw_features']} raw -> {report['n_v2_features']} v2")
    print(f"Near-zero variance: {report['unsupervised']['near_zero_variance']}")
    print(f"High collinearity pairs (>=0.98): {len(report['unsupervised']['high_collinearity_pairs_ge_0_98'])}")
    print("Top 10 features by Mutual Information:")
    for row in report["supervised_filter_top20"][:10]:
        print(f"  {row['feature']:34s} MI={row['mutual_info']:.5f} |Spearman|={row['abs_spearman']:.5f}")
    print(f"Saved report to {args.output}")


if __name__ == "__main__":
    main()
