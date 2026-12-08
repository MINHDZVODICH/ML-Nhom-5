"""Stage 3: IMMUTABLE Benchmark Evaluator for Kaggle Playground Series S6E11.

================================================================================
DO NOT MODIFY THIS FILE DURING MODEL OPTIMIZATION.
Every team member must evaluate their OOF predictions using this exact benchmark
so scores recorded in optimize/<model_name>/<version>.json are 100% comparable.
================================================================================

Official Kaggle S6E11 metric: ROC-AUC on is_fraud.
Secondary diagnostics: Per-fold ROC-AUC (Stratified 5-Fold, seed=42), Log-Loss,
Brier Score, PR-AUC, Average Precision, and Recall at FPR <= 0.5%.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from .config import (
    BENCHMARK_METRIC,
    COMPETITION_NAME,
    DEFAULT_OUTPUT_DIR,
    MODEL_OWNERS,
    N_SPLITS,
    OPERATING_FPR_LIMIT,
    PROB_EPS,
    SELECTED_MODELS,
    SPLIT_SEED,
    TARGET,
)
from .features import find_data_dir, get_folds


def validate_probabilities(prob: np.ndarray, n_rows: int) -> np.ndarray:
    """Ensure predictions are 1D finite float64 probabilities strictly in (0, 1)."""
    values = np.asarray(prob, dtype=np.float64)
    if values.shape != (n_rows,):
        raise ValueError(f"Expected prediction shape ({n_rows},), got {values.shape}.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Predictions contain NaN or infinite values.")
    if not np.all((values > 0.0) & (values < 1.0)):
        raise ValueError("Predictions must lie strictly inside (0, 1).")
    return values


def score_predictions(y_true: np.ndarray, prob: np.ndarray) -> dict[str, float | None]:
    """Compute official S6E11 ROC-AUC and production fraud diagnostics."""
    y = np.asarray(y_true, dtype=int)
    p = validate_probabilities(prob, len(y))
    fpr, recall, thresholds = roc_curve(y, p, drop_intermediate=False)
    eligible = np.flatnonzero(fpr <= OPERATING_FPR_LIMIT)
    op_idx = eligible[np.argmax(recall[eligible])]
    precision, pr_recall, _ = precision_recall_curve(y, p)
    op_threshold = thresholds[op_idx]
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, PROB_EPS, 1.0 - PROB_EPS))),
        "brier": float(brier_score_loss(y, p)),
        "pr_auc": float(auc(pr_recall, precision)),
        "average_precision": float(average_precision_score(y, p)),
        "recall_at_fpr_0_005": float(recall[op_idx]),
        "fpr_at_threshold": float(fpr[op_idx]),
        "threshold_at_fpr_0_005": float(op_threshold) if np.isfinite(op_threshold) else None,
    }


def evaluate_oof(
    y_true: np.ndarray,
    oof_prob: np.ndarray,
    *,
    train_roc_auc: float | None = None,
) -> dict:
    """Evaluate an OOF probability vector against the frozen S6E11 benchmark."""
    y = np.asarray(y_true, dtype=int)
    p = validate_probabilities(oof_prob, len(y))
    metrics = score_predictions(y, p)
    fold_aucs = [
        float(roc_auc_score(y[val_idx], p[val_idx]))
        for _, val_idx in get_folds(y, n_splits=N_SPLITS, seed=SPLIT_SEED)
    ]
    report = {
        "competition": COMPETITION_NAME,
        "primary_metric": BENCHMARK_METRIC,
        "benchmark_score": metrics["roc_auc"],
        "metrics": metrics,
        "fold_roc_auc": fold_aucs,
        "fold_mean_roc_auc": float(np.mean(fold_aucs)),
        "fold_std_roc_auc": float(np.std(fold_aucs)),
    }
    if train_roc_auc is not None:
        report["empirical_train_roc_auc"] = float(train_roc_auc)
        report["generalization_gap"] = float(train_roc_auc - metrics["roc_auc"])
    return report


def evaluate_model_file(
    model_name: str,
    *,
    data_dir: Path | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict:
    """Load outputs/oof_<model_name>.npy and evaluate it against data/train.csv."""
    resolved_dir = data_dir or find_data_dir()
    y = pd.read_csv(resolved_dir / "train.csv", usecols=[TARGET])[TARGET].to_numpy(dtype=int)
    oof_path = Path(output_dir) / f"oof_{model_name}.npy"
    if not oof_path.is_file():
        raise FileNotFoundError(f"Missing OOF prediction file: {oof_path}")
    oof = np.load(oof_path, allow_pickle=False)
    report = evaluate_oof(y, oof)
    report["model"] = model_name
    report["member"] = MODEL_OWNERS.get(model_name, "unknown")
    report["oof_path"] = str(oof_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Single model name to evaluate (e.g. spline_lr, ebm).")
    parser.add_argument("--all", action="store_true", help="Evaluate all available selected models.")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--json", action="store_true", help="Print full JSON report.")
    args = parser.parse_args()

    if not args.model and not args.all:
        parser.error("Specify either --model <name> or --all.")

    names = [args.model] if args.model else [
        m for m in SELECTED_MODELS if (args.output_dir / f"oof_{m}.npy").is_file()
    ]
    reports = [evaluate_model_file(m, data_dir=args.data_dir, output_dir=args.output_dir) for m in names]
    if args.json:
        print(json.dumps(reports[0] if len(reports) == 1 else reports, indent=2, ensure_ascii=False))
        return

    print(f"Benchmark: Kaggle {COMPETITION_NAME} | Primary Metric: ROC-AUC (5-Fold seed={SPLIT_SEED})")
    print(f"{'Model':14s} {'Member':8s} {'ROC-AUC':>11s} {'Fold Std':>10s} {'LogLoss':>10s} {'PR-AUC':>9s} {'Rec@0.5%':>9s}")
    for rep in sorted(reports, key=lambda r: r["benchmark_score"], reverse=True):
        m = rep["metrics"]
        print(
            f"{rep['model']:14s} {rep['member']:8s} {m['roc_auc']:11.8f} "
            f"{rep['fold_std_roc_auc']:10.6f} {m['log_loss']:10.6f} "
            f"{m['pr_auc']:9.5f} {m['recall_at_fpr_0_005']:8.2%}"
        )


if __name__ == "__main__":
    main()
