"""Model Ensemble (Lecture 07): Nested-CV logit-space meta-stacker and submission export."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from .config import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SUBMISSION_PATH,
    ID_COL,
    N_SPLITS,
    OPERATING_FPR_LIMIT,
    PROB_EPS,
    SELECTED_MODELS,
    SPLIT_SEED,
    TARGET,
)
from .cv_runner import save_arrays
from .evaluate import score_predictions, validate_probabilities
from .features import find_data_dir, get_folds

METHODS = ("slsqp", "logistic_l2", "hill_climb")


def load_predictions(
    output_dir: str | Path,
    *,
    n_train: int,
    n_test: int,
    names: list[str] | tuple[str, ...] | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Load and validate matching oof_<name>.npy and test_<name>.npy arrays."""
    root = Path(output_dir)
    if names is None:
        discovered = sorted(
            {
                file.stem.removeprefix(prefix)
                for prefix in ("oof_", "test_")
                for file in root.glob(f"{prefix}*.npy")
            }
        )
        model_names = [m for m in SELECTED_MODELS if m in discovered] or discovered
    else:
        model_names = list(names)

    if len(model_names) < 1 or len(set(model_names)) != len(model_names):
        raise ValueError("Provide one or more distinct model names.")

    def read_split(split: str, n_rows: int) -> np.ndarray:
        cols = []
        for name in model_names:
            path = root / f"{split}_{name}.npy"
            values = np.load(path, allow_pickle=False)
            if values.dtype != np.float64:
                raise ValueError(f"Expected float64 array in {path}, got {values.dtype}.")
            cols.append(validate_probabilities(values, n_rows))
        return np.column_stack(cols)

    return model_names, read_split("oof", n_train), read_split("test", n_test)


def fit_meta(method: str, X: np.ndarray, y: np.ndarray, *, seed: int = SPLIT_SEED):
    """Fit a Level-2 meta-learner on the OOF logit matrix."""
    n_models = X.shape[1]
    if method == "logistic_l2":
        min_class_count = int(np.bincount(np.asarray(y, dtype=int)).min()) if len(y) else 0
        best_c = 1.0
        if len(y) >= 100 and min_class_count >= 5:
            X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
            best_auc = -1.0
            for c_val in (0.01, 0.05, 0.1, 0.5, 1.0, 5.0):
                cand = LogisticRegression(C=c_val, solver="lbfgs", max_iter=500).fit(X_tr, y_tr)
                auc = roc_auc_score(y_va, cand.predict_proba(X_va)[:, 1])
                if auc > best_auc:
                    best_auc = auc
                    best_c = c_val
        model = LogisticRegression(C=best_c, solver="lbfgs", max_iter=500).fit(X, y)
        return model.coef_[0], float(model.intercept_[0])
    if method == "slsqp":
        def objective(weights):
            z = X @ weights
            loss = np.mean(np.logaddexp(0.0, z) - y * z)
            grad = X.T @ (expit(z) - y) / len(y)
            return loss, grad

        constraints = {"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones_like(w)}
        fit = minimize(
            objective,
            np.full(n_models, 1.0 / n_models),
            jac=True,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * n_models,
            constraints=constraints,
            options={"ftol": 1e-10, "maxiter": 200},
        )
        w = np.clip(fit.x, 0.0, 1.0)
        if not fit.success and not (np.all(np.isfinite(w)) and w.sum() > 0.0):
            raise RuntimeError(f"SLSQP failed: {fit.message}")
        return w / w.sum(), 0.0
    if method == "hill_climb":
        if len(y) > 150_000:
            X, _, y, _ = train_test_split(X, y, train_size=150_000, stratify=y, random_state=seed)
        running = np.zeros(len(y))
        votes = np.zeros(n_models)
        best_score, best_weights = -1.0, votes.copy()
        for step in range(1, 41):
            scores = [roc_auc_score(y, running + X[:, i]) for i in range(n_models)]
            pick = int(np.argmax(scores))
            running += X[:, pick]
            votes[pick] += 1.0
            if scores[pick] > best_score + 1e-7:
                best_score, best_weights = scores[pick], votes / step
            elif step >= 12 and scores[pick] <= best_score:
                break
        return best_weights, 0.0
    raise ValueError(f"Unknown meta learner: {method}")


def predict_meta(X: np.ndarray, weights: np.ndarray, bias: float) -> np.ndarray:
    """Convert meta-learner logits back to clipped probabilities."""
    return np.clip(expit(X @ weights + bias), PROB_EPS, 1.0 - PROB_EPS)


def nested_stack(
    oof: np.ndarray,
    test: np.ndarray,
    y: np.ndarray,
    *,
    n_splits: int = N_SPLITS,
    inner_splits: int = 3,
) -> dict:
    """Compare meta-learners via nested CV on logit OOF predictions and refit the winner."""
    y_arr = np.asarray(y, dtype=int)
    X_oof = logit(np.clip(oof, PROB_EPS, 1.0 - PROB_EPS))
    X_test = logit(np.clip(test, PROB_EPS, 1.0 - PROB_EPS))
    candidates = {name: np.full(len(y_arr), np.nan) for name in METHODS}
    selection = []
    nested_oof = np.full(len(y_arr), np.nan)

    with threadpool_limits(limits=1, user_api="blas"):
        for fold, (train_idx, val_idx) in enumerate(get_folds(y_arr, n_splits=n_splits), start=1):
            X_tr, y_tr = X_oof[train_idx], y_arr[train_idx]
            inner_scores = {name: [] for name in METHODS}
            for in_tr, in_val in get_folds(y_tr, n_splits=inner_splits, seed=123):
                for name in METHODS:
                    w, b = fit_meta(name, X_tr[in_tr], y_tr[in_tr])
                    pred = predict_meta(X_tr[in_val], w, b)
                    inner_scores[name].append(roc_auc_score(y_tr[in_val], pred))
            best = max(METHODS, key=lambda name: float(np.mean(inner_scores[name])))
            for name in METHODS:
                params = fit_meta(name, X_tr, y_tr)
                candidates[name][val_idx] = predict_meta(X_oof[val_idx], *params)
            nested_oof[val_idx] = candidates[best][val_idx]
            fold_auc = float(roc_auc_score(y_arr[val_idx], nested_oof[val_idx]))
            print(f"Meta fold {fold}/{n_splits} | {best} | ROC-AUC {fold_auc:.8f}", flush=True)
            selection.append(
                {
                    "fold": fold,
                    "selected": best,
                    "auc": fold_auc,
                    "inner_auc": {k: float(np.mean(v)) for k, v in inner_scores.items()},
                }
            )

        candidate_auc = {name: float(roc_auc_score(y_arr, pred)) for name, pred in candidates.items()}
        winner = max(METHODS, key=candidate_auc.get)
        weights, bias = fit_meta(winner, X_oof, y_arr)
        return {
            "candidates": candidate_auc,
            "outer_selection": selection,
            "nested_oof": nested_oof,
            "selected": winner,
            "weight": weights,
            "bias": bias,
            "test": predict_meta(X_test, weights, bias),
        }


def write_reports(path: Path, names: list[str], oof: np.ndarray, y: np.ndarray, result: dict) -> dict:
    """Save stacking metrics.json, correlation matrix, and diagnostic plots."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.mkdir(parents=True, exist_ok=True)
    pred = result["nested_oof"]
    scores = score_predictions(y, pred)
    report = {
        "models": names,
        "candidate_auc": result["candidates"],
        "outer_selection": result["outer_selection"],
        "selected": result["selected"],
        "weights": dict(zip(names, result["weight"].tolist(), strict=True)),
        "intercept": result["bias"],
        "base_scores": {name: score_predictions(y, oof[:, i]) for i, name in enumerate(names)},
        "nested_scores": scores,
    }
    (path / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    save_arrays(path, {"oof_stack_v2.npy": pred, "test_stack_v2.npy": result["test"]})

    corr = pd.DataFrame(oof, columns=names).corr(method="spearman")
    corr.to_csv(path / "model_correlation.csv")
    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    vmin = max(0.0, float(corr.min().min()) - 0.01) if corr.min().min() >= 0 else -1.0
    matrix = ax.imshow(corr, cmap="viridis", vmin=vmin, vmax=1.0)
    ax.set(
        xticks=range(len(names)),
        yticks=range(len(names)),
        xticklabels=names,
        yticklabels=names,
        title="Base model OOF Spearman correlation",
    )
    ax.tick_params(axis="x", rotation=45)
    for row in range(len(names)):
        for col in range(len(names)):
            val = corr.iloc[row, col]
            ax.text(
                col,
                row,
                f"{val:.3f}",
                ha="center",
                va="center",
                color="black" if matrix.norm(val) > 0.60 else "white",
                fontsize=8,
            )
    fig.colorbar(matrix, ax=ax, shrink=0.78)
    fig.savefig(path / "model_correlation.png", dpi=160)
    plt.close(fig)

    observed, expected = calibration_curve(y, pred, n_bins=15, strategy="quantile")
    precision, recall, _ = precision_recall_curve(y, pred)
    fig, (cal_ax, pr_ax) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    maximum = max(observed.max(), expected.max()) * 1.08
    cal_ax.plot([0, maximum], [0, maximum], color="0.6", linestyle="--", label="Perfect calibration")
    cal_ax.plot(expected, observed, marker="o", label=f"Nested OOF  |  Brier {scores['brier']:.5f}")
    cal_ax.set(xlabel="Mean predicted probability", ylabel="Observed fraud rate", title="Reliability by quantile")
    cal_ax.legend()
    pr_ax.plot(recall, precision, label=f"Nested OOF  |  PR-AUC {scores['pr_auc']:.4f}")
    pr_ax.axhline(np.mean(y), color="0.6", linestyle="--", label="Fraud prevalence")
    pr_ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall", xlim=(0, 1), ylim=(0, 1.02))
    pr_ax.legend()
    fig.savefig(path / "calibration_pr.png", dpi=160)
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y, pred)
    fig, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")
    ax.plot(fpr, tpr)
    ax.axvline(OPERATING_FPR_LIMIT, color="0.6", linestyle="--")
    ax.scatter(scores["fpr_at_threshold"], scores["recall_at_fpr_0_005"], color="black", zorder=3)
    ax.set(
        xlim=(0, 0.025),
        ylim=(0, 1),
        xlabel="False positive rate",
        ylabel="Recall",
        title=f"Recall at FPR <= 0.5%  |  {scores['recall_at_fpr_0_005']:.1%}",
    )
    fig.savefig(path / "operating_point.png", dpi=160)
    plt.close(fig)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--n-splits", type=int, choices=[5, 10], default=N_SPLITS)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_OUTPUT_DIR / "stacking")
    parser.add_argument("--submission", type=Path, default=DEFAULT_SUBMISSION_PATH)
    args = parser.parse_args()

    data_dir = args.data_dir or find_data_dir()
    y = pd.read_csv(data_dir / "train.csv", usecols=[TARGET])[TARGET].to_numpy()
    ids = pd.read_csv(data_dir / "test.csv", usecols=[ID_COL])[ID_COL]
    sample = pd.read_csv(data_dir / "sample_submission.csv")
    if not ids.is_unique or list(sample.columns) != [ID_COL, TARGET] or not sample[ID_COL].equals(ids):
        raise ValueError("Test IDs and sample_submission.csv schema or order do not match.")

    names, oof, test = load_predictions(args.predictions, n_train=len(y), n_test=len(ids), names=args.models)
    result = nested_stack(oof, test, y, n_splits=args.n_splits)
    report = write_reports(args.report_dir, names, oof, y, result)

    args.submission.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.submission.parent) as stage:
        temp_path = Path(stage, args.submission.name)
        sample.assign(**{TARGET: result["test"]}).to_csv(temp_path, index=False)
        temp_path.replace(args.submission)

    print(
        f"Selected {result['selected']} | candidate OOF {report['candidate_auc']} | "
        f"nested AUC {report['nested_scores']['roc_auc']:.8f} | saved {args.submission} ({len(ids)} rows)",
        flush=True,
    )


if __name__ == "__main__":
    main()
