"""Compare nested logit-space stackers, report OOF diagnostics, and export Kaggle CSV."""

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
from sklearn.metrics import auc, average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from .cv_predictions import save_arrays
from .features import PROB_EPS, TARGET, find_data_dir, get_folds

METHODS = ("slsqp", "logistic_l2", "hill_climb")


def load_predictions(output_dir, *, n_train, n_test, names=None):
    output_dir = Path(output_dir)
    if names is None:
        names = sorted({file.stem.removeprefix(prefix) for prefix in ("oof_", "test_")
                        for file in output_dir.glob(f"{prefix}*.npy")})
    if len(names) < 1 or len(set(names)) != len(names):
        raise ValueError("Provide one or more distinct model names")

    def read(split, n_rows):
        columns = []
        for name in names:
            path = output_dir / f"{split}_{name}.npy"
            values = np.load(path, allow_pickle=False)
            if values.shape != (n_rows,) or values.dtype != np.float64 or not ((0 < values) & (values < 1)).all():
                raise ValueError(f"Invalid prediction contract: {path}")
            columns.append(values)
        return np.column_stack(columns)

    return names, read("oof", n_train), read("test", n_test)


def fit_meta(method, X, y, *, seed=42):
    n_models = X.shape[1]
    if method == "logistic_l2":
        model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500).fit(X, y)
        return model.coef_[0], float(model.intercept_[0])
    if method == "slsqp":
        def objective(weights):
            z = X @ weights
            loss = np.mean(np.logaddexp(0, z) - y * z)
            gradient = X.T @ (expit(z) - y) / len(y)
            return loss, gradient

        constraints = {"type": "eq", "fun": lambda w: w.sum() - 1,
                       "jac": lambda w: np.ones_like(w)}
        fit = minimize(objective, np.full(n_models, 1 / n_models), jac=True, method="SLSQP",
                       bounds=[(0, 1)] * n_models, constraints=constraints, options={"ftol": 1e-10})
        if not fit.success:
            raise RuntimeError(f"SLSQP failed: {fit.message}")
        return fit.x / fit.x.sum(), 0.0
    if method == "hill_climb":
        if len(y) > 60_000:
            X, _, y, _ = train_test_split(X, y, train_size=60_000, stratify=y, random_state=seed)
        running = np.zeros(len(y))
        votes = np.zeros(n_models)
        best_score, best_weights = -1, votes.copy()
        for step in range(1, 13):
            scores = [roc_auc_score(y, running + X[:, i]) for i in range(n_models)]
            pick = int(np.argmax(scores))
            running += X[:, pick]
            votes[pick] += 1
            if scores[pick] > best_score:
                best_score, best_weights = scores[pick], votes / step
        return best_weights, 0.0
    raise ValueError(f"Unknown meta learner: {method}")


def predict_meta(X, weights, bias):
    return np.clip(expit(X @ weights + bias), PROB_EPS, 1 - PROB_EPS)


def nested_stack(oof, test, y, *, n_splits=5, inner_splits=3):
    """Select the method within each outer train split, then score its untouched labels."""
    y = np.asarray(y)
    X = logit(np.clip(oof, PROB_EPS, 1 - PROB_EPS))
    test_logit = logit(np.clip(test, PROB_EPS, 1 - PROB_EPS))
    candidates = {name: np.full(len(y), np.nan) for name in METHODS}
    selection = []
    nested_oof = np.full(len(y), np.nan)
    with threadpool_limits(limits=1, user_api="blas"):
        for fold, (train, val) in enumerate(get_folds(y, n_splits), start=1):
            X_train, y_train = X[train], y[train]
            scores = {name: [] for name in METHODS}
            for inner_train, inner_val in get_folds(y_train, inner_splits, seed=123):
                for name in METHODS:
                    weights, bias = fit_meta(name, X_train[inner_train], y_train[inner_train])
                    pred = predict_meta(X_train[inner_val], weights, bias)
                    scores[name].append(roc_auc_score(y_train[inner_val], pred))
            best = max(METHODS, key=lambda name: np.mean(scores[name]))
            for name in METHODS:
                params = fit_meta(name, X_train, y_train)
                candidates[name][val] = predict_meta(X[val], *params)
            nested_oof[val] = candidates[best][val]
            fold_auc = roc_auc_score(y[val], nested_oof[val])
            print(f"Meta fold {fold}/{n_splits} | {best} | ROC-AUC {fold_auc:.8f}", flush=True)
            selection.append(dict(fold=fold, selected=best, auc=fold_auc,
                                  inner_auc={name: float(np.mean(value)) for name, value in scores.items()}))

        candidate_auc = {name: roc_auc_score(y, pred) for name, pred in candidates.items()}
        winner = max(METHODS, key=candidate_auc.get)
        weights, bias = fit_meta(winner, X, y)
        return dict(candidates=candidate_auc, outer_selection=selection, nested_oof=nested_oof, selected=winner,
                    weight=weights, bias=bias, test=predict_meta(test_logit, weights, bias))


def score_probabilities(y, prob):
    fpr, recall, thresholds = roc_curve(y, prob, drop_intermediate=False)
    eligible = np.flatnonzero(fpr <= 0.005)
    operating_point = eligible[np.argmax(recall[eligible])]
    precision, pr_recall, _ = precision_recall_curve(y, prob)
    threshold = thresholds[operating_point]
    return dict(roc_auc=roc_auc_score(y, prob), brier=brier_score_loss(y, prob),
                pr_auc=auc(pr_recall, precision), average_precision=average_precision_score(y, prob),
                recall_at_fpr_0_005=float(recall[operating_point]), fpr_at_threshold=float(fpr[operating_point]),
                threshold_at_fpr_0_005=float(threshold) if np.isfinite(threshold) else None)


def write_reports(path, names, oof, y, result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.mkdir(parents=True, exist_ok=True)
    pred = result["nested_oof"]
    scores = score_probabilities(y, pred)
    report = dict(models=names, candidate_auc=result["candidates"], outer_selection=result["outer_selection"],
                  selected=result["selected"], weights=dict(zip(names, result["weight"].tolist(), strict=True)),
                  intercept=result["bias"], base_scores={name: score_probabilities(y, oof[:, i]) for i, name in enumerate(names)},
                  nested_scores=scores)
    (path / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    save_arrays(path, {"oof_stack_v2.npy": pred, "test_stack_v2.npy": result["test"]})

    corr = pd.DataFrame(oof, columns=names).corr(method="spearman")
    corr.to_csv(path / "model_correlation.csv")
    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    matrix = ax.imshow(corr, cmap="viridis", vmin=max(0.0, float(corr.min().min()) - 0.01) if corr.min().min() >= 0 else -1,
                       vmax=1)
    ax.set(xticks=range(len(names)), yticks=range(len(names)), xticklabels=names, yticklabels=names,
           title="Base model OOF Spearman correlation")
    ax.tick_params(axis="x", rotation=45)
    for row in range(len(names)):
        for col in range(len(names)):
            value = corr.iloc[row, col]
            ax.text(col, row, f"{value:.3f}", ha="center", va="center",
                    color="black" if matrix.norm(value) > 0.60 else "white", fontsize=8)
    fig.colorbar(matrix, ax=ax, shrink=0.78)
    fig.savefig(path / "model_correlation.png", dpi=160)
    plt.close(fig)

    observed, expected = calibration_curve(y, pred, n_bins=15, strategy="quantile")
    precision, recall, _ = precision_recall_curve(y, pred)
    fig, (cal_ax, pr_ax) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    maximum = max(observed.max(), expected.max()) * 1.08
    cal_ax.plot([0, maximum], [0, maximum], color="0.6", linestyle="--", label="Perfect calibration")
    cal_ax.plot(expected, observed, marker="o", label=f"Nested OOF  |  Brier {scores['brier']:.5f}")
    cal_ax.set(xlabel="Mean predicted probability", ylabel="Observed fraud rate", title="Reliability by probability quantile")
    cal_ax.legend()
    pr_ax.plot(recall, precision, label=f"Nested OOF  |  PR-AUC {scores['pr_auc']:.4f}")
    pr_ax.axhline(np.mean(y), color="0.6", linestyle="--", label="Fraud prevalence")
    pr_ax.set(xlabel="Recall", ylabel="Precision", title="Precision–recall", xlim=(0, 1), ylim=(0, 1.02))
    pr_ax.legend()
    fig.savefig(path / "calibration_pr.png", dpi=160)
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y, pred)
    fig, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")
    ax.plot(fpr, tpr)
    ax.axvline(0.005, color="0.6", linestyle="--")
    ax.scatter(scores["fpr_at_threshold"], scores["recall_at_fpr_0_005"], color="black", zorder=3)
    ax.set(xlim=(0, 0.025), ylim=(0, 1), xlabel="False positive rate", ylabel="Recall",
           title=f"Recall at FPR ≤ 0.5%  |  {scores['recall_at_fpr_0_005']:.1%}")
    fig.savefig(path / "operating_point.png", dpi=160)
    plt.close(fig)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--predictions", type=Path, default=Path("outputs"))
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--n-splits", type=int, choices=[5, 10], default=5)
    parser.add_argument("--report-dir", type=Path, default=Path("outputs/stacking"))
    parser.add_argument("--submission", type=Path, default=Path("submission.csv"))
    args = parser.parse_args()
    data_dir = args.data_dir or find_data_dir()
    y = pd.read_csv(data_dir / "train.csv", usecols=[TARGET])[TARGET].to_numpy()
    ids = pd.read_csv(data_dir / "test.csv", usecols=["id"])["id"]
    sample = pd.read_csv(data_dir / "sample_submission.csv")
    if not ids.is_unique or list(sample.columns) != ["id", TARGET] or not sample["id"].equals(ids):
        raise ValueError("Test IDs and sample submission schema or order differ")
    names, oof, test = load_predictions(args.predictions, n_train=len(y), n_test=len(ids), names=args.models)
    result = nested_stack(oof, test, y, n_splits=args.n_splits)
    report = write_reports(args.report_dir, names, oof, y, result)
    args.submission.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.submission.parent) as stage:
        path = Path(stage, args.submission.name)
        sample.assign(**{TARGET: result["test"]}).to_csv(path, index=False)
        path.replace(args.submission)
    print(f"Selected {result['selected']} | candidate OOF {report['candidate_auc']} | nested AUC "
          f"{report['nested_scores']['roc_auc']:.8f} | saved {args.submission} ({len(ids)} rows)", flush=True)


if __name__ == "__main__":
    main()
