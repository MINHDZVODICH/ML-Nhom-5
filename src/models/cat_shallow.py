"""Model 5/6 (Tường): Shallow Lossguide CatBoost (3 leaves, CTR complexity 2)."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score

from ..config import CAT_COLS, DEFAULT_OUTPUT_DIR, N_SPLITS, SPLIT_SEED
from ..cv_runner import run_single_model_cv
from ..features import V1_CONFIG, V2_CONFIG, add_fold_features, get_folds, load_data

MODEL_NAME = "cat_shallow"
MEMBER = "Tường"
ZERO_VAR_COLS = [
    "hours_since_last_txn__hundreds",
    "distance_from_home_km__hundreds",
    "velocity_score__hundreds",
    "velocity_score__round99",
    "merchant_risk_score__round99",
]
DEFAULT_CAT_PARAMS = {"grow_policy": "Lossguide", "max_leaves": 3, "max_ctr_complexity": 2}
CAT_TRIALS = [
    {"grow_policy": "SymmetricTree", "depth": 4, "max_ctr_complexity": 4},
    *(
        {"grow_policy": "SymmetricTree", "depth": depth, "max_ctr_complexity": ctr}
        for depth in (2, 3)
        for ctr in (1, 2)
    ),
    *(
        {"grow_policy": "Lossguide", "max_leaves": leaves, "max_ctr_complexity": 2}
        for leaves in (3, 4)
    ),
]


def _prepare_cat_frame(frame):
    """Replace missing categoricals with an explicit sentinel required by CatBoost."""
    missing = {
        col: frame[col].cat.add_categories(["__missing__"]).fillna("__missing__")
        for col in CAT_COLS
        if frame[col].isna().any()
    }
    if missing:
        frame = frame.assign(**missing)
    return frame.drop(columns=[c for c in ZERO_VAR_COLS if c in frame.columns])


def build_model(
    *,
    seed: int = SPLIT_SEED,
    device: str = "cpu",
    jobs: int = 6,
    rounds: int = 3500,
    patience: int = 100,
    cat_params: dict | None = None,
) -> CatBoostClassifier:
    """Build the shallow CatBoost classifier."""
    params = dict(cat_params or DEFAULT_CAT_PARAMS)
    return CatBoostClassifier(
        **params,
        iterations=rounds,
        learning_rate=0.04,
        l2_leaf_reg=15,
        border_count=254,
        cat_features=list(CAT_COLS),
        eval_metric="Logloss",
        thread_count=jobs,
        task_type="GPU" if device == "cuda" else "CPU",
        random_seed=seed,
        early_stopping_rounds=patience,
        verbose=False,
        allow_writing_files=False,
    )


def tune_fold1(X, y, X_test, *, output_dir: Path, device: str, jobs: int, rounds: int, patience: int) -> dict:
    """Compare shallow CatBoost tree policies on Fold 1 and save catboost_fold1.json."""
    train_idx, val_idx = next(get_folds(y, n_splits=N_SPLITS))
    y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
    X_tr, X_val, _ = add_fold_features(X.iloc[train_idx], y_tr, X.iloc[val_idx], X_test.iloc[:0], config=V1_CONFIG)
    results = []
    for params in CAT_TRIALS:
        start = perf_counter()
        model = build_model(device=device, jobs=jobs, rounds=rounds, patience=patience, cat_params=params)
        model.fit(_prepare_cat_frame(X_tr), y_tr, eval_set=(_prepare_cat_frame(X_val), y_val))
        auc = float(roc_auc_score(y_val, model.predict_proba(_prepare_cat_frame(X_val))[:, 1]))
        results.append(
            {"params": params, "auc": auc, "trees": int(model.tree_count_), "seconds": round(perf_counter() - start, 2)}
        )
    winner = max(results[1:], key=lambda row: row["auc"])
    report = {"device": device, "rounds": rounds, "patience": patience, "trials": results, "selected": winner["params"]}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "catboost_fold1.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def train(
    X,
    y,
    X_test,
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    n_splits: int = N_SPLITS,
    seeds: tuple[int, ...] = (42, 2024, 2026),
    device: str = "cpu",
    jobs: int = 6,
    rounds: int = 3500,
    patience: int = 100,
    cat_params: dict | None = None,
):
    """Train shallow CatBoost across folds/seeds and export oof/test .npy."""
    start = perf_counter()

    def predict_fold(train_idx, val_idx, seed, fold):
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
        X_tr, X_val, X_te = add_fold_features(
            X.iloc[train_idx], y_tr, X.iloc[val_idx], X_test, config=V2_CONFIG
        )
        model = build_model(
            seed=seed, device=device, jobs=jobs, rounds=rounds, patience=patience, cat_params=cat_params
        )
        model.fit(_prepare_cat_frame(X_tr), y_tr, eval_set=(_prepare_cat_frame(X_val), y_val))
        val_prob = model.predict_proba(_prepare_cat_frame(X_val))[:, 1]
        test_prob = model.predict_proba(_prepare_cat_frame(X_te))[:, 1]
        return val_prob, test_prob

    result = run_single_model_cv(
        MODEL_NAME, y, len(X_test), predict_fold, output_dir=output_dir, n_splits=n_splits, seeds=seeds
    )
    print(f"[{MODEL_NAME}] Finished in {perf_counter() - start:.1f}s", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tune", action="store_true", help="Run Fold-1 tree-policy tuning first.")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-splits", type=int, choices=[5, 10], default=N_SPLITS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 2024, 2026])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=3500)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--cat-config", type=Path)
    args = parser.parse_args()

    X, y, X_test = load_data(args.data_dir)
    if args.tune:
        report = tune_fold1(
            X, y, X_test, output_dir=args.output_dir, device=args.device, jobs=args.jobs,
            rounds=args.rounds, patience=args.patience,
        )
        print(f"Selected shallow CatBoost: {report['selected']}", flush=True)
        return

    cfg_path = args.cat_config or (args.output_dir / "catboost_fold1.json")
    cat_params = json.loads(cfg_path.read_text(encoding="utf-8"))["selected"] if cfg_path.is_file() else None
    train(
        X,
        y,
        X_test,
        output_dir=args.output_dir,
        n_splits=args.n_splits,
        seeds=tuple(dict.fromkeys(args.seeds)),
        device=args.device,
        jobs=args.jobs,
        rounds=args.rounds,
        patience=args.patience,
        cat_params=cat_params,
    )


if __name__ == "__main__":
    main()
