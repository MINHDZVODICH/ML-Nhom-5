"""Fold-1 CatBoost tuning and the six shallow GBDT base models."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from .cv_predictions import run_cv
from .features import CAT_COLS, V1_CONFIG, add_fold_features, get_folds, load_data

MODELS = ("lgb_l2", "lgb_l3", "lgb_et", "xgb_d2", "xgb_lg", "cat_shallow")
CAT_BASELINE = dict(grow_policy="SymmetricTree", depth=4, max_ctr_complexity=4)
CAT_TRIALS = [
    CAT_BASELINE,
    *(dict(grow_policy="SymmetricTree", depth=depth, max_ctr_complexity=ctr)
      for depth in (2, 3) for ctr in (1, 2)),
    *(dict(grow_policy="Lossguide", max_leaves=leaves, max_ctr_complexity=2)
      for leaves in (3, 4)),
]


def build_model(name, *, seed=42, device="cpu", lgb_device="cpu", jobs=6,
                rounds=5000, patience=100, cat_params=None):
    if name.startswith("lgb_"):
        leaves = {"lgb_l2": 2, "lgb_l3": 3, "lgb_et": 3}[name]
        return lgb.LGBMClassifier(
            n_estimators=rounds, learning_rate=0.04, num_leaves=leaves,
            extra_trees=name == "lgb_et", max_bin=255 if lgb_device == "gpu" else 511, min_child_samples=50,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_alpha=2, reg_lambda=10,
            random_state=seed, n_jobs=jobs, verbosity=-1, device_type=lgb_device,
        )
    if name.startswith("xgb_"):
        tree = {"xgb_d2": dict(max_depth=2),
                "xgb_lg": dict(grow_policy="lossguide", max_leaves=3, max_depth=0)}[name]
        return XGBClassifier(
            **tree, n_estimators=rounds, learning_rate=0.04, max_bin=512,
            min_child_weight=20, subsample=0.8, colsample_bytree=0.7, reg_alpha=2, reg_lambda=10,
            tree_method="hist", enable_categorical=True, device=device, n_jobs=jobs,
            eval_metric="auc", early_stopping_rounds=patience, random_state=seed,
        )
    if name == "cat_shallow" and cat_params is not None:
        return CatBoostClassifier(
            **cat_params, iterations=rounds, learning_rate=0.05,
            l2_leaf_reg=10, border_count=254, cat_features=CAT_COLS,
            eval_metric="Logloss", thread_count=jobs, task_type="GPU" if device == "cuda" else "CPU",
            random_seed=seed, early_stopping_rounds=patience, verbose=False, allow_writing_files=False,
        )
    raise ValueError(f"Missing CatBoost configuration or unsupported model: {name}")


def _cat_frame(frame):
    missing = {col: frame[col].cat.add_categories(["__missing__"]).fillna("__missing__")
               for col in CAT_COLS if frame[col].isna().any()}
    return frame.assign(**missing) if missing else frame


def fit_base(name, model, train, y, val, y_val, patience):
    if name.startswith("lgb_"):
        model.fit(train, y, eval_set=[(val, y_val)], eval_metric="auc",
                  callbacks=[lgb.early_stopping(patience, verbose=False)])
        return model.best_iteration_
    if name.startswith("xgb_"):
        model.fit(train, y, eval_set=[(val, y_val)], verbose=False)
        return model.best_iteration + 1
    model.fit(_cat_frame(train), y, eval_set=(_cat_frame(val), y_val))
    return model.tree_count_


def tune_catboost(X, y, test, *, output_dir, device, jobs, rounds, patience):
    train_idx, val_idx = next(get_folds(y, 5))
    train_y, val_y = y.iloc[train_idx], y.iloc[val_idx]
    train, val, _ = add_fold_features(X.iloc[train_idx], train_y, X.iloc[val_idx], test.iloc[:0], config=V1_CONFIG)
    results = []
    for params in CAT_TRIALS:
        start = perf_counter()
        model = build_model("cat_shallow", device=device, jobs=jobs, rounds=rounds,
                            patience=patience, cat_params=params)
        trees = fit_base("cat_shallow", model, train, train_y, val, val_y, patience)
        auc = roc_auc_score(val_y, model.predict_proba(_cat_frame(val))[:, 1])
        result = dict(params=params, auc=auc, trees=trees, seconds=round(perf_counter() - start, 2))
        results.append(result)
        print(f"{params} | {train.shape[1]} columns | ROC-AUC {auc:.8f} | {trees} trees | {result['seconds']}s", flush=True)

    winner = max(results[1:], key=lambda row: row["auc"])
    report = dict(device=device, columns=train.shape[1], rounds=rounds, patience=patience,
                  trials=results, selected=winner["params"])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "catboost_fold1.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Best shallow CatBoost: {winner['params']} | ROC-AUC {winner['auc']:.8f} | {path}", flush=True)
    return report


def train_gbdt(X, y, test, *, output_dir, names, n_splits, seeds, device, lgb_device,
               jobs, rounds, patience, cat_params=None):
    start = perf_counter()
    print(f"Models {', '.join(names)} | {n_splits} folds | seeds={seeds} | tree device={device}, LightGBM={lgb_device}", flush=True)

    def predict_fold(train_idx, val_idx, seed):
        train_y = y.iloc[train_idx]
        train, val, fold_test = add_fold_features(X.iloc[train_idx], train_y, X.iloc[val_idx], test)
        for name in names:
            begin = perf_counter()
            model = build_model(name, seed=seed, device=device, lgb_device=lgb_device,
                                jobs=jobs, rounds=rounds, patience=patience, cat_params=cat_params)
            trees = fit_base(name, model, train, train_y, val, y.iloc[val_idx], patience)
            val_x, test_x = (_cat_frame(val), _cat_frame(fold_test)) if name == "cat_shallow" else (val, fold_test)
            pred_val = model.predict_proba(val_x)[:, 1]
            pred_test = model.predict_proba(test_x)[:, 1]
            print(f"  {name} fit: {train.shape[1]} columns | {trees} trees | {perf_counter() - begin:.1f}s", flush=True)
            yield name, pred_val, pred_test

    run_cv(y, len(test), names, predict_fold, n_splits=n_splits, seeds=seeds, output_dir=output_dir)
    print(f"Saved {', '.join(names)} to {output_dir} | total {perf_counter() - start:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tune-cat", action="store_true")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--n-splits", type=int, choices=[5, 10], default=5)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 2024, 2026])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--lgb-device", choices=["cpu", "gpu", "cuda"], default="cpu")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=5000)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--cat-config", type=Path)
    args = parser.parse_args()
    X, y, test = load_data(args.data_dir)
    if args.tune_cat:
        tune_catboost(X, y, test, output_dir=args.output_dir, device=args.device,
                      jobs=args.jobs, rounds=args.rounds, patience=args.patience)
        return

    cat_params = None
    if "cat_shallow" in args.models:
        path = args.cat_config or args.output_dir / "catboost_fold1.json"
        if not path.is_file():
            parser.error(f"Run --tune-cat first or supply --cat-config: {path}")
        cat_params = json.loads(path.read_text(encoding="utf-8"))["selected"]
    train_gbdt(X, y, test, output_dir=args.output_dir, names=args.models, n_splits=args.n_splits,
               seeds=list(dict.fromkeys(args.seeds)), device=args.device, lgb_device=args.lgb_device,
               jobs=args.jobs, rounds=args.rounds, patience=args.patience, cat_params=cat_params)


if __name__ == "__main__":
    main()
