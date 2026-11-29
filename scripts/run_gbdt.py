"""Tune/train ONLY on train.csv; predict on test.csv in a separate command."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostError
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.features import BASE_COLS, validate_feature_columns
from src.models_gbdt import (
    MODEL_NAMES, PROB_EPS, ModelSettings, best_iteration, build_model,
    catboost_candidates, fit_model, predict_probability,
)

DEFAULT_FACTORY = "src.features:create_v1_features"


def log(message: str) -> None:
    print(message, flush=True)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2 ** 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def write_array(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, values, allow_pickle=False)
    temporary.replace(path)


def save_object(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(value, temporary, compress=3)
    temporary.replace(path)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def get_factory(spec: str):
    module_name, separator, function_name = spec.partition(":")
    if not separator:
        raise ValueError("Feature factory must be module:function, e.g. src.features:create_v1_features")
    factory = getattr(importlib.import_module(module_name), function_name)
    if not callable(factory):
        raise TypeError("Feature factory must be callable")
    return factory


def code_fingerprint(factory) -> dict[str, str]:
    paths = [Path(__file__), ROOT / "src/models_gbdt.py", ROOT / "src/features.py", Path(inspect.getfile(factory))]
    return {str(p.resolve().relative_to(ROOT)) if p.resolve().is_relative_to(ROOT) else str(p): digest(p)
            for p in paths}


def versions() -> dict[str, str]:
    return {name: importlib.metadata.version(name) for name in
            ("numpy", "pandas", "scikit-learn", "scipy", "joblib", "catboost", "lightgbm", "xgboost")}


def read_training(path: Path):
    # Intentionally no test path or original-dataset path in this function/API.
    frame = pd.read_csv(path)
    if not {"id", "is_fraud"}.issubset(frame.columns):
        raise ValueError("train.csv must have id and is_fraud; the original dataset is not implicitly merged")
    if frame["id"].isna().any() or not frame["id"].is_unique:
        raise ValueError("Training IDs must be present and unique")
    y = pd.to_numeric(frame["is_fraud"], errors="raise")
    if y.isna().any() or set(y.unique()) != {0, 1}:
        raise ValueError("is_fraud must contain both binary classes 0 and 1, without missing values")
    X = frame.drop(columns=["id", "is_fraud"])
    validate_feature_columns(X)
    return X.loc[:, BASE_COLS], y.astype(np.int8), frame["id"].to_numpy()


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        available = subprocess.run(["nvidia-smi"], capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        available = False
    return "cuda" if available else "cpu"


def settings_from_args(args) -> ModelSettings:
    if args.iterations < 1 or args.early_stopping < 1 or args.threads < 1:
        raise ValueError("iterations, early-stopping and threads must be positive")
    if not 0 < args.learning_rate <= 1:
        raise ValueError("learning-rate must be in (0, 1]")
    return ModelSettings(
        iterations=args.iterations, learning_rate=args.learning_rate,
        early_stopping=args.early_stopping, device=resolve_device(args.device),
        lgb_device=args.lgb_device, threads=args.threads, lgb_et_leaves=args.lgb_et_leaves,
    )


def ensure_manifest(path: Path, config: dict) -> dict:
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if path.exists():
        manifest = load_json(path)
        if manifest["signature"] != signature:
            raise ValueError(f"Existing run differs from data/code/config. Use a new output directory: {path.parent}")
        return manifest
    manifest = {"signature": signature, "config": config, "state": "running"}
    write_json(path, manifest)
    return manifest


def training_config(args, X, y, factory, settings) -> dict:
    return {
        "train_file": str(args.train_file.resolve()), "train_sha256": digest(args.train_file),
        "training_source": "train.csv only; original data and test data excluded",
        "rows": len(X), "positive_rows": int(y.sum()), "positive_rate": float(y.mean()),
        "feature_factory": args.feature_factory, "inner_seed": 123,
        "settings": vars(settings), "source_sha256": code_fingerprint(factory),
        "package_versions": versions(),
    }


def scores(y, probabilities) -> dict:
    return {"roc_auc": float(roc_auc_score(y, probabilities)),
            "average_precision": float(average_precision_score(y, probabilities))}


def tune_catboost(args) -> None:
    settings = settings_from_args(args)
    factory = get_factory(args.feature_factory)
    X, y, _ = read_training(args.train_file)
    config = training_config(args, X, y, factory, settings)
    config.update(folds=args.folds, seed=args.seed, candidates=catboost_candidates())
    out = args.output_dir / "tuning"
    ensure_manifest(out / "manifest.json", config)
    split = StratifiedKFold(args.folds, shuffle=True, random_state=args.seed)
    tr_idx, val_idx = next(split.split(X, y))
    encoder = factory(seed=123)
    X_tr = encoder.fit_transform(X.iloc[tr_idx], y.iloc[tr_idx])
    X_val = encoder.transform(X.iloc[val_idx])
    if args.feature_factory == DEFAULT_FACTORY and X_tr.shape[1] != 60:
        raise AssertionError("CatBoost v1 search requires exactly 60 features")
    log(f"Fold 1: {len(tr_idx):,} train / {len(val_idx):,} validation; {X_tr.shape[1]} features; {settings}")
    result_file = out / "catboost_search.json"
    results = load_json(result_file) if result_file.exists() else []
    completed = {r["name"] for r in results if r["status"] == "ok"}
    for candidate in catboost_candidates():
        if candidate["name"] in completed:
            log(f"Resume: {candidate['name']}")
            continue
        start = time.perf_counter()
        log(f"CatBoost search: {candidate['name']}")
        row = dict(candidate)
        try:
            model = build_model("cat_shallow", settings, args.seed, candidate["params"])
            fit_model("cat_shallow", model, X_tr, y.iloc[tr_idx], X_val, y.iloc[val_idx], settings)
            p = predict_probability("cat_shallow", model, X_val)
            row.update(status="ok", **scores(y.iloc[val_idx], p),
                       best_iteration=best_iteration("cat_shallow", model))
            del model
        except CatBoostError as exc:
            row.update(status="failed", error=str(exc))
        row["seconds"] = round(time.perf_counter() - start, 3)
        results = [r for r in results if r["name"] != row["name"]] + [row]
        write_json(result_file, results)
        pd.DataFrame(results).to_csv(out / "catboost_search.csv", index=False)
        log(json.dumps(row, ensure_ascii=False))
        gc.collect()
    successful = [r for r in results if r["status"] == "ok" and r["eligible"]]
    if not successful:
        raise RuntimeError("All shallow CatBoost candidates failed; inspect tuning/catboost_search.json")
    best = max(successful, key=lambda r: (r["roc_auc"], -r["seconds"]))
    selection = {**best, "train_sha256": config["train_sha256"],
                 "feature_factory": args.feature_factory, "selection": "Fold 1 only; exploratory score",
                 "folds": args.folds, "seed": args.seed}
    write_json(out / "catboost_best.json", selection)
    if not args.skip_reference:
        references = {}
        for name in ("xgb_d2", "lgb_l3"):
            start = time.perf_counter()
            model = build_model(name, settings, args.seed)
            fit_model(name, model, X_tr, y.iloc[tr_idx], X_val, y.iloc[val_idx], settings)
            references[name] = {**scores(y.iloc[val_idx], predict_probability(name, model, X_val)),
                                "best_iteration": best_iteration(name, model),
                                "seconds": round(time.perf_counter() - start, 3)}
            del model
            gc.collect()
        write_json(out / "fold1_references.json", references)
        log(f"Same-fold references: {references}")
    log(f"Best shallow CatBoost: {best['name']} AUC={best['roc_auc']:.6f}; saved {out / 'catboost_best.json'}")


def load_cat_params(args, train_hash: str) -> dict:
    path = args.cat_params or args.output_dir / "tuning/catboost_best.json"
    if not path.exists():
        raise FileNotFoundError(f"Run tune-catboost first or provide --cat-params: {path}")
    selection = load_json(path)
    if selection.get("train_sha256") != train_hash:
        raise ValueError("CatBoost selection was produced from a different train.csv")
    return selection["params"]


def train(args) -> None:
    settings = settings_from_args(args)
    factory = get_factory(args.feature_factory)
    X, y, ids = read_training(args.train_file)
    if len(set(args.models)) != len(args.models) or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Models and seeds must not contain duplicates")
    if args.folds < 2 or min(y.value_counts()) < args.folds:
        raise ValueError("Invalid fold count or too few minority samples")
    config = training_config(args, X, y, factory, settings)
    cat_params = load_cat_params(args, config["train_sha256"]) if "cat_shallow" in args.models else {}
    config.update(folds=args.folds, seeds=args.seeds, models=args.models, cat_params=cat_params)
    manifest_path = args.output_dir / "training_manifest.json"
    manifest = ensure_manifest(manifest_path, config)
    write_array(args.output_dir / "train_ids.npy", ids)
    sums = {name: np.zeros(len(X), dtype=np.float64) for name in args.models}
    counts = {name: np.zeros(len(X), dtype=np.int16) for name in args.models}
    rows, artifacts = [], []
    for seed in args.seeds:
        split = StratifiedKFold(args.folds, shuffle=True, random_state=seed)
        for fold, (tr_idx, val_idx) in enumerate(split.split(X, y), 1):
            folder = args.output_dir / "folds" / f"seed_{seed}" / f"fold_{fold:02d}"
            folder.mkdir(parents=True, exist_ok=True)
            available = {name: all((folder / f"{name}.{suffix}").exists()
                                  for suffix in ("joblib", "npz", "json")) for name in args.models}
            if not all(available.values()):
                log(f"Preparing seed={seed}, fold={fold}/{args.folds}; train.csv only")
                encoder = factory(seed=123)
                X_tr = encoder.fit_transform(X.iloc[tr_idx], y.iloc[tr_idx])
                X_val = encoder.transform(X.iloc[val_idx])
                save_object(folder / "features.joblib", encoder)
                write_json(folder / "features.json", {"columns": list(X_tr.columns), "count": X_tr.shape[1],
                                                       "factory": args.feature_factory})
            elif not (folder / "features.joblib").exists():
                raise FileNotFoundError(f"Missing feature checkpoint: {folder}")
            for name in args.models:
                if not available[name]:
                    log(f"Training {name}, seed={seed}, fold={fold}/{args.folds}")
                    start = time.perf_counter()
                    model = build_model(name, settings, seed, cat_params)
                    fit_model(name, model, X_tr, y.iloc[tr_idx], X_val, y.iloc[val_idx], settings)
                    probabilities = predict_probability(name, model, X_val)
                    row = {"model": name, "seed": seed, "fold": fold,
                           **scores(y.iloc[val_idx], probabilities),
                           "best_iteration": best_iteration(name, model),
                           "seconds": round(time.perf_counter() - start, 3)}
                    save_object(folder / f"{name}.joblib", model)
                    np.savez_compressed(folder / f"{name}.npz", indices=val_idx, probabilities=probabilities)
                    write_json(folder / f"{name}.json", row)
                    del model
                    gc.collect()
                    log(json.dumps(row))
                row = load_json(folder / f"{name}.json")
                with np.load(folder / f"{name}.npz", allow_pickle=False) as saved:
                    if not np.array_equal(saved["indices"], val_idx):
                        raise ValueError("Checkpoint indices do not match the current folds")
                    probabilities = saved["probabilities"]
                sums[name][val_idx] += probabilities
                counts[name][val_idx] += 1
                rows.append(row)
                artifacts.append({"model": name, "seed": seed, "fold": fold,
                                  "folder": str(folder.relative_to(args.output_dir).as_posix())})
                pd.DataFrame(rows).to_csv(args.output_dir / "fold_metrics.csv", index=False)
            if not all(available.values()):
                del X_tr, X_val, encoder
                gc.collect()
    summary = {}
    for name in args.models:
        if not np.all(counts[name] == len(args.seeds)):
            raise AssertionError(f"Incomplete OOF coverage for {name}")
        oof = sums[name] / counts[name]
        write_array(args.output_dir / f"oof_{name}.npy", oof)
        model_rows = [r for r in rows if r["model"] == name]
        summary[name] = {**scores(y, oof),
                         "fold_auc_mean": float(np.mean([r["roc_auc"] for r in model_rows])),
                         "fold_auc_std": float(np.std([r["roc_auc"] for r in model_rows], ddof=1)),
                         "oof_coverage_per_row": len(args.seeds)}
    manifest.update(state="complete", artifacts=artifacts, oof_metrics=summary)
    write_json(manifest_path, manifest)
    write_json(args.output_dir / "oof_metrics.json", summary)
    log(f"Training complete. OOF probabilities saved; test.csv has not been read.\n{json.dumps(summary, indent=2)}")


def predict(args) -> None:
    manifest = load_json(args.output_dir / "training_manifest.json")
    if manifest["state"] != "complete":
        raise RuntimeError("Finish training all folds before generating test predictions")
    names = manifest["config"]["models"]
    frame = pd.read_csv(args.test_file)
    if "id" not in frame or "is_fraud" in frame:
        raise ValueError("test.csv must have id and must not contain a target column")
    if not len(frame) or frame["id"].isna().any() or not frame["id"].is_unique:
        raise ValueError("Test IDs must be nonempty, present and unique")
    X = frame.drop(columns="id")
    validate_feature_columns(X)
    X = X.loc[:, BASE_COLS]
    logit_sums = {name: np.zeros(len(X), dtype=np.float64) for name in names}
    counts = {name: 0 for name in names}
    folders = list(dict.fromkeys(a["folder"] for a in manifest["artifacts"]))
    for folder_name in folders:
        folder = args.output_dir / folder_name
        encoder = joblib.load(folder / "features.joblib")
        X_test = encoder.transform(X)
        for name in names:
            model = joblib.load(folder / f"{name}.joblib")
            p = predict_probability(name, model, X_test)
            logit_sums[name] += logit(np.clip(p, PROB_EPS, 1 - PROB_EPS))
            counts[name] += 1
            del model
        del X_test, encoder
        gc.collect()
        log(f"Predicted {folder_name}; {len(X):,} test rows; no fitting")
    expected = manifest["config"]["folds"] * len(manifest["config"]["seeds"])
    for name in names:
        if counts[name] != expected:
            raise AssertionError(f"Wrong number of fold predictions for {name}")
        write_array(args.output_dir / f"test_{name}.npy", expit(logit_sums[name] / counts[name]))
    weights = np.ones(len(names)) if args.weights is None else np.asarray(args.weights, dtype=float)
    if len(weights) != len(names) or not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError(f"Provide {len(names)} finite nonnegative weights, in order {names}")
    weights = weights / weights.sum()
    # Equal weights by default: no tuning on test, no labels or hard class cutoff.
    ensemble_logit = sum(w * logit_sums[n] / counts[n] for n, w in zip(names, weights))
    probabilities = expit(ensemble_logit)
    if not np.isfinite(probabilities).all() or not np.all((probabilities > 0) & (probabilities < 1)):
        raise AssertionError("Submission must contain finite probabilities strictly between 0 and 1")
    submission = pd.DataFrame({"id": frame["id"], "is_fraud": probabilities})
    args.submission_dir.mkdir(parents=True, exist_ok=True)
    path = args.submission_dir / "submission.csv"
    temporary = path.with_suffix(".csv.tmp")
    submission.to_csv(temporary, index=False, float_format="%.10f")
    temporary.replace(path)
    write_array(args.output_dir / "test_ids.npy", frame["id"].to_numpy())
    report = {
        "training_signature": manifest["signature"], "test_sha256": digest(args.test_file),
        "rows": len(submission), "columns": list(submission.columns),
        "fold_aggregation": "expit(mean(logit(clip(fold_probability)))) across all folds and seeds",
        "ensemble_weights": {n: float(w) for n, w in zip(names, weights)},
        "minimum_probability": float(probabilities.min()), "maximum_probability": float(probabilities.max()),
        "mean_probability": float(probabilities.mean()), "test_used_for_fitting": False,
        "original_dataset_used_for_fitting": False,
    }
    write_json(args.submission_dir / "submission_metadata.json", report)
    log(f"Saved {path}: {len(submission):,} rows, columns id,is_fraud, continuous probabilities")


def add_training_options(parser):
    parser.add_argument("--train-file", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--feature-factory", default=DEFAULT_FACTORY,
                        help="v2 integration: module:function returning fit_transform(X,y)/transform(X)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--lgb-device", choices=("cpu", "gpu", "cuda"), default="cpu")
    parser.add_argument("--iterations", type=int, default=8000)
    parser.add_argument("--learning-rate", type=float, default=0.025)
    parser.add_argument("--early-stopping", type=int, default=150)
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--lgb-et-leaves", type=int, choices=(3, 4), default=4)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    tune = commands.add_parser("tune-catboost", help="Fold-1 v1 CatBoost ablation; train.csv only")
    add_training_options(tune)
    tune.add_argument("--folds", type=int, default=5)
    tune.add_argument("--seed", type=int, default=42)
    tune.add_argument("--skip-reference", action="store_true")
    tune.set_defaults(handler=tune_catboost)
    training = commands.add_parser("train", help="Train all folds and save OOF/model checkpoints; no test access")
    add_training_options(training)
    training.add_argument("--folds", type=int, default=10)
    training.add_argument("--seeds", type=int, nargs="+", default=[42])
    training.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    training.add_argument("--cat-params", type=Path)
    training.set_defaults(handler=train)
    inference = commands.add_parser("predict", help="Load trained checkpoints and produce test probabilities only")
    inference.add_argument("--test-file", type=Path, default=Path("data/test.csv"))
    inference.add_argument("--output-dir", type=Path, default=Path("outputs"))
    inference.add_argument("--submission-dir", type=Path, default=Path("submission"))
    inference.add_argument("--weights", type=float, nargs="+", help="Optional fixed weights in manifest model order")
    inference.set_defaults(handler=predict)
    args = parser.parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
