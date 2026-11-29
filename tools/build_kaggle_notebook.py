"""Bundle the current project sources into a self-contained Kaggle notebook."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cell(kind, text):
    value = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        value.update(execution_count=None, outputs=[])
    return value


def main():
    paths = [ROOT / "scripts/run_gbdt.py", ROOT / "scripts/predict_gbdt.py", ROOT / "requirements.txt",
             ROOT / "tools/summarize_gbdt.py",
             *sorted((ROOT / "src").rglob("*.py"))]
    bundle = {p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8") for p in paths}
    setup = (
        "import json, os, subprocess, sys\nfrom pathlib import Path\n"
        "WORKDIR = Path('/kaggle/working/gbdt_project')\nWORKDIR.mkdir(parents=True, exist_ok=True)\n"
        f"SOURCES = json.loads({json.dumps(json.dumps(bundle, ensure_ascii=True))})\n"
        "for name, source in SOURCES.items():\n"
        "    path = WORKDIR / name\n    path.parent.mkdir(parents=True, exist_ok=True)\n"
        "    path.write_text(source, encoding='utf-8')\n"
        "os.chdir(WORKDIR)\nprint('Project sources:', WORKDIR)\n"
    )
    configuration = """import pandas as pd

# Edit this path if the competition dataset was attached under a different name.
DATA_DIR = Path('/kaggle/input/playground-series-s6e11')
if not (DATA_DIR / 'train.csv').is_file():
    from src.features import BASE_COLS
    candidates = []
    for path in Path('/kaggle/input').rglob('train.csv'):
        if (path.parent / 'test.csv').is_file():
            columns = set(pd.read_csv(path, nrows=0).columns)
            if columns == set(BASE_COLS) | {'id', 'is_fraud'}:
                candidates.append(path.parent)
    if len(candidates) != 1:
        raise ValueError(f'Set DATA_DIR explicitly; matching datasets: {candidates}')
    DATA_DIR = candidates[0]

FOLDS = 10
SEEDS = [42]  # Alternative: FOLDS=5 and SEEDS=[42, 2024, 2026].
FEATURE_FACTORY = 'src.features:create_v1_features'  # Switch only after Minh supplies v2.
print('Dataset:', DATA_DIR, '| features:', FEATURE_FACTORY)

def run(*arguments):
    subprocess.run([sys.executable, '-u', 'scripts/run_gbdt.py', *map(str, arguments)], check=True)
"""
    cells = [
        cell("markdown", "# Credit-card fraud: six GBDTs\n\nEnable a Kaggle GPU and attach train/test data. Training reads only train.csv. Original data is not merged. Test is read only by the final inference cell. Outputs are continuous fraud probabilities, not class labels.\n\nThe bundled default is the existing 60-column **v1**. Rebuild this notebook after adding Minh's v2 module. This generated notebook has not itself been executed on Kaggle.\n"),
        cell("code", setup),
        cell("code", "# Enable Internet for dependency installation if compatible packages are not preinstalled.\nsubprocess.run([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'], check=True)\n"),
        cell("code", configuration),
        cell("markdown", "## CatBoost: Fold-1 v1 ablation\n\nNine configurations including the old depth-4 baseline, followed by same-fold XGB/LGB references.\n"),
        cell("code", "run('tune-catboost', '--train-file', DATA_DIR / 'train.csv', '--device', 'cuda')\n"),
        cell("markdown", "## Full cross-validation\n\nResume by rerunning with unchanged data/code/config. A changed feature factory requires a fresh output directory.\n"),
        cell("code", "run('train', '--train-file', DATA_DIR / 'train.csv', '--device', 'cuda', '--folds', FOLDS, '--seeds', *SEEDS, '--feature-factory', FEATURE_FACTORY)\n"),
        cell("markdown", "## Inference only: logit averaging and submission\n\nCheck `outputs/oof_*.npy`, `outputs/test_*.npy`, and `submission/submission.csv` under `/kaggle/working/gbdt_project`.\n"),
        cell("code", "run('predict', '--test-file', DATA_DIR / 'test.csv')\nsubprocess.run([sys.executable, 'tools/summarize_gbdt.py', '--test-file', str(DATA_DIR / 'test.csv'), '--location', 'Kaggle GPU: XGBoost/CatBoost CUDA, LightGBM CPU'], check=True)\nsubmission = pd.read_csv('submission/submission.csv')\nassert list(submission.columns) == ['id', 'is_fraud']\nassert submission.is_fraud.between(0, 1, inclusive='neither').all()\nprint(submission.shape)\ndisplay(submission.head())\n"),
    ]
    notebook = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                             "language_info": {"name": "python"}}}
    path = ROOT / "notebooks/kaggle_gbdt.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Created {path.name}: {len(cells)} cells, {len(bundle)} bundled source files")


if __name__ == "__main__":
    main()
