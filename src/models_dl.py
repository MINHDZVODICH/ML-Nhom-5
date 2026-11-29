"""Wide & Deep tabular model with log-odds TE and digit embeddings."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn

from .cv_predictions import probability_logits, run_cv
from .features import (
    CAT_COLS, FLOAT_COLS, INT_COLS, PROB_EPS, V2_CONFIG, _build_digit_keys, add_fold_features, load_data,
)

DIGIT_SUFFIXES = ("__cents", "__tens", "__ones", "__lead", "__tenths", "__hundredths")


class TabularEncoder:
    """Fit scaling, spline knots, and embedding vocabularies on outer-train."""

    def __init__(self, *, logit_te):
        self.logit_te = logit_te

    def _numeric(self, frame):
        values = frame[self.numeric_columns].to_numpy(dtype=np.float32, na_value=np.nan, copy=True)
        if not self.logit_te:
            values[:, self.te_indices] = logit(np.clip(values[:, self.te_indices], PROB_EPS, 1 - PROB_EPS))
        raw = values[:, self.spline_indices[:4]]
        values[:, self.spline_indices[:4]] = np.sign(raw) * np.log1p(np.abs(raw))
        return values

    @staticmethod
    def _categories(frame):
        keys = {col: frame[col].to_numpy() for col in CAT_COLS + INT_COLS}
        keys.update({name: values for name, values in _build_digit_keys(frame).items()
                     if name.endswith(DIGIT_SUFFIXES)})
        return keys

    def fit(self, frame):
        self.numeric_columns = [col for col in frame if col not in CAT_COLS]
        self.te_indices = [i for i, col in enumerate(self.numeric_columns) if col.startswith(("te_", "orig_te_"))]
        self.spline_indices = [self.numeric_columns.index(col) for col in FLOAT_COLS]
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        imputed = self.imputer.fit_transform(self._numeric(frame))
        self.scaler = StandardScaler().fit(imputed)
        cols = self.spline_indices
        scaled = (imputed[:, cols] - self.scaler.mean_[cols]) / self.scaler.scale_[cols]
        self.knots = np.quantile(scaled, [0.1, 0.25, 0.5, 0.75, 0.9], axis=0).T.astype(np.float32)
        keys = self._categories(frame)
        self.vocab_columns = list(keys)
        self.vocab = [pd.Index(pd.unique(values[pd.notna(values)])) for values in keys.values()]
        self.offsets = np.cumsum([0, *(len(index) for index in self.vocab)])
        self.emb_size = int(self.offsets[-1]) + 1
        return self

    def transform(self, frame):
        numeric = self.scaler.transform(self.imputer.transform(self._numeric(frame)))
        np.clip(numeric, -12, 12, out=numeric)
        hinges = np.maximum(numeric[:, self.spline_indices, None] - self.knots, 0).reshape(len(numeric), -1)
        keys = self._categories(frame)
        categorical = np.empty((len(frame), len(self.vocab)), dtype=np.int32)
        for i, (col, index, offset) in enumerate(zip(self.vocab_columns, self.vocab, self.offsets[:-1], strict=True)):
            codes = index.get_indexer(keys[col])
            categorical[:, i] = np.where(codes >= 0, codes + offset + 1, 0)
        return np.concatenate([numeric, hinges], axis=1), categorical


class WideDeep(nn.Module):
    def __init__(self, n_numeric, n_cat, vocab_size, prior, residual_scale, width=128, embedding_dim=6):
        super().__init__()
        self.residual_scale = residual_scale
        self.wide = nn.Linear(n_numeric, 1)
        self.wide_categories = nn.Embedding(vocab_size, 1, padding_idx=0)
        self.embeddings = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.project = nn.Linear(n_numeric + n_cat * embedding_dim, width)
        self.residual = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                      nn.SiLU(), nn.Dropout(0.20), nn.Linear(width, width))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, 1))
        nn.init.zeros_(self.wide.weight)
        nn.init.constant_(self.wide.bias, float(logit(np.clip(prior, PROB_EPS, 1 - PROB_EPS))))
        nn.init.zeros_(self.wide_categories.weight)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, numeric, categorical):
        wide = self.wide(numeric).squeeze(-1) + self.wide_categories(categorical).sum(dim=1).squeeze(-1)
        hidden = self.project(torch.cat((numeric, self.embeddings(categorical).flatten(start_dim=1)), dim=1))
        deep = self.head(hidden + self.residual(hidden)).squeeze(-1)
        return wide + self.residual_scale * torch.tanh(deep)


def fit_nn(train, labels, val, test, *, vocab_size, device, seed, epochs, batch_size, residual_scale):
    torch.manual_seed(seed)
    generator = torch.Generator(device=labels.device).manual_seed(seed)
    model = WideDeep(train[0].shape[1], train[1].shape[1], vocab_size, labels.mean().item(),
                     residual_scale=residual_scale).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.002, fused=device.type == "cuda")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.00015)
    criterion = nn.BCEWithLogitsLoss()
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model.train()
    for _ in range(epochs):
        for batch in torch.randperm(len(labels), generator=generator, device=labels.device).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
                loss = criterion(model(train[0][batch].to(device), train[1][batch].to(device)), labels[batch].to(device))
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.inference_mode():
        def predict(inputs):
            batches = zip(*(tensor.split(batch_size) for tensor in inputs), strict=True)
            logits = torch.cat([model(*(tensor.to(device) for tensor in batch)) for batch in batches])
            logits = logits.cpu().numpy().astype(np.float64)
            return expit(logits)

        return predict(val), predict(test)


def train_dl(X, y, test, *, output_dir, n_splits, model_seeds, epochs, batch_size, device, residual_scale):
    start = perf_counter()
    print(f"PyTorch {torch.__version__} | {device} | {n_splits} folds, split seed=42 | "
          f"model seeds={model_seeds} | {epochs} epochs, batch={batch_size}, residual scale={residual_scale}", flush=True)

    def predict_fold(train_idx, val_idx, _):
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
        frames = add_fold_features(X.iloc[train_idx], y_tr, X.iloc[val_idx], test)
        encoder = TabularEncoder(logit_te=V2_CONFIG.logit_te).fit(frames[0])
        dataset_bytes = 4 * sum(map(len, frames)) * (len(encoder.numeric_columns) + encoder.knots.size + len(encoder.vocab))
        data_device = device
        if device.type == "cuda" and torch.cuda.mem_get_info(device)[0] < dataset_bytes + 1024**3:
            data_device = torch.device("cpu")
        train_inputs, val_inputs, test_inputs = [tuple(torch.from_numpy(x).to(data_device) for x in encoder.transform(frame))
                                                for frame in frames]
        numeric, categorical = train_inputs
        print(f"  {frames[0].shape[1]} v2 columns | {numeric.shape[1]} numeric inputs | "
              f"{categorical.shape[1]} embedding keys | tensors on {data_device}", flush=True)
        del frames
        labels = torch.from_numpy(y_tr.to_numpy(dtype=np.float32)).to(data_device)
        val_logit = np.zeros(len(val_idx), dtype=np.float64)
        test_logit = np.zeros(len(test), dtype=np.float64)
        for seed in model_seeds:
            begin = perf_counter()
            p_val, p_test = fit_nn(train_inputs, labels, val_inputs, test_inputs,
                                   vocab_size=encoder.emb_size, device=device, seed=seed,
                                   epochs=epochs, batch_size=batch_size, residual_scale=residual_scale)
            val_logit += probability_logits(p_val, len(val_idx)) / len(model_seeds)
            test_logit += probability_logits(p_test, len(test)) / len(model_seeds)
            print(f"  nn seed {seed}: ROC-AUC {roc_auc_score(y_val, p_val):.8f} | "
                  f"{perf_counter() - begin:.1f}s", flush=True)
        yield "nn_v2", expit(val_logit), expit(test_logit)

    run_cv(y, len(test), ["nn_v2"], predict_fold, n_splits=n_splits, seeds=[42], output_dir=output_dir)
    print(f"Saved nn_v2 to {output_dir} | total {perf_counter() - start:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--n-splits", type=int, choices=[5, 10], default=5)
    parser.add_argument("--model-seeds", nargs="+", type=int, default=[42, 2024, 2026])
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--residual-scale", type=float, default=0.15)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or not 0 <= args.residual_scale <= 1:
        parser.error("epochs and batch size must be positive, residual scale must be in [0, 1]")
    selected = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    device = torch.device("cpu" if selected == "auto" else selected)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("The installed PyTorch build cannot access CUDA")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    X, y, test = load_data(args.data_dir)
    train_dl(X, y, test, output_dir=args.output_dir, n_splits=args.n_splits,
             model_seeds=list(dict.fromkeys(args.model_seeds)), epochs=args.epochs,
             batch_size=args.batch_size, device=device, residual_scale=args.residual_scale)


if __name__ == "__main__":
    main()
