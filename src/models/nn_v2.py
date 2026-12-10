"""Model 6/6 (Tùng): PyTorch Wide & Deep Tabular Model with Log-Odds TE and Digit Embeddings."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

from ..config import BOOL_COLS, CAT_COLS, DEFAULT_OUTPUT_DIR, FLOAT_COLS, INT_COLS, N_SPLITS, PROB_EPS, SPLIT_SEED
from ..cv_runner import run_single_model_cv, to_logits
from ..features import V2_CONFIG, add_fold_features, build_digit_keys, load_data

MODEL_NAME = "nn_v2"
MEMBER = "Tùng"
DIGIT_SUFFIXES = ("__cents", "__tens", "__ones", "__lead", "__tenths", "__hundredths")
ZERO_VARIANCE_COLS = frozenset(
    {
        "hours_since_last_txn__hundreds",
        "distance_from_home_km__hundreds",
        "velocity_score__hundreds",
        "velocity_score__round99",
        "merchant_risk_score__round99",
    }
)
# Drop high-collinearity (|r| >= 0.99) raw/count duplicates; keep te_* log-odds & INT_COLS embeddings.
COLLINEAR_DROP_COLS = frozenset(
    {
        "logcount_cvv_retry_count",
        "logcount_prior_disputes",
        "cvv_retry_count",
        "prior_disputes",
    }
)
LOG1P_EXTRA_COLS = ("amount_to_balance_ratio", "txn_intensity", "travel_speed_kmh")


class TabularEncoder:
    """Fit numeric scaling, hinge spline knots, and embedding vocabularies on outer-train."""

    def __init__(self, *, logit_te: bool):
        self.logit_te = logit_te

    @staticmethod
    def _augment_frame(frame: pd.DataFrame) -> pd.DataFrame:
        """Add cyclical time and ratio features for NN without mutating caller frames."""
        extra: dict[str, np.ndarray] = {}
        if {"amount_usd", "account_balance_usd"}.issubset(frame.columns):
            amt = frame["amount_usd"].to_numpy(dtype=np.float32, na_value=np.nan)
            bal = np.maximum(frame["account_balance_usd"].to_numpy(dtype=np.float32, na_value=np.nan), 0.0)
            extra["amount_to_balance_ratio"] = amt / (bal + 1.0)
        if {"txn_count_last_24h", "hours_since_last_txn"}.issubset(frame.columns):
            cnt = frame["txn_count_last_24h"].to_numpy(dtype=np.float32, na_value=np.nan)
            hrs = np.maximum(frame["hours_since_last_txn"].to_numpy(dtype=np.float32, na_value=np.nan), 0.0)
            extra["txn_intensity"] = cnt / (hrs + 0.1)
        if {"distance_from_home_km", "hours_since_last_txn"}.issubset(frame.columns):
            dist = frame["distance_from_home_km"].to_numpy(dtype=np.float32, na_value=np.nan)
            hrs = np.maximum(frame["hours_since_last_txn"].to_numpy(dtype=np.float32, na_value=np.nan), 0.0)
            extra["travel_speed_kmh"] = dist / (hrs + 0.1)
        if {"cvv_retry_count", "prior_disputes"}.issubset(frame.columns):
            cvv = frame["cvv_retry_count"].to_numpy(dtype=np.float32, na_value=0.0)
            disp = frame["prior_disputes"].to_numpy(dtype=np.float32, na_value=0.0)
            extra["cvv_plus_disputes"] = cvv + disp
        if "time_of_day_hour" in frame.columns:
            hr = frame["time_of_day_hour"].to_numpy(dtype=np.float32, na_value=0.0)
            extra["hour_sin"] = np.sin(2.0 * np.pi * hr / 24.0)
            extra["hour_cos"] = np.cos(2.0 * np.pi * hr / 24.0)
        if "day_of_week" in frame.columns:
            dow = frame["day_of_week"].to_numpy(dtype=np.float32, na_value=0.0)
            extra["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
            extra["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
        if all(col in frame.columns for col in BOOL_COLS):
            extra["risk_flag_count"] = frame[list(BOOL_COLS)].sum(axis=1).to_numpy(dtype=np.float32)
        if not extra:
            return frame
        return pd.concat([frame, pd.DataFrame(extra, index=frame.index)], axis=1)

    def _numeric(self, frame: pd.DataFrame) -> np.ndarray:
        values = frame[self.numeric_columns].to_numpy(dtype=np.float32, na_value=np.nan, copy=True)
        if not self.logit_te and self.te_indices:
            values[:, self.te_indices] = logit(np.clip(values[:, self.te_indices], PROB_EPS, 1.0 - PROB_EPS))
        if self.log1p_indices:
            raw = values[:, self.log1p_indices]
            values[:, self.log1p_indices] = np.sign(raw) * np.log1p(np.abs(raw))
        return values

    @staticmethod
    def _categories(frame: pd.DataFrame) -> dict[str, np.ndarray]:
        keys = {col: frame[col].to_numpy() for col in list(CAT_COLS) + list(INT_COLS)}
        keys.update(
            {
                name: values
                for name, values in build_digit_keys(frame).items()
                if name.endswith(DIGIT_SUFFIXES)
            }
        )
        return keys

    def fit(self, frame: pd.DataFrame) -> "TabularEncoder":
        aug = self._augment_frame(frame)
        excluded = set(CAT_COLS) | ZERO_VARIANCE_COLS | COLLINEAR_DROP_COLS
        float_first = [col for col in FLOAT_COLS if col in aug.columns and col not in excluded]
        other_cols = [col for col in aug if col not in excluded and col not in float_first]
        self.numeric_columns = float_first + other_cols
        self.te_indices = [i for i, col in enumerate(self.numeric_columns) if col.startswith(("te_", "orig_te_"))]
        self.spline_indices = [self.numeric_columns.index(col) for col in FLOAT_COLS]
        self.log1p_indices = [
            self.numeric_columns.index(col)
            for col in (*FLOAT_COLS[:4], *LOG1P_EXTRA_COLS)
            if col in self.numeric_columns
        ]
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        imputed = self.imputer.fit_transform(self._numeric(aug))
        self.scaler = StandardScaler().fit(imputed)
        cols = self.spline_indices
        scaled = (imputed[:, cols] - self.scaler.mean_[cols]) / self.scaler.scale_[cols]
        self.knots = np.quantile(scaled, [0.1, 0.25, 0.5, 0.75, 0.9], axis=0).T.astype(np.float32)
        keys = self._categories(aug)
        self.vocab_columns = list(keys)
        self.vocab = [pd.Index(pd.unique(values[pd.notna(values)])) for values in keys.values()]
        self.offsets = np.cumsum([0, *(len(index) for index in self.vocab)])
        self.emb_size = int(self.offsets[-1]) + 1
        return self

    def transform(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        aug = self._augment_frame(frame)
        numeric = self.scaler.transform(self.imputer.transform(self._numeric(aug)))
        np.clip(numeric, -12.0, 12.0, out=numeric)
        hinges = np.maximum(numeric[:, self.spline_indices, None] - self.knots, 0.0).reshape(len(numeric), -1)
        keys = self._categories(aug)
        categorical = np.empty((len(aug), len(self.vocab)), dtype=np.int32)
        for i, (col, index, offset) in enumerate(zip(self.vocab_columns, self.vocab, self.offsets[:-1], strict=True)):
            codes = index.get_indexer(keys[col])
            categorical[:, i] = np.where(codes >= 0, codes + offset + 1, 0)
        return np.concatenate([numeric, hinges], axis=1), categorical


class PeriodicEmbeddings(nn.Module):
    """Lightweight PLR (Periodic Linear-ReLU/SiLU) embeddings for continuous float features."""

    def __init__(self, n_features: int, n_bins: int = 16, d_emb: int = 8, sigma: float = 0.1):
        super().__init__()
        self.freqs = nn.Parameter(torch.randn(n_features, n_bins) * sigma)
        self.proj_w = nn.Parameter(torch.randn(n_features, n_bins * 2, d_emb) * (1.0 / np.sqrt(n_bins * 2)))
        self.proj_b = nn.Parameter(torch.zeros(n_features, d_emb))
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phases = 2.0 * np.pi * x.unsqueeze(-1) * self.freqs.unsqueeze(0)
        periodic = torch.cat((torch.sin(phases), torch.cos(phases)), dim=-1)
        emb = torch.einsum("bfk,fkd->bfd", periodic, self.proj_w) + self.proj_b.unsqueeze(0)
        return self.act(emb).flatten(1)


class ResBlock(nn.Module):
    """Pre-norm residual MLP block with SiLU activation and dropout."""

    def __init__(self, width: int, dropout: float = 0.20):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class WideDeep(nn.Module):
    """Additive linear/embedding wide branch plus PLR-enhanced 2-block residual deep branch."""

    def __init__(
        self,
        n_numeric,
        n_cat,
        vocab_size,
        prior,
        residual_scale,
        width=192,
        embedding_dim=8,
        n_plr: int = 0,
        plr_dim: int = 8,
    ):
        super().__init__()
        self.residual_scale = residual_scale
        self.n_plr = n_plr
        self.wide = nn.Linear(n_numeric, 1)
        self.wide_categories = nn.Embedding(vocab_size, 1, padding_idx=0)
        self.embeddings = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.plr = PeriodicEmbeddings(n_plr, n_bins=16, d_emb=plr_dim) if n_plr > 0 else None
        deep_in = n_numeric + n_cat * embedding_dim + (n_plr * plr_dim if n_plr > 0 else 0)
        self.deep_in_drop = nn.Dropout(0.10)
        self.project = nn.Linear(deep_in, width)
        self.res1 = ResBlock(width, dropout=0.20)
        self.res2 = ResBlock(width, dropout=0.20)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, 1))
        nn.init.zeros_(self.wide.weight)
        nn.init.constant_(self.wide.bias, float(logit(np.clip(prior, PROB_EPS, 1.0 - PROB_EPS))))
        nn.init.zeros_(self.wide_categories.weight)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, numeric, categorical):
        wide = self.wide(numeric).squeeze(-1) + self.wide_categories(categorical).sum(dim=1).squeeze(-1)
        deep_parts = [numeric, self.embeddings(categorical).flatten(start_dim=1)]
        if self.plr is not None:
            deep_parts.append(self.plr(numeric[:, : self.n_plr]))
        hidden = self.project(self.deep_in_drop(torch.cat(deep_parts, dim=1)))
        hidden = self.res2(self.res1(hidden))
        deep = self.head(hidden).squeeze(-1)
        return wide + self.residual_scale * deep


def build_model(
    n_numeric: int,
    n_cat: int,
    vocab_size: int,
    prior: float = 0.0167,
    residual_scale: float = 0.35,
    n_plr: int = 0,
):
    """Construct the WideDeep PyTorch module."""
    return WideDeep(n_numeric, n_cat, vocab_size, prior, residual_scale=residual_scale, n_plr=n_plr)


def _predict_probs(model, inputs, *, device: torch.device, batch_size: int) -> np.ndarray:
    model.eval()
    with torch.inference_mode():
        batches = zip(*(tensor.split(batch_size) for tensor in inputs), strict=True)
        logits = torch.cat([model(*(tensor.to(device) for tensor in batch)) for batch in batches])
        return expit(logits.cpu().numpy().astype(np.float64))


def fit_single_seed(
    train,
    labels,
    val,
    test,
    *,
    vocab_size,
    device,
    seed,
    epochs,
    batch_size,
    residual_scale,
    n_plr: int = 0,
    val_labels: np.ndarray | None = None,
    patience: int = 7,
):
    """Train one initialization seed with best-val-AUC checkpointing and return (val_prob, test_prob)."""
    torch.manual_seed(seed)
    generator = torch.Generator(device=labels.device).manual_seed(seed)
    model = build_model(
        train[0].shape[1],
        train[1].shape[1],
        vocab_size,
        labels.mean().item(),
        residual_scale,
        n_plr=n_plr,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=5e-4, fused=device.type == "cuda")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0001)
    criterion = nn.BCEWithLogitsLoss()
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    best_auc = -1.0
    best_state = None
    stale_epochs = 0

    for _ in range(epochs):
        model.train()
        for batch in torch.randperm(len(labels), generator=generator, device=labels.device).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
                loss = criterion(model(train[0][batch].to(device), train[1][batch].to(device)), labels[batch].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        if val_labels is not None:
            val_prob = _predict_probs(model, val, device=device, batch_size=batch_size * 2)
            auc = float(roc_auc_score(val_labels, val_prob))
            if auc > best_auc + 1e-6:
                best_auc = auc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= patience:
                    break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    return (
        _predict_probs(model, val, device=device, batch_size=batch_size * 2),
        _predict_probs(model, test, device=device, batch_size=batch_size * 2),
    )


def train(
    X,
    y,
    X_test,
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    n_splits: int = N_SPLITS,
    model_seeds: tuple[int, ...] = (42, 2024, 2026, 777, 1337),
    epochs: int = 22,
    batch_size: int = 4096,
    device: torch.device = torch.device("cpu"),
    residual_scale: float = 0.35,
):
    """Train dual-complexity 5-seed Wide & Deep with PLR embeddings and save oof/test .npy."""
    start = perf_counter()
    scale_offsets = (-0.10, 0.0, 0.10, -0.05, 0.15)

    def predict_fold(train_idx, val_idx, _seed, fold):
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
        frames = add_fold_features(X.iloc[train_idx], y_tr, X.iloc[val_idx], X_test, config=V2_CONFIG)
        encoder = TabularEncoder(logit_te=V2_CONFIG.logit_te).fit(frames[0])
        n_plr = sum(1 for col in FLOAT_COLS if col in encoder.numeric_columns)
        dataset_bytes = 4 * sum(map(len, frames)) * (len(encoder.numeric_columns) + encoder.knots.size + len(encoder.vocab))
        data_device = device
        if device.type == "cuda" and torch.cuda.mem_get_info(device)[0] < dataset_bytes + 1024**3:
            data_device = torch.device("cpu")
        train_in, val_in, test_in = [
            tuple(torch.from_numpy(arr).to(data_device) for arr in encoder.transform(frame)) for frame in frames
        ]
        labels = torch.from_numpy(y_tr.to_numpy(dtype=np.float32, copy=True)).to(data_device)
        y_val_arr = y_val.to_numpy(dtype=int)
        val_logit = np.zeros(len(val_idx), dtype=np.float64)
        test_logit = np.zeros(len(X_test), dtype=np.float64)
        for seed_idx, init_seed in enumerate(model_seeds):
            seed_scale = max(0.15, residual_scale + scale_offsets[seed_idx % len(scale_offsets)])
            p_val, p_test = fit_single_seed(
                train_in,
                labels,
                val_in,
                test_in,
                vocab_size=encoder.emb_size,
                device=device,
                seed=init_seed,
                epochs=epochs,
                batch_size=batch_size,
                residual_scale=seed_scale,
                n_plr=n_plr,
                val_labels=y_val_arr,
            )
            val_logit += to_logits(p_val, len(val_idx)) / len(model_seeds)
            test_logit += to_logits(p_test, len(X_test)) / len(model_seeds)
            print(
                f"  [{MODEL_NAME}] fold {fold} init {init_seed} (scale={seed_scale:.2f}): "
                f"ROC-AUC {roc_auc_score(y_val, p_val):.8f}",
                flush=True,
            )
        return expit(val_logit), expit(test_logit)

    result = run_single_model_cv(
        MODEL_NAME, y, len(X_test), predict_fold, output_dir=output_dir, n_splits=n_splits, seeds=(SPLIT_SEED,)
    )
    print(f"[{MODEL_NAME}] Finished in {perf_counter() - start:.1f}s", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-splits", type=int, choices=[5, 10], default=N_SPLITS)
    parser.add_argument("--model-seeds", nargs="+", type=int, default=[42, 2024, 2026, 777, 1337])
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--residual-scale", type=float, default=0.35)
    args = parser.parse_args()

    selected = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    device = torch.device("cpu" if selected == "auto" else selected)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    X, y, X_test = load_data(args.data_dir)
    train(
        X,
        y,
        X_test,
        output_dir=args.output_dir,
        n_splits=args.n_splits,
        model_seeds=tuple(dict.fromkeys(args.model_seeds)),
        epochs=args.epochs,
        batch_size=args.batch_size,
        device=device,
        residual_scale=args.residual_scale,
    )


if __name__ == "__main__":
    main()
