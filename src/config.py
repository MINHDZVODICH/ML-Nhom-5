"""Shared immutable constants and model registry for Kaggle S6E11."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_OPTIMIZE_DIR = PROJECT_ROOT / "optimize"
DEFAULT_SUBMISSION_PATH = PROJECT_ROOT / "submission.csv"

COMPETITION_NAME = "playground-series-s6e11"
BENCHMARK_METRIC = "roc_auc"
TARGET = "is_fraud"
ID_COL = "id"
ORIGINAL_FILENAME = "credit_card_fraud_2026.csv"

N_SPLITS = 5
SPLIT_SEED = 42
INNER_TE_SPLITS = 5
INNER_TE_SEED = 123
PROB_EPS = 1e-6
HIGH_CARDINALITY = 256
OPERATING_FPR_LIMIT = 0.005

BOOL_COLS = (
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
)
CAT_COLS = (
    "merchant_category",
    "card_type",
    "auth_method",
    "channel",
    "device_type",
)
FLOAT_COLS_2D = (
    "amount_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
    "account_balance_usd",
)
FLOAT_COLS_1D = (
    "velocity_score",
    "merchant_risk_score",
)
FLOAT_COLS = FLOAT_COLS_2D + FLOAT_COLS_1D
INT_COLS = (
    "customer_age",
    "card_age_months",
    "time_of_day_hour",
    "day_of_week",
    "txn_count_last_24h",
    "cvv_retry_count",
    "prior_disputes",
)

MODEL_OWNERS = {
    "ebm": "Minh",
    "spline_lr": "Minh",
    "lgb_et": "Tường",
    "xgb_d2": "Tường",
    "cat_shallow": "Tường",
    "nn_v2": "Tùng",
}
SELECTED_MODELS = tuple(MODEL_OWNERS)
