"""Stage 4: Optimization version logger for optimize/<model_name>/<version>.json.

SHARED MODULE — Enforces a consistent JSON schema across all team members.
"""

import json
from pathlib import Path
import re

from .config import DEFAULT_OPTIMIZE_DIR

REQUIRED_KEYS = ("member", "last-score", "current-score", "issue", "description")
VERSION_PATTERN = re.compile(r"^v[1-9]\d*$")


def validate_record(record: dict) -> dict:
    """Validate an optimization log entry before writing or during testing."""
    missing = [key for key in REQUIRED_KEYS if key not in record]
    if missing:
        raise ValueError(f"Optimization record missing required keys: {missing}")

    if not isinstance(record["member"], str) or not record["member"].strip():
        raise ValueError("'member' must be a non-empty string.")
    if record["last-score"] is not None:
        if not isinstance(record["last-score"], (int, float)) or not 0.0 <= float(record["last-score"]) <= 1.0:
            raise ValueError("'last-score' must be null or a float in [0, 1].")
    if not isinstance(record["current-score"], (int, float)) or not 0.0 <= float(record["current-score"]) <= 1.0:
        raise ValueError("'current-score' must be a float in [0, 1].")
    for text_key in ("issue", "description"):
        if not isinstance(record[text_key], str) or not record[text_key].strip():
            raise ValueError(f"'{text_key}' must be a non-empty string.")
    return record


def write_optimization_log(
    model_name: str,
    version: str,
    *,
    member: str,
    last_score: float | None,
    current_score: float,
    issue: str,
    description: str,
    optimize_dir: Path = DEFAULT_OPTIMIZE_DIR,
) -> Path:
    """Validate and save optimize/<model_name>/<version>.json."""
    if not VERSION_PATTERN.match(version):
        raise ValueError(f"Invalid version '{version}'. Expected pattern like 'v1', 'v2'.")
    record = validate_record(
        {
            "member": member,
            "last-score": round(float(last_score), 8) if last_score is not None else None,
            "current-score": round(float(current_score), 8),
            "issue": issue,
            "description": description,
        }
    )
    path = Path(optimize_dir) / model_name / f"{version}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def load_optimization_log(path: str | Path) -> dict:
    """Read and validate an existing optimize/<model>/<version>.json file."""
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_record(record)
