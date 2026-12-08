"""Independent tests for Stage 4 optimize/<model_name>/<version>.json logs.

IMMUTABLE TEST MODULE — Do not modify during model optimization.
"""

import pytest

from src.config import DEFAULT_OPTIMIZE_DIR, SELECTED_MODELS
from src.optimize_log import VERSION_PATTERN, load_optimization_log, validate_record, write_optimization_log


def test_write_and_load_optimization_log_roundtrip(tmp_path):
    path = write_optimization_log(
        "spline_lr",
        "v1",
        member="Minh",
        last_score=0.95006996,
        current_score=0.95021000,
        issue="Default L2 C=1.0 over-penalizes rare digit indicators.",
        description="Tuned regularization strength C and log-scaled skewed floats.",
        optimize_dir=tmp_path,
    )
    loaded = load_optimization_log(path)
    assert loaded["member"] == "Minh"
    assert loaded["last-score"] == 0.95006996
    assert loaded["current-score"] == 0.95021


def test_validate_record_rejects_missing_or_invalid_fields():
    with pytest.raises(ValueError):
        validate_record({"member": "Minh", "current-score": 0.95})
    with pytest.raises(ValueError):
        validate_record(
            {
                "member": "Minh",
                "last-score": 0.9,
                "current-score": 1.5,
                "issue": "bad",
                "description": "out of range",
            }
        )


def test_all_committed_optimize_json_files_obey_schema():
    if not DEFAULT_OPTIMIZE_DIR.exists():
        return
    for json_file in sorted(DEFAULT_OPTIMIZE_DIR.rglob("*.json")):
        model_dir = json_file.parent.name
        assert model_dir in SELECTED_MODELS, f"Unexpected model folder in optimize/: {model_dir}"
        assert VERSION_PATTERN.match(json_file.stem), f"Invalid version filename: {json_file.name}"
        load_optimization_log(json_file)
