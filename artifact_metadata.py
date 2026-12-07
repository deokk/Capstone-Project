"""Write and validate metadata so artifacts from different runs cannot mix."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from experiment_config import (
    AREA_SIZE,
    EPSILON,
    INPUT_DIM,
    K,
    MIN_DISTANCE,
    NOISE_POWER,
    NUM_ACTIONS,
    OUTPUT_DIM,
    PATHLOSS_EXPONENT,
    POWER_CANDIDATES,
    RANDOM_SEED,
    TEST_SAMPLE_COUNT,
    TRAIN_SAMPLE_COUNT,
)


SCHEMA_VERSION = 1


def current_config():
    """Return the complete configuration that defines compatible artifacts."""
    return {
        "k": K,
        "area_size": AREA_SIZE,
        "pathloss_exponent": PATHLOSS_EXPONENT,
        "min_distance": MIN_DISTANCE,
        "train_sample_count": TRAIN_SAMPLE_COUNT,
        "test_sample_count": TEST_SAMPLE_COUNT,
        "power_candidates": POWER_CANDIDATES.tolist(),
        "noise_power": NOISE_POWER,
        "epsilon": EPSILON,
        "random_seed": RANDOM_SEED,
        "input_dim": INPUT_DIM,
        "output_dim": OUTPUT_DIM,
        "num_actions": NUM_ACTIONS,
        "channel_gain_definition": "H[k,m] is power gain from router m to device k; do not square H",
    }


def config_signature(config=None):
    """Create a stable short identifier for one complete experiment setup."""
    if config is None:
        config = current_config()
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def write_metadata(path, stage, extra=None):
    """Write a sidecar JSON file for a generated artifact stage."""
    config = current_config()
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "stage": stage,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_signature": config_signature(config),
        "config": config,
    }
    if extra:
        metadata["details"] = extra

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def require_compatible_metadata(path, expected_stage=None):
    """Fail early when a prerequisite was produced with another configuration."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing metadata: {path}. Regenerate the prerequisite artifact first."
        )

    metadata = json.loads(path.read_text(encoding="utf-8"))
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported metadata schema in {path}.")
    if expected_stage is not None and metadata.get("stage") != expected_stage:
        raise ValueError(
            f"Expected stage '{expected_stage}' in {path}, got '{metadata.get('stage')}'."
        )

    expected_signature = config_signature()
    actual_signature = metadata.get("config_signature")
    if actual_signature != expected_signature:
        raise ValueError(
            f"Configuration mismatch in {path}: expected {expected_signature}, "
            f"got {actual_signature}. Regenerate artifacts in run order."
        )
    return metadata

