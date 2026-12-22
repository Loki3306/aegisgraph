"""Central configuration for AegisGraph backend."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_CACHE_DIR = BASE_DIR / "data_cache"
DATA_CACHE_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_SQLITE_URL = f"sqlite:///{(DATA_CACHE_DIR / 'aegisgraph.db').as_posix()}"
DATABASE_URL = os.getenv("DATABASE_URL", DEFAULT_SQLITE_URL)

RANDOM_SEED = int(os.getenv("AEGIS_RANDOM_SEED", "42"))
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "AEGIS_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173",
    ).split(",")
    if origin.strip()
]

# Timeline start & window definitions (60-day chronological stream)
SIM_START_DATE = datetime(2026, 9, 1, 0, 0, 0, tzinfo=timezone.utc)

WINDOWS: dict[str, dict] = {
    "reference": {
        "key": "reference",
        "label": "Reference Baseline (Days 1-30)",
        "start_day": 0,
        "end_day": 29,
        "description": "Historical normal customer activity with prior typologies for chronological training.",
    },
    "scenario_a": {
        "key": "scenario_a",
        "label": "Scenario A: Widespread Seasonal Change (Days 31-45)",
        "short_label": "Scenario A (Seasonal)",
        "start_day": 30,
        "end_day": 44,
        "description": (
            "Broad legitimate festive spending surge across unrelated accounts "
            "(mean amount rises ~INR 2,400 -> ~INR 3,700) plus a connected legitimate supplier cohort."
        ),
    },
    "scenario_b": {
        "key": "scenario_b",
        "label": "Scenario B: Coordinated Network Change (Days 46-60)",
        "short_label": "Scenario B (Network)",
        "start_day": 45,
        "end_day": 59,
        "description": (
            "Bank-wide averages stay close to normal while coordinated connected account groups "
            "exhibit elevated new-beneficiary transfers and rapid onward layering."
        ),
    },
}

# Chronological ML split (strictly no future leakage)
TRAIN_END_DAY = 21  # Days 1-22
VAL_END_DAY = 29    # Days 23-30
TEST_START_DAY = 30 # Days 31-60

# Separate signal thresholds for 2x2 Investigation Prioritisation Matrix
# Conceptual prioritisation policy — calibrated via validation split, not criminal probability.
TX_RISK_THRESHOLD = 0.50
NETWORK_CHANGE_THRESHOLD = 1.50

# Graph-Aware Drift Attribution feature weights (documented, interpretable, validated in Exp 2)
DRIFT_FEATURE_WEIGHTS: dict[str, float] = {
    "tx_frequency": 0.18,
    "mean_amount": 0.08,
    "unique_beneficiaries": 0.14,
    "new_beneficiary_ratio": 0.24,
    "inflow_outflow_shift": 0.08,
    "rapid_onward_ratio": 0.20,
    "counterparty_concentration": 0.08,
}

# Minimum reference stats floor to prevent near-zero variance explosions in z-score Δ_{i,j}
DRIFT_FEATURE_FLOORS: dict[str, float] = {
    "tx_frequency": 0.18,
    "mean_amount": 900.0,
    "unique_beneficiaries": 1.2,
    "new_beneficiary_ratio": 0.12,
    "inflow_outflow_shift": 0.45,
    "rapid_onward_ratio": 0.08,
    "counterparty_concentration": 0.18,
}

EPSILON = 1e-6
MIN_ELEVATED_CHANGE_SCORE = 1.50
MIN_COHERENCE_COSINE = 0.35
MIN_GROUP_SIZE = 3
BROAD_CHANGE_DIFFUSION_FRACTION = 0.22
