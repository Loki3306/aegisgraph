"""Central configuration for AegisGraph backend."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_CACHE_DIR = BASE_DIR / "data_cache"
DATA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
MODELS_STORE_DIR = BASE_DIR / "models_store"
MODELS_STORE_DIR.mkdir(parents=True, exist_ok=True)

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
SIM_START_DATE = datetime(2022, 9, 1, 0, 0, 0, tzinfo=timezone.utc)

WINDOWS: dict[str, dict] = {
    "reference": {
        "key": "reference",
        "label": "Reference Baseline (Sep 1-5, 2022)",
        "start_day": 0,
        "end_day": 4,
        "description": "Historical IBM AMLSim HI-Small baseline and early laundering patterns for chronological training.",
    },
    "scenario_a": {
        "key": "scenario_a",
        "label": "Scenario A: Seasonal Counterfactual (Sep 6-10)",
        "short_label": "Scenario A (Seasonal)",
        "start_day": 5,
        "end_day": 9,
        "description": (
            "Counterfactual stress test over real IBM HI-Small background accounts (2.25x seasonal spending "
            "across 65% of normal transactions, emerging laundering patterns excluded)."
        ),
    },
    "scenario_b": {
        "key": "scenario_b",
        "label": "Scenario B: Real IBM HI-Small Current Window (Sep 6-10)",
        "short_label": "Scenario B (IBM HI-Small)",
        "start_day": 5,
        "end_day": 9,
        "description": (
            "Unmodified official IBM AMLSim HI-Small transactions (Sep 6-10, 2022) containing 184+ "
            "emerging multi-account laundering patterns across real bank entities."
        ),
    },
}

# Chronological ML split on 10-day IBM HI-Small timeline (zero future leakage)
TRAIN_END_DAY = 3   # Days 1-4 (Sep 1-4)
VAL_END_DAY = 4     # Day 5 (Sep 5)
TEST_START_DAY = 5  # Days 6-10 (Sep 6-10)

# Separate signal thresholds for 2x2 Investigation Prioritisation Matrix
TX_RISK_THRESHOLD = 0.50
NETWORK_CHANGE_THRESHOLD = 1.35

# Graph-Aware Drift Attribution feature weights
DRIFT_FEATURE_WEIGHTS: dict[str, float] = {
    "tx_frequency": 0.20,
    "mean_amount": 0.08,
    "unique_beneficiaries": 0.16,
    "new_beneficiary_ratio": 0.24,
    "inflow_outflow_shift": 0.08,
    "rapid_onward_ratio": 0.16,
    "counterparty_concentration": 0.08,
}

# Minimum reference stats floor to prevent near-zero variance explosions in z-score Δ_{i,j}
DRIFT_FEATURE_FLOORS: dict[str, float] = {
    "tx_frequency": 0.20,
    "mean_amount": 2000.0,
    "unique_beneficiaries": 1.2,
    "new_beneficiary_ratio": 0.15,
    "inflow_outflow_shift": 0.50,
    "rapid_onward_ratio": 0.10,
    "counterparty_concentration": 0.20,
}

EPSILON = 1e-6
MIN_ELEVATED_CHANGE_SCORE = 1.35
MIN_COHERENCE_COSINE = 0.35
MIN_GROUP_SIZE = 3
BROAD_CHANGE_DIFFUSION_FRACTION = 0.22
