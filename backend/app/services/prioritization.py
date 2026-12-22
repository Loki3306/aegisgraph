"""Section 6: Investigation Prioritisation Matrix.

Keeps Transaction Risk Score (DETECT) and Network Behavioural Change Score (MONITOR)
as strictly separate signals, combining them solely as an investigation triage matrix.
"""

from __future__ import annotations

from typing import Literal

from app.config import NETWORK_CHANGE_THRESHOLD, TX_RISK_THRESHOLD

Quadrant = Literal["priority_review", "review", "monitor", "routine"]

QUADRANT_META: dict[Quadrant, dict[str, str]] = {
    "priority_review": {
        "label": "Priority Review",
        "description": "High transaction risk inside a changing network group.",
    },
    "review": {
        "label": "Review",
        "description": "Individual suspicious transaction without elevated network change.",
    },
    "monitor": {
        "label": "Monitor",
        "description": "Network behavioural shift without individually flagged transaction.",
    },
    "routine": {
        "label": "Routine",
        "description": "No strong signal from either detector or network drift attribution.",
    },
}


def classify_quadrant(
    risk_score: float,
    network_change_score: float,
    tx_threshold: float = TX_RISK_THRESHOLD,
    net_threshold: float = NETWORK_CHANGE_THRESHOLD,
) -> Quadrant:
    """Assign transaction + account network context into 2x2 prioritisation matrix."""
    high_tx = risk_score >= tx_threshold
    high_net = network_change_score >= net_threshold
    if high_tx and high_net:
        return "priority_review"
    if high_tx and not high_net:
        return "review"
    if not high_tx and high_net:
        return "monitor"
    return "routine"
