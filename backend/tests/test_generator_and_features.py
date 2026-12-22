"""Tests for AMLSim-compatible data generator and zero-leakage causal features."""

from __future__ import annotations

import numpy as np

from app.data.generator import generate_aegis_dataset
from app.services.features import compute_account_window_features, compute_causal_transaction_features


def test_dataset_scenarios_and_ground_truth():
    ds = generate_aegis_dataset(seed=42)
    txs = ds.transactions
    assert len(txs) > 10000

    ref_amts = [t["amount"] for t in txs if t["window_tag"] == "reference"]
    a_amts = [t["amount"] for t in txs if t["window_tag"] == "scenario_a"]
    b_amts = [t["amount"] for t in txs if t["window_tag"] == "scenario_b"]

    ref_mean = float(np.mean(ref_amts))
    a_mean = float(np.mean(a_amts))
    b_mean = float(np.mean(b_amts))

    # Reference baseline ~2,400, Scenario A surges substantially (~3,500+), Scenario B stays modest
    assert 1800 <= ref_mean <= 3200, f"Unexpected ref mean: {ref_mean}"
    assert a_mean >= ref_mean * 1.32, f"Scenario A should surge broadly: ref={ref_mean}, a={a_mean}"
    assert abs(b_mean - ref_mean) / ref_mean <= 0.18, f"Scenario B global mean should stay close to baseline: ref={ref_mean}, b={b_mean}"

    # Verify GRP-024 structure
    g24 = ds.ground_truth_groups["GRP-024"]
    assert len(g24["accounts"]) == 8
    assert len(g24["subgroups"]) == 2
    assert len(g24["new_beneficiaries"]) == 6
    assert len(g24["transaction_ids"]) == 24

    # Verify synthetic supplement flagging & inferred links
    assert any(l["evidence_type"] == "inferred_association" and l["uncertainty_note"] for l in ds.entity_links)
    assert any(l["evidence_type"] == "direct_observed" for l in ds.entity_links)


def test_causal_features_zero_future_leakage():
    ds = generate_aegis_dataset(seed=42)
    full_df = compute_causal_transaction_features(ds.transactions)

    # Truncate dataset strictly to Days 1-30 and verify feature values for Days 1-30 match identically
    ref_txs = [t for t in ds.transactions if t["day_index"] < 30]
    ref_df = compute_causal_transaction_features(ref_txs)

    full_ref = full_df[full_df["day_index"] < 30].sort_values("id").reset_index(drop=True)
    ref_sorted = ref_df.sort_values("id").reset_index(drop=True)

    assert len(full_ref) == len(ref_sorted)
    cols = [
        "sender_tx_count_7d",
        "receiver_tx_count_7d",
        "sender_hist_mean_amount",
        "is_new_beneficiary",
        "is_rapid_onward_transfer",
        "sender_counterparty_hhi_30d",
    ]
    for c in cols:
        np.testing.assert_allclose(full_ref[c].to_numpy(), ref_sorted[c].to_numpy(), atol=1e-6)


def test_account_window_features_detects_grp024_activity():
    ds = generate_aegis_dataset(seed=42)
    feat_df = compute_causal_transaction_features(ds.transactions)
    w_b = compute_account_window_features(
        feat_df, 45, 59, prior_tx_df=feat_df[feat_df["day_index"] < 45]
    ).set_index("account_id")

    g24_rows = w_b.loc[ds.ground_truth_groups["GRP-024"]["accounts"]]
    assert g24_rows["new_beneficiary_ratio"].mean() > 0.45
    assert g24_rows["rapid_onward_ratio"].mean() > 0.30
