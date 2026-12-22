"""Primary research tests for Module 3: Graph-Aware Drift Attribution."""

from __future__ import annotations

from app.data.generator import generate_aegis_dataset
from app.services.detect import train_and_score_detection
from app.services.features import compute_causal_transaction_features
from app.services.monitor import run_drift_monitoring


def _prepare():
    ds = generate_aegis_dataset(seed=42)
    feat_df = compute_causal_transaction_features(ds.transactions)
    delay_map = {t["id"]: (t["label_delay_days"], t["label_available_at"]) for t in ds.transactions}
    feat_df["label_delay_days"] = [delay_map[i][0] for i in feat_df["id"]]
    feat_df["label_available_at"] = [delay_map[i][1] for i in feat_df["id"]]
    det = train_and_score_detection(feat_df)
    accounts_meta = {a["id"]: a for a in ds.accounts}
    customers_meta = {c["id"]: c for c in ds.customers}
    return ds, det.scored_df, accounts_meta, customers_meta


def test_scenario_a_classified_as_broad_behavioural_change():
    ds, scored_df, accounts_meta, customers_meta = _prepare()
    mon_a = run_drift_monitoring(
        scored_df, accounts_meta, customers_meta, ds.entity_links,
        current_window_key="scenario_a", reference_window_key="reference",
    )
    resp = mon_a.response
    amt = next(m for m in resp["global_metrics"] if m["feature"] == "amount")
    assert amt["psi"] >= 0.15
    assert amt["current_mean"] > amt["reference_mean"] * 1.30
    assert resp["regime_classification"] == "BROAD_BEHAVIOURAL_CHANGE"

    escalated = [r for r in resp["reports"] if r["classification"] == "CONCENTRATED_NETWORK_CHANGE"]
    assert len(escalated) == 0, f"Unexpected false escalation in Scenario A: {escalated}"


def test_scenario_b_recovers_report_024_and_grp_025():
    ds, scored_df, accounts_meta, customers_meta = _prepare()
    mon_b = run_drift_monitoring(
        scored_df, accounts_meta, customers_meta, ds.entity_links,
        current_window_key="scenario_b", reference_window_key="reference",
    )
    resp = mon_b.response
    assert resp["regime_classification"] == "CONCENTRATED_NETWORK_CHANGE"
    reports = resp["reports"]
    assert len(reports) >= 2

    rep024 = next((r for r in reports if r["report_id"] == "RPT-024"), None)
    assert rep024 is not None, f"Missing RPT-024 in {[r['report_id'] for r in reports]}"
    assert rep024["rank"] == 1
    assert rep024["status"] == "Investigation suggested"

    gt_024 = set(ds.ground_truth_groups["GRP-024"]["accounts"])
    recovered = set(rep024["account_ids"]) & gt_024
    assert len(recovered) >= 7, f"Expected near-complete GRP-024 recovery, got {recovered}"
    assert rep024["new_beneficiaries_count"] >= 5
    assert rep024["relevant_transactions_count"] >= 20
    assert 2 <= rep024["subgroups_count"] <= 3
    assert rep024["concentration_lift"] >= 4.0
    assert len(rep024["evidence_bullets"]) >= 3

    rep025 = next((r for r in reports if r["report_id"] == "RPT-025"), None)
    assert rep025 is not None
