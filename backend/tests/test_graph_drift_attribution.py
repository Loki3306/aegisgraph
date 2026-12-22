"""Primary research tests for Module 3: Graph-Aware Drift Attribution on real IBM AMLSim."""

from __future__ import annotations

from app.data.ibm_amlsim_loader import has_ibm_amlsim_data, load_ibm_hismall_dataset
from app.data.generator import generate_aegis_dataset
from app.services.detect import train_and_score_detection
from app.services.features import compute_causal_transaction_features
from app.services.monitor import run_drift_monitoring


def test_real_ibm_hismall_drift_attribution():
    if has_ibm_amlsim_data():
        ds = load_ibm_hismall_dataset(seed=42, max_bg_accounts=2500)
    else:
        ds = generate_aegis_dataset(seed=42)

    feat_df = compute_causal_transaction_features(ds.transactions)
    delay_map = {t["id"]: (t["label_delay_days"], t["label_available_at"]) for t in ds.transactions}
    feat_df["label_delay_days"] = [delay_map[i][0] for i in feat_df["id"]]
    feat_df["label_available_at"] = [delay_map[i][1] for i in feat_df["id"]]
    det = train_and_score_detection(feat_df)
    accounts_meta = {a["id"]: a for a in ds.accounts}
    customers_meta = {c["id"]: c for c in ds.customers}

    mon_b = run_drift_monitoring(
        det.scored_df, accounts_meta, customers_meta, ds.entity_links,
        current_window_key="scenario_b", reference_window_key="reference",
    )
    resp = mon_b.response
    assert resp["regime_classification"] == "CONCENTRATED_NETWORK_CHANGE"
    reports = resp["reports"]
    assert len(reports) >= 1
    top = reports[0]
    assert top["accounts_count"] >= 3
    assert top["concentration_lift"] > 1.5
    assert len(top["evidence_bullets"]) >= 2
