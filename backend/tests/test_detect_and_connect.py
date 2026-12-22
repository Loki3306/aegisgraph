"""Tests for Module 1 (DETECT + TreeSHAP) and Module 2 (CONNECT temporal graph)."""

from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.data.generator import generate_aegis_dataset, seed_database
from app.database import Base
from app.services.connect import build_temporal_subgraph
from app.services.detect import train_and_score_detection
from app.services.features import compute_causal_transaction_features
from app.services.pipeline import build_runtime_state


def test_chronological_detection_and_treeshap():
    ds = generate_aegis_dataset(seed=42)
    feat_df = compute_causal_transaction_features(ds.transactions)
    out = train_and_score_detection(feat_df)

    res = out.metrics_summary["test_results"]
    val = out.metrics_summary["validation_results"]
    assert val["xgb_behavioral"]["pr_auc"] >= 0.90
    assert res["xgb_behavioral"]["pr_auc"] >= res["xgb_tx_only"]["pr_auc"] * 2.5
    assert res["aegis_hybrid"]["precision"] > res["rule_baseline"]["precision"]
    assert res["aegis_hybrid"]["f1"] > res["rule_baseline"]["f1"]
    assert len(out.shap_by_tx) > 0

    sample_shap = next(iter(out.shap_by_tx.values()))
    assert all("feature" in s and "shap_impact" in s and "direction" in s for s in sample_shap)


def test_connect_subgraph_separates_direct_and_inferred_links():
    eng = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=eng)
    TestSession = sessionmaker(bind=eng, autoflush=False, autocommit=False)
    db = TestSession()
    try:
        state = build_runtime_state(db, seed=42, persist=True)
        # Query GRP-024 report subgraph
        sub = build_temporal_subgraph(
            db,
            report_id="RPT-024",
            hops=2,
            window_key="scenario_b",
            account_change_scores=state.monitor_by_window["scenario_b"].account_change_scores,
        )
        assert sub["query_type"] == "report"
        assert sub["stats"]["direct_observed_edges"] > 0
        assert sub["stats"]["inferred_association_edges"] > 0
        assert len(sub["timeline"]) >= 20
        # Verify chronological ordering of timeline events
        ts_list = [e["timestamp"] for e in sub["timeline"]]
        assert ts_list == sorted(ts_list)
        # Verify every inferred edge carries an uncertainty note
        for e in sub["edges"]:
            if e["evidence_type"] == "inferred_association":
                assert e["uncertainty_note"]
    finally:
        db.close()
