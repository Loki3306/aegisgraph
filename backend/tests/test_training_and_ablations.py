"""Tests for causal graph-topology features, persisted trained models, and ablation toggles."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from app.config import MODELS_STORE_DIR
from app.data.generator import generate_aegis_dataset
from app.main import app
from app.services.detect import load_or_train_detection
from app.services.features import GROUP_GRAPH_TOPOLOGY, compute_causal_transaction_features
from app.services.monitor import DriftAttributionConfig, prepare_drift_window_cache, run_attribution_from_cache


def test_graph_topology_features_zero_future_leakage():
    ds = generate_aegis_dataset(seed=42)
    full_df = compute_causal_transaction_features(ds.transactions)
    ref_txs = [t for t in ds.transactions if t["day_index"] < 30]
    ref_df = compute_causal_transaction_features(ref_txs)

    full_ref = full_df[full_df["day_index"] < 30].sort_values("id").reset_index(drop=True)
    ref_sorted = ref_df.sort_values("id").reset_index(drop=True)

    for c in GROUP_GRAPH_TOPOLOGY:
        assert c in full_ref.columns
        np.testing.assert_allclose(full_ref[c].to_numpy(), ref_sorted[c].to_numpy(), atol=1e-6)


def test_persisted_models_load_and_produce_shap():
    if not (MODELS_STORE_DIR / "training_manifest.json").exists():
        return
    ds = generate_aegis_dataset(seed=42)
    sample_txs = ds.transactions[:400] + [t for t in ds.transactions if t["day_index"] >= 5][:400]
    feat_df = compute_causal_transaction_features(sample_txs)
    out = load_or_train_detection(feat_df, model_dir=MODELS_STORE_DIR, use_persisted=True)
    assert out.trained_model_loaded is True
    assert out.training_manifest is not None
    assert "xgb_full_graph" in out.metrics_summary["test_results"]
    assert out.scored_df["risk_score"].between(0.0, 1.0).all()
    assert len(out.shap_by_tx) > 0


def test_monitor_ablation_config_toggles():
    ds = generate_aegis_dataset(seed=42)
    feat_df = compute_causal_transaction_features(ds.transactions)
    feat_df["risk_score"] = 0.0
    accts = {a["id"]: a for a in ds.accounts}
    custs = {c["id"]: c for c in ds.customers}
    cache = prepare_drift_window_cache(feat_df, accts, custs, current_window_key="scenario_b")

    for cfg in [
        DriftAttributionConfig(),
        DriftAttributionConfig(use_coherence_filter=False),
        DriftAttributionConfig(use_originator_recovery=False),
        DriftAttributionConfig(use_variance_floors=False),
        DriftAttributionConfig(use_low_activity_damping=False),
        DriftAttributionConfig(use_typology_filter=False),
        DriftAttributionConfig(min_elevated_score=0.90),
    ]:
        res = run_attribution_from_cache(cache, cfg)
        assert "elevated_count" in res
        assert "groups_flagged" in res


def test_ablations_api_endpoint():
    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        assert "trained_model_loaded" in h.json()

        r = client.get("/api/experiments/ablations")
        assert r.status_code == 200
        body = r.json()
        assert "training_manifest" in body
        assert "ablations" in body
        if body["training_manifest"] is not None:
            assert "learning_curves" in body["training_manifest"]
            assert "per_typology_recall" in body["training_manifest"]
