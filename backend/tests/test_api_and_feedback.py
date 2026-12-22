"""Integration tests for FastAPI REST endpoints and Module 4 feedback lifecycle."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app


def test_end_to_end_api_flow():
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

        # Overview for Scenario B and Scenario A
        ov_b = client.get("/api/overview?window=scenario_b")
        assert ov_b.status_code == 200
        ob = ov_b.json()
        assert ob["drift_regime"] == "CONCENTRATED_NETWORK_CHANGE"
        assert len(ob["prioritisation_matrix"]) == 4

        ov_a = client.get("/api/overview?window=scenario_a")
        assert ov_a.status_code == 200
        assert ov_a.json()["drift_regime"] == "BROAD_BEHAVIOURAL_CHANGE"

        # DETECT list & SHAP detail
        det = client.get("/api/detect/transactions?window=scenario_b&limit=10")
        assert det.status_code == 200
        items = det.json()["items"]
        assert len(items) == 10
        tx_id = items[0]["transaction_id"]

        tx_detail = client.get(f"/api/detect/transactions/{tx_id}")
        assert tx_detail.status_code == 200
        assert "shap_contributions" in tx_detail.json()

        # MONITOR comparison
        mon_b = client.get("/api/monitor/compare?window=scenario_b")
        assert mon_b.status_code == 200
        reports_b = mon_b.json()["reports"]
        assert len(reports_b) >= 1
        top_rep_id = reports_b[0]["report_id"]

        # CONNECT subgraph for top discovered report
        sg = client.get(f"/api/connect/subgraph?report_id={top_rep_id}&hops=2")
        assert sg.status_code == 200
        sg_data = sg.json()
        assert len(sg_data["nodes"]) >= 3
        assert len(sg_data["timeline"]) >= 3

        # FEEDBACK create & update case outcome
        created = client.post(
            "/api/feedback/cases",
            json={
                "reviewer": "QA Investigator",
                "decision": "under_investigation",
                "drift_report_id": top_rep_id,
                "related_transaction_ids": [tx_id],
                "related_entity_ids": ["ACC-024-A1", "ACC-024-B1"],
                "evidence_references": ["Integration test evidence"],
                "notes": "Escalated during automated test",
                "prioritisation_quadrant": "priority_review",
            },
        )
        assert created.status_code == 201
        cid = created.json()["case_id"]

        updated = client.patch(
            f"/api/feedback/cases/{cid}",
            json={"decision": "confirmed_suspicious", "notes": "Confirmed in QA check"},
        )
        assert updated.status_code == 200
        assert updated.json()["decision"] == "confirmed_suspicious"
        assert updated.json()["is_label_matured"] is True

        # Delayed-label & champion-challenger
        ev = client.get("/api/feedback/evaluation")
        assert ev.status_code == 200
        ev_data = ev.json()
        assert len(ev_data["delayed_label_evaluation"]["curve"]) >= 4
        assert len(ev_data["champion_challenger"]) == 3

        # Experiments endpoint
        exp = client.get("/api/experiments/results")
        assert exp.status_code == 200
        assert "experiment_2_drift_attribution" in exp.json()
