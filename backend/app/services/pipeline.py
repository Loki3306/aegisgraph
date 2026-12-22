"""Bootstrap orchestrator running AegisGraph's 5-stage pipeline once on startup.

Stages:
  1. Generate / load AMLSim-compatible financial transaction data
  2. Persist entities & transactions to SQLAlchemy (PostgreSQL or SQLite)
  3. Extract causal point-in-time features (zero future leakage)
  4. Run DETECT (Rules + chronological XGBoost + TreeSHAP) and MONITOR (Scenarios A & B)
  5. Seed initial case feedback & champion-challenger approval records
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from app.config import DATA_CACHE_DIR, RANDOM_SEED
from app.data.generator import export_dataset_to_csv, generate_aegis_dataset, seed_database
from app.models import (
    Account,
    AlertScore,
    Customer,
    DriftReport,
    EntityLink,
    Transaction,
)
from app.services.detect import DetectionPipelineOutput, train_and_score_detection
from app.services.features import BEHAVIORAL_FEATURES, compute_causal_transaction_features
from app.services.feedback import compute_delayed_label_evaluation, seed_initial_cases_and_approvals
from app.services.monitor import MonitorWindowResult, run_drift_monitoring


@dataclass
class AegisRuntimeState:
    scored_df: pd.DataFrame
    detection: DetectionPipelineOutput
    monitor_by_window: dict[str, MonitorWindowResult]
    ground_truth_groups: dict[str, dict[str, Any]]
    accounts_meta: dict[str, dict[str, Any]]
    customers_meta: dict[str, dict[str, Any]]
    delayed_label_eval: dict[str, Any]
    experiment_results: dict[str, Any] = field(default_factory=dict)


def build_runtime_state(db: Session, seed: int = RANDOM_SEED, persist: bool = True) -> AegisRuntimeState:
    """Ensure DB is seeded, run ML & Graph-Aware Drift pipelines, return in-memory state."""
    dataset = generate_aegis_dataset(seed=seed)

    if persist and db.query(Transaction).count() == 0:
        seed_database(db, dataset)
        export_dataset_to_csv(dataset, DATA_CACHE_DIR / "csv_export")

    # Build lookup dicts from dataset (guaranteed consistent with DB rows)
    accounts_meta = {a["id"]: a for a in dataset.accounts}
    customers_meta = {c["id"]: c for c in dataset.customers}

    # Stage 2: Causal point-in-time feature extraction
    feat_df = compute_causal_transaction_features(dataset.transactions)
    # Attach delayed-label metadata strictly for evaluation & mature-label metrics
    delay_map = {t["id"]: (t["label_delay_days"], t["label_available_at"]) for t in dataset.transactions}
    feat_df["label_delay_days"] = [delay_map[i][0] for i in feat_df["id"]]
    feat_df["label_available_at"] = [delay_map[i][1] for i in feat_df["id"]]

    # Stage 3: DETECT (Rules + chronological XGBoost + TreeSHAP)
    detection = train_and_score_detection(feat_df)

    # Persist AlertScores if empty
    if persist and db.query(AlertScore).count() == 0:
        snap_cols = BEHAVIORAL_FEATURES + ["chain_delta_minutes"]
        alert_mappings = []
        scored = detection.scored_df
        for row in scored.to_dict(orient="records"):
            tid = row["id"]
            snap = {c: (None if pd.isna(row.get(c)) else row.get(c)) for c in snap_cols}
            alert_mappings.append(
                {
                    "transaction_id": tid,
                    "window_tag": row["window_tag"],
                    "rule_score": float(row["rule_score"]),
                    "triggered_rules": detection.rule_hits_by_tx.get(tid, []),
                    "xgb_tx_score": float(row["xgb_tx_score"]),
                    "risk_score": float(row["risk_score"]),
                    "shap_contributions": detection.shap_by_tx.get(tid, []),
                    "feature_snapshot": snap,
                    "model_version": "xgb_behavioral_v1",
                }
            )
        db.bulk_insert_mappings(AlertScore, alert_mappings)
        db.commit()

    # Stage 4: MONITOR (Level A Global Drift + Level B Graph-Aware Drift Attribution)
    mon_a = run_drift_monitoring(
        detection.scored_df, accounts_meta, customers_meta, dataset.entity_links,
        current_window_key="scenario_a", reference_window_key="reference",
    )
    mon_b = run_drift_monitoring(
        detection.scored_df, accounts_meta, customers_meta, dataset.entity_links,
        current_window_key="scenario_b", reference_window_key="reference",
    )
    monitor_by_window = {"scenario_a": mon_a, "scenario_b": mon_b}

    if persist and db.query(DriftReport).count() == 0:
        for wkey, mres in monitor_by_window.items():
            for rep in mres.response["reports"]:
                db.add(
                    DriftReport(
                        id=rep["report_id"],
                        window_key=wkey,
                        title=rep["title"],
                        classification=rep["classification"],
                        status=rep["status"],
                        rank=rep["rank"],
                        attribution_share=rep["attribution_share"],
                        concentration_lift=rep["concentration_lift"],
                        mean_change_score=rep["mean_change_score"],
                        accounts_count=rep["accounts_count"],
                        relevant_transactions_count=rep["relevant_transactions_count"],
                        new_beneficiaries_count=rep["new_beneficiaries_count"],
                        subgroups_count=rep["subgroups_count"],
                        summary=rep["summary"],
                        interpretation=rep["interpretation"],
                        payload=rep,
                    )
                )
        db.commit()

    # Stage 5: Feedback seed & delayed-label evaluation
    rep024 = next((r for r in mon_b.response["reports"] if r["report_id"] == "RPT-024"), None)
    if persist:
        seed_initial_cases_and_approvals(
            db,
            report_024_txs=rep024["transaction_ids"] if rep024 else [],
            report_024_accts=rep024["account_ids"] if rep024 else [],
        )

    delayed_eval = compute_delayed_label_evaluation(detection.scored_df)

    # Load or compute experiments bundle
    state = AegisRuntimeState(
        scored_df=detection.scored_df,
        detection=detection,
        monitor_by_window=monitor_by_window,
        ground_truth_groups=dataset.ground_truth_groups,
        accounts_meta=accounts_meta,
        customers_meta=customers_meta,
        delayed_label_eval=delayed_eval,
    )
    return state
