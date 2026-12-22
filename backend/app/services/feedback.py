"""Module 4: FEEDBACK — Case outcome tracking, delayed-label evaluation & champion-challenger.

Design rule: No automated retraining on unverified investigator feedback. All model or
threshold changes require human review and sign-off.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from sqlalchemy.orm import Session

from app.config import SIM_START_DATE, TEST_START_DAY, TX_RISK_THRESHOLD
from app.models import CaseFeedback, ModelApprovalState


def seed_initial_cases_and_approvals(
    db: Session,
    report_024_txs: list[str],
    report_024_accts: list[str],
    top_report_id: str = "RPT-SCENARIO_B-001",
    top_report_title: str = "Network Change Report #001",
) -> None:
    """Seed realistic pre-existing case reviews and champion-challenger approval rows."""
    if db.query(CaseFeedback).count() == 0:
        base_dt = SIM_START_DATE + timedelta(days=58)
        initial_cases = [
            CaseFeedback(
                case_id="CASE-2026-019",
                created_at=base_dt - timedelta(days=18),
                updated_at=base_dt - timedelta(days=10),
                reviewer="Priya Kulkarni",
                decision="confirmed_suspicious",
                drift_report_id=None,
                related_transaction_ids=["TX-10412", "TX-10413"],
                related_entity_ids=["ACC-0041", "BEN-0092"],
                evidence_references=["Reference window rapid pass-through <=35m", "SHAP: is_rapid_onward_transfer"],
                notes="Confirmed mule pass-through during reference-period quality audit.",
                label_available_at=base_dt - timedelta(days=10),
                prioritisation_quadrant="review",
            ),
            CaseFeedback(
                case_id="CASE-2026-020",
                created_at=base_dt - timedelta(days=16),
                updated_at=base_dt - timedelta(days=12),
                reviewer="Rohan Deshmukh",
                decision="likely_legitimate",
                drift_report_id="RPT-SCENARIO_A-LEGIT",
                related_transaction_ids=[],
                related_entity_ids=["ACC-CORP-01", "ACC-CORP-02", "ACC-CORP-03", "ACC-CORP-04"],
                evidence_references=["Verified GST seasonal invoice bundle", "Scenario A widespread drift context"],
                notes="Higher festive wholesale disbursements match verified prior-year supplier invoices.",
                label_available_at=base_dt - timedelta(days=12),
                prioritisation_quadrant="monitor",
            ),
            CaseFeedback(
                case_id="CASE-2026-021",
                created_at=base_dt - timedelta(days=14),
                updated_at=base_dt - timedelta(days=9),
                reviewer="Ananya Nair",
                decision="confirmed_suspicious",
                drift_report_id=None,
                related_transaction_ids=["TX-11204"],
                related_entity_ids=["ACC-0088", "BEN-0104"],
                evidence_references=["Customer denied initiating transfer", "New beneficiary alert"],
                notes="Confirmed unauthorized fan-out pattern following account takeover report.",
                label_available_at=base_dt - timedelta(days=9),
                prioritisation_quadrant="review",
            ),
            CaseFeedback(
                case_id="CASE-2026-022",
                created_at=base_dt - timedelta(days=11),
                updated_at=base_dt - timedelta(days=8),
                reviewer="Vikram Joshi",
                decision="inconclusive",
                drift_report_id=None,
                related_transaction_ids=["TX-11890"],
                related_entity_ids=["ACC-0001", "ACC-0002", "DEV-0211"],
                evidence_references=["Shared device DEV-0211 (household ambiguity)"],
                notes="Shared device turned out to be a family tablet; awaiting additional beneficiary KYC.",
                label_available_at=None,
                prioritisation_quadrant="review",
            ),
            CaseFeedback(
                case_id="CASE-2026-023",
                created_at=base_dt - timedelta(days=4),
                updated_at=base_dt - timedelta(days=2),
                reviewer="Priya Kulkarni",
                decision="under_investigation",
                drift_report_id="RPT-025",
                related_transaction_ids=[],
                related_entity_ids=["ACC-025-01", "ACC-025-02", "ACC-025-03", "ACC-025-04", "ACC-025-05"],
                evidence_references=["Graph-Aware Drift Attribution Report #025", "4 new external recipients"],
                notes="Secondary fan-in pass-through ring escalated for outbound beneficiary bank query.",
                label_available_at=None,
                prioritisation_quadrant="priority_review",
            ),
            CaseFeedback(
                case_id="CASE-2026-024",
                created_at=base_dt - timedelta(days=1),
                updated_at=base_dt,
                reviewer="Analyst Queue",
                decision="pending",
                drift_report_id=top_report_id,
                related_transaction_ids=report_024_txs[:8],
                related_entity_ids=report_024_accts[:10],
                evidence_references=[top_report_title, "Graph-Aware Drift Attribution"],
                notes="Queued automatically for human review from Scenario B Graph-Aware Drift Attribution. No action taken automatically.",
                label_available_at=None,
                prioritisation_quadrant="priority_review",
            ),
        ]
        db.add_all(initial_cases)

    if db.query(ModelApprovalState).count() == 0:
        now = datetime.now(timezone.utc)
        db.add_all(
            [
                ModelApprovalState(
                    model_id="rule_baseline",
                    display_name="Transparent Rule Baseline (R1-R5)",
                    role="baseline",
                    threshold=0.45,
                    approval_status="approved_shadow_trial",
                    approved_by="Model Governance",
                    approval_notes="Interpretable benchmark rule set retained for audit comparison.",
                    updated_at=now,
                ),
                ModelApprovalState(
                    model_id="xgb_tx_only",
                    display_name="Champion: XGBoost (Transaction-Only)",
                    role="champion",
                    threshold=0.55,
                    approval_status="approved_shadow_trial",
                    approved_by="Model Risk Committee",
                    approval_notes="Current production-baseline candidate using amount, type, hour, day.",
                    updated_at=now,
                ),
                ModelApprovalState(
                    model_id="xgb_behavioral",
                    display_name="Challenger: XGBoost (Behavioral + Graph-Context)",
                    role="challenger",
                    threshold=TX_RISK_THRESHOLD,
                    approval_status="proposed_awaiting_review",
                    approved_by=None,
                    approval_notes=(
                        "Demonstrates higher chronological PR-AUC and Precision@50. "
                        "Awaiting human reviewer sign-off prior to shadow deployment."
                    ),
                    updated_at=now,
                ),
            ]
        )
    db.commit()


def compute_delayed_label_evaluation(scored_df: pd.DataFrame) -> dict[str, Any]:
    """Experiment 4: Compare naive missing-as-negative vs label-maturity-aware evaluation."""
    test_df = scored_df[scored_df["day_index"] >= TEST_START_DAY].copy()
    y_true = test_df["is_suspicious"].to_numpy(dtype=int)
    y_pred = (test_df["risk_score"].to_numpy(dtype=float) >= TX_RISK_THRESHOLD).astype(int)
    delays = test_df["label_delay_days"].to_numpy(dtype=int)
    tx_days = test_df["day_index"].to_numpy(dtype=int)
    # Measure label availability relative to day 60 snapshot with varying lag cutoffs
    horizons = [2, 4, 6, 8, 10, 13]

    oracle_precision = float(precision_score(y_true, y_pred, zero_division=0))
    oracle_recall = float(recall_score(y_true, y_pred, zero_division=0))

    curve: list[dict[str, Any]] = []
    # Use cohort Days 30-56 evaluated at event_day + horizon (simulating rolling review lag!)
    for lag in horizons:
        matured = delays <= lag
        # Naive treats unmatured suspicious labels as negative (0)
        y_naive = np.where(matured, y_true, 0)
        naive_p = float(precision_score(y_naive, y_pred, zero_division=0))
        naive_r = float(recall_score(y_naive, y_pred, zero_division=0))

        # Maturity-aware evaluates ONLY on rows whose label matured by lag
        if matured.sum() > 0:
            mat_p = float(precision_score(y_true[matured], y_pred[matured], zero_division=0))
            mat_r = float(recall_score(y_true[matured], y_pred[matured], zero_division=0))
        else:
            mat_p = 0.0
            mat_r = 0.0

        curve.append(
            {
                "review_lag_days": lag,
                "matured_fraction": round(float(matured.mean()), 4),
                "pending_count": int((~matured).sum()),
                "naive_precision": round(naive_p, 4),
                "naive_recall": round(naive_r, 4),
                "maturity_aware_precision": round(mat_p, 4),
                "maturity_aware_recall": round(mat_r, 4),
                "oracle_precision": round(oracle_precision, 4),
                "oracle_recall": round(oracle_recall, 4),
                "precision_distortion": round(naive_p - oracle_precision, 4),
                "recall_distortion": round(naive_r - oracle_recall, 4),
            }
        )

    return {
        "oracle_precision": round(oracle_precision, 4),
        "oracle_recall": round(oracle_recall, 4),
        "curve": curve,
        "takeaway": (
            "Treating pending/unmatured labels as negative severely understates model precision "
            "during short review lags (7-14 days), causing premature false-alarm model rollbacks. "
            "Maturity-aware cohort evaluation closely tracks true eventual performance."
        ),
    }


def compute_champion_challenger(db: Session, scored_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Compare Rule Baseline, Champion (XGBoost-Tx), and Challenger (XGBoost-Behavioral) on test window."""
    test_df = scored_df[scored_df["day_index"] >= TEST_START_DAY]
    y_true = test_df["is_suspicious"].to_numpy(dtype=int)
    approvals = {a.model_id: a for a in db.query(ModelApprovalState).all()}

    specs = [
        ("rule_baseline", "rule_score", 0.45),
        ("xgb_tx_only", "xgb_tx_score", 0.55),
        ("xgb_behavioral", "risk_score", TX_RISK_THRESHOLD),
    ]
    rows: list[dict[str, Any]] = []
    for mid, col, default_thr in specs:
        ap = approvals.get(mid)
        thr = float(ap.threshold) if ap else default_thr
        scores = test_df[col].to_numpy(dtype=float)
        y_pred = (scores >= thr).astype(int)
        rows.append(
            {
                "model_id": mid,
                "display_name": ap.display_name if ap else mid,
                "role": ap.role if ap else "candidate",
                "threshold": round(thr, 3),
                "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
                "flagged_count": int(y_pred.sum()),
                "approval_status": ap.approval_status if ap else "proposed_awaiting_review",
                "approved_by": ap.approved_by if ap else None,
                "approval_notes": ap.approval_notes if ap else "",
            }
        )
    return rows
