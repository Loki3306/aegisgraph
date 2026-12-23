"""FastAPI REST endpoints for AegisGraph."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy.orm import Session

from app.config import MODELS_STORE_DIR, NETWORK_CHANGE_THRESHOLD, SIM_START_DATE, TX_RISK_THRESHOLD, WINDOWS
from app.database import get_db
from app.models import (
    Account,
    AlertScore,
    Beneficiary,
    CaseFeedback,
    Customer,
    DriftReport,
    Merchant,
    ModelApprovalState,
    Transaction,
)
from app.schemas import (
    CaseFeedbackCreate,
    CaseFeedbackResponse,
    CaseFeedbackUpdate,
    ModelApprovalUpdate,
)
from app.services.connect import build_temporal_subgraph
from app.services.feedback import compute_champion_challenger
from app.services.pipeline import AegisRuntimeState
from app.services.prioritization import QUADRANT_META, classify_quadrant

router = APIRouter(prefix="/api", tags=["aegisgraph"])

GOVERNANCE_NOTICE = (
    "AegisGraph is an investigator-assistance platform. An anomaly score, graph link, or "
    "drift attribution signal prioritises human review — it is never proof of financial crime "
    "and triggers no automated account action or retraining."
)


def _get_state(request: Request) -> AegisRuntimeState:
    return request.app.state.aegis


def _valid_window(window: str) -> str:
    return window if window in ("scenario_a", "scenario_b") else "scenario_b"


def _tx_to_alert_item(
    tx: Transaction,
    alert: AlertScore | None,
    change_scores: dict[str, float],
    report_map: dict[str, str],
) -> dict[str, Any]:
    risk = float(alert.risk_score) if alert else 0.0
    net_score = float(max(change_scores.get(tx.sender_account_id, 0.0), change_scores.get(tx.receiver_id, 0.0)))
    snap = (alert.feature_snapshot if alert else {}) or {}
    quad = classify_quadrant(risk, net_score)
    rep_id = report_map.get(tx.sender_account_id) or report_map.get(tx.receiver_id)
    return {
        "transaction_id": tx.id,
        "timestamp": tx.timestamp,
        "day_index": tx.day_index + 1,
        "window_tag": tx.window_tag,
        "sender_account_id": tx.sender_account_id,
        "receiver_id": tx.receiver_id,
        "receiver_type": tx.receiver_type,
        "amount": float(tx.amount),
        "tx_type": tx.tx_type,
        "risk_score": round(risk, 4),
        "rule_score": round(float(alert.rule_score) if alert else 0.0, 4),
        "xgb_tx_score": round(float(alert.xgb_tx_score) if alert else 0.0, 4),
        "network_change_score": round(net_score, 3),
        "drift_report_id": rep_id,
        "triggered_rules": (alert.triggered_rules if alert else []) or [],
        "quadrant": quad,
        "is_new_beneficiary": bool(snap.get("is_new_beneficiary", 0)),
        "is_rapid_onward": bool(snap.get("is_rapid_onward_transfer", 0)),
    }


@router.get("/health")
def health(request: Request) -> dict[str, Any]:
    state = _get_state(request)
    return {
        "status": "ok",
        "service": "AegisGraph API",
        "transactions_loaded": int(len(state.scored_df)),
        "shap_backend": state.detection.shap_backend,
        "trained_model_loaded": bool(state.detection.trained_model_loaded),
        "model_version": state.detection.model_version,
    }


@router.get("/overview")
def get_overview(
    request: Request,
    window: str = Query("scenario_b"),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    state = _get_state(request)
    wkey = _valid_window(window)
    mon = state.monitor_by_window[wkey]
    mon_a = state.monitor_by_window["scenario_a"]
    mon_b = state.monitor_by_window["scenario_b"]

    txs = db.query(Transaction).filter(Transaction.window_tag == wkey).all()
    alerts = {a.transaction_id: a for a in db.query(AlertScore).filter(AlertScore.window_tag == wkey).all()}

    items = [
        _tx_to_alert_item(tx, alerts.get(tx.id), mon.account_change_scores, mon.account_report_map)
        for tx in txs
    ]

    quad_buckets: dict[str, list[dict[str, Any]]] = {k: [] for k in QUADRANT_META}
    for it in items:
        quad_buckets[it["quadrant"]].append(it)

    matrix = []
    total_n = max(1, len(items))
    for q in ("priority_review", "review", "monitor", "routine"):
        bucket = sorted(quad_buckets[q], key=lambda x: (x["risk_score"], x["network_change_score"]), reverse=True)
        matrix.append(
            {
                "quadrant": q,
                "label": QUADRANT_META[q]["label"],
                "description": QUADRANT_META[q]["description"],
                "count": len(bucket),
                "share_pct": round((len(bucket) / total_n) * 100.0, 2),
                "sample_tx_ids": [b["transaction_id"] for b in bucket[:4]],
            }
        )

    flagged = sum(1 for it in items if it["risk_score"] >= TX_RISK_THRESHOLD)
    cases = db.query(CaseFeedback).all()
    open_cases = sum(1 for c in cases if c.decision in ("pending", "under_investigation"))
    matured_cases = sum(1 for c in cases if c.decision in ("confirmed_suspicious", "likely_legitimate"))

    top_priority = sorted(
        [it for it in items if it["quadrant"] in ("priority_review", "review")],
        key=lambda x: (1 if x["quadrant"] == "priority_review" else 0, x["risk_score"] + 0.1 * x["network_change_score"]),
        reverse=True,
    )[:8]

    amt_metric = next(m for m in mon.response["global_metrics"] if m["feature"] == "amount")
    amt_a = next(m for m in mon_a.response["global_metrics"] if m["feature"] == "amount")
    amt_b = next(m for m in mon_b.response["global_metrics"] if m["feature"] == "amount")

    return {
        "window_key": wkey,
        "window_label": WINDOWS[wkey]["label"],
        "window_description": WINDOWS[wkey]["description"],
        "total_transactions": len(items),
        "total_accounts": len(state.accounts_meta),
        "flagged_transactions": flagged,
        "active_change_reports": sum(
            1 for r in mon.response["reports"] if r["classification"] == "CONCENTRATED_NETWORK_CHANGE"
        ),
        "priority_review_count": len(quad_buckets["priority_review"]),
        "open_cases_count": open_cases,
        "matured_cases_count": matured_cases,
        "drift_regime": mon.response["regime_classification"],
        "drift_regime_label": mon.response["regime_label"],
        "mean_amount_reference": amt_metric["reference_mean"],
        "mean_amount_current": amt_metric["current_mean"],
        "thresholds": {
            "tx_risk_threshold": TX_RISK_THRESHOLD,
            "network_change_threshold": NETWORK_CHANGE_THRESHOLD,
        },
        "prioritisation_matrix": matrix,
        "top_priority_transactions": top_priority,
        "top_change_report": mon.response["reports"][0] if mon.response["reports"] else None,
        "scenario_comparison_summary": {
            "scenario_a": {
                "label": "Scenario A: Widespread Seasonal",
                "mean_amount_change": f"INR {amt_a['reference_mean']:,.0f} -> {amt_a['current_mean']:,.0f}",
                "amount_psi": amt_a["psi"],
                "regime": mon_a.response["regime_classification"],
                "escalated_reports": sum(
                    1 for r in mon_a.response["reports"] if r["classification"] == "CONCENTRATED_NETWORK_CHANGE"
                ),
            },
            "scenario_b": {
                "label": "Scenario B: Coordinated Network",
                "mean_amount_change": f"INR {amt_b['reference_mean']:,.0f} -> {amt_b['current_mean']:,.0f}",
                "amount_psi": amt_b["psi"],
                "regime": mon_b.response["regime_classification"],
                "escalated_reports": sum(
                    1 for r in mon_b.response["reports"] if r["classification"] == "CONCENTRATED_NETWORK_CHANGE"
                ),
            },
        },
        "governance_notice": GOVERNANCE_NOTICE,
    }


@router.get("/detect/transactions")
def list_transactions(
    request: Request,
    window: str = Query("scenario_b"),
    quadrant: str | None = Query(None),
    min_risk: float = Query(0.0, ge=0.0, le=1.0),
    search: str | None = Query(None),
    limit: int = Query(100, ge=1, le=500),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    state = _get_state(request)
    wkey = _valid_window(window)
    mon = state.monitor_by_window[wkey]

    txs = db.query(Transaction).filter(Transaction.window_tag == wkey).all()
    alerts = {a.transaction_id: a for a in db.query(AlertScore).filter(AlertScore.window_tag == wkey).all()}

    items = [
        _tx_to_alert_item(tx, alerts.get(tx.id), mon.account_change_scores, mon.account_report_map)
        for tx in txs
    ]
    if min_risk > 0:
        items = [it for it in items if it["risk_score"] >= min_risk]
    if quadrant and quadrant in QUADRANT_META:
        items = [it for it in items if it["quadrant"] == quadrant]
    if search:
        s_low = search.lower().strip()
        items = [
            it for it in items
            if s_low in it["transaction_id"].lower()
            or s_low in it["sender_account_id"].lower()
            or s_low in it["receiver_id"].lower()
            or (it["drift_report_id"] and s_low in it["drift_report_id"].lower())
        ]

    items.sort(key=lambda x: (x["risk_score"], x["network_change_score"]), reverse=True)
    return {
        "window_key": wkey,
        "total_matched": len(items),
        "shap_backend": state.detection.shap_backend,
        "score_disclaimer": (
            "risk_score is an uncalibrated ranking signal produced by XGBoost on causal "
            "point-in-time features — not a probability of criminal activity."
        ),
        "items": items[:limit],
    }


@router.get("/detect/transactions/{tx_id}")
def get_transaction_detail(
    tx_id: str,
    request: Request,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    state = _get_state(request)
    tx = db.query(Transaction).filter(Transaction.id == tx_id).first()
    if not tx:
        raise HTTPException(status_code=404, detail=f"Transaction {tx_id} not found")
    alert = db.query(AlertScore).filter(AlertScore.transaction_id == tx_id).first()

    wkey = tx.window_tag if tx.window_tag in state.monitor_by_window else "scenario_b"
    mon = state.monitor_by_window[wkey]
    base = _tx_to_alert_item(tx, alert, mon.account_change_scores, mon.account_report_map)

    sender_acc = db.query(Account).filter(Account.id == tx.sender_account_id).first()
    sender_cust = db.query(Customer).filter(Customer.id == sender_acc.customer_id).first() if sender_acc else None

    receiver_name = tx.receiver_id
    if tx.receiver_type == "beneficiary":
        ben = db.query(Beneficiary).filter(Beneficiary.id == tx.receiver_id).first()
        if ben:
            receiver_name = ben.name
    elif tx.receiver_type == "merchant":
        mer = db.query(Merchant).filter(Merchant.id == tx.receiver_id).first()
        if mer:
            receiver_name = mer.name
    elif tx.receiver_type == "account":
        r_acc = db.query(Account).filter(Account.id == tx.receiver_id).first()
        if r_acc:
            r_cust = db.query(Customer).filter(Customer.id == r_acc.customer_id).first()
            receiver_name = r_cust.name if r_cust else tx.receiver_id

    shap_list = (alert.shap_contributions if alert else []) or []
    snap = (alert.feature_snapshot if alert else {}) or {}

    net_note = (
        f"Sender account sits inside {base['drift_report_id']} with network change score "
        f"D_i={base['network_change_score']:.2f}. Inspect CONNECT for full evidence timeline."
        if base["drift_report_id"]
        else f"Max endpoint behavioral change score is D_i={base['network_change_score']:.2f} "
             "(outside coordinated change clusters)."
    )

    return {
        **base,
        "device_id": tx.device_id,
        "channel": tx.channel,
        "sender_customer_id": sender_cust.id if sender_cust else None,
        "sender_customer_name": sender_cust.name if sender_cust else None,
        "receiver_name": receiver_name,
        "feature_snapshot": snap,
        "shap_contributions": shap_list,
        "score_disclaimer": (
            "risk_score is an uncalibrated XGBoost ranking score, not a calibrated probability "
            "or verdict of financial crime. SHAP values explain model sensitivity only."
        ),
        "network_context_note": net_note,
    }


@router.get("/connect/subgraph")
def get_subgraph(
    request: Request,
    tx_id: str | None = Query(None),
    account_id: str | None = Query(None),
    report_id: str | None = Query(None),
    hops: int = Query(2, ge=1, le=2),
    window: str = Query("scenario_b"),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    state = _get_state(request)
    wkey = _valid_window(window)
    # Merge change scores so nodes show exact D_i regardless of report window
    change_scores = dict(state.monitor_by_window[wkey].account_change_scores)
    if report_id:
        rep = db.query(DriftReport).filter(DriftReport.id == report_id).first()
        if rep and rep.window_key in state.monitor_by_window:
            change_scores = dict(state.monitor_by_window[rep.window_key].account_change_scores)
            wkey = rep.window_key

    return build_temporal_subgraph(
        db=db,
        tx_id=tx_id,
        account_id=account_id,
        report_id=report_id,
        hops=hops,
        window_key=wkey,
        account_change_scores=change_scores,
    )


@router.get("/monitor/compare")
def monitor_compare(
    request: Request,
    window: str = Query("scenario_b"),
) -> dict[str, Any]:
    state = _get_state(request)
    wkey = _valid_window(window)
    return state.monitor_by_window[wkey].response


@router.get("/monitor/reports/{report_id}")
def get_drift_report(report_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    rep = db.query(DriftReport).filter(DriftReport.id == report_id).first()
    if not rep:
        raise HTTPException(status_code=404, detail=f"Drift report {report_id} not found")
    return rep.payload


def _serialize_case(c: CaseFeedback) -> dict[str, Any]:
    return {
        "case_id": c.case_id,
        "created_at": c.created_at,
        "updated_at": c.updated_at,
        "reviewer": c.reviewer,
        "decision": c.decision,
        "drift_report_id": c.drift_report_id,
        "related_transaction_ids": c.related_transaction_ids or [],
        "related_entity_ids": c.related_entity_ids or [],
        "evidence_references": c.evidence_references or [],
        "notes": c.notes,
        "label_available_at": c.label_available_at,
        "is_label_matured": c.label_available_at is not None,
        "prioritisation_quadrant": c.prioritisation_quadrant,
    }


@router.get("/feedback/cases", response_model=list[CaseFeedbackResponse])
def list_cases(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    rows = db.query(CaseFeedback).order_by(CaseFeedback.updated_at.desc()).all()
    return [_serialize_case(r) for r in rows]


@router.post("/feedback/cases", response_model=CaseFeedbackResponse, status_code=201)
def create_case(payload: CaseFeedbackCreate, db: Session = Depends(get_db)) -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    count = db.query(CaseFeedback).count()
    case_id = f"CASE-2026-{count + 19:03d}"
    while db.query(CaseFeedback).filter(CaseFeedback.case_id == case_id).first():
        count += 1
        case_id = f"CASE-2026-{count + 19:03d}"

    label_dt = now if payload.decision in ("confirmed_suspicious", "likely_legitimate") else None
    case = CaseFeedback(
        case_id=case_id,
        created_at=now,
        updated_at=now,
        reviewer=payload.reviewer,
        decision=payload.decision,
        drift_report_id=payload.drift_report_id,
        related_transaction_ids=payload.related_transaction_ids,
        related_entity_ids=payload.related_entity_ids,
        evidence_references=payload.evidence_references,
        notes=payload.notes,
        label_available_at=label_dt,
        prioritisation_quadrant=payload.prioritisation_quadrant,
    )
    db.add(case)
    db.commit()
    db.refresh(case)
    return _serialize_case(case)


@router.patch("/feedback/cases/{case_id}", response_model=CaseFeedbackResponse)
def update_case(
    case_id: str,
    payload: CaseFeedbackUpdate,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    case = db.query(CaseFeedback).filter(CaseFeedback.case_id == case_id).first()
    if not case:
        raise HTTPException(status_code=404, detail=f"Case {case_id} not found")
    now = datetime.now(timezone.utc)
    if payload.reviewer is not None:
        case.reviewer = payload.reviewer
    if payload.decision is not None:
        case.decision = payload.decision
        if payload.decision in ("confirmed_suspicious", "likely_legitimate") and case.label_available_at is None:
            case.label_available_at = now
    if payload.notes is not None:
        case.notes = payload.notes
    if payload.evidence_references is not None:
        case.evidence_references = payload.evidence_references
    if payload.label_matured is True and case.label_available_at is None:
        case.label_available_at = now
    case.updated_at = now
    db.commit()
    db.refresh(case)
    return _serialize_case(case)


@router.get("/feedback/evaluation")
def get_feedback_evaluation(request: Request, db: Session = Depends(get_db)) -> dict[str, Any]:
    state = _get_state(request)
    champ = compute_champion_challenger(db, state.scored_df)
    return {
        "delayed_label_evaluation": state.delayed_label_eval,
        "champion_challenger": champ,
        "governance_note": (
            "Model promotion never occurs automatically. Confirmed feedback informs offline "
            "evaluation cohorts and requires explicit human reviewer sign-off."
        ),
    }


@router.post("/feedback/models/{model_id}/approval")
def update_model_approval(
    model_id: str,
    payload: ModelApprovalUpdate,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    ap = db.query(ModelApprovalState).filter(ModelApprovalState.model_id == model_id).first()
    if not ap:
        raise HTTPException(status_code=404, detail=f"Model {model_id} not found")
    ap.approval_status = payload.approval_status
    ap.approved_by = payload.approved_by
    ap.approval_notes = payload.approval_notes
    ap.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(ap)
    return {
        "model_id": ap.model_id,
        "approval_status": ap.approval_status,
        "approved_by": ap.approved_by,
        "approval_notes": ap.approval_notes,
        "updated_at": ap.updated_at,
    }


@router.get("/experiments/results")
def get_experiments_results(request: Request) -> dict[str, Any]:
    state = _get_state(request)
    return state.experiment_results


@router.get("/experiments/ablations")
def get_ablations_results(request: Request) -> dict[str, Any]:
    state = _get_state(request)
    manifest = state.detection.training_manifest
    manifest_path = MODELS_STORE_DIR / "training_manifest.json"
    if manifest is None and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    ablation_path = MODELS_STORE_DIR / "ablation_results.json"
    ablations = (
        json.loads(ablation_path.read_text(encoding="utf-8"))
        if ablation_path.exists()
        else None
    )
    return {
        "training_manifest": manifest,
        "ablations": ablations,
    }
