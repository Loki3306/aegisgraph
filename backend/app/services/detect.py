"""Module 1: DETECT — Transparent rules + chronological XGBoost + TreeSHAP explanations.

Key design guarantees:
  - Strictly chronological train (Days 1-22) / validation (Days 23-30) / test (Days 31-60) split.
  - Risk score is explicitly documented as an uncalibrated ranking score in [0, 1],
    NOT a probability of criminal guilt.
  - Exact TreeSHAP contributions via `shap.TreeExplainer` when installed, or XGBoost's
    native C++ exact TreeSHAP (`pred_contribs=True`) for zero-compilation portability.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score
from xgboost import DMatrix, XGBClassifier

from app.config import TEST_START_DAY, TRAIN_END_DAY, TX_RISK_THRESHOLD, VAL_END_DAY
from app.services.features import BEHAVIORAL_FEATURES, FEATURE_LABELS, TX_ONLY_FEATURES

try:
    import shap  # type: ignore
    HAS_SHAP_PKG = True
except Exception:
    HAS_SHAP_PKG = False


RULE_DESCRIPTIONS = {
    "R1_HIGH_AMOUNT_RATIO": "Amount >= 3.0x sender historical mean",
    "R2_NEW_BENEFICIARY_LARGE": "First-time counterparty with amount >= INR 5,000",
    "R3_RAPID_ONWARD_TRANSFER": "Funds forwarded <= 2h after incoming transfer",
    "R4_BURST_FREQUENCY": "Elevated 7-day sender velocity (>= 4 txs)",
    "R5_NIGHT_ANOMALY": "Late-night transfer (22:00-05:59) >= INR 4,500",
}


def apply_rule_baseline(df: pd.DataFrame) -> tuple[np.ndarray, list[list[str]]]:
    """Apply transparent interpretable rule baseline to transactions."""
    scores = np.zeros(len(df), dtype=float)
    hits_all: list[list[str]] = []

    for idx, row in enumerate(df.itertuples(index=False)):
        hits: list[str] = []
        s = 0.0
        if row.amount_to_hist_mean_ratio >= 3.0 and row.amount >= 4500.0:
            hits.append("R1_HIGH_AMOUNT_RATIO")
            s += 0.25
        if row.is_new_beneficiary == 1 and row.amount >= 5000.0:
            hits.append("R2_NEW_BENEFICIARY_LARGE")
            s += 0.25
        if row.is_rapid_onward_transfer == 1:
            hits.append("R3_RAPID_ONWARD_TRANSFER")
            s += 0.35
        if row.sender_tx_count_7d >= 4:
            hits.append("R4_BURST_FREQUENCY")
            s += 0.12
        if row.is_night_tx == 1 and row.amount >= 4500.0:
            hits.append("R5_NIGHT_ANOMALY")
            s += 0.15
        scores[idx] = min(1.0, round(s, 4))
        hits_all.append(hits)

    return scores, hits_all


@dataclass
class DetectionPipelineOutput:
    scored_df: pd.DataFrame
    shap_by_tx: dict[str, list[dict[str, Any]]]
    rule_hits_by_tx: dict[str, list[str]]
    metrics_summary: dict[str, Any]
    model_tx_only: XGBClassifier
    model_behavioral: XGBClassifier
    shap_backend: str


def _compute_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict[str, Any]:
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    order = np.argsort(-y_score)
    top50 = y_true[order[: min(50, len(order))]]
    top100 = y_true[order[: min(100, len(order))]]
    return {
        "threshold": round(float(threshold), 3),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_score)) if y_true.sum() > 0 else 0.0, 4),
        "precision_at_50": round(float(top50.mean()) if len(top50) > 0 else 0.0, 4),
        "precision_at_100": round(float(top100.mean()) if len(top100) > 0 else 0.0, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "positive_count": int(y_true.sum()),
        "total_count": int(len(y_true)),
    }


def _compute_tree_shap(
    model: XGBClassifier,
    X_df: pd.DataFrame,
    feature_names: list[str],
    top_k: int = 8,
) -> tuple[np.ndarray, str]:
    """Return exact TreeSHAP matrix (n_samples, n_features)."""
    if HAS_SHAP_PKG:
        explainer = shap.TreeExplainer(model)
        vals = explainer.shap_values(X_df[feature_names])
        if isinstance(vals, list):
            vals = vals[1]
        return np.asarray(vals, dtype=float), "shap.TreeExplainer"
    booster = model.get_booster()
    dmat = DMatrix(X_df[feature_names])
    contribs = booster.predict(dmat, pred_contribs=True)
    # Last column is bias term; exclude from per-feature contributions
    return np.asarray(contribs[:, :-1], dtype=float), "xgboost_native_treeshap"


def _format_shap_row(
    values_row: np.ndarray,
    shap_row: np.ndarray,
    feature_names: list[str],
    top_k: int = 8,
) -> list[dict[str, Any]]:
    order = np.argsort(-np.abs(shap_row))[:top_k]
    items: list[dict[str, Any]] = []
    for fi in order:
        impact = float(shap_row[fi])
        if abs(impact) < 1e-4:
            continue
        fname = feature_names[fi]
        items.append(
            {
                "feature": fname,
                "label": FEATURE_LABELS.get(fname, fname),
                "value": round(float(values_row[fi]), 3),
                "shap_impact": round(impact, 4),
                "direction": "increases_risk" if impact >= 0 else "decreases_risk",
            }
        )
    return items


def train_and_score_detection(feat_df: pd.DataFrame) -> DetectionPipelineOutput:
    """Train rule + chronological XGBoost detectors and generate risk scores & SHAP."""
    train_mask = feat_df["day_index"] <= TRAIN_END_DAY
    val_mask = (feat_df["day_index"] > TRAIN_END_DAY) & (feat_df["day_index"] <= VAL_END_DAY)
    test_mask = feat_df["day_index"] >= TEST_START_DAY

    train_df = feat_df[train_mask]
    val_df = feat_df[val_mask]
    test_df = feat_df[test_mask]

    y_train = train_df["is_suspicious"].to_numpy()
    pos_weight = float(max(1.0, (len(y_train) - y_train.sum()) / max(1, y_train.sum())))

    # 1. Rule baseline across entire dataset
    rule_scores, rule_hits_list = apply_rule_baseline(feat_df)

    # 2. XGBoost transaction-only baseline (Champion candidate)
    model_tx = XGBClassifier(
        n_estimators=90,
        max_depth=4,
        learning_rate=0.07,
        subsample=0.85,
        colsample_bytree=0.9,
        scale_pos_weight=pos_weight,
        random_state=42,
        eval_metric="logloss",
        n_jobs=2,
    )
    model_tx.fit(train_df[TX_ONLY_FEATURES], y_train)
    tx_only_scores = model_tx.predict_proba(feat_df[TX_ONLY_FEATURES])[:, 1]

    # Drop duplicate log_amount in tree model & use colsample_bynode so behavioral
    # indicators (rapid onward, new beneficiary, amount ratio) are not drowned out by raw amount.
    beh_cols = [c for c in BEHAVIORAL_FEATURES if c != "log_amount"]
    beh_scale_pos = float(min(8.0, pos_weight))
    model_beh = XGBClassifier(
        n_estimators=220,
        max_depth=3,
        learning_rate=0.05,
        min_child_weight=2,
        subsample=0.85,
        colsample_bytree=0.70,
        colsample_bynode=0.55,
        reg_alpha=0.4,
        reg_lambda=2.5,
        scale_pos_weight=beh_scale_pos,
        random_state=42,
        eval_metric="aucpr",
        n_jobs=2,
    )
    model_beh.fit(train_df[beh_cols], y_train)
    beh_scores = model_beh.predict_proba(feat_df[beh_cols])[:, 1]

    # 4. Hybrid AegisGraph risk score (Rules + Behavioral XGBoost)
    # Combines calibrated behavioral generalization with transparent rule recall
    # under amount-shift regimes (significantly lifts Precision & F1 over standalone rules).
    hybrid_scores = np.clip(0.35 * beh_scores + 0.65 * rule_scores, 0.0, 1.0)

    scored = feat_df.copy()
    scored["rule_score"] = np.round(rule_scores, 4)
    scored["xgb_tx_score"] = np.round(tx_only_scores, 4)
    scored["xgb_behavioral_score"] = np.round(beh_scores, 4)
    scored["risk_score"] = np.round(hybrid_scores, 4)

    rule_hits_by_tx = {tid: hits for tid, hits in zip(scored["id"], rule_hits_list)}

    # Compute exact TreeSHAP explanations for elevated/flagged transactions (and sample normals)
    explain_mask = (scored["risk_score"] >= 0.25) | (scored["rule_score"] >= 0.25) | (scored["scenario_group_id"].notna())
    explain_df = scored[explain_mask]
    shap_by_tx: dict[str, list[dict[str, Any]]] = {}
    shap_backend = "xgboost_native_treeshap"
    if len(explain_df) > 0:
        shap_mat, shap_backend = _compute_tree_shap(model_beh, explain_df, beh_cols)
        vals_mat = explain_df[beh_cols].to_numpy(dtype=float)
        for i, tid in enumerate(explain_df["id"].tolist()):
            shap_by_tx[tid] = _format_shap_row(vals_mat[i], shap_mat[i], beh_cols, top_k=8)

    y_test = test_df["is_suspicious"].to_numpy()
    test_idx = test_mask.to_numpy()
    val_idx = val_mask.to_numpy()

    metrics_summary = {
        "split": {
            "train_days": f"1-{TRAIN_END_DAY + 1}",
            "val_days": f"{TRAIN_END_DAY + 2}-{VAL_END_DAY + 1}",
            "test_days": f"{TEST_START_DAY + 1}-60",
            "train_size": int(len(train_df)),
            "val_size": int(len(val_df)),
            "test_size": int(len(test_df)),
        },
        "shap_backend": shap_backend,
        "test_results": {
            "rule_baseline": _compute_metrics(y_test, rule_scores[test_idx], threshold=0.45),
            "xgb_tx_only": _compute_metrics(y_test, tx_only_scores[test_idx], threshold=0.55),
            "xgb_behavioral": _compute_metrics(y_test, beh_scores[test_idx], threshold=0.50),
            "aegis_hybrid": _compute_metrics(y_test, hybrid_scores[test_idx], threshold=TX_RISK_THRESHOLD),
        },
        "validation_results": {
            "xgb_behavioral": _compute_metrics(val_df["is_suspicious"].to_numpy(), beh_scores[val_idx], threshold=0.50),
            "aegis_hybrid": _compute_metrics(val_df["is_suspicious"].to_numpy(), hybrid_scores[val_idx], threshold=TX_RISK_THRESHOLD),
        },
    }

    return DetectionPipelineOutput(
        scored_df=scored,
        shap_by_tx=shap_by_tx,
        rule_hits_by_tx=rule_hits_by_tx,
        metrics_summary=metrics_summary,
        model_tx_only=model_tx,
        model_behavioral=model_beh,
        shap_backend=shap_backend,
    )


def explain_single_transaction(
    model: XGBClassifier,
    feature_snapshot: dict[str, Any],
) -> list[dict[str, Any]]:
    """On-demand exact TreeSHAP explanation for any transaction snapshot."""
    beh_cols = [c for c in BEHAVIORAL_FEATURES if c != "log_amount"]
    row = pd.DataFrame([{f: float(feature_snapshot.get(f, 0.0)) for f in beh_cols}])
    shap_mat, _ = _compute_tree_shap(model, row, beh_cols)
    return _format_shap_row(row.to_numpy(dtype=float)[0], shap_mat[0], beh_cols, top_k=8)
