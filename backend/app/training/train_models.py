"""Real chronological training, validation tuning, Platt calibration & persistence for AegisGraph.

Run with:
    python -m app.training.train_models

Produces persisted artifacts in backend/models_store/:
  - xgb_tx_only.json
  - xgb_behavioral.json
  - xgb_full_graph.json
  - platt_calibrator.json
  - training_manifest.json

Strict anti-leakage guarantee:
  - Train:      Days 1-4 (Sep 1-4, 2022) — model weights
  - Validation: Day 5 (Sep 5, 2022)      — early stopping, hyperparameter grid,
                                           threshold selection, Platt calibration,
                                           hybrid blend weight selection
  - Test:       Days 6-10 (Sep 6-10)     — untouched final evaluation only
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import DMatrix, XGBClassifier

from app.config import MODELS_STORE_DIR, RANDOM_SEED, TEST_START_DAY, TRAIN_END_DAY, VAL_END_DAY
from app.data.generator import generate_aegis_dataset
from app.data.ibm_amlsim_loader import has_ibm_amlsim_data, load_ibm_hismall_dataset
from app.services.detect import apply_rule_baseline
from app.services.features import (
    BEHAVIORAL_FEATURES,
    FEATURE_LABELS,
    FULL_FEATURES,
    TX_ONLY_FEATURES,
    compute_causal_transaction_features,
)

try:
    import shap  # type: ignore
    HAS_SHAP_PKG = True
except Exception:
    HAS_SHAP_PKG = False


BEH_NO_LOG_FEATURES = [c for c in BEHAVIORAL_FEATURES if c != "log_amount"]
FULL_NO_LOG_FEATURES = [c for c in FULL_FEATURES if c != "log_amount"]


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute standard 10-bin Expected Calibration Error (ECE)."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y_true))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        if mask.sum() > 0:
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (mask.sum() / n) * abs(acc - conf)
    return round(float(ece), 5)


def select_best_threshold_on_val(y_val: np.ndarray, val_scores: np.ndarray) -> tuple[float, float]:
    """Select probability threshold strictly maximizing F1 on Validation set."""
    best_thr = 0.50
    best_f1 = -1.0
    for thr in np.arange(0.10, 0.91, 0.02):
        f1 = float(f1_score(y_val, (val_scores >= thr).astype(int), zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(round(thr, 2))
    return best_thr, round(best_f1, 4)


def compute_eval_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict[str, Any]:
    """Compute comprehensive binary classification & ranking metrics."""
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    order = np.argsort(-y_score)
    top50 = y_true[order[: min(50, len(order))]]
    top100 = y_true[order[: min(100, len(order))]]
    pr_auc = float(average_precision_score(y_true, y_score)) if y_true.sum() > 0 else 0.0
    roc_auc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else 0.0
    brier = float(brier_score_loss(y_true, np.clip(y_score, 0.0, 1.0)))
    ece = expected_calibration_error(y_true, y_score, n_bins=10)
    return {
        "threshold": round(float(threshold), 3),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "precision_at_50": round(float(top50.mean()) if len(top50) > 0 else 0.0, 4),
        "precision_at_100": round(float(top100.mean()) if len(top100) > 0 else 0.0, 4),
        "brier": round(brier, 5),
        "ece": ece,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "positive_count": int(y_true.sum()),
        "total_count": int(len(y_true)),
    }


def fit_platt_calibrator(y_val: np.ndarray, val_scores: np.ndarray) -> dict[str, Any]:
    """Fit Platt scaling (1D logistic regression on clipped logit scores) strictly on Validation."""
    eps = 1e-6
    p_clip = np.clip(val_scores, eps, 1.0 - eps)
    logits = np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)
    lr = LogisticRegression(C=1.0, solver="lbfgs")
    lr.fit(logits, y_val)
    return {
        "method": "platt_scaling_logit",
        "coef": float(lr.coef_[0][0]),
        "intercept": float(lr.intercept_[0]),
        "eps": eps,
    }


def apply_platt_calibrator(scores: np.ndarray, calibrator: dict[str, Any]) -> np.ndarray:
    """Apply saved Platt scaling parameters to raw model scores."""
    eps = float(calibrator.get("eps", 1e-6))
    coef = float(calibrator["coef"])
    intercept = float(calibrator["intercept"])
    p_clip = np.clip(scores, eps, 1.0 - eps)
    logits = np.log(p_clip / (1.0 - p_clip))
    z = np.clip(coef * logits + intercept, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _fit_xgb_early_stop(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    params: dict[str, Any],
    seed: int = RANDOM_SEED,
) -> tuple[XGBClassifier, list[dict[str, float]], int]:
    """Train XGBClassifier with early stopping on Validation aucpr (XGBoost 2.x/3.x API)."""
    pos_weight = float(max(1.0, (len(y_train) - y_train.sum()) / max(1, y_train.sum())))
    scale_pw = float(min(params.get("scale_pos_cap", 8.0), pos_weight))
    model = XGBClassifier(
        n_estimators=int(params.get("n_estimators", 500)),
        max_depth=int(params.get("max_depth", 4)),
        learning_rate=float(params.get("learning_rate", 0.05)),
        min_child_weight=float(params.get("min_child_weight", 2)),
        subsample=float(params.get("subsample", 0.85)),
        colsample_bytree=float(params.get("colsample_bytree", 0.75)),
        colsample_bynode=float(params.get("colsample_bynode", 0.65)),
        reg_alpha=float(params.get("reg_alpha", 0.4)),
        reg_lambda=float(params.get("reg_lambda", 2.5)),
        scale_pos_weight=scale_pw,
        random_state=seed,
        eval_metric="aucpr",
        early_stopping_rounds=25,
        n_jobs=2,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=False,
    )
    evals = model.evals_result()
    tr_curve = evals["validation_0"]["aucpr"]
    va_curve = evals["validation_1"]["aucpr"]
    best_iter = int(model.best_iteration) if model.best_iteration is not None else len(va_curve) - 1

    # Downsample learning curve points cleanly (every 5-10 rounds + best_iter + end)
    step = max(1, len(va_curve) // 30)
    curve_pts = []
    seen = set()
    for idx in sorted(set(list(range(0, len(va_curve), step)) + [best_iter, len(va_curve) - 1])):
        if idx in seen or idx < 0 or idx >= len(va_curve):
            continue
        seen.add(idx)
        curve_pts.append(
            {
                "round": int(idx + 1),
                "train_aucpr": round(float(tr_curve[idx]), 4),
                "val_aucpr": round(float(va_curve[idx]), 4),
            }
        )
    return model, curve_pts, best_iter


def _per_typology_recall(
    test_df: pd.DataFrame,
    scores_map: dict[str, tuple[np.ndarray, float]],
) -> list[dict[str, Any]]:
    """Compute recall breakdown across each laundering typology present in Test."""
    pos_df = test_df[test_df["is_suspicious"] == 1]
    typologies = sorted(pos_df["typology"].unique().tolist())
    rows: list[dict[str, Any]] = []
    for typ in typologies:
        mask = (test_df["typology"] == typ).to_numpy()
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        entry: dict[str, Any] = {"typology": typ, "count": cnt}
        for model_name, (scores, thr) in scores_map.items():
            entry[f"{model_name}_recall"] = round(float((scores[mask] >= thr).mean()), 4)
        rows.append(entry)
    return rows


def _global_feature_importance(
    model: XGBClassifier,
    X_sample: pd.DataFrame,
    feature_names: list[str],
) -> list[dict[str, Any]]:
    """Return gain importance and mean |SHAP| per feature sorted descending."""
    gain_map = model.get_booster().get_score(importance_type="gain")
    if HAS_SHAP_PKG:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_sample[feature_names])
        if isinstance(sv, list):
            sv = sv[1]
        mean_abs_shap = np.mean(np.abs(np.asarray(sv, dtype=float)), axis=0)
    else:
        dmat = DMatrix(X_sample[feature_names])
        contribs = model.get_booster().predict(dmat, pred_contribs=True)[:, :-1]
        mean_abs_shap = np.mean(np.abs(contribs), axis=0)

    items = []
    for i, fname in enumerate(feature_names):
        items.append(
            {
                "feature": fname,
                "label": FEATURE_LABELS.get(fname, fname),
                "gain": round(float(gain_map.get(fname, 0.0)), 3),
                "mean_abs_shap": round(float(mean_abs_shap[i]), 4),
            }
        )
    items.sort(key=lambda x: x["mean_abs_shap"], reverse=True)
    return items


def train_and_persist_models(
    feat_df: pd.DataFrame | None = None,
    dataset_source: str | None = None,
    out_dir: Path = MODELS_STORE_DIR,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Run full chronological training, tuning, calibration, and artifact saving."""
    t_start = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    if feat_df is None:
        if has_ibm_amlsim_data():
            ds = load_ibm_hismall_dataset(seed=seed)
            dataset_source = "IBM AMLSim HI-Small (Sep 1-10, 2022)"
        else:
            ds = generate_aegis_dataset(seed=seed)
            dataset_source = "Synthetic AMLSim-compatible fallback (seed=42)"
        feat_df = compute_causal_transaction_features(ds.transactions)
    elif dataset_source is None:
        dataset_source = "Provided feature DataFrame"

    train_df = feat_df[feat_df["day_index"] <= TRAIN_END_DAY].copy()
    val_df = feat_df[(feat_df["day_index"] > TRAIN_END_DAY) & (feat_df["day_index"] <= VAL_END_DAY)].copy()
    test_df = feat_df[feat_df["day_index"] >= TEST_START_DAY].copy()

    y_train = train_df["is_suspicious"].to_numpy(dtype=int)
    y_val = val_df["is_suspicious"].to_numpy(dtype=int)
    y_test = test_df["is_suspicious"].to_numpy(dtype=int)

    # 1. Transparent rule baseline
    rule_val, _ = apply_rule_baseline(val_df)
    rule_test, _ = apply_rule_baseline(test_df)

    # 2. Train Champion candidate: xgb_tx_only (early-stopped on Val)
    t0 = time.perf_counter()
    tx_params = {"n_estimators": 400, "max_depth": 4, "learning_rate": 0.05, "colsample_bytree": 0.9, "colsample_bynode": 0.9, "reg_lambda": 2.0, "scale_pos_cap": 10.0}
    m_tx, curve_tx, iter_tx = _fit_xgb_early_stop(train_df[TX_ONLY_FEATURES], y_train, val_df[TX_ONLY_FEATURES], y_val, tx_params, seed=seed)
    tx_time = round(time.perf_counter() - t0, 2)
    tx_val_p = m_tx.predict_proba(val_df[TX_ONLY_FEATURES])[:, 1]
    tx_test_p = m_tx.predict_proba(test_df[TX_ONLY_FEATURES])[:, 1]
    tx_thr, tx_val_f1 = select_best_threshold_on_val(y_val, tx_val_p)

    # 3. Train Behavioral-only XGBoost (without graph topology, for direct upgrade tracking)
    t0 = time.perf_counter()
    beh_params = {"n_estimators": 500, "max_depth": 3, "learning_rate": 0.05, "colsample_bytree": 0.70, "colsample_bynode": 0.55, "reg_alpha": 0.4, "reg_lambda": 2.5, "scale_pos_cap": 8.0}
    m_beh, curve_beh, iter_beh = _fit_xgb_early_stop(train_df[BEH_NO_LOG_FEATURES], y_train, val_df[BEH_NO_LOG_FEATURES], y_val, beh_params, seed=seed)
    beh_time = round(time.perf_counter() - t0, 2)
    beh_val_p = m_beh.predict_proba(val_df[BEH_NO_LOG_FEATURES])[:, 1]
    beh_test_p = m_beh.predict_proba(test_df[BEH_NO_LOG_FEATURES])[:, 1]
    beh_thr, beh_val_f1 = select_best_threshold_on_val(y_val, beh_val_p)

    # 4. Hyperparameter Grid Search on Validation for xgb_full_graph (includes causal graph topology!)
    grid = [
        {"max_depth": 3, "learning_rate": 0.03, "colsample_bynode": 0.55, "reg_lambda": 2.0, "scale_pos_cap": 8.0},
        {"max_depth": 3, "learning_rate": 0.05, "colsample_bynode": 0.55, "reg_lambda": 2.5, "scale_pos_cap": 8.0},
        {"max_depth": 4, "learning_rate": 0.03, "colsample_bynode": 0.55, "reg_lambda": 2.0, "scale_pos_cap": 8.0},
        {"max_depth": 4, "learning_rate": 0.05, "colsample_bynode": 0.55, "reg_lambda": 5.0, "scale_pos_cap": 8.0},
        {"max_depth": 4, "learning_rate": 0.05, "colsample_bynode": 0.75, "reg_lambda": 2.0, "scale_pos_cap": 8.0},
        {"max_depth": 5, "learning_rate": 0.03, "colsample_bynode": 0.55, "reg_lambda": 5.0, "scale_pos_cap": 8.0},
        {"max_depth": 5, "learning_rate": 0.05, "colsample_bynode": 0.75, "reg_lambda": 5.0, "scale_pos_cap": 8.0},
        {"max_depth": 4, "learning_rate": 0.05, "colsample_bynode": 0.75, "reg_lambda": 2.0, "scale_pos_cap": 15.0},
    ]

    grid_results: list[dict[str, Any]] = []
    best_model: XGBClassifier | None = None
    best_params: dict[str, Any] = {}
    best_curve: list[dict[str, float]] = []
    best_iter = 0
    best_val_prauc = -1.0
    best_train_secs = 0.0

    X_tr_full = train_df[FULL_NO_LOG_FEATURES]
    X_va_full = val_df[FULL_NO_LOG_FEATURES]
    X_te_full = test_df[FULL_NO_LOG_FEATURES]

    for g_idx, cand in enumerate(grid, start=1):
        params = {"n_estimators": 600, "subsample": 0.85, "colsample_bytree": 0.75, "reg_alpha": 0.4, "min_child_weight": 2, **cand}
        t0 = time.perf_counter()
        m_c, curve_c, iter_c = _fit_xgb_early_stop(X_tr_full, y_train, X_va_full, y_val, params, seed=seed)
        secs = round(time.perf_counter() - t0, 2)
        val_p = m_c.predict_proba(X_va_full)[:, 1]
        val_prauc = float(average_precision_score(y_val, val_p))
        val_thr, val_f1 = select_best_threshold_on_val(y_val, val_p)
        grid_results.append(
            {
                "config_id": f"G{g_idx}",
                "params": cand,
                "best_iteration": iter_c,
                "train_seconds": secs,
                "val_pr_auc": round(val_prauc, 4),
                "val_best_f1": val_f1,
                "val_best_threshold": val_thr,
            }
        )
        if val_prauc > best_val_prauc:
            best_val_prauc = val_prauc
            best_model = m_c
            best_params = params
            best_curve = curve_c
            best_iter = iter_c
            best_train_secs = secs

    assert best_model is not None
    full_val_p = best_model.predict_proba(X_va_full)[:, 1]
    full_test_p = best_model.predict_proba(X_te_full)[:, 1]
    full_thr, full_val_f1 = select_best_threshold_on_val(y_val, full_val_p)

    # 5. Platt probability calibration strictly fit on Validation set
    platt_cal = fit_platt_calibrator(y_val, full_val_p)
    full_val_cal = apply_platt_calibrator(full_val_p, platt_cal)
    full_test_cal = apply_platt_calibrator(full_test_p, platt_cal)
    cal_thr, cal_val_f1 = select_best_threshold_on_val(y_val, full_val_cal)

    # 6. Tune hybrid blend alpha strictly on Validation set
    best_alpha = 1.0
    best_hyb_val_f1 = -1.0
    best_hyb_thr = full_thr
    hybrid_sweep = []
    for alpha in (0.65, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0):
        hyb_v = np.clip(alpha * full_val_cal + (1.0 - alpha) * rule_val, 0.0, 1.0)
        thr_v, f1_v = select_best_threshold_on_val(y_val, hyb_v)
        ap_v = float(average_precision_score(y_val, hyb_v))
        hybrid_sweep.append({"alpha_ml": alpha, "val_pr_auc": round(ap_v, 4), "val_f1": f1_v, "val_threshold": thr_v})
        if f1_v > best_hyb_val_f1 or (f1_v == best_hyb_val_f1 and alpha > best_alpha):
            best_hyb_val_f1 = f1_v
            best_alpha = alpha
            best_hyb_thr = thr_v

    hyb_test_p = np.clip(best_alpha * full_test_cal + (1.0 - best_alpha) * rule_test, 0.0, 1.0)

    # 7. Persist trained model JSON artifacts
    m_tx.save_model((out_dir / "xgb_tx_only.json").as_posix())
    m_beh.save_model((out_dir / "xgb_behavioral.json").as_posix())
    best_model.save_model((out_dir / "xgb_full_graph.json").as_posix())
    (out_dir / "platt_calibrator.json").write_text(json.dumps(platt_cal, indent=2), encoding="utf-8")

    # 8. Global feature importances & per-typology recall
    sample_n = min(1500, len(test_df))
    imp_sample = test_df.sample(n=sample_n, random_state=seed)
    feature_importances = _global_feature_importance(best_model, imp_sample, FULL_NO_LOG_FEATURES)

    typology_recall = _per_typology_recall(
        test_df,
        {
            "rule_baseline": (rule_test, 0.45),
            "xgb_tx_only": (tx_test_p, tx_thr),
            "xgb_behavioral": (beh_test_p, beh_thr),
            "xgb_full_graph": (full_test_p, full_thr),
            "xgb_full_calibrated": (full_test_cal, cal_thr),
        },
    )

    manifest = {
        "model_version": "aegis_xgb_full_graph_v2_calibrated",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "total_training_seconds": round(time.perf_counter() - t_start, 2),
        "dataset_source": dataset_source,
        "random_seed": seed,
        "split": {
            "train_days": f"1-{TRAIN_END_DAY + 1}",
            "val_days": f"{TRAIN_END_DAY + 2}-{VAL_END_DAY + 1}",
            "test_days": f"{TEST_START_DAY + 1}-{int(test_df['day_index'].max()) + 1}",
            "train_size": int(len(train_df)),
            "train_positives": int(y_train.sum()),
            "train_pos_rate_pct": round(float(y_train.mean() * 100), 3),
            "val_size": int(len(val_df)),
            "val_positives": int(y_val.sum()),
            "val_pos_rate_pct": round(float(y_val.mean() * 100), 3),
            "test_size": int(len(test_df)),
            "test_positives": int(y_test.sum()),
            "test_pos_rate_pct": round(float(y_test.mean() * 100), 3),
        },
        "feature_sets": {
            "xgb_tx_only": TX_ONLY_FEATURES,
            "xgb_behavioral": BEH_NO_LOG_FEATURES,
            "xgb_full_graph": FULL_NO_LOG_FEATURES,
        },
        "artifacts": {
            "xgb_tx_only": "models_store/xgb_tx_only.json",
            "xgb_behavioral": "models_store/xgb_behavioral.json",
            "xgb_full_graph": "models_store/xgb_full_graph.json",
            "platt_calibrator": "models_store/platt_calibrator.json",
        },
        "grid_search": grid_results,
        "best_config": {
            "params": best_params,
            "best_iteration": best_iter,
            "train_seconds": best_train_secs,
            "val_pr_auc": round(best_val_prauc, 4),
            "val_best_f1": full_val_f1,
            "val_best_threshold": full_thr,
            "calibrated_val_threshold": cal_thr,
            "hybrid_alpha_ml": best_alpha,
            "hybrid_val_threshold": best_hyb_thr,
        },
        "hybrid_blend_sweep": hybrid_sweep,
        "learning_curves": {
            "xgb_tx_only": curve_tx,
            "xgb_behavioral": curve_beh,
            "xgb_full_graph": best_curve,
        },
        "platt_calibrator": platt_cal,
        "validation_metrics": {
            "xgb_tx_only": compute_eval_metrics(y_val, tx_val_p, tx_thr),
            "xgb_behavioral": compute_eval_metrics(y_val, beh_val_p, beh_thr),
            "xgb_full_graph": compute_eval_metrics(y_val, full_val_p, full_thr),
            "xgb_full_calibrated": compute_eval_metrics(y_val, full_val_cal, cal_thr),
        },
        "test_metrics": {
            "rule_baseline": compute_eval_metrics(y_test, rule_test, 0.45),
            "xgb_tx_only": compute_eval_metrics(y_test, tx_test_p, tx_thr),
            "xgb_behavioral": compute_eval_metrics(y_test, beh_test_p, beh_thr),
            "xgb_full_graph": compute_eval_metrics(y_test, full_test_p, full_thr),
            "xgb_full_calibrated": compute_eval_metrics(y_test, full_test_cal, cal_thr),
            "aegis_hybrid": compute_eval_metrics(y_test, hyb_test_p, best_hyb_thr),
        },
        "training_meta": {
            "xgb_tx_only": {"best_iteration": iter_tx, "train_seconds": tx_time, "val_threshold": tx_thr},
            "xgb_behavioral": {"best_iteration": iter_beh, "train_seconds": beh_time, "val_threshold": beh_thr},
            "xgb_full_graph": {"best_iteration": best_iter, "train_seconds": best_train_secs, "val_threshold": full_thr},
        },
        "feature_importances": feature_importances,
        "per_typology_recall": typology_recall,
    }

    (out_dir / "training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    manifest = train_and_persist_models()
    print(f"Saved trained models & manifest to {MODELS_STORE_DIR} in {manifest['total_training_seconds']}s")
    print("Dataset:", manifest["dataset_source"])
    print("Best xgb_full_graph config:", manifest["best_config"])
    print("Test metrics:")
    for k, m in manifest["test_metrics"].items():
        print(
            f"  - {k:20s}: PR-AUC={m['pr_auc']:.4f} ROC-AUC={m['roc_auc']:.4f} "
            f"P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} "
            f"Brier={m['brier']:.5f} ECE={m['ece']:.5f} thr={m['threshold']:.2f}"
        )


if __name__ == "__main__":
    main()
