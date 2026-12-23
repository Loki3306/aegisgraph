"""Module 3: MONITOR — Level A Global Drift (PSI/KS) & Level B Graph-Aware Drift Attribution.

Primary proposed innovation of AegisGraph:
Instead of stopping at bank-wide average drift, MONITOR computes per-account behavioral
shifts Delta_{i,j}, aggregates account change scores D_i, identifies connected groups G
of coherently changing accounts, measures attribution share A_G and disproportionate
concentration lift C_G, decomposes internal subgroups, and retrieves the traceable
transaction evidence behind each ranked Network Change Report.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import precision_score, recall_score

from app.config import (
    BROAD_CHANGE_DIFFUSION_FRACTION,
    DRIFT_FEATURE_FLOORS,
    DRIFT_FEATURE_WEIGHTS,
    EPSILON,
    MIN_COHERENCE_COSINE,
    MIN_ELEVATED_CHANGE_SCORE,
    MIN_GROUP_SIZE,
    TX_RISK_THRESHOLD,
    WINDOWS,
)
from app.services.features import compute_account_window_features

BEHAVIORAL_KEYS = list(DRIFT_FEATURE_WEIGHTS.keys())
COHERENCE_KEYS = ["tx_frequency", "unique_beneficiaries", "new_beneficiary_ratio", "rapid_onward_ratio"]

GLOBAL_FEATURE_LABELS = {
    "amount": "Transaction Amount (INR)",
    "tx_frequency": "Account Daily Frequency",
    "new_beneficiary_ratio": "New-Beneficiary Ratio",
    "rapid_onward_ratio": "Rapid Onward-Transfer Ratio",
    "alert_rate": "Detector Alert Rate",
}

ACCOUNT_FEATURE_LABELS = {
    "tx_frequency": "outgoing/incoming transaction frequency",
    "mean_amount": "average transaction amount",
    "unique_beneficiaries": "unique beneficiary count",
    "new_beneficiary_ratio": "newly observed beneficiary activity",
    "inflow_outflow_shift": "inflow/outflow balance shift",
    "rapid_onward_ratio": "rapid onward transfers (<=2h)",
    "counterparty_concentration": "counterparty concentration",
}


def compute_psi(ref_vals: np.ndarray, cur_vals: np.ndarray, bins: int = 12) -> tuple[float, list[float], list[float], list[float]]:
    """Compute Population Stability Index (PSI) and aligned histogram densities."""
    ref = np.asarray(ref_vals, dtype=float)
    cur = np.asarray(cur_vals, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0, [], [], []

    lo = float(min(np.percentile(ref, 1), np.percentile(cur, 1)))
    hi = float(max(np.percentile(ref, 99), np.percentile(cur, 99)))
    if hi <= lo:
        hi = lo + 1.0

    # Equal-width edges for clear visual histogram overlay
    edges = np.linspace(lo, hi, bins + 1)
    ref_clipped = np.clip(ref, lo, hi)
    cur_clipped = np.clip(cur, lo, hi)

    ref_hist, _ = np.histogram(ref_clipped, bins=edges)
    cur_hist, _ = np.histogram(cur_clipped, bins=edges)

    ref_pct = (ref_hist + 0.5) / (ref_hist.sum() + 0.5 * bins)
    cur_pct = (cur_hist + 0.5) / (cur_hist.sum() + 0.5 * bins)

    # Banking-standard PSI: compute over reference quantile bins (handles heavy-tailed amounts)
    q_edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, bins + 1)))
    if len(q_edges) >= 3:
        q_edges[0] = -np.inf
        q_edges[-1] = np.inf
        rq_hist, _ = np.histogram(ref, bins=q_edges)
        cq_hist, _ = np.histogram(cur, bins=q_edges)
        rq_pct = (rq_hist + 0.5) / (rq_hist.sum() + 0.5 * len(rq_hist))
        cq_pct = (cq_hist + 0.5) / (cq_hist.sum() + 0.5 * len(cq_hist))
        psi = float(np.sum((cq_pct - rq_pct) * np.log(cq_pct / rq_pct)))
    else:
        psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    centers = [round(float(0.5 * (edges[i] + edges[i + 1])), 3) for i in range(bins)]
    ref_dens = [round(float(x), 4) for x in ref_pct]
    cur_dens = [round(float(x), 4) for x in cur_pct]
    return round(max(0.0, psi), 4), centers, ref_dens, cur_dens


def _severity_from_psi_ks(psi: float, ks_stat: float) -> str:
    if psi >= 0.25 or ks_stat >= 0.22:
        return "high"
    if psi >= 0.10 or ks_stat >= 0.10:
        return "moderate"
    return "stable"


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < EPSILON or nb < EPSILON:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _decompose_subgroups(sub_g: nx.Graph) -> list[list[str]]:
    """Decompose a connected group into cohesive internal subgroups when bridged cleanly."""
    if len(sub_g) < 6 or sub_g.number_of_edges() == 0:
        return [sorted(sub_g.nodes())]
    best_parts: list[set[str]] = [set(sub_g.nodes())]
    best_mod = -1.0

    # Evaluate Kernighan-Lin bisection (effective on balanced 2-subgroup laundering rings)
    try:
        kl_parts = nx.community.kernighan_lin_bisection(sub_g, seed=42)
        if all(len(p) >= 2 for p in kl_parts):
            mod = nx.community.modularity(sub_g, kl_parts)
            if mod >= 0.14 and mod > best_mod:
                best_mod = mod
                best_parts = [set(p) for p in kl_parts]
    except Exception:
        pass

    # Also evaluate Girvan-Newman edge-betweenness splits
    try:
        comp_gen = nx.community.girvan_newman(sub_g)
        for _ in range(min(3, len(sub_g) - 1)):
            parts = tuple(next(comp_gen))
            if len(parts) > 3:
                break
            if all(len(p) >= 2 for p in parts):
                mod = nx.community.modularity(sub_g, parts)
                if mod >= 0.14 and mod > best_mod:
                    best_mod = mod
                    best_parts = [set(p) for p in parts]
    except StopIteration:
        pass

    return [sorted(p) for p in sorted(best_parts, key=lambda s: sorted(s)[0])]


@dataclass
class DriftAttributionConfig:
    """Configurable knobs for Graph-Aware Drift Attribution component & sensitivity ablations."""

    min_elevated_score: float = MIN_ELEVATED_CHANGE_SCORE
    use_coherence_filter: bool = True
    min_coherence_cosine: float = MIN_COHERENCE_COSINE
    use_originator_recovery: bool = True
    use_variance_floors: bool = True
    use_low_activity_damping: bool = True
    use_typology_filter: bool = True
    min_group_size: int = MIN_GROUP_SIZE
    feature_weights: dict[str, float] | None = None
    compute_subgroups: bool = True


@dataclass
class DriftWindowCache:
    """Precomputed window tables so running 20+ ablation/sweep configs takes seconds."""

    current_window_key: str
    reference_window_key: str
    ref_tx: pd.DataFrame
    cur_tx: pd.DataFrame
    ref_h1: pd.DataFrame
    ref_h2: pd.DataFrame
    ref_base: pd.DataFrame
    cur_acct: pd.DataFrame
    cur_active_ids: list[str]
    all_acct_ids: list[str]
    pop_std: dict[str, float]
    observed_graph: nx.Graph
    new_ben_senders: dict[str, set[str]]
    accounts_meta: dict[str, dict[str, Any]]
    customers_meta: dict[str, dict[str, Any]]


@dataclass
class MonitorWindowResult:
    response: dict[str, Any]
    account_change_scores: dict[str, float]
    account_report_map: dict[str, str]
    elevated_accounts: set[str]
    delta_df: pd.DataFrame


def prepare_drift_window_cache(
    scored_df: pd.DataFrame,
    accounts_meta: dict[str, dict[str, Any]],
    customers_meta: dict[str, dict[str, Any]],
    current_window_key: str = "scenario_b",
    reference_window_key: str = "reference",
) -> DriftWindowCache:
    """Precompute equal-horizon reference/current account vectors and transfer graph once."""
    ref_cfg = WINDOWS[reference_window_key]
    cur_cfg = WINDOWS[current_window_key]

    ref_tx = scored_df[(scored_df["day_index"] >= ref_cfg["start_day"]) & (scored_df["day_index"] <= ref_cfg["end_day"])]
    if current_window_key == "scenario_a":
        w_df = scored_df[(scored_df["day_index"] >= cur_cfg["start_day"]) & (scored_df["day_index"] <= cur_cfg["end_day"])]
        cur_tx = w_df[w_df["window_tag"] == "scenario_a"] if (w_df["window_tag"] == "scenario_a").any() else w_df
    else:
        cur_tx = scored_df[(scored_df["day_index"] >= cur_cfg["start_day"]) & (scored_df["day_index"] <= cur_cfg["end_day"])]
    prior_to_cur = scored_df[scored_df["day_index"] < cur_cfg["start_day"]]

    all_acct_ids = sorted(accounts_meta.keys())
    mid_day = (ref_cfg["start_day"] + ref_cfg["end_day"]) // 2
    ref_h1 = compute_account_window_features(
        scored_df, ref_cfg["start_day"], mid_day, prior_tx_df=None, all_account_ids=all_acct_ids
    ).set_index("account_id")
    ref_h2 = compute_account_window_features(
        scored_df, mid_day + 1, ref_cfg["end_day"],
        prior_tx_df=scored_df[scored_df["day_index"] <= mid_day],
        all_account_ids=all_acct_ids,
    ).set_index("account_id")
    cur_acct = compute_account_window_features(
        pd.concat([prior_to_cur, cur_tx], ignore_index=True),
        cur_cfg["start_day"],
        cur_cfg["end_day"],
        prior_tx_df=prior_to_cur,
        all_account_ids=all_acct_ids,
    ).set_index("account_id")

    h1_span = max(1, mid_day - ref_cfg["start_day"] + 1)
    h2_span = max(1, ref_cfg["end_day"] - mid_day)
    cur_span = max(1, cur_cfg["end_day"] - cur_cfg["start_day"] + 1)
    h1_scale = cur_span / h1_span
    h2_scale = cur_span / h2_span

    ref_base = ref_h2.copy()
    for stable_col in ("tx_frequency", "mean_amount", "inflow_outflow_shift", "rapid_onward_ratio", "counterparty_concentration"):
        ref_base[stable_col] = 0.5 * (ref_h1[stable_col] + ref_h2[stable_col])
    ref_base["unique_beneficiaries"] = 0.5 * (ref_h1["unique_beneficiaries"] * h1_scale + ref_h2["unique_beneficiaries"] * h2_scale)

    pop_std: dict[str, float] = {}
    for k in BEHAVIORAL_KEYS:
        vals = ref_base[k].to_numpy(dtype=float)
        mad = float(np.median(np.abs(vals - np.median(vals)))) * 1.4826
        std = float(np.std(vals))
        pop_std[k] = max(std, mad, DRIFT_FEATURE_FLOORS[k])

    observed_graph = nx.Graph()
    cur_acc_txs = cur_tx[cur_tx["receiver_type"] == "account"]
    for row in cur_acc_txs.itertuples(index=False):
        u, v = row.sender_account_id, row.receiver_id
        if u in accounts_meta and v in accounts_meta and u != v and not observed_graph.has_edge(u, v):
            observed_graph.add_edge(u, v, edge_kind="transfer", weight=1)

    new_ben_senders: dict[str, set[str]] = defaultdict(set)
    prior_bens = set(zip(prior_to_cur["sender_account_id"], prior_to_cur["receiver_id"]))
    for row in cur_tx[cur_tx["receiver_type"] == "beneficiary"].itertuples(index=False):
        if (row.sender_account_id, row.receiver_id) not in prior_bens:
            new_ben_senders[row.receiver_id].add(row.sender_account_id)

    cur_active_ids = cur_acct[cur_acct["tx_count"] > 0].index.tolist()
    return DriftWindowCache(
        current_window_key=current_window_key,
        reference_window_key=reference_window_key,
        ref_tx=ref_tx,
        cur_tx=cur_tx,
        ref_h1=ref_h1,
        ref_h2=ref_h2,
        ref_base=ref_base,
        cur_acct=cur_acct,
        cur_active_ids=cur_active_ids,
        all_acct_ids=all_acct_ids,
        pop_std=pop_std,
        observed_graph=observed_graph,
        new_ben_senders=new_ben_senders,
        accounts_meta=accounts_meta,
        customers_meta=customers_meta,
    )


def run_attribution_from_cache(
    cache: DriftWindowCache,
    config: DriftAttributionConfig | None = None,
) -> dict[str, Any]:
    """Fast Level-B Graph-Aware Drift Attribution runner on precomputed window tables."""
    cfg = config or DriftAttributionConfig()
    weights = cfg.feature_weights if cfg.feature_weights is not None else DRIFT_FEATURE_WEIGHTS

    cur_acct = cache.cur_acct
    ref_base = cache.ref_base
    ref_h1 = cache.ref_h1
    ref_h2 = cache.ref_h2
    cur_active_set = set(cache.cur_active_ids)

    # Vectorized computation of Delta_{i,j} and D_i over active accounts
    active_idx = cache.cur_active_ids
    cur_mat = cur_acct.loc[active_idx, BEHAVIORAL_KEYS].to_numpy(dtype=float)
    ref_mat = ref_base.loc[active_idx, BEHAVIORAL_KEYS].to_numpy(dtype=float)
    h1_mat = ref_h1.loc[active_idx, BEHAVIORAL_KEYS].to_numpy(dtype=float)
    h2_mat = ref_h2.loc[active_idx, BEHAVIORAL_KEYS].to_numpy(dtype=float)
    tx_cnt_arr = cur_acct.loc[active_idx, "tx_count"].to_numpy(dtype=float)

    acc_std_mat = 0.5 * np.abs(h1_mat - h2_mat)
    if cfg.use_variance_floors:
        floor_vec = np.array([max(cache.pop_std[k] * 0.65, DRIFT_FEATURE_FLOORS[k]) for k in BEHAVIORAL_KEYS], dtype=float)
        sigma_mat = np.maximum(acc_std_mat, floor_vec)
    else:
        sigma_mat = np.maximum(acc_std_mat, 1e-3)

    delta_mat = np.clip((cur_mat - ref_mat) / (sigma_mat + EPSILON), -8.0, 8.0)

    w_vec = np.array([weights.get(k, 0.0) for k in BEHAVIORAL_KEYS], dtype=float)
    directional_mask = np.array([k in COHERENCE_KEYS for k in BEHAVIORAL_KEYS], dtype=bool)
    mag_mat = np.where(directional_mask, np.maximum(0.0, delta_mat), np.abs(delta_mat))
    d_arr = mag_mat @ w_vec
    if cfg.use_low_activity_damping:
        d_arr = np.where(tx_cnt_arr < 2, d_arr * 0.45, d_arr)

    account_change_scores: dict[str, float] = {aid: float(d_arr[i]) for i, aid in enumerate(active_idx)}
    acct_row_idx = {aid: i for i, aid in enumerate(active_idx)}
    coh_col_idx = [BEHAVIORAL_KEYS.index(k) for k in COHERENCE_KEYS]
    new_ben_col = BEHAVIORAL_KEYS.index("new_beneficiary_ratio")
    rapid_col = BEHAVIORAL_KEYS.index("rapid_onward_ratio")
    amt_col = BEHAVIORAL_KEYS.index("mean_amount")

    elevated_accounts = {aid for aid in active_idx if account_change_scores[aid] >= cfg.min_elevated_score}

    coh_graph = nx.Graph()
    for aid in elevated_accounts:
        coh_graph.add_node(aid)

    for u, v in cache.observed_graph.edges():
        if u in elevated_accounts and v in elevated_accounts:
            if not cfg.use_coherence_filter:
                coh_graph.add_edge(u, v)
            else:
                vu = np.maximum(0.0, delta_mat[acct_row_idx[u], coh_col_idx])
                vv = np.maximum(0.0, delta_mat[acct_row_idx[v], coh_col_idx])
                if _cosine(vu, vv) >= cfg.min_coherence_cosine:
                    coh_graph.add_edge(u, v)

    for _ben_id, senders in cache.new_ben_senders.items():
        elev_senders = sorted(s for s in senders if s in elevated_accounts)
        for i in range(len(elev_senders)):
            for j in range(i + 1, len(elev_senders)):
                u, v = elev_senders[i], elev_senders[j]
                if not coh_graph.has_edge(u, v):
                    if not cfg.use_coherence_filter:
                        coh_graph.add_edge(u, v)
                    else:
                        vu = np.maximum(0.0, delta_mat[acct_row_idx[u], coh_col_idx])
                        vv = np.maximum(0.0, delta_mat[acct_row_idx[v], coh_col_idx])
                        if _cosine(vu, vv) >= cfg.min_coherence_cosine + 0.10:
                            coh_graph.add_edge(u, v)

    cur_tx = cache.cur_tx
    total_D = float(d_arr.sum()) + EPSILON
    n_total_active = max(1, len(active_idx))

    groups_flagged: list[dict[str, Any]] = []
    for comp in nx.connected_components(coh_graph):
        if len(comp) < cfg.min_group_size:
            continue
        seed_members = set(comp)
        expanded = set(seed_members)
        if cfg.use_originator_recovery:
            # Inspect only 1-hop neighbors of seed members for speed
            nbrs: set[str] = set()
            for s in seed_members:
                if s in cache.observed_graph:
                    nbrs.update(cache.observed_graph.neighbors(s))
            for nbr_node in nbrs:
                if nbr_node in expanded or nbr_node not in cur_active_set:
                    continue
                if account_change_scores.get(nbr_node, 0.0) < 0.58:
                    continue
                idx_n = acct_row_idx[nbr_node]
                if delta_mat[idx_n, new_ben_col] >= 0.5 or delta_mat[idx_n, amt_col] >= 1.5:
                    expanded.add(nbr_node)

        members = sorted(expanded)
        member_set = set(members)
        group_D = float(sum(account_change_scores.get(m, 0.0) for m in members))
        attr_share = group_D / total_D
        conc_lift = attr_share / max(len(members) / n_total_active, EPSILON)

        internal_txs = cur_tx[
            (cur_tx["sender_account_id"].isin(member_set)) & (cur_tx["receiver_id"].isin(member_set))
        ]
        new_ben_txs = cur_tx[
            (cur_tx["sender_account_id"].isin(member_set))
            & (~cur_tx["receiver_id"].isin(member_set))
            & (cur_tx["is_new_beneficiary"] == 1)
        ]
        support_ids = list(set(internal_txs["id"].tolist()) | set(new_ben_txs["id"].tolist()))
        new_ben_ids = sorted(new_ben_txs["receiver_id"].unique().tolist())

        mean_new_ben_delta = float(np.mean([delta_mat[acct_row_idx[m], new_ben_col] for m in members if m in acct_row_idx]))
        mean_rapid_delta = float(np.mean([delta_mat[acct_row_idx[m], rapid_col] for m in members if m in acct_row_idx]))
        if cfg.use_typology_filter:
            is_typology_like = (mean_new_ben_delta >= 1.0 or len(new_ben_ids) >= 2) and mean_rapid_delta >= 1.0
        else:
            is_typology_like = True

        if is_typology_like:
            groups_flagged.append(
                {
                    "account_ids": members,
                    "transaction_ids": support_ids,
                    "new_ben_ids": new_ben_ids,
                    "attribution_share": round(attr_share, 4),
                    "concentration_lift": round(conc_lift, 2),
                    "mean_change_score": round(group_D / len(members), 3),
                }
            )

    return {
        "elevated_accounts": elevated_accounts,
        "elevated_count": len(elevated_accounts),
        "total_active_accounts": n_total_active,
        "account_change_scores": account_change_scores,
        "groups_flagged": groups_flagged,
    }


def run_drift_monitoring(
    scored_df: pd.DataFrame,
    accounts_meta: dict[str, dict[str, Any]],
    customers_meta: dict[str, dict[str, Any]],
    entity_links: list[dict[str, Any]],
    current_window_key: str = "scenario_b",
    reference_window_key: str = "reference",
    config: DriftAttributionConfig | None = None,
) -> MonitorWindowResult:
    """Run Level A global drift + Level B Graph-Aware Drift Attribution for a time window pair."""
    cfg = config or DriftAttributionConfig()
    active_weights = cfg.feature_weights if cfg.feature_weights is not None else DRIFT_FEATURE_WEIGHTS

    ref_cfg = WINDOWS[reference_window_key]
    cur_cfg = WINDOWS[current_window_key]

    ref_tx = scored_df[(scored_df["day_index"] >= ref_cfg["start_day"]) & (scored_df["day_index"] <= ref_cfg["end_day"])]
    if current_window_key == "scenario_a":
        w_df = scored_df[(scored_df["day_index"] >= cur_cfg["start_day"]) & (scored_df["day_index"] <= cur_cfg["end_day"])]
        cur_tx = w_df[w_df["window_tag"] == "scenario_a"] if (w_df["window_tag"] == "scenario_a").any() else w_df
    else:
        cur_tx = scored_df[(scored_df["day_index"] >= cur_cfg["start_day"]) & (scored_df["day_index"] <= cur_cfg["end_day"])]
    prior_to_cur = scored_df[scored_df["day_index"] < cur_cfg["start_day"]]

    all_acct_ids = sorted(accounts_meta.keys())

    # --- STEP A: Account-level behavioral vectors for reference & current ---
    mid_day = (ref_cfg["start_day"] + ref_cfg["end_day"]) // 2
    ref_full = compute_account_window_features(
        scored_df, ref_cfg["start_day"], ref_cfg["end_day"], prior_tx_df=None, all_account_ids=all_acct_ids
    ).set_index("account_id")
    ref_h1 = compute_account_window_features(
        scored_df, ref_cfg["start_day"], mid_day, prior_tx_df=None, all_account_ids=all_acct_ids
    ).set_index("account_id")
    ref_h2 = compute_account_window_features(
        scored_df, mid_day + 1, ref_cfg["end_day"],
        prior_tx_df=scored_df[scored_df["day_index"] <= mid_day],
        all_account_ids=all_acct_ids,
    ).set_index("account_id")
    cur_acct = compute_account_window_features(
        pd.concat([prior_to_cur, cur_tx], ignore_index=True),
        cur_cfg["start_day"],
        cur_cfg["end_day"],
        prior_tx_df=prior_to_cur,
        all_account_ids=all_acct_ids,
    ).set_index("account_id")

    h1_span = max(1, mid_day - ref_cfg["start_day"] + 1)
    h2_span = max(1, ref_cfg["end_day"] - mid_day)
    cur_span = max(1, cur_cfg["end_day"] - cur_cfg["start_day"] + 1)
    h1_scale = cur_span / h1_span
    h2_scale = cur_span / h2_span

    ref_base = ref_h2.copy()
    for stable_col in ("tx_frequency", "mean_amount", "inflow_outflow_shift", "rapid_onward_ratio", "counterparty_concentration"):
        ref_base[stable_col] = 0.5 * (ref_h1[stable_col] + ref_h2[stable_col])
    ref_base["unique_beneficiaries"] = 0.5 * (ref_h1["unique_beneficiaries"] * h1_scale + ref_h2["unique_beneficiaries"] * h2_scale)

    # Population robust reference dispersion per feature (computed on 15d baseline)
    pop_std: dict[str, float] = {}
    for k in BEHAVIORAL_KEYS:
        vals = ref_base[k].to_numpy(dtype=float)
        mad = float(np.median(np.abs(vals - np.median(vals)))) * 1.4826
        std = float(np.std(vals))
        pop_std[k] = max(std, mad, DRIFT_FEATURE_FLOORS[k])

    # --- LEVEL A: Conventional Global Drift Monitoring (PSI + KS) ---
    global_metrics: list[dict[str, Any]] = []

    def add_global_metric(
        feat_key: str,
        ref_vals: np.ndarray,
        cur_vals: np.ndarray,
        signal_type: str,
        limitation: str,
        bins: int = 12,
    ) -> None:
        psi, centers, ref_d, cur_d = compute_psi(ref_vals, cur_vals, bins=bins)
        ks_res = ks_2samp(ref_vals, cur_vals) if (len(ref_vals) > 0 and len(cur_vals) > 0) else None
        ks_stat = round(float(ks_res.statistic), 4) if ks_res else 0.0
        ks_p = float(ks_res.pvalue) if ks_res else 1.0
        r_mean = float(np.mean(ref_vals)) if len(ref_vals) > 0 else 0.0
        c_mean = float(np.mean(cur_vals)) if len(cur_vals) > 0 else 0.0
        r_med = float(np.median(ref_vals)) if len(ref_vals) > 0 else 0.0
        c_med = float(np.median(cur_vals)) if len(cur_vals) > 0 else 0.0
        pct_chg = ((c_mean - r_mean) / max(abs(r_mean), EPSILON)) * 100.0 if r_mean != 0 else 0.0
        global_metrics.append(
            {
                "feature": feat_key,
                "label": GLOBAL_FEATURE_LABELS[feat_key],
                "signal_type": signal_type,
                "reference_mean": round(r_mean, 4),
                "current_mean": round(c_mean, 4),
                "reference_median": round(r_med, 4),
                "current_median": round(c_med, 4),
                "pct_change": round(pct_chg, 2),
                "psi": psi,
                "ks_stat": ks_stat,
                "ks_pvalue": round(ks_p, 6),
                "severity": _severity_from_psi_ks(psi, ks_stat),
                "histogram_bins": centers,
                "reference_density": ref_d,
                "current_density": cur_d,
                "limitation_note": limitation,
            }
        )

    add_global_metric(
        "amount",
        ref_tx["amount"].to_numpy(dtype=float),
        cur_tx["amount"].to_numpy(dtype=float),
        "data_drift_signal",
        "Data-drift signal only: festive/seasonal spending or inflation shifts amount distributions without implying fraud.",
    )
    ref_active = ref_full[ref_full["tx_count"] > 0]
    cur_active = cur_acct[cur_acct["tx_count"] > 0]
    add_global_metric(
        "tx_frequency",
        ref_active["tx_frequency"].to_numpy(dtype=float),
        cur_active["tx_frequency"].to_numpy(dtype=float),
        "data_drift_signal",
        "Global frequency averages mask whether volume rose across many legitimate customers or inside a small ring.",
    )
    add_global_metric(
        "new_beneficiary_ratio",
        ref_h2[ref_h2["tx_count"] > 0]["new_beneficiary_ratio"].to_numpy(dtype=float),
        cur_active["new_beneficiary_ratio"].to_numpy(dtype=float),
        "data_drift_signal",
        "New accounts or product onboarding also raise new-beneficiary ratios; inspect graph concentration.",
        bins=8,
    )
    add_global_metric(
        "rapid_onward_ratio",
        ref_active["rapid_onward_ratio"].to_numpy(dtype=float),
        cur_active["rapid_onward_ratio"].to_numpy(dtype=float),
        "data_drift_signal",
        "Small mule pass-through clusters barely move the bank-wide average rapid-onward ratio.",
        bins=8,
    )
    ref_daily_alert = ref_tx.groupby("day_index")["risk_score"].apply(lambda s: float((s >= TX_RISK_THRESHOLD).mean())).to_numpy()
    cur_daily_alert = cur_tx.groupby("day_index")["risk_score"].apply(lambda s: float((s >= TX_RISK_THRESHOLD).mean())).to_numpy()
    add_global_metric(
        "alert_rate",
        ref_daily_alert,
        cur_daily_alert,
        "alert_rate_signal",
        "Alert rate shift measures detector output change, not confirmed concept drift until labels mature.",
        bins=8,
    )

    # Performance change (mature labels only — simulate cutoff at end of current window)
    cutoff_ts = cur_tx["timestamp"].max() if len(cur_tx) > 0 else None
    ref_pred = (ref_tx["risk_score"].to_numpy() >= TX_RISK_THRESHOLD).astype(int)
    ref_true = ref_tx["is_suspicious"].to_numpy(dtype=int)
    cur_pred = (cur_tx["risk_score"].to_numpy() >= TX_RISK_THRESHOLD).astype(int)
    cur_true = cur_tx["is_suspicious"].to_numpy(dtype=int)
    if cutoff_ts is not None and "label_available_at" in cur_tx.columns:
        mature_mask = (cur_tx["label_available_at"] <= cutoff_ts).to_numpy()
    else:
        mature_mask = np.ones(len(cur_tx), dtype=bool)
    performance_comparison = {
        "signal_type": "performance_change_mature_only",
        "reference_precision": round(float(precision_score(ref_true, ref_pred, zero_division=0)), 4),
        "reference_recall": round(float(recall_score(ref_true, ref_pred, zero_division=0)), 4),
        "current_mature_precision": round(float(precision_score(cur_true[mature_mask], cur_pred[mature_mask], zero_division=0)), 4) if mature_mask.sum() > 0 else None,
        "current_mature_recall": round(float(recall_score(cur_true[mature_mask], cur_pred[mature_mask], zero_division=0)), 4) if mature_mask.sum() > 0 else None,
        "current_mature_count": int(mature_mask.sum()),
        "current_pending_count": int((~mature_mask).sum()),
        "note": (
            "Performance metrics are restricted to labels that matured by the window end. "
            "Pending cases must not be treated as negatives."
        ),
    }

    # --- STEP B & C: Standardized account-level behavioural change Delta_{i,j} and score D_i ---
    delta_rows: list[dict[str, Any]] = []
    delta_pos_vecs: dict[str, np.ndarray] = {}
    delta_dicts: dict[str, dict[str, float]] = {}
    account_change_scores: dict[str, float] = {}

    for aid in all_acct_ids:
        cur_row = cur_acct.loc[aid]
        if cur_row["tx_count"] == 0:
            account_change_scores[aid] = 0.0
            delta_dicts[aid] = {k: 0.0 for k in BEHAVIORAL_KEYS}
            delta_pos_vecs[aid] = np.zeros(len(COHERENCE_KEYS), dtype=float)
            continue

        ref_row = ref_base.loc[aid]
        h1_row = ref_h1.loc[aid]
        h2_row = ref_h2.loc[aid]

        d_map: dict[str, float] = {}
        d_score = 0.0
        for k in BEHAVIORAL_KEYS:
            mu_ref = float(ref_row[k])
            # Robust per-account dispersion bounded below by population floor to prevent div-by-0 explosions
            acc_std = float(np.std([float(h1_row[k]), float(h2_row[k])]))
            if cfg.use_variance_floors:
                sigma_ref = max(acc_std, pop_std[k] * 0.65, DRIFT_FEATURE_FLOORS[k])
            else:
                sigma_ref = max(acc_std, 1e-3)
            delta = (float(cur_row[k]) - mu_ref) / (sigma_ref + EPSILON)
            delta = float(np.clip(delta, -8.0, 8.0))
            d_map[k] = round(delta, 3)

            # Weight upward behavioral anomalies fully; penalize extreme decreases gently
            mag = max(0.0, delta) if k in ("new_beneficiary_ratio", "rapid_onward_ratio", "tx_frequency", "unique_beneficiaries") else abs(delta)
            d_score += active_weights.get(k, 0.0) * mag

        # Require minimum current-window activity to reduce single-tx variance noise
        if cfg.use_low_activity_damping and cur_row["tx_count"] < 2:
            d_score *= 0.45

        d_score = round(float(d_score), 4)
        account_change_scores[aid] = d_score
        delta_dicts[aid] = d_map
        delta_pos_vecs[aid] = np.array([max(0.0, d_map[k]) for k in COHERENCE_KEYS], dtype=float)

        delta_rows.append(
            {
                "account_id": aid,
                "change_score": d_score,
                "tx_count_current": int(cur_row["tx_count"]),
                "new_beneficiaries_count": int(cur_row["new_beneficiaries_count"]),
                "rapid_onward_count": int(cur_row["rapid_onward_count"]),
                **{f"delta_{k}": d_map[k] for k in BEHAVIORAL_KEYS},
            }
        )

    delta_df = pd.DataFrame(delta_rows)
    total_D = float(sum(account_change_scores.values())) + EPSILON

    # Account change histogram/scatter summary for frontend chart
    active_scores = [account_change_scores[aid] for aid in cur_active.index]
    elevated_accounts = {
        aid for aid in cur_active.index
        if account_change_scores[aid] >= cfg.min_elevated_score
    }
    # Diffusion metric: fraction of active accounts experiencing noticeable amount or frequency shift
    diffusion_hits = 0
    for aid in cur_active.index:
        dm = delta_dicts[aid]
        if dm["mean_amount"] >= 0.75 or dm["tx_frequency"] >= 0.85 or account_change_scores[aid] >= 1.2:
            diffusion_hits += 1
    diffusion_fraction = float(diffusion_hits / max(1, len(cur_active)))

    # --- STEP D: Connected-group attribution with behavioral coherence requirement ---
    # Build observed undirected transfer graph over current window (plus shared-device corroboration)
    observed_graph = nx.Graph()
    cur_acc_txs = cur_tx[cur_tx["receiver_type"] == "account"]
    edge_tx_map: dict[tuple[str, str], list[str]] = defaultdict(list)

    for row in cur_acc_txs.itertuples(index=False):
        u, v = row.sender_account_id, row.receiver_id
        if u in accounts_meta and v in accounts_meta and u != v:
            key = (u, v) if u < v else (v, u)
            edge_tx_map[key].append(row.id)
            if not observed_graph.has_edge(u, v):
                observed_graph.add_edge(u, v, edge_kind="transfer", weight=1)

    # Also allow connecting elevated accounts via shared beneficiary ONLY if both transferred to
    # a newly observed external beneficiary in the current window
    new_ben_senders: dict[str, set[str]] = defaultdict(set)
    prior_bens = set(zip(prior_to_cur["sender_account_id"], prior_to_cur["receiver_id"]))
    for row in cur_tx[cur_tx["receiver_type"] == "beneficiary"].itertuples(index=False):
        if (row.sender_account_id, row.receiver_id) not in prior_bens:
            new_ben_senders[row.receiver_id].add(row.sender_account_id)

    # Add shared-device links only for elevated accounts (as corroboration, never sole reason)
    dev_to_accts: dict[str, list[str]] = defaultdict(list)
    for lk in entity_links:
        if lk["relation_type"] == "uses_device" and lk["source_id"] in elevated_accounts:
            dev_to_accts[lk["target_id"]].append(lk["source_id"])

    # Induce coherence-filtered graph among elevated accounts!
    coh_graph = nx.Graph()
    for aid in elevated_accounts:
        coh_graph.add_node(aid, change_score=account_change_scores[aid])

    for u, v in observed_graph.edges():
        if u in elevated_accounts and v in elevated_accounts:
            if not cfg.use_coherence_filter:
                coh_graph.add_edge(u, v, coherence=1.0, via="transfer")
            else:
                sim = _cosine(delta_pos_vecs[u], delta_pos_vecs[v])
                if sim >= cfg.min_coherence_cosine:
                    coh_graph.add_edge(u, v, coherence=round(sim, 3), via="transfer")

    # Add shared newly-observed beneficiary co-transfer edges if both are elevated & coherent
    for ben_id, senders in new_ben_senders.items():
        elev_senders = sorted(s for s in senders if s in elevated_accounts)
        for i in range(len(elev_senders)):
            for j in range(i + 1, len(elev_senders)):
                u, v = elev_senders[i], elev_senders[j]
                if not coh_graph.has_edge(u, v):
                    if not cfg.use_coherence_filter:
                        coh_graph.add_edge(u, v, coherence=1.0, via=f"shared_new_ben:{ben_id}")
                    else:
                        sim = _cosine(delta_pos_vecs[u], delta_pos_vecs[v])
                        if sim >= cfg.min_coherence_cosine + 0.10:
                            coh_graph.add_edge(u, v, coherence=round(sim, 3), via=f"shared_new_ben:{ben_id}")

    # Collect candidate groups (with 1-hop originator/bridge recovery for pure senders
    # feeding directly into an elevated coherent component with non-trivial shift D_i >= 0.58)
    candidate_groups: list[dict[str, Any]] = []
    n_total_active = max(1, len(cur_active))
    for comp in nx.connected_components(coh_graph):
        if len(comp) < cfg.min_group_size:
            continue
        seed_members = set(comp)
        expanded = set(seed_members)
        if cfg.use_originator_recovery:
            for nbr_node in list(observed_graph.nodes()):
                if nbr_node in expanded:
                    continue
                if account_change_scores.get(nbr_node, 0.0) < 0.58:
                    continue
                connected_to_seed = any(observed_graph.has_edge(nbr_node, s) for s in seed_members)
                if not connected_to_seed:
                    continue
                dm_n = delta_dicts.get(nbr_node, {})
                if dm_n.get("new_beneficiary_ratio", 0.0) >= 0.5 or dm_n.get("mean_amount", 0.0) >= 1.5:
                    expanded.add(nbr_node)

        members = sorted(expanded)
        sub_g = observed_graph.subgraph(members).copy()
        group_D = float(sum(account_change_scores[m] for m in members))
        attr_share = group_D / total_D
        size_share = len(members) / n_total_active
        conc_lift = attr_share / max(size_share, EPSILON)
        mean_D = group_D / len(members)

        # Retrieve ALL supporting current-window transactions involving group members
        # (internal transfers + outgoing transfers to newly observed external beneficiaries)
        member_set = set(members)
        internal_txs = cur_tx[
            (cur_tx["sender_account_id"].isin(member_set)) & (cur_tx["receiver_id"].isin(member_set))
        ]
        new_ben_txs = cur_tx[
            (cur_tx["sender_account_id"].isin(member_set))
            & (~cur_tx["receiver_id"].isin(member_set))
            & (cur_tx["is_new_beneficiary"] == 1)
        ]
        support_txs = pd.concat([internal_txs, new_ben_txs]).drop_duplicates(subset=["id"]).sort_values("timestamp")
        new_ben_ids = sorted(new_ben_txs["receiver_id"].unique().tolist())

        # Mean positive rapid-onward & new-beneficiary shifts distinguish coordinated crime-like
        # change from uniform legitimate seasonal amount bumps (e.g., GRP-LEGIT-01)
        mean_new_ben_delta = float(np.mean([delta_dicts[m]["new_beneficiary_ratio"] for m in members]))
        mean_rapid_delta = float(np.mean([delta_dicts[m]["rapid_onward_ratio"] for m in members]))
        if cfg.use_typology_filter:
            is_typology_like = (mean_new_ben_delta >= 1.0 or len(new_ben_ids) >= 2) and mean_rapid_delta >= 1.0
        else:
            is_typology_like = True

        subgroups = _decompose_subgroups(sub_g) if cfg.compute_subgroups else [members]

        candidate_groups.append(
            {
                "members": members,
                "subgroups": subgroups,
                "group_D": group_D,
                "attribution_share": round(attr_share, 4),
                "concentration_lift": round(conc_lift, 2),
                "mean_change_score": round(mean_D, 3),
                "support_txs": support_txs,
                "new_ben_ids": new_ben_ids,
                "is_typology_like": is_typology_like,
                "mean_new_ben_delta": round(mean_new_ben_delta, 3),
                "mean_rapid_delta": round(mean_rapid_delta, 3),
            }
        )

    # Sort by disproportionate attribution share (prioritizing typology-like coordinated groups)
    candidate_groups.sort(
        key=lambda g: (1 if g["is_typology_like"] else 0, g["attribution_share"], g["mean_change_score"]),
        reverse=True,
    )

    # --- STEP E: Build traceable Network Change Reports ---
    reports: list[dict[str, Any]] = []
    account_report_map: dict[str, str] = {}

    # Check if Scenario A widespread change applies
    amt_metric = next(m for m in global_metrics if m["feature"] == "amount")
    top_group = candidate_groups[0] if candidate_groups else None
    has_strong_coordinated_group = any(g["is_typology_like"] and g["concentration_lift"] >= 2.5 for g in candidate_groups)

    if (diffusion_fraction >= BROAD_CHANGE_DIFFUSION_FRACTION or amt_metric["psi"] >= 0.10) and not has_strong_coordinated_group:
        regime = "BROAD_BEHAVIOURAL_CHANGE"
        regime_label = "Broad Behavioural Change — Review for Seasonality"
        regime_explanation = (
            f"Transaction amount shifted from USD {amt_metric['reference_mean']:,.0f} to "
            f"USD {amt_metric['current_mean']:,.0f} (PSI {amt_metric['psi']:.3f}, KS {amt_metric['ks_stat']:.3f}), "
            f"with {diffusion_fraction * 100:.1f}% of active accounts shifting across mostly disconnected relationships. "
            "No concentrated coordinated new-beneficiary/rapid-onward cluster dominates, so this is classified as "
            "a broad behavioural change rather than a suspicious network alert."
        )
    elif has_strong_coordinated_group:
        regime = "CONCENTRATED_NETWORK_CHANGE"
        regime_label = "Concentrated Network Change — Investigation Suggested"
        top_lift = top_group["concentration_lift"] if top_group else 1.0
        top_share = (top_group["attribution_share"] * 100) if top_group else 0.0
        regime_explanation = (
            f"Global transaction mean moved (USD {amt_metric['reference_mean']:,.0f} -> "
            f"USD {amt_metric['current_mean']:,.0f}, PSI {amt_metric['psi']:.3f}), yet Graph-Aware Drift Attribution "
            f"isolated {sum(1 for g in candidate_groups if g['is_typology_like'])} concentrated connected group(s). "
            f"The top group accounts for {top_share:.1f}% of total behavioral change score "
            f"({top_lift:.1f}x its population share), warranting evidence-led human investigation."
        )
    else:
        regime = "STABLE"
        regime_label = "Stable Behavioural Regime"
        regime_explanation = "No significant global drift or concentrated network behavioral change exceeded review thresholds."

    for rank, g in enumerate(candidate_groups, start=1):
        members = g["members"]
        # Deterministic report naming aligned with discovered scenario cohort ID when single dominant group matches
        group_tags = [accounts_meta[m].get("scenario_group_id") for m in members if accounts_meta[m].get("scenario_group_id")]
        dominant_tag = max(set(group_tags), key=group_tags.count) if group_tags else None
        report_id = f"RPT-{current_window_key.upper()}-{rank:03d}"
        title = f"Network Change Report #{rank:03d}"
        if dominant_tag:
            title = f"Network Change Report #{rank:03d} ({dominant_tag})"

        for m in members:
            account_report_map[m] = report_id

        # Feature attribution contributions across group members
        feat_contrib: dict[str, float] = {}
        total_feat = 0.0
        for k in BEHAVIORAL_KEYS:
            w = DRIFT_FEATURE_WEIGHTS[k]
            c = sum(
                w * (max(0.0, delta_dicts[m][k]) if k in COHERENCE_KEYS else abs(delta_dicts[m][k]))
                for m in members
            )
            feat_contrib[k] = round(float(c), 3)
            total_feat += c
        if total_feat > EPSILON:
            feat_contrib = {k: round((v / total_feat) * 100.0, 1) for k, v in feat_contrib.items()}

        # Per-account evidence bullets
        acct_evidence: list[dict[str, Any]] = []
        evidence_bullets: list[str] = []
        for m in sorted(members, key=lambda x: account_change_scores[x], reverse=True):
            row_cur = cur_acct.loc[m]
            dm = delta_dicts[m]
            weighted_contribs = {
                k: DRIFT_FEATURE_WEIGHTS[k] * (max(0.0, dm[k]) if k in COHERENCE_KEYS else abs(dm[k]))
                for k in BEHAVIORAL_KEYS
            }
            top_k = max(weighted_contribs, key=weighted_contribs.get)
            cust_id = accounts_meta[m].get("customer_id", "")
            cust_name = customers_meta.get(cust_id, {}).get("name", cust_id)
            ev_text = (
                f"{m} ({cust_name}): elevated {ACCOUNT_FEATURE_LABELS[top_k]} "
                f"(Δ={dm[top_k]:+.2f}, D_i={account_change_scores[m]:.2f}, "
                f"{int(row_cur['new_beneficiaries_count'])} new recipients, "
                f"{int(row_cur['rapid_onward_count'])} rapid onward)."
            )
            acct_evidence.append(
                {
                    "account_id": m,
                    "customer_name": cust_name,
                    "subgroup": accounts_meta[m].get("subgroup_label"),
                    "change_score": account_change_scores[m],
                    "top_feature": top_k,
                    "evidence_summary": ev_text,
                    "feature_deltas": dm,
                    "tx_count_current": int(row_cur["tx_count"]),
                    "new_beneficiaries_count": int(row_cur["new_beneficiaries_count"]),
                    "rapid_onward_count": int(row_cur["rapid_onward_count"]),
                }
            )
            if len(evidence_bullets) < 5:
                evidence_bullets.append(ev_text)

        evidence_bullets.append(
            f"Shared transaction paths connect {len(members)} accounts across {len(g['subgroups'])} subgroup(s)."
        )

        stxs = g["support_txs"]
        first_ts = stxs["timestamp"].min().isoformat() if len(stxs) > 0 else None
        last_ts = stxs["timestamp"].max().isoformat() if len(stxs) > 0 else None

        if g["is_typology_like"]:
            classification = "CONCENTRATED_NETWORK_CHANGE"
            status = "Investigation suggested"
            summary = (
                "New-beneficiary and rapid onward-transfer activity increased sharply "
                f"within a connected group of {len(members)} accounts ({g['concentration_lift']:.1f}x population lift)."
            )
            interpretation = (
                "The behavioral shift is disproportionately concentrated in a connected group. "
                "This is a reason for human investigation, not a confirmed fraud finding."
            )
        else:
            classification = "BROAD_CONNECTED_VOLUME_SHIFT"
            status = "Monitor — broad/legitimate pattern"
            summary = (
                f"Connected group of {len(members)} accounts increased transaction volume/amounts "
                "without elevated rapid onward layering or new-beneficiary dispersion."
            )
            interpretation = (
                "Consistent with seasonal or legitimate commercial activity. "
                "Retained for transparency without escalating as a coordinated fraud alert."
            )

        reports.append(
            {
                "report_id": report_id,
                "window_key": current_window_key,
                "title": title,
                "rank": rank,
                "classification": classification,
                "status": status,
                "summary": summary,
                "interpretation": interpretation,
                "attribution_share": g["attribution_share"],
                "concentration_lift": g["concentration_lift"],
                "mean_change_score": g["mean_change_score"],
                "accounts_count": len(members),
                "relevant_transactions_count": int(len(stxs)),
                "new_beneficiaries_count": int(len(g["new_ben_ids"])),
                "subgroups_count": int(len(g["subgroups"])),
                "first_event_at": first_ts,
                "last_event_at": last_ts,
                "account_ids": members,
                "new_beneficiary_ids": g["new_ben_ids"],
                "transaction_ids": stxs["id"].tolist(),
                "account_evidence": acct_evidence,
                "feature_contributions": feat_contrib,
                "evidence_bullets": evidence_bullets,
            }
        )

    # Top-20 account change distribution for interactive visual inspection
    top_acct_dist = sorted(
        [
            {
                "account_id": aid,
                "change_score": account_change_scores[aid],
                "is_elevated": aid in elevated_accounts,
                "in_report": account_report_map.get(aid),
                "new_beneficiary_delta": delta_dicts[aid]["new_beneficiary_ratio"],
                "rapid_onward_delta": delta_dicts[aid]["rapid_onward_ratio"],
                "amount_delta": delta_dicts[aid]["mean_amount"],
            }
            for aid in cur_active.index
        ],
        key=lambda x: x["change_score"],
        reverse=True,
    )[:30]

    response = {
        "reference_window": {
            "key": ref_cfg["key"],
            "label": ref_cfg["label"],
            "transaction_count": int(len(ref_tx)),
        },
        "current_window": {
            "key": cur_cfg["key"],
            "label": cur_cfg["label"],
            "description": cur_cfg["description"],
            "transaction_count": int(len(cur_tx)),
        },
        "regime_classification": regime,
        "regime_label": regime_label,
        "regime_explanation": regime_explanation,
        "global_metrics": global_metrics,
        "top_attributed_share": reports[0]["attribution_share"] if reports else 0.0,
        "diffusion_fraction": round(diffusion_fraction, 4),
        "elevated_accounts_count": len(elevated_accounts),
        "total_active_accounts": len(cur_active),
        "performance_comparison": performance_comparison,
        "account_change_distribution": top_acct_dist,
        "reports": reports[:20],
        "all_reports_count": len(reports),
        "all_reports": reports,
        "disclaimer": (
            "Attribution share A_G estimates how much of the selected behavioral change signal D_i "
            "is concentrated in group G. It does not prove causation or criminal intent."
        ),
    }

    return MonitorWindowResult(
        response=response,
        account_change_scores=account_change_scores,
        account_report_map=account_report_map,
        elevated_accounts=elevated_accounts,
        delta_df=delta_df,
    )
