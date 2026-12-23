"""Causal point-in-time feature extraction and window-level behavioral vectors.

Strictly prevents future-data leakage: every transaction-level feature for tx at
timestamp t uses only transactions with timestamp t' < t.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

TX_TYPE_MAP = {
    "payment": 0, "transfer": 1, "payroll": 2, "cash_out": 3,
    "cheque": 4, "credit_card": 5, "ach": 6, "cash": 7,
    "reinvestment": 8, "wire": 9, "bitcoin": 10,
}

TX_ONLY_FEATURES = ["amount", "log_amount", "tx_type_code", "hour_of_day", "day_of_week"]

# Named feature groups for progressive & Leave-One-Feature-Group-Out (LOFO) ablations
GROUP_TX_BASE = ["amount", "tx_type_code", "hour_of_day", "day_of_week", "is_night_tx"]
GROUP_VELOCITY = ["sender_tx_count_7d", "receiver_tx_count_7d", "hours_since_prev_tx"]
GROUP_AMOUNT_HIST = ["sender_hist_mean_amount", "amount_to_hist_mean_ratio"]
GROUP_COUNTERPARTY = ["sender_unique_beneficiaries_30d", "is_new_beneficiary", "sender_counterparty_hhi_30d"]
GROUP_PASSTHROUGH = ["is_rapid_onward_transfer", "sender_inflow_outflow_ratio_7d"]
GROUP_GRAPH_TOPOLOGY = [
    "sender_out_degree_7d",
    "sender_in_degree_7d",
    "receiver_in_degree_7d",
    "receiver_out_degree_7d",
    "is_reciprocal_pair",
]

FEATURE_GROUPS: dict[str, list[str]] = {
    "tx_base": GROUP_TX_BASE,
    "velocity": GROUP_VELOCITY,
    "amount_hist": GROUP_AMOUNT_HIST,
    "counterparty": GROUP_COUNTERPARTY,
    "passthrough": GROUP_PASSTHROUGH,
    "graph_topology": GROUP_GRAPH_TOPOLOGY,
}

# Backward-compatible behavioral feature list (without graph topology)
BEHAVIORAL_FEATURES = [
    "amount",
    "log_amount",
    "tx_type_code",
    "hour_of_day",
    "day_of_week",
    "is_night_tx",
    "sender_tx_count_7d",
    "receiver_tx_count_7d",
    "sender_hist_mean_amount",
    "amount_to_hist_mean_ratio",
    "sender_unique_beneficiaries_30d",
    "is_new_beneficiary",
    "hours_since_prev_tx",
    "is_rapid_onward_transfer",
    "sender_inflow_outflow_ratio_7d",
    "sender_counterparty_hhi_30d",
]

FULL_FEATURES = (
    GROUP_TX_BASE
    + GROUP_VELOCITY
    + GROUP_AMOUNT_HIST
    + GROUP_COUNTERPARTY
    + GROUP_PASSTHROUGH
    + GROUP_GRAPH_TOPOLOGY
)

FEATURE_LABELS: dict[str, str] = {
    "amount": "Transaction amount (USD)",
    "log_amount": "Log transaction amount",
    "tx_type_code": "Transaction type",
    "hour_of_day": "Hour of day",
    "day_of_week": "Day of week",
    "is_night_tx": "Late-night activity (22:00-05:59)",
    "sender_tx_count_7d": "Sender 7-day tx count",
    "receiver_tx_count_7d": "Receiver 7-day tx count",
    "sender_hist_mean_amount": "Sender historical mean amount",
    "amount_to_hist_mean_ratio": "Amount / historical mean ratio",
    "sender_unique_beneficiaries_30d": "Unique recipients (30d)",
    "is_new_beneficiary": "New counterparty indicator",
    "hours_since_prev_tx": "Hours since sender's prior tx",
    "is_rapid_onward_transfer": "Rapid onward transfer (<=2h after inflow)",
    "sender_inflow_outflow_ratio_7d": "Sender 7d inflow/outflow ratio",
    "sender_counterparty_hhi_30d": "Counterparty concentration (HHI 30d)",
    "sender_out_degree_7d": "Sender 7d distinct out-degree",
    "sender_in_degree_7d": "Sender 7d distinct in-degree",
    "receiver_in_degree_7d": "Receiver 7d distinct in-degree",
    "receiver_out_degree_7d": "Receiver 7d distinct out-degree",
    "is_reciprocal_pair": "Reciprocal transfer edge seen",
}


def compute_causal_transaction_features(tx_rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Compute strictly causal point-in-time features for chronologically ordered transactions."""
    ordered = sorted(tx_rows, key=lambda r: (r["timestamp"], r["id"]))

    # Per-account rolling state (strictly prior events)
    out_times_7d: dict[str, deque] = defaultdict(deque)
    in_times_7d: dict[str, deque] = defaultdict(deque)
    out_amts_7d: dict[str, deque] = defaultdict(deque)  # (ts, amount)
    in_amts_7d: dict[str, deque] = defaultdict(deque)   # (ts, amount)
    out_edges_7d: dict[str, deque] = defaultdict(deque) # (ts, receiver)
    in_edges_7d: dict[str, deque] = defaultdict(deque)  # (ts, sender)
    seen_directed_edges: set[tuple[str, str]] = set()
    last_inflow: dict[str, tuple[Any, float]] = {}
    last_out_ts: dict[str, Any] = {}
    sender_seen_receivers: dict[str, set[str]] = defaultdict(set)
    sender_receivers_30d: dict[str, deque] = defaultdict(deque)  # (ts, receiver)
    sender_amt_sum: dict[str, float] = defaultdict(float)
    sender_amt_cnt: dict[str, int] = defaultdict(int)

    records: list[dict[str, Any]] = []
    seven_d = timedelta(days=7)
    thirty_d = timedelta(days=30)
    two_h = timedelta(hours=2)

    for tx in ordered:
        ts = tx["timestamp"]
        s = tx["sender_account_id"]
        r = tx["receiver_id"]
        amt = float(tx["amount"])
        hour = ts.hour
        dow = ts.weekday()

        # Evict expired rolling window entries strictly before ts
        while out_times_7d[s] and ts - out_times_7d[s][0] > seven_d:
            out_times_7d[s].popleft()
        while in_times_7d[s] and ts - in_times_7d[s][0] > seven_d:
            in_times_7d[s].popleft()
        while in_times_7d[r] and ts - in_times_7d[r][0] > seven_d:
            in_times_7d[r].popleft()
        while out_times_7d[r] and ts - out_times_7d[r][0] > seven_d:
            out_times_7d[r].popleft()
        while out_amts_7d[s] and ts - out_amts_7d[s][0][0] > seven_d:
            out_amts_7d[s].popleft()
        while in_amts_7d[s] and ts - in_amts_7d[s][0][0] > seven_d:
            in_amts_7d[s].popleft()
        while out_edges_7d[s] and ts - out_edges_7d[s][0][0] > seven_d:
            out_edges_7d[s].popleft()
        while in_edges_7d[s] and ts - in_edges_7d[s][0][0] > seven_d:
            in_edges_7d[s].popleft()
        while out_edges_7d[r] and ts - out_edges_7d[r][0][0] > seven_d:
            out_edges_7d[r].popleft()
        while in_edges_7d[r] and ts - in_edges_7d[r][0][0] > seven_d:
            in_edges_7d[r].popleft()
        while sender_receivers_30d[s] and ts - sender_receivers_30d[s][0][0] > thirty_d:
            sender_receivers_30d[s].popleft()

        s_out_deg_7d = len({nbr for _, nbr in out_edges_7d[s]})
        s_in_deg_7d = len({nbr for _, nbr in in_edges_7d[s]})
        r_in_deg_7d = len({nbr for _, nbr in in_edges_7d[r]})
        r_out_deg_7d = len({nbr for _, nbr in out_edges_7d[r]})
        is_reciprocal = 1 if (r, s) in seen_directed_edges else 0

        s_cnt_7d = len(out_times_7d[s])
        r_cnt_7d = len(in_times_7d[r]) + len(out_times_7d[r])
        hist_mean = sender_amt_sum[s] / sender_amt_cnt[s] if sender_amt_cnt[s] > 0 else amt
        amt_ratio = amt / max(hist_mean, 250.0)

        rec_counts = Counter(recv for _, recv in sender_receivers_30d[s])
        unique_30d = len(rec_counts)
        total_30d = sum(rec_counts.values())
        hhi_30d = sum((c / total_30d) ** 2 for c in rec_counts.values()) if total_30d > 0 else 0.0

        is_new_ben = 1 if (tx["receiver_type"] in ("beneficiary", "account") and r not in sender_seen_receivers[s]) else 0
        # Avoid flagging first ever cold-start transaction as strongly suspicious on its own
        if sender_amt_cnt[s] == 0:
            is_new_ben = 0

        if s in last_out_ts:
            hours_prev = min(720.0, max(0.0, (ts - last_out_ts[s]).total_seconds() / 3600.0))
        else:
            hours_prev = 168.0

        is_rapid_onward = 0
        chain_delta_min: float | None = None
        if s in last_inflow:
            in_ts, in_amt = last_inflow[s]
            delta = ts - in_ts
            if timedelta(0) <= delta <= two_h and tx["receiver_type"] in ("account", "beneficiary"):
                # Outflow comparable to or smaller than recent inflow (typical pass-through)
                if amt <= in_amt * 1.15 and amt >= in_amt * 0.18:
                    is_rapid_onward = 1
                    chain_delta_min = round(delta.total_seconds() / 60.0, 1)

        in_sum = sum(a for _, a in in_amts_7d[s])
        out_sum = sum(a for _, a in out_amts_7d[s])
        io_ratio_7d = (in_sum + 1.0) / (out_sum + amt + 1.0)

        records.append(
            {
                "id": tx["id"],
                "timestamp": ts,
                "day_index": tx["day_index"],
                "window_tag": tx["window_tag"],
                "sender_account_id": s,
                "receiver_id": r,
                "receiver_type": tx["receiver_type"],
                "tx_type": tx["tx_type"],
                "amount": amt,
                "log_amount": float(np.log1p(amt)),
                "tx_type_code": TX_TYPE_MAP.get(tx["tx_type"], 1),
                "hour_of_day": hour,
                "day_of_week": dow,
                "is_night_tx": 1 if (hour >= 22 or hour <= 5) else 0,
                "sender_tx_count_7d": s_cnt_7d,
                "receiver_tx_count_7d": r_cnt_7d,
                "sender_hist_mean_amount": round(float(hist_mean), 2),
                "amount_to_hist_mean_ratio": round(float(min(amt_ratio, 25.0)), 3),
                "sender_unique_beneficiaries_30d": unique_30d,
                "is_new_beneficiary": is_new_ben,
                "hours_since_prev_tx": round(float(hours_prev), 2),
                "is_rapid_onward_transfer": is_rapid_onward,
                "chain_delta_minutes": chain_delta_min,
                "sender_inflow_outflow_ratio_7d": round(float(min(io_ratio_7d, 10.0)), 3),
                "sender_counterparty_hhi_30d": round(float(hhi_30d), 4),
                "sender_out_degree_7d": s_out_deg_7d,
                "sender_in_degree_7d": s_in_deg_7d,
                "receiver_in_degree_7d": r_in_deg_7d,
                "receiver_out_degree_7d": r_out_deg_7d,
                "is_reciprocal_pair": is_reciprocal,
                "is_suspicious": int(tx["is_suspicious"]),
                "typology": tx["typology"],
                "scenario_group_id": tx.get("scenario_group_id"),
            }
        )

        # Update rolling state AFTER emitting features for current transaction
        out_times_7d[s].append(ts)
        out_amts_7d[s].append((ts, amt))
        out_edges_7d[s].append((ts, r))
        in_edges_7d[r].append((ts, s))
        seen_directed_edges.add((s, r))
        last_out_ts[s] = ts
        sender_amt_sum[s] += amt
        sender_amt_cnt[s] += 1
        sender_seen_receivers[s].add(r)
        sender_receivers_30d[s].append((ts, r))

        if tx["receiver_type"] == "account":
            in_times_7d[r].append(ts)
            in_amts_7d[r].append((ts, amt))
            last_inflow[r] = (ts, amt)

    return pd.DataFrame(records)


def compute_account_window_features(
    tx_df: pd.DataFrame,
    start_day: int,
    end_day: int,
    prior_tx_df: pd.DataFrame | None = None,
    all_account_ids: list[str] | None = None,
) -> pd.DataFrame:
    """Compute account-level behavioral feature vector X_i^(t) over [start_day, end_day].

    Vector components:
      - tx_frequency: transactions per day (outgoing + incoming account transfers)
      - mean_amount: mean outgoing transaction amount
      - unique_beneficiaries: distinct outgoing counterparties
      - new_beneficiary_ratio: share of outgoing transfers to counterparties unseen prior to window
      - inflow_outflow_shift: |log((inflow + 1) / (outflow + 1))|
      - rapid_onward_ratio: share of outgoing transfers <= 2h after a prior inflow
      - counterparty_concentration: Herfindahl-Hirschman Index over outgoing counterparties
    """
    window_days = max(1, end_day - start_day + 1)
    w_df = tx_df[(tx_df["day_index"] >= start_day) & (tx_df["day_index"] <= end_day)]

    seen_prior: dict[str, set[str]] = defaultdict(set)
    if prior_tx_df is not None and len(prior_tx_df) > 0:
        for s, r in zip(prior_tx_df["sender_account_id"], prior_tx_df["receiver_id"]):
            seen_prior[s].add(r)

    if all_account_ids is None:
        acct_set = set(w_df["sender_account_id"].unique()) | set(
            w_df.loc[w_df["receiver_type"] == "account", "receiver_id"].unique()
        )
        all_account_ids = sorted(acct_set)

    out_groups = {k: g for k, g in w_df.groupby("sender_account_id")}
    in_df = w_df[w_df["receiver_type"] == "account"]
    in_groups = {k: g for k, g in in_df.groupby("receiver_id")}

    rows: list[dict[str, Any]] = []
    for aid in all_account_ids:
        og = out_groups.get(aid)
        ig = in_groups.get(aid)
        n_out = len(og) if og is not None else 0
        n_in = len(ig) if ig is not None else 0
        n_total = n_out + n_in

        out_sum = float(og["amount"].sum()) if n_out > 0 else 0.0
        in_sum = float(ig["amount"].sum()) if n_in > 0 else 0.0
        mean_amt = float(og["amount"].mean()) if n_out > 0 else 0.0

        if n_out > 0:
            rec_counts = og["receiver_id"].value_counts()
            unique_bens = int(len(rec_counts))
            hhi = float(((rec_counts / n_out) ** 2).sum())
            out_transfer = og[og["receiver_type"].isin(["beneficiary", "account"])]
            if len(out_transfer) > 0:
                new_mask = ~out_transfer["receiver_id"].isin(seen_prior[aid])
                new_ben_cnt = int(out_transfer.loc[new_mask, "receiver_id"].nunique())
                new_ben_ratio = float(new_mask.sum() / len(out_transfer))
            else:
                new_ben_cnt = 0
                new_ben_ratio = 0.0
            rapid_cnt = int(og["is_rapid_onward_transfer"].sum())
            rapid_ratio = float(rapid_cnt / n_out)
        else:
            unique_bens = 0
            hhi = 0.0
            new_ben_cnt = 0
            new_ben_ratio = 0.0
            rapid_cnt = 0
            rapid_ratio = 0.0

        io_shift = float(abs(np.log((in_sum + 1.0) / (out_sum + 1.0))))
        rows.append(
            {
                "account_id": aid,
                "tx_count": n_total,
                "out_count": n_out,
                "in_count": n_in,
                "tx_frequency": float(n_total / window_days),
                "mean_amount": mean_amt,
                "unique_beneficiaries": float(unique_bens),
                "new_beneficiary_ratio": new_ben_ratio,
                "new_beneficiaries_count": new_ben_cnt,
                "inflow_outflow_shift": io_shift,
                "rapid_onward_ratio": rapid_ratio,
                "rapid_onward_count": rapid_cnt,
                "counterparty_concentration": hhi,
            }
        )

    return pd.DataFrame(rows)
