"""Module 2: CONNECT — Temporal transaction graph and chronological evidence timeline.

Builds a timestamped NetworkX MultiDiGraph connecting Customer, Account, Beneficiary,
Device, and Merchant entities. Strictly separates:
  - direct_observed links (KYC ownership, verified financial transfer, merchant payment)
  - inferred_association links (shared device fingerprint, fuzzy beneficiary alias)
    with explicit uncertainty notes so investigators never treat correlation as guilt.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Any

import networkx as nx
from sqlalchemy.orm import Session

from app.models import (
    Account,
    AlertScore,
    Beneficiary,
    Customer,
    Device,
    DriftReport,
    EntityLink,
    Merchant,
    Transaction,
)


def build_temporal_subgraph(
    db: Session,
    tx_id: str | None = None,
    account_id: str | None = None,
    report_id: str | None = None,
    hops: int = 2,
    window_key: str = "scenario_b",
    max_nodes: int = 52,
    account_change_scores: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Extract Cytoscape-ready subgraph + chronological event timeline."""
    hops = max(1, min(2, int(hops)))
    account_change_scores = account_change_scores or {}

    customers = {c.id: c for c in db.query(Customer).all()}
    accounts = {a.id: a for a in db.query(Account).all()}
    beneficiaries = {b.id: b for b in db.query(Beneficiary).all()}
    devices = {d.id: d for d in db.query(Device).all()}
    merchants = {m.id: m for m in db.query(Merchant).all()}
    entity_links = db.query(EntityLink).all()

    focus_nodes: set[str] = set()
    seed_tx_ids: set[str] = set()
    query_type = "report"
    query_id = report_id or ""

    if report_id:
        report = db.query(DriftReport).filter(DriftReport.id == report_id).first()
        if report:
            payload = report.payload or {}
            focus_nodes.update(payload.get("account_ids", []))
            focus_nodes.update(payload.get("new_beneficiary_ids", []))
            seed_tx_ids.update(payload.get("transaction_ids", []))
            window_key = report.window_key
            query_type = "report"
            query_id = report.id
    elif tx_id:
        tx = db.query(Transaction).filter(Transaction.id == tx_id).first()
        if tx:
            focus_nodes.add(tx.sender_account_id)
            focus_nodes.add(tx.receiver_id)
            seed_tx_ids.add(tx.id)
            window_key = tx.window_tag
            query_type = "transaction"
            query_id = tx.id
    elif account_id:
        focus_nodes.add(account_id)
        query_type = "account"
        query_id = account_id

    if not focus_nodes:
        # Sensible default: first coordinated report if available, else highest-risk tx
        top_rep = (
            db.query(DriftReport)
            .filter(DriftReport.window_key == window_key)
            .order_by(DriftReport.rank.asc())
            .first()
        )
        if top_rep and (top_rep.payload or {}).get("account_ids"):
            payload = top_rep.payload or {}
            focus_nodes.update(payload.get("account_ids", []))
            seed_tx_ids.update(payload.get("transaction_ids", []))
            query_type = "report"
            query_id = top_rep.id
        else:
            top_alert = db.query(AlertScore).order_by(AlertScore.risk_score.desc()).first()
            if top_alert:
                tx = db.query(Transaction).filter(Transaction.id == top_alert.transaction_id).first()
                if tx:
                    focus_nodes.update([tx.sender_account_id, tx.receiver_id])
                    seed_tx_ids.add(tx.id)
                    query_type = "transaction"
                    query_id = tx.id

    # Fetch transactions scoped to selected window (or all if transaction query)
    tx_query = db.query(Transaction)
    if window_key in ("reference", "scenario_a", "scenario_b") and query_type != "report":
        # Allow inspecting prior links too for fuller context around tx/account
        pass
    all_txs = tx_query.order_by(Transaction.timestamp.asc()).all()
    alert_map = {a.transaction_id: a for a in db.query(AlertScore).all()}

    # Build undirected lookup for controlled hop expansion (focusing on meaningful financial/entity links)
    tx_by_node: dict[str, list[Transaction]] = defaultdict(list)
    for tx in all_txs:
        tx_by_node[tx.sender_account_id].append(tx)
        tx_by_node[tx.receiver_id].append(tx)

    # Expand neighborhood
    selected_nodes: set[str] = set(focus_nodes)
    selected_txs: dict[str, Transaction] = {}

    if query_type == "report" and seed_tx_ids:
        for tx in all_txs:
            if tx.id in seed_tx_ids:
                selected_txs[tx.id] = tx
                selected_nodes.add(tx.sender_account_id)
                selected_nodes.add(tx.receiver_id)
        # Optionally pull 1-hop shared devices & customer owners on hops==2
        if hops == 2:
            for link in entity_links:
                if link.source_id in focus_nodes and link.target_type in ("device", "beneficiary"):
                    selected_nodes.add(link.target_id)
                elif link.target_id in focus_nodes and link.source_type == "customer":
                    selected_nodes.add(link.source_id)
            # Also include other accounts sharing a selected device (capped!)
            dev_nodes = {n for n in selected_nodes if n in devices}
            for link in entity_links:
                if link.target_id in dev_nodes and len(selected_nodes) < max_nodes:
                    selected_nodes.add(link.source_id)
    else:
        frontier = set(focus_nodes)
        for hop in range(hops):
            next_frontier: set[str] = set()
            for node_id in sorted(frontier):
                candidates = tx_by_node.get(node_id, [])
                # Prefer same-window & suspicious/recent transactions when capping
                candidates_sorted = sorted(
                    candidates,
                    key=lambda t: (
                        1 if t.id in seed_tx_ids else 0,
                        1 if t.window_tag == window_key else 0,
                        alert_map[t.id].risk_score if t.id in alert_map else 0.0,
                        t.timestamp.timestamp(),
                    ),
                    reverse=True,
                )
                cap = 10 if hop == 0 else 4
                for tx in candidates_sorted[:cap]:
                    if len(selected_nodes) >= max_nodes and tx.sender_account_id not in selected_nodes and tx.receiver_id not in selected_nodes:
                        continue
                    selected_txs[tx.id] = tx
                    for endpoint in (tx.sender_account_id, tx.receiver_id):
                        if endpoint not in selected_nodes and len(selected_nodes) < max_nodes:
                            selected_nodes.add(endpoint)
                            next_frontier.add(endpoint)
            frontier = next_frontier

        # Add owners & shared devices for focused accounts
        for link in entity_links:
            if link.source_id in focus_nodes and link.target_type == "device" and len(selected_nodes) < max_nodes:
                selected_nodes.add(link.target_id)
            elif link.target_id in focus_nodes and link.source_type == "customer" and len(selected_nodes) < max_nodes:
                selected_nodes.add(link.source_id)

    # Also build NetworkX MultiDiGraph for graph metrics
    nx_graph = nx.MultiDiGraph()

    def _node_info(nid: str) -> dict[str, Any]:
        if nid in accounts:
            acc = accounts[nid]
            cust = customers.get(acc.customer_id)
            risk_vals = [
                alert_map[t.id].risk_score
                for t in selected_txs.values()
                if (t.sender_account_id == nid or t.receiver_id == nid) and t.id in alert_map
            ]
            return {
                "id": nid,
                "label": nid,
                "node_type": "account",
                "risk_score": round(max(risk_vals) if risk_vals else 0.0, 3),
                "change_score": round(float(account_change_scores.get(nid, 0.0)), 3),
                "is_focus": nid in focus_nodes,
                "is_new_in_window": False,
                "subgroup": acc.subgroup_label,
                "metadata": {
                    "customer_id": acc.customer_id,
                    "customer_name": cust.name if cust else acc.customer_id,
                    "account_type": acc.account_type,
                    "kyc_risk_tier": cust.kyc_risk_tier if cust else "standard",
                    "home_city": cust.home_city if cust else "Unknown",
                },
            }
        if nid in beneficiaries:
            ben = beneficiaries[nid]
            is_new = ben.first_seen_day >= 30
            return {
                "id": nid,
                "label": nid,
                "node_type": "beneficiary",
                "risk_score": 0.45 if is_new else 0.1,
                "change_score": 0.0,
                "is_focus": nid in focus_nodes,
                "is_new_in_window": is_new,
                "subgroup": None,
                "metadata": {
                    "name": ben.name,
                    "bank_code": ben.bank_code,
                    "category": ben.category,
                    "first_seen_day": ben.first_seen_day + 1,
                },
            }
        if nid in customers:
            c = customers[nid]
            return {
                "id": nid,
                "label": c.name.split()[0] + " (" + nid.replace("CUST-", "C") + ")",
                "node_type": "customer",
                "risk_score": 0.0,
                "change_score": 0.0,
                "is_focus": nid in focus_nodes,
                "is_new_in_window": False,
                "subgroup": None,
                "metadata": {
                    "name": c.name,
                    "segment": c.segment,
                    "kyc_risk_tier": c.kyc_risk_tier,
                    "home_city": c.home_city,
                    "is_synthetic_supplement": c.is_synthetic_supplement,
                },
            }
        if nid in devices:
            d = devices[nid]
            return {
                "id": nid,
                "label": nid,
                "node_type": "device",
                "risk_score": 0.0,
                "change_score": 0.0,
                "is_focus": False,
                "is_new_in_window": False,
                "subgroup": None,
                "metadata": {
                    "device_type": d.device_type,
                    "os_fingerprint": d.os_fingerprint,
                    "is_synthetic_supplement": d.is_synthetic_supplement,
                },
            }
        if nid in merchants:
            m = merchants[nid]
            return {
                "id": nid,
                "label": m.name,
                "node_type": "merchant",
                "risk_score": 0.0,
                "change_score": 0.0,
                "is_focus": False,
                "is_new_in_window": False,
                "subgroup": None,
                "metadata": {
                    "name": m.name,
                    "mcc_category": m.mcc_category,
                    "is_synthetic_supplement": m.is_synthetic_supplement,
                },
            }
        return {
            "id": nid,
            "label": nid,
            "node_type": "account",
            "risk_score": 0.0,
            "change_score": 0.0,
            "is_focus": nid in focus_nodes,
            "is_new_in_window": False,
            "subgroup": None,
            "metadata": {},
        }

    nodes = [_node_info(nid) for nid in sorted(selected_nodes)]
    for n in nodes:
        nx_graph.add_node(n["id"], **n)

    edges: list[dict[str, Any]] = []
    # Financial transfer edges (direct_observed)
    ordered_txs = sorted(selected_txs.values(), key=lambda t: (t.timestamp, t.id))
    for tx in ordered_txs:
        if tx.sender_account_id not in selected_nodes or tx.receiver_id not in selected_nodes:
            continue
        alert = alert_map.get(tx.id)
        snap = (alert.feature_snapshot if alert else {}) or {}
        rel = "pays_merchant" if tx.receiver_type == "merchant" else "transfers_to"
        edge = {
            "id": f"E-{tx.id}",
            "source": tx.sender_account_id,
            "target": tx.receiver_id,
            "relation_type": rel,
            "evidence_type": "direct_observed",
            "label": f"INR {tx.amount:,.0f}",
            "amount": float(tx.amount),
            "timestamp": tx.timestamp.isoformat(),
            "tx_id": tx.id,
            "risk_score": round(float(alert.risk_score) if alert else 0.0, 3),
            "is_rapid_onward": bool(snap.get("is_rapid_onward_transfer", 0)),
            "is_new_beneficiary": bool(snap.get("is_new_beneficiary", 0)),
            "uncertainty_note": None,
        }
        edges.append(edge)
        nx_graph.add_edge(edge["source"], edge["target"], key=edge["id"], **edge)

    # Structural & inferred entity links
    seen_link_keys: set[tuple[str, str, str]] = set()
    for link in entity_links:
        if link.source_id in selected_nodes and link.target_id in selected_nodes:
            key = (link.source_id, link.target_id, link.relation_type)
            if key in seen_link_keys:
                continue
            seen_link_keys.add(key)
            edge = {
                "id": f"L-{link.id}",
                "source": link.source_id,
                "target": link.target_id,
                "relation_type": link.relation_type,
                "evidence_type": link.evidence_type,
                "label": link.relation_type.replace("_", " "),
                "amount": None,
                "timestamp": None,
                "tx_id": None,
                "risk_score": 0.0,
                "is_rapid_onward": False,
                "is_new_beneficiary": False,
                "uncertainty_note": link.uncertainty_note,
            }
            edges.append(edge)
            nx_graph.add_edge(edge["source"], edge["target"], key=edge["id"], **edge)

    # Build chronological event timeline
    timeline: list[dict[str, Any]] = []
    last_inflow_by_acct: dict[str, tuple[datetime, str]] = {}
    for tx in ordered_txs:
        alert = alert_map.get(tx.id)
        snap = (alert.feature_snapshot if alert else {}) or {}
        is_rapid = bool(snap.get("is_rapid_onward_transfer", 0))
        is_new_ben = bool(snap.get("is_new_beneficiary", 0))
        chain_delta = snap.get("chain_delta_minutes")

        note_parts = []
        if is_rapid and tx.sender_account_id in last_inflow_by_acct:
            in_ts, in_tx_id = last_inflow_by_acct[tx.sender_account_id]
            mins = round((tx.timestamp - in_ts).total_seconds() / 60.0, 1)
            if 0 <= mins <= 180:
                chain_delta = mins
                note_parts.append(f"Rapid onward +{mins:.0f}m after {in_tx_id}")
        elif is_rapid:
            note_parts.append("Rapid onward transfer (<=2h)")
        if is_new_ben:
            note_parts.append("Newly observed recipient")
        if not note_parts:
            note_parts.append(f"{tx.tx_type.replace('_', ' ').title()} via {tx.channel}")

        timeline.append(
            {
                "event_id": f"EVT-{tx.id}",
                "timestamp": tx.timestamp,
                "day_index": tx.day_index + 1,
                "tx_id": tx.id,
                "sender_account_id": tx.sender_account_id,
                "receiver_id": tx.receiver_id,
                "receiver_type": tx.receiver_type,
                "amount": float(tx.amount),
                "tx_type": tx.tx_type,
                "risk_score": round(float(alert.risk_score) if alert else 0.0, 3),
                "is_rapid_onward": is_rapid,
                "is_new_beneficiary": is_new_ben,
                "chain_delta_minutes": chain_delta,
                "note": " • ".join(note_parts),
                "source_record": f"transactions/{tx.id} ({tx.channel})",
            }
        )
        if tx.receiver_type == "account":
            last_inflow_by_acct[tx.receiver_id] = (tx.timestamp, tx.id)

    direct_edges = sum(1 for e in edges if e["evidence_type"] == "direct_observed")
    inferred_edges = sum(1 for e in edges if e["evidence_type"] == "inferred_association")

    return {
        "query_type": query_type,
        "query_id": query_id,
        "hops": hops,
        "window_key": window_key,
        "nodes": nodes,
        "edges": edges,
        "timeline": timeline,
        "stats": {
            "node_count": len(nodes),
            "edge_count": len(edges),
            "direct_observed_edges": direct_edges,
            "inferred_association_edges": inferred_edges,
            "transaction_events": len(timeline),
            "rapid_onward_events": sum(1 for t in timeline if t["is_rapid_onward"]),
            "new_beneficiary_events": sum(1 for t in timeline if t["is_new_beneficiary"]),
            "total_volume_inr": round(sum(t["amount"] for t in timeline), 2),
            "weakly_connected_components": nx.number_weakly_connected_components(nx_graph) if len(nx_graph) > 0 else 0,
        },
        "uncertainty_banner": (
            "Solid edges show directly observed transfers or KYC ownership records. "
            "Dashed amber edges show inferred associations (such as shared devices or alias similarity) "
            "which require independent corroboration and do not establish common ownership or collusion."
        ),
    }
