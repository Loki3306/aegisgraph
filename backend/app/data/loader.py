"""Loader supporting both AegisGraph synthetic data and IBM AMLSim CSV exports.

Expected IBM AMLSim CSV files when importing externally:
  - accounts.csv (columns: ACCT_ID, CUST_ID or acct_id, ...)
  - transactions.csv (columns: TX_ID, SENDER_ACCOUNT_ID, RECEIVER_ACCOUNT_ID, TX_TYPE, TX_AMOUNT, TIMESTAMP, IS_FRAUD)
"""

from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from app.config import SIM_START_DATE
from app.data.generator import GeneratedDataset


def load_amlsim_csv_directory(csv_dir: Path) -> GeneratedDataset:
    """Parse an IBM AMLSim export directory into AegisGraph's unified schema."""
    accounts_file = csv_dir / "accounts.csv"
    txs_file = csv_dir / "transactions.csv"
    if not accounts_file.exists() or not txs_file.exists():
        raise FileNotFoundError(
            f"AMLSim directory {csv_dir} must contain accounts.csv and transactions.csv"
        )

    customers: list[dict[str, Any]] = []
    seen_cust: set[str] = set()
    accounts: list[dict[str, Any]] = []
    entity_links: list[dict[str, Any]] = []
    transactions: list[dict[str, Any]] = []

    with accounts_file.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            aid = row.get("ACCT_ID") or row.get("acct_id") or row.get("id")
            cid = row.get("CUST_ID") or row.get("cust_id") or f"CUST-{aid}"
            if not aid:
                continue
            if cid not in seen_cust:
                seen_cust.add(cid)
                customers.append(
                    {
                        "id": cid,
                        "name": f"AMLSim Entity {cid}",
                        "segment": "retail",
                        "kyc_risk_tier": "standard",
                        "home_city": "External",
                        "is_synthetic_supplement": False,
                    }
                )
            accounts.append(
                {
                    "id": aid,
                    "customer_id": cid,
                    "account_type": (row.get("ACCT_TYPE") or "savings").lower(),
                    "opened_day": -180,
                    "scenario_group_id": None,
                    "subgroup_label": None,
                }
            )
            entity_links.append(
                {
                    "source_id": cid,
                    "source_type": "customer",
                    "target_id": aid,
                    "target_type": "account",
                    "relation_type": "owns",
                    "evidence_type": "direct_observed",
                    "confidence": 1.0,
                    "uncertainty_note": None,
                }
            )

    with txs_file.open("r", encoding="utf-8") as fh:
        for idx, row in enumerate(csv.DictReader(fh)):
            tid = row.get("TX_ID") or row.get("tx_id") or f"AML-{idx + 1}"
            raw_ts = row.get("TIMESTAMP") or row.get("step") or "0"
            try:
                step = int(float(raw_ts))
                ts = SIM_START_DATE + timedelta(hours=step)
            except ValueError:
                ts = datetime.fromisoformat(raw_ts).replace(tzinfo=timezone.utc)
            day_idx = max(0, (ts - SIM_START_DATE).days)
            window_tag = "reference" if day_idx < 30 else ("scenario_a" if day_idx < 45 else "scenario_b")
            is_fraud = int(str(row.get("IS_FRAUD") or row.get("is_fraud") or "0").lower() in ("1", "true", "yes"))
            transactions.append(
                {
                    "id": tid,
                    "timestamp": ts,
                    "day_index": day_idx,
                    "window_tag": window_tag,
                    "sender_account_id": row.get("SENDER_ACCOUNT_ID") or row.get("sender_account_id"),
                    "receiver_id": row.get("RECEIVER_ACCOUNT_ID") or row.get("receiver_account_id"),
                    "receiver_type": "account",
                    "device_id": None,
                    "amount": float(row.get("TX_AMOUNT") or row.get("tx_amount") or 0.0),
                    "tx_type": (row.get("TX_TYPE") or "transfer").lower(),
                    "channel": "amlsim_import",
                    "is_suspicious": is_fraud,
                    "typology": "amlsim_alert" if is_fraud else "normal",
                    "scenario_group_id": row.get("ALERT_ID") or None,
                    "label_delay_days": 10,
                    "label_available_at": ts + timedelta(days=10),
                }
            )

    transactions.sort(key=lambda t: (t["timestamp"], t["id"]))
    return GeneratedDataset(
        customers=customers,
        accounts=accounts,
        beneficiaries=[],
        devices=[],
        merchants=[],
        entity_links=entity_links,
        transactions=transactions,
        ground_truth_groups={},
    )
