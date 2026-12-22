"""Deterministic AMLSim-compatible financial network generator for AegisGraph.

Generates a 60-day timestamped banking transaction network with synthetic supplements
clearly flagged (devices, merchants, customer profiles):
  - Reference Window (Days 1-30): Stable baseline (~INR 2,400 mean) + historical
    typologies (fan-out, rapid pass-through, mule chain) for chronological training.
  - Scenario A (Days 31-45): Widespread legitimate festive/seasonal surge across ~65%
    of unrelated accounts (mean shifts ~INR 2,400 -> ~INR 3,700) + a connected legitimate
    supplier payout cohort (GRP-LEGIT-01) to measure false group attribution.
  - Scenario B (Days 46-60): Near-baseline bank-wide mean while two coordinated
    connected groups emerge:
      * GRP-024 (primary, maps to Network Change Report #024): 8 accounts across 2
        connected subgroups (collection + layering/exit), 6 newly observed beneficiaries,
        and 24 coordinated/rapid-onward transactions.
      * GRP-025 (secondary): 5 accounts executing rapid pass-through to 4 new beneficiaries.

No real customer PII is used. All identifiers are synthetic.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from app.config import RANDOM_SEED, SIM_START_DATE
from app.models import (
    Account,
    Beneficiary,
    Customer,
    Device,
    EntityLink,
    Merchant,
    Transaction,
)

CITIES = ["Mumbai", "Bengaluru", "Pune", "Delhi", "Hyderabad", "Chennai", "Ahmedabad", "Kolkata"]
FIRST_NAMES = [
    "Aarav", "Vivaan", "Aditya", "Rohan", "Karthik", "Neha", "Ananya", "Priya",
    "Divya", "Sneha", "Vikram", "Siddharth", "Meera", "Ishita", "Arjun", "Kavya",
    "Nikhil", "Pooja", "Rahul", "Tanvi", "Kiran", "Suresh", "Deepa", "Varun",
]
LAST_NAMES = [
    "Sharma", "Patel", "Kulkarni", "Nair", "Reddy", "Iyer", "Deshmukh", "Gupta",
    "Verma", "Joshi", "Mehta", "Rao", "Bhat", "Menon", "Choudhary", "Bansal",
]
MERCHANT_CATS = ["groceries", "electronics", "travel", "utilities", "dining", "pharmacy", "apparel", "fuel"]
DEVICE_TYPES = ["mobile_android", "mobile_ios", "web_chrome", "web_edge"]


@dataclass
class GeneratedDataset:
    customers: list[dict[str, Any]]
    accounts: list[dict[str, Any]]
    beneficiaries: list[dict[str, Any]]
    devices: list[dict[str, Any]]
    merchants: list[dict[str, Any]]
    entity_links: list[dict[str, Any]]
    transactions: list[dict[str, Any]]
    ground_truth_groups: dict[str, dict[str, Any]]


def _ts(day_index: int, hour: int, minute: int, second: int = 0) -> datetime:
    return SIM_START_DATE + timedelta(days=int(day_index), hours=int(hour), minutes=int(minute), seconds=int(second))


def _window_tag(day_index: int) -> str:
    if day_index < 30:
        return "reference"
    if day_index < 45:
        return "scenario_a"
    return "scenario_b"


def generate_aegis_dataset(seed: int = RANDOM_SEED) -> GeneratedDataset:
    """Build deterministic 60-day temporal financial network."""
    rng = np.random.default_rng(seed)

    customers: list[dict[str, Any]] = []
    accounts: list[dict[str, Any]] = []
    beneficiaries: list[dict[str, Any]] = []
    devices: list[dict[str, Any]] = []
    merchants: list[dict[str, Any]] = []
    entity_links: list[dict[str, Any]] = []
    transactions: list[dict[str, Any]] = []

    tx_counter = 10000

    def next_tx_id() -> str:
        nonlocal tx_counter
        tx_counter += 1
        return f"TX-{tx_counter}"

    def add_tx(
        day_index: int,
        hour: int,
        minute: int,
        sender: str,
        receiver: str,
        receiver_type: str,
        amount: float,
        tx_type: str,
        device_id: str | None = None,
        channel: str = "mobile",
        is_suspicious: int = 0,
        typology: str = "normal",
        scenario_group_id: str | None = None,
        delay_days: int | None = None,
    ) -> str:
        ts = _ts(day_index, hour, minute, int(rng.integers(0, 59)))
        if delay_days is None:
            if is_suspicious == 1:
                delay_days = int(rng.integers(6, 22))
            else:
                delay_days = int(rng.integers(3, 15))
        tid = next_tx_id()
        transactions.append(
            {
                "id": tid,
                "timestamp": ts,
                "day_index": int(day_index),
                "window_tag": _window_tag(day_index),
                "sender_account_id": sender,
                "receiver_id": receiver,
                "receiver_type": receiver_type,
                "device_id": device_id,
                "amount": round(float(max(120.0, amount)), 2),
                "tx_type": tx_type,
                "channel": channel,
                "is_suspicious": int(is_suspicious),
                "typology": typology,
                "scenario_group_id": scenario_group_id,
                "label_delay_days": delay_days,
                "label_available_at": ts + timedelta(days=delay_days),
            }
        )
        return tid

    # 1. Devices (synthetic supplement)
    for i in range(1, 221):
        devices.append(
            {
                "id": f"DEV-{i:04d}",
                "device_type": str(rng.choice(DEVICE_TYPES)),
                "os_fingerprint": f"fp-{rng.choice(['and14', 'and15', 'ios18', 'win11'])}-{i % 19:02d}",
                "is_synthetic_supplement": True,
            }
        )

    # 2. Merchants (synthetic supplement)
    for i in range(1, 76):
        cat = MERCHANT_CATS[(i - 1) % len(MERCHANT_CATS)]
        merchants.append(
            {
                "id": f"MER-{i:03d}",
                "name": f"{cat.title()} Mart #{i:02d}",
                "mcc_category": cat,
                "is_synthetic_supplement": True,
            }
        )

    # 3. Normal Customers (260) and Accounts (330 base + special cohorts)
    # Reserve clear named IDs for special cohorts so graph demos are crystal clear.
    for i in range(1, 261):
        cid = f"CUST-{i:04d}"
        name = f"{FIRST_NAMES[(i * 3) % len(FIRST_NAMES)]} {LAST_NAMES[(i * 7) % len(LAST_NAMES)]}"
        segment = str(rng.choice(["retail", "salaried", "self_employed", "sme"], p=[0.42, 0.36, 0.14, 0.08]))
        tier = str(rng.choice(["low", "standard", "elevated"], p=[0.55, 0.38, 0.07]))
        customers.append(
            {
                "id": cid,
                "name": name,
                "segment": segment,
                "kyc_risk_tier": tier,
                "home_city": str(rng.choice(CITIES)),
                "is_synthetic_supplement": True,
            }
        )

    # Track account -> home device, usual counterparties
    account_device: dict[str, str] = {}
    base_account_ids: list[str] = []

    acc_idx = 1
    for i in range(1, 261):
        cid = f"CUST-{i:04d}"
        n_accs = 2 if i <= 70 else 1
        for k in range(n_accs):
            aid = f"ACC-{acc_idx:04d}"
            acc_idx += 1
            base_account_ids.append(aid)
            accounts.append(
                {
                    "id": aid,
                    "customer_id": cid,
                    "account_type": "current" if (k == 1 and i % 4 == 0) else "savings",
                    "opened_day": int(-rng.integers(90, 900)),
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
            dev_id = f"DEV-{((acc_idx - 1) % 210) + 1:04d}"
            account_device[aid] = dev_id
            entity_links.append(
                {
                    "source_id": aid,
                    "source_type": "account",
                    "target_id": dev_id,
                    "target_type": "device",
                    "relation_type": "uses_device",
                    "evidence_type": "inferred_association",
                    "confidence": 0.72,
                    "uncertainty_note": (
                        "Shared device identifier indicates technical co-occurrence only; "
                        "it does not establish common ownership or coordination (e.g., family or roommate devices)."
                    ),
                }
            )

    # Explicit legitimate roommate/family shared-device links (3 pairs) to illustrate uncertainty
    for pair_idx in range(3):
        shared_dev = f"DEV-{211 + pair_idx:04d}"
        a1 = base_account_ids[pair_idx * 2]
        a2 = base_account_ids[pair_idx * 2 + 1]
        for aid in (a1, a2):
            entity_links.append(
                {
                    "source_id": aid,
                    "source_type": "account",
                    "target_id": shared_dev,
                    "target_type": "device",
                    "relation_type": "uses_device",
                    "evidence_type": "inferred_association",
                    "confidence": 0.68,
                    "uncertainty_note": (
                        "Observed shared household device between separate retail accounts. "
                        "Legitimate family/shared-device usage is common; not proof of collusion."
                    ),
                }
            )

    # 4. Special Cohort: GRP-LEGIT-01 (4 connected corporate/supplier accounts for Scenario A test)
    legit_corp_accounts = ["ACC-CORP-01", "ACC-CORP-02", "ACC-CORP-03", "ACC-CORP-04"]
    for idx, aid in enumerate(legit_corp_accounts, start=1):
        cid = f"CUST-CORP-{idx:02d}"
        customers.append(
            {
                "id": cid,
                "name": f"Shakti Retail Suppliers Unit {idx}",
                "segment": "corporate",
                "kyc_risk_tier": "low",
                "home_city": "Pune",
                "is_synthetic_supplement": True,
            }
        )
        accounts.append(
            {
                "id": aid,
                "customer_id": cid,
                "account_type": "current",
                "opened_day": -640,
                "scenario_group_id": "GRP-LEGIT-01",
                "subgroup_label": "legitimate_supplier_chain",
            }
        )
        dev_id = f"DEV-{214 + idx:04d}"
        account_device[aid] = dev_id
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
        entity_links.append(
            {
                "source_id": aid,
                "source_type": "account",
                "target_id": dev_id,
                "target_type": "device",
                "relation_type": "uses_device",
                "evidence_type": "direct_observed",
                "confidence": 0.95,
                "uncertainty_note": None,
            }
        )

    # 5. Primary Scenario B Cohort: GRP-024 (8 accounts across 2 connected subgroups)
    grp024_sub_a = ["ACC-024-A1", "ACC-024-A2", "ACC-024-A3", "ACC-024-A4"]
    grp024_sub_b = ["ACC-024-B1", "ACC-024-B2", "ACC-024-B3", "ACC-024-B4"]
    grp024_accounts = grp024_sub_a + grp024_sub_b
    for idx, aid in enumerate(grp024_accounts, start=1):
        cid = f"CUST-024-{idx:02d}"
        sub = "collection_subgroup" if aid in grp024_sub_a else "layering_exit_subgroup"
        customers.append(
            {
                "id": cid,
                "name": f"{FIRST_NAMES[(idx + 5) % len(FIRST_NAMES)]} {LAST_NAMES[(idx + 9) % len(LAST_NAMES)]}",
                "segment": "retail",
                "kyc_risk_tier": "standard" if idx % 2 == 0 else "elevated",
                "home_city": "Mumbai" if aid in grp024_sub_a else "Bengaluru",
                "is_synthetic_supplement": True,
            }
        )
        accounts.append(
            {
                "id": aid,
                "customer_id": cid,
                "account_type": "savings",
                "opened_day": int(-rng.integers(140, 420)),
                "scenario_group_id": "GRP-024",
                "subgroup_label": sub,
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
        # Assign distinct devices; link A2 & B1 via one shared device (inferred association)
        dev_id = "DEV-0219" if aid in ("ACC-024-A2", "ACC-024-B1") else f"DEV-{(idx * 11) % 200 + 1:04d}"
        account_device[aid] = dev_id
        entity_links.append(
            {
                "source_id": aid,
                "source_type": "account",
                "target_id": dev_id,
                "target_type": "device",
                "relation_type": "uses_device",
                "evidence_type": "inferred_association",
                "confidence": 0.78 if dev_id == "DEV-0219" else 0.70,
                "uncertainty_note": (
                    "Observed identical device fingerprint across two accounts during Scenario B window. "
                    "Requires corroboration with KYC and transfer evidence; not proof of common control."
                ),
            }
        )

    # 6. Secondary Scenario B Cohort: GRP-025 (5 connected accounts)
    grp025_accounts = ["ACC-025-01", "ACC-025-02", "ACC-025-03", "ACC-025-04", "ACC-025-05"]
    for idx, aid in enumerate(grp025_accounts, start=1):
        cid = f"CUST-025-{idx:02d}"
        customers.append(
            {
                "id": cid,
                "name": f"{FIRST_NAMES[(idx + 14) % len(FIRST_NAMES)]} {LAST_NAMES[(idx + 3) % len(LAST_NAMES)]}",
                "segment": "self_employed",
                "kyc_risk_tier": "standard",
                "home_city": "Hyderabad",
                "is_synthetic_supplement": True,
            }
        )
        accounts.append(
            {
                "id": aid,
                "customer_id": cid,
                "account_type": "current" if idx == 1 else "savings",
                "opened_day": int(-rng.integers(120, 380)),
                "scenario_group_id": "GRP-025",
                "subgroup_label": "fan_in_hub_subgroup",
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
        dev_id = f"DEV-0220" if aid in ("ACC-025-01", "ACC-025-03") else f"DEV-{(idx * 17) % 200 + 1:04d}"
        account_device[aid] = dev_id
        entity_links.append(
            {
                "source_id": aid,
                "source_type": "account",
                "target_id": dev_id,
                "target_type": "device",
                "relation_type": "uses_device",
                "evidence_type": "inferred_association",
                "confidence": 0.75,
                "uncertainty_note": "Shared device telemetry; treat as corroborating clue pending review.",
            }
        )

    # 7. Beneficiaries (120 routine + 6 corporate + 6 new for GRP-024 + 4 new for GRP-025)
    routine_beneficiaries: list[str] = []
    for i in range(1, 121):
        bid = f"BEN-{i:04d}"
        routine_beneficiaries.append(bid)
        beneficiaries.append(
            {
                "id": bid,
                "name": f"Beneficiary {i:03d} ({LAST_NAMES[i % len(LAST_NAMES)]})",
                "bank_code": str(rng.choice(["HDFC", "ICIC", "SBIN", "AXIS", "KOTK"])),
                "category": "external_individual",
                "first_seen_day": 0,
            }
        )

    corp_beneficiaries = [f"BEN-CORP-{i:02d}" for i in range(1, 7)]
    for i, bid in enumerate(corp_beneficiaries, start=1):
        beneficiaries.append(
            {
                "id": bid,
                "name": f"Verified Wholesale Vendor {i:02d}",
                "bank_code": "ICIC",
                "category": "supplier_corporate",
                "first_seen_day": 0,
            }
        )

    grp024_new_bens = [f"BEN-NEW-024-{i}" for i in range(1, 7)]
    for i, bid in enumerate(grp024_new_bens, start=1):
        beneficiaries.append(
            {
                "id": bid,
                "name": f"External Recipient N24-{i}",
                "bank_code": str(rng.choice(["YESB", "INDB", "PYTM", "EXTB"])),
                "category": "newly_observed_external",
                "first_seen_day": 47,
            }
        )

    grp025_new_bens = [f"BEN-NEW-025-{i}" for i in range(1, 5)]
    for i, bid in enumerate(grp025_new_bens, start=1):
        beneficiaries.append(
            {
                "id": bid,
                "name": f"External Recipient N25-{i}",
                "bank_code": str(rng.choice(["YESB", "AIRP", "EXTB"])),
                "category": "newly_observed_external",
                "first_seen_day": 49,
            }
        )

    # Consistent alias uncertainty link between two external beneficiaries
    entity_links.append(
        {
            "source_id": "BEN-NEW-024-2",
            "source_type": "beneficiary",
            "target_id": "BEN-NEW-024-5",
            "target_type": "beneficiary",
            "relation_type": "alias_match",
            "evidence_type": "inferred_association",
            "confidence": 0.61,
            "uncertainty_note": (
                "Fuzzy beneficiary name/IFSC prefix similarity suggests possible related recipient; "
                "requires manual KYC confirmation."
            ),
        }
    )

    # Pre-assign stable home beneficiaries & peers per base account
    acct_home_bens: dict[str, list[str]] = {}
    acct_home_merchants: dict[str, list[str]] = {}
    acct_home_peers: dict[str, list[str]] = {}
    merchant_ids = [m["id"] for m in merchants]

    for aid in base_account_ids:
        acct_home_bens[aid] = list(rng.choice(routine_beneficiaries, size=3, replace=False))
        acct_home_merchants[aid] = list(rng.choice(merchant_ids, size=4, replace=False))
        acct_home_peers[aid] = list(rng.choice([x for x in base_account_ids if x != aid], size=2, replace=False))

    for aid in grp024_accounts + grp025_accounts:
        acct_home_bens[aid] = list(rng.choice(routine_beneficiaries[:40], size=2, replace=False))
        acct_home_merchants[aid] = list(rng.choice(merchant_ids[:30], size=3, replace=False))

    # Subset of unrelated accounts that participate in Scenario A seasonal surge (~65%)
    seasonal_accounts = set(
        rng.choice(base_account_ids, size=int(len(base_account_ids) * 0.65), replace=False).tolist()
    )

    # 8. Routine baseline transaction stream across ALL 60 days
    # Mean baseline amount ~INR 2,400; Scenario A widespread surge pushes mean ~INR 3,700.
    for day in range(60):
        is_scen_a = 30 <= day <= 44
        # Normal activity across base accounts (~230-260 normal txs/day -> ~15,000 normal txs)
        active_today = rng.choice(base_account_ids, size=245, replace=False)
        for aid in active_today:
            # Base amount distribution centered near ~2,400
            amt = float(rng.lognormal(mean=7.52, sigma=0.68))
            amt = min(amt, 18000.0)
            if is_scen_a and aid in seasonal_accounts:
                # Widespread legitimate festive spending surge
                amt *= float(rng.uniform(1.55, 2.15))

            r = rng.random()
            hour = int(rng.integers(8, 22))
            minute = int(rng.integers(0, 60))
            dev = account_device[aid]

            if r < 0.48:
                target = str(rng.choice(acct_home_merchants[aid]))
                add_tx(day, hour, minute, aid, target, "merchant", amt, "payment", dev, "card" if rng.random() < 0.4 else "mobile",
                       is_suspicious=0, typology="seasonal_legitimate" if (is_scen_a and aid in seasonal_accounts) else "normal")
            elif r < 0.84:
                target = str(rng.choice(acct_home_bens[aid]))
                add_tx(day, hour, minute, aid, target, "beneficiary", amt, "transfer", dev, "mobile",
                       is_suspicious=0, typology="seasonal_legitimate" if (is_scen_a and aid in seasonal_accounts) else "normal")
            else:
                target = str(rng.choice(acct_home_peers[aid]))
                add_tx(day, hour, minute, aid, target, "account", amt, "transfer", dev, "upi",
                       is_suspicious=0, typology="seasonal_legitimate" if (is_scen_a and aid in seasonal_accounts) else "normal")

        # Additional legitimate festive purchases in Scenario A so broad frequency also shifts
        if is_scen_a:
            extra_seasonal = rng.choice(list(seasonal_accounts), size=70, replace=False)
            for aid in extra_seasonal:
                amt = float(rng.uniform(2800.0, 6200.0))
                target = str(rng.choice(acct_home_merchants[aid]))
                add_tx(day, int(rng.integers(10, 22)), int(rng.integers(0, 60)), aid, target, "merchant", amt, "payment",
                       account_device[aid], "card", is_suspicious=0, typology="seasonal_legitimate")

        # Stable baseline activity for GRP-024 and GRP-025 during Days 1-45 (quiet normal history!)
        if day < 46:
            for aid in grp024_accounts + grp025_accounts:
                if rng.random() < 0.28:
                    target = str(rng.choice(acct_home_merchants[aid]))
                    add_tx(day, int(rng.integers(9, 20)), int(rng.integers(0, 60)), aid, target, "merchant",
                           float(rng.uniform(900.0, 2800.0)), "payment", account_device[aid], "mobile")
                if rng.random() < 0.16:
                    target = str(rng.choice(acct_home_bens[aid]))
                    add_tx(day, int(rng.integers(9, 20)), int(rng.integers(0, 60)), aid, target, "beneficiary",
                           float(rng.uniform(1100.0, 3100.0)), "transfer", account_device[aid], "mobile")

        # Routine legitimate supplier chain activity for GRP-LEGIT-01
        # Moderate baseline in Reference, festive bump in Scenario A, normal in Scenario B
        corp_n = 3 if not is_scen_a else 6
        for _ in range(corp_n):
            i = int(rng.integers(0, 3))
            src = legit_corp_accounts[i]
            dst = legit_corp_accounts[i + 1]
            mult = 1.65 if is_scen_a else 1.0
            add_tx(day, int(rng.integers(10, 17)), int(rng.integers(0, 60)), src, dst, "account",
                   float(rng.uniform(4200.0, 7500.0)) * mult, "transfer", account_device[src], "web",
                   is_suspicious=0, typology="seasonal_legitimate" if is_scen_a else "normal",
                   scenario_group_id="GRP-LEGIT-01" if is_scen_a else None)
            if rng.random() < 0.5:
                ben = str(rng.choice(corp_beneficiaries))
                add_tx(day, int(rng.integers(11, 18)), int(rng.integers(0, 60)), dst, ben, "beneficiary",
                       float(rng.uniform(3500.0, 6800.0)) * mult, "transfer", account_device[dst], "web",
                       is_suspicious=0, typology="seasonal_legitimate" if is_scen_a else "normal",
                       scenario_group_id="GRP-LEGIT-01" if is_scen_a else None)

    # 9. Historical Suspicious Typologies in Reference Window (Days 1-29) & sparse background in Days 30-59
    # Crucial for clean chronological XGBoost training without leaking Scenario B's coordinated groups.
    hist_pool = base_account_ids[20:220]
    susp_days = list(range(3, 30)) + [32, 35, 39, 42, 48, 52, 57]
    for day in susp_days:
        # 2-4 suspicious micro-episodes per active day in reference; 1 sparse episode in Scenario A/B
        n_ep = int(rng.integers(3, 5)) if day < 30 else 1
        for _ in range(n_ep):
            pattern = str(rng.choice(["rapid_pass_through", "fan_out", "mule_chain"], p=[0.42, 0.33, 0.25]))
            hub = str(rng.choice(hist_pool))
            feeder = str(rng.choice([a for a in hist_pool if a != hub]))
            base_h = int(rng.integers(0, 23))
            base_m = int(rng.integers(0, 35))
            if pattern == "rapid_pass_through":
                amt = float(rng.uniform(11500.0, 28000.0))
                add_tx(day, base_h, base_m, feeder, hub, "account", amt, "transfer",
                       account_device[feeder], "mobile", is_suspicious=1, typology="rapid_pass_through")
                # Rapid onward hop within 18-65 minutes to a brand-new external beneficiary
                hop_dt = _ts(day, base_h, base_m) + timedelta(minutes=int(rng.integers(18, 65)))
                new_ben = str(rng.choice(routine_beneficiaries[85:]))
                add_tx(hop_dt.day - SIM_START_DATE.day, hop_dt.hour, hop_dt.minute, hub, new_ben, "beneficiary",
                       amt * float(rng.uniform(0.90, 0.98)), "transfer", account_device[hub], "mobile",
                       is_suspicious=1, typology="rapid_pass_through")
            elif pattern == "fan_out":
                n_out = int(rng.integers(3, 5))
                total_amt = float(rng.uniform(22000.0, 42000.0))
                add_tx(day, base_h, base_m, feeder, hub, "account", total_amt, "transfer",
                       account_device[feeder], "upi", is_suspicious=1, typology="fan_out")
                for k in range(n_out):
                    hop_dt = _ts(day, base_h, base_m) + timedelta(minutes=15 + k * 22)
                    ben = str(rng.choice(routine_beneficiaries[70:]))
                    add_tx(hop_dt.day - SIM_START_DATE.day, hop_dt.hour, hop_dt.minute, hub, ben, "beneficiary",
                           (total_amt / n_out) * float(rng.uniform(0.88, 1.0)), "transfer",
                           account_device[hub], "mobile", is_suspicious=1, typology="fan_out")
            else:
                relay = str(rng.choice([a for a in hist_pool if a not in (hub, feeder)]))
                amt = float(rng.uniform(9500.0, 21000.0))
                add_tx(day, base_h, base_m, feeder, hub, "account", amt, "transfer",
                       account_device[feeder], "mobile", is_suspicious=1, typology="mule_chain")
                h1 = _ts(day, base_h, base_m) + timedelta(minutes=int(rng.integers(14, 42)))
                add_tx(h1.day - SIM_START_DATE.day, h1.hour, h1.minute, hub, relay, "account",
                       amt * 0.96, "transfer", account_device[hub], "mobile", is_suspicious=1, typology="mule_chain")
                h2 = h1 + timedelta(minutes=int(rng.integers(12, 38)))
                ben = str(rng.choice(routine_beneficiaries[80:]))
                add_tx(h2.day - SIM_START_DATE.day, h2.hour, h2.minute, relay, ben, "beneficiary",
                       amt * 0.93, "transfer", account_device[relay], "mobile", is_suspicious=1, typology="mule_chain")

    # 10. Scenario B Primary Coordinated Group: GRP-024 (Report #024)
    # EXACT DESIGN: 8 connected accounts, 2 connected subgroups, 6 new beneficiaries, 24 relevant transactions.
    grp024_tx_ids: list[str] = []
    # Subgroup A internal collection & bridge to Subgroup B (Days 47-56)
    g24_events = [
        # (day, hour, min, src, dst, dst_type, amt, tx_type)
        # Wave 1 (Days 47-48): Subgroup A internal consolidation + bridge to B1, B2
        (47, 14, 10, "ACC-024-A1", "ACC-024-A2", "account", 8400.0, "transfer"),
        (47, 14, 42, "ACC-024-A2", "ACC-024-B1", "account", 8150.0, "transfer"),
        (47, 15, 18, "ACC-024-B1", "BEN-NEW-024-1", "beneficiary", 7900.0, "transfer"),
        (47, 21, 5, "ACC-024-A3", "ACC-024-A4", "account", 6200.0, "transfer"),
        (47, 21, 39, "ACC-024-A4", "ACC-024-B2", "account", 6050.0, "transfer"),
        (47, 22, 12, "ACC-024-B2", "BEN-NEW-024-2", "beneficiary", 5850.0, "transfer"),
        # Wave 2 (Days 49-51): Accelerating frequency across both subgroups
        (49, 11, 8, "ACC-024-A1", "ACC-024-A3", "account", 9100.0, "transfer"),
        (49, 11, 44, "ACC-024-A3", "BEN-NEW-024-3", "beneficiary", 8700.0, "transfer"),
        (49, 16, 20, "ACC-024-A2", "ACC-024-A4", "account", 7300.0, "transfer"),
        (49, 16, 51, "ACC-024-A4", "ACC-024-B3", "account", 7100.0, "transfer"),
        (49, 17, 26, "ACC-024-B3", "BEN-NEW-024-4", "beneficiary", 6900.0, "transfer"),
        (50, 23, 14, "ACC-024-B1", "ACC-024-B4", "account", 5400.0, "transfer"),
        (50, 23, 47, "ACC-024-B4", "BEN-NEW-024-5", "beneficiary", 5250.0, "transfer"),
        # Wave 3 (Days 52-55): Cross-subgroup rapid onward exits
        (52, 9, 15, "ACC-024-A1", "ACC-024-A2", "account", 10200.0, "transfer"),
        (52, 9, 52, "ACC-024-A2", "ACC-024-B2", "account", 9850.0, "transfer"),
        (52, 10, 21, "ACC-024-B2", "BEN-NEW-024-6", "beneficiary", 9400.0, "transfer"),
        (53, 19, 4, "ACC-024-A3", "ACC-024-B3", "account", 8800.0, "transfer"),
        (53, 19, 36, "ACC-024-B3", "BEN-NEW-024-1", "beneficiary", 8450.0, "transfer"),
        (54, 13, 10, "ACC-024-A4", "ACC-024-B4", "account", 9600.0, "transfer"),
        (54, 13, 41, "ACC-024-B4", "BEN-NEW-024-3", "beneficiary", 9300.0, "transfer"),
        # Wave 4 (Days 55-56): Additional exit burst — keep amounts moderate so global mean barely moves
        (55, 22, 12, "ACC-024-A2", "BEN-NEW-024-4", "beneficiary", 6400.0, "transfer"),
        (55, 22, 48, "ACC-024-B1", "BEN-NEW-024-5", "beneficiary", 6150.0, "transfer"),
        (56, 15, 20, "ACC-024-B2", "BEN-NEW-024-2", "beneficiary", 7050.0, "transfer"),
        (56, 16, 4, "ACC-024-B3", "BEN-NEW-024-6", "beneficiary", 6800.0, "transfer"),
    ]
    for day, hh, mm, src, dst, dtype, amt, ttype in g24_events:
        # Mark a mix of delay days so Feedback delayed-label experiments feel authentic
        tid = add_tx(
            day, hh, mm, src, dst, dtype, amt, ttype,
            device_id=account_device[src],
            channel="mobile",
            is_suspicious=1,
            typology="coordinated_network_024",
            scenario_group_id="GRP-024",
            delay_days=int(rng.integers(7, 19)),
        )
        grp024_tx_ids.append(tid)

    # 11. Scenario B Secondary Coordinated Group: GRP-025 (Report #025)
    # 5 connected accounts, 4 new beneficiaries, rapid pass-through ring
    grp025_tx_ids: list[str] = []
    g25_events = [
        (49, 13, 5, "ACC-025-02", "ACC-025-01", "account", 7600.0, "transfer"),
        (49, 13, 41, "ACC-025-01", "BEN-NEW-025-1", "beneficiary", 7300.0, "transfer"),
        (50, 17, 12, "ACC-025-03", "ACC-025-01", "account", 8100.0, "transfer"),
        (50, 17, 48, "ACC-025-01", "BEN-NEW-025-2", "beneficiary", 7850.0, "transfer"),
        (51, 10, 20, "ACC-025-04", "ACC-025-05", "account", 6900.0, "transfer"),
        (51, 10, 56, "ACC-025-05", "BEN-NEW-025-3", "beneficiary", 6650.0, "transfer"),
        (53, 14, 15, "ACC-025-05", "ACC-025-01", "account", 7400.0, "transfer"),
        (53, 14, 49, "ACC-025-01", "BEN-NEW-025-4", "beneficiary", 7150.0, "transfer"),
        (54, 21, 5, "ACC-025-02", "ACC-025-03", "account", 5900.0, "transfer"),
        (54, 21, 38, "ACC-025-03", "BEN-NEW-025-2", "beneficiary", 5650.0, "transfer"),
        (55, 16, 10, "ACC-025-04", "ACC-025-01", "account", 6700.0, "transfer"),
        (55, 16, 42, "ACC-025-01", "BEN-NEW-025-1", "beneficiary", 6450.0, "transfer"),
        (56, 11, 25, "ACC-025-03", "BEN-NEW-025-3", "beneficiary", 6100.0, "transfer"),
        (57, 14, 30, "ACC-025-05", "BEN-NEW-025-4", "beneficiary", 5950.0, "transfer"),
    ]
    for day, hh, mm, src, dst, dtype, amt, ttype in g25_events:
        tid = add_tx(
            day, hh, mm, src, dst, dtype, amt, ttype,
            device_id=account_device[src],
            channel="mobile",
            is_suspicious=1,
            typology="coordinated_network_025",
            scenario_group_id="GRP-025",
            delay_days=int(rng.integers(8, 20)),
        )
        grp025_tx_ids.append(tid)

    # Sort all transactions chronologically
    transactions.sort(key=lambda t: (t["timestamp"], t["id"]))

    ground_truth_groups = {
        "GRP-024": {
            "window_key": "scenario_b",
            "is_coordinated_suspicious": True,
            "accounts": grp024_accounts,
            "subgroups": {"collection_subgroup": grp024_sub_a, "layering_exit_subgroup": grp024_sub_b},
            "new_beneficiaries": grp024_new_bens,
            "transaction_ids": grp024_tx_ids,
            "onset_day": 47,
        },
        "GRP-025": {
            "window_key": "scenario_b",
            "is_coordinated_suspicious": True,
            "accounts": grp025_accounts,
            "subgroups": {"fan_in_hub_subgroup": grp025_accounts},
            "new_beneficiaries": grp025_new_bens,
            "transaction_ids": grp025_tx_ids,
            "onset_day": 49,
        },
        "GRP-LEGIT-01": {
            "window_key": "scenario_a",
            "is_coordinated_suspicious": False,
            "accounts": legit_corp_accounts,
            "subgroups": {"legitimate_supplier_chain": legit_corp_accounts},
            "new_beneficiaries": [],
            "transaction_ids": [t["id"] for t in transactions if t["scenario_group_id"] == "GRP-LEGIT-01"],
            "onset_day": 30,
        },
    }

    return GeneratedDataset(
        customers=customers,
        accounts=accounts,
        beneficiaries=beneficiaries,
        devices=devices,
        merchants=merchants,
        entity_links=entity_links,
        transactions=transactions,
        ground_truth_groups=ground_truth_groups,
    )


def seed_database(db: Session, dataset: GeneratedDataset) -> None:
    """Persist a GeneratedDataset cleanly into SQLAlchemy tables."""
    db.bulk_insert_mappings(Customer, dataset.customers)
    db.bulk_insert_mappings(Account, dataset.accounts)
    db.bulk_insert_mappings(Beneficiary, dataset.beneficiaries)
    db.bulk_insert_mappings(Device, dataset.devices)
    db.bulk_insert_mappings(Merchant, dataset.merchants)
    db.bulk_insert_mappings(EntityLink, dataset.entity_links)
    db.bulk_insert_mappings(Transaction, dataset.transactions)
    db.commit()


def export_dataset_to_csv(dataset: GeneratedDataset, out_dir: Path) -> None:
    """Export generated dataset in AMLSim-friendly CSV format."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in [
        ("customers.csv", dataset.customers),
        ("accounts.csv", dataset.accounts),
        ("beneficiaries.csv", dataset.beneficiaries),
        ("devices.csv", dataset.devices),
        ("merchants.csv", dataset.merchants),
        ("entity_links.csv", dataset.entity_links),
        ("transactions.csv", dataset.transactions),
    ]:
        if not rows:
            continue
        with (out_dir / name).open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            for row in rows:
                serial = {
                    k: (v.isoformat() if isinstance(v, datetime) else v)
                    for k, v in row.items()
                }
                writer.writerow(serial)
