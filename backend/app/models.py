"""ORM models for AegisGraph temporal financial-crime intelligence."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class Customer(Base):
    __tablename__ = "customers"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    segment: Mapped[str] = mapped_column(String(64), nullable=False)
    kyc_risk_tier: Mapped[str] = mapped_column(String(32), default="standard")
    home_city: Mapped[str] = mapped_column(String(64), default="Mumbai")
    is_synthetic_supplement: Mapped[bool] = mapped_column(Boolean, default=True)


class Account(Base):
    __tablename__ = "accounts"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    customer_id: Mapped[str] = mapped_column(String(64), ForeignKey("customers.id"), index=True)
    account_type: Mapped[str] = mapped_column(String(48), default="savings")
    opened_day: Mapped[int] = mapped_column(Integer, default=-180)
    scenario_group_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    subgroup_label: Mapped[str | None] = mapped_column(String(64), nullable=True)


class Beneficiary(Base):
    __tablename__ = "beneficiaries"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    bank_code: Mapped[str] = mapped_column(String(32), default="EXTBK")
    category: Mapped[str] = mapped_column(String(48), default="external_individual")
    first_seen_day: Mapped[int] = mapped_column(Integer, default=0)


class Device(Base):
    __tablename__ = "devices"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    device_type: Mapped[str] = mapped_column(String(48), default="mobile_android")
    os_fingerprint: Mapped[str] = mapped_column(String(64), default="android-14")
    is_synthetic_supplement: Mapped[bool] = mapped_column(Boolean, default=True)


class Merchant(Base):
    __tablename__ = "merchants"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    mcc_category: Mapped[str] = mapped_column(String(64), default="retail")
    is_synthetic_supplement: Mapped[bool] = mapped_column(Boolean, default=True)


class EntityLink(Base):
    __tablename__ = "entity_links"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_id: Mapped[str] = mapped_column(String(64), index=True)
    source_type: Mapped[str] = mapped_column(String(32))
    target_id: Mapped[str] = mapped_column(String(64), index=True)
    target_type: Mapped[str] = mapped_column(String(32))
    relation_type: Mapped[str] = mapped_column(String(48))  # owns, uses_device, alias_match
    evidence_type: Mapped[str] = mapped_column(String(32))  # direct_observed, inferred_association
    confidence: Mapped[float] = mapped_column(Float, default=1.0)
    uncertainty_note: Mapped[str | None] = mapped_column(Text, nullable=True)


class Transaction(Base):
    __tablename__ = "transactions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    day_index: Mapped[int] = mapped_column(Integer, index=True)
    window_tag: Mapped[str] = mapped_column(String(32), index=True)  # reference, scenario_a, scenario_b

    sender_account_id: Mapped[str] = mapped_column(String(64), index=True)
    receiver_id: Mapped[str] = mapped_column(String(64), index=True)
    receiver_type: Mapped[str] = mapped_column(String(32))  # account, beneficiary, merchant
    device_id: Mapped[str | None] = mapped_column(String(64), nullable=True)

    amount: Mapped[float] = mapped_column(Float, nullable=False)
    tx_type: Mapped[str] = mapped_column(String(32), nullable=False)  # transfer, payment, payroll, cash_out
    channel: Mapped[str] = mapped_column(String(32), default="mobile")

    # Ground-truth & delayed feedback metadata (for evaluation only, NEVER fed as features)
    is_suspicious: Mapped[int] = mapped_column(Integer, default=0, index=True)
    typology: Mapped[str] = mapped_column(String(64), default="normal")
    scenario_group_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    label_delay_days: Mapped[int] = mapped_column(Integer, default=7)
    label_available_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


class AlertScore(Base):
    __tablename__ = "alert_scores"

    transaction_id: Mapped[str] = mapped_column(String(64), ForeignKey("transactions.id"), primary_key=True)
    window_tag: Mapped[str] = mapped_column(String(32), index=True)
    rule_score: Mapped[float] = mapped_column(Float, default=0.0)
    triggered_rules: Mapped[list] = mapped_column(JSON, default=list)
    xgb_tx_score: Mapped[float] = mapped_column(Float, default=0.0)
    risk_score: Mapped[float] = mapped_column(Float, index=True)  # Primary uncalibrated risk ranking score
    shap_contributions: Mapped[list] = mapped_column(JSON, default=list)
    feature_snapshot: Mapped[dict] = mapped_column(JSON, default=dict)
    model_version: Mapped[str] = mapped_column(String(64), default="xgb_behavioral_v1")


class DriftReport(Base):
    __tablename__ = "drift_reports"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    window_key: Mapped[str] = mapped_column(String(32), index=True)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    classification: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(64), nullable=False)
    rank: Mapped[int] = mapped_column(Integer, default=1)
    attribution_share: Mapped[float] = mapped_column(Float, default=0.0)
    concentration_lift: Mapped[float] = mapped_column(Float, default=1.0)
    mean_change_score: Mapped[float] = mapped_column(Float, default=0.0)
    accounts_count: Mapped[int] = mapped_column(Integer, default=0)
    relevant_transactions_count: Mapped[int] = mapped_column(Integer, default=0)
    new_beneficiaries_count: Mapped[int] = mapped_column(Integer, default=0)
    subgroups_count: Mapped[int] = mapped_column(Integer, default=1)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    interpretation: Mapped[str] = mapped_column(Text, nullable=False)
    payload: Mapped[dict] = mapped_column(JSON, default=dict)


class CaseFeedback(Base):
    __tablename__ = "case_feedback"

    case_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    reviewer: Mapped[str] = mapped_column(String(120), default="Analyst Team")
    decision: Mapped[str] = mapped_column(String(48), index=True)
    # pending | under_investigation | confirmed_suspicious | likely_legitimate | inconclusive
    drift_report_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    related_transaction_ids: Mapped[list] = mapped_column(JSON, default=list)
    related_entity_ids: Mapped[list] = mapped_column(JSON, default=list)
    evidence_references: Mapped[list] = mapped_column(JSON, default=list)
    notes: Mapped[str] = mapped_column(Text, default="")
    label_available_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    prioritisation_quadrant: Mapped[str] = mapped_column(String(48), default="review")


class ModelApprovalState(Base):
    __tablename__ = "model_approvals"

    model_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    display_name: Mapped[str] = mapped_column(String(160))
    role: Mapped[str] = mapped_column(String(32))  # baseline, champion, challenger
    threshold: Mapped[float] = mapped_column(Float, default=0.52)
    approval_status: Mapped[str] = mapped_column(String(64), default="proposed_awaiting_review")
    approved_by: Mapped[str | None] = mapped_column(String(120), nullable=True)
    approval_notes: Mapped[str] = mapped_column(Text, default="")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
