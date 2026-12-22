# AegisGraph — Reproducible Experiment Results (Experiments 1–4)

> Generated automatically on `2026-12-22T18:02:52.915552+00:00` from official **IBM AMLSim (`HI-Small`)** dataset (`Sep 1–10, 2022`, `seed=42`).
> Total transactions: **22,180** | Accounts: **11108** | Customers: **10250** | Positive rate: **11.515%**.

---

## Experiment 1 — Transaction Detection (Chronological Split)

- **Train**: Days `1-4` (8,683 txs)
- **Validation**: Days `5-5` (2,749 txs)
- **Test**: Days `6-60` (10,748 txs)
- **SHAP backend**: `shap.TreeExplainer`

| Model | Threshold | Precision | Recall | F1 | PR-AUC | P@50 | P@100 | TP / FP / FN / TN |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `rule_baseline` | 0.45 | 0.3979 | 0.1708 | 0.2390 | **0.2792** | 0.5600 | 0.5000 | 267 / 404 / 1296 / 8781 |
| `xgb_tx_only` | 0.55 | 0.5590 | 0.9757 | 0.7108 | **0.7645** | 0.9600 | 0.9100 | 1525 / 1203 / 38 / 7982 |
| `xgb_behavioral` | 0.50 | 0.7109 | 0.9878 | 0.8268 | **0.9185** | 0.9800 | 0.9900 | 1544 / 628 / 19 / 8557 |
| `aegis_hybrid` | 0.50 | 0.7296 | 0.9859 | 0.8386 | **0.9091** | 0.9600 | 0.9800 | 1541 / 571 / 22 / 8614 |

---

## Experiment 2 — Graph-Aware Drift Attribution (Primary Research Experiment)

Evaluated against **126 emerging ground-truth IBM AMLSim laundering patterns** in Sep 6–10 (1097 accounts, 925 transactions) and Scenario A counterfactual seasonal surge.

| Method | Group Precision | Group Recall | Entity Recovery F1 | Evidence Precision | False Attribution Rate | Detection Delay (d) |
|---|---:|---:|---:|---:|---:|---:|
| **Conventional Global Drift (PSI/KS)** | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | N/A |
| **Account-Level Change Only (no graph grouping)** | 0.0000 | 0.0000 | 0.3383 | 0.3183 | 0.1371 | 2.0 |
| **Graph-Aware Drift Attribution (AegisGraph)** | 0.8750 | 0.0476 | 0.0736 | 0.6349 | 0.0000 | 1.5 |

### Top Discovered Report Verification (`RPT-SCENARIO_B-001` — Network Change Report #001 (PAT-213))
- **Accounts recovered**: 9
- **Relevant transactions retrieved**: 26
- **New external counterparties**: 1
- **Connected subgroups**: 1
- **Attribution share ($A_G$)**: 0.43% (3.6× population share)

---

## Experiment 3 — Investigation Usefulness (PAT-213 (SCATTER-GATHER) reconstruction via RPT-SCENARIO_B-001)

| Investigation View | Relevant Entities | Coverage % | Irrelevant Connections | Chronological Completeness % | Clicks/Hops to Full Group |
|---|---:|---:|---:|---:|---:|
| Single Transaction Alert Only | 2/10 | 20.0% | 0 | 6.2% | 5 |
| AegisGraph CONNECT + MONITOR View | 9/10 | 90.0% | 0 | 68.8% | 1 |

---

## Experiment 4 — Delayed Feedback Evaluation (Naive vs Maturity-Aware)

Oracle eventual test metrics: Precision = **0.7296**, Recall = **0.9859**.

| Review Lag (days) | Matured % | Pending Txs | Naive Precision | Maturity-Aware Precision | Precision Distortion (ΔP) | Naive Recall | Maturity-Aware Recall |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 12.1% | 9445 | 0.0000 | **0.0000** | -0.7296 | 0.0000 | 0.0000 |
| 4 | 37.4% | 6724 | 0.0634 | **0.3300** | -0.6662 | 0.9781 | 0.9781 |
| 6 | 64.8% | 3779 | 0.2221 | **0.5282** | -0.5076 | 0.9895 | 0.9895 |
| 8 | 92.6% | 793 | 0.3598 | **0.5710** | -0.3698 | 0.9870 | 0.9870 |
| 10 | 95.7% | 462 | 0.5137 | **0.6552** | -0.2159 | 0.9855 | 0.9855 |
| 13 | 100.0% | 0 | 0.7296 | **0.7296** | +0.0000 | 0.9859 | 0.9859 |

**Takeaway**: Treating pending/unmatured labels as negative severely understates model precision during short review lags (7-14 days), causing premature false-alarm model rollbacks. Maturity-aware cohort evaluation closely tracks true eventual performance.

> **Scientific Qualification**: Results validate AegisGraph on a controlled, deterministic synthetic benchmark with documented assumptions. External validation on real institutional transaction graphs or larger AMLSim configurations is required before production claims.
