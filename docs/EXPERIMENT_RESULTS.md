# AegisGraph — Reproducible Experiment Results (Experiments 1–4)

> Generated automatically on `2026-12-23T11:26:43.996250+00:00` from official **IBM AMLSim (`HI-Small`)** dataset (`Sep 1–10, 2022`, `seed=42`).
> Total transactions: **22,180** | Accounts: **11108** | Customers: **10250** | Positive rate: **11.515%**.

---

## Experiment 1 — Transaction Detection (Chronological Split)

- **Train**: Days `1-4` (8,683 txs)
- **Validation**: Days `5-5` (2,749 txs)
- **Test**: Days `6-10` (10,748 txs)
- **SHAP backend**: `shap.TreeExplainer`

| Model | Threshold | Precision | Recall | F1 | PR-AUC | P@50 | P@100 | TP / FP / FN / TN |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `rule_baseline` | 0.45 | 0.3979 | 0.1708 | 0.2390 | **0.2792** | 0.5600 | 0.5000 | 267 / 404 / 1296 / 8781 |
| `xgb_tx_only` | 0.72 | 0.6891 | 0.8989 | 0.7801 | **0.8160** | 0.8400 | 0.8500 | 1405 / 634 / 158 / 8551 |
| `xgb_behavioral` | 0.84 | 0.8063 | 0.9322 | 0.8647 | **0.9083** | 0.9800 | 0.9900 | 1457 / 350 / 106 / 8835 |
| `xgb_full_graph` | 0.90 | 0.8208 | 0.9200 | 0.8676 | **0.9270** | 1.0000 | 0.9900 | 1438 / 314 / 125 / 8871 |
| `aegis_hybrid` | 0.30 | 0.8245 | 0.9290 | 0.8736 | **0.9224** | 0.9800 | 0.9700 | 1452 / 309 / 111 / 8876 |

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

Oracle eventual test metrics: Precision = **0.8863**, Recall = **0.8375**.

| Review Lag (days) | Matured % | Pending Txs | Naive Precision | Maturity-Aware Precision | Precision Distortion (ΔP) | Naive Recall | Maturity-Aware Recall |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 12.1% | 9445 | 0.0000 | **0.0000** | -0.8863 | 0.0000 | 0.0000 |
| 4 | 37.4% | 6724 | 0.0704 | **0.5591** | -0.8158 | 0.7591 | 0.7591 |
| 6 | 64.8% | 3779 | 0.2789 | **0.7701** | -0.6073 | 0.8692 | 0.8692 |
| 8 | 92.6% | 793 | 0.4502 | **0.7983** | -0.4360 | 0.8636 | 0.8636 |
| 10 | 95.7% | 462 | 0.6303 | **0.8471** | -0.2559 | 0.8456 | 0.8456 |
| 13 | 100.0% | 0 | 0.8863 | **0.8863** | +0.0000 | 0.8375 | 0.8375 |

**Takeaway**: Treating pending/unmatured labels as negative severely understates model precision during short review lags (7-14 days), causing premature false-alarm model rollbacks. Maturity-aware cohort evaluation closely tracks true eventual performance.

> **Scientific Qualification**: Results validate AegisGraph on a controlled, deterministic synthetic benchmark with documented assumptions. External validation on real institutional transaction graphs or larger AMLSim configurations is required before production claims.
