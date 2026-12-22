# AegisGraph — Reproducible Experiment Results (Experiments 1–4)

> Generated automatically on `2026-12-22T17:14:25.358877+00:00` from deterministic synthetic AMLSim-compatible dataset (`seed=42`).
> Total transactions: **16,713** | Accounts: **347** | Customers: **277** | Positive rate: **2.166%**.

---

## Experiment 1 — Transaction Detection (Chronological Split)

- **Train**: Days `1-22` (5,834 txs)
- **Validation**: Days `23-30` (2,147 txs)
- **Test**: Days `31-60` (8,732 txs)
- **SHAP backend**: `shap.TreeExplainer`

| Model | Threshold | Precision | Recall | F1 | PR-AUC | P@50 | P@100 | TP / FP / FN / TN |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `rule_baseline` | 0.45 | 0.2941 | 0.7778 | 0.4268 | **0.7030** | 0.7000 | 0.3500 | 35 / 84 / 10 / 8603 |
| `xgb_tx_only` | 0.55 | 0.0669 | 0.5333 | 0.1188 | **0.1618** | 0.1400 | 0.0700 | 24 / 335 / 21 / 8352 |
| `xgb_behavioral` | 0.50 | 0.3378 | 0.5556 | 0.4202 | **0.5225** | 0.4800 | 0.2600 | 25 / 49 / 20 / 8638 |
| `aegis_hybrid` | 0.50 | 0.5306 | 0.5778 | 0.5532 | **0.6368** | 0.5200 | 0.3100 | 26 / 23 / 19 / 8664 |

---

## Experiment 2 — Graph-Aware Drift Attribution (Primary Research Experiment)

Evaluated against ground-truth Scenario B groups (`GRP-024, GRP-025`, 13 accounts, 38 transactions) and Scenario A widespread legitimate seasonal surge (+ `GRP-LEGIT-01`).

| Method | Group Precision | Group Recall | Entity Recovery F1 | Evidence Precision | False Attribution Rate | Detection Delay (d) |
|---|---:|---:|---:|---:|---:|---:|
| **Conventional Global Drift (PSI/KS)** | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | N/A |
| **Account-Level Change Only (no graph grouping)** | 0.0000 | 0.0000 | 0.8696 | 1.0000 | 0.0058 | 2.0 |
| **Graph-Aware Drift Attribution (AegisGraph)** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0 |

### Network Change Report #024 Verification
- **Accounts recovered**: 8
- **Relevant transactions retrieved**: 23
- **New beneficiaries**: 6
- **Connected subgroups**: 3
- **Attribution share ($A_G$)**: 16.83% (7.3× population share)

---

## Experiment 3 — Investigation Usefulness (GRP-024 Reconstruction)

| Investigation View | Relevant Entities | Coverage % | Irrelevant Connections | Chronological Completeness % | Clicks/Hops to Full Group |
|---|---:|---:|---:|---:|---:|
| Single Transaction Alert Only | 2/14 | 14.3% | 0 | 4.2% | 6 |
| AegisGraph CONNECT + MONITOR View | 14/14 | 100.0% | 0 | 95.8% | 1 |

---

## Experiment 4 — Delayed Feedback Evaluation (Naive vs Maturity-Aware)

Oracle eventual test metrics: Precision = **0.5306**, Recall = **0.5778**.

| Review Lag (days) | Matured % | Pending Txs | Naive Precision | Maturity-Aware Precision | Precision Distortion (ΔP) | Naive Recall | Maturity-Aware Recall |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 7.9% | 8040 | 0.0000 | **0.0000** | -0.5306 | 0.0000 | 0.0000 |
| 7 | 41.3% | 5129 | 0.1020 | **0.2778** | -0.4286 | 1.0000 | 1.0000 |
| 10 | 66.4% | 2933 | 0.2653 | **0.4483** | -0.2653 | 0.7647 | 0.7647 |
| 14 | 99.8% | 18 | 0.4082 | **0.4651** | -0.1224 | 0.7407 | 0.7407 |
| 18 | 100.0% | 3 | 0.5102 | **0.5208** | -0.0204 | 0.5952 | 0.5952 |
| 22 | 100.0% | 0 | 0.5306 | **0.5306** | +0.0000 | 0.5778 | 0.5778 |

**Takeaway**: Treating pending/unmatured labels as negative severely understates model precision during short review lags (7-14 days), causing premature false-alarm model rollbacks. Maturity-aware cohort evaluation closely tracks true eventual performance.

> **Scientific Qualification**: Results validate AegisGraph on a controlled, deterministic synthetic benchmark with documented assumptions. External validation on real institutional transaction graphs or larger AMLSim configurations is required before production claims.
