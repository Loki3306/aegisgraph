# AegisGraph — Brief Technical Note (WCE Hackathon 2027 · PS1)

This technical note satisfies the required deliverable in **WCE Hackathon 2027 PS1 (§1.5 & §1.7)** documenting dataset provenance, preprocessing, detection methodology, time-window drift comparison, Graph-Aware Drift Attribution, evaluation design, key empirical results on **official IBM AMLSim (`HI-Small`)**, and limitations.

---

## 1. Dataset Provenance, Synthetic Supplements & Constraints

- **Primary Benchmark Dataset**: Official **IBM AMLSim (`HI-Small`)** dataset (`2022/09/01` to `2022/09/10`), parsed from:
  - `HI-Small_Patterns.txt`: 370 ground-truth money-laundering patterns across 8 IBM typologies (`FAN-OUT`, `FAN-IN`, `CYCLE`, `GATHER-SCATTER`, `SCATTER-GATHER`, `BIPARTITE`, `STACK`, `RANDOM`).
  - `HI-Small_accounts.csv`: 518,581 real-schema account, bank, and entity records (`Corporation`, `Sole Proprietorship`, `Partnership`).
  - `HI-Small_Trans_sample.csv`: 269,060 chronological background transactions sampled across `HI-Small_Trans.csv` (453.63 MB).
- **Benchmark Slice Audited**: **22,180 transactions**, **11,108 accounts**, **10,250 legal entities**, containing all **2,554** Sep 1–10 laundering transactions (**11.515%** positive rate in the pattern-connected slice) plus normal background transactions from accounts active in both halves (`Sep 1–5` and `Sep 6–10`).
- **Currency Normalization**: Multi-currency amounts (`US Dollar`, `Euro`, `Yuan`, `Rupee`, `Yen`, `Swiss Franc`, `Bitcoin`, etc.) are converted to **USD** using fixed reference FX rates so cross-currency distributions and thresholds are comparable.
- **Synthetic Supplements Disclosure**: IBM AMLSim exports account/bank/entity records without device telemetry. Deterministic synthetic device fingerprints (`devices`, `is_synthetic_supplement=True`) are attached solely to demonstrate `CONNECT`'s distinction between `direct_observed` transfers/ownership and `inferred_association` links. No real customer PII is used.
- **Two Evaluation Regimes**:
  1. **Reference Baseline (`Sep 1–5, 2022`)**: 8,683 train (`Sep 1–4`) + 2,749 validation (`Sep 5`) transactions.
  2. **Scenario B — Unmodified Real IBM `HI-Small` Current Window (`Sep 6–10, 2022`)**: 10,748 real transactions including **126 emerging ground-truth laundering patterns** (`1,097` accounts, `925` laundering transactions).
  3. **Scenario A — Counterfactual Seasonal Stress Test**: Real `Sep 6–10` normal background accounts (emerging laundering patterns excluded) with a documented `2.25×` festive spending surge applied to 65% of normal transactions to test false-escalation resistance.

---

## 2. Preprocessing & Zero-Leakage Chronological Evaluation

- **Strict Causal Point-in-Time Features** (`backend/app/services/features.py`): Every transaction feature at timestamp `t` uses strictly prior events `t' < t` (`sender_tx_count_7d`, `receiver_tx_count_7d`, `sender_hist_mean_amount`, `amount_to_hist_mean_ratio`, `sender_unique_beneficiaries_30d`, `is_new_beneficiary`, `hours_since_prev_tx`, `is_rapid_onward_transfer` ≤ 2h, `sender_inflow_outflow_ratio_7d`, `sender_counterparty_hhi_30d`).
- **Leakage Verification**: Automated test `test_causal_features_zero_future_leakage` truncates the stream and verifies identical feature matrices (`atol=1e-6`).
- **Chronological Split**: Train `Days 1–4` (8,683 txs) → Validation `Day 5` (2,749 txs) → Test `Days 6–10` (10,748 txs, 1,563 laundering events).

---

## 3. Detection Methodology & Explainability (`DETECT`)

Four detectors are evaluated (`backend/app/services/detect.py`):
1. **`rule_baseline`**: Interpretable rules (`R1_HIGH_AMOUNT_RATIO`, `R2_NEW_BENEFICIARY_LARGE`, `R3_RAPID_ONWARD_TRANSFER`, `R4_BURST_FREQUENCY`, `R5_NIGHT_ANOMALY`).
2. **`xgb_tx_only`**: XGBoost trained strictly on transaction attributes (`amount`, `log_amount`, `tx_type_code`, `hour_of_day`, `day_of_week`).
3. **`xgb_behavioral`**: Regularized XGBoost (`max_depth=3`, `colsample_bynode=0.55`, `reg_lambda=2.5`) trained on causal historical/behavioral features.
4. **`aegis_hybrid`**: `0.80 * xgb_behavioral + 0.20 * rule_baseline`.

All predictions include exact **`shap.TreeExplainer`** attributions alongside triggered rule codes. Scores are uncalibrated ranking signals, not probabilities of criminal guilt.

---

## 4. Graph-Aware Drift Attribution (`MONITOR`)

### Level A — Conventional Global Change Monitoring
Compares Reference (`Sep 1–5`) vs Current (`Sep 6–10`) using **quantile-binned banking PSI** (necessary for heavy-tailed multi-million-dollar wire transfers where linear bins collapse normal transactions into bin 0) and **2-sample KS** tests, separating `data_drift_signal` from `performance_change_mature_only`.

### Level B — Graph-Aware Drift Attribution
1. **Window-Normalized Account Vectors**: Splits Reference into `H1` and `H2` and scales `unique_beneficiaries` to match the 5-day current horizon.
2. **Robust Standardised Deviation & Account Score**:
   $$\Delta_{i,j} = \frac{x_{i,j}^{\text{cur}} - \mu_{i,j}^{\text{ref}}}{\sigma_{i,j}^{\text{ref}} + \epsilon}, \qquad D_i = \sum_j w_j \tilde{\Delta}_{i,j}$$
3. **Coherence-Filtered Connected Groups**: Connects elevated accounts ($D_i \ge 1.50$) across observed transfers when positive behavioral shift vectors align ($\cos(\Delta_u^+, \Delta_v^+) \ge 0.35$), recovers 1-hop originator accounts ($D_i \ge 0.58$), decomposes subgroups via modularity, and ranks by attribution share $A_G$ and concentration lift $C_G$.

---

## 5. Actual Empirical Results (IBM AMLSim `HI-Small`)

Full auto-generated tables reside in [`docs/EXPERIMENT_RESULTS.md`](EXPERIMENT_RESULTS.md).

### Experiment 1 — Chronological Transaction Detection (Persisted Models)
| Model | Threshold | Precision | Recall | F1 | PR-AUC | P@50 | P@100 | FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rule_baseline` | 0.45 | 0.3979 | 0.1708 | 0.2390 | 0.2792 | 0.5600 | 0.5000 | 404 |
| `xgb_tx_only` | 0.72 | 0.6891 | 0.8989 | 0.7801 | 0.8160 | 0.8400 | 0.8500 | 634 |
| `xgb_behavioral` | 0.84 | 0.8063 | **0.9322** | 0.8647 | 0.9083 | 0.9800 | **0.9900** | 350 |
| **`xgb_full_graph`** | 0.90 | 0.8208 | 0.9200 | 0.8676 | **0.9270** | **1.0000** | **0.9900** | 314 |
| **`aegis_hybrid`** | 0.30 | **0.8245** | 0.9290 | **0.8736** | 0.9224 | 0.9800 | 0.9700 | **309** |

Platt calibration (fit strictly on Validation `Sep 5`) reduces `xgb_full_graph` **Brier score** from `0.04737 → 0.02924` (**−38.3%**) and **10-bin ECE** from `0.06922 → 0.01148` (**−83.4%**). Full multi-seed progressive, LOFO, 6-model-family, per-typology, and `MONITOR` component / $\tau_D$ ablations are documented in [`docs/ABLATION_STUDY.md`](ABLATION_STUDY.md).

### Experiment 2 — Graph-Aware Drift Attribution (126 Emerging IBM Patterns)
| Method | Group Precision | Group Recall | Entity Recovery F1 | Evidence Precision | False Attr. Rate | Delay (d) |
|---|---:|---:|---:|---:|---:|---:|
| Conventional Global Drift (PSI/KS) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | N/A |
| Account-Level Change Only | 0.0000 | 0.0000 | 0.3383 | 0.3183 | 0.1371 | 2.0 |
| **Graph-Aware Drift Attribution** | **0.8750** | **0.0476** | **0.0736** | **0.6349** | **0.0000** | **1.5** |

- **High Precision (`87.5%`), Honest Recall (`4.76%`)**: 7 of 8 escalated Network Change Reports correspond to true emerging IBM laundering patterns (0 false escalations on Scenario A's seasonal counterfactual). Recall across all 126 emerging patterns is `4.76%` because many IBM patterns span only 3–5 accounts with 1 transaction per account in `Sep 6–10`, falling below the `D_i >= 1.50` high-precision threshold.
- **Top Report (`RPT-SCENARIO_B-001` — `PAT-213`, `SCATTER-GATHER`)**: Recovers **9 accounts**, **26 relevant transactions**, and **3.6× population lift**.

### Experiment 3 — Investigation Usefulness (`PAT-213` Reconstruction)
Single-alert inspection retrieves **2/10 entities (20.0%)** and **6.2% chronological completeness** (5 manual hops), whereas **AegisGraph `CONNECT + MONITOR`** retrieves **9/10 entities (90.0%)** and **68.8% chronological completeness in 1 click**.

### Experiment 4 — Delayed Feedback Evaluation
Oracle eventual test metrics: **Precision = 0.7296, Recall = 0.9859**. At a **6-day review lag** (64.8% matured), naive missing-as-negative evaluation distorts precision by **`-0.5076`** (`0.2221` vs maturity-aware `0.5282`), demonstrating why maturity-aware cohort tracking prevents premature model rollbacks.

---

## 6. Ethical Guardrails & Limitations

1. **Precision–Recall Tradeoff in Unsupervised Drift Attribution**: Requiring `D_i >= 1.50` and `>= 3` coherently shifting connected accounts yields **87.5% group precision** with low false positives, at the cost of missing smaller/low-velocity patterns (`4.76%` recall). Lowering `D_i` increases recall while raising false group attribution.
2. **Slice Scope**: Evaluation uses a 22,180-transaction chronological slice of `HI-Small` (`Sep 1–10`) rather than all 5.08M rows; full-scale evaluation requires distributed graph/columnar storage.
3. **Human Oversight**: No automated account freezing, criminal verdicts, or automated retraining on unverified feedback.
