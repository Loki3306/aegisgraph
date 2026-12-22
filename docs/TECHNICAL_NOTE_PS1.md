# AegisGraph — Brief Technical Note (WCE Hackathon 2027 · PS1)

This technical note satisfies the required deliverable in **WCE Hackathon 2027 PS1 (§1.5 & §1.7)** documenting dataset provenance, preprocessing, detection methodology, time-window drift comparison, Graph-Aware Drift Attribution, evaluation design, key empirical results, and limitations.

---

## 1. Dataset Provenance, Synthetic Supplements & Constraints

- **Data source**: Deterministic, AMLSim-compatible synthetic banking network generator (`backend/app/data/generator.py`, `seed=42`). An external CSV adapter (`backend/app/data/loader.py`) is also included to ingest official [IBM AMLSim](https://github.com/IBM/AMLSim) exports (`accounts.csv`, `transactions.csv`).
- **Scale & Timeline**: **60-day** chronologically ordered stream (`2026-09-01` to `2026-10-30`) containing **16,713 transactions**, **347 accounts**, **277 customers**, **136 beneficiaries**, **220 devices**, and **75 merchants**.
- **Class Imbalance**: **2.166%** suspicious rate overall (362 suspicious transactions), reflecting realistic low-prevalence financial-crime monitoring.
- **Synthetic Supplements Disclosure**: Following PS1 §1.6, customer KYC profiles (`customers`), device fingerprints (`devices`), and merchants (`merchants`) are explicitly flagged with `is_synthetic_supplement=True`. No real customer financial data or personally identifiable information (PII) is used anywhere.
- **Two Controlled Drift Scenarios**:
  1. **Reference Baseline (`Days 1–30`)**: Stable routine activity (mean amount ~₹2,908 including baseline merchant/payroll flows) plus historical suspicious typologies (`rapid_pass_through`, `fan_out`, `mule_chain`) for chronological training and validation.
  2. **Scenario A — Widespread Seasonal Change (`Days 31–45`)**: Legitimate festive spending surge across ~65% of unrelated accounts (mean jumps to ~₹3,965; amount `PSI = 0.427`) plus a 4-account connected legitimate commercial supplier cohort (`GRP-LEGIT-01`) to measure false group attribution.
  3. **Scenario B — Coordinated Network Change (`Days 46–60`)**: Bank-wide transaction mean stays close to baseline (`PSI = 0.050`), while two coordinated connected groups emerge:
     - **`GRP-024`** (mapped to **Network Change Report #024**): 8 connected accounts, 6 newly observed external beneficiaries, 24 coordinated/rapid-onward transactions (moderate ticket sizes ₹5,250–₹10,200 designed to test evasion of raw-amount thresholds).
     - **`GRP-025`**: 5 connected accounts executing fan-in / rapid pass-through transfers to 4 newly observed beneficiaries.
- **Delayed Label Provenance**: Each transaction records a simulated `label_delay_days` (suspicious labels mature 6–21 days after event timestamp; routine reviews 3–14 days) and `label_available_at`. Ground-truth labels are **never** supplied as features.

---

## 2. Preprocessing & Zero-Leakage Chronological Evaluation

- **Strict Causal Point-in-Time Features** (`backend/app/services/features.py`): Every transaction-level feature at timestamp `t` uses strictly prior events `t' < t` (`sender_tx_count_7d`, `receiver_tx_count_7d`, `sender_hist_mean_amount`, `amount_to_hist_mean_ratio`, `sender_unique_beneficiaries_30d`, `is_new_beneficiary`, `hours_since_prev_tx`, `is_rapid_onward_transfer` ≤ 2h, `sender_inflow_outflow_ratio_7d`, `sender_counterparty_hhi_30d`).
- **Leakage Verification**: Automated unit test `test_causal_features_zero_future_leakage` truncates the transaction stream at Day 30 and asserts identical feature matrices for all Days 1–30 rows (`atol=1e-6`).
- **Chronological Split** (never random splitting):
  - **Train**: Days `1–22` (5,834 transactions)
  - **Validation**: Days `23–30` (2,147 transactions)
  - **Test**: Days `31–60` (8,732 transactions, 45 suspicious events across Scenarios A & B)

---

## 3. Detection Methodology & Explainability (`DETECT`)

Four detectors are evaluated side-by-side (`backend/app/services/detect.py`):

1. **`rule_baseline`**: Transparent interpretable rules (`R1_HIGH_AMOUNT_RATIO`, `R2_NEW_BENEFICIARY_LARGE`, `R3_RAPID_ONWARD_TRANSFER`, `R4_BURST_FREQUENCY`, `R5_NIGHT_ANOMALY`).
2. **`xgb_tx_only`** (Champion baseline): XGBoost trained strictly on transaction attributes (`amount`, `log_amount`, `tx_type_code`, `hour_of_day`, `day_of_week`).
3. **`xgb_behavioral`** (Challenger ML model): Regularized XGBoost (`max_depth=3`, `colsample_bynode=0.55`, `reg_lambda=2.5`) trained on causal behavioral features (dropping duplicate raw `log_amount` to reduce seasonal amount overfitting).
4. **`aegis_hybrid`** (Primary ranking engine): Transparent blend `0.35 * xgb_behavioral + 0.65 * rule_baseline`.

All model explanations use exact **`shap.TreeExplainer`** contributions alongside triggered rule tags. Output scores are explicitly documented as **uncalibrated risk ranking scores**, not probabilities of criminal guilt.

---

## 4. Two-Window Comparison & Graph-Aware Drift Attribution (`MONITOR`)

### Level A — Conventional Global Change Monitoring (Data-Drift Signals)
Compares Reference (`Days 1–30`) vs Current window (`Scenario A: Days 31–45` or `Scenario B: Days 46–60`) using histogram overlays, **Population Stability Index (PSI)**, and **2-sample Kolmogorov–Smirnov (KS)** tests across Transaction Amount, Account Daily Frequency, New-Beneficiary Ratio, Rapid Onward-Transfer Ratio, and Detector Alert Rate. Mature-label performance metrics are explicitly separated from data-drift signals.

### Level B — Graph-Aware Drift Attribution (Primary Proposed Innovation)
1. **Equal-Horizon Account Feature Vectors**: Reference is split into two equal 15-day halves (`H1: Days 1–15`, `H2: Days 16–30`) so window-dependent counts (`unique_beneficiaries`) and prior-seen ratios (`new_beneficiary_ratio`) match the 15-day Scenario A/B horizon without window-length bias.
2. **Robust Standardised Deviation**:
   $$\Delta_{i,j} = \frac{x_{i,j}^{\text{cur}} - \mu_{i,j}^{\text{ref}}}{\sigma_{i,j}^{\text{ref}} + \epsilon}, \qquad \sigma_{i,j}^{\text{ref}} = \max(\text{std}_{\text{H1,H2}}, \; 0.65\,\sigma_{\text{pop},j}, \; \text{floor}_j)$$
3. **Account Change Score**: $D_i = \sum_j w_j \tilde{\Delta}_{i,j}$ (`w_new_ben=0.24`, `w_rapid_onward=0.20`, `w_freq=0.18`, `w_unique_ben=0.14`, `w_amt=0.08`, `w_io=0.08`, `w_hhi=0.08`).
4. **Coherence-Filtered Group Attribution**: Elevated accounts ($D_i \ge 1.50$) are connected via observed transfers **only when** positive behavioral shift vectors are coherent ($\cos(\Delta_u^+, \Delta_v^+) \ge 0.35$). Pure 1-hop originator accounts feeding directly into an elevated cluster with $D_i \ge 0.58$ and positive new-beneficiary/amount shift are recovered. Internal subgroups are decomposed via community modularity (Kernighan–Lin & Girvan–Newman).
5. **Attribution Share & Lift**:
   $$A_G = \frac{\sum_{i \in G} D_i}{\sum_{i \in V} D_i + \epsilon}, \qquad C_G = \frac{A_G}{|G| / |V|}$$

**Separate-Signal Prioritisation Policy**: Transaction risk (`DETECT`) and network change (`MONITOR`) remain separate axes combined only inside the 2×2 **Investigation Prioritisation Matrix** (`Priority Review`, `Review`, `Monitor`, `Routine`).

---

## 5. Key Experimental Results

Full auto-generated tables reside in [`docs/EXPERIMENT_RESULTS.md`](EXPERIMENT_RESULTS.md).

### Experiment 1 — Chronological Transaction Detection
| Model | Threshold | Precision | Recall | F1 | PR-AUC | FP |
|---|---:|---:|---:|---:|---:|---:|
| `rule_baseline` | 0.45 | 0.2941 | 0.7778 | 0.4268 | **0.7030** | 84 |
| `xgb_tx_only` | 0.55 | 0.0669 | 0.5333 | 0.1188 | 0.1618 | 335 |
| `xgb_behavioral` | 0.50 | 0.3378 | 0.5556 | 0.4202 | 0.5225 | 49 |
| **`aegis_hybrid`** | 0.50 | **0.5306** | 0.5778 | **0.5532** | 0.6368 | **23** |

- **Empirical Drift Observation**: Prior to drift (stationary validation, Days 23–30), `xgb_behavioral` achieved **PR-AUC = 0.9979** and **F1 = 0.9794**. Under Scenario A's festive surge + Scenario B's smaller-ticket coordinated transfers, `xgb_tx_only` collapsed to `PR-AUC = 0.1618` (335 false positives), whereas `xgb_behavioral` retained **3.2× higher PR-AUC (`0.5225`)**. Blending with transparent rules (`aegis_hybrid`) cut false positives by **72.6% vs rules (84 → 23)** and improved **F1 from 0.4268 → 0.5532**.
- *Why `rule_baseline` has a higher raw PR-AUC (`0.7030`)*: With only 45 test positives, discrete rule scoring assigns identical high-rank ties to rapid onward hops, whereas continuous ML scores split ties slightly downward when Scenario B amounts drop into the normal band. This directly motivates combining transaction risk with Graph-Aware Drift Attribution.

### Experiment 2 — Graph-Aware Drift Attribution (Primary Research Result)
| Method | Group Precision | Group Recall | Entity Recovery F1 | Evidence Precision | False Attr. Rate | Delay (d) |
|---|---:|---:|---:|---:|---:|---:|
| Conventional Global Drift (PSI/KS) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | N/A |
| Account-Level Change Only | 0.0000 | 0.0000 | 0.8696 | 1.0000 | 0.0058 | 2.0 |
| **Graph-Aware Drift Attribution** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **0.0000** | **1.0** |

- **Scenario A (Widespread Seasonal Change)**: Classified as `BROAD_BEHAVIOURAL_CHANGE` with **0 false escalations**, even though global amount shifted significantly (`PSI = 0.427`) and legitimate corporate cohort `GRP-LEGIT-01` grew in ticket volume.
- **Scenario B (`Network Change Report #024`)**: Ranked #1, recovering **8 accounts**, **23 relevant transactions**, **6 newly observed beneficiaries**, and **3 connected subgroups** (modularity decomposition), accounting for **16.83%** of total bank-wide behavioral change (**7.3×** its population share).

### Experiment 3 — Investigation Usefulness (`GRP-024`)
Compared against inspecting a single flagged transaction alert (**2/14 entities, 14.3% coverage, 4.2% chronological completeness, 6 manual lookups**), AegisGraph's integrated `CONNECT + MONITOR` view opens **14/14 entities (100% coverage), 0 irrelevant connections, and 95.8% chronological completeness in 1 click**.

### Experiment 4 — Delayed Feedback Evaluation
Oracle eventual test metrics: **Precision = 0.5306, Recall = 0.5778**. At a **7-day review lag** (only 41.3% of labels matured), **naive evaluation** treating pending cases as negative reports Precision = **0.1020** (`ΔP = -0.4286` distortion!), whereas **maturity-aware cohort evaluation** tracks **0.2778** (and **0.4483** at day 10 vs naive **0.2653**), avoiding premature false-alarm model rollbacks.

---

## 6. Ethical Guardrails, Limitations & Future Work

1. **Synthetic Benchmark Limitation**: All metrics were measured on a controlled, deterministic synthetic network (`seed=42`). High precision/recall on Scenario B reflects cleanly separated behavioral dynamics; real banking graphs contain noisier identities, richer legitimate bursts (e.g., group travel, payroll aggregators), and adversarial structuring. External validation on large-scale IBM AMLSim exports and real anonymized data is mandatory before production claims.
2. **Interpretation of Drift & Graph Links**: Neither a drift signal nor a shared device edge (`inferred_association`) constitutes proof of fraud. Household/family device sharing occurs routinely in retail banking.
3. **Human Oversight & Model Governance**: Case reviews support 5 statuses (`pending`, `under_investigation`, `confirmed_suspicious`, `likely_legitimate`, `inconclusive`). Champion–challenger promotion requires explicit human sign-off; no automated retraining or account freezing exists in AegisGraph.
4. **Proposed Extensions (Not Implemented)**: Scale-out to Neo4j/PostgreSQL partitioned graph storage, calibrated Platt/isotonic risk probabilities on matured cohorts, temporal GNN comparison benchmarks, and evidence-grounded (non-autonomous) LLM case-summary drafting.
