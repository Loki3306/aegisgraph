# AegisGraph — Graph-Aware Financial Crime Intelligence

> **From detecting suspicious transactions to understanding suspicious changes in financial networks.**
>
> *Don't just detect a suspicious transaction. Explain how the surrounding financial network is changing, where that change is happening, and what evidence an investigator should examine.*

**AegisGraph** is an end-to-end, evidence-led financial-crime intelligence platform built for **WCE Hackathon 2027 (Problem Statement 1 — Adaptive Financial Crime Intelligence)**. It unifies transaction risk detection, temporal network reconstruction, **Graph-Aware Drift Attribution**, and delayed-label-aware investigator feedback into one auditable workflow — evaluated directly on the **official IBM AMLSim (`HI-Small`)** dataset.

> [!IMPORTANT]
> **Human-in-the-Loop Governance:** AegisGraph is an **investigator-assistance system**, not an autonomous fraud-decision engine. Anomaly scores, graph connections, and drift attribution reports prioritise human review — they are **never** proof of financial crime and trigger no automated account freezing, criminal verdicts, or automatic model retraining on unverified feedback.

---

## Table of Contents

1. [Problem Statement & Integrated Approach (PS1)](#1-problem-statement--integrated-approach-ps1)
2. [System Architecture](#2-system-architecture)
3. [Primary Innovation: Graph-Aware Drift Attribution](#3-primary-innovation-graph-aware-drift-attribution)
4. [Separate-Signal Investigation Prioritisation Matrix](#4-separate-signal-investigation-prioritisation-matrix)
5. [Dataset Provenance & IBM AMLSim (`HI-Small`) Audit](#5-dataset-provenance--ibm-amlsim-hi-small-audit)
6. [Actual Empirical Results (Experiments 1–4)](#6-actual-empirical-results-experiments-14)
7. [Module-by-Module & UI Workspace Walkthrough](#7-module-by-module--ui-workspace-walkthrough)
8. [Tech Stack, Repository Structure & REST API](#8-tech-stack-repository-structure--rest-api)
9. [Local Setup, Data Download, Tests & Reproducibility](#9-local-setup-data-download-tests--reproducibility)
10. [Scientific Qualifications, Ethical Guardrails & Limitations](#10-scientific-qualifications-ethical-guardrails--limitations)

---

## 1. Problem Statement & Integrated Approach (PS1)

The PS1 brief describes four deeply connected challenges in banking financial-crime monitoring — not four independent features for four disconnected dashboard tabs:

| Capability | What Happens in a Bank | What AegisGraph Does |
|---|---|---|
| **DETECT** | A transaction may look unusual, but a transaction-level model sees only part of the picture. | Ranks transactions using transparent rules (`R1–R5`), chronological XGBoost models, a hybrid score, and exact `shap.TreeExplainer` explanations. |
| **CONNECT** | Suspicious activity spans multiple accounts, entities, banks, and beneficiaries over time. | Reconstructs a timestamped `NetworkX MultiDiGraph` separating `direct_observed` records from `inferred_association` links, with a chronological event timeline. |
| **MONITOR** | Fraud typologies evolve while legitimate customer behaviour also shifts due to seasonality or growth. | Runs both conventional quantile-binned PSI/KS drift checks (**Level A**) and **Graph-Aware Drift Attribution** (**Level B**) to pinpoint where behavioural change is concentrated. |
| **FEEDBACK** | Investigators confirm or dismiss cases days or weeks after the original alert. | Persists 5-status case outcomes with review timestamps, quantifies delayed-label metric distortion, and enforces human sign-off for champion–challenger promotion. |

Instead of stopping at *"Is this transaction suspicious?"*, AegisGraph answers:
- Has this account transacted with these counterparties before?
- Are connected accounts exhibiting related behavioural changes in the same window?
- Is the observed shift spread across unrelated customers (e.g., seasonality) or concentrated inside a connected subgraph?
- Which exact transactions and relationships explain the shift?
- Are enough confirmed labels mature yet to evaluate model performance reliably?

---

## 2. System Architecture

AegisGraph consists of five internal processing stages exposing four user-facing capabilities behind a FastAPI REST backend and a React + TypeScript investigation dashboard:

```mermaid
flowchart TD
    D["Financial Transaction Data<br/>IBM AMLSim HI-Small • Accounts • Entities • Timestamps • Patterns"]
    P["Stage 2: Preparation & Causal Feature Pipeline<br/>USD FX normalization • Zero-leakage point-in-time features • Timestamps preserved"]

    subgraph CAP["Four Integrated User-Facing Capabilities"]
      M1["DETECT<br/>Rules (R1-R5) + XGBoost + Hybrid<br/>Exact TreeSHAP explanations"]
      M2["CONNECT<br/>NetworkX MultiDiGraph<br/>Direct vs Inferred links • Timeline"]
      M3["MONITOR<br/>Level A: Quantile PSI / KS Drift<br/>Level B: Graph-Aware Drift Attribution"]
      M4["FEEDBACK<br/>5-Status Case Audit Log<br/>Delayed-label & Champion-Challenger"]
    end

    MAT["2x2 Investigation Prioritisation Matrix<br/>Separate Signals: Tx Risk x Network Change (D_i)"]
    UI["Investigator Intelligence Dashboard<br/>React 18 + TypeScript + Cytoscape.js + Plotly.js"]

    D --> P
    P --> M1
    P --> M2
    P --> M3
    M1 --> MAT
    M3 --> MAT
    MAT --> UI
    M2 --> UI
    M4 --> UI
    UI -->|"Investigator review outcomes"| M4
    M4 -.->|"Matured cohorts only<br/>(no auto-retraining)"| M1
```

---

## 3. Primary Innovation: Graph-Aware Drift Attribution

### Limitation of Conventional Drift Monitoring
Suppose a bank monitors bank-wide transaction amounts and observes a statistically significant jump in average ticket value or PSI:
- It cannot tell **which accounts** are responsible.
- It cannot distinguish a **widespread legitimate/seasonal shift** across thousands of unrelated customers from a **concentrated, coordinated change** inside a small connected group.
- Worse, a small laundering cluster moving moderate ticket values can hide almost invisibly inside the bank-wide average.

### AegisGraph's Mathematical Pipeline
Implemented in [`backend/app/services/monitor.py`](backend/app/services/monitor.py), Graph-Aware Drift Attribution operates at the **account** and **connected-network** levels across a **Reference Window** (`Sep 1–5, 2022`) and a **Current Window** (`Sep 6–10, 2022`):

#### Step A — Account-Level Behavioural Vectors (Window-Normalized)
The reference window is split into two sub-windows (`H1`, `H2`) so window-dependent counts (`unique_beneficiaries`) and prior-seen ratios (`new_beneficiary_ratio`) are normalized to the exact horizon of the current window. For each account $i$:

$$X_i^{(t)} = \left[ f_i,\; a_i,\; b_i,\; n_i,\; io_i,\; r_i,\; c_i \right]$$

| Symbol | Feature | Weight ($w_j$) | Variance Floor | What It Captures |
|---|---|---:|---:|---|
| $f_i$ | `tx_frequency` | `0.20` | `0.20` | Daily transaction velocity (in + out) |
| $a_i$ | `mean_amount` | `0.08` | `2000.0` | Average outgoing USD-normalized amount |
| $b_i$ | `unique_beneficiaries` | `0.16` | `1.2` | Horizon-normalized distinct outgoing counterparties |
| $n_i$ | `new_beneficiary_ratio` | `0.24` | `0.15` | Share of outgoing transfers to counterparties unseen prior to window |
| $io_i$ | `inflow_outflow_shift` | `0.08` | `0.50` | Directional balance shift $\lvert\log((\text{inflow}+1)/(\text{outflow}+1))\rvert$ |
| $r_i$ | `rapid_onward_ratio` | `0.16` | `0.10` | Share of outgoing transfers sent $\le 2\text{h}$ after an incoming transfer |
| $c_i$ | `counterparty_concentration` | `0.08` | `0.20` | Outgoing Herfindahl–Hirschman Index (HHI) |

#### Step B — Robust Standardised Deviation ($\Delta_{i,j}$)
Using split-reference dispersion bounded below by population dispersion and feature-specific variance floors ($\epsilon = 10^{-6}$, clipped to $[-8, 8]$ to prevent near-zero variance explosions):

$$\Delta_{i,j} = \frac{x_{i,j}^{\text{cur}} - \mu_{i,j}^{\text{ref}}}{\sigma_{i,j}^{\text{ref}} + \epsilon}, \qquad \sigma_{i,j}^{\text{ref}} = \max\!\left(\text{std}_{i,j}^{\text{H1,H2}},\; 0.65\,\sigma_{\text{pop},j},\; \text{floor}_j\right)$$

#### Step C — Account-Level Change Score ($D_i$)
Upward anomalies are weighted directly on directional behavioural-risk axes (`tx_frequency`, `unique_beneficiaries`, `new_beneficiary_ratio`, `rapid_onward_ratio`), with absolute deviations on balance/amount/concentration axes and low-activity damping when `tx_count < 2`:

$$D_i = \sum_{j} w_j \, \tilde{\Delta}_{i,j}$$

#### Step D — Coherence-Filtered Connected Groups, Attribution Share & Lift
Connected accounts alone are **not** sufficient evidence of a coordinated shift — the accounts must also exhibit **related behavioural changes**.
1. Select elevated seed accounts with $D_i \ge 1.35$ (`MIN_ELEVATED_CHANGE_SCORE`).
2. Connect elevated accounts sharing observed current-window transfers (or shared newly observed external counterparties) **only when** their positive behavioural delta vectors align: $\cos(\Delta_u^+, \Delta_v^+) \ge 0.35$.
3. Recover 1-hop originator/bridge accounts connected directly to an elevated seed member when $D_i \ge 0.58$ and they exhibit positive new-beneficiary or amount shift.
4. Keep connected components with $\lvert G \rvert \ge 3$ and decompose internal subgroups via Kernighan–Lin / Girvan–Newman modularity (when modularity $\ge 0.14$ and subgroups have $\ge 2$ accounts).
5. Score each group by **Attribution Share** ($A_G$) and **Disproportionate Concentration Lift** ($C_G$):

$$A_G = \frac{\sum_{i \in G} D_i}{\sum_{i \in V} D_i + \epsilon}, \qquad C_G = \frac{A_G}{\lvert G \rvert / \lvert V \rvert}$$

> *Interpretation note:* $A_G$ measures how much of the aggregate change signal $D_i$ is concentrated in group $G$. It does **not** prove causation or criminal intent.

#### Step E — Regime Classification & Evidence Retrieval
- **`CONCENTRATED_NETWORK_CHANGE`** (*Investigation suggested*): One or more connected, coherently changing groups exceed typology-like new-beneficiary and rapid-onward thresholds with elevated concentration lift. Generates ranked **Network Change Reports** (e.g., `RPT-SCENARIO_B-001` detailing `PAT-213`).
- **`BROAD_BEHAVIOURAL_CHANGE`** (*Review for seasonality*): Global quantile PSI $\ge 0.10$ or diffusion fraction $\ge 0.22$ across mostly disconnected accounts without a dominant coordinated cluster — preventing widespread seasonal surges from triggering false fraud-ring escalations.
- **`STABLE`**: Neither global drift nor concentrated network change exceeds review thresholds.

---

## 4. Separate-Signal Investigation Prioritisation Matrix

AegisGraph deliberately keeps **Transaction Risk (`DETECT`)** and **Network Behavioural Change (`MONITOR`)** as separate signals rather than pretending they share a single calibrated probability:

| | Low Network Change ($D_i < 1.35$) | High Network Change ($D_i \ge 1.35$) |
|---|---|---|
| **High Tx Risk ($\ge 0.50$)** | **Review** — Individual unusual transaction | **Priority Review** — Unusual transaction inside a changing connected group |
| **Low Tx Risk ($< 0.50$)** | **Routine** — No strong signal from either source | **Monitor** — Connected behavioural shift without individually flagged transaction |

*Thresholds are conceptual triage settings configured in [`backend/app/config.py`](backend/app/config.py) and visible in the UI.*

---

## 5. Dataset Provenance & IBM AMLSim (`HI-Small`) Audit

### Official Source Files
Rather than relying solely on hand-crafted synthetic scenarios, AegisGraph's primary pipeline ([`backend/app/data/ibm_amlsim_loader.py`](backend/app/data/ibm_amlsim_loader.py)) loads and audits the official **IBM AMLSim (`HI-Small`)** benchmark (published by IBM Research):

- **`HI-Small_Patterns.txt`** (323 KB): **370** ground-truth laundering patterns (`3,209` laundering txs across `2022/09/01–2022/09/18`) covering all 8 IBM typologies: `FAN-OUT` (48), `FAN-IN` (40), `CYCLE` (54), `GATHER-SCATTER` (51), `SCATTER-GATHER` (44), `BIPARTITE` (49), `STACK` (43), `RANDOM` (41).
- **`HI-Small_accounts.csv`** (34 MB): **518,581** accounts across **166,207** legal entities (`Corporation`, `Sole Proprietorship`, `Partnership`) and **30,470** banks.
- **`HI-Small_Trans_sample.csv`** (269,060 rows): 8 chronological 3 MB range slices sampled across the 453.63 MB `HI-Small_Trans.csv` ledger.

### Audited Benchmark Slice (`Sep 1–10, 2022`)
- **Total transactions:** **22,180** (`8,683` train `Sep 1–4` · `2,749` val `Sep 5` · `10,748` test `Sep 6–10`)
- **Entities:** **11,108** accounts across **10,250** legal entities
- **Ground-truth laundering:** **2,554** laundering transactions (**11.515%** positive rate in this pattern-connected slice)
- **Emerging evaluation targets:** **126** ground-truth laundering patterns (`>= 3` accounts) originating in `Sep 6–10` (**1,097** accounts, **925** transactions)
- **Evaluation scenarios:**
  - **Scenario B (Unmodified Real IBM `HI-Small`):** Exact `Sep 6–10` transactions including all 126 emerging laundering patterns.
  - **Scenario A (Counterfactual Seasonal Stress Test):** Real `Sep 6–10` non-laundering background transactions with emerging patterns removed and a documented **`2.25×`** amount multiplier applied to 65% of normal transactions to test false-escalation resistance under broad seasonal drift.

### Fixed FX Normalization to USD
Because IBM `HI-Small` spans multiple currencies, raw amounts are normalized to USD prior to modeling and drift comparison:

| Currency | Rate to USD | Currency | Rate to USD | Currency | Rate to USD |
|---|---:|---|---:|---|---:|
| `US Dollar` | `1.0000` | `Australian Dollar` | `0.6800` | `Yen` | `0.0071` |
| `Euro` | `1.0000` | `Canadian Dollar` | `0.7600` | `Mexican Peso` | `0.0500` |
| `Swiss Franc` | `1.0200` | `Yuan` | `0.1450` | `Shekel` | `0.2900` |
| `UK Pound` | `1.1500` | `Rupee` | `0.0125` | `Bitcoin` | `20000.0` |

*(Also includes `Saudi Riyal: 0.266`, `Brazil Real: 0.19`, `Ruble: 0.016`.)*

### Synthetic Supplement & Zero-PII Disclosure
IBM AMLSim exports account, bank, and entity records without device telemetry. Deterministic synthetic **device fingerprints** (`is_synthetic_supplement=True`) are attached solely to demonstrate `CONNECT`'s distinction between `direct_observed` transfers/ownership and `inferred_association` links (e.g., shared devices across accounts). **No real customer PII is used.** When `backend/data_cache/ibm_amlsim/` is absent (e.g., clean CI runs), the pipeline falls back automatically to [`backend/app/data/generator.py`](backend/app/data/generator.py).

---

## 6. Actual Empirical Results (Experiments 1–4)

All numbers below are auto-generated by `python -m experiments.run_all_experiments` on the **official IBM AMLSim (`HI-Small`)** slice (`seed=42`) and persisted verbatim in [`docs/EXPERIMENT_RESULTS.md`](docs/EXPERIMENT_RESULTS.md).

### Experiment 1 — Transaction Detection (Chronological Split, Persisted Models)
- **Train:** `Sep 1–4` (`8,683` txs) · **Validation:** `Sep 5` (`2,749` txs) · **Test:** `Sep 6–10` (`10,748` txs, `1,563` positives)
- **SHAP backend:** `shap.TreeExplainer`
- **Artifacts persisted in `backend/models_store/`:** early-stopped `xgb_tx_only.json`, `xgb_behavioral.json`, `xgb_full_graph.json`, `platt_calibrator.json`, and `training_manifest.json` (`best_iteration=185`, `val PR-AUC=0.9615`, all thresholds & calibration fit strictly on Validation `Sep 5`).
- **Zero-leakage check:** Verified by unit tests `test_causal_features_zero_future_leakage` and `test_graph_topology_features_zero_future_leakage` (`atol=1e-6`).

| Model | Threshold | Precision | Recall | F1 | PR-AUC | P@50 | P@100 | TP / FP / FN / TN |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `rule_baseline` | 0.45 | 0.3979 | 0.1708 | 0.2390 | **0.2792** | 0.5600 | 0.5000 | 267 / 404 / 1296 / 8781 |
| `xgb_tx_only` | 0.72 | 0.6891 | 0.8989 | 0.7801 | **0.8160** | 0.8400 | 0.8500 | 1405 / 634 / 158 / 8551 |
| `xgb_behavioral` | 0.84 | 0.8063 | **0.9322** | 0.8647 | **0.9083** | 0.9800 | **0.9900** | 1457 / 350 / 106 / 8835 |
| **`xgb_full_graph`** | 0.90 | 0.8208 | 0.9200 | 0.8676 | **0.9270** | **1.0000** | **0.9900** | 1438 / 314 / 125 / 8871 |
| **`aegis_hybrid`** | 0.30 | **0.8245** | 0.9290 | **0.8736** | 0.9224 | 0.9800 | 0.9700 | 1452 / 309 / 111 / 8876 |

**Probability Calibration (Platt scaling fit on Validation `Sep 5`):** `xgb_full_graph` → `xgb_full_calibrated` improves **Brier score** from `0.04737 → 0.02924` (**−38.3%**) and **10-bin ECE** from `0.06922 → 0.01148` (**−83.4%**). See [`docs/ABLATION_STUDY.md`](docs/ABLATION_STUDY.md) for full multi-seed progressive, LOFO, 6-model-family, per-typology recall, and `MONITOR` component / $\tau_D$ Pareto ablations.

### Experiment 2 — Graph-Aware Drift Attribution (Primary Research Experiment)
Evaluated across **126 emerging ground-truth IBM AMLSim laundering patterns** (`1,097` accounts, `925` transactions) in `Sep 6–10` and the **Scenario A** counterfactual seasonal surge:

| Method | Group Precision | Group Recall | Entity Recovery F1 | Evidence Precision | False Attr. Rate | Detection Delay (d) |
|---|---:|---:|---:|---:|---:|---:|
| **Conventional Global Drift (PSI/KS)** | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | N/A |
| **Account-Level Change Only (no grouping)** | 0.0000 | 0.0000 | 0.3383 | 0.3183 | 0.1371 | 2.0 |
| **Graph-Aware Drift Attribution (AegisGraph)** | **0.8750** | 0.0476 | 0.0736 | **0.6349** | **0.0000** | **1.5** |

- **Honest Precision–Recall Tradeoff:** At the strict `D_i >= 1.35` / coherence `>= 0.35` operating point, **7 of 8** escalated Network Change Reports match real emerging IBM laundering patterns (**`87.5%` Group Precision**, **`63.49%` Evidence Precision**, **`0.0000` False Attribution Rate** on Scenario A's seasonal counterfactual, **`1.5`-day delay**). Recall across all 126 emerging patterns is **`4.76%`** because many IBM `HI-Small` patterns span only 3–5 accounts with ~1 transaction per account in `Sep 6–10`, remaining below the high-precision threshold.
- **Top Discovered Report (`RPT-SCENARIO_B-001` — `PAT-213`, `SCATTER-GATHER`):** Recovers **9 accounts**, **26 relevant transactions**, **1 new external counterparty**, **1 connected subgroup**, and **`0.43%` attribution share** (**`3.6×`** its population share).

### Experiment 3 — Investigation Usefulness (`PAT-213` Reconstruction)

| Investigation View | Relevant Entities | Coverage % | Irrelevant Connections | Chronological Completeness % | Clicks/Hops to Full Group |
|---|---:|---:|---:|---:|---:|
| Single Transaction Alert Only | 2/10 | 20.0% | 0 | 6.2% | 5 |
| **AegisGraph `CONNECT + MONITOR` View** | **9/10** | **90.0%** | **0** | **68.8%** | **1** |

### Experiment 4 — Delayed Feedback Evaluation (Naive vs. Maturity-Aware)
Oracle eventual test metrics for `aegis_hybrid` (at matrix threshold `0.50`): **Precision = `0.8863`**, **Recall = `0.8375`**.

| Review Lag (days) | Matured % | Pending Txs | Naive Precision | Maturity-Aware Precision | Precision Distortion ($\Delta P$) | Naive Recall | Maturity-Aware Recall |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 12.1% | 9,445 | 0.0000 | **0.0000** | -0.8863 | 0.0000 | 0.0000 |
| 4 | 37.4% | 6,724 | 0.0704 | **0.5591** | -0.8158 | 0.7591 | 0.7591 |
| 6 | 64.8% | 3,779 | 0.2789 | **0.7701** | -0.6073 | 0.8692 | 0.8692 |
| 8 | 92.6% | 793 | 0.4502 | **0.7983** | -0.4360 | 0.8636 | 0.8636 |
| 10 | 95.7% | 462 | 0.6303 | **0.8471** | -0.2559 | 0.8456 | 0.8456 |
| 13 | 100.0% | 0 | 0.8863 | **0.8863** | +0.0000 | 0.8375 | 0.8375 |

**Takeaway:** Treating pending, unmatured labels as negative under-reports precision by **`-0.6073`** at a 6-day review lag (`0.2789` vs. maturity-aware `0.7701` and oracle `0.8863`), which can trigger premature false-alarm model rollbacks.

---

## 7. Module-by-Module & UI Workspace Walkthrough

The dashboard includes a persistent **Scenario A / Scenario B switcher** and a non-verdict **human-in-the-loop governance banner** across five interactive tabs:

1. **Overview (`OverviewTab.tsx`)** — Headline KPIs (Flagged Transactions, Escalated Change Reports, Priority Review Queue, Mean USD Amount shift), clickable **2×2 Investigation Prioritisation Matrix**, side-by-side Scenario A vs. Scenario B comparison, and top priority transactions preview.
2. **DETECT (`DetectTab.tsx`)** — Filterable ranked transaction queue with dual inline bars (**Tx Risk** vs. **Network $D_i$**), quadrant filter, search (`TX-`, account, report ID), score breakdown (`Rule` / `XGBoost-Tx` / `Aegis Hybrid`), horizontal **Plotly TreeSHAP chart**, and one-click actions to **Inspect in Graph** or **Log Case Outcome**.
3. **CONNECT (`ConnectTab.tsx`)** — Interactive **Cytoscape.js** network canvas (`force`, `directed flow`, `concentric` layouts, `1-hop` / `2-hop` expansion, quick presets for `RPT-SCENARIO_B-001` & `RPT-SCENARIO_B-002`). **Solid lines** denote `direct_observed` records (transfers, KYC ownership); **dashed amber lines** denote `inferred_association` links (shared devices with explicit uncertainty caveats). Includes a synchronized **Chronological Event Timeline** with rapid-onward time deltas.
4. **MONITOR (`MonitorTab.tsx`)** — Regime classification banner, **Level B** ranked Network Change Report cards (accounts, relevant txs, new external counterparties, subgroups, $A_G$, lift $C_G$, traceable evidence bullets, Plotly feature contribution chart, and Escalate/Visualize CTAs), **Level A** quantile-binned **PSI & KS** overlaid Plotly histograms (explicitly separating `data_drift_signal` from `performance_change_mature_only`), and Top-20 account $D_i$ bar chart.
5. **FEEDBACK & Experiments (`FeedbackExperimentsTab.tsx`)** — Persistent case review form & audit table supporting all 5 statuses (`pending`, `under_investigation`, `confirmed_suspicious`, `likely_legitimate`, `inconclusive`), **Plotly Delayed-Label Distortion curve**, **Champion–Challenger** panel with human reviewer sign-off (*Approve for shadow trial* — never auto-deploys), and live **Experiments 1–3 scorecard**.

---

## 8. Tech Stack, Repository Structure & REST API

### Tech Stack
| Layer | Technologies |
|---|---|
| **Frontend** | React 18, TypeScript, Vite 5, Tailwind CSS, **Cytoscape.js**, **Plotly.js** (`plotly.js-dist-min`), Lucide Icons |
| **Backend** | Python 3.13, **FastAPI**, Uvicorn, SQLAlchemy 2.0, Pydantic v2 |
| **ML & Explainability** | **XGBoost**, scikit-learn, **SHAP** (`shap.TreeExplainer`), Transparent Rules (`R1–R5`) |
| **Graph & Drift** | **NetworkX** (`MultiDiGraph`, Kernighan–Lin & Girvan–Newman modularity), **SciPy** (`ks_2samp`), quantile PSI, Graph-Aware Drift Attribution |
| **Persistence** | **PostgreSQL 16** (via `docker-compose.yml`) or zero-config local **SQLite** fallback |

### Repository Structure
```text
aegisgraph/
├── .env.example                     # DATABASE_URL, CORS, and seed configuration
├── docker-compose.yml               # PostgreSQL 16 service + optional full-stack profile
├── docs/
│   ├── TECHNICAL_NOTE_PS1.md        # Required PS1 §1.5 & §1.7 technical note
│   ├── ARCHITECTURE.md              # Screen-by-screen walkthrough & data contracts
│   └── EXPERIMENT_RESULTS.md        # Auto-generated metrics from Experiments 1–4
├── backend/
│   ├── requirements.txt             # Pinned Python dependencies (incl. shap, xgboost, psycopg)
│   ├── pytest.ini
│   ├── app/
│   │   ├── config.py                # Windows, chronological splits, thresholds, weights & floors
│   │   ├── database.py              # SQLAlchemy 2.0 engine (PostgreSQL or SQLite)
│   │   ├── models.py & schemas.py   # ORM tables & Pydantic v2 API contracts
│   │   ├── data/
│   │   │   ├── ibm_amlsim_loader.py # Official IBM AMLSim HI-Small parser & FX normalization
│   │   │   ├── generator.py         # Deterministic fallback synthetic generator (seed=42)
│   │   │   └── loader.py            # Generic IBM AMLSim CSV directory importer
│   │   ├── services/
│   │   │   ├── features.py          # Strictly causal point-in-time & window feature extraction
│   │   │   ├── detect.py            # Rules (R1–R5), XGBoost-Tx, XGBoost-Behavioral, Hybrid, TreeSHAP
│   │   │   ├── connect.py           # Temporal MultiDiGraph, hop expansion, uncertainty, timeline
│   │   │   ├── monitor.py           # Level A quantile PSI/KS + Level B Graph-Aware Drift Attribution
│   │   │   ├── prioritization.py    # 2x2 separate-signal prioritisation matrix
│   │   │   ├── feedback.py          # 5-status audit log, delayed-label curve, champion–challenger
│   │   │   └── pipeline.py          # Startup orchestrator & Scenario A counterfactual builder
│   │   ├── api/routes.py            # FastAPI REST endpoints
│   │   └── main.py                  # App entrypoint & lifespan bootstrap
│   ├── experiments/
│   │   └── run_all_experiments.py   # Reproducible Experiments 1–4 runner
│   └── tests/                       # Unit + end-to-end FastAPI integration tests
└── frontend/
    └── src/
        ├── api/client.ts            # Typed fetch client
        ├── types/index.ts           # TypeScript API contracts
        ├── App.tsx                  # Cross-tab state & scenario switcher
        └── components/              # Layout, PlotlyChart, NetworkGraphCanvas & 5 workspace tabs
```

### REST API Reference
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Service health, loaded transaction count, active SHAP backend |
| `GET` | `/api/overview?window=scenario_a\|scenario_b` | Headline KPIs, 2×2 prioritisation matrix, scenario contrast |
| `GET` | `/api/detect/transactions` | Filterable ranked transactions (`window`, `quadrant`, `min_risk`, `search`, `limit`) |
| `GET` | `/api/detect/transactions/{tx_id}` | Transaction detail, rule hits, and `shap.TreeExplainer` attributions |
| `GET` | `/api/connect/subgraph` | Cytoscape-ready subgraph + chronological timeline (`tx_id`, `account_id`, or `report_id`, `hops=1\|2`) |
| `GET` | `/api/monitor/compare?window=scenario_a\|scenario_b` | Level A quantile PSI/KS histograms + Level B Network Change Reports |
| `GET` | `/api/monitor/reports/{report_id}` | Detailed evidence payload for a single Network Change Report |
| `GET` | `/api/feedback/cases` | List all retained investigator case outcomes |
| `POST` | `/api/feedback/cases` | Create a new 5-status case review record |
| `PATCH` | `/api/feedback/cases/{case_id}` | Update case decision, reviewer, notes, or label maturity |
| `GET` | `/api/feedback/evaluation` | Delayed-label maturity distortion curve + champion–challenger comparison |
| `POST` | `/api/feedback/models/{model_id}/approval` | Human reviewer sign-off update (`proposed_awaiting_review` / `approved_shadow_trial` / `rejected`) |
| `GET` | `/api/experiments/results` | Structured JSON results for Experiments 1–4 |

---

## 9. Local Setup, Data Download, Tests & Reproducibility

### Step 1 — Fetch Official IBM AMLSim (`HI-Small`) Data *(Optional; required to reproduce exact IBM numbers)*
Large dataset files live under `backend/data_cache/ibm_amlsim/` (gitignored). Without them, AegisGraph falls back automatically to the built-in deterministic generator (`generator.py`).

```powershell
$dir = "backend\data_cache\ibm_amlsim"
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$base = "https://huggingface.co/datasets/Sachin071002/IBM-AML-HI-Small/resolve/main"
Invoke-WebRequest -Uri "$base/HI-Small_Patterns.txt" -OutFile "$dir\HI-Small_Patterns.txt"
Invoke-WebRequest -Uri "$base/HI-Small_accounts.csv" -OutFile "$dir\HI-Small_accounts.csv"

# Sample 8 chronological 3 MB slices across HI-Small_Trans.csv (453.63 MB)
$out = "$dir\HI-Small_Trans_sample.csv"
if (Test-Path $out) { Remove-Item $out }
$first = $true
foreach ($mb in @(0, 120, 180, 230, 280, 340, 400, 449)) {
  $start = $mb * 1024 * 1024
  $end = $start + (3 * 1024 * 1024)
  $tmp = "$dir\slice_$mb.tmp"
  curl.exe -s -L -r "$start-$end" -o $tmp "$base/HI-Small_Trans.csv"
  $lines = Get-Content $tmp
  if ($first) { $lines[0..($lines.Length - 2)] | Out-File -FilePath $out -Encoding utf8; $first = $false }
  else { $lines[1..($lines.Length - 2)] | Add-Content -Path $out -Encoding utf8 }
  Remove-Item $tmp -Force
}
```

### Step 2 — Backend (FastAPI + Tests + Experiments)
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt

# Run automated unit & API integration tests (7/7 passing)
.\.venv\Scripts\pytest -v

# Reproduce Experiments 1–4 and regenerate docs/EXPERIMENT_RESULTS.md
.\.venv\Scripts\python -m experiments.run_all_experiments

# Start FastAPI server (http://127.0.0.1:8000 | Swagger UI: /docs)
.\.venv\Scripts\uvicorn app.main:app --reload --port 8000
```

> **Optional PostgreSQL 16 Backend:**
> ```powershell
> docker compose up -d postgres
> $env:DATABASE_URL="postgresql+psycopg://aegis:aegis@localhost:5432/aegisgraph"
> .\.venv\Scripts\uvicorn app.main:app --port 8000
> ```

### Step 3 — Frontend (React + TypeScript + Vite)
```powershell
cd frontend
npm install
npm run dev      # Open http://localhost:5173 (proxies /api -> 127.0.0.1:8000)
npm run build    # Type-check & build production bundle
```

---

## 10. Scientific Qualifications, Ethical Guardrails & Limitations

1. **Precision–Recall Tradeoff in Unsupervised Drift Attribution:** At `D_i >= 1.35`, Graph-Aware Drift Attribution achieves **`87.5%` Group Precision** and **`0.0%` False Attribution Rate** on Scenario A's counterfactual seasonal surge, but captures only **`4.76%`** of all 126 emerging IBM patterns because smaller 3–5 account rings with ~1 transaction/account in `Sep 6–10` stay below threshold. Lowering `D_i` increases recall while raising false group attribution.
2. **Slice Scope:** Benchmarks run on a **22,180-transaction chronological slice** of IBM `HI-Small` (`Sep 1–10, 2022`) rather than all 5.08M rows, and use a higher positive rate (**11.515%**) than production banking (`<0.2%`). Real institutional deployments require distributed storage, recalibration, and external validation.
3. **Synthetic vs. Real World:** IBM AMLSim itself is a realistic synthetic simulator, and device fingerprints attached for `CONNECT` are explicitly marked `is_synthetic_supplement=True`. Neither a drift signal nor a shared device link proves common ownership or financial crime.
4. **No Autonomous Action:** All consequential investigation decisions and champion–challenger model promotions remain strictly under human oversight.

---

## Additional Documentation

- [Technical Note (PS1 §1.5 & §1.7 Compliance)](docs/TECHNICAL_NOTE_PS1.md)
- [Comprehensive Ablation Study (DETECT + MONITOR)](docs/ABLATION_STUDY.md)
- [System Architecture & Screen-by-Screen Prototype Guide](docs/ARCHITECTURE.md)
- [Auto-Generated Experiment Results (Experiments 1–4)](docs/EXPERIMENT_RESULTS.md)
