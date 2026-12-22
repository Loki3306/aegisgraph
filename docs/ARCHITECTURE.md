# AegisGraph — System Architecture & Screen-by-Screen Prototype Guide

This specification defines AegisGraph's five internal processing stages, four user-facing capabilities, API contracts, and screen-by-screen interaction flow for prototype walkthroughs, wireframes, and demo videos.

---

## 1. End-to-End Architecture

```mermaid
flowchart TD
    D["Financial Transaction Data<br/>Transactions • Accounts • Beneficiaries • Devices • Merchants • Timestamps"]
    P["Stage 2: Data Preparation & Temporal Graph<br/>Zero-leakage causal features • Identifier resolution • Preserve timestamps"]

    subgraph CAP["Four Integrated User-Facing Capabilities"]
      M1["DETECT<br/>Rules (R1-R5) + XGBoost<br/>Exact TreeSHAP explanations"]
      M2["CONNECT<br/>NetworkX MultiDiGraph<br/>Direct vs Inferred links • Timeline"]
      M3["MONITOR<br/>Level A: PSI / KS Drift<br/>Level B: Graph-Aware Drift Attribution"]
      M4["FEEDBACK<br/>5-Status Case Review<br/>Delayed-label & Champion-Challenger"]
    end

    MAT["2×2 Investigation Prioritisation Matrix<br/>Separate Signals: Tx Risk × Network Change (D_i)"]
    UI["Investigator Intelligence Dashboard<br/>React + TypeScript + Cytoscape.js + Plotly"]

    D --> P
    P --> M1
    P --> M2
    P --> M3
    M1 --> MAT
    M3 --> MAT
    MAT --> UI
    M2 --> UI
    M4 --> UI
    UI -->|"Human review outcomes"| M4
    M4 -.->|"Mature cohorts only<br/>(no auto-retraining)"| M1
```

---

## 2. Screen-by-Screen Walkthrough (Ready for Slides & Video)

### Screen 0 — Persistent Command Header & Governance Strip
- **Scenario Switcher**: Instant toggle between:
  - **Scenario A: Widespread Seasonal Change (Days 31–45)** — broad festive surge (~₹2,400 → ~₹3,700).
  - **Scenario B: Coordinated Network Change (Days 46–60)** — near-baseline average with concentrated rings (`Report #024`, `Report #025`).
- **Governance Strip**: Constantly visible human-in-the-loop disclaimer reminding reviewers that anomalies, graph edges, and drift attribution scores are *not* proof of financial crime.

### Screen 1 — Overview & Investigation Prioritisation Matrix
- **Headline KPIs**: Flagged Transactions, Escalated Network Change Reports, Priority Review Queue count, and Mean Transaction Amount shift.
- **Interactive 2×2 Prioritisation Matrix**:
  - Top-right: **Priority Review** (high transaction risk *and* high network change $D_i$).
  - Top-left: **Review** (isolated high-risk transaction).
  - Bottom-right: **Monitor** (network behavioural shift without individually flagged transaction).
  - Bottom-left: **Routine**.
  - Clicking any quadrant navigates directly to `DETECT` pre-filtered to that queue.
- **Scenario Comparison Card**: Contrasts Scenario A vs Scenario B side-by-side.

### Screen 2 — DETECT (Risk Ranking & TreeSHAP Inspector)
- **Ranked Transaction Queue**: Filter by search term (TX ID, Account, Report ID) or Prioritisation Quadrant. Displays inline bars for **uncalibrated Risk Score** alongside separate **Network Change Score $D_i$** and tags (`Priority`, `Rapid`, `New ben`, `RPT-024`).
- **Transaction Detail & SHAP Chart**:
  - Compares `Rule Score (R1–R5)`, `XGBoost (Tx-Only)`, and `XGBoost (Behavioral)`.
  - Horizontal **Plotly TreeSHAP chart** showing exact positive (risk-increasing) and negative (risk-decreasing) feature impacts.
  - One-click CTAs: **Inspect in Graph (CONNECT)** and **Log Case Outcome**.

### Screen 3 — CONNECT (Interactive Temporal Network & Timeline)
- **Cytoscape.js Canvas**: Force, Directed Flow, and Concentric layouts; 1-hop / 2-hop expansion; quick preset buttons for `Report #024` and `Report #025`, or lookup any `TX-`, `ACC-`, or `RPT-` ID.
- **Visual Uncertainty Encoding**:
  - **Solid lines** = directly observed transfers, KYC ownership, or merchant payments.
  - **Dashed amber lines** = inferred associations (e.g., shared device fingerprint or fuzzy beneficiary alias) with explicit uncertainty caveat inside the inspector panel.
- **Synchronized Chronological Event Timeline**: Ordered table of every transfer in the subgraph displaying day, exact timestamp, rapid onward chain time delta (e.g. `+34m after TX-...`), newly observed beneficiary flag, and source record path.

### Screen 4 — MONITOR (Graph-Aware Drift Attribution)
- **Regime Classification Banner**: Distinguishes **`CONCENTRATED_NETWORK_CHANGE — Investigation Suggested`** (Scenario B) from **`BROAD_BEHAVIOURAL_CHANGE — Review for Seasonality`** (Scenario A).
- **Level B — Network Change Reports**: Flagship attribution card (`Network Change Report #024`) showing:
  - Accounts in group, Relevant transactions, New beneficiaries, Connected subgroups, Attribution share $A_G$, Concentration lift $C_G$.
  - Traceable per-account evidence bullets with $\Delta_{i,j}$ and $D_i$.
  - **Plotly Feature Contribution bar chart** (% share of group change score by feature).
  - Non-verdict interpretation box and CTAs: **Visualize Group in CONNECT** / **Escalate to Case Review**.
- **Level A — Conventional Distribution Comparison**: Feature selector (`Transaction Amount`, `Account Daily Frequency`, `New-Beneficiary Ratio`, `Rapid Onward-Transfer Ratio`, `Alert Rate`), overlaid **Plotly histograms**, PSI, KS statistic, % shift, and `Data Drift Signal` vs `Performance Change (Mature Labels Only)` tags.

### Screen 5 — FEEDBACK & Reproducible Experiments
- **Case Outcome Capture Form & Audit Table**: Supports all 5 statuses (`Pending`, `Under Investigation`, `Confirmed Suspicious`, `Likely Legitimate`, `Inconclusive`), linking case IDs, drift report IDs, transactions, entities, reviewer notes, and label maturity state.
- **Experiment 4 — Delayed-Label Maturity Chart**: Plotly line chart proving naive missing-as-negative evaluation under-reports precision at short review lags compared to maturity-aware cohort evaluation.
- **Champion–Challenger Validation**: Compares Rule Baseline, Champion (`XGBoost-Tx`), and Challenger (`XGBoost-Behavioral`) with explicit human sign-off toggle (**Approve for shadow trial** — never auto-deploys).
- **Experiments 1–3 Live Scorecard**: Exact chronological metrics across detection, drift attribution, and investigation usefulness.

---

## 3. REST API Summary

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Service status, loaded transaction count, SHAP backend |
| `GET` | `/api/overview?window=scenario_a\|scenario_b` | KPIs, 2×2 prioritisation matrix, scenario contrast |
| `GET` | `/api/detect/transactions` | Filterable ranked transactions with dual signals |
| `GET` | `/api/detect/transactions/{tx_id}` | Full record + TreeSHAP feature contributions |
| `GET` | `/api/connect/subgraph` | Cytoscape graph + chronological timeline (`tx_id`, `account_id`, or `report_id`) |
| `GET` | `/api/monitor/compare?window=scenario_a\|scenario_b` | Level A PSI/KS distributions + Level B Network Change Reports |
| `GET` | `/api/monitor/reports/{report_id}` | Drill-down evidence payload for one report |
| `GET/POST` | `/api/feedback/cases` | List or create investigator case outcomes |
| `PATCH` | `/api/feedback/cases/{case_id}` | Update status, notes, or mark label matured |
| `GET` | `/api/feedback/evaluation` | Delayed-label curve + champion-challenger metrics |
| `POST` | `/api/feedback/models/{model_id}/approval` | Human reviewer sign-off status update |
| `GET` | `/api/experiments/results` | Reproducible JSON output of Experiments 1–4 |
