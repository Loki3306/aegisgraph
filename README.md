# AegisGraph — Graph-Aware Financial Crime Intelligence

> **Don't just detect a suspicious transaction. Explain how the surrounding financial network is changing, where that change is happening, and what evidence an investigator should examine.**

AegisGraph is an end-to-end **investigator-assistance platform** implementing the integrated WCE Hackathon 2027 PS1 workflow — **DETECT**, **CONNECT**, **MONITOR**, and **FEEDBACK** — centered on **Graph-Aware Drift Attribution**.

> [!IMPORTANT]
> AegisGraph is **not** an autonomous fraud-decision engine. Anomaly scores, graph connections, and drift attribution reports prioritize human investigation — they are never proof of financial crime and trigger no automated account actions or model retraining.

---

## Core Innovation: Graph-Aware Drift Attribution

Conventional drift monitoring tracks bank-wide distributions (e.g., average amount ₹2,400 → ₹3,700) and cannot tell whether a shift stems from thousands of legitimate customers or a small coordinated group.

AegisGraph operates at the **entity and connected-network level**:

1. **Account-Level Behavioural Vectors** over Reference (`Days 1–30`) vs Current window (`Days 31–45` or `Days 46–60`):
   $$X_i^{(t)} = [f_i,\; a_i,\; b_i,\; n_i,\; io_i,\; r_i,\; c_i]$$
   (`tx_frequency`, `mean_amount`, `unique_beneficiaries`, `new_beneficiary_ratio`, `inflow_outflow_shift`, `rapid_onward_ratio`, `counterparty_concentration`).
2. **Robust Standardised Deviation** (with split-reference dispersion and population variance floors):
   $$\Delta_{i,j} = \frac{x_{i,j}^{\text{current}} - \mu_{i,j}^{\text{reference}}}{\sigma_{i,j}^{\text{reference}} + \epsilon}$$
3. **Account Change Score**:
   $$D_i = \sum_j w_j \, \tilde{\Delta}_{i,j}$$
4. **Coherence-Filtered Connected Group Attribution**:
   Connects elevated accounts ($D_i \ge \tau_D$) only when they share observed relationships **and** exhibit coherent positive behavioral shift vectors ($\cos(\Delta_u^+, \Delta_v^+) \ge \tau_{\text{coh}}$), decomposes internal subgroups via Girvan–Newman modularity, and ranks groups by attribution share and disproportionate population lift:
   $$A_G = \frac{\sum_{i \in G} D_i}{\sum_{i \in V} D_i + \epsilon}, \qquad C_G = \frac{A_G}{|G| / |V|}$$
5. **Traceable Evidence Retrieval**: Emits ranked reports such as **Network Change Report #024** containing exact accounts, subgroups, newly observed beneficiaries, rapid onward transfers, feature contributions, and non-verdict interpretation.

### Benchmark Data & Two-Scenario Evaluation

AegisGraph runs directly on **official IBM AMLSim (`HI-Small`, Sep 1–10, 2022)** (`22,180` audited transactions, `11,108` accounts, `10,250` entities, `126` emerging laundering patterns in `Sep 6–10`) alongside a counterfactual seasonal stress test:

| Scenario | Window | Regime | Key Empirical Result |
|---|---|---|---|
| **Scenario A: Seasonal Counterfactual** | Sep 6–10 (bg + `2.25×` surge) | `BROAD_BEHAVIOURAL_CHANGE` | Quantile PSI detects broad shift; **0 false network escalations** |
| **Scenario B: Real IBM `HI-Small`** | Sep 6–10 (unmodified) | `CONCENTRATED_NETWORK_CHANGE` | **87.5% Group Precision** across discovered clusters (`RPT-SCENARIO_B-001` isolates `PAT-213` `SCATTER-GATHER`, 9/10 accounts, 3.6× lift) |

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Frontend** | React 18, TypeScript, Vite, Tailwind CSS, **Cytoscape.js**, **Plotly.js** |
| **Backend** | Python 3.13, **FastAPI**, SQLAlchemy 2.0, Pydantic v2 |
| **Detection** | Transparent Rules (`R1–R5`), **XGBoost**, exact **TreeSHAP** |
| **Graph & Drift** | **NetworkX** (`MultiDiGraph` + Girvan–Newman modularity), **SciPy** (PSI/KS), custom attribution engine |
| **Storage** | **PostgreSQL 16** (via `docker-compose.yml`) or zero-config local **SQLite** fallback |

---

## Quickstart (Local Development)

### 1. Backend (FastAPI + ML/Graph Pipelines)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
# Run automated test suite
.\.venv\Scripts\pytest -v
# Generate reproducible Experiments 1-4 report
.\.venv\Scripts\python -m experiments.run_all_experiments
# Start API server (http://127.0.0.1:8000)
.\.venv\Scripts\uvicorn app.main:app --reload --port 8000
```

> **Using PostgreSQL instead of SQLite?**
> Start PostgreSQL with `docker compose up -d postgres` and set:
> `$env:DATABASE_URL="postgresql+psycopg://aegis:aegis@localhost:5432/aegisgraph"`

### 2. Frontend (React + TypeScript + Vite)

```powershell
cd frontend
npm install
npm run dev
# Open http://localhost:5173
```

---

## Project Structure

```text
aegisgraph/
├── docker-compose.yml               # Optional PostgreSQL 16 + full-stack profile
├── docs/
│   ├── TECHNICAL_NOTE_PS1.md        # PS1 §1.5 deliverable: provenance, math, results, limitations
│   ├── ARCHITECTURE.md              # Screen-by-screen walkthrough & API reference
│   └── EXPERIMENT_RESULTS.md        # Auto-generated metrics from Experiments 1-4
├── backend/
│   ├── app/
│   │   ├── data/                    # AMLSim-compatible generator (seed=42) & external CSV loader
│   │   ├── services/                # features, detect, connect, monitor, prioritization, feedback, pipeline
│   │   ├── api/routes.py            # FastAPI REST endpoints
│   │   ├── models.py & schemas.py   # SQLAlchemy ORM + Pydantic v2 schemas
│   │   └── main.py                  # App entrypoint & lifespan bootstrap
│   ├── experiments/run_all_experiments.py
│   └── tests/                       # Unit + end-to-end API tests
└── frontend/
    └── src/components/              # Overview, Detect, Connect, Monitor, Feedback & Experiments tabs
```

---

## Documentation

- [Technical Note (PS1 §1.5 & §1.7 Compliance)](docs/TECHNICAL_NOTE_PS1.md)
- [Architecture & Screen-by-Screen Prototype Guide](docs/ARCHITECTURE.md)
- [Reproducible Experiment Results (Experiments 1–4)](docs/EXPERIMENT_RESULTS.md)

## Scientific Qualification & Limitations

All benchmark results are produced on a deterministic, synthetic AMLSim-compatible dataset (`seed=42`) with clearly labeled synthetic supplements (devices, merchants, customer profiles). No real customer PII is used. External validation on larger IBM AMLSim exports and real institutional datasets is required before production claims.
