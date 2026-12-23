"""Generate AegisGraph_Detailed_Implementation_Document.pdf via headless Chrome.

Produces a clean, publication-grade multi-page PDF with:
  - Page 1: Highlighted Unique Solution (Graph-Aware Drift Attribution) & Executive Overview
  - Full System Design, SVG Architecture & 2x2 Matrix Diagrams
  - Complete Mathematical Formulations (Causal Features, PSI/KS, Delta_{i,j}, D_i, A_G, C_G, Platt, TreeSHAP)
  - Module-by-Module Implementation (DETECT, CONNECT, MONITOR, FEEDBACK, DB, API, UI)
  - Exact Empirical Results (Experiments 1-4 & Ablation Suites A1-A4, B1-B3) from IBM HI-Small
"""

from __future__ import annotations

import subprocess
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parent
HTML_PATH = DOCS_DIR / "_aegisgraph_impl_doc.html"
PDF_PATH = DOCS_DIR / "AegisGraph_Detailed_Implementation_Document.pdf"
CHROME_EXE = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

HTML_CONTENT = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>AegisGraph — Detailed Implementation Document</title>
<style>
  @page {
    size: A4;
    margin: 14mm 14mm 15mm 14mm;
    @bottom-right {
      content: "AegisGraph Technical Implementation  •  Page " counter(page) " of " counter(pages);
      font-family: 'Segoe UI', Inter, Arial, sans-serif;
      font-size: 8pt;
      color: #64748b;
    }
  }
  @page :first {
    margin-top: 12mm;
  }
  * { box-sizing: border-box; }
  body {
    font-family: 'Segoe UI', Inter, -apple-system, Arial, sans-serif;
    font-size: 9pt;
    line-height: 1.38;
    color: #0f172a;
    margin: 0;
    padding: 0;
  }
  h1, h2, h3, h4 { color: #0b1220; margin: 0 0 6px 0; font-weight: 700; }
  h2 {
    font-size: 12.5pt;
    border-bottom: 2px solid #1e40af;
    padding-bottom: 3px;
    margin-top: 14px;
    margin-bottom: 8px;
    page-break-after: avoid;
  }
  h3 {
    font-size: 10.3pt;
    color: #1e3a8a;
    margin-top: 10px;
    margin-bottom: 4px;
    page-break-after: avoid;
  }
  p { margin: 0 0 7px 0; }
  ul, ol { margin: 0 0 8px 0; padding-left: 18px; }
  li { margin-bottom: 3px; }
  code {
    font-family: 'Cascadia Code', 'Consolas', monospace;
    font-size: 8.4pt;
    background: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
    color: #0f172a;
  }
  .page-break { page-break-before: always; }
  .avoid-break { page-break-inside: avoid; }

  /* Cover / Page 1 Header */
  .hero {
    background: linear-gradient(135deg, #0b1220 0%, #172554 100%);
    color: #ffffff;
    border-radius: 10px;
    padding: 12px 18px;
    margin-bottom: 9px;
  }
  .hero code {
    background: rgba(255, 255, 255, 0.16);
    color: #f8fafc;
  }
  .hero-kicker {
    font-size: 7.8pt;
    text-transform: uppercase;
    letter-spacing: 1.4px;
    color: #5eead4;
    font-weight: 700;
    margin-bottom: 4px;
  }
  .hero-title {
    font-size: 20pt;
    font-weight: 800;
    margin: 0 0 4px 0;
    color: #ffffff;
    letter-spacing: -0.3px;
  }
  .hero-sub {
    font-size: 9.8pt;
    color: #cbd5e1;
    margin: 0;
  }

  /* Unique Solution Highlight Box on Page 1 */
  .unique-box {
    border: 2px solid #dc2626;
    border-left: 7px solid #dc2626;
    background: linear-gradient(90deg, #fef2f2 0%, #ffffff 45%);
    border-radius: 8px;
    padding: 9px 13px;
    margin-bottom: 9px;
    page-break-inside: avoid;
  }
  .unique-badge {
    display: inline-block;
    background: #dc2626;
    color: #ffffff;
    font-size: 7.5pt;
    font-weight: 700;
    letter-spacing: 0.8px;
    text-transform: uppercase;
    padding: 2px 8px;
    border-radius: 999px;
    margin-bottom: 5px;
  }
  .unique-title {
    font-size: 13pt;
    font-weight: 800;
    color: #991b1b;
    margin: 0 0 5px 0;
  }
  .quote-bar {
    background: #f8fafc;
    border-left: 3px solid #0f766e;
    padding: 6px 10px;
    font-style: italic;
    color: #1e293b;
    margin: 6px 0 8px 0;
    font-size: 9.2pt;
  }

  /* Grid cards */
  .grid-4 {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin-bottom: 10px;
  }
  .grid-2 {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin-bottom: 10px;
  }
  .kpi-card {
    border: 1px solid #cbd5e1;
    border-radius: 7px;
    padding: 8px 10px;
    background: #ffffff;
  }
  .kpi-label { font-size: 7.5pt; color: #64748b; font-weight: 600; text-transform: uppercase; }
  .kpi-val { font-size: 13pt; font-weight: 800; color: #0b1220; margin: 2px 0; }
  .kpi-note { font-size: 7.6pt; color: #475569; }

  .cap-card {
    border: 1px solid #cbd5e1;
    border-top: 3px solid #1e40af;
    border-radius: 7px;
    padding: 8px 10px;
    background: #f8fafc;
  }
  .cap-card h4 { font-size: 9.3pt; color: #1e3a8a; margin-bottom: 3px; }
  .cap-card p { font-size: 8.3pt; margin: 0; color: #334155; }

  .gov-banner {
    background: #fffbeb;
    border: 1px solid #fcd34d;
    border-left: 5px solid #d97706;
    border-radius: 6px;
    padding: 7px 11px;
    font-size: 8.5pt;
    color: #78350f;
    margin-bottom: 8px;
    page-break-inside: avoid;
  }

  /* Tables */
  table {
    width: 100%;
    border-collapse: collapse;
    margin: 6px 0 10px 0;
    font-size: 8.2pt;
    page-break-inside: avoid;
  }
  th {
    background: #0f172a;
    color: #ffffff;
    text-align: left;
    padding: 5px 7px;
    font-weight: 600;
    font-size: 7.9pt;
  }
  td {
    border-bottom: 1px solid #e2e8f0;
    padding: 4.5px 7px;
    vertical-align: top;
  }
  tr:nth-child(even) td { background: #f8fafc; }
  .num { text-align: right; font-variant-numeric: tabular-nums; font-family: 'Cascadia Code', Consolas, monospace; }
  .hl td { background: #eff6ff !important; font-weight: 600; }
  .hl-red td { background: #fef2f2 !important; font-weight: 600; }

  /* Math formula blocks */
  .formula-box {
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-left: 4px solid #1e40af;
    border-radius: 6px;
    padding: 8px 12px;
    margin: 6px 0 9px 0;
    page-break-inside: avoid;
  }
  .formula-title {
    font-size: 8.3pt;
    font-weight: 700;
    color: #1e3a8a;
    margin-bottom: 4px;
    text-transform: uppercase;
    letter-spacing: 0.4px;
  }
  .math {
    font-family: 'Cambria Math', 'Times New Roman', Georgia, serif;
    font-size: 10.6pt;
    color: #0b1220;
    text-align: center;
    padding: 3px 0;
  }
  .math-inline {
    font-family: 'Cambria Math', 'Times New Roman', Georgia, serif;
    font-size: 10pt;
  }
  .frac {
    display: inline-block;
    vertical-align: middle;
    text-align: center;
    margin: 0 3px;
  }
  .frac > span { display: block; padding: 0 4px; }
  .frac > span.num-part { border-bottom: 1px solid #0b1220; }
  .math-note { font-size: 8.1pt; color: #475569; margin-top: 3px; }

  .svg-wrap {
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 8px;
    background: #ffffff;
    margin: 6px 0 10px 0;
    page-break-inside: avoid;
    text-align: center;
  }
</style>
</head>
<body>

<!-- ==================== PAGE 1: UNIQUE SOLUTION HIGHLIGHT ==================== -->
<div class="hero">
  <div class="hero-kicker">WCE Hackathon 2027 • Problem Statement 1 • Detailed Implementation Specification</div>
  <h1 class="hero-title">AegisGraph: Temporal Financial Crime Intelligence</h1>
  <p class="hero-sub">Evidence-Led Investigation, Chronological Risk Ranking &amp; Graph-Aware Drift Attribution on Official IBM AMLSim (<code>HI-Small</code>)</p>
</div>

<div class="unique-box">
  <div class="unique-badge">Our Unique Solution &amp; Primary Innovation</div>
  <h2 class="unique-title" style="border:none; padding:0; margin:0 0 5px 0;">Graph-Aware Drift Attribution</h2>
  <div class="quote-bar">
    “Don’t just detect a suspicious transaction. Explain <strong>how</strong> the surrounding financial network is changing, <strong>where</strong> that change is happening, and <strong>what exact evidence</strong> an investigator should examine.”
  </div>
  <p>
    Conventional bank drift monitors track global averages (e.g., bank-wide transaction amount or PSI). When global drift fires, investigators cannot tell whether the shift comes from <strong>thousands of legitimate customers</strong> during a festive/seasonal wave (<em>Scenario A</em>) or a <strong>small coordinated laundering ring</strong> whose activity barely moves the bank-wide average (<em>Scenario B</em>).
  </p>
  <p style="margin-bottom:0;">
    <strong>AegisGraph solves this gap</strong> by attributing behavioural change across time windows directly to <strong>connected, coherently shifting subgraphs</strong>: it measures standardized per-account behavioural deviations (<span class="math-inline">&Delta;<sub>i,j</sub></span>), aggregates directional account change scores (<span class="math-inline">D<sub>i</sub></span>), filters network edges by behavioural cosine coherence (<span class="math-inline">cos(&Delta;<sub>u</sub><sup>+</sup>, &Delta;<sub>v</sub><sup>+</sup>) &ge; 0.35</span>), recovers 1-hop originator accounts, decomposes internal subgroups via graph modularity, and produces ranked <strong>Network Change Reports</strong> backed by traceable transactions, attribution share (<span class="math-inline">A<sub>G</sub></span>), and concentration lift (<span class="math-inline">C<sub>G</sub></span>).
  </p>
</div>

<div class="grid-4">
  <div class="kpi-card">
    <div class="kpi-label">DETECT PR-AUC (IBM HI-Small)</div>
    <div class="kpi-val" style="color:#1e40af;">0.9270</div>
    <div class="kpi-note"><code>xgb_full_graph</code> (+0.111 vs Tx-Only) • P@50 = 1.000</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Platt Calibration ECE</div>
    <div class="kpi-val" style="color:#0f766e;">0.0115</div>
    <div class="kpi-note">−83.4% ECE vs raw XGB (0.0692) • Brier 0.0292</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Drift Group Precision</div>
    <div class="kpi-val" style="color:#b91c1c;">87.5%</div>
    <div class="kpi-note">7/8 flagged clusters match real IBM patterns</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Seasonal False Escalations</div>
    <div class="kpi-val" style="color:#0f766e;">0.0000</div>
    <div class="kpi-note">0 false ring alerts under 2.25&times; seasonal surge</div>
  </div>
</div>

<h3 style="margin-top:4px;">Four Connected Capabilities in One Auditable Workflow</h3>
<div class="grid-4">
  <div class="cap-card">
    <h4>1. DETECT</h4>
    <p>Rules (<code>R1–R5</code>) + early-stopped chronological XGBoost + Platt calibration + exact <code>shap.TreeExplainer</code> attributions.</p>
  </div>
  <div class="cap-card">
    <h4>2. CONNECT</h4>
    <p><code>NetworkX MultiDiGraph</code> separating <code>direct_observed</code> transfers from <code>inferred_association</code> links + chronological timeline.</p>
  </div>
  <div class="cap-card">
    <h4>3. MONITOR</h4>
    <p>Level A quantile PSI/KS drift + Level B <strong>Graph-Aware Drift Attribution</strong> isolating concentrated clusters vs seasonal waves.</p>
  </div>
  <div class="cap-card">
    <h4>4. FEEDBACK</h4>
    <p>5-status case audit log, delayed-label distortion quantification, and human-signed champion–challenger validation.</p>
  </div>
</div>

<div class="gov-banner">
  <strong>Human-in-the-Loop Governance Guarantee:</strong> AegisGraph is strictly an investigator-assistance platform. No anomaly score, graph edge, or drift attribution report constitutes proof of financial crime. The system triggers <strong>zero</strong> automated account freezes, <strong>zero</strong> criminal verdicts, and <strong>zero</strong> automated model retraining on unverified feedback.
</div>

<table>
  <thead>
    <tr><th>How AegisGraph Differs from Conventional Systems</th><th>Conventional Monitoring</th><th>AegisGraph Solution</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>Drift Granularity</strong></td><td>Bank-wide average / global PSI only</td><td>Entity (<span class="math-inline">D<sub>i</sub></span>) + coherence-filtered subgraph (<span class="math-inline">A<sub>G</sub>, C<sub>G</sub></span>)</td></tr>
    <tr><td><strong>Seasonal vs Ring Separation</strong></td><td>Fires false drift alerts during seasonal surges</td><td>Distinguishes <code>BROAD_BEHAVIOURAL_CHANGE</code> from <code>CONCENTRATED_NETWORK_CHANGE</code></td></tr>
    <tr><td><strong>Signal Separation</strong></td><td>Conflates anomaly scores &amp; drift alerts</td><td>Separate axes combined only in the 2&times;2 <strong>Investigation Prioritisation Matrix</strong></td></tr>
    <tr><td><strong>Link Uncertainty</strong></td><td>Treats shared device/IP as proven collusion</td><td>Explicit <code>direct_observed</code> vs <code>inferred_association</code> edge classification</td></tr>
    <tr><td><strong>Delayed Labels</strong></td><td>Treats pending alerts as negative (distorts precision)</td><td>Maturity-aware cohort evaluation + human sign-off for model promotion</td></tr>
  </tbody>
</table>

<!-- ==================== PAGE 2: SYSTEM ARCHITECTURE & DATA ==================== -->
<div class="page-break"></div>
<h2>1. End-to-End System Architecture</h2>
<p>
  AegisGraph is organized into five internal processing stages powering four user-facing capabilities. Data flows strictly forward in time during feature engineering and model training to prevent future leakage, while the FastAPI backend serves persisted XGBoost/Platt artifacts, NetworkX subgraphs, drift attribution reports, and PostgreSQL/SQLite case records to a React + TypeScript + Cytoscape.js + Plotly.js investigator workspace.
</p>

<div class="svg-wrap">
  <svg width="690" height="245" viewBox="0 0 690 280" xmlns="http://www.w3.org/2000/svg" style="font-family:'Segoe UI',Arial,sans-serif;">
    <defs>
      <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
      </marker>
    </defs>
    <!-- Stage 1 -->
    <rect x="10" y="12" width="670" height="40" rx="6" fill="#0f172a"/>
    <text x="345" y="29" fill="#5eead4" font-size="9" font-weight="700" text-anchor="middle">STAGE 1: DATA INGESTION &amp; NORMALIZATION</text>
    <text x="345" y="43" fill="#e2e8f0" font-size="9.5" text-anchor="middle">Official IBM AMLSim HI-Small (22,180 txs • 11,108 accounts • 10,250 entities) • Fixed FX-to-USD • Synthetic Device Supplement</text>
    <line x1="345" y1="52" x2="345" y2="68" stroke="#334155" stroke-width="1.6" marker-end="url(#arr)"/>

    <!-- Stage 2 -->
    <rect x="10" y="70" width="670" height="38" rx="6" fill="#eff6ff" stroke="#1e40af" stroke-width="1.2"/>
    <text x="345" y="86" fill="#1e3a8a" font-size="9" font-weight="700" text-anchor="middle">STAGE 2: STRICTLY CAUSAL FEATURE &amp; WINDOW ENGINE (t' &lt; t)</text>
    <text x="345" y="100" fill="#1e293b" font-size="9" text-anchor="middle">20 Point-in-Time Features (Velocity, Hist Amount, Counterparty HHI, Rapid Onward &le;2h, 7d Graph Degrees) + H1/H2 Account Vectors</text>

    <!-- Arrows to 4 modules -->
    <line x1="92" y1="108" x2="92" y2="128" stroke="#334155" stroke-width="1.5" marker-end="url(#arr)"/>
    <line x1="260" y1="108" x2="260" y2="128" stroke="#334155" stroke-width="1.5" marker-end="url(#arr)"/>
    <line x1="430" y1="108" x2="430" y2="128" stroke="#334155" stroke-width="1.5" marker-end="url(#arr)"/>
    <line x1="598" y1="108" x2="598" y2="128" stroke="#334155" stroke-width="1.5" marker-end="url(#arr)"/>

    <!-- 4 Capability Boxes -->
    <rect x="10" y="130" width="162" height="72" rx="6" fill="#ffffff" stroke="#1e40af" stroke-width="1.4"/>
    <rect x="10" y="130" width="162" height="18" rx="4" fill="#1e40af"/>
    <text x="91" y="142" fill="#ffffff" font-size="9" font-weight="700" text-anchor="middle">DETECT</text>
    <text x="91" y="160" fill="#0f172a" font-size="8.2" text-anchor="middle">Rules R1–R5 + XGBoost</text>
    <text x="91" y="172" fill="#0f172a" font-size="8.2" text-anchor="middle">Platt Calib. + Hybrid Blend</text>
    <text x="91" y="184" fill="#475569" font-size="8" text-anchor="middle">Exact TreeSHAP Values</text>

    <rect x="180" y="130" width="162" height="72" rx="6" fill="#ffffff" stroke="#0f766e" stroke-width="1.4"/>
    <rect x="180" y="130" width="162" height="18" rx="4" fill="#0f766e"/>
    <text x="261" y="142" fill="#ffffff" font-size="9" font-weight="700" text-anchor="middle">CONNECT</text>
    <text x="261" y="160" fill="#0f172a" font-size="8.2" text-anchor="middle">NetworkX MultiDiGraph</text>
    <text x="261" y="172" fill="#0f172a" font-size="8.2" text-anchor="middle">Direct vs Inferred Links</text>
    <text x="261" y="184" fill="#475569" font-size="8" text-anchor="middle">Chronological Timeline</text>

    <rect x="350" y="130" width="162" height="72" rx="6" fill="#fef2f2" stroke="#dc2626" stroke-width="1.6"/>
    <rect x="350" y="130" width="162" height="18" rx="4" fill="#dc2626"/>
    <text x="431" y="142" fill="#ffffff" font-size="9" font-weight="700" text-anchor="middle">MONITOR (INNOVATION)</text>
    <text x="431" y="160" fill="#0f172a" font-size="8.2" text-anchor="middle">Level A: Quantile PSI / KS</text>
    <text x="431" y="172" fill="#991b1b" font-size="8.2" font-weight="700" text-anchor="middle">Level B: Graph Drift Attrib.</text>
    <text x="431" y="184" fill="#475569" font-size="8" text-anchor="middle">Network Change Reports</text>

    <rect x="520" y="130" width="160" height="72" rx="6" fill="#ffffff" stroke="#d97706" stroke-width="1.4"/>
    <rect x="520" y="130" width="160" height="18" rx="4" fill="#d97706"/>
    <text x="600" y="142" fill="#ffffff" font-size="9" font-weight="700" text-anchor="middle">FEEDBACK</text>
    <text x="600" y="160" fill="#0f172a" font-size="8.2" text-anchor="middle">5-Status Case Audit Log</text>
    <text x="600" y="172" fill="#0f172a" font-size="8.2" text-anchor="middle">Delayed-Label Maturity</text>
    <text x="600" y="184" fill="#475569" font-size="8" text-anchor="middle">Human-Signed Promotion</text>

    <!-- Arrows to Prioritisation Matrix & UI -->
    <line x1="91" y1="202" x2="220" y2="222" stroke="#1e40af" stroke-width="1.4" marker-end="url(#arr)"/>
    <line x1="431" y1="202" x2="310" y2="222" stroke="#dc2626" stroke-width="1.4" marker-end="url(#arr)"/>
    <line x1="261" y1="202" x2="261" y2="222" stroke="#0f766e" stroke-width="1.4" marker-end="url(#arr)"/>
    <line x1="600" y1="202" x2="540" y2="222" stroke="#d97706" stroke-width="1.4" marker-end="url(#arr)"/>

    <rect x="10" y="224" width="670" height="44" rx="6" fill="#f1f5f9" stroke="#475569" stroke-width="1.2"/>
    <text x="345" y="242" fill="#0b1220" font-size="9" font-weight="700" text-anchor="middle">STAGE 4–5: 2&times;2 PRIORITISATION MATRIX &amp; INVESTIGATOR INTELLIGENCE UI</text>
    <text x="345" y="257" fill="#334155" font-size="8.5" text-anchor="middle">FastAPI REST API + SQLAlchemy 2.0 (PostgreSQL 16 / SQLite)  &harr;  React 18 + TypeScript + Cytoscape.js + Plotly.js</text>
  </svg>
</div>

<h3>1.1 Official IBM AMLSim (<code>HI-Small</code>) Benchmark &amp; Data Provenance</h3>
<p>
  Rather than validating solely on hand-crafted synthetic rings, AegisGraph ingests and audits the official <strong>IBM AMLSim (<code>HI-Small</code>)</strong> dataset (<code>backend/app/data/ibm_amlsim_loader.py</code>):
</p>
<ul>
  <li><strong>Ground-Truth Patterns (<code>HI-Small_Patterns.txt</code>):</strong> 370 laundering patterns (3,209 laundering txs over Sep 1–18, 2022) across all 8 IBM typologies: <code>FAN-OUT</code> (48), <code>FAN-IN</code> (40), <code>CYCLE</code> (54), <code>GATHER-SCATTER</code> (51), <code>SCATTER-GATHER</code> (44), <code>BIPARTITE</code> (49), <code>STACK</code> (43), and <code>RANDOM</code> (41).</li>
  <li><strong>Entity &amp; Bank Registry (<code>HI-Small_accounts.csv</code>):</strong> 518,581 accounts across 166,207 legal entities (<code>Corporation</code>, <code>Sole Proprietorship</code>, <code>Partnership</code>) and 30,470 banks.</li>
  <li><strong>Audited Chronological Slice (<code>Sep 1–10, 2022</code>):</strong> <strong>22,180 transactions</strong>, <strong>11,108 accounts</strong>, <strong>10,250 legal entities</strong>, and <strong>2,554 laundering transactions</strong> (<strong>11.515%</strong> positive rate in the pattern-connected slice), with all multi-currency values normalized to <strong>USD</strong> via fixed FX rates.</li>
  <li><strong>Chronological Split (Zero Future Leakage):</strong> Train = <code>Sep 1–4</code> (8,683 txs, 1,001 positives), Validation = <code>Sep 5</code> (2,749 txs, 490 positives), Test = <code>Sep 6–10</code> (10,748 txs, 1,563 positives across <strong>126 emerging patterns</strong> with &ge; 3 accounts).</li>
  <li><strong>Scenario A Counterfactual Stress Test:</strong> Unmodified <code>Sep 6–10</code> normal background transactions (emerging laundering excluded) with a <code>2.25&times;</code> festive spend surge on 65% of normal transactions to measure false-escalation resistance under broad seasonal drift.</li>
  <li><strong>Synthetic Supplement Disclosure:</strong> Device fingerprints (<code>is_synthetic_supplement=True</code>) are attached deterministically to illustrate <code>inferred_association</code> uncertainty in <code>CONNECT</code>, since IBM AMLSim omits device telemetry. Zero real PII is used.</li>
</ul>

<h3>1.2 Separate-Signal Investigation Prioritisation Matrix</h3>
<p>
  Transaction Risk (<code>DETECT</code>) and Network Behavioural Change (<code>MONITOR</code>) answer different questions and are never conflated into a single probability. They combine strictly as triage axes:
</p>
<table>
  <thead>
    <tr><th style="width:22%;">Tx Risk (<code>DETECT</code>) \ Network (<code>MONITOR</code>)</th><th style="width:39%;">Low Network Change (<span class="math-inline">D<sub>i</sub> &lt; 1.35</span>)</th><th style="width:39%;">High Network Change (<span class="math-inline">D<sub>i</sub> &ge; 1.35</span>)</th></tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>High Tx Risk (<span class="math-inline">R &ge; 0.50</span>)</strong></td>
      <td><strong>Review:</strong> Individually unusual transaction without elevated network behavioural change.</td>
      <td style="background:#fef2f2;"><strong>Priority Review:</strong> Unusual transaction inside an actively changing connected network group.</td>
    </tr>
    <tr>
      <td><strong>Low Tx Risk (<span class="math-inline">R &lt; 0.50</span>)</strong></td>
      <td><strong>Routine:</strong> No strong signal from either transaction detector or network drift attribution.</td>
      <td><strong>Monitor:</strong> Connected behavioural shift without an individually flagged transaction (early ring warning).</td>
    </tr>
  </tbody>
</table>

<!-- ==================== PAGE 3-4: ALL MATHEMATICAL FORMULAE ==================== -->
<div class="page-break"></div>
<h2>2. Complete Mathematical Formulations</h2>

<h3>2.1 Strictly Causal Point-in-Time Transaction Features (<code>t' &lt; t</code>)</h3>
<p>
  For each chronologically ordered transaction <span class="math-inline">e<sub>k</sub> = (s, r, a, &tau;)</span> at timestamp <span class="math-inline">&tau;</span> from sender <span class="math-inline">s</span> to receiver <span class="math-inline">r</span> of USD amount <span class="math-inline">a</span>, rolling state is updated <strong>only after</strong> emitting features so zero future events leak into <span class="math-inline">x<sub>k</sub></span>:
</p>

<div class="formula-box">
  <div class="formula-title">Formula Group 1 — Transaction-Level Causal Features (20 Features across 6 Groups)</div>
  <div class="math">
    Ratio<sub>hist</sub>(k) = <span class="frac"><span class="num-part">a<sub>k</sub></span><span>max(&mu;<sub>s,&lt;&tau;</sub>, 250)</span></span>, &nbsp;&nbsp;&nbsp;
    IO<sub>7d</sub>(s, &tau;) = <span class="frac"><span class="num-part">&Sigma;<sub>in,7d</sub> a + 1</span><span>&Sigma;<sub>out,7d</sub> a + a<sub>k</sub> + 1</span></span>, &nbsp;&nbsp;&nbsp;
    HHI<sub>30d</sub>(s, &tau;) = &Sigma;<sub>u</sub> <span class="frac"><span class="num-part">c<sub>s,u,30d</sub></span><span>N<sub>s,30d</sub></span></span><sup>2</sup>
  </div>
  <div class="math">
    I<sub>rapid</sub>(k) = 1 &nbsp;iff&nbsp; &exist; inflow (r' &rarr; s, a<sub>in</sub>, &tau;<sub>in</sub>) : 0 &le; &tau; &minus; &tau;<sub>in</sub> &le; 2h &nbsp;&and;&nbsp; 0.18 a<sub>in</sub> &le; a<sub>k</sub> &le; 1.15 a<sub>in</sub>
  </div>
  <div class="math-note">
    <strong>Graph Topology Group (5 causal features):</strong>
    <code>sender_out_degree_7d</code> = |{u : (s &rarr; u) in [&tau;&minus;7d, &tau;)}|,
    <code>sender_in_degree_7d</code> = |{u : (u &rarr; s) in [&tau;&minus;7d, &tau;)}|,
    <code>receiver_in_degree_7d</code>, <code>receiver_out_degree_7d</code>, and
    <code>is_reciprocal_pair</code> = 1[(r &rarr; s) observed at t' &lt; &tau;].
  </div>
</div>

<h3>2.2 Level A — Conventional Drift: Quantile Banking PSI &amp; 2-Sample KS</h3>
<p>
  Because multi-currency banking amounts span orders of magnitude ($1 to $5M+ wires), equal-width linear bins collapse 98% of normal transactions into bin 0. AegisGraph therefore computes <strong>Population Stability Index (PSI)</strong> over reference quantile edges <span class="math-inline">{q<sub>0</sub>, &hellip;, q<sub>B</sub>}</span> with Laplace smoothing (<span class="math-inline">0.5</span>):
</p>

<div class="formula-box">
  <div class="formula-title">Formula Group 2 — Level A Distribution Drift Signals</div>
  <div class="math">
    p<sub>b</sub> = <span class="frac"><span class="num-part">count<sub>ref</sub>(b) + 0.5</span><span>N<sub>ref</sub> + 0.5 B</span></span>, &nbsp;&nbsp;
    q<sub>b</sub> = <span class="frac"><span class="num-part">count<sub>cur</sub>(b) + 0.5</span><span>N<sub>cur</sub> + 0.5 B</span></span>, &nbsp;&nbsp;
    PSI = &Sigma;<sub>b=1..B</sub> (q<sub>b</sub> &minus; p<sub>b</sub>) &middot; ln<span class="frac"><span class="num-part">q<sub>b</sub></span><span>p<sub>b</sub></span></span>
  </div>
  <div class="math">
    KS = sup<sub>x</sub> | F<sub>ref</sub>(x) &minus; F<sub>cur</sub>(x) |
  </div>
  <div class="math-note">
    Severity thresholds: <code>high</code> if PSI &ge; 0.25 or KS &ge; 0.22; <code>moderate</code> if PSI &ge; 0.10 or KS &ge; 0.10; else <code>stable</code>. Tagged strictly as <code>data_drift_signal</code> (never proof of concept drift alone).
  </div>
</div>

<h3>2.3 Level B — Graph-Aware Drift Attribution (Core Innovation)</h3>
<p>
  The Reference window is partitioned into two sub-windows (<span class="math-inline">H<sub>1</sub>, H<sub>2</sub></span>) so horizon-dependent counts (<span class="math-inline">b<sub>i</sub></span>) scale cleanly to the Current window length <span class="math-inline">L<sub>cur</sub></span>, and <span class="math-inline">n<sub>i</sub></span> is measured against prior seen counterparties. Each account <span class="math-inline">i</span> is represented by the 7-dimensional behavioural vector:
</p>

<div class="formula-box">
  <div class="formula-title">Formula Group 3 — Account Behavioural Vector &amp; Robust Standardised Deviation</div>
  <div class="math">
    X<sub>i</sub><sup>(t)</sup> = [ f<sub>i</sub>, &nbsp; a<sub>i</sub>, &nbsp; b<sub>i</sub>, &nbsp; n<sub>i</sub>, &nbsp; io<sub>i</sub>, &nbsp; r<sub>i</sub>, &nbsp; c<sub>i</sub> ], &nbsp;&nbsp;&nbsp;&nbsp;
    io<sub>i</sub> = | ln <span class="frac"><span class="num-part">Inflow<sub>i</sub> + 1</span><span>Outflow<sub>i</sub> + 1</span></span> |, &nbsp;&nbsp;&nbsp;&nbsp;
    &Delta;<sub>i,j</sub> = clip( <span class="frac"><span class="num-part">x<sub>i,j</sub><sup>cur</sup> &minus; &mu;<sub>i,j</sub><sup>ref</sup></span><span>&sigma;<sub>i,j</sub><sup>ref</sup> + &epsilon;</span></span>, &minus;8, 8 )
  </div>
  <div class="math">
    &sigma;<sub>i,j</sub><sup>ref</sup> = max( std<sub>i,j</sub><sup>H1,H2</sup>, &nbsp; 0.65 &middot; &sigma;<sub>pop,j</sub>, &nbsp; floor<sub>j</sub> ), &nbsp;&nbsp;&nbsp;&nbsp;
    &sigma;<sub>pop,j</sub> = max( std<sub>pop,j</sub>, &nbsp; 1.4826 &middot; MAD<sub>pop,j</sub>, &nbsp; floor<sub>j</sub> )
  </div>
  <div class="math-note">
    <strong>Configured Weights &amp; Floors:</strong>
    <code>new_beneficiary_ratio</code> (w=0.24, floor=0.15), <code>tx_frequency</code> (0.20, 0.20), <code>unique_beneficiaries</code> (0.16, 1.20), <code>rapid_onward_ratio</code> (0.16, 0.10), <code>mean_amount</code> (0.08, 2000.0), <code>inflow_outflow_shift</code> (0.08, 0.50), <code>counterparty_concentration</code> (0.08, 0.20).
  </div>
</div>

<div class="formula-box">
  <div class="formula-title">Formula Group 4 — Account Change Score, Coherence Graph, Attribution Share &amp; Concentration Lift</div>
  <div class="math">
    D<sub>i</sub> = &lambda;<sub>i</sub> &Sigma;<sub>j=1..7</sub> w<sub>j</sub> &middot; &Delta;&#771;<sub>i,j</sub>, &nbsp;&nbsp; where &Delta;&#771;<sub>i,j</sub> = max(0, &Delta;<sub>i,j</sub>) for directional axes, |&Delta;<sub>i,j</sub>| otherwise; &nbsp; &lambda;<sub>i</sub> = 0.45 if tx_count<sub>i</sub> &lt; 2 else 1.0
  </div>
  <div class="math">
    Edge(u, v) &isin; G<sub>coh</sub> &nbsp;iff&nbsp; D<sub>u</sub>, D<sub>v</sub> &ge; &tau;<sub>D</sub> &nbsp;&and;&nbsp; (u, v) observed &nbsp;&and;&nbsp;
    <span class="frac"><span class="num-part">&Delta;<sub>u</sub><sup>+</sup> &middot; &Delta;<sub>v</sub><sup>+</sup></span><span>||&Delta;<sub>u</sub><sup>+</sup>||<sub>2</sub> ||&Delta;<sub>v</sub><sup>+</sup>||<sub>2</sub></span></span> &ge; 0.35
  </div>
  <div class="math">
    A<sub>G</sub> = <span class="frac"><span class="num-part">&Sigma;<sub>i &isin; G</sub> D<sub>i</sub></span><span>&Sigma;<sub>i &isin; V</sub> D<sub>i</sub> + &epsilon;</span></span>, &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
    C<sub>G</sub> = <span class="frac"><span class="num-part">A<sub>G</sub></span><span>|G| / |V|</span></span>
  </div>
  <div class="math-note">
    <strong>1-Hop Originator Recovery:</strong> Direct neighbor n of a seed group with D<sub>n</sub> &ge; 0.58 and (&Delta;<sub>n,new_ben</sub> &ge; 0.5 or &Delta;<sub>n,amt</sub> &ge; 1.5) is recovered. Internal subgroups are decomposed via Kernighan–Lin / Girvan–Newman modularity (Q &ge; 0.14).
  </div>
</div>

<h3>2.4 Detection Scoring, Platt Calibration, Hybrid Blend &amp; TreeSHAP</h3>
<div class="formula-box">
  <div class="formula-title">Formula Group 5 — Rules, Platt Probability Calibration, Calibration Metrics &amp; Additive SHAP</div>
  <div class="math">
    S<sub>rule</sub>(x) = min(1, &nbsp; 0.25&middot;R<sub>1</sub> + 0.25&middot;R<sub>2</sub> + 0.35&middot;R<sub>3</sub> + 0.12&middot;R<sub>4</sub> + 0.15&middot;R<sub>5</sub>)
  </div>
  <div class="math">
    P<sub>cal</sub>(x) = &sigma;( w<sub>val</sub> &middot; ln <span class="frac"><span class="num-part">p&#770;</span><span>1 &minus; p&#770;</span></span> + b<sub>val</sub> ), &nbsp;&nbsp;&nbsp;&nbsp;
    R<sub>hybrid</sub>(x) = clip( &alpha;<sub>val</sub> P<sub>cal</sub>(x) + (1 &minus; &alpha;<sub>val</sub>) S<sub>rule</sub>(x), &nbsp; 0, &nbsp; 1 )
  </div>
  <div class="math">
    ECE = &Sigma;<sub>m=1..10</sub> <span class="frac"><span class="num-part">|B<sub>m</sub>|</span><span>N</span></span> | acc(B<sub>m</sub>) &minus; conf(B<sub>m</sub>) |, &nbsp;&nbsp;&nbsp;&nbsp;
    Brier = <span class="frac"><span class="num-part">1</span><span>N</span></span> &Sigma;<sub>k=1..N</sub> (p<sub>k</sub> &minus; y<sub>k</sub>)<sup>2</sup>, &nbsp;&nbsp;&nbsp;&nbsp;
    f(x) = &phi;<sub>0</sub> + &Sigma;<sub>j=1..M</sub> &phi;<sub>j</sub>(x)
  </div>
</div>

<!-- ==================== PAGE 5: MODULE IMPLEMENTATION & STACK ==================== -->
<div class="page-break"></div>
<h2>3. Module-by-Module Implementation Details</h2>

<div class="grid-2">
  <div class="kpi-card">
    <h3 style="margin-top:0;">3.1 DETECT (<code>services/detect.py</code> &amp; <code>training/train_models.py</code>)</h3>
    <ul>
      <li><strong>Chronological Training &amp; Early Stopping:</strong> XGBoost models train on <code>Sep 1–4</code> with <code>early_stopping_rounds=25</code> on Validation <code>Sep 5</code> (<code>eval_metric="aucpr"</code>).</li>
      <li><strong>Validation-Only Tuning:</strong> 8-config hyperparameter grid, optimal F1 threshold sweep (<code>0.10..0.90</code>), 1D Platt logistic calibrator, and hybrid blend weight (<code>&alpha;=0.65</code>) are fit strictly on Validation.</li>
      <li><strong>Persisted Artifacts:</strong> Saved as JSON under <code>backend/models_store/</code> and loaded directly by the FastAPI server at boot (<code>trained_model_loaded: true</code>).</li>
      <li><strong>Interpretability:</strong> Exact <code>shap.TreeExplainer</code> log-odds attributions + triggered rule tags (<code>R1–R5</code>).</li>
    </ul>
  </div>
  <div class="kpi-card">
    <h3 style="margin-top:0;">3.2 CONNECT (<code>services/connect.py</code>)</h3>
    <ul>
      <li><strong>Temporal MultiDiGraph:</strong> Nodes represent <code>Customer</code>, <code>Account</code>, <code>Beneficiary</code>, <code>Device</code>, and <code>Merchant</code>; edges preserve <code>tx_id</code>, <code>timestamp</code>, USD <code>amount</code>, <code>tx_type</code>, and <code>risk_score</code>.</li>
      <li><strong>Hop Expansion:</strong> Queries by <code>tx_id</code>, <code>account_id</code>, or <code>report_id</code> with 1-hop or capped 2-hop expansion (<code>max_nodes=52</code>).</li>
      <li><strong>Direct vs. Inferred Links:</strong> Transfers &amp; KYC ownership are <code>direct_observed</code> (solid lines); shared device telemetry &amp; alias links are <code>inferred_association</code> (dashed amber) carrying explicit uncertainty caveats.</li>
      <li><strong>Timeline:</strong> Sorted event feed computing exact rapid-onward chain deltas (minutes after prior inflow).</li>
    </ul>
  </div>
  <div class="kpi-card">
    <h3 style="margin-top:0;">3.3 MONITOR (<code>services/monitor.py</code>)</h3>
    <ul>
      <li><strong>Level A (Conventional):</strong> Quantile PSI &amp; 2-sample KS across <code>amount</code>, <code>tx_frequency</code>, <code>new_beneficiary_ratio</code>, <code>rapid_onward_ratio</code>, and <code>alert_rate</code>, plus mature-label-only performance comparison.</li>
      <li><strong>Level B (Graph-Aware Drift Attribution):</strong> Precomputed <code>DriftWindowCache</code> + parameterized <code>DriftAttributionConfig</code> supporting 20+ ablations in seconds.</li>
      <li><strong>Subgroup Decomposition:</strong> Kernighan–Lin bisection + Girvan–Newman modularity partition (Q &ge; 0.14).</li>
      <li><strong>Traceable Reports:</strong> Emits ranked Network Change Reports with account-level evidence bullets, feature attribution %, and non-verdict interpretation.</li>
    </ul>
  </div>
  <div class="kpi-card">
    <h3 style="margin-top:0;">3.4 FEEDBACK (<code>services/feedback.py</code>)</h3>
    <ul>
      <li><strong>5 Case Statuses:</strong> <code>pending</code>, <code>under_investigation</code>, <code>confirmed_suspicious</code>, <code>likely_legitimate</code>, <code>inconclusive</code> persisted with timestamps and evidence links.</li>
      <li><strong>Delayed-Label Evaluation:</strong> Simulates review lags (2–13 days), contrasting <em>Naive</em> (pending treated as negative) vs <em>Maturity-Aware</em> cohort precision against oracle eventual metrics.</li>
      <li><strong>Champion–Challenger Governance:</strong> Compares Rule Baseline, Champion (<code>xgb_tx_only</code>), and Challenger (<code>xgb_full_graph</code>) with explicit human reviewer sign-off (<code>approved_shadow_trial</code>) — never auto-deploying.</li>
    </ul>
  </div>
</div>

<h3>3.5 Persistence Schema, REST API &amp; Interactive Frontend</h3>
<table>
  <thead>
    <tr><th style="width:20%;">Layer</th><th style="width:80%;">Implementation Components</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>Database ORM</strong></td><td>SQLAlchemy 2.0 (<code>models.py</code>) supporting <strong>PostgreSQL 16</strong> (<code>docker-compose.yml</code>) and zero-config local <strong>SQLite</strong>: <code>customers</code>, <code>accounts</code>, <code>beneficiaries</code>, <code>devices</code>, <code>merchants</code>, <code>entity_links</code>, <code>transactions</code>, <code>alert_scores</code>, <code>drift_reports</code>, <code>case_feedback</code>, <code>model_approvals</code>.</td></tr>
    <tr><td><strong>FastAPI REST API</strong></td><td><code>/api/health</code>, <code>/api/overview</code>, <code>/api/detect/transactions</code>, <code>/api/detect/transactions/{tx_id}</code>, <code>/api/connect/subgraph</code>, <code>/api/monitor/compare</code>, <code>/api/monitor/reports/{id}</code>, <code>/api/feedback/cases</code> (GET/POST/PATCH), <code>/api/feedback/evaluation</code>, <code>/api/feedback/models/{id}/approval</code>, <code>/api/experiments/results</code>, <code>/api/experiments/ablations</code>.</td></tr>
    <tr><td><strong>Frontend UI</strong></td><td>React 18 + TypeScript + Vite 5 + Tailwind CSS + direct <strong>Cytoscape.js</strong> &amp; <strong>Plotly.js</strong> wrappers across 5 workspaces (<code>Overview</code>, <code>DETECT</code>, <code>CONNECT</code>, <code>MONITOR</code>, <code>FEEDBACK &amp; Ablations</code>) with live <strong>Scenario A / B</strong> toggle and persistent governance banner.</td></tr>
  </tbody>
</table>

<!-- ==================== PAGE 6: EMPIRICAL RESULTS (EXPERIMENTS 1-4) ==================== -->
<div class="page-break"></div>
<h2>4. Actual Empirical Results on Official IBM AMLSim (<code>HI-Small</code>)</h2>
<p>
  All metrics below were measured directly on the 22,180-transaction chronological slice of official IBM AMLSim (<code>HI-Small</code>, Sep 1–10, 2022) and verified across 11 automated <code>pytest</code> tests.
</p>

<h3>4.1 Experiment 1 — Chronological Detection &amp; Probability Calibration (Test: Sep 6–10, 10,748 txs, 1,563 Positives)</h3>
<table>
  <thead>
    <tr><th>Model</th><th class="num">Val Thr</th><th class="num">PR-AUC</th><th class="num">ROC-AUC</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th><th class="num">P@50</th><th class="num">Brier</th><th class="num">ECE</th><th class="num">FP</th></tr>
  </thead>
  <tbody>
    <tr><td><code>rule_baseline</code></td><td class="num">0.45</td><td class="num">0.2792</td><td class="num">0.6268</td><td class="num">0.3979</td><td class="num">0.1708</td><td class="num">0.2390</td><td class="num">0.5600</td><td class="num">0.1238</td><td class="num">0.0944</td><td class="num">404</td></tr>
    <tr><td><code>xgb_tx_only</code></td><td class="num">0.72</td><td class="num">0.8160</td><td class="num">0.9734</td><td class="num">0.6891</td><td class="num">0.8989</td><td class="num">0.7801</td><td class="num">0.8400</td><td class="num">0.0740</td><td class="num">0.1286</td><td class="num">634</td></tr>
    <tr><td><code>xgb_behavioral</code></td><td class="num">0.84</td><td class="num">0.9083</td><td class="num">0.9873</td><td class="num">0.8063</td><td class="num">0.9322</td><td class="num">0.8647</td><td class="num">0.9800</td><td class="num">0.0460</td><td class="num">0.0633</td><td class="num">350</td></tr>
    <tr class="hl"><td><code>xgb_full_graph</code></td><td class="num">0.90</td><td class="num">0.9270</td><td class="num">0.9891</td><td class="num">0.8208</td><td class="num">0.9200</td><td class="num">0.8676</td><td class="num">1.0000</td><td class="num">0.0474</td><td class="num">0.0692</td><td class="num">314</td></tr>
    <tr class="hl"><td><code>xgb_full_calibrated</code></td><td class="num">0.46</td><td class="num">0.9270</td><td class="num">0.9891</td><td class="num">0.8376</td><td class="num">0.9040</td><td class="num">0.8695</td><td class="num">1.0000</td><td class="num">0.0292</td><td class="num">0.0115</td><td class="num">274</td></tr>
    <tr class="hl"><td><code>aegis_hybrid</code> (&alpha;=0.65)</td><td class="num">0.30</td><td class="num">0.9224</td><td class="num">0.9847</td><td class="num">0.8245</td><td class="num">0.9290</td><td class="num">0.8736</td><td class="num">0.9800</td><td class="num">0.0378</td><td class="num">0.0593</td><td class="num">309</td></tr>
  </tbody>
</table>

<h3>4.2 Experiment 2 — Graph-Aware Drift Attribution (126 Emerging IBM Patterns + Scenario A)</h3>
<table>
  <thead>
    <tr><th>Method</th><th class="num">Group P</th><th class="num">Group R</th><th class="num">Entity F1</th><th class="num">Evidence P</th><th class="num">Scenario A FAR</th><th class="num">Delay (d)</th></tr>
  </thead>
  <tbody>
    <tr><td>Conventional Global Drift (Quantile PSI/KS)</td><td class="num">0.0000</td><td class="num">0.0000</td><td class="num">0.0000</td><td class="num">0.0000</td><td class="num">1.0000</td><td class="num">N/A</td></tr>
    <tr><td>Account-Level Change Only (no graph grouping)</td><td class="num">0.0000</td><td class="num">0.0000</td><td class="num">0.3383</td><td class="num">0.3183</td><td class="num">0.1371</td><td class="num">2.0</td></tr>
    <tr class="hl-red"><td><strong>Graph-Aware Drift Attribution (AegisGraph)</strong></td><td class="num"><strong>0.8750</strong></td><td class="num">0.0476</td><td class="num">0.0736</td><td class="num"><strong>0.6349</strong></td><td class="num"><strong>0.0000</strong></td><td class="num"><strong>1.5</strong></td></tr>
  </tbody>
</table>
<p>
  <strong>Top Discovered Report (<code>RPT-SCENARIO_B-001</code> &rarr; <code>PAT-213</code>, <code>SCATTER-GATHER</code>):</strong> Recovers <strong>9 of 10 accounts (90.0%)</strong>, <strong>26 relevant transactions</strong>, and <strong>3.6&times;</strong> population lift in <strong>1 click</strong> (vs. 20.0% entity coverage, 6.2% timeline completeness, and 5 manual lookups on a single transaction alert in <em>Experiment 3</em>).
</p>

<h3>4.3 Experiment 4 — Delayed Feedback Evaluation (Naive vs. Maturity-Aware)</h3>
<p>
  Oracle eventual metrics for <code>aegis_hybrid</code> (at matrix threshold <code>0.50</code>): <strong>Precision = 0.8863</strong>, <strong>Recall = 0.8375</strong>. Treating pending labels as negative creates severe precision under-reporting at short review lags:
</p>
<table>
  <thead>
    <tr><th class="num">Review Lag</th><th class="num">Matured %</th><th class="num">Pending Txs</th><th class="num">Naive Prec.</th><th class="num">Maturity-Aware Prec.</th><th class="num">Distortion (&Delta;P)</th><th class="num">Recall</th></tr>
  </thead>
  <tbody>
    <tr><td class="num">2 days</td><td class="num">12.1%</td><td class="num">9,445</td><td class="num">0.0000</td><td class="num">0.0000</td><td class="num">-0.8863</td><td class="num">0.0000</td></tr>
    <tr><td class="num">4 days</td><td class="num">37.4%</td><td class="num">6,724</td><td class="num">0.0704</td><td class="num">0.5591</td><td class="num">-0.8158</td><td class="num">0.7591</td></tr>
    <tr class="hl"><td class="num">6 days</td><td class="num">64.8%</td><td class="num">3,779</td><td class="num">0.2789</td><td class="num"><strong>0.7701</strong></td><td class="num">-0.6073</td><td class="num">0.8692</td></tr>
    <tr><td class="num">8 days</td><td class="num">92.6%</td><td class="num">793</td><td class="num">0.4502</td><td class="num">0.7983</td><td class="num">-0.4360</td><td class="num">0.8636</td></tr>
    <tr><td class="num">10 days</td><td class="num">95.7%</td><td class="num">462</td><td class="num">0.6303</td><td class="num">0.8471</td><td class="num">-0.2559</td><td class="num">0.8456</td></tr>
    <tr><td class="num">13 days</td><td class="num">100.0%</td><td class="num">0</td><td class="num">0.8863</td><td class="num">0.8863</td><td class="num">+0.0000</td><td class="num">0.8375</td></tr>
  </tbody>
</table>

<!-- ==================== PAGE 7: COMPREHENSIVE ABLATION STUDIES ==================== -->
<div class="page-break"></div>
<h2>5. Comprehensive Ablation Studies (DETECT + MONITOR)</h2>

<div class="grid-2">
  <div>
    <h3>5.1 Suite A1 — Progressive Feature Addition (3 Seeds)</h3>
    <table>
      <thead>
        <tr><th>Step</th><th>Feature Set</th><th class="num">#</th><th class="num">PR-AUC &plusmn; std</th><th class="num">F1</th></tr>
      </thead>
      <tbody>
        <tr><td><code>A0</code></td><td>Rules Only (R1–R5)</td><td class="num">0</td><td class="num">0.2792 &plusmn; 0.000</td><td class="num">0.2390</td></tr>
        <tr><td><code>A1</code></td><td>XGB: Tx Base</td><td class="num">5</td><td class="num">0.7069 &plusmn; 0.084</td><td class="num">0.6229</td></tr>
        <tr><td><code>A2</code></td><td>+ Velocity (7d)</td><td class="num">8</td><td class="num">0.8838 &plusmn; 0.001</td><td class="num">0.8388</td></tr>
        <tr><td><code>A3</code></td><td>+ Hist Amount</td><td class="num">10</td><td class="num">0.8856 &plusmn; 0.004</td><td class="num">0.8477</td></tr>
        <tr><td><code>A4</code></td><td>+ Counterparty/HHI</td><td class="num">13</td><td class="num">0.9126 &plusmn; 0.006</td><td class="num">0.8545</td></tr>
        <tr><td><code>A5</code></td><td>+ Pass-Through</td><td class="num">15</td><td class="num">0.8954 &plusmn; 0.013</td><td class="num">0.8492</td></tr>
        <tr class="hl"><td><code>A6</code></td><td><strong>+ Graph Topology</strong></td><td class="num">20</td><td class="num"><strong>0.9177 &plusmn; 0.019</strong></td><td class="num"><strong>0.8674</strong></td></tr>
      </tbody>
    </table>
  </div>

  <div>
    <h3>5.2 Suite A2 — Leave-One-Group-Out (LOFO)</h3>
    <table>
      <thead>
        <tr><th>Dropped Group</th><th class="num">PR-AUC</th><th class="num">&Delta;PR-AUC</th><th class="num">&Delta;F1</th><th class="num">&Delta;FP</th></tr>
      </thead>
      <tbody>
        <tr class="hl-red"><td><code>tx_base</code></td><td class="num">0.8734</td><td class="num">-0.0443</td><td class="num">-0.0734</td><td class="num">-119.7</td></tr>
        <tr><td><code>counterparty</code></td><td class="num">0.8902</td><td class="num">-0.0275</td><td class="num">-0.0173</td><td class="num">+78.3</td></tr>
        <tr><td><code>amount_hist</code></td><td class="num">0.8943</td><td class="num">-0.0234</td><td class="num">-0.0218</td><td class="num">+79.7</td></tr>
        <tr class="hl"><td><code>graph_topology</code></td><td class="num">0.8954</td><td class="num"><strong>-0.0223</strong></td><td class="num"><strong>-0.0182</strong></td><td class="num">+51.7</td></tr>
        <tr><td><code>passthrough</code></td><td class="num">0.9170</td><td class="num">-0.0007</td><td class="num">-0.0119</td><td class="num">+58.0</td></tr>
        <tr><td><code>velocity</code></td><td class="num">0.9175</td><td class="num">-0.0002</td><td class="num">-0.0112</td><td class="num">+74.7</td></tr>
      </tbody>
    </table>
  </div>
</div>

<h3>5.3 Suite A3 &amp; A4 — Model Family Comparison &amp; Per-Typology Recall</h3>
<p>
  Across identical <code>FULL_FEATURES</code>, <code>RandomForest</code> reaches slightly higher raw PR-AUC (<code>0.9300</code>) and F1 (<code>0.8815</code>) than uncalibrated XGBoost (<code>0.9270</code>), but exhibits <strong>9&times; worse probability calibration</strong> (<code>ECE=0.1030</code> vs. <code>XGBoost + Platt ECE=0.0115</code>). Across all 8 IBM typologies, <code>xgb_full_graph</code> improves recall dramatically over rules (<code>0.13–0.26</code>) and raw transaction features (<code>0.83–0.89</code>), peaking on <code>SCATTER-GATHER</code> (<strong>0.9585</strong>), <code>GATHER-SCATTER</code> (<strong>0.9504</strong>), and <code>FAN-OUT</code> (<strong>0.9324</strong>).
</p>

<h3>5.4 Suite B1 &amp; B3 — MONITOR Component Ablations &amp; <span class="math-inline">&tau;<sub>D</sub></span> Pareto Frontier</h3>
<table>
  <thead>
    <tr><th>ID</th><th>MONITOR Configuration</th><th class="num">Groups</th><th class="num">Grp P</th><th class="num">Grp R</th><th class="num">Ent F1</th><th class="num">Evid. P</th><th class="num">Scen. A Esc.</th><th class="num">Scen. A FAR</th></tr>
  </thead>
  <tbody>
    <tr><td><code>G0</code></td><td>Global PSI/KS Only</td><td class="num">0</td><td class="num">0.000</td><td class="num">0.000</td><td class="num">0.000</td><td class="num">0.000</td><td class="num">1</td><td class="num">1.000</td></tr>
    <tr><td><code>G1</code></td><td>Account-Level Only (no grouping)</td><td class="num">0</td><td class="num">0.000</td><td class="num">0.000</td><td class="num">0.338</td><td class="num">0.318</td><td class="num">886</td><td class="num">0.137</td></tr>
    <tr><td><code>G3</code></td><td>Full &minus; Originator Recovery</td><td class="num">10</td><td class="num">0.800</td><td class="num">0.056</td><td class="num">0.068</td><td class="num">0.471</td><td class="num">0</td><td class="num">0.000</td></tr>
    <tr class="hl-red"><td><code>G5</code></td><td>Full &minus; Variance Floors</td><td class="num">25</td><td class="num">0.560</td><td class="num">0.119</td><td class="num">0.184</td><td class="num">0.304</td><td class="num">5</td><td class="num"><strong>0.833</strong></td></tr>
    <tr class="hl"><td><code>G7</code></td><td>Full &minus; Typology Filter</td><td class="num">60</td><td class="num">0.617</td><td class="num"><strong>0.302</strong></td><td class="num"><strong>0.347</strong></td><td class="num">0.468</td><td class="num">1</td><td class="num">0.500</td></tr>
    <tr class="hl"><td><code>G8</code></td><td><strong>Full AegisGraph (Default, &tau;<sub>D</sub>=1.35)</strong></td><td class="num">8</td><td class="num"><strong>0.875</strong></td><td class="num">0.048</td><td class="num">0.074</td><td class="num"><strong>0.635</strong></td><td class="num"><strong>0</strong></td><td class="num"><strong>0.000</strong></td></tr>
  </tbody>
</table>
<ul>
  <li><strong>Variance Floors (<code>G5</code>):</strong> Removing population dispersion floors causes Scenario A FAR to spike from <strong>0.000 &rarr; 0.833</strong> due to near-zero-variance division blowups.</li>
  <li><strong>Typology Filter (<code>G7</code>):</strong> Acts as the primary precision–recall lever — relaxing it recovers <strong>30.2%</strong> of all 126 IBM patterns (<code>Entity F1 = 0.347</code>) at the cost of raising Scenario A FAR to <code>0.500</code>.</li>
  <li><strong>Feature Drop (Suite B2):</strong> Dropping <code>new_beneficiary_ratio</code> cuts flagged groups from <strong>8 &rarr; 2</strong> and Evidence Precision from <strong>0.635 &rarr; 0.456</strong>, confirming it as the strongest attribution signal.</li>
  <li><strong><span class="math-inline">&tau;<sub>D</sub></span> Sweep (Suite B3):</strong> Performance forms a stable high-precision plateau across <span class="math-inline">&tau;<sub>D</sub> &isin; [0.75, 1.55]</span> (<code>Group P = 0.875–0.889</code>, <code>FAR = 0.000</code>), before degrading at <span class="math-inline">&tau;<sub>D</sub> = 1.80</span> (<code>Group P = 0.500</code>).</li>
</ul>

<h2>6. Reproducibility, Limitations &amp; Repository</h2>
<ul>
  <li><strong>Repository:</strong> <code>https://github.com/Loki3306/aegisgraph</code> (11/11 <code>pytest</code> checks passing; production React/TypeScript build passing).</li>
  <li><strong>Reproduce Training &amp; Ablations:</strong> Run <code>python -m app.training.train_models</code>, <code>python -m experiments.run_ablations</code>, and <code>python -m experiments.run_all_experiments</code> inside <code>backend/</code>.</li>
  <li><strong>Known Limitations:</strong> Evaluated on a 22,180-tx slice of synthetic IBM AMLSim <code>HI-Small</code> (11.515% positive rate vs. &lt;0.2% in production banking); precision-oriented <code>D<sub>i</sub></code> thresholds miss small 1-tx/account rings; full-scale deployment requires distributed graph storage and external institutional validation.</li>
</ul>

</body>
</html>
"""


def main() -> None:
    HTML_PATH.write_text(HTML_CONTENT, encoding="utf-8")
    cmd = [
        CHROME_EXE,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH.as_posix()}",
        HTML_PATH.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Chrome PDF export failed ({res.returncode}): {res.stderr}")
    HTML_PATH.unlink(missing_ok=True)
    print(f"Generated PDF: {PDF_PATH} ({PDF_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
