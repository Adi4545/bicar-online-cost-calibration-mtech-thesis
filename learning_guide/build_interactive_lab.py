#!/usr/bin/env python3
"""Generate standalone offline `learning_guide/BiCaR_Interactive_Lab.html` grounded in real observed results,
and verify JS syntax + numerical simulation invariants via Node.js (`node --check` + live sim test).
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "results" / "metrics"
OUT_HTML = ROOT / "learning_guide" / "BiCaR_Interactive_Lab.html"


def load_real_data() -> dict:
    abl = json.loads((METRICS_DIR / "ablations_robustness.json").read_text())
    eff = json.loads((METRICS_DIR / "efficiency_benchmark.json").read_text())
    main_sum = json.loads((METRICS_DIR / "main_summary.json").read_text()) if (METRICS_DIR / "main_summary.json").exists() else {}
    stat_res = json.loads((METRICS_DIR / "statistical_tests.json").read_text()) if (METRICS_DIR / "statistical_tests.json").exists() else {}
    return {
        "domains": abl["suite_c_domain_diagnostics"]["domains"],
        "corr": abl["suite_c_domain_diagnostics"]["corr_mae_red_vs_delta_q"],
        "ablations": abl["suite_a_ablations"],
        "eta_sweep": abl["suite_b2_eta_bangbang"],
        "efficiency": eff,
        "main_summary": main_sum,
        "stats": stat_res.get("primary_family", {}),
    }


FLASHCARDS = [
    ("Core Problem", "Easy", "In one sentence, what is the central question of this thesis?",
     "Online budget-paced LLM routers rarely see ground-truth correctness labels live, yet ALWAYS receive exact API invoices; we characterize when scalar pacing fails under heterogeneous cost shifts (Theorem 1) and prove which lightweight calibrator wins each regime (EWMA-PM for tariff drift vs BiCaR-Shared + Ridge for shared prompt shifts)."),
    ("Observation 1", "Medium", "When does a simple scalar pacer (PD-Base) ALREADY achieve near-optimal KKT routing without calibration?",
     "When cost shifts UNIFORMLY across all queries and models (rho_m(x) = kappa constant), such as RouterBench 0-shot -> 5-shot (4.87x-4.94x across all 11 LLMs, only 1.43% dispersion). Scaling lambda -> kappa * lambda* preserves exact argmax invariance (Observation 1)."),
    ("Theorem 1 (Flagship)", "Medium", "Why is it mathematically IMPOSSIBLE for a single scalar lambda_t to solve heterogeneous cost shifts?",
     "KKT optimality requires penalizing model m on query x by lambda* * rho_m(x) * c_hat_m(x). When rho_m(x) varies across interleaved domains or models (5x API price hike on one model), no single scalar lambda or i.i.d.-stream trajectory (L << 1/eta) can match two distinct effective multipliers."),
    ("Proposition 2", "Medium", "What is the 'Symmetric Cross-Slice Starvation Externality'?",
     "When OOD queries underpredict cost (rho_OOD > 1, MBPP), the global pacer inflates lambda_mix > lambda_ID*, starving in-distribution queries. Symmetrically, when OOD overpredicts (rho_OOD < 1, Chinese-Eval, RAGBench), lambda_mix < lambda_ID* starves OOD queries."),
    ("Proposition 3", "Medium", "Why does a large dual step size (eta = 0.25) cause accuracy to collapse on SPROUT?",
     "SPROUT has a 119x mean cost span (o3-mini p99 is $0.031 vs Llama-3.2-3B $0.000064). Large eta triggers bang-bang oscillation between cheap and expensive regimes. Because Q*(b) is concave, Jensen's inequality gives loss >= (mu_Q/2) Var(B_t), enforcing conservative eta <= 0.02."),
    ("Prop 4 & Cor 4.1", "Hard", "Why use Discounted-Gram Ridge (Russac 2019; Salgado 1988; Lai & Bernstein 2024) over forgetting-factor RLS?",
     "In unregularized RLS (P_t = (P_{t-1} - ...) / gamma), unexcited directions grow as gamma^-t (5,791x in 1k steps; 42,700 on MBPP) and lose float64 SPD at T=5,000-6,000 (-2.45 to -13.78 pp)! Keeping undecayed mu*I guarantees lambda_min >= mu forever."),
    ("Regime Specialization", "Hard", "Why does simple EWMA-PM beat coupled BiCaR-Hier-Clip on tariff shocks (8/9 models, p=0.0117)?",
     "EWMA-PM (gamma=0.95, mu=2.0) adapts 3.07x-3.40x faster than BiCaR-Hier (gamma_m=0.985, mu_m=15.0) and avoids alternating Gauss-Seidel shared-intercept leakage w_sh* = (75/173) p_1 Delta (~0.4335 p_1 Delta) that contaminates unshocked arms!"),
    ("Predictor Capacity", "Hard", "When should you deploy BiCaR-Shared + Ridge vs HistGBR?",
     "When latency matters and residuals are shared across models (RouterBench Ridge 79.4% %Q), BiCaR-Shared + Ridge wins 8/8 blind FusionBench Ridge pooled (p_Holm=0.0469) & +1.86 pp MBPP Pareto at 1.73 ms/q E2E (11.5x faster than HistGBR 19.79 ms/q). On FusionBench HistGBR, quality gains collapse to null (p_Holm=1.0000)."),
    ("Honest Negative", "Hard", "Why did OSPR (OOD quality shrinkage) and global Hull pruning fail (-5.3 to -13.6 pp)?",
     "OSPR erased surviving cross-domain rank ordering even when OOD R^2 < 0 (-5.28 pp MBPP, -12.09 pp Chinese-Eval). Global Hull pruning deleted domain specialists (-7.59 pp MBPP, -13.55 pp Chinese-Eval). Greedy label feedback without exploration also trailed PD-Base."),
    ("Boundary (H5)", "Hard", "Why do prompt calibrators stall on GPQA, MATH, and contextual AutoBench-2026-10?",
     "Cost variance in reasoning pools is driven by unobservable latent CoT tokens (GPQA MAE drops -1.4%, o3-mini drives 70% of oracle gap). Worse, in contextual AutoBench-2026-10, 19/20 frontier models have negative within-model corr(C,Q) (mean r = -0.2085)."),
    ("Proposition 5", "Hard", "Why are strict deterministic ex-ante hard budget caps impossible under heavy tails?",
     "Realized cost c_t is revealed post-call. On AutoBench, a single $0.523 Gpt-5.6-sol reasoning trace consumed 79.4% of a 400-query budget, pushing spend to 1.686x (even oracle TrueC-PD reached 1.023x). True caps require provider max_tokens limits."),
    ("Price-Cut Blindness", "Medium", "Why did all passive calibrators lose on S2A token_multi_provider_revision (-0.16 to -0.71 pp)?",
     "Zero-exploration receipt routers only update from chosen calls. When expensive frontier arms receive silent price cuts while unselected, passive routers miss the discount whereas oracle TrueC-PD gains +0.995 pp."),
    ("Anti-Leakage & Parity", "Medium", "How do you guarantee ZERO data leakage and clean-room bit-identity?",
     "1) SHA-256 prompt_hash dedup (removing 276 SPROUT duplicates / 114 split leaks). 2) 0/6,286 blind FusionBench overlap. 3) Train-only featurizer & predictors, val-only lambda0, post-decision c_t-only updates. 4) Clean-room 0.000e+00 parity across 6,945 prospective rows."),
    ("Baselines & Audits", "Medium", "How were the FusionBench deepseek-r1 (0.302x) and AutoBench lam0 anomalies resolved?",
     "deepseek-r1's cost matches official $0.55/$2.19 rates to 8.67e-19 USD (stale $3/$7 metadata); train-only OLS sensitivity widens EWMA-PM's lead (-0.034 -> -0.042 pp). AutoBench 50/15/35 clean split confirmed identical null deltas & 1.39x-1.66x tails."),
    ("Ablations", "Hard", "In Suite A, why didn't Unbounded-RLS crash at T=1,500, and when DID it crash?",
     "At T=1,500, [-2.2, 2.5] clipping masked 42,700 MBPP eigenvalues. Extending to full-rank T=5,000-6,000 real RouterBench (min_sv=8.56) broke float64 SPD (lam_min = -4.58e5) and dropped UnbRLS -2.45 to -5.84 pp OOD (-13.78 pp unclipped)."),
    ("Cluster Stats", "Medium", "Why were stream-level p-values retracted in favor of Table 11 Holm tests?",
     "Repeated seeds/budgets within one domain share ICC1=0.146-0.239 (DEFF=5.0-15.6). Aggregating to independent clusters (n=10/8 domains, n=5/4/9 models) with active Holm-Bonferroni correction prevents pseudoreplication."),
]


def build_html(data: dict) -> str:
    data_json = json.dumps(data)
    cards_json = json.dumps(FLASHCARDS)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Online Cost Calibration (BiCaR) Interactive Research Lab — M.Tech AI Study &amp; Viva Engine</title>
<style>
  :root {{
    --bg: #0f172a; --panel: #1e293b; --card: #263348; --text: #f1f5f9;
    --muted: #94a3b8; --accent: #38bdf8; --good: #34d399; --warn: #fbbf24; --bad: #f87171;
    --border: #334155;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
  header {{ background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%); padding: 20px 28px; border-bottom: 1px solid var(--border); }}
  header h1 {{ margin: 0 0 6px; font-size: 1.45rem; color: #fff; }}
  header p {{ margin: 0; color: var(--muted); font-size: 0.92rem; }}
  .badge {{ display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 0.75rem; font-weight: 600; margin-right: 6px; }}
  .b-blue {{ background: rgba(56,189,248,0.18); color: var(--accent); }}
  .b-green {{ background: rgba(52,211,153,0.18); color: var(--good); }}
  .b-warn {{ background: rgba(251,191,36,0.18); color: var(--warn); }}
  .b-bad {{ background: rgba(248,113,113,0.18); color: var(--bad); }}
  nav {{ display: flex; gap: 8px; padding: 12px 28px; background: var(--panel); border-bottom: 1px solid var(--border); flex-wrap: wrap; }}
  nav button {{ background: transparent; color: var(--muted); border: 1px solid var(--border); padding: 8px 16px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 0.88rem; transition: 0.15s; }}
  nav button.active, nav button:hover {{ background: var(--accent); color: #0f172a; border-color: var(--accent); }}
  main {{ max-width: 1260px; margin: 0 auto; padding: 22px 24px 48px; }}
  .tab {{ display: none; }}
  .tab.active {{ display: block; }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 18px; }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 16px; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; margin-bottom: 16px; }}
  .card h3 {{ margin: 0 0 10px; font-size: 1.02rem; color: var(--accent); }}
  .kpi {{ background: var(--card); border-radius: 10px; padding: 12px 14px; border-left: 4px solid var(--accent); }}
  .kpi .lbl {{ font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .val {{ font-size: 1.35rem; font-weight: 700; margin-top: 3px; }}
  .controls {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; background: var(--card); padding: 14px; border-radius: 10px; margin-bottom: 16px; }}
  label {{ display: block; font-size: 0.83rem; color: var(--muted); margin-bottom: 4px; }}
  input[type=range], select {{ width: 100%; accent-color: var(--accent); background: var(--panel); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 5px; }}
  canvas {{ width: 100%; height: 240px; background: #0b1220; border-radius: 8px; border: 1px solid var(--border); display: block; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ color: var(--accent); background: var(--card); position: sticky; top: 0; }}
  tr:hover {{ background: rgba(56,189,248,0.06); }}
  .pos {{ color: var(--good); font-weight: 600; }}
  .neg {{ color: var(--bad); font-weight: 600; }}
  .flashcard {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 22px; min-height: 210px; }}
  .btn {{ background: var(--accent); color: #0f172a; border: none; padding: 8px 16px; border-radius: 8px; font-weight: 700; cursor: pointer; margin-right: 8px; }}
  .btn-sec {{ background: var(--card); color: var(--text); border: 1px solid var(--border); }}
  .formula {{ font-family: "SFMono-Regular", Menlo, Consolas, monospace; background: #0b1220; padding: 10px 14px; border-radius: 8px; border-left: 3px solid var(--accent); font-size: 0.86rem; overflow-x: auto; }}
</style>
</head>
<body>
<header>
  <h1>Online Cost Calibration Interactive Lab — Multi-LLM Budget Routing</h1>
  <p>
    <span class="badge b-blue">M.Tech CS/AI Thesis Companion</span>
    <span class="badge b-green">100% Offline &amp; Reproducible</span>
    <span class="badge b-warn">Verified Thesis Metrics Embedded</span>
    Two-Regime &amp; Predictor-Capacity Study: Price Drift, Domain Shift &amp; KKT Geometry
  </p>
</header>

<nav>
  <button class="active" onclick="showTab('sim', this)">1. Live Routing &amp; Price-Shock Simulator</button>
  <button onclick="showTab('data', this)">2. Real 10-Domain &amp; Mechanism Explorer</button>
  <button onclick="showTab('theory', this)">3. Prop. 4 &amp; Cor. 4.1: Discounted-Gram vs RLS</button>
  <button onclick="showTab('viva', this)">4. M.Tech Viva Flashcard Drill (16 High-Yield Qs)</button>
</nav>

<main>
<!-- TAB 1: LIVE SIMULATOR -->
<section id="tab-sim" class="tab active">
  <div class="card">
    <h3>Interactive Online Multi-LLM Routing Sandbox (BiCaR vs PD-Base vs Static-&lambda;)</h3>
    <p style="margin:0 0 12px; color:var(--muted); font-size:0.88rem;">
      <b>[Illustrative Interactive Simulator]</b> Adjust the shift type, multiplier &rho;, dual step size &eta;, and Ridge anchor &mu; below to explore Observation 1, Flagship Theorem 1, Propositions 2–4, and Corollary 4.1 live. Notice how <b>Uniform Shift</b> is handled by PD-Base (Observation 1), while <b>Single-Model Price Shock</b> and <b>Heterogeneous Domain Shift</b> break PD-Base and motivate specialized online billing calibration!
    </p>
    <div class="controls">
      <div>
        <label>Shift Regime</label>
        <select id="simRegime" onchange="runSim()">
          <option value="price_shock">Unannounced Single-Model Price Hike (t &ge; 150)</option>
          <option value="het_domain">Heterogeneous OOD Domain Shift (40% OOD)</option>
          <option value="uniform">Uniform Shift Across All Models (Observation 1)</option>
        </select>
      </div>
      <div>
        <label>Cost Shift Multiplier &rho;: <b id="lblRho">5.0x</b></label>
        <input id="simRho" type="range" min="1.0" max="8.0" step="0.5" value="5.0" oninput="runSim()">
      </div>
      <div>
        <label>Dual Step Size &eta; (Proposition 3): <b id="lblEta">0.020</b></label>
        <input id="simEta" type="range" min="0.005" max="0.25" step="0.005" value="0.02" oninput="runSim()">
      </div>
      <div>
        <label>Ridge Anchor &mu; (Proposition 4): <b id="lblMu">15</b></label>
        <input id="simMu" type="range" min="2" max="50" step="1" value="15" oninput="runSim()">
      </div>
    </div>
    <div class="grid-4" id="simKpis"></div>
    <div class="grid-2">
      <div>
        <h4 style="margin:4px 0 6px; font-size:0.9rem; color:var(--muted);">Rolling Accuracy (window=40): Blue=BiCaR, Orange=PD-Base, Gray=Static, Green=TrueC</h4>
        <canvas id="cvAcc" width="560" height="240"></canvas>
      </div>
      <div>
        <h4 style="margin:4px 0 6px; font-size:0.9rem; color:var(--muted);">Dual Shadow Price &lambda;<sub>t</sub> (Orange=PD-Base spikes/starves ID; Blue=BiCaR stabilized)</h4>
        <canvas id="cvLam" width="560" height="240"></canvas>
      </div>
    </div>
  </div>
</section>

<!-- TAB 2: REAL BENCHMARK EXPLORER -->
<section id="tab-data" class="tab">
  <div class="card">
    <h3>[OBSERVED] 10-Domain Mechanism Proof: Log-Cost MAE Reduction vs Accuracy Gain</h3>
    <div class="grid-4" id="realKpis"></div>
    <div style="overflow-x:auto;">
      <table id="tblDomains">
        <thead>
          <tr>
            <th>Benchmark : Domain</th>
            <th>OOD &rho; Range</th>
            <th>Raw logC MAE</th>
            <th>BiCaR logC MAE</th>
            <th>MAE Drop %</th>
            <th>PD-Base Q</th>
            <th>BiCaR-Hier Q</th>
            <th>&Delta;Q (pp)</th>
            <th>&Delta;ID-Q (pp)</th>
            <th>TrueC Gap (pp)</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>
  <div class="grid-2">
    <div class="card">
      <h3>[OBSERVED] Suite A Ablations &amp; Honest Negative Baselines</h3>
      <div style="overflow-x:auto;">
        <table id="tblAbl">
          <thead>
            <tr><th>Scenario</th><th>PD</th><th>Shared</th><th>Hier</th><th>UnbRLS</th><th>OSPR (Neg)</th><th>Hull (Neg)</th><th>TrueC</th></tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
    <div class="card">
      <h3>[OBSERVED] Apple M1 CPU Efficiency (14 LLMs, Peak RSS)</h3>
      <div style="overflow-x:auto;">
        <table id="tblEff">
          <thead><tr><th>Method</th><th>ms / query</th><th>Queries / sec</th></tr></thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </div>
</section>

<!-- TAB 3: PROPOSITION 4 & COROLLARY 4.1 SANDBOX -->
<section id="tab-theory" class="tab">
  <div class="card">
    <h3>Proposition 4 &amp; Corollary 4.1 Visual Proof: Unbounded RLS Explodes (&gamma;<sup>-t</sup>) vs Discounted-Gram Stability</h3>
    <div class="formula">
      Bounded-Gram: A<sub>t</sub> = &gamma; A<sub>t-1</sub> + &psi;<sub>t</sub>&psi;<sub>t</sub><sup>T</sup>,&nbsp;
      w<sub>t</sub> = (A<sub>t</sub> + &mu; I)<sup>-1</sup> b<sub>t</sub>
      &nbsp;&rArr;&nbsp; &lambda;<sub>min</sub>(A<sub>t</sub> + &mu; I) &ge; &mu; &nbsp;and&nbsp; ||w<sub>t</sub>||<sub>2</sub> &le; (B<sub>y</sub> R) / (&mu; (1 - &gamma;))<br>
      Unbounded RLS along unexcited v &perp; span(&psi;<sub>1..t</sub>): v<sup>T</sup> P<sub>t</sub> v = &gamma;<sup>-t</sup> v<sup>T</sup> P<sub>0</sub> v &rarr; &infin; exponentially!
    </div>
    <div class="controls" style="margin-top:14px;">
      <div>
        <label>Forgetting Factor &gamma;: <b id="lblGam">0.990</b></label>
        <input id="thGam" type="range" min="0.970" max="0.998" step="0.002" value="0.990" oninput="drawThm3()">
      </div>
      <div>
        <label>Ridge Anchor &mu;: <b id="lblThMu">15</b></label>
        <input id="thMu" type="range" min="1" max="50" step="1" value="15" oninput="drawThm3()">
      </div>
      <div>
        <label>Stream Horizon T: <b id="lblThT">1000</b></label>
        <input id="thT" type="range" min="200" max="1500" step="100" value="1000" oninput="drawThm3()">
      </div>
    </div>
    <div class="grid-4" id="thm3Kpis"></div>
    <canvas id="cvThm3" width="1100" height="250"></canvas>
  </div>
</section>

<!-- TAB 4: VIVA FLASHCARDS -->
<section id="tab-viva" class="tab">
  <div class="card">
    <h3>M.Tech Viva Defence Flashcard Drill</h3>
    <p style="color:var(--muted); margin:0 0 12px; font-size:0.88rem;">Practice answering aloud in under 45 seconds before clicking <b>Reveal Answer</b>.</p>
    <div style="margin-bottom:12px;">
      <span class="badge b-blue" id="fcCounter">Card 1 / 16</span>
      <span class="badge b-warn" id="fcTopic"></span>
      <span class="badge b-green" id="fcDiff"></span>
      <span style="float:right; color:var(--good); font-weight:600;" id="fcScore">Mastered: 0 / 16</span>
    </div>
    <div class="flashcard">
      <div style="font-size:1.12rem; font-weight:700; margin-bottom:14px;" id="fcQ"></div>
      <div id="fcA" style="display:none; padding-top:12px; border-top:1px solid var(--border); color:#cbd5e1;"></div>
    </div>
    <div style="margin-top:14px;">
      <button class="btn" onclick="toggleAnswer()">Reveal / Hide Answer</button>
      <button class="btn" style="background:var(--good);" onclick="markMastered()">Mark Mastered &amp; Next</button>
      <button class="btn btn-sec" onclick="stepCard(-1)">&larr; Prev</button>
      <button class="btn btn-sec" onclick="stepCard(1)">Next &rarr;</button>
    </div>
  </div>
</section>
</main>

<script>
const REAL_DATA = {data_json};
const FLASHCARDS = {cards_json};

function showTab(id, btn) {{
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('nav button').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  if (btn) btn.classList.add('active');
  if (id === 'theory') drawThm3();
}}

// Deterministic PRNG (Mulberry32) for 100% reproducible interactive simulation
function mulberry32(seed) {{
  return function() {{
    let t = seed += 0x6D2B79F5;
    t = Math.imul(t ^ t >>> 15, t | 1);
    t ^= t + Math.imul(t ^ t >>> 7, t | 61);
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  }};
}}

function simulateRouting(regime, rho, eta, mu) {{
  const rng = mulberry32(42);
  const T = 600, M = 3;
  const b = (regime === 'uniform') ? 0.0028 * rho : 0.0028;
  const cFallback = 0.0005;
  const baseC = [0.0005, 0.0020, 0.0034];
  const baseQ = [0.50, 0.80, 0.82];

  const Q = [], Ch = [], Ct = [], isOod = [];
  for (let t = 0; t < T; t++) {{
    const u = rng();
    const ood = (regime === 'price_shock') ? (t >= 150) : (regime === 'het_domain' ? (rng() < 0.40) : true);
    isOod.push(ood);
    const qRow = [
      Math.min(1, Math.max(0, baseQ[0] + 0.08 * (1 - u))),
      Math.min(1, Math.max(0, baseQ[1] + 0.06 * (u - 0.5))),
      Math.min(1, Math.max(0, baseQ[2] + 0.07 * u))
    ];
    const chRow = baseC.map(c => c * (0.94 + 0.12 * rng()));
    const ctRow = chRow.slice();
    if (regime === 'price_shock' && ood) {{
      ctRow[1] *= rho;
    }} else if (regime === 'het_domain' && ood) {{
      ctRow[0] *= 1.0; ctRow[1] *= Math.max(1.0, rho * 0.5); ctRow[2] *= rho;
    }} else if (regime === 'uniform') {{
      for (let m = 0; m < M; m++) ctRow[m] *= rho;
    }}
    Q.push(qRow); Ch.push(chRow); Ct.push(ctRow);
  }}

  function runOne(mode) {{
    let lam = 65.0;
    const lamMax = 100.0 / b;
    let cumC = 0.0;
    const totB = T * b;
    const gamma = 0.985;
    let Ash = 0.0, bsh = 0.0, wsh = 0.0;
    const Am = [0, 0, 0], bm = [0, 0, 0], wm = [0, 0, 0];
    // Context indicator for het_domain (2-dim shared: intercept + domain cue)
    let A2 = [[0,0],[0,0]], b2 = [0,0], w2 = [0,0];
    const qArr = [], lamArr = [];
    let fb = 0, idSum = 0, idCnt = 0;

    for (let t = 0; t < T; t++) {{
      lamArr.push(lam);
      const remSteps = T - t, remB = totB - cumC;
      const cue = (regime === 'het_domain') ? (isOod[t] ? 1.0 : 0.0) : 0.0;
      let m_t = 0;
      if (remB <= (remSteps - 1) * cFallback + 0.5 * cFallback) {{
        m_t = 0; fb++;
      }} else {{
        let bestS = -1e18;
        for (let m = 0; m < M; m++) {{
          let cEff = Ch[t][m];
          if (mode === 'truec') cEff = Ct[t][m];
          else if (mode === 'bicar') {{
            const corr = Math.max(-2.2, Math.min(2.5, (w2[0] + w2[1] * cue) + wm[m]));
            cEff = Ch[t][m] * Math.exp(corr);
          }}
          const sc = Q[t][m] - lam * cEff;
          if (sc > bestS) {{ bestS = sc; m_t = m; }}
        }}
      }}
      const ct = Ct[t][m_t], qt = Q[t][m_t];
      cumC += ct; qArr.push(qt);
      if (!isOod[t]) {{ idSum += qt; idCnt++; }}
      if (mode === 'bicar') {{
        const y = Math.max(-3.0, Math.min(3.0, Math.log(ct / Ch[t][m_t])));
        // Shared 2x2 Bounded-Gram Ridge
        const tsh = y - wm[m_t];
        const p0 = 1.0, p1 = cue;
        A2[0][0] = 0.992 * A2[0][0] + p0 * p0;
        A2[0][1] = 0.992 * A2[0][1] + p0 * p1;
        A2[1][0] = A2[0][1];
        A2[1][1] = 0.992 * A2[1][1] + p1 * p1;
        b2[0] = 0.992 * b2[0] + tsh * p0;
        b2[1] = 0.992 * b2[1] + tsh * p1;
        const d00 = A2[0][0] + mu * 2.0, d01 = A2[0][1], d11 = A2[1][1] + mu * 2.0;
        const inv = 1.0 / (d00 * d11 - d01 * d01);
        w2[0] = (d11 * b2[0] - d01 * b2[1]) * inv;
        w2[1] = (-d01 * b2[0] + d00 * b2[1]) * inv;
        // Per-model 1x1 Bounded-Gram Ridge
        const remY = y - (w2[0] + w2[1] * cue);
        Am[m_t] = gamma * Am[m_t] + 1.0;
        bm[m_t] = gamma * bm[m_t] + remY;
        wm[m_t] = bm[m_t] / (Am[m_t] + mu);
      }}
      if (mode !== 'static') {{
        lam = Math.max(0.0, Math.min(lamMax, lam + (eta / b) * ((ct - b) / b)));
      }}
    }}
    const meanQ = qArr.reduce((a, x) => a + x, 0) / T;
    return {{ meanQ, idQ: idCnt > 0 ? idSum / idCnt : meanQ, br: (cumC / T) / b, fb: fb / T, qArr, lamArr }};
  }}
  return {{
    st: runOne('static'),
    pd: runOne('pd'),
    bc: runOne('bicar'),
    tc: runOne('truec'),
  }};
}}

function rolling(arr, w) {{
  const out = []; let s = 0;
  for (let i = 0; i < arr.length; i++) {{
    s += arr[i]; if (i >= w) s -= arr[i - w];
    out.push(s / Math.min(i + 1, w));
  }}
  return out;
}}

function drawLines(canvasId, series, yMin, yMax) {{
  const cv = document.getElementById(canvasId);
  if (!cv) return;
  const ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height, pad = 34;
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = '#1e293b'; ctx.lineWidth = 1;
  for (let k = 0; k <= 4; k++) {{
    const y = pad + (H - 2 * pad) * k / 4;
    ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(W - 12, y); ctx.stroke();
    const v = yMax - (yMax - yMin) * k / 4;
    ctx.fillStyle = '#94a3b8'; ctx.font = '11px sans-serif';
    ctx.fillText(v.toFixed(2), 3, y + 4);
  }}
  for (const s of series) {{
    ctx.strokeStyle = s.color; ctx.lineWidth = s.lw || 2;
    ctx.beginPath();
    const n = s.data.length;
    for (let i = 0; i < n; i++) {{
      const x = pad + (W - pad - 12) * i / (n - 1);
      const yNorm = (s.data[i] - yMin) / Math.max(yMax - yMin, 1e-9);
      const y = (H - pad) - Math.max(0, Math.min(1, yNorm)) * (H - 2 * pad);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }}
    ctx.stroke();
  }}
}}

function runSim() {{
  const regime = document.getElementById('simRegime').value;
  const rho = parseFloat(document.getElementById('simRho').value);
  const eta = parseFloat(document.getElementById('simEta').value);
  const mu = parseFloat(document.getElementById('simMu').value);
  document.getElementById('lblRho').textContent = rho.toFixed(1) + 'x';
  document.getElementById('lblEta').textContent = eta.toFixed(3);
  document.getElementById('lblMu').textContent = mu.toFixed(0);

  const r = simulateRouting(regime, rho, eta, mu);
  const diff = (r.bc.meanQ - r.pd.meanQ) * 100;
  document.getElementById('simKpis').innerHTML = `
    <div class="kpi" style="border-color:#94a3b8"><div class="lbl">Static-&lambda; Quality</div><div class="val">${{(r.st.meanQ*100).toFixed(2)}}% <span style="font-size:0.75rem;color:var(--muted)">(FB ${{(r.st.fb*100).toFixed(0)}}%)</span></div></div>
    <div class="kpi" style="border-color:#fbbf24"><div class="lbl">PD-Base Quality</div><div class="val">${{(r.pd.meanQ*100).toFixed(2)}}%</div></div>
    <div class="kpi" style="border-color:#38bdf8"><div class="lbl">BiCaR-Hier Quality</div><div class="val">${{(r.bc.meanQ*100).toFixed(2)}}% <span class="${{diff>=0?'pos':'neg'}}" style="font-size:0.85rem">(${{diff>=0?'+':''}}${{diff.toFixed(2)}} pp)</span></div></div>
    <div class="kpi" style="border-color:#34d399"><div class="lbl">TrueC Oracle UB</div><div class="val">${{(r.tc.meanQ*100).toFixed(2)}}%</div></div>
  `;
  drawLines('cvAcc', [
    {{ data: rolling(r.st.qArr, 40), color: '#94a3b8', lw: 1.5 }},
    {{ data: rolling(r.pd.qArr, 40), color: '#fbbf24', lw: 2.0 }},
    {{ data: rolling(r.bc.qArr, 40), color: '#38bdf8', lw: 2.4 }},
    {{ data: rolling(r.tc.qArr, 40), color: '#34d399', lw: 1.4 }},
  ], 0.45, 0.88);
  const maxL = Math.max(100, ...r.pd.lamArr, ...r.bc.lamArr);
  drawLines('cvLam', [
    {{ data: r.pd.lamArr, color: '#fbbf24', lw: 2.0 }},
    {{ data: r.bc.lamArr, color: '#38bdf8', lw: 2.2 }},
  ], 0, Math.min(maxL, 1200));
}}

function populateRealData() {{
  const c = REAL_DATA.corr;
  const eff = REAL_DATA.efficiency;
  document.getElementById('realKpis').innerHTML = `
    <div class="kpi"><div class="lbl">Mechanism Correlation (10 Domains)</div><div class="val">Spearman &rho; = ${{c.spearman_rho.toFixed(3)}}</div></div>
    <div class="kpi" style="border-color:#34d399"><div class="lbl">Pearson r (MAE Drop vs &Delta;Q)</div><div class="val">r = ${{c.pearson_r.toFixed(3)}} (p=${{c.pearson_p.toFixed(4)}})</div></div>
    <div class="kpi" style="border-color:#fbbf24"><div class="lbl">BiCaR-Hier CPU Latency (M1)</div><div class="val">${{eff.methods['BiCaR-Hier (PD)'].ms_per_query.toFixed(3)}} ms/q</div></div>
    <div class="kpi" style="border-color:#38bdf8"><div class="lbl">Peak RSS Memory</div><div class="val">${{eff.peak_rss_mb.toFixed(0)}} MB</div></div>
  `;
  const tb = document.querySelector('#tblDomains tbody');
  tb.innerHTML = REAL_DATA.domains.map(d => `
    <tr>
      <td>${{d.dataset.startsWith('Router') ? 'RB' : 'SP'}}: <b>${{d.domain}}</b></td>
      <td>${{d.rho_ood_min.toFixed(2)}}x &ndash; ${{d.rho_ood_max.toFixed(2)}}x</td>
      <td>${{d.log_mae_raw.toFixed(2)}}</td>
      <td>${{d.log_mae_cal.toFixed(2)}}</td>
      <td class="${{d.log_mae_reduction_pct > 15 ? 'pos' : ''}}">-${{d.log_mae_reduction_pct.toFixed(1)}}%</td>
      <td>${{d.pd_quality.toFixed(4)}}</td>
      <td><b>${{d.bicar_quality.toFixed(4)}}</b></td>
      <td class="${{d.delta_q >= 0 ? 'pos' : 'neg'}}">${{d.delta_q >= 0 ? '+' : ''}}${{(d.delta_q*100).toFixed(2)}}</td>
      <td class="${{d.delta_id_q >= 0 ? 'pos' : 'neg'}}">${{d.delta_id_q >= 0 ? '+' : ''}}${{(d.delta_id_q*100).toFixed(2)}}</td>
      <td>+${{(d.gap_to_truec*100).toFixed(2)}}</td>
    </tr>
  `).join('');

  const ta = document.querySelector('#tblAbl tbody');
  ta.innerHTML = Object.entries(REAL_DATA.ablations).map(([k, v]) => {{
    const m = v.methods;
    const ospr = m['OSPR-PriorShrink'] ? m['OSPR-PriorShrink'].q.toFixed(4) : '&mdash;';
    const hull = m['Hull-Pruned-PD'] ? m['Hull-Pruned-PD'].q.toFixed(4) : '&mdash;';
    return `<tr>
      <td>${{k.replace('RouterBench-0shot:', 'RB: ').replace('SPROUT-o3mini:', 'SP: ')}}</td>
      <td>${{m['PD-Base'].q.toFixed(4)}}</td>
      <td>${{m['BiCaR-Shared'].q.toFixed(4)}}</td>
      <td><b>${{m['BiCaR-Hier'].q.toFixed(4)}}</b></td>
      <td>${{m['BiCaR-UnboundedRLS'].q.toFixed(4)}}</td>
      <td class="neg">${{ospr}}</td>
      <td class="neg">${{hull}}</td>
      <td>${{m['TrueC-PD'].q.toFixed(4)}}</td>
    </tr>`;
  }}).join('');

  const te = document.querySelector('#tblEff tbody');
  te.innerHTML = Object.entries(eff.methods).map(([k, v]) => `
    <tr><td>${{k}}</td><td>${{v.ms_per_query.toFixed(4)}} ms</td><td>${{Math.round(v.queries_per_sec).toLocaleString()}} q/s</td></tr>
  `).join('');
}}

function drawThm3() {{
  const g = parseFloat(document.getElementById('thGam').value);
  const mu = parseFloat(document.getElementById('thMu').value);
  const T = parseInt(document.getElementById('thT').value, 10);
  document.getElementById('lblGam').textContent = g.toFixed(3);
  document.getElementById('lblThMu').textContent = mu.toFixed(0);
  document.getElementById('lblThT').textContent = T;

  const rlsLog = [], bgLog = [];
  for (let t = 0; t <= T; t += 10) {{
    const pEig = 0.25 * Math.pow(g, -t);
    const bgInv = 1.0 / mu;
    rlsLog.push(Math.log10(pEig));
    bgLog.push(Math.log10(bgInv));
  }}
  const finalEig = 0.25 * Math.pow(g, -T);
  const wBound = (3.0 * Math.sqrt(19)) / (mu * (1.0 - g));
  document.getElementById('thm3Kpis').innerHTML = `
    <div class="kpi" style="border-color:#f87171"><div class="lbl">Unbounded RLS P<sub>T</sub> Eigenvalue</div><div class="val">${{finalEig > 1e6 ? finalEig.toExponential(2) : finalEig.toFixed(1)}}</div></div>
    <div class="kpi" style="border-color:#34d399"><div class="lbl">Bounded-Gram Max Eigenvalue (1/&mu;)</div><div class="val">${{(1/mu).toFixed(4)}} (Constant!)</div></div>
    <div class="kpi" style="border-color:#38bdf8"><div class="lbl">Uniform ||w<sub>t</sub>||<sub>2</sub> Upper Bound</div><div class="val">${{wBound.toFixed(2)}}</div></div>
    <div class="kpi" style="border-color:#fbbf24"><div class="lbl">Blow-Up Ratio (RLS / BG)</div><div class="val">${{(finalEig * mu).toExponential(2)}}x</div></div>
  `;
  drawLines('cvThm3', [
    {{ data: rlsLog, color: '#f87171', lw: 2.6 }},
    {{ data: bgLog, color: '#34d399', lw: 2.6 }},
  ], -2.5, Math.max(4.5, rlsLog[rlsLog.length - 1] + 0.5));
}}

let fcIdx = 0;
const mastered = new Set();
function renderCard() {{
  const c = FLASHCARDS[fcIdx];
  document.getElementById('fcCounter').textContent = `Card ${{fcIdx + 1}} / ${{FLASHCARDS.length}}`;
  document.getElementById('fcTopic').textContent = c[0];
  document.getElementById('fcDiff').textContent = c[1];
  document.getElementById('fcScore').textContent = `Mastered: ${{mastered.size}} / ${{FLASHCARDS.length}}`;
  document.getElementById('fcQ').textContent = c[2];
  const aEl = document.getElementById('fcA');
  aEl.textContent = c[3];
  aEl.style.display = 'none';
}}
function toggleAnswer() {{
  const aEl = document.getElementById('fcA');
  aEl.style.display = (aEl.style.display === 'none') ? 'block' : 'none';
}}
function stepCard(d) {{ fcIdx = (fcIdx + d + FLASHCARDS.length) % FLASHCARDS.length; renderCard(); }}
function markMastered() {{ mastered.add(fcIdx); stepCard(1); }}

if (typeof window !== 'undefined' && typeof document !== 'undefined') {{
  populateRealData();
  runSim();
  renderCard();
}}
</script>
</body>
</html>
"""


def main() -> None:
    data = load_real_data()
    html = build_html(data)
    OUT_HTML.write_text(html, encoding="utf-8")

    # Extract JS and verify BOTH syntax (node --check) AND numerical simulation parity in Node.js!
    js_block = html.split("<script>")[1].split("</script>")[0]
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf:
        tf.write(js_block)
        js_path = Path(tf.name)
    try:
        subprocess.check_call(["node", "--check", str(js_path)])
        test_harness = js_block + """
const rShock = simulateRouting('price_shock', 5.0, 0.02, 15);
const rUnif = simulateRouting('uniform', 4.0, 0.02, 15);
console.log('NODE_SIM_VERIFY price_shock: PD=' + rShock.pd.meanQ.toFixed(4) + ' BiCaR=' + rShock.bc.meanQ.toFixed(4) + ' Static=' + rShock.st.meanQ.toFixed(4));
console.log('NODE_SIM_VERIFY uniform:     PD=' + rUnif.pd.meanQ.toFixed(4) + ' BiCaR=' + rUnif.bc.meanQ.toFixed(4) + ' Static=' + rUnif.st.meanQ.toFixed(4));
if (!(rShock.bc.meanQ > rShock.pd.meanQ + 0.03)) { process.exit(2); }
if (!(Math.abs(rUnif.bc.meanQ - rUnif.pd.meanQ) < 0.02)) { process.exit(3); }
"""
        out = subprocess.check_output(["node", "-e", test_harness], text=True)
        print(out.strip())
    finally:
        js_path.unlink(missing_ok=True)
    print(f"VERIFIED {OUT_HTML} ({len(html):,} bytes; node --check & live JS simulation passed!).")


if __name__ == "__main__":
    main()
