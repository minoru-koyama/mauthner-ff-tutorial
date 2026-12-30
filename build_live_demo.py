"""
Generate the self-contained Instructor Live Interactive Demo (index.html)
with exact precomputed 25x25 decision & latency maps from mauthner_ff_model.py
plus a real-time JS simulator matching the exact Python equations.
"""

import json
import numpy as np
from mauthner_ff_model import CircuitParams, simulate_decision_grid


PRESETS = [
    {
        "id": "intact",
        "label": "1. Intact Circuit (Baseline)",
        "short": "Intact",
        "desc": "Asymmetric contralateral inhibition (2.5x ipsi) + mutual FF–FF inhibition (12 nS). Sharp binary Left/Right choice across stimulus space.",
        "params": dict(g_ipsiFF_M=25.0, contra_ipsi_ratio=2.5, g_contraFF_FF=12.0, ablation="none"),
        "default_L": 0.65,
        "default_R": 0.50,
    },
    {
        "id": "no_inh",
        "label": "2. No FF Inhibition",
        "short": "No Inhibition",
        "desc": "All feedforward inhibition removed (ipsi = 0, contra = 0, mutual = 0). Both M-cells fire simultaneously (white region) → failed escape!",
        "params": dict(g_ipsiFF_M=0.0, contra_ipsi_ratio=0.0, g_contraFF_FF=0.0, ablation="none"),
        "default_L": 0.65,
        "default_R": 0.50,
    },
    {
        "id": "no_mutual",
        "label": "3. No Mutual FF–FF Inhibition",
        "short": "No Mutual FF",
        "desc": "Strong contralateral FF→M (2.5x) without mutual FF–FF inhibition (0 nS). Bilateral stimuli cancel both M-cells → fish freezes (large gray region)!",
        "params": dict(g_ipsiFF_M=25.0, contra_ipsi_ratio=2.5, g_contraFF_FF=0.0, ablation="none"),
        "default_L": 0.65,
        "default_R": 0.50,
    },
    {
        "id": "sym_no_mut",
        "label": "4. Symmetric FF→M (No Mutual)",
        "short": "Symmetric (0 mut)",
        "desc": "Equal ipsi & contra inhibition (1.0x), no mutual FF–FF. Slower reaction times and large unresponsive region.",
        "params": dict(g_ipsiFF_M=25.0, contra_ipsi_ratio=1.0, g_contraFF_FF=0.0, ablation="none"),
        "default_L": 0.65,
        "default_R": 0.50,
    },
    {
        "id": "sym_mut",
        "label": "5. Symmetric FF→M (+ Mutual)",
        "short": "Symmetric (+ mut)",
        "desc": "Equal ipsi & contra inhibition (1.0x) with mutual FF–FF (12 nS). Mutual inhibition rescues responsiveness, but compare boundary sharpness vs. Intact.",
        "params": dict(g_ipsiFF_M=25.0, contra_ipsi_ratio=1.0, g_contraFF_FF=12.0, ablation="none"),
        "default_L": 0.65,
        "default_R": 0.50,
    },
    {
        "id": "unilateral",
        "label": "6. Unilateral R-FF Ablation (All 30)",
        "short": "Ablate All R-FF",
        "desc": "All 30 Right FF interneurons removed. Strong bias toward Left M-cell firing (even when Right stimulus is stronger).",
        "params": dict(g_ipsiFF_M=25.0, contra_ipsi_ratio=2.5, g_contraFF_FF=12.0, ablation="unilateral"),
        "default_L": 0.55,
        "default_R": 0.65,
    },
    {
        "id": "lower_half",
        "label": "7. Lower-Half R-FF Ablation (15 Low-Thresh)",
        "short": "Ablate Low-Th R-FF",
        "desc": "Only the 15 low-threshold (smaller) Right FF cells removed. Produces nearly the SAME severe bias as removing ALL 30 Right FF cells!",
        "params": dict(g_ipsiFF_M=25.0, contra_ipsi_ratio=2.5, g_contraFF_FF=12.0, ablation="lower_half"),
        "default_L": 0.55,
        "default_R": 0.65,
    },
    {
        "id": "higher_half",
        "label": "8. Higher-Half R-FF Ablation (15 High-Thresh)",
        "short": "Ablate High-Th R-FF",
        "desc": "Only the 15 high-threshold (larger) Right FF cells removed. Almost NO directional bias — low-threshold FF cells already decided the race!",
        "params": dict(g_ipsiFF_M=25.0, contra_ipsi_ratio=2.5, g_contraFF_FF=12.0, ablation="higher_half"),
        "default_L": 0.55,
        "default_R": 0.65,
    },
    {
        "id": "balanced_half",
        "label": "9. Balanced-Half R-FF Ablation (15 Alternating)",
        "short": "Ablate Balanced R-FF",
        "desc": "Half of Right FF cells removed evenly across the threshold spectrum → intermediate directional bias.",
        "params": dict(g_ipsiFF_M=25.0, contra_ipsi_ratio=2.5, g_contraFF_FF=12.0, ablation="balanced_half"),
        "default_L": 0.55,
        "default_R": 0.65,
    },
]


def compute_preset_payload():
    stim = np.linspace(0.0, 1.2, 25)
    payload = {"stim": [round(float(x), 4) for x in stim], "presets": []}
    for p in PRESETS:
        prm = CircuitParams(**p["params"])
        out = simulate_decision_grid(stim, prm)
        dec = out["decision"].astype(int).tolist()
        lat = [
            [None if np.isnan(v) else round(float(v), 2) for v in row]
            for row in out["min_latency"]
        ]
        payload["presets"].append(
            {
                **p,
                "decision": dec,
                "latency": lat,
            }
        )
        print(f"Computed preset {p['id']}: L={int(np.sum(out['decision']==1))}, R={int(np.sum(out['decision']==2))}, Both={int(np.sum(out['decision']==3))}, None={int(np.sum(out['decision']==0))}")
    return payload


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Mauthner–FF Escape Circuit — Interactive Lecture Demo (BIOD07)</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --panel-alt: #162033;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --left: #ef4444;
    --right: #3b82f6;
    --both: #f8fafc;
    --accent: #38bdf8;
    --warn: #f59e0b;
    --ok: #22c55e;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.4;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    padding: 12px 20px;
    background: #0b1120;
    border-bottom: 1px solid var(--border);
    gap: 12px;
  }
  header h1 {
    margin: 0;
    font-size: 1.15rem;
    font-weight: 700;
    letter-spacing: 0.01em;
  }
  header .sub {
    color: var(--muted);
    font-size: 0.85rem;
  }
  .header-actions {
    display: flex;
    gap: 10px;
    align-items: center;
  }
  button {
    cursor: pointer;
    border: 1px solid var(--border);
    background: var(--panel);
    color: var(--text);
    border-radius: 7px;
    padding: 7px 12px;
    font-size: 0.86rem;
    font-weight: 600;
    transition: background 0.15s, border-color 0.15s;
  }
  button:hover { background: #293852; border-color: var(--accent); }
  button.primary { background: #0284c7; border-color: #38bdf8; color: #fff; }
  button.primary:hover { background: #0369a1; }
  button.warn-btn { background: #b45309; border-color: #f59e0b; color: #fff; }
  button.warn-btn:hover { background: #92400e; }

  .layout {
    display: grid;
    grid-template-columns: 310px 1fr;
    gap: 14px;
    padding: 14px 18px 20px;
    max-width: 1680px;
    margin: 0 auto;
  }
  @media (max-width: 1120px) {
    .layout { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
  }
  .card h2 {
    margin: 0 0 8px 0;
    font-size: 0.92rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--accent);
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .sidebar {
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .preset-list {
    display: flex;
    flex-direction: column;
    gap: 5px;
  }
  .preset-btn {
    text-align: left;
    padding: 7px 10px;
    font-size: 0.82rem;
    font-weight: 500;
    background: var(--panel-alt);
    border: 1px solid var(--border);
  }
  .preset-btn.active {
    background: #0c4a6e;
    border-color: var(--accent);
    color: #fff;
    font-weight: 700;
  }
  .desc-box {
    margin-top: 8px;
    font-size: 0.82rem;
    color: #cbd5e1;
    background: #0f172a;
    border-left: 3px solid var(--accent);
    padding: 8px 10px;
    border-radius: 4px;
  }
  .control-row {
    margin-bottom: 9px;
  }
  .control-row label {
    display: flex;
    justify-content: space-between;
    font-size: 0.82rem;
    color: #e2e8f0;
    margin-bottom: 3px;
  }
  .control-row .val {
    font-variant-numeric: tabular-nums;
    color: var(--accent);
    font-weight: 700;
  }
  input[type="range"] {
    width: 100%;
    accent-color: var(--accent);
  }
  select {
    width: 100%;
    background: #0f172a;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 8px;
    font-size: 0.84rem;
  }

  .main-col {
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .top-row {
    display: grid;
    grid-template-columns: 1.05fr 1fr 1fr;
    gap: 14px;
  }
  @media (max-width: 1320px) {
    .top-row { grid-template-columns: 1fr 1fr; }
  }
  .bottom-row {
    display: grid;
    grid-template-columns: 1fr 1fr 1.15fr;
    gap: 14px;
  }
  @media (max-width: 1200px) {
    .bottom-row { grid-template-columns: 1fr; }
  }

  .map-wrap {
    position: relative;
    display: flex;
    flex-direction: column;
    align-items: center;
  }
  canvas.map-canvas {
    width: 100%;
    max-width: 340px;
    aspect-ratio: 1 / 1;
    border-radius: 6px;
    cursor: crosshair;
    background: #0b1120;
    border: 1px solid var(--border);
  }
  .curtain {
    position: absolute;
    inset: 0;
    background: rgba(15, 23, 42, 0.96);
    border-radius: 8px;
    display: none;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 18px;
    z-index: 5;
  }
  .curtain.visible { display: flex; }
  .curtain p { color: #cbd5e1; font-size: 0.92rem; margin: 6px 0 12px; max-width: 240px; }

  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    justify-content: center;
    margin-top: 8px;
    font-size: 0.78rem;
    color: #cbd5e1;
  }
  .dot {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    margin-right: 4px;
    vertical-align: middle;
  }
  .stats-bar {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 6px;
    width: 100%;
    margin-top: 8px;
  }
  .stat-pill {
    background: #0f172a;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 4px 6px;
    text-align: center;
    font-size: 0.75rem;
  }
  .stat-pill strong {
    display: block;
    font-size: 0.95rem;
    font-variant-numeric: tabular-nums;
  }
  canvas.trace-canvas {
    width: 100%;
    height: 235px;
    background: #0b1120;
    border: 1px solid var(--border);
    border-radius: 6px;
    display: block;
  }
  .outcome-banner {
    margin-top: 7px;
    padding: 7px 10px;
    border-radius: 6px;
    font-size: 0.84rem;
    font-weight: 600;
    background: #0f172a;
    border: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .badge {
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 700;
  }
  .badge-L { background: rgba(239,68,68,0.2); color: #fca5a5; border: 1px solid #ef4444; }
  .badge-R { background: rgba(59,130,246,0.2); color: #93c5fd; border: 1px solid #3b82f6; }
  .badge-B { background: rgba(245,158,11,0.2); color: #fde68a; border: 1px solid #f59e0b; }
  .badge-N { background: rgba(148,163,184,0.18); color: #cbd5e1; border: 1px solid #64748b; }

  .svg-wrap svg { width: 100%; height: auto; max-height: 315px; display: block; margin: 0 auto; }
  .hint { font-size: 0.76rem; color: var(--muted); margin-top: 4px; text-align: center; }
  .colorbar {
    width: 100%;
    max-width: 300px;
    height: 10px;
    border-radius: 4px;
    margin-top: 8px;
    background: linear-gradient(90deg, #1d4ed8, #06b6d4, #22c55e, #eab308, #ef4444);
  }
  .cb-labels {
    width: 100%;
    max-width: 300px;
    display: flex;
    justify-content: space-between;
    font-size: 0.74rem;
    color: var(--muted);
    margin-top: 2px;
  }
</style>
</head>
<body>
<header>
  <div>
    <h1>Zebrafish Mauthner–FF Escape Circuit — Live Interactive Demo</h1>
    <div class="sub">BIOD07 Lecture 11 · Hybrid Hodgkin–Huxley (8th nerve) + Conductance-Based LIF (FF &amp; M-cell) · Koyama et al. (2016) <em>eLife</em></div>
  </div>
  <div class="header-actions">
    <button id="btnPredictMode" class="warn-btn" title="Hide 2D maps before switching presets so the class can predict the outcome first">Predict-First Curtain: OFF</button>
    <button id="btnRecompute" class="primary" title="Recompute 2D decision & latency maps for custom slider values">Recompute 2D Map</button>
  </div>
</header>

<div class="layout">
  <!-- LEFT SIDEBAR -->
  <div class="sidebar">
    <div class="card">
      <h2>Lecture Presets</h2>
      <div class="preset-list" id="presetList"></div>
      <div class="desc-box" id="presetDesc"></div>
    </div>

    <div class="card">
      <h2>Stimulus Pair (Click Map or Drag)</h2>
      <div class="control-row">
        <label><span>Left 8th-Nerve Input (LC)</span><span class="val" id="valLC">0.65 nA</span></label>
        <input type="range" id="slLC" min="0" max="1.2" step="0.05" value="0.65" />
      </div>
      <div class="control-row">
        <label><span>Right 8th-Nerve Input (RC)</span><span class="val" id="valRC">0.50 nA</span></label>
        <input type="range" id="slRC" min="0" max="1.2" step="0.05" value="0.50" />
      </div>
    </div>

    <div class="card">
      <h2>Circuit Parameters</h2>
      <div class="control-row">
        <label><span>Ipsilateral FF → M (g_ipsi)</span><span class="val" id="valIpsi">25 nS</span></label>
        <input type="range" id="slIpsi" min="0" max="50" step="1" value="25" />
      </div>
      <div class="control-row">
        <label><span>Contra / Ipsi Ratio</span><span class="val" id="valRatio">2.5×</span></label>
        <input type="range" id="slRatio" min="0" max="4.0" step="0.1" value="2.5" />
      </div>
      <div class="control-row">
        <label><span>Mutual FF ↔ FF (g_mut)</span><span class="val" id="valMut">12 nS</span></label>
        <input type="range" id="slMut" min="0" max="30" step="1" value="12" />
      </div>
      <div class="control-row" style="margin-bottom:0;">
        <label><span>Right FF Virtual Ablation</span></label>
        <select id="selAbl">
          <option value="none">None (Intact, 30/30)</option>
          <option value="unilateral">Unilateral (0/30 R-FF)</option>
          <option value="lower_half">Lower-Threshold Half (15 high-th remain)</option>
          <option value="higher_half">Higher-Threshold Half (15 low-th remain)</option>
          <option value="balanced_half">Balanced Half (15 alternating remain)</option>
        </select>
      </div>
    </div>
  </div>

  <!-- RIGHT MAIN STAGE -->
  <div class="main-col">
    <div class="top-row">
      <!-- Circuit Diagram -->
      <div class="card">
        <h2>Circuit Motif <span style="font-size:0.75rem;color:var(--muted);text-transform:none;">HH + LIF Hybrid</span></h2>
        <div class="svg-wrap" id="circuitSvgWrap"></div>
        <div class="hint">Gap junctions (⚡) require realistic HH spike waveforms from the 8th nerve.</div>
      </div>

      <!-- 2D Decision Map -->
      <div class="card">
        <h2>2D Decision Map <span id="gridStatus" style="font-size:0.73rem;color:var(--ok);text-transform:none;">Exact 25×25</span></h2>
        <div class="map-wrap">
          <canvas id="cvDecision" class="map-canvas" width="360" height="360"></canvas>
          <div class="curtain" id="curtainDecision">
            <strong style="font-size:1.05rem;color:#f59e0b;">Predict Before Revealing!</strong>
            <p>Ask the class: What happens to the red/blue decision boundary and the white "both-M-fire" zone?</p>
            <button class="primary" onclick="revealCurtains()">Reveal 2D Maps</button>
          </div>
          <div class="legend">
            <span><span class="dot" style="background:#ef4444;"></span>Left M only</span>
            <span><span class="dot" style="background:#3b82f6;"></span>Right M only</span>
            <span><span class="dot" style="background:#f8fafc;border:1px solid #f59e0b;"></span>Both (Fail)</span>
            <span><span class="dot" style="background:#334155;"></span>Neither</span>
          </div>
          <div class="stats-bar" id="statsBar"></div>
        </div>
      </div>

      <!-- 2D Latency Map -->
      <div class="card">
        <h2>2D First-Spike Latency <span style="font-size:0.73rem;color:var(--muted);text-transform:none;">ms post-stim</span></h2>
        <div class="map-wrap">
          <canvas id="cvLatency" class="map-canvas" width="360" height="360"></canvas>
          <div class="curtain" id="curtainLatency">
            <strong style="font-size:1.05rem;color:#f59e0b;">Hidden (Predict First)</strong>
            <p>Will reaction times become faster, slower, or fail altogether?</p>
            <button class="primary" onclick="revealCurtains()">Reveal 2D Maps</button>
          </div>
          <div class="colorbar"></div>
          <div class="cb-labels"><span>5 ms (fast)</span><span>13 ms</span><span>22+ ms (slow)</span></div>
          <div class="hint" style="margin-top:8px;">Click any (L, R) point on either map to inspect its live voltage traces below.</div>
        </div>
      </div>
    </div>

    <!-- Bottom Row: Live Traces -->
    <div class="bottom-row">
      <div class="card">
        <h2>1. 8th-Nerve Afferents (Hodgkin–Huxley)</h2>
        <canvas id="cvCochlea" class="trace-canvas" width="520" height="250"></canvas>
        <div class="hint">Sampled cells #0 (small/low-thresh), #10, #20, #29 (large/high-thresh) — Red: Left, Blue: Right</div>
      </div>
      <div class="card">
        <h2>2. FF Interneurons (LIF Raster, 30/side)</h2>
        <canvas id="cvFF" class="trace-canvas" width="520" height="250"></canvas>
        <div class="hint">Top half: Left FF (0–29, low→high thresh). Bottom half: Right FF (0–29). Hatched = ablated.</div>
      </div>
      <div class="card">
        <h2>3. Mauthner Cells (LIF Decision Output)</h2>
        <canvas id="cvMcell" class="trace-canvas" width="560" height="250"></canvas>
        <div class="outcome-banner" id="outcomeBanner"></div>
      </div>
    </div>
  </div>
</div>

<script>
const PRECOMPUTED = __PRECOMPUTED_JSON__;

// =========================================================================
// Exact JS mirror of mauthner_ff_model.py (mV, ms, nS, pF, pA)
// =========================================================================
const BASE = {
  nc: 30, nff: 30, dt: 0.02,
  tBase: 10.0, tStim: 40.0, tPost: 10.0,
  glM: 100.0, elM: -79.0, erM: -75.0, vtM: -61.0, memcM: 2300.0,
  glFF: 2.5, elFF: -77.0, erFF: -75.0, vtFF: -61.0, memcFF: 25.0, refracFF: 1.0,
  tauGlut: 2.0, tauGly: 2.0, delayC2M: 0.7, delayFF: 0.3,
  gGap8thM: 15.0, gapToChem: 0.8, gGap8thFF: 10.0,
  ElC: -79.0, EKC: -90.0, ENaC: 50.0, VTC: -63.0,
  areaMin: 2000.0, areaMax: 20000.0, vThreshC: -20.0, refracC: 1.0
};

function safeXOverExpm1(x) {
  if (Math.abs(x) < 1e-6) return 1.0 - 0.5 * x + (x * x) / 12.0;
  return x / Math.expm1(x);
}

function makeFFMask(nff, ablation) {
  const mask = new Float64Array(2 * nff);
  mask.fill(1.0);
  if (ablation === "unilateral") {
    for (let i = nff; i < 2 * nff; i++) mask[i] = 0.0;
  } else if (ablation === "lower_half") {
    for (let i = nff; i < nff + (nff >> 1); i++) mask[i] = 0.0;
  } else if (ablation === "higher_half") {
    for (let i = nff + (nff >> 1); i < 2 * nff; i++) mask[i] = 0.0;
  } else if (ablation === "balanced_half") {
    for (let i = nff + 1; i < 2 * nff; i += 2) mask[i] = 0.0;
  }
  return mask;
}

function simulateSingleTrialJS(leftNA, rightNA, cfg) {
  const dt = BASE.dt;
  const nSteps = Math.round((BASE.tBase + BASE.tStim + BASE.tPost) / dt);
  const iStart = Math.round(BASE.tBase / dt);
  const iEnd = Math.round((BASE.tBase + BASE.tStim) / dt);
  const nc = BASE.nc, nff = BASE.nff;
  const nCTot = 2 * nc, nFFTot = 2 * nff;

  const areas = new Float64Array(nCTot);
  const cmC = new Float64Array(nCTot);
  const glC = new Float64Array(nCTot);
  const gnaC = new Float64Array(nCTot);
  const gkdC = new Float64Array(nCTot);
  for (let i = 0; i < nc; i++) {
    const a = BASE.areaMin + (BASE.areaMax - BASE.areaMin) * (i / (nc - 1));
    areas[i] = areas[nc + i] = a;
    cmC[i] = cmC[nc + i] = 1e-2 * a;
    glC[i] = glC[nc + i] = 5e-4 * a;
    gnaC[i] = gnaC[nc + i] = 1.0 * a;
    gkdC[i] = gkdC[nc + i] = 2.0 * a;
  }

  const vC = new Float64Array(nCTot).fill(BASE.ElC);
  const mC = new Float64Array(nCTot);
  const hC = new Float64Array(nCTot);
  const nC = new Float64Array(nCTot);
  {
    const x = BASE.ElC - BASE.VTC;
    const am = 0.32 * 4.0 * safeXOverExpm1((13.0 - x) / 4.0);
    const bm = 0.28 * 5.0 * safeXOverExpm1((x - 40.0) / 5.0);
    const ah = 0.128 * Math.exp((17.0 - x) / 18.0);
    const bh = 4.0 / (1.0 + Math.exp((40.0 - x) / 5.0));
    const an = 0.032 * 5.0 * safeXOverExpm1((15.0 - x) / 5.0);
    const bn = 0.5 * Math.exp((10.0 - x) / 40.0);
    mC.fill(am / (am + bm));
    hC.fill(ah / (ah + bh));
    nC.fill(an / (an + bn));
  }
  const refStepsC = Math.round(BASE.refracC / dt);
  const refRemC = new Int32Array(nCTot);
  const prevAbvC = new Uint8Array(nCTot);

  const vFF = new Float64Array(nFFTot).fill(BASE.elFF);
  const giFF = new Float64Array(nFFTot);
  const refStepsFF = Math.round(BASE.refracFF / dt);
  const refRemFF = new Int32Array(nFFTot);
  const ffMask = makeFFMask(nff, cfg.ablation);

  let vML = BASE.elM, vMR = BASE.elM;
  let geML = 0, geMR = 0, giML = 0, giMR = 0;

  const dC2M = Math.max(1, Math.round(BASE.delayC2M / dt));
  const dFF = Math.max(1, Math.round(BASE.delayFF / dt));
  const ringCL = new Int32Array(dC2M + 1);
  const ringCR = new Int32Array(dC2M + 1);
  const ringFFL = new Int32Array(dFF + 1);
  const ringFFR = new Int32Array(dFF + 1);

  const decayE = Math.exp(-dt / BASE.tauGlut);
  const decayI = Math.exp(-dt / BASE.tauGly);
  const g8thM = BASE.gapToChem * BASE.gGap8thM;
  const gIpsi = cfg.g_ipsiFF_M;
  const gContra = cfg.contra_ipsi_ratio * cfg.g_ipsiFF_M;
  const gMut = cfg.g_contraFF_FF;

  // Downsample recordings by 5x (0.1 ms resolution = 600 points) for fast rendering
  const stride = 5;
  const nRec = Math.floor(nSteps / stride);
  const sampleIdx = [0, 10, 20, 29, 30, 40, 50, 59];
  const recC = sampleIdx.map(() => new Float32Array(nRec));
  const recML = new Float32Array(nRec);
  const recMR = new Float32Array(nRec);
  const spkFF = [];
  const spkML = [];
  const spkMR = [];

  const IL = leftNA * 1000.0;
  const IR = rightNA * 1000.0;

  for (let k = 0; k < nSteps; k++) {
    if (k % stride === 0) {
      const r = k / stride;
      if (r < nRec) {
        for (let s = 0; s < sampleIdx.length; s++) recC[s][r] = vC[sampleIdx[s]];
        recML[r] = vML;
        recMR[r] = vMR;
      }
    }

    const idxC = k % (dC2M + 1);
    const arrCL = ringCL[idxC], arrCR = ringCR[idxC];
    ringCL[idxC] = 0; ringCR[idxC] = 0;
    if (arrCL) geML += arrCL * g8thM;
    if (arrCR) geMR += arrCR * g8thM;

    const idxF = k % (dFF + 1);
    const arrFL = ringFFL[idxF], arrFR = ringFFR[idxF];
    ringFFL[idxF] = 0; ringFFR[idxF] = 0;
    if (arrFL) {
      giML += arrFL * gIpsi;
      giMR += arrFL * gContra;
      for (let i = nff; i < nFFTot; i++) giFF[i] += arrFL * gMut;
    }
    if (arrFR) {
      giML += arrFR * gContra;
      giMR += arrFR * gIpsi;
      for (let i = 0; i < nff; i++) giFF[i] += arrFR * gMut;
    }

    const stimOn = (k >= iStart && k < iEnd);
    let sumCL = 0, sumCR = 0;
    for (let i = 0; i < nc; i++) sumCL += vC[i];
    for (let i = nc; i < nCTot; i++) sumCR += vC[i];

    // 1. Update FF (using pre-step vC)
    let fLCount = 0, fRCount = 0;
    for (let i = 0; i < nFFTot; i++) {
      if (refRemFF[i] > 0) {
        vFF[i] = BASE.elFF;
        refRemFF[i]--;
      } else {
        const igap = (BASE.gGap8thFF * ffMask[i]) * (vC[i] - vFF[i]);
        const gTot = BASE.glFF + giFF[i];
        const num = BASE.glFF * BASE.elFF + giFF[i] * BASE.erFF + igap;
        let vn = (vFF[i] + (dt / BASE.memcFF) * num) / (1.0 + (dt / BASE.memcFF) * gTot);
        if (vn >= BASE.vtFF && ffMask[i] > 0.5) {
          vn = BASE.elFF;
          refRemFF[i] = refStepsFF;
          if (i < nff) fLCount++; else fRCount++;
          spkFF.push([i, k * dt]);
        }
        vFF[i] = vn;
      }
      giFF[i] *= decayI;
    }
    if (fLCount || fRCount) {
      const df = (k + dFF) % (dFF + 1);
      ringFFL[df] += fLCount;
      ringFFR[df] += fRCount;
    }

    // 2. Update M cells (using pre-step vC)
    {
      const igapL = BASE.gGap8thM * (sumCL - nc * vML);
      const gTotL = BASE.glM + geML + giML;
      const numL = BASE.glM * BASE.elM + giML * BASE.erM + igapL;
      let vMLn = (vML + (dt / BASE.memcM) * numL) / (1.0 + (dt / BASE.memcM) * gTotL);
      if (vMLn >= BASE.vtM) {
        spkML.push(k * dt);
        vMLn = BASE.elM;
      }
      vML = vMLn;

      const igapR = BASE.gGap8thM * (sumCR - nc * vMR);
      const gTotR = BASE.glM + geMR + giMR;
      const numR = BASE.glM * BASE.elM + giMR * BASE.erM + igapR;
      let vMRn = (vMR + (dt / BASE.memcM) * numR) / (1.0 + (dt / BASE.memcM) * gTotR);
      if (vMRn >= BASE.vtM) {
        spkMR.push(k * dt);
        vMRn = BASE.elM;
      }
      vMR = vMRn;
      geML *= decayE; geMR *= decayE;
      giML *= decayI; giMR *= decayI;
    }

    // 3. Update 8th-nerve HH cells
    let cLCount = 0, cRCount = 0;
    for (let i = 0; i < nCTot; i++) {
      const v = vC[i];
      const x = v - BASE.VTC;
      const am = 0.32 * 4.0 * safeXOverExpm1((13.0 - x) / 4.0);
      const bm = 0.28 * 5.0 * safeXOverExpm1((x - 40.0) / 5.0);
      const ah = 0.128 * Math.exp((17.0 - x) / 18.0);
      const bh = 4.0 / (1.0 + Math.exp((40.0 - x) / 5.0));
      const an = 0.032 * 5.0 * safeXOverExpm1((15.0 - x) / 5.0);
      const bn = 0.5 * Math.exp((10.0 - x) / 40.0);

      const mInf = am / (am + bm);
      const hInf = ah / (ah + bh);
      const nInf = an / (an + bn);
      const m = mInf + (mC[i] - mInf) * Math.exp(-dt * (am + bm));
      const h = hInf + (hC[i] - hInf) * Math.exp(-dt * (ah + bh));
      const n = nInf + (nC[i] - nInf) * Math.exp(-dt * (an + bn));
      mC[i] = m; hC[i] = h; nC[i] = n;

      const gna = gnaC[i] * m * m * m * h;
      const gkd = gkdC[i] * n * n * n * n;
      const gTot = glC[i] + gna + gkd;
      const Ic = stimOn ? (i < nc ? IL : IR) : 0.0;
      const num = glC[i] * BASE.ElC + gna * BASE.ENaC + gkd * BASE.EKC + Ic;
      const vn = (v + (dt / cmC[i]) * num) / (1.0 + (dt / cmC[i]) * gTot);
      vC[i] = vn;

      const abv = vn >= BASE.vThreshC ? 1 : 0;
      if (abv && !prevAbvC[i] && refRemC[i] <= 0) {
        refRemC[i] = refStepsC;
        if (i < nc) cLCount++; else cRCount++;
      }
      prevAbvC[i] = abv;
      if (refRemC[i] > 0) refRemC[i]--;
    }
    if (cLCount || cRCount) {
      const dc = (k + dC2M) % (dC2M + 1);
      ringCL[dc] += cLCount;
      ringCR[dc] += cRCount;
    }
  }

  return {
    tMax: BASE.tBase + BASE.tStim + BASE.tPost,
    dtRec: dt * stride,
    recC, recML, recMR, spkFF, spkML, spkMR,
    latL: spkML.length ? spkML[0] - BASE.tBase : null,
    latR: spkMR.length ? spkMR[0] - BASE.tBase : null,
  };
}

// Fast custom 17x17 grid solver in JS when instructor drags custom sliders
function computeCustomGridJS(cfg, nGrid = 17) {
  const stim = [];
  for (let i = 0; i < nGrid; i++) stim.push(1.2 * i / (nGrid - 1));
  const decision = Array.from({length: nGrid}, () => new Array(nGrid).fill(0));
  const latency = Array.from({length: nGrid}, () => new Array(nGrid).fill(null));
  // Precompute 1D Cochlea traces for the nGrid intensities (huge speedup!)
  const dt = 0.025; // slightly coarser for crisp <0.4s interactive response
  const nSteps = Math.round(60.0 / dt);
  const iStart = Math.round(10.0 / dt), iEnd = Math.round(50.0 / dt);
  const nc = BASE.nc, nff = BASE.nff;
  const cmS = new Float64Array(nc), glS = new Float64Array(nc), gnaS = new Float64Array(nc), gkdS = new Float64Array(nc);
  for (let i = 0; i < nc; i++) {
    const a = BASE.areaMin + (BASE.areaMax - BASE.areaMin) * (i / (nc - 1));
    cmS[i] = 1e-2 * a; glS[i] = 5e-4 * a; gnaS[i] = 1.0 * a; gkdS[i] = 2.0 * a;
  }
  const vCHist = Array.from({length: nGrid}, () => new Float32Array(nSteps * nc));
  const vCSum = Array.from({length: nGrid}, () => new Float32Array(nSteps));
  const cSpk = Array.from({length: nGrid}, () => new Uint8Array(nSteps));
  const refStepsC = Math.round(1.0 / dt);
  const x0 = BASE.ElC - BASE.VTC;
  const m0 = (0.32*4*safeXOverExpm1((13-x0)/4)) / ((0.32*4*safeXOverExpm1((13-x0)/4)) + (0.28*5*safeXOverExpm1((x0-40)/5)));
  const h0 = (0.128*Math.exp((17-x0)/18)) / ((0.128*Math.exp((17-x0)/18)) + (4/(1+Math.exp((40-x0)/5))));
  const n0 = (0.032*5*safeXOverExpm1((15-x0)/5)) / ((0.032*5*safeXOverExpm1((15-x0)/5)) + (0.5*Math.exp((10-x0)/40)));

  for (let s = 0; s < nGrid; s++) {
    const v = new Float64Array(nc).fill(BASE.ElC);
    const m = new Float64Array(nc).fill(m0), h = new Float64Array(nc).fill(h0), n = new Float64Array(nc).fill(n0);
    const ref = new Int32Array(nc), prev = new Uint8Array(nc);
    const Iin = stim[s] * 1000.0;
    const vh = vCHist[s], vs = vCSum[s], cs = cSpk[s];
    for (let k = 0; k < nSteps; k++) {
      let sumV = 0, cnt = 0;
      const baseOff = k * nc;
      const Ic = (k >= iStart && k < iEnd) ? Iin : 0.0;
      for (let i = 0; i < nc; i++) {
        const vi = v[i];
        vh[baseOff + i] = vi;
        sumV += vi;
        const x = vi - BASE.VTC;
        const am = 0.32 * 4.0 * safeXOverExpm1((13.0 - x) / 4.0);
        const bm = 0.28 * 5.0 * safeXOverExpm1((x - 40.0) / 5.0);
        const ah = 0.128 * Math.exp((17.0 - x) / 18.0);
        const bh = 4.0 / (1.0 + Math.exp((40.0 - x) / 5.0));
        const an = 0.032 * 5.0 * safeXOverExpm1((15.0 - x) / 5.0);
        const bn = 0.5 * Math.exp((10.0 - x) / 40.0);
        const mi = am/(am+bm), hi = ah/(ah+bh), ni = an/(an+bn);
        m[i] = mi + (m[i]-mi)*Math.exp(-dt*(am+bm));
        h[i] = hi + (h[i]-hi)*Math.exp(-dt*(ah+bh));
        n[i] = ni + (n[i]-ni)*Math.exp(-dt*(an+bn));
        const gna = gnaS[i]*m[i]*m[i]*m[i]*h[i], gkd = gkdS[i]*n[i]*n[i]*n[i]*n[i];
        const vn = (vi + (dt/cmS[i])*(glS[i]*BASE.ElC + gna*BASE.ENaC + gkd*BASE.EKC + Ic)) / (1 + (dt/cmS[i])*(glS[i]+gna+gkd));
        v[i] = vn;
        const abv = vn >= BASE.vThreshC ? 1 : 0;
        if (abv && !prev[i] && ref[i] <= 0) { ref[i] = refStepsC; cnt++; }
        prev[i] = abv;
        if (ref[i] > 0) ref[i]--;
      }
      vs[k] = sumV;
      cs[k] = cnt;
    }
  }

  const ffMask = makeFFMask(nff, cfg.ablation);
  const dC2M = Math.max(1, Math.round(BASE.delayC2M / dt));
  const dFF = Math.max(1, Math.round(BASE.delayFF / dt));
  const refStepsFF = Math.round(1.0 / dt);
  const decayE = Math.exp(-dt / BASE.tauGlut), decayI = Math.exp(-dt / BASE.tauGly);
  const g8thM = BASE.gapToChem * BASE.gGap8thM;
  const gIpsi = cfg.g_ipsiFF_M, gContra = cfg.contra_ipsi_ratio * gIpsi, gMut = cfg.g_contraFF_FF;

  for (let iL = 0; iL < nGrid; iL++) {
    for (let iR = 0; iR < nGrid; iR++) {
      const vFF = new Float64Array(2*nff).fill(BASE.elFF);
      const giFF = new Float64Array(2*nff);
      const refFF = new Int32Array(2*nff);
      let vML = BASE.elM, vMR = BASE.elM, geML = 0, geMR = 0, giML = 0, giMR = 0;
      const rFL = new Int32Array(dFF + 1), rFR = new Int32Array(dFF + 1);
      let fL = null, fR = null;
      const vhL = vCHist[iL], vhR = vCHist[iR], vsL = vCSum[iL], vsR = vCSum[iR], csL = cSpk[iL], csR = cSpk[iR];

      for (let k = 0; k < nSteps; k++) {
        if (k >= dC2M) {
          if (csL[k - dC2M]) geML += csL[k - dC2M] * g8thM;
          if (csR[k - dC2M]) geMR += csR[k - dC2M] * g8thM;
        }
        const idxF = k % (dFF + 1);
        const aFL = rFL[idxF], aFR = rFR[idxF];
        rFL[idxF] = 0; rFR[idxF] = 0;
        if (aFL) { giML += aFL*gIpsi; giMR += aFL*gContra; for (let j=nff;j<2*nff;j++) giFF[j]+=aFL*gMut; }
        if (aFR) { giML += aFR*gContra; giMR += aFR*gIpsi; for (let j=0;j<nff;j++) giFF[j]+=aFR*gMut; }

        let flc = 0, frc = 0;
        const off = k * nc;
        for (let j = 0; j < nff; j++) {
          if (refFF[j] > 0) { vFF[j] = BASE.elFF; refFF[j]--; }
          else {
            const ig = (BASE.gGap8thFF * ffMask[j]) * (vhL[off + j] - vFF[j]);
            let vn = (vFF[j] + (dt/BASE.memcFF)*(BASE.glFF*BASE.elFF + giFF[j]*BASE.erFF + ig)) / (1 + (dt/BASE.memcFF)*(BASE.glFF + giFF[j]));
            if (vn >= BASE.vtFF && ffMask[j] > 0.5) { vn = BASE.elFF; refFF[j] = refStepsFF; flc++; }
            vFF[j] = vn;
          }
          giFF[j] *= decayI;
          const jr = nff + j;
          if (refFF[jr] > 0) { vFF[jr] = BASE.elFF; refFF[jr]--; }
          else {
            const ig = (BASE.gGap8thFF * ffMask[jr]) * (vhR[off + j] - vFF[jr]);
            let vn = (vFF[jr] + (dt/BASE.memcFF)*(BASE.glFF*BASE.elFF + giFF[jr]*BASE.erFF + ig)) / (1 + (dt/BASE.memcFF)*(BASE.glFF + giFF[jr]));
            if (vn >= BASE.vtFF && ffMask[jr] > 0.5) { vn = BASE.elFF; refFF[jr] = refStepsFF; frc++; }
            vFF[jr] = vn;
          }
          giFF[jr] *= decayI;
        }
        if (flc || frc) { const df = (k + dFF) % (dFF + 1); rFL[df] += flc; rFR[df] += frc; }

        const igL = BASE.gGap8thM * (vsL[k] - nc * vML);
        vML = (vML + (dt/BASE.memcM)*(BASE.glM*BASE.elM + giML*BASE.erM + igL)) / (1 + (dt/BASE.memcM)*(BASE.glM + geML + giML));
        if (vML >= BASE.vtM) { if (fL === null) fL = k * dt - 10.0; vML = BASE.elM; }

        const igR = BASE.gGap8thM * (vsR[k] - nc * vMR);
        vMR = (vMR + (dt/BASE.memcM)*(BASE.glM*BASE.elM + giMR*BASE.erM + igR)) / (1 + (dt/BASE.memcM)*(BASE.glM + geMR + giMR));
        if (vMR >= BASE.vtM) { if (fR === null) fR = k * dt - 10.0; vMR = BASE.elM; }

        geML *= decayE; geMR *= decayE; giML *= decayI; giMR *= decayI;
      }
      const hL = fL !== null, hR = fR !== null;
      decision[iL][iR] = hL && !hR ? 1 : (!hL && hR ? 2 : (hL && hR ? 3 : 0));
      latency[iL][iR] = hL && hR ? Math.min(fL, fR) : (hL ? fL : (hR ? fR : null));
    }
  }
  return { stim, decision, latency };
}

// =========================================================================
// State & Rendering
// =========================================================================
let state = {
  presetId: "intact",
  LC: 0.65,
  RC: 0.50,
  g_ipsiFF_M: 25.0,
  contra_ipsi_ratio: 2.5,
  g_contraFF_FF: 12.0,
  ablation: "none",
  predictMode: false,
  gridStim: PRECOMPUTED.stim,
  gridDecision: PRECOMPUTED.presets[0].decision,
  gridLatency: PRECOMPUTED.presets[0].latency,
  gridIsCustom: false,
  gridStale: false,
};

function latToColor(ms) {
  if (ms === null || ms === undefined) return "#1e293b";
  const t = Math.max(0, Math.min(1, (ms - 5.0) / 17.0));
  // blue -> cyan -> green -> yellow -> red
  const stops = [
    [29, 78, 216], [6, 182, 212], [34, 197, 94], [234, 179, 8], [239, 68, 68]
  ];
  const s = t * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(s));
  const f = s - idx;
  const c0 = stops[idx], c1 = stops[idx + 1];
  const r = Math.round(c0[0] + f * (c1[0] - c0[0]));
  const g = Math.round(c0[1] + f * (c1[1] - c0[1]));
  const b = Math.round(c0[2] + f * (c1[2] - c0[2]));
  return `rgb(${r},${g},${b})`;
}

function drawCircuitSVG(trial) {
  const ipsiW = state.g_ipsiFF_M > 0 ? Math.max(1.5, state.g_ipsiFF_M / 12) : 0;
  const contraW = (state.g_ipsiFF_M * state.contra_ipsi_ratio) > 0 ? Math.max(1.5, (state.g_ipsiFF_M * state.contra_ipsi_ratio) / 16) : 0;
  const mutW = state.g_contraFF_FF > 0 ? Math.max(1.5, state.g_contraFF_FF / 5) : 0;
  const abl = state.ablation;
  const rFFOpacity = abl === "unilateral" ? 0.2 : (abl === "none" ? 1.0 : 0.65);
  const rFFTag = abl === "none" ? "30/30" : (abl === "unilateral" ? "0/30 ABL" : "15/30 ABL");
  const mLWin = trial.latL !== null;
  const mRWin = trial.latR !== null;

  const svg = `
  <svg viewBox="0 0 360 285" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="arrE" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8" />
      </marker>
      <marker id="arrI" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="6" markerHeight="6" orient="auto">
        <circle cx="5" cy="5" r="3.8" fill="#f59e0b" />
      </marker>
    </defs>

    <!-- Midline -->
    <line x1="180" y1="12" x2="180" y2="275" stroke="#334155" stroke-dasharray="4 4" stroke-width="1.5"/>
    <text x="85" y="18" fill="#fca5a5" font-size="11" font-weight="700" text-anchor="middle">LEFT SIDE</text>
    <text x="275" y="18" fill="#93c5fd" font-size="11" font-weight="700" text-anchor="middle">RIGHT SIDE</text>

    <!-- 8th nerve -> M (chem + gap) -->
    <path d="M 75 72 L 75 206" stroke="#38bdf8" stroke-width="2.5" marker-end="url(#arrE)"/>
    <path d="M 285 72 L 285 206" stroke="#38bdf8" stroke-width="2.5" marker-end="url(#arrE)"/>
    <text x="54" y="145" fill="#38bdf8" font-size="10" text-anchor="end">⚡+Glu</text>
    <text x="306" y="145" fill="#38bdf8" font-size="10" text-anchor="start">⚡+Glu</text>

    <!-- 8th nerve -> FF (gap) -->
    <path d="M 96 68 L 122 114" stroke="#38bdf8" stroke-width="2.2" marker-end="url(#arrE)"/>
    <path d="M 264 68 L 238 114" stroke="#38bdf8" stroke-width="2.2" stroke-opacity="${rFFOpacity}" marker-end="url(#arrE)"/>

    <!-- Mutual FF <-> FF -->
    ${mutW > 0 ? `
      <path d="M 155 128 Q 180 116 205 128" fill="none" stroke="#f59e0b" stroke-width="${mutW}" marker-end="url(#arrI)"/>
      <path d="M 205 144 Q 180 156 155 144" fill="none" stroke="#f59e0b" stroke-width="${mutW}" stroke-opacity="${rFFOpacity}" marker-end="url(#arrI)"/>
      <text x="180" y="112" fill="#fbbf24" font-size="9.5" text-anchor="middle" font-weight="700">${state.g_contraFF_FF} nS</text>
    ` : `<text x="180" y="139" fill="#64748b" font-size="9.5" text-anchor="middle">no mutual</text>`}

    <!-- Ipsilateral FF -> M -->
    ${ipsiW > 0 ? `
      <path d="M 118 158 L 90 210" fill="none" stroke="#f59e0b" stroke-width="${ipsiW}" marker-end="url(#arrI)"/>
      <path d="M 242 158 L 270 210" fill="none" stroke="#f59e0b" stroke-width="${ipsiW}" stroke-opacity="${rFFOpacity}" marker-end="url(#arrI)"/>
    ` : ''}

    <!-- Contralateral FF -> M -->
    ${contraW > 0 ? `
      <path d="M 142 158 L 258 214" fill="none" stroke="#f59e0b" stroke-width="${contraW}" marker-end="url(#arrI)"/>
      <path d="M 218 158 L 102 214" fill="none" stroke="#f59e0b" stroke-width="${contraW}" stroke-opacity="${rFFOpacity}" marker-end="url(#arrI)"/>
      <text x="180" y="198" fill="#fde68a" font-size="10" text-anchor="middle" font-weight="700">Contra ${state.contra_ipsi_ratio.toFixed(1)}×</text>
    ` : ''}

    <!-- 8th Nerve Nodes -->
    <rect x="35" y="30" width="80" height="40" rx="8" fill="#1e293b" stroke="#ef4444" stroke-width="2"/>
    <text x="75" y="48" fill="#f8fafc" font-size="11" font-weight="700" text-anchor="middle">L 8th Nerve</text>
    <text x="75" y="62" fill="#fca5a5" font-size="9.5" text-anchor="middle">30 HH · ${state.LC.toFixed(2)} nA</text>

    <rect x="245" y="30" width="80" height="40" rx="8" fill="#1e293b" stroke="#3b82f6" stroke-width="2"/>
    <text x="285" y="48" fill="#f8fafc" font-size="11" font-weight="700" text-anchor="middle">R 8th Nerve</text>
    <text x="285" y="62" fill="#93c5fd" font-size="9.5" text-anchor="middle">30 HH · ${state.RC.toFixed(2)} nA</text>

    <!-- FF Nodes -->
    <rect x="98" y="116" width="58" height="42" rx="8" fill="#451a03" stroke="#f59e0b" stroke-width="2"/>
    <text x="127" y="135" fill="#fef3c7" font-size="11" font-weight="700" text-anchor="middle">L FF</text>
    <text x="127" y="149" fill="#fde68a" font-size="9" text-anchor="middle">30/30 LIF</text>

    <rect x="204" y="116" width="58" height="42" rx="8" fill="#451a03" fill-opacity="${rFFOpacity}" stroke="#f59e0b" stroke-dasharray="${abl==='none'?'':'4 2'}" stroke-width="2"/>
    <text x="233" y="135" fill="#fef3c7" font-size="11" font-weight="700" text-anchor="middle">R FF</text>
    <text x="233" y="149" fill="#fde68a" font-size="9" text-anchor="middle">${rFFTag}</text>

    <!-- Mauthner Cell Nodes -->
    <circle cx="75" cy="238" r="27" fill="${mLWin ? '#991b1b' : '#1e293b'}" stroke="#ef4444" stroke-width="${mLWin ? 3.5 : 2}"/>
    <text x="75" y="236" fill="#fff" font-size="12" font-weight="700" text-anchor="middle">L M-cell</text>
    <text x="75" y="250" fill="#fca5a5" font-size="9.5" text-anchor="middle">${mLWin ? trial.latL.toFixed(1)+' ms' : 'silent'}</text>

    <circle cx="285" cy="238" r="27" fill="${mRWin ? '#1e3a8a' : '#1e293b'}" stroke="#3b82f6" stroke-width="${mRWin ? 3.5 : 2}"/>
    <text x="285" y="236" fill="#fff" font-size="12" font-weight="700" text-anchor="middle">R M-cell</text>
    <text x="285" y="250" fill="#93c5fd" font-size="9.5" text-anchor="middle">${mRWin ? trial.latR.toFixed(1)+' ms' : 'silent'}</text>
  </svg>`;
  document.getElementById("circuitSvgWrap").innerHTML = svg;
}

function draw2DMap(canvasId, mode) {
  const cv = document.getElementById(canvasId);
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  const padL = 44, padB = 38, padT = 14, padR = 14;
  const plotW = W - padL - padR, plotH = H - padT - padB;

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#0b1120";
  ctx.fillRect(0, 0, W, H);

  const stim = state.gridStim;
  const n = stim.length;
  const cellW = plotW / n, cellH = plotH / n;

  // Draw cells: x = Left stim (i), y = Right stim (j, bottom-to-top)
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const x = padL + i * cellW;
      const y = padT + (n - 1 - j) * cellH;
      if (mode === "decision") {
        const d = state.gridDecision[i][j];
        ctx.fillStyle = d === 1 ? "#ef4444" : (d === 2 ? "#3b82f6" : (d === 3 ? "#f8fafc" : "#1e293b"));
        ctx.beginPath();
        ctx.arc(x + cellW / 2, y + cellH / 2, Math.min(cellW, cellH) * 0.42, 0, Math.PI * 2);
        ctx.fill();
        if (d === 3) {
          ctx.strokeStyle = "#f59e0b";
          ctx.lineWidth = 1.2;
          ctx.stroke();
        }
      } else {
        const v = state.gridLatency[i][j];
        ctx.fillStyle = latToColor(v);
        ctx.fillRect(x + 0.6, y + 0.6, cellW - 1.2, cellH - 1.2);
      }
    }
  }

  // Diagonal L = R guide line
  ctx.strokeStyle = "rgba(255,255,255,0.28)";
  ctx.setLineDash([4, 4]);
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(padL, padT + plotH);
  ctx.lineTo(padL + plotW, padT);
  ctx.stroke();
  ctx.setLineDash([]);

  // Current (LC, RC) crosshair
  const cx = padL + (state.LC / 1.2) * plotW;
  const cy = padT + (1 - state.RC / 1.2) * plotH;
  ctx.strokeStyle = "#22c55e";
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  ctx.arc(cx, cy, 7.5, 0, Math.PI * 2);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(cx - 11, cy); ctx.lineTo(cx + 11, cy);
  ctx.moveTo(cx, cy - 11); ctx.lineTo(cx, cy + 11);
  ctx.stroke();

  // Axes & ticks
  ctx.strokeStyle = "#64748b";
  ctx.lineWidth = 1;
  ctx.strokeRect(padL, padT, plotW, plotH);
  ctx.fillStyle = "#cbd5e1";
  ctx.font = "11px sans-serif";
  ctx.textAlign = "center";
  for (const v of [0.0, 0.3, 0.6, 0.9, 1.2]) {
    const px = padL + (v / 1.2) * plotW;
    ctx.fillText(v.toFixed(1), px, padT + plotH + 14);
    const py = padT + (1 - v / 1.2) * plotH;
    ctx.textAlign = "right";
    ctx.fillText(v.toFixed(1), padL - 6, py + 4);
    ctx.textAlign = "center";
  }
  ctx.fillStyle = "#fca5a5";
  ctx.font = "bold 11.5px sans-serif";
  ctx.fillText("Left Stimulus [nA]", padL + plotW / 2, H - 6);
  ctx.save();
  ctx.translate(13, padT + plotH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillStyle = "#93c5fd";
  ctx.fillText("Right Stimulus [nA]", 0, 0);
  ctx.restore();
}

function updateStatsBar() {
  let cL = 0, cR = 0, cB = 0, cN = 0;
  const n = state.gridDecision.length;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const d = state.gridDecision[i][j];
      if (d === 1) cL++; else if (d === 2) cR++; else if (d === 3) cB++; else cN++;
    }
  }
  const tot = n * n;
  document.getElementById("statsBar").innerHTML = `
    <div class="stat-pill"><strong style="color:#fca5a5">${cL}</strong>Left (${Math.round(100*cL/tot)}%)</div>
    <div class="stat-pill"><strong style="color:#93c5fd">${cR}</strong>Right (${Math.round(100*cR/tot)}%)</div>
    <div class="stat-pill"><strong style="color:#fde68a">${cB}</strong>Both (${Math.round(100*cB/tot)}%)</div>
    <div class="stat-pill"><strong style="color:#94a3b8">${cN}</strong>None (${Math.round(100*cN/tot)}%)</div>
  `;
}

function drawCochleaTraces(trial) {
  const cv = document.getElementById("cvCochlea");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  const padL = 46, padR = 12, padT = 14, padB = 26;
  const pW = W - padL - padR, pH = H - padT - padB;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#0b1120";
  ctx.fillRect(0, 0, W, H);

  // Stimulus shading 10-50 ms
  const xS = padL + (10 / trial.tMax) * pW;
  const xE = padL + (50 / trial.tMax) * pW;
  ctx.fillStyle = "rgba(56, 189, 248, 0.08)";
  ctx.fillRect(xS, padT, xE - xS, pH);

  const labels = ["#0", "#10", "#20", "#29"];
  const rowH = pH / 4;
  for (let r = 0; r < 4; r++) {
    const yTop = padT + r * rowH;
    ctx.strokeStyle = "#1e293b";
    ctx.beginPath(); ctx.moveTo(padL, yTop + rowH); ctx.lineTo(padL + pW, yTop + rowH); ctx.stroke();

    // Draw Left (red) and Right (blue) traces for cell rank r
    const pairs = [
      { data: trial.recC[r], color: "#ef4444" },
      { data: trial.recC[4 + r], color: "#3b82f6" }
    ];
    for (const p of pairs) {
      ctx.strokeStyle = p.color;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      for (let k = 0; k < p.data.length; k++) {
        const px = padL + (k * trial.dtRec / trial.tMax) * pW;
        const vn = (p.data[k] - (-95)) / (45 - (-95));
        const py = yTop + rowH - 4 - vn * (rowH - 8);
        if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px sans-serif";
    ctx.textAlign = "right";
    ctx.fillText(labels[r], padL - 6, yTop + rowH / 2 + 4);
  }
  drawTimeAxis(ctx, padL, padT + pH, pW, trial.tMax);
}

function drawFFRaster(trial) {
  const cv = document.getElementById("cvFF");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  const padL = 46, padR = 12, padT = 14, padB = 26;
  const pW = W - padL - padR, pH = H - padT - padB;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#0b1120";
  ctx.fillRect(0, 0, W, H);

  const xS = padL + (10 / trial.tMax) * pW;
  const xE = padL + (50 / trial.tMax) * pW;
  ctx.fillStyle = "rgba(56, 189, 248, 0.08)";
  ctx.fillRect(xS, padT, xE - xS, pH);

  // Shade ablated R-FF region
  const ffMask = makeFFMask(BASE.nff, state.ablation);
  const rowH = pH / 60;
  for (let i = 0; i < 60; i++) {
    if (ffMask[i] < 0.5) {
      ctx.fillStyle = "rgba(245, 158, 11, 0.14)";
      ctx.fillRect(padL, padT + i * rowH, pW, rowH + 0.5);
    }
  }
  // Divider between L FF and R FF
  ctx.strokeStyle = "#475569";
  ctx.beginPath();
  ctx.moveTo(padL, padT + pH / 2);
  ctx.lineTo(padL + pW, padT + pH / 2);
  ctx.stroke();

  // Plot spikes
  for (const [id, tsp] of trial.spkFF) {
    const px = padL + (tsp / trial.tMax) * pW;
    const py = padT + (id + 0.5) * rowH;
    ctx.fillStyle = id < 30 ? "#f87171" : "#60a5fa";
    ctx.fillRect(px - 1, py - 1.5, 2.2, Math.max(2.6, rowH));
  }

  ctx.fillStyle = "#fca5a5";
  ctx.font = "bold 11px sans-serif";
  ctx.textAlign = "right";
  ctx.fillText("L FF", padL - 6, padT + pH * 0.25);
  ctx.fillStyle = "#93c5fd";
  ctx.fillText("R FF", padL - 6, padT + pH * 0.75);
  drawTimeAxis(ctx, padL, padT + pH, pW, trial.tMax);
}

function drawMcellTraces(trial) {
  const cv = document.getElementById("cvMcell");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  const padL = 48, padR = 14, padT = 14, padB = 26;
  const pW = W - padL - padR, pH = H - padT - padB;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#0b1120";
  ctx.fillRect(0, 0, W, H);

  const xS = padL + (10 / trial.tMax) * pW;
  const xE = padL + (50 / trial.tMax) * pW;
  ctx.fillStyle = "rgba(56, 189, 248, 0.08)";
  ctx.fillRect(xS, padT, xE - xS, pH);

  const vMin = -84, vMax = 10;
  const yOf = (v) => padT + pH - ((v - vMin) / (vMax - vMin)) * pH;

  // Threshold line -61 mV
  ctx.strokeStyle = "#f59e0b";
  ctx.setLineDash([5, 4]);
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(padL, yOf(-61)); ctx.lineTo(padL + pW, yOf(-61));
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "#fbbf24";
  ctx.font = "10.5px sans-serif";
  ctx.textAlign = "right";
  ctx.fillText("Threshold -61 mV", padL + pW - 4, yOf(-61) - 4);

  // Y ticks
  ctx.fillStyle = "#94a3b8";
  ctx.textAlign = "right";
  for (const mv of [-80, -60, -40, -20, 0]) {
    ctx.fillText(mv + "", padL - 6, yOf(mv) + 3);
  }

  function plotM(arr, spikes, color) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.1;
    ctx.beginPath();
    for (let k = 0; k < arr.length; k++) {
      const px = padL + (k * trial.dtRec / trial.tMax) * pW;
      const py = yOf(arr[k]);
      if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke();
    // Draw crisp vertical spike sticks up to 0 mV
    for (const tsp of spikes) {
      const px = padL + (tsp / trial.tMax) * pW;
      ctx.beginPath();
      ctx.moveTo(px, yOf(-61));
      ctx.lineTo(px, yOf(2));
      ctx.stroke();
    }
  }
  plotM(trial.recML, trial.spkML, "#ef4444");
  plotM(trial.recMR, trial.spkMR, "#3b82f6");
  drawTimeAxis(ctx, padL, padT + pH, pW, trial.tMax);

  // Outcome banner
  const hL = trial.latL !== null, hR = trial.latR !== null;
  let badgeHtml = `<span class="badge badge-N">NEITHER FIRED (No Escape)</span>`;
  if (hL && !hR) badgeHtml = `<span class="badge badge-L">LEFT M WINS (Clean Right Escape)</span>`;
  else if (!hL && hR) badgeHtml = `<span class="badge badge-R">RIGHT M WINS (Clean Left Escape)</span>`;
  else if (hL && hR) badgeHtml = `<span class="badge badge-B">BOTH M FIRED (Ambiguous / Fail!)</span>`;
  const latStr = `LM: ${hL ? trial.latL.toFixed(2)+' ms' : '—'}  |  RM: ${hR ? trial.latR.toFixed(2)+' ms' : '—'}`;
  document.getElementById("outcomeBanner").innerHTML = `${badgeHtml}<span style="font-variant-numeric:tabular-nums;color:#cbd5e1;">${latStr}</span>`;
}

function drawTimeAxis(ctx, x0, y0, pW, tMax) {
  ctx.strokeStyle = "#475569";
  ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x0 + pW, y0); ctx.stroke();
  ctx.fillStyle = "#94a3b8";
  ctx.font = "10.5px sans-serif";
  ctx.textAlign = "center";
  for (let t = 0; t <= tMax; t += 10) {
    const px = x0 + (t / tMax) * pW;
    ctx.fillText(t + " ms", px, y0 + 15);
  }
}

function updateLiveTracesAndView() {
  const trial = simulateSingleTrialJS(state.LC, state.RC, state);
  drawCircuitSVG(trial);
  draw2DMap("cvDecision", "decision");
  draw2DMap("cvLatency", "latency");
  updateStatsBar();
  drawCochleaTraces(trial);
  drawFFRaster(trial);
  drawMcellTraces(trial);
}

function applyPreset(id) {
  const p = PRECOMPUTED.presets.find(x => x.id === id);
  if (!p) return;
  state.presetId = id;
  state.g_ipsiFF_M = p.params.g_ipsiFF_M;
  state.contra_ipsi_ratio = p.params.contra_ipsi_ratio;
  state.g_contraFF_FF = p.params.g_contraFF_FF;
  state.ablation = p.params.ablation;
  state.LC = p.default_L;
  state.RC = p.default_R;
  state.gridStim = PRECOMPUTED.stim;
  state.gridDecision = p.decision;
  state.gridLatency = p.latency;
  state.gridIsCustom = false;
  state.gridStale = false;

  syncControls();
  document.getElementById("presetDesc").textContent = p.desc;
  document.getElementById("gridStatus").textContent = "Exact 25×25";
  document.getElementById("gridStatus").style.color = "var(--ok)";
  document.querySelectorAll(".preset-btn").forEach(b => b.classList.toggle("active", b.dataset.id === id));

  if (state.predictMode) {
    document.getElementById("curtainDecision").classList.add("visible");
    document.getElementById("curtainLatency").classList.add("visible");
  }
  updateLiveTracesAndView();
}

function syncControls() {
  document.getElementById("slLC").value = state.LC;
  document.getElementById("valLC").textContent = state.LC.toFixed(2) + " nA";
  document.getElementById("slRC").value = state.RC;
  document.getElementById("valRC").textContent = state.RC.toFixed(2) + " nA";
  document.getElementById("slIpsi").value = state.g_ipsiFF_M;
  document.getElementById("valIpsi").textContent = state.g_ipsiFF_M.toFixed(0) + " nS";
  document.getElementById("slRatio").value = state.contra_ipsi_ratio;
  document.getElementById("valRatio").textContent = state.contra_ipsi_ratio.toFixed(1) + "×";
  document.getElementById("slMut").value = state.g_contraFF_FF;
  document.getElementById("valMut").textContent = state.g_contraFF_FF.toFixed(0) + " nS";
  document.getElementById("selAbl").value = state.ablation;
}

function markCustomParams() {
  state.presetId = null;
  state.gridStale = true;
  document.querySelectorAll(".preset-btn").forEach(b => b.classList.remove("active"));
  document.getElementById("presetDesc").textContent = "Custom parameter combination. Single-trial traces below update immediately; click 'Recompute 2D Map' (top right) to refresh the 2D maps.";
  document.getElementById("gridStatus").textContent = "Click 'Recompute 2D Map'";
  document.getElementById("gridStatus").style.color = "var(--warn)";
  updateLiveTracesAndView();
}

function revealCurtains() {
  document.getElementById("curtainDecision").classList.remove("visible");
  document.getElementById("curtainLatency").classList.remove("visible");
}

function handleMapClick(ev) {
  const cv = ev.currentTarget;
  const rect = cv.getBoundingClientRect();
  const sx = (ev.clientX - rect.left) * (cv.width / rect.width);
  const sy = (ev.clientY - rect.top) * (cv.height / rect.height);
  const padL = 44, padB = 38, padT = 14, padR = 14;
  const plotW = cv.width - padL - padR, plotH = cv.height - padT - padB;
  let lVal = ((sx - padL) / plotW) * 1.2;
  let rVal = (1 - (sy - padT) / plotH) * 1.2;
  lVal = Math.max(0, Math.min(1.2, Math.round(lVal * 20) / 20));
  rVal = Math.max(0, Math.min(1.2, Math.round(rVal * 20) / 20));
  state.LC = lVal;
  state.RC = rVal;
  syncControls();
  updateLiveTracesAndView();
}

// Wire UI
const listEl = document.getElementById("presetList");
for (const p of PRECOMPUTED.presets) {
  const btn = document.createElement("button");
  btn.className = "preset-btn";
  btn.dataset.id = p.id;
  btn.textContent = p.label;
  btn.onclick = () => applyPreset(p.id);
  listEl.appendChild(btn);
}

document.getElementById("slLC").oninput = (e) => { state.LC = parseFloat(e.target.value); syncControls(); updateLiveTracesAndView(); };
document.getElementById("slRC").oninput = (e) => { state.RC = parseFloat(e.target.value); syncControls(); updateLiveTracesAndView(); };
document.getElementById("slIpsi").oninput = (e) => { state.g_ipsiFF_M = parseFloat(e.target.value); syncControls(); markCustomParams(); };
document.getElementById("slRatio").oninput = (e) => { state.contra_ipsi_ratio = parseFloat(e.target.value); syncControls(); markCustomParams(); };
document.getElementById("slMut").oninput = (e) => { state.g_contraFF_FF = parseFloat(e.target.value); syncControls(); markCustomParams(); };
document.getElementById("selAbl").onchange = (e) => { state.ablation = e.target.value; syncControls(); markCustomParams(); };

document.getElementById("cvDecision").addEventListener("click", handleMapClick);
document.getElementById("cvLatency").addEventListener("click", handleMapClick);

document.getElementById("btnPredictMode").onclick = () => {
  state.predictMode = !state.predictMode;
  const b = document.getElementById("btnPredictMode");
  b.textContent = `Predict-First Curtain: ${state.predictMode ? "ON" : "OFF"}`;
  if (!state.predictMode) revealCurtains();
};

document.getElementById("btnRecompute").onclick = () => {
  const statusEl = document.getElementById("gridStatus");
  statusEl.textContent = "Computing 17×17...";
  statusEl.style.color = "var(--accent)";
  setTimeout(() => {
    const res = computeCustomGridJS(state, 17);
    state.gridStim = res.stim;
    state.gridDecision = res.decision;
    state.gridLatency = res.latency;
    state.gridIsCustom = true;
    state.gridStale = false;
    statusEl.textContent = "Custom 17×17";
    statusEl.style.color = "var(--ok)";
    updateLiveTracesAndView();
  }, 20);
};

// Initial boot
applyPreset("intact");
</script>
</body>
</html>
"""


def main():
    payload = compute_preset_payload()
    html = HTML_TEMPLATE.replace("__PRECOMPUTED_JSON__", json.dumps(payload, separators=(",", ":")))
    with open("index.html", "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Wrote index.html ({len(html):,} bytes)")


if __name__ == "__main__":
    main()
