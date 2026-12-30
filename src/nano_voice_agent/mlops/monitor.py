"""Zero-dependency live local training monitor (stdlib `http.server` + inline SVG dashboard)."""

from __future__ import annotations

import argparse
import json
import socket
import sys
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nano_voice_agent.training.common.metrics_log import list_runs, load_run
from nano_voice_agent.config import RUNS_DIR

DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ettin Training Monitor</title>
<style>
  :root {
    --bg: #0d1117;
    --surface: #161b22;
    --surface-2: #1c222b;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #58a6ff;
    --green: #3fb950;
    --red: #f85149;
    --amber: #d29922;
    --radius: 10px;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    font-size: 13px;
    line-height: 1.45;
  }
  .topbar {
    position: sticky;
    top: 0;
    z-index: 20;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 12px 18px;
    padding: 12px 20px;
    background: rgba(22, 27, 34, 0.94);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border);
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 8px;
    font-weight: 700;
    font-size: 15px;
    letter-spacing: -0.01em;
    white-space: nowrap;
  }
  .brand-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: var(--accent);
    box-shadow: 0 0 10px rgba(88, 166, 255, 0.65);
  }
  .control {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .control label {
    color: var(--muted);
    font-size: 12px;
    white-space: nowrap;
  }
  select {
    background: var(--surface-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 10px;
    font-size: 12px;
    min-width: 220px;
    max-width: 360px;
    outline: none;
  }
  select:focus { border-color: var(--accent); }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    border: 1px solid var(--border);
    background: var(--surface-2);
    color: var(--muted);
  }
  .pill .dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: currentColor;
  }
  .pill.running {
    color: var(--green);
    border-color: rgba(63, 185, 80, 0.45);
    background: rgba(63, 185, 80, 0.12);
  }
  .pill.running .dot { animation: pulse 1.4s ease-in-out infinite; }
  .pill.done {
    color: var(--accent);
    border-color: rgba(88, 166, 255, 0.45);
    background: rgba(88, 166, 255, 0.12);
  }
  .pill.failed {
    color: var(--red);
    border-color: rgba(248, 81, 73, 0.45);
    background: rgba(248, 81, 73, 0.12);
  }
  @keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.35; transform: scale(0.8); }
  }
  .stat-chip {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 4px 10px;
    border-radius: 6px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    font-variant-numeric: tabular-nums;
    color: var(--muted);
    font-size: 12px;
  }
  .stat-chip strong { color: var(--text); font-weight: 600; }
  .spacer { flex: 1 1 auto; }
  .slider-wrap {
    display: flex;
    align-items: center;
    gap: 8px;
    white-space: nowrap;
  }
  input[type="range"] {
    width: 110px;
    accent-color: var(--accent);
    cursor: pointer;
  }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-variant-numeric: tabular-nums; }
  main {
    max-width: 1480px;
    margin: 0 auto;
    padding: 18px 20px 32px;
  }
  .kpi-row {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(158px, 1fr));
    gap: 10px;
    margin-bottom: 16px;
  }
  .kpi {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    gap: 3px;
  }
  .kpi-label {
    font-size: 11px;
    color: var(--muted);
    display: flex;
    align-items: center;
    gap: 6px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .kpi-swatch {
    width: 8px;
    height: 8px;
    border-radius: 2px;
    flex: none;
  }
  .kpi-val {
    font-size: 19px;
    font-weight: 700;
    letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums;
  }
  .kpi-sub {
    font-size: 11px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  .charts-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
  }
  .chart-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 14px 16px 12px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    position: relative;
  }
  .chart-card.wide { grid-column: 1 / -1; }
  .chart-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .chart-title {
    font-size: 14px;
    font-weight: 600;
  }
  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: 6px 12px;
  }
  .legend-item {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 11px;
    color: var(--text);
    cursor: pointer;
    user-select: none;
    padding: 2px 6px;
    border-radius: 5px;
    transition: opacity 0.15s, background 0.15s;
  }
  .legend-item:hover { background: var(--surface-2); }
  .legend-item.hidden { opacity: 0.35; text-decoration: line-through; }
  .legend-line {
    width: 12px;
    height: 3px;
    border-radius: 2px;
  }
  .svg-wrap {
    position: relative;
    width: 100%;
    height: 290px;
  }
  .chart-card.compact .svg-wrap { height: 220px; }
  svg.chart-svg {
    width: 100%;
    height: 100%;
    display: block;
    overflow: visible;
  }
  .empty-chart {
    height: 100%;
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--muted);
    font-size: 13px;
    border: 1px dashed var(--border);
    border-radius: 8px;
  }
  .tooltip {
    position: fixed;
    pointer-events: none;
    z-index: 50;
    background: rgba(13, 17, 23, 0.96);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
    font-size: 12px;
    min-width: 165px;
    display: none;
  }
  .tooltip-hdr {
    font-weight: 600;
    color: var(--text);
    border-bottom: 1px solid var(--border);
    padding-bottom: 4px;
    margin-bottom: 5px;
    font-variant-numeric: tabular-nums;
  }
  .tooltip-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 1px 0;
  }
  .tooltip-name {
    display: flex;
    align-items: center;
    gap: 6px;
    color: var(--muted);
  }
  .config-card {
    margin-top: 16px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 12px 16px;
  }
  .config-title {
    font-size: 12px;
    font-weight: 600;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 8px;
  }
  .config-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }
  .cfg-tag {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 3px 8px;
    font-size: 11px;
    color: var(--muted);
  }
  .cfg-tag strong { color: var(--text); font-weight: 600; }
  .banner {
    background: var(--surface);
    border: 1px dashed var(--border);
    border-radius: var(--radius);
    padding: 36px 20px;
    text-align: center;
    color: var(--muted);
    margin-bottom: 16px;
  }
  .banner code {
    color: var(--text);
    background: var(--surface-2);
    padding: 2px 6px;
    border-radius: 4px;
  }
  @media (max-width: 960px) {
    .charts-grid { grid-template-columns: 1fr; }
    .chart-card.wide { grid-column: auto; }
  }
</style>
</head>
<body>
<header class="topbar">
  <div class="brand"><span class="brand-dot"></span>Ettin Training Monitor</div>
  <div class="control">
    <label for="run-select">Run</label>
    <select id="run-select">
      <option value="__latest__">Latest (auto)</option>
    </select>
  </div>
  <span id="status-pill" class="pill"><span class="dot"></span><span id="status-text">idle</span></span>
  <span class="stat-chip">Step <strong id="stat-step" class="mono">—</strong></span>
  <span class="stat-chip">Epoch <strong id="stat-epoch" class="mono">—</strong></span>
  <span class="stat-chip">Elapsed <strong id="stat-elapsed" class="mono">—</strong></span>
  <div class="spacer"></div>
  <div class="slider-wrap">
    <label for="smooth-slider" style="color:var(--muted);font-size:12px;">EMA Smooth</label>
    <input id="smooth-slider" type="range" min="0" max="0.95" step="0.05" value="0.60">
    <span id="smooth-val" class="mono" style="width:34px;text-align:right;font-size:12px;">0.60</span>
  </div>
</header>

<main>
  <div id="empty-banner" class="banner" style="display:none;">
    Waiting for training runs in <code>data/runs/</code>… start training with <code>python scripts/train.py --local ...</code> and this dashboard will attach automatically.
  </div>
  <section id="kpi-row" class="kpi-row"></section>
  <section class="charts-grid">
    <div class="chart-card" id="card-loss">
      <div class="chart-header">
        <span class="chart-title">Loss</span>
        <div class="legend" id="legend-loss"></div>
      </div>
      <div class="svg-wrap" id="chart-loss"></div>
    </div>
    <div class="chart-card" id="card-acc">
      <div class="chart-header">
        <span class="chart-title">Accuracy &amp; Quality</span>
        <div class="legend" id="legend-acc"></div>
      </div>
      <div class="svg-wrap" id="chart-acc"></div>
    </div>
    <div class="chart-card" id="card-ppl">
      <div class="chart-header">
        <span class="chart-title">Perplexity</span>
        <div class="legend" id="legend-ppl"></div>
      </div>
      <div class="svg-wrap" id="chart-ppl"></div>
    </div>
    <div class="chart-card" id="card-lr">
      <div class="chart-header">
        <span class="chart-title">Learning Rate</span>
        <div class="legend" id="legend-lr"></div>
      </div>
      <div class="svg-wrap" id="chart-lr"></div>
    </div>
  </section>
  <section id="config-card" class="config-card" style="display:none;">
    <div class="config-title">Run Configuration</div>
    <div id="config-tags" class="config-tags"></div>
  </section>
</main>

<div id="tooltip" class="tooltip"></div>

<script>
(() => {
  // Chart metric definitions and color palette.
  const LOSS_SERIES = [
    { key: 'train/loss', label: 'train/loss', color: '#58a6ff', smoothable: true },
    { key: 'train/epoch_loss', label: 'train/epoch_loss', color: '#a371f7' },
    { key: 'val/loss', label: 'val/loss', color: '#f78166' },
    { key: 'test/loss', label: 'test/loss', color: '#3fb950', dashed: true },
  ];

  const ACC_SERIES = [
    // Streaming metrics
    { key: 'val/gate_accuracy', label: 'gate_acc', color: '#58a6ff' },
    { key: 'val/action_f1', label: 'action_f1', color: '#3fb950' },
    { key: 'val/entity_accuracy', label: 'entity_acc', color: '#d2a8ff' },
    { key: 'val/prop_exact_accuracy', label: 'prop_exact', color: '#ffa657' },
    { key: 'val/delta_suppress_accuracy', label: 'delta_suppress', color: '#79c0ff' },
    { key: 'val/boundary_fpr', label: 'boundary_fpr', color: '#f85149', dashed: true },
    { key: 'val/wait_fpr', label: 'wait_fpr', color: '#ff7b72', dashed: true },
    // Harness metrics (full names + short aliases)
    { key: 'val/decision_accuracy', label: 'decision_acc', color: '#58a6ff' },
    { key: 'val/decision_acc', label: 'decision_acc', color: '#58a6ff' },
    { key: 'val/exact_accuracy', label: 'exact_acc', color: '#3fb950' },
    { key: 'val/exact_acc', label: 'exact_acc', color: '#3fb950' },
    { key: 'val/plan_exact_accuracy', label: 'plan_exact', color: '#d2a8ff' },
    { key: 'val/plan_exact_acc', label: 'plan_exact', color: '#d2a8ff' },
    { key: 'val/step_exact_accuracy', label: 'step_exact', color: '#ffa657' },
  ];

  const PPL_SERIES = [
    { key: 'train/perplexity', fallbackLossKey: 'train/loss', label: 'train/ppl', color: '#58a6ff', smoothable: true },
    { key: 'train/epoch_perplexity', fallbackLossKey: 'train/epoch_loss', label: 'train/epoch_ppl', color: '#a371f7' },
    { key: 'val/perplexity', fallbackLossKey: 'val/loss', label: 'val/ppl', color: '#f78166' },
    { key: 'test/perplexity', fallbackLossKey: 'test/loss', label: 'test/ppl', color: '#3fb950', dashed: true },
    // Agentic SFT / DAgger / RL perplexity curves
    { key: 'set_state_sft/val_ppl', label: 'set_state val_ppl', color: '#58a6ff' },
    { key: 'set_state_sft/train_ppl', label: 'set_state train_ppl', color: '#79c0ff', dashed: true },
    { key: 'speak_state_sft/val_ppl', label: 'speak_state val_ppl', color: '#3fb950' },
    { key: 'speak_state_sft/train_ppl', label: 'speak_state train_ppl', color: '#56d364', dashed: true },
    { key: 'stepper_sft/val_ppl', label: 'stepper val_ppl', color: '#d2a8ff' },
    { key: 'stepper_sft/train_ppl', label: 'stepper train_ppl', color: '#bc8cff', dashed: true },
    { key: 'stepper_dagger/val_ppl', label: 'dagger val_ppl', color: '#ffa657' },
    { key: 'set_state_dagger/val_ppl', label: 'set_dagger val_ppl', color: '#f78166' },
    { key: 'rl/perplexity', fallbackLossKey: 'rl/entropy', label: 'rl policy ppl', color: '#e3b341' },
  ];

  const LR_SERIES = [
    { key: 'train/lr', label: 'train/lr', color: '#e3b341' },
  ];

  // Dashboard state persisted across 1.5s polling ticks.
  const state = {
    selectedMode: '__latest__',
    activeRunId: null,
    runs: [],
    meta: null,
    rows: [],
    smooth: 0.60,
    hiddenKeys: new Set(),
  };

  const els = {
    select: document.getElementById('run-select'),
    pill: document.getElementById('status-pill'),
    statusText: document.getElementById('status-text'),
    statStep: document.getElementById('stat-step'),
    statEpoch: document.getElementById('stat-epoch'),
    statElapsed: document.getElementById('stat-elapsed'),
    slider: document.getElementById('smooth-slider'),
    smoothVal: document.getElementById('smooth-val'),
    banner: document.getElementById('empty-banner'),
    kpiRow: document.getElementById('kpi-row'),
    configCard: document.getElementById('config-card'),
    configTags: document.getElementById('config-tags'),
    tooltip: document.getElementById('tooltip'),
  };

  function escHtml(str) {
    return String(str).replace(/[&<>"']/g, c => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
    }[c]));
  }

  function fmtNum(v, mode) {
    if (v === null || v === undefined || !Number.isFinite(v)) return '—';
    if (mode === 'pct') return (v * 100).toFixed(2) + '%';
    if (mode === 'lr') return v === 0 ? '0' : v.toExponential(2);
    if (mode === 'ppl') {
      if (v >= 100) return v.toFixed(1);
      if (v >= 10) return v.toFixed(2);
      return v.toFixed(3);
    }
    if (Math.abs(v) >= 100) return v.toFixed(1);
    if (Math.abs(v) >= 1) return v.toFixed(4);
    return v.toFixed(4);
  }

  function fmtAxisTick(v, mode) {
    if (mode === 'pct') return Math.round(v * 100) + '%';
    if (mode === 'lr') return v === 0 ? '0' : v.toExponential(1);
    if (mode === 'ppl') {
      if (v >= 100) return v.toFixed(0);
      if (v >= 10) return v.toFixed(1);
      return v.toFixed(2);
    }
    if (Math.abs(v) >= 100) return v.toFixed(0);
    if (Math.abs(v) >= 10) return v.toFixed(1);
    if (Math.abs(v) >= 1) return v.toFixed(2);
    return v.toFixed(3);
  }

  function fmtDuration(seconds) {
    if (!Number.isFinite(seconds) || seconds < 0) return '—';
    const s = Math.floor(seconds);
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const rem = s % 60;
    if (h > 0) return `${h}h ${String(m).padStart(2, '0')}m ${String(rem).padStart(2, '0')}s`;
    if (m > 0) return `${m}m ${String(rem).padStart(2, '0')}s`;
    return `${rem}s`;
  }

  function applyEma(points, alpha) {
    if (!alpha || alpha <= 0 || points.length <= 1) return points;
    let acc = points[0].y;
    return points.map((p, idx) => {
      acc = idx === 0 ? p.y : alpha * acc + (1 - alpha) * p.y;
      return { x: p.x, y: acc, epoch: p.epoch, rawY: p.y };
    });
  }

  function extractSeries(rows, defs) {
    const out = [];
    for (const def of defs) {
      const pts = [];
      for (const r of rows) {
        const m = r.metrics || {};
        const v = m[def.key];
        if (typeof v === 'number' && Number.isFinite(v)) {
          pts.push({ x: Number(r.step), y: v, epoch: typeof m.epoch === 'number' ? m.epoch : null });
        }
      }
      if (pts.length > 0) {
        out.push({ ...def, points: pts });
      }
    }
    return out;
  }

  function extractPplSeries(rows, defs) {
    // Prefer exact logged perplexity; fall back to exp(loss) for historical runs without explicit PPL keys.
    const out = [];
    for (const def of defs) {
      const exactPts = [];
      for (const r of rows) {
        const m = r.metrics || {};
        const v = m[def.key];
        if (typeof v === 'number' && Number.isFinite(v) && v >= 1) {
          exactPts.push({ x: Number(r.step), y: v, epoch: typeof m.epoch === 'number' ? m.epoch : null });
        }
      }
      if (exactPts.length > 0) {
        out.push({ ...def, points: exactPts });
        continue;
      }
      if (def.fallbackLossKey) {
        const estPts = [];
        for (const r of rows) {
          const m = r.metrics || {};
          const lv = m[def.fallbackLossKey];
          if (typeof lv === 'number' && Number.isFinite(lv) && lv >= 0) {
            estPts.push({
              x: Number(r.step),
              y: Math.exp(Math.min(20, lv)),
              epoch: typeof m.epoch === 'number' ? m.epoch : null,
            });
          }
        }
        if (estPts.length > 0) {
          out.push({ ...def, label: `${def.label} (est)`, points: estPts });
        }
      }
    }
    return out;
  }

  function renderTopBar() {
    // Rebuild run selector while preserving user choice (Latest auto-follow vs pinned run).
    const prevVal = state.selectedMode;
    const opts = ['<option value="__latest__">Latest (auto)</option>'];
    for (const r of state.runs) {
      const tag = r.status ? `[${r.status}]` : '';
      const stepInfo = r.latest_step !== null && r.latest_step !== undefined ? ` · step ${r.latest_step}` : '';
      opts.push(`<option value="${escHtml(r.run_id)}">${escHtml(r.run_name || r.run_id)} ${escHtml(tag)}${escHtml(stepInfo)}</option>`);
    }
    els.select.innerHTML = opts.join('');
    if (prevVal === '__latest__' || state.runs.some(r => r.run_id === prevVal)) {
      els.select.value = prevVal;
    } else {
      state.selectedMode = '__latest__';
      els.select.value = '__latest__';
    }

    const meta = state.meta;
    const rows = state.rows;
    if (!meta) {
      els.pill.className = 'pill';
      els.statusText.textContent = 'idle';
      els.statStep.textContent = '—';
      els.statEpoch.textContent = '—';
      els.statElapsed.textContent = '—';
      els.banner.style.display = 'block';
      els.configCard.style.display = 'none';
      return;
    }

    els.banner.style.display = 'none';
    const status = String(meta.status || 'unknown').toLowerCase();
    els.pill.className = 'pill ' + (status === 'running' || status === 'done' || status === 'failed' ? status : '');
    els.statusText.textContent = status;

    const lastRow = rows.length ? rows[rows.length - 1] : null;
    els.statStep.textContent = lastRow ? String(lastRow.step) : '0';

    let latestEpoch = null;
    for (let i = rows.length - 1; i >= 0; i--) {
      if (typeof rows[i].metrics?.epoch === 'number') {
        latestEpoch = rows[i].metrics.epoch;
        break;
      }
    }
    const totalEpochs = meta.config && typeof meta.config.epochs === 'number' ? meta.config.epochs : null;
    if (latestEpoch !== null) {
      els.statEpoch.textContent = totalEpochs ? `${latestEpoch.toFixed(2)} / ${totalEpochs}` : latestEpoch.toFixed(2);
    } else {
      els.statEpoch.textContent = '—';
    }

    updateElapsed();

    // Render run config chips.
    const cfg = meta.config || {};
    const cfgKeys = Object.keys(cfg);
    if (cfgKeys.length > 0) {
      els.configCard.style.display = 'block';
      els.configTags.innerHTML = cfgKeys.map(k => (
        `<span class="cfg-tag">${escHtml(k)}: <strong class="mono">${escHtml(cfg[k])}</strong></span>`
      )).join('');
    } else {
      els.configCard.style.display = 'none';
    }
  }

  function updateElapsed() {
    const meta = state.meta;
    if (!meta || typeof meta.started_ts !== 'number') {
      els.statElapsed.textContent = '—';
      return;
    }
    const endTs = typeof meta.finished_ts === 'number' ? meta.finished_ts : Date.now() / 1000;
    els.statElapsed.textContent = fmtDuration(Math.max(0, endTs - meta.started_ts));
  }

  function renderKpis() {
    const rows = state.rows;
    if (!rows.length) {
      els.kpiRow.innerHTML = '';
      return;
    }

    // Collect latest and best values across all logged metrics.
    const latest = {};
    let bestValLoss = Infinity;
    let bestValPpl = Infinity;
    for (const r of rows) {
      const m = r.metrics || {};
      for (const [k, v] of Object.entries(m)) {
        if (typeof v === 'number' && Number.isFinite(v)) {
          latest[k] = { val: v, step: r.step };
          if (k === 'val/loss' && v < bestValLoss) bestValLoss = v;
          if (k === 'val/perplexity' && v >= 1 && v < bestValPpl) bestValPpl = v;
        }
      }
    }

    // Derive fallback exp(loss) perplexity KPIs for older runs without explicit perplexity keys.
    const trainPplEst = !('train/perplexity' in latest) && 'train/loss' in latest && latest['train/loss'].val >= 0;
    const valPplEst = !('val/perplexity' in latest) && 'val/loss' in latest && latest['val/loss'].val >= 0;
    if (trainPplEst) {
      latest['train/perplexity'] = { val: Math.exp(Math.min(20, latest['train/loss'].val)), step: latest['train/loss'].step };
    }
    if (valPplEst) {
      latest['val/perplexity'] = { val: Math.exp(Math.min(20, latest['val/loss'].val)), step: latest['val/loss'].step };
      if (Number.isFinite(bestValLoss) && bestValLoss >= 0) bestValPpl = Math.exp(Math.min(20, bestValLoss));
    }

    const kpiDefs = [
      { key: 'train/loss', label: 'Train Loss', mode: 'num', color: '#58a6ff' },
      { key: 'val/loss', label: 'Val Loss', mode: 'num', color: '#f78166', sub: Number.isFinite(bestValLoss) ? `best ${fmtNum(bestValLoss, 'num')}` : null },
      { key: 'train/perplexity', label: trainPplEst ? 'Train PPL (est)' : 'Train Perplexity', mode: 'ppl', color: '#58a6ff' },
      { key: 'val/perplexity', label: valPplEst ? 'Val PPL (est)' : 'Val Perplexity', mode: 'ppl', color: '#f78166', sub: Number.isFinite(bestValPpl) ? `best ${fmtNum(bestValPpl, 'ppl')}` : null },
      { key: 'val/gate_accuracy', label: 'Gate Accuracy', mode: 'pct', color: '#58a6ff' },
      { key: 'val/action_f1', label: 'Action F1', mode: 'pct', color: '#3fb950' },
      { key: 'val/entity_accuracy', label: 'Entity Accuracy', mode: 'pct', color: '#d2a8ff' },
      { key: 'val/prop_exact_accuracy', label: 'Prop Exact', mode: 'pct', color: '#ffa657' },
      { key: 'val/boundary_fpr', label: 'Boundary FPR', mode: 'pct', color: '#f85149' },
      { key: 'val/decision_accuracy', label: 'Decision Acc', mode: 'pct', color: '#58a6ff' },
      { key: 'val/decision_acc', label: 'Decision Acc', mode: 'pct', color: '#58a6ff' },
      { key: 'val/exact_accuracy', label: 'Exact Acc', mode: 'pct', color: '#3fb950' },
      { key: 'val/exact_acc', label: 'Exact Acc', mode: 'pct', color: '#3fb950' },
      { key: 'val/plan_exact_accuracy', label: 'Plan Exact', mode: 'pct', color: '#d2a8ff' },
      { key: 'val/plan_exact_acc', label: 'Plan Exact', mode: 'pct', color: '#d2a8ff' },
      { key: 'train/lr', label: 'Learning Rate', mode: 'lr', color: '#e3b341' },
    ];

    const cards = [];
    for (const d of kpiDefs) {
      if (!(d.key in latest)) continue;
      const item = latest[d.key];
      const subText = d.sub ? `${d.sub} · step ${item.step}` : `step ${item.step}`;
      cards.push(
        `<div class="kpi">
          <div class="kpi-label"><span class="kpi-swatch" style="background:${d.color}"></span>${escHtml(d.label)}</div>
          <div class="kpi-val mono">${escHtml(fmtNum(item.val, d.mode))}</div>
          <div class="kpi-sub">${escHtml(subText)}</div>
        </div>`
      );
    }
    els.kpiRow.innerHTML = cards.join('');
  }

  function renderChart(containerId, legendId, seriesList, opts) {
    const wrap = document.getElementById(containerId);
    const legend = document.getElementById(legendId);
    const mode = opts.mode || 'num';

    // Render interactive legend pills for toggling individual curves.
    legend.innerHTML = seriesList.map(s => {
      const hidden = state.hiddenKeys.has(s.key);
      return `<span class="legend-item${hidden ? ' hidden' : ''}" data-key="${escHtml(s.key)}">
        <span class="legend-line" style="background:${s.color}"></span>${escHtml(s.label)}
      </span>`;
    }).join('');
    legend.querySelectorAll('.legend-item').forEach(node => {
      node.onclick = () => {
        const key = node.getAttribute('data-key');
        if (state.hiddenKeys.has(key)) state.hiddenKeys.delete(key);
        else state.hiddenKeys.add(key);
        renderAllCharts();
      };
    });

    const visible = seriesList.filter(s => !state.hiddenKeys.has(s.key));
    if (visible.length === 0) {
      wrap.innerHTML = `<div class="empty-chart">${seriesList.length ? 'All series hidden — click legend to show' : 'Waiting for metrics…'}</div>`;
      return;
    }

    // Prepare display points (applying EMA to smoothable series while preserving raw ghost trace).
    const prepared = visible.map(s => {
      const smoothed = s.smoothable && state.smooth > 0 ? applyEma(s.points, state.smooth) : s.points;
      return { ...s, drawPts: smoothed, showRawGhost: Boolean(s.smoothable && state.smooth > 0 && s.points.length > 1) };
    });

    // Compute auto-scaled X and Y domain bounds with safe fallbacks for 1-point or flat series.
    let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
    for (const s of prepared) {
      for (const p of s.points) {
        if (p.x < xMin) xMin = p.x;
        if (p.x > xMax) xMax = p.x;
        if (p.y < yMin) yMin = p.y;
        if (p.y > yMax) yMax = p.y;
      }
      for (const p of s.drawPts) {
        if (p.y < yMin) yMin = p.y;
        if (p.y > yMax) yMax = p.y;
      }
    }
    if (xMin === xMax) {
      xMin = Math.max(0, xMin - 1);
      xMax = xMax + 1;
    }
    if (mode === 'pct') {
      yMin = Math.max(0, Math.min(yMin, 0.95) - 0.04);
      yMax = Math.min(1, Math.max(yMax, 0.05) + 0.04);
      if (yMax - yMin < 0.1) {
        yMin = Math.max(0, yMin - 0.05);
        yMax = Math.min(1, yMax + 0.05);
      }
    } else if (yMin === yMax) {
      const pad = Math.abs(yMin) > 0 ? Math.abs(yMin) * 0.15 : 1.0;
      yMin = opts.floorOne ? Math.max(1, yMin - pad) : Math.max(0, yMin - pad);
      yMax = yMax + pad;
    } else {
      const pad = (yMax - yMin) * 0.08;
      if (opts.floorOne) yMin = Math.max(1, yMin - pad);
      else yMin = opts.floorZero ? Math.max(0, yMin - pad) : yMin - pad;
      yMax = yMax + pad;
    }

    const W = Math.max(360, wrap.clientWidth || 600);
    const H = Math.max(180, wrap.clientHeight || 260);
    const padL = mode === 'lr' ? 62 : 52;
    const padR = 16;
    const padT = 10;
    const padB = 28;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const sx = x => padL + ((x - xMin) / (xMax - xMin)) * plotW;
    const sy = y => padT + (1 - (y - yMin) / (yMax - yMin)) * plotH;

    // Build gridlines and axis tick labels.
    const yTicks = 5;
    const xTicks = Math.min(6, Math.max(2, Math.floor(plotW / 95)));
    let gridSvg = '';
    for (let i = 0; i <= yTicks; i++) {
      const v = yMin + ((yMax - yMin) * i) / yTicks;
      const y = sy(v);
      gridSvg += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#21262d" stroke-width="1"/>`;
      gridSvg += `<text x="${padL - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="#8b949e" font-size="11" class="mono">${escHtml(fmtAxisTick(v, mode))}</text>`;
    }
    for (let i = 0; i <= xTicks; i++) {
      const v = xMin + ((xMax - xMin) * i) / xTicks;
      const x = sx(v);
      gridSvg += `<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${H - padB}" stroke="#21262d" stroke-width="1"/>`;
      gridSvg += `<text x="${x.toFixed(1)}" y="${H - 8}" text-anchor="middle" fill="#8b949e" font-size="11" class="mono">${Math.round(v)}</text>`;
    }

    // Build SVG paths and sparse-point markers.
    let seriesSvg = '';
    for (const s of prepared) {
      if (s.showRawGhost) {
        const dRaw = s.points.map((p, idx) => `${idx === 0 ? 'M' : 'L'}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(' ');
        seriesSvg += `<path d="${dRaw}" fill="none" stroke="${s.color}" stroke-width="1.2" stroke-opacity="0.25"/>`;
      }
      if (s.drawPts.length > 1) {
        const d = s.drawPts.map((p, idx) => `${idx === 0 ? 'M' : 'L'}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(' ');
        const dash = s.dashed ? ' stroke-dasharray="5 4"' : '';
        seriesSvg += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"${dash}/>`;
      }
      if (s.drawPts.length <= 24) {
        for (const p of s.drawPts) {
          seriesSvg += `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="3" fill="${s.color}" stroke="#0d1117" stroke-width="1"/>`;
        }
      }
    }

    wrap.innerHTML = `
      <svg class="chart-svg" viewBox="0 0 ${W} ${H}">
        ${gridSvg}
        <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="#30363d" stroke-width="1"/>
        <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#30363d" stroke-width="1"/>
        ${seriesSvg}
        <g class="hover-layer" style="display:none;">
          <line class="crosshair" x1="0" y1="${padT}" x2="0" y2="${H - padB}" stroke="#8b949e" stroke-width="1" stroke-dasharray="3 3"/>
          <g class="hover-dots"></g>
        </g>
        <rect class="hit-area" x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="transparent" style="cursor:crosshair;"/>
      </svg>
    `;

    // Attach interactive hover crosshair and nearest-point tooltip.
    const svg = wrap.querySelector('svg');
    const hit = svg.querySelector('.hit-area');
    const hoverLayer = svg.querySelector('.hover-layer');
    const crosshair = svg.querySelector('.crosshair');
    const hoverDots = svg.querySelector('.hover-dots');

    hit.addEventListener('mousemove', evt => {
      const rect = svg.getBoundingClientRect();
      const mouseX = ((evt.clientX - rect.left) / rect.width) * W;
      const clampedX = Math.max(padL, Math.min(W - padR, mouseX));
      const targetStep = xMin + ((clampedX - padL) / plotW) * (xMax - xMin);

      // Find nearest point per series to hovered X step.
      const matched = [];
      let anchorX = clampedX;
      let anchorStep = Math.round(targetStep);
      let anchorEpoch = null;
      let bestDist = Infinity;

      for (const s of prepared) {
        let best = null;
        let dMin = Infinity;
        for (const p of s.drawPts) {
          const d = Math.abs(p.x - targetStep);
          if (d < dMin) { dMin = d; best = p; }
        }
        if (best) {
          matched.push({ series: s, pt: best });
          if (dMin < bestDist) {
            bestDist = dMin;
            anchorX = sx(best.x);
            anchorStep = best.x;
            anchorEpoch = best.epoch;
          }
        }
      }

      if (!matched.length) return;
      hoverLayer.style.display = '';
      crosshair.setAttribute('x1', anchorX.toFixed(1));
      crosshair.setAttribute('x2', anchorX.toFixed(1));
      hoverDots.innerHTML = matched.map(({ series, pt }) => (
        `<circle cx="${sx(pt.x).toFixed(1)}" cy="${sy(pt.y).toFixed(1)}" r="4.5" fill="${series.color}" stroke="#0d1117" stroke-width="1.5"/>`
      )).join('');

      const epLabel = anchorEpoch !== null ? ` · ep ${anchorEpoch.toFixed(2)}` : '';
      const rowsHtml = matched.map(({ series, pt }) => {
        const valStr = fmtNum(pt.y, mode);
        const rawNote = pt.rawY !== undefined ? ` <span style="color:#8b949e">(raw ${fmtNum(pt.rawY, mode)})</span>` : '';
        return `<div class="tooltip-row">
          <span class="tooltip-name"><span class="kpi-swatch" style="background:${series.color}"></span>${escHtml(series.label)}</span>
          <span class="mono">${escHtml(valStr)}${rawNote}</span>
        </div>`;
      }).join('');
      els.tooltip.innerHTML = `<div class="tooltip-hdr">Step ${escHtml(anchorStep)}${escHtml(epLabel)}</div>${rowsHtml}`;
      els.tooltip.style.display = 'block';

      const tw = els.tooltip.offsetWidth || 180;
      const th = els.tooltip.offsetHeight || 90;
      const left = evt.clientX + 14 + tw > window.innerWidth ? evt.clientX - tw - 14 : evt.clientX + 14;
      const top = evt.clientY + 14 + th > window.innerHeight ? evt.clientY - th - 14 : evt.clientY + 14;
      els.tooltip.style.left = Math.max(8, left) + 'px';
      els.tooltip.style.top = Math.max(8, top) + 'px';
    });

    hit.addEventListener('mouseleave', () => {
      hoverLayer.style.display = 'none';
      els.tooltip.style.display = 'none';
    });
  }

  function renderAllCharts() {
    renderChart('chart-loss', 'legend-loss', extractSeries(state.rows, LOSS_SERIES), { mode: 'num', floorZero: true });
    renderChart('chart-acc', 'legend-acc', extractSeries(state.rows, ACC_SERIES), { mode: 'pct', floorZero: true });
    renderChart('chart-ppl', 'legend-ppl', extractPplSeries(state.rows, PPL_SERIES), { mode: 'ppl', floorOne: true });
    renderChart('chart-lr', 'legend-lr', extractSeries(state.rows, LR_SERIES), { mode: 'lr', floorZero: true });
  }

  async function poll() {
    try {
      const runsRes = await fetch('/api/runs', { cache: 'no-store' });
      if (!runsRes.ok) return;
      const runsData = await runsRes.json();
      state.runs = Array.isArray(runsData.runs) ? runsData.runs : [];

      let targetId = null;
      if (state.selectedMode === '__latest__') {
        targetId = state.runs.length ? state.runs[0].run_id : null;
      } else if (state.runs.some(r => r.run_id === state.selectedMode)) {
        targetId = state.selectedMode;
      } else {
        targetId = state.runs.length ? state.runs[0].run_id : null;
      }
      state.activeRunId = targetId;

      if (targetId) {
        const runRes = await fetch('/api/runs/' + encodeURIComponent(targetId), { cache: 'no-store' });
        if (runRes.ok) {
          const runData = await runRes.json();
          state.meta = runData.meta || null;
          state.rows = Array.isArray(runData.rows) ? runData.rows : [];
        }
      } else {
        state.meta = null;
        state.rows = [];
      }

      renderTopBar();
      renderKpis();
      renderAllCharts();
    } catch (_err) {
      // Transient fetch failure while server restarts; retry on next poll tick.
    }
  }

  els.select.addEventListener('change', () => {
    state.selectedMode = els.select.value;
    poll();
  });

  els.slider.addEventListener('input', () => {
    state.smooth = parseFloat(els.slider.value) || 0;
    els.smoothVal.textContent = state.smooth.toFixed(2);
    renderAllCharts();
  });

  window.addEventListener('resize', () => renderAllCharts());

  poll();
  setInterval(poll, 1500);
  setInterval(updateElapsed, 1000);
})();
</script>
</body>
</html>
"""


def _resolve_run_dir(runs_dir: Path, run_id: str) -> Path | None:
    """Resolve `run_id` safely inside `runs_dir`, rejecting traversal or missing directories."""
    if not run_id or '/' in run_id or '\\' in run_id or run_id in ('.', '..'):
        return None
    base = Path(runs_dir).resolve()
    candidate = (base / run_id).resolve()
    try:
        candidate.relative_to(base)
    except ValueError:
        return None
    return candidate if candidate.is_dir() else None


def make_handler(runs_dir: Path) -> type[BaseHTTPRequestHandler]:
    """Create an HTTP request handler bound to `runs_dir`."""
    resolved_runs_dir = Path(runs_dir)

    class MonitorHandler(BaseHTTPRequestHandler):
        """Serve the single-page dashboard HTML and JSON run metrics endpoints."""

        def log_message(self, format: str, *args: Any) -> None:
            # Suppress noisy 1.5s polling access logs in stdout.
            return

        def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            data = json.dumps(payload, allow_nan=False).encode('utf-8')
            self._send_bytes(status, 'application/json; charset=utf-8', data)

        def do_GET(self) -> None:
            """Route `/`, `/api/runs`, and `/api/runs/<run_id>` requests."""
            path = urlparse(self.path).path

            # 1. Serve single-page HTML dashboard.
            if path in ('/', '/index.html'):
                self._send_bytes(HTTPStatus.OK, 'text/html; charset=utf-8', DASHBOARD_HTML.encode('utf-8'))
                return

            # 2. List available training runs newest-first.
            if path == '/api/runs':
                self._send_json(HTTPStatus.OK, {'runs': list_runs(resolved_runs_dir)})
                return

            # 3. Return metadata + parsed JSONL rows for a specific run.
            if path.startswith('/api/runs/'):
                run_id = unquote(path[len('/api/runs/'):])
                run_dir = _resolve_run_dir(resolved_runs_dir, run_id)
                if run_dir is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {'error': f'Run not found: {run_id}'})
                    return
                self._send_json(HTTPStatus.OK, load_run(run_dir))
                return

            self._send_json(HTTPStatus.NOT_FOUND, {'error': f'Unknown route: {path}'})

    return MonitorHandler


def _detect_lan_ip() -> str | None:
    """Return the primary outbound LAN IPv4 address without sending packets."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(('192.0.2.1', 80))
            ip = sock.getsockname()[0]
            return ip if ip and not ip.startswith('127.') else None
    except OSError:
        return None


def create_server(
    runs_dir: Path = RUNS_DIR,
    *,
    host: str = '0.0.0.0',
    port: int = 8765,
) -> ThreadingHTTPServer:
    """Create a configured `ThreadingHTTPServer` serving `runs_dir`."""
    return ThreadingHTTPServer((host, port), make_handler(runs_dir))


def main(argv: list[str] | None = None) -> None:
    """Parse CLI arguments and launch the local/LAN training monitor server."""
    parser = argparse.ArgumentParser(description='Live training monitor for ettin runs')
    parser.add_argument('--runs-dir', default=str(RUNS_DIR), help='Directory containing training run folders')
    parser.add_argument('--host', default='0.0.0.0', help='Host interface to bind (default: 0.0.0.0 for LAN access)')
    parser.add_argument('--port', type=int, default=8765, help='Port to listen on')
    parser.add_argument('--open', action='store_true', help='Open the dashboard in a new browser tab')
    args = parser.parse_args(argv)

    runs_dir = Path(args.runs_dir)
    server = create_server(runs_dir, host=args.host, port=args.port)
    bound_host, bound_port = server.server_address[:2]

    # Format clickable local and LAN URLs when bound to all interfaces.
    if bound_host in ('0.0.0.0', ''):
        lan_ip = _detect_lan_ip()
        local_url = f'http://127.0.0.1:{bound_port}'
        urls = f'{local_url} | LAN: http://{lan_ip}:{bound_port}' if lan_ip else local_url
    else:
        local_url = f'http://{bound_host}:{bound_port}'
        urls = local_url
    print(f'Ettin training monitor running at {urls} (watching {runs_dir.resolve()})', flush=True)
    if args.open:
        webbrowser.open_new_tab(local_url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nShutting down monitor.', flush=True)
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
