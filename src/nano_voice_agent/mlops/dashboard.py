"""Stand-alone CSP-safe Training Dashboard UI and live log telemetry for `nano-voice-agent`.

Serves a dark-mode single-page dashboard matching the Voice Harness aesthetic (zero inline
`<script>` tags and zero inline `onclick=` handlers so it works seamlessly behind Home
Assistant's strict `script-src 'self'` reverse proxy as well as directly on LAN).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import time
from typing import Any

from nano_voice_agent.config import DATA_DIR, REPO_ROOT
from nano_voice_agent.mlops.gpu_env import probe_gpu_status
from nano_voice_agent.training.common.metrics_log import list_runs, load_run

_SAFE_INGRESS_RE = re.compile(r'^/[A-Za-z0-9/_-]+$')

# Regex parsers for CLI training progress lines emitted by Cascade / Agentic / Trigger scripts.
_CASCADE_ENTITY_RE = re.compile(
    r'^\[cascade-entity\]\s+ep\s+(\d+)/(\d+)\s+train_loss=([0-9.]+)\s+val_exact@0\.5=([0-9.]+)\s+val_recall@6=([0-9.]+)(?:\s+scale=([0-9.]+))?'
)
_CASCADE_RERANK_RE = re.compile(
    r'^\[cascade-reranker\]\s+ep\s+(\d+)/(\d+)\s+train_loss=([0-9.]+)\s+val_exact@0\.5=([0-9.]+)'
)
_CASCADE_ACTION_RE = re.compile(
    r'^\[cascade-action\]\s+ep\s+(\d+)/(\d+)\s+train_loss=([0-9.]+)\s+val_exact=([0-9.]+)\s+sq_acc=([0-9.]+)\s+val_ppl=([0-9.]+)'
)
_SPEAK_STATE_RE = re.compile(
    r'^\[(?:speak_state|readout)[^\]]*\]\s+(?:ep|epoch)\s+(\d+)/(\d+).*?loss[=:]([0-9.]+).*?(?:val_exact|exact)[=:]([0-9.]+)',
    re.IGNORECASE,
)
_CALIBRATED_RE = re.compile(
    r'^\[(cascade-entity|cascade-reranker|cascade-action)\]\s+calibrated\s+val_exact=([0-9.]+)'
)
_DATASET_SUMMARY_RE = re.compile(r'^\[cascade\]\s+dataset summary:\s*(\{.*\})\s*$')

_GPU_CACHE: dict[str, Any] = {'ts': 0.0, 'data': None}
_GPU_CACHE_TTL_SEC = 15.0


def safe_ingress_base(raw_header: str | None) -> str:
    """Validate an incoming `X-Ingress-Path` header and return a trailing-slash `<base href>` path."""
    raw = (raw_header or '').strip()
    if not raw or '..' in raw.split('/') or not _SAFE_INGRESS_RE.match(raw):
        return '/'
    return raw.rstrip('/') + '/'


def render_dashboard_html(ingress_path: str | None = None) -> str:
    """Return the standalone HTML shell with a safe `<base href>` for direct or HA-proxied access."""
    base = safe_ingress_base(ingress_path)
    return DASHBOARD_HTML.replace('__BASE_HREF__', base)


def _cached_gpu_status(
    *,
    python_exe: Path | None = None,
    prefer_subprocess: bool = True,
) -> dict[str, Any]:
    """Return cached GPU status via isolated subprocess probing so the HTTP server stays low-RAM."""
    now = time.monotonic()
    if _GPU_CACHE['data'] is not None and (now - float(_GPU_CACHE['ts'])) < _GPU_CACHE_TTL_SEC:
        return dict(_GPU_CACHE['data'])
    try:
        data = probe_gpu_status(python_exe=python_exe, prefer_subprocess=prefer_subprocess)
    except Exception as exc:
        data = {'cuda_available': False, 'error': str(exc)}
    _GPU_CACHE['ts'] = now
    _GPU_CACHE['data'] = data
    return dict(data)


def parse_training_logs(log_paths: Sequence[Path], *, tail_lines: int = 80) -> dict[str, Any]:
    """Parse stdout training logs into structured per-stage epoch histories, active stage, and tail lines."""
    stages: dict[str, dict[str, Any]] = {}
    dataset_summary: dict[str, Any] | None = None
    all_lines: list[str] = []
    latest_mtime = 0.0
    active_log_name = ''

    for path in log_paths:
        if not path.is_file():
            continue
        try:
            st = path.stat()
            if st.st_mtime >= latest_mtime:
                latest_mtime = st.st_mtime
                active_log_name = path.name
            raw_lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
        except OSError:
            continue

        for raw in raw_lines:
            line = raw.strip()
            if not line:
                continue
            # Skip tqdm carriage-return progress spam from HuggingFace weight loading.
            if 'Loading weights:' in line and '\r' in raw:
                continue
            all_lines.append(line)

            if (m := _DATASET_SUMMARY_RE.match(line)) is not None:
                try:
                    dataset_summary = json.loads(m.group(1))
                except json.JSONDecodeError:
                    pass
                continue

            if (m := _CASCADE_ENTITY_RE.match(line)) is not None:
                ep, total = int(m.group(1)), int(m.group(2))
                s = stages.setdefault('cascade-entity', {'id': 'cascade-entity', 'label': 'Stage 2A · Entity Bi-Encoder (32M)', 'epochs': [], 'total_epochs': total})
                s['total_epochs'] = total
                s['epochs'].append({
                    'epoch': ep,
                    'train_loss': float(m.group(3)),
                    'val_exact': float(m.group(4)),
                    'val_recall_at_6': float(m.group(5)),
                    'scale': float(m.group(6)) if m.group(6) else None,
                })
                continue

            if (m := _CASCADE_RERANK_RE.match(line)) is not None:
                ep, total = int(m.group(1)), int(m.group(2))
                s = stages.setdefault('cascade-reranker', {'id': 'cascade-reranker', 'label': 'Stage 2B · Top-K Reranker (32M)', 'epochs': [], 'total_epochs': total})
                s['total_epochs'] = total
                s['epochs'].append({
                    'epoch': ep,
                    'train_loss': float(m.group(3)),
                    'val_exact': float(m.group(4)),
                })
                continue

            if (m := _CASCADE_ACTION_RE.match(line)) is not None:
                ep, total = int(m.group(1)), int(m.group(2))
                s = stages.setdefault('cascade-action', {'id': 'cascade-action', 'label': 'Stage 3 · ActionSelector (32M)', 'epochs': [], 'total_epochs': total})
                s['total_epochs'] = total
                s['epochs'].append({
                    'epoch': ep,
                    'train_loss': float(m.group(3)),
                    'val_exact': float(m.group(4)),
                    'status_query_acc': float(m.group(5)),
                    'val_ppl': float(m.group(6)),
                })
                continue

            if (m := _SPEAK_STATE_RE.match(line)) is not None:
                ep, total = int(m.group(1)), int(m.group(2))
                s = stages.setdefault('readout-selector', {'id': 'readout-selector', 'label': 'Shared · ReadoutSelector (17M)', 'epochs': [], 'total_epochs': total})
                s['total_epochs'] = total
                s['epochs'].append({
                    'epoch': ep,
                    'train_loss': float(m.group(3)),
                    'val_exact': float(m.group(4)),
                })
                continue

            if (m := _CALIBRATED_RE.match(line)) is not None:
                sid = m.group(1)
                if sid in stages:
                    stages[sid]['calibrated_val_exact'] = float(m.group(2))
                    stages[sid]['status'] = 'done'

    # Derive live status for each stage and identify whichever stage is actively training.
    now_ts = time.time()
    is_recent = latest_mtime > 0.0 and (now_ts - latest_mtime) < 420.0
    ordered_stages: list[dict[str, Any]] = []
    active_stage_id: str | None = None
    for sid, st in stages.items():
        eps = st['epochs']
        latest_ep = eps[-1] if eps else None
        done = st.get('status') == 'done' or (latest_ep is not None and latest_ep['epoch'] >= st['total_epochs'])
        status = 'done' if done else ('running' if is_recent else 'stopped')
        if status == 'running':
            active_stage_id = sid
        ordered_stages.append({
            'id': sid,
            'label': st['label'],
            'status': status,
            'current_epoch': latest_ep['epoch'] if latest_ep else 0,
            'total_epochs': st['total_epochs'],
            'latest': latest_ep,
            'best_val_exact': max((e['val_exact'] for e in eps), default=None),
            'calibrated_val_exact': st.get('calibrated_val_exact'),
            'epochs': eps,
        })

    return {
        'active': bool(active_stage_id) or is_recent,
        'active_stage_id': active_stage_id,
        'active_log': active_log_name,
        'last_update_age_sec': round(max(0.0, now_ts - latest_mtime), 1) if latest_mtime > 0 else None,
        'dataset': dataset_summary,
        'stages': ordered_stages,
        'log_tail': all_lines[-max(10, int(tail_lines)) :],
    }


def _scan_artifacts(repo_root: Path) -> dict[str, Any]:
    """Scan local checkpoints and exported ONNX bundles for quick dashboard inventory cards."""
    ckpt_dir = repo_root / DATA_DIR.name / 'checkpoints'
    exp_dir = repo_root / DATA_DIR.name / 'exported'

    checkpoints: list[dict[str, Any]] = []
    if ckpt_dir.is_dir():
        for p in sorted(ckpt_dir.rglob('*.pt'), key=lambda x: x.stat().st_mtime, reverse=True):
            st = p.stat()
            checkpoints.append({
                'path': p.relative_to(ckpt_dir).as_posix(),
                'size_mb': round(st.st_size / (1024 * 1024), 1),
                'updated_at': datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
            })

    exported: list[dict[str, Any]] = []
    if exp_dir.is_dir():
        for meta_p in sorted(exp_dir.rglob('meta.json')):
            bdir = meta_p.parent
            try:
                meta = json.loads(meta_p.read_text(encoding='utf-8'))
            except (OSError, json.JSONDecodeError):
                meta = {}
            card_p = bdir / 'model_card.json'
            card = {}
            if card_p.is_file():
                try:
                    card = json.loads(card_p.read_text(encoding='utf-8'))
                except (OSError, json.JSONDecodeError):
                    card = {}
            total_mb = round(sum(f.stat().st_size for f in bdir.rglob('*') if f.is_file()) / (1024 * 1024), 1)
            exported.append({
                'path': bdir.relative_to(exp_dir).as_posix(),
                'arch': meta.get('arch', bdir.name),
                'base': meta.get('base', ''),
                'size_mb': total_mb,
                'accuracy': (card.get('metrics') or {}).get('accuracy'),
                'parity_max_diff': (card.get('runtime') or {}).get('onnx_parity_max_diff') or meta.get('onnx_parity_max_diff'),
            })

    return {'checkpoints': checkpoints[:24], 'exported': exported}


def collect_live_training_snapshot(
    repo_root: Path,
    watch_logs: Sequence[Path] = (),
    *,
    python_exe: Path | None = None,
    gpu_lock: dict[str, Any] | None = None,
    idle_timeout_sec: float | None = None,
    idle_remaining_sec: float | None = None,
) -> dict[str, Any]:
    """Assemble live GPU, watched-log progress, LocalMetricsLogger runs, and checkpoint inventory."""
    # Allow runtime log list override via `NVA_LIVE_LOGS` (pathsep-separated).
    resolved_logs: list[Path] = list(watch_logs)
    env_logs = os.environ.get('NVA_LIVE_LOGS', '').strip()
    if env_logs:
        for raw in env_logs.split(os.pathsep):
            p = Path(raw.strip())
            if p.is_file() and p not in resolved_logs:
                resolved_logs.append(p)

    # Also auto-attach the most recent MLOps worker stdout.log when no explicit log was supplied.
    if not resolved_logs:
        jobs_root = repo_root / DATA_DIR.name / 'training_service' / 'jobs'
        if jobs_root.is_dir():
            candidates = sorted(
                (p for p in jobs_root.glob('*/stdout.log') if p.is_file()),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if candidates:
                resolved_logs.append(candidates[0])

    runs_dir = repo_root / DATA_DIR.name / 'runs'
    recent_runs = []
    for r in list_runs(runs_dir)[:10]:
        rid = str(r.get('run_id') or '')
        loaded = load_run(runs_dir / rid) if rid else {'rows': []}
        rows = loaded.get('rows') or []
        recent_runs.append({
            **r,
            'n_rows': len(rows),
            'latest_row': rows[-1] if rows else None,
        })

    return {
        'ok': True,
        'checked_at': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'gpu': _cached_gpu_status(python_exe=python_exe),
        'gpu_lock': gpu_lock,
        'idle_timeout_sec': idle_timeout_sec,
        'idle_remaining_sec': idle_remaining_sec,
        'live_log': parse_training_logs(resolved_logs),
        'runs': recent_runs,
        'artifacts': _scan_artifacts(repo_root),
    }


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<base href="__BASE_HREF__" />
<title>Nano Voice Agent · Training</title>
<link rel="stylesheet" href="./styles.css" />
<script src="./app.js" defer></script>
</head>
<body>
  <div class="shell">
    <header class="topbar">
      <div class="brand">
        <div class="brand-icon" aria-hidden="true">N</div>
        <div class="brand-text">
          <h1>Nano Voice Agent · Training</h1>
          <div class="subline">
            <span>Stand-alone MLOps &amp; Live GPU Telemetry</span>
            <span class="sep">·</span>
            <span id="subHost">Workstation</span>
          </div>
        </div>
      </div>
      <div class="status-pills">
        <div class="pill" id="gpuPill"><span class="dot"></span><span id="gpuPillText">Probing GPU…</span></div>
        <div class="pill" id="livePill"><span class="dot"></span><span id="livePillText">Checking runs…</span></div>
        <button class="btn danger" id="stopServerBtn" type="button" hidden>Stop Server</button>
        <button class="btn sec" id="refreshBtn" type="button">Refresh</button>
      </div>
    </header>

    <section class="card" id="liveSection">
      <div class="card-head">
        <div>
          <h2>Live Training Progress</h2>
          <p class="muted" id="liveSubtitle">Tracking active GPU runs and local epoch telemetry.</p>
        </div>
        <div class="pill-row" id="datasetChips"></div>
      </div>
      <div class="stage-grid" id="liveStageCards"></div>
      <div class="charts-grid" id="liveCharts"></div>
      <details class="log-drawer" open>
        <summary>Live Training Log Tail <span class="muted" id="logMeta"></span></summary>
        <pre class="log-pre" id="logTail">Waiting for live training output…</pre>
      </details>
    </section>

    <section class="card">
      <div class="card-head">
        <div>
          <h2>MLOps Pipeline DAG</h2>
          <p class="muted">Inspect snapshot staleness and trigger local pipeline runs per architecture track.</p>
        </div>
        <div class="track-tabs" id="trackTabs" role="tablist">
          <button class="tab active" type="button" data-track="cascade">3-Stage Cascade</button>
          <button class="tab" type="button" data-track="agentic">Agentic Loop</button>
          <button class="tab" type="button" data-track="trigger">TriggerGate</button>
        </div>
      </div>
      <div class="dag-grid" id="dagStages"></div>
      <div class="dag-actions">
        <span class="muted" id="dagRec">Loading pipeline state…</span>
        <button class="btn primary" id="triggerTrackBtn" type="button">Run Stale Stages</button>
      </div>
    </section>

    <div class="two-col">
      <section class="card">
        <div class="card-head">
          <h2>Saved Checkpoints</h2>
          <span class="badge" id="ckptCount">0</span>
        </div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Checkpoint</th><th class="num">Size</th><th>Updated</th></tr></thead>
            <tbody id="ckptBody"></tbody>
          </table>
        </div>
      </section>

      <section class="card">
        <div class="card-head">
          <h2>Exported ONNX Bundles</h2>
          <span class="badge" id="expCount">0</span>
        </div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Bundle</th><th>Backbone</th><th class="num">Size</th><th class="num">Metric</th></tr></thead>
            <tbody id="expBody"></tbody>
          </table>
        </div>
      </section>
    </div>
  </div>
</body>
</html>
"""

DASHBOARD_CSS = """
:root {
  --bg: #111318;
  --card: #1e2028;
  --card-2: #252834;
  --border: rgba(255, 255, 255, 0.09);
  --border-strong: rgba(255, 255, 255, 0.16);
  --text: #f3f4f6;
  --muted: #9ca3af;
  --primary: #3b82f6;
  --cyan: #22d3ee;
  --good: #34d399;
  --warn: #fbbf24;
  --bad: #f87171;
  --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: Inter, system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif;
  font-size: 13.5px;
  line-height: 1.45;
}
.shell {
  max-width: 1360px;
  margin: 0 auto;
  padding: 18px 22px 48px;
  display: flex;
  flex-direction: column;
  gap: 16px;
}
.topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  flex-wrap: wrap;
}
.brand { display: flex; align-items: center; gap: 12px; }
.brand-icon {
  width: 40px; height: 40px; border-radius: 13px;
  background: linear-gradient(135deg, #3b82f6, #22d3ee);
  color: #0b1120; font-weight: 800; font-size: 18px;
  display: grid; place-items: center; flex: none;
  box-shadow: 0 6px 20px rgba(59, 130, 246, 0.25);
}
h1 { margin: 0; font-size: 20px; font-weight: 700; letter-spacing: -0.015em; }
h2 { margin: 0; font-size: 15px; font-weight: 700; letter-spacing: -0.01em; }
.subline { font-size: 12.5px; color: var(--muted); display: flex; gap: 6px; margin-top: 2px; }
.muted { color: var(--muted); font-size: 12.5px; margin: 2px 0 0; }
.status-pills { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.pill {
  display: inline-flex; align-items: center; gap: 7px; height: 34px; padding: 0 12px;
  border-radius: 11px; border: 1px solid var(--border-strong); background: rgba(255,255,255,0.05);
  color: var(--muted); font-size: 12.5px; font-weight: 600;
}
.pill.good { background: rgba(52,211,153,0.12); border-color: rgba(52,211,153,0.35); color: #6ee7b7; }
.pill.cyan { background: rgba(34,211,238,0.12); border-color: rgba(34,211,238,0.35); color: #a5f3fc; }
.pill.warn { background: rgba(251,191,36,0.12); border-color: rgba(251,191,36,0.35); color: #fde68a; }
.pill.bad  { background: rgba(248,113,113,0.12); border-color: rgba(248,113,113,0.35); color: #fca5a5; }
.dot { width: 8px; height: 8px; border-radius: 50%; background: currentColor; }
.dot.pulse { animation: pulse 1.6s ease-in-out infinite; }
@keyframes pulse { 0%, 100% { opacity: 1; transform: scale(1); } 50% { opacity: 0.45; transform: scale(0.85); } }
.btn {
  height: 34px; padding: 0 14px; border-radius: 10px; border: 1px solid var(--border-strong);
  background: var(--card-2); color: var(--text); font-weight: 600; font-size: 12.5px; cursor: pointer;
}
.btn:hover { filter: brightness(1.12); }
.btn.primary { background: var(--primary); border-color: var(--primary); color: #fff; }
.btn.danger { background: rgba(248,113,113,0.14); border-color: rgba(248,113,113,0.4); color: #fca5a5; }
.btn:disabled { opacity: 0.5; cursor: not-allowed; }
.card {
  background: var(--card); border: 1px solid var(--border); border-radius: 14px;
  padding: 16px 18px; display: flex; flex-direction: column; gap: 14px;
}
.card-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; flex-wrap: wrap; }
.pill-row { display: flex; flex-wrap: wrap; gap: 6px; }
.chip {
  font-size: 11.5px; padding: 3px 9px; border-radius: 999px;
  background: var(--card-2); border: 1px solid var(--border); color: var(--muted);
  font-variant-numeric: tabular-nums;
}
.badge {
  font-size: 11.5px; padding: 2px 8px; border-radius: 999px;
  background: rgba(59,130,246,0.16); color: #93c5fd; font-weight: 600;
}
.stage-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 12px; }
.stage-card {
  background: var(--card-2); border: 1px solid var(--border); border-radius: 12px;
  padding: 12px 14px; display: flex; flex-direction: column; gap: 8px;
}
.stage-card.running { border-color: rgba(34,211,238,0.45); box-shadow: inset 0 0 0 1px rgba(34,211,238,0.18); }
.stage-card.done { border-color: rgba(52,211,153,0.35); }
.stage-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.stage-title { font-weight: 650; font-size: 13px; }
.status-tag {
  font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em;
  padding: 2px 8px; border-radius: 999px; background: rgba(255,255,255,0.08); color: var(--muted);
}
.status-tag.running { background: rgba(34,211,238,0.16); color: #67e8f9; }
.status-tag.done { background: rgba(52,211,153,0.16); color: #6ee7b7; }
.status-tag.stale { background: rgba(251,191,36,0.16); color: #fde68a; }
.prog-track { height: 6px; border-radius: 999px; background: rgba(255,255,255,0.08); overflow: hidden; }
.prog-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #3b82f6, #22d3ee); transition: width 0.3s ease; }
.prog-fill.done { background: linear-gradient(90deg, #10b981, #34d399); }
.metrics-row { display: flex; flex-wrap: wrap; gap: 8px 14px; font-size: 12px; font-variant-numeric: tabular-nums; }
.metric-item span { color: var(--muted); margin-right: 4px; }
.metric-item strong { color: var(--text); }
.charts-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 12px; }
.chart-box {
  background: #171920; border: 1px solid var(--border); border-radius: 11px; padding: 10px 12px;
}
.chart-title { font-size: 12px; font-weight: 650; color: var(--muted); margin-bottom: 6px; display: flex; justify-content: space-between; }
.chart-svg { width: 100%; height: 132px; display: block; }
.log-drawer { background: #14161d; border: 1px solid var(--border); border-radius: 11px; padding: 10px 12px; }
.log-drawer summary { cursor: pointer; font-weight: 600; font-size: 12.5px; }
.log-pre {
  margin: 10px 0 0; max-height: 240px; overflow: auto; font-family: var(--mono);
  font-size: 11.5px; line-height: 1.48; color: #cbd5e1; white-space: pre-wrap; word-break: break-word;
}
.track-tabs {
  display: inline-flex; gap: 4px; padding: 4px; border-radius: 11px;
  background: #15171e; border: 1px solid var(--border);
}
.tab {
  border: 0; background: transparent; color: var(--muted); padding: 6px 12px;
  border-radius: 8px; font-size: 12.5px; font-weight: 600; cursor: pointer;
}
.tab.active { background: var(--primary); color: #fff; }
.dag-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 10px; }
.dag-node {
  background: var(--card-2); border: 1px solid var(--border); border-radius: 11px; padding: 11px 13px;
  display: flex; flex-direction: column; gap: 5px;
}
.dag-actions { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; }
.two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
@media (max-width: 900px) { .two-col { grid-template-columns: 1fr; } }
.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
th, td { padding: 7px 8px; border-bottom: 1px solid var(--border); text-align: left; }
th { font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
code { font-family: var(--mono); font-size: 11.5px; color: #93c5fd; }
"""

DASHBOARD_JS = """
(() => {
  'use strict';
  let activeTrack = 'cascade';
  let pollTimer = null;

  function esc(val) {
    return String(val ?? '').replace(/[&<>"']/g, (c) => (
      { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
    ));
  }

  function fmtPct(v) {
    if (typeof v !== 'number' || !Number.isFinite(v)) return '—';
    return `${(v * 100).toFixed(2)}%`;
  }

  function fmtNum(v, digits = 4) {
    if (typeof v !== 'number' || !Number.isFinite(v)) return '—';
    return v.toFixed(digits);
  }

  function apiUrl(path) {
    return `./${path.replace(/^\\/+/, '')}`;
  }

  async function fetchJson(path, opts) {
    const res = await fetch(apiUrl(path), opts);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
  }

  function renderSvgCurve(title, subtitle, series) {
    const W = 380;
    const H = 130;
    const padL = 36;
    const padR = 10;
    const padT = 10;
    const padB = 22;
    const allPts = series.flatMap((s) => s.points);
    if (!allPts.length) {
      return `<div class="chart-box"><div class="chart-title"><span>${esc(title)}</span><span>—</span></div><div class="muted">No points yet</div></div>`;
    }
    const maxX = Math.max(2, ...allPts.map((p) => p.x));
    const minY = Math.min(...allPts.map((p) => p.y));
    const maxY = Math.max(...allPts.map((p) => p.y));
    const spanY = Math.max(1e-4, maxY - minY);
    const xOf = (x) => padL + ((x - 1) / Math.max(1, maxX - 1)) * (W - padL - padR);
    const yOf = (y) => H - padB - ((y - minY) / spanY) * (H - padT - padB);

    const gridLines = [0, 0.5, 1].map((frac) => {
      const yv = minY + frac * spanY;
      const py = yOf(yv);
      return `<line x1="${padL}" y1="${py.toFixed(1)}" x2="${W - padR}" y2="${py.toFixed(1)}" stroke="rgba(255,255,255,0.08)" stroke-dasharray="3,3"/>`
        + `<text x="${padL - 4}" y="${(py + 3).toFixed(1)}" text-anchor="end" fill="#9ca3af" font-size="9.5">${yv.toFixed(2)}</text>`;
    }).join('');

    const paths = series.map((s) => {
      if (!s.points.length) return '';
      const d = s.points.map((p, i) => `${i === 0 ? 'M' : 'L'}${xOf(p.x).toFixed(1)},${yOf(p.y).toFixed(1)}`).join(' ');
      const last = s.points[s.points.length - 1];
      return `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>`
        + `<circle cx="${xOf(last.x).toFixed(1)}" cy="${yOf(last.y).toFixed(1)}" r="3.4" fill="${s.color}"/>`;
    }).join('');

    return `<div class="chart-box">
      <div class="chart-title"><span>${esc(title)}</span><span>${esc(subtitle)}</span></div>
      <svg class="chart-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
        ${gridLines}
        ${paths}
        <text x="${padL}" y="${H - 5}" fill="#9ca3af" font-size="9.5">ep 1</text>
        <text x="${W - padR}" y="${H - 5}" text-anchor="end" fill="#9ca3af" font-size="9.5">ep ${maxX}</text>
      </svg>
    </div>`;
  }

  function renderLive(data) {
    const gpu = data.gpu || {};
    const gpuPill = document.getElementById('gpuPill');
    const gpuText = document.getElementById('gpuPillText');
    const firstDev = Array.isArray(gpu.devices) && gpu.devices.length ? gpu.devices[0] : null;
    const devName = gpu.device_name || (firstDev && firstDev.name) || (gpu.cuda_available ? 'GPU Ready' : 'CPU Mode');
    const vramInfo = firstDev && firstDev.vram_total_gb ? ` · ${firstDev.vram_free_gb ?? '?'} / ${firstDev.vram_total_gb} GB` : '';
    const idleSec = typeof data.idle_timeout_sec === 'number' && data.idle_timeout_sec > 0 ? data.idle_timeout_sec : 0;
    const idleTag = idleSec > 0 ? ` · auto-stop ${Math.max(1, Math.round(idleSec / 60))}m` : '';
    document.getElementById('subHost').textContent = `${devName}${vramInfo}${idleTag}`;
    const gpuLock = data.gpu_lock || null;
    if (gpuLock) {
      gpuPill.className = 'pill warn';
      gpuText.textContent = `GPU Busy (${gpuLock.job_id || 'locked'})`;
    } else if (gpu.cuda_available) {
      gpuPill.className = 'pill good';
      gpuText.textContent = `${devName}`;
    } else {
      gpuPill.className = 'pill warn';
      gpuText.textContent = 'CPU Only';
    }

    const stopBtn = document.getElementById('stopServerBtn');
    if (stopBtn) {
      stopBtn.hidden = !(idleSec > 0);
      stopBtn.disabled = Boolean(gpuLock || (data.live_log && data.live_log.active));
      stopBtn.title = stopBtn.disabled
        ? 'Cannot stop server while a GPU job is active'
        : 'Shut down workstation training server';
    }

    const live = data.live_log || {};
    const livePill = document.getElementById('livePill');
    const liveText = document.getElementById('livePillText');
    if (live.active) {
      livePill.className = 'pill cyan';
      livePill.querySelector('.dot').classList.add('pulse');
      liveText.textContent = live.active_stage_id ? `Training: ${live.active_stage_id}` : 'Training Active';
    } else {
      livePill.className = 'pill';
      livePill.querySelector('.dot').classList.remove('pulse');
      liveText.textContent = 'Idle';
    }

    // Dataset chips
    const ds = live.dataset || {};
    const chips = [];
    if (ds.catalog_entities) chips.push(`${ds.catalog_entities} entities`);
    if (ds.train_entity?.total) chips.push(`entity train ${ds.train_entity.total}`);
    if (ds.train_action?.total) chips.push(`action train ${ds.train_action.total}`);
    if (ds.val_entity?.total) chips.push(`val ${ds.val_entity.total} eps`);
    if (ds.test_entity?.total) chips.push(`test ${ds.test_entity.total} eps`);
    document.getElementById('datasetChips').innerHTML = chips.map((c) => `<span class="chip">${esc(c)}</span>`).join('');

    // Per-stage progress cards
    const stages = live.stages || [];
    const cardsEl = document.getElementById('liveStageCards');
    if (!stages.length) {
      cardsEl.innerHTML = '<div class="muted">No active CLI training logs detected yet. Trigger a pipeline stage below or launch training with live logging.</div>';
    } else {
      cardsEl.innerHTML = stages.map((s) => {
        const pct = Math.min(100, Math.round((s.current_epoch / Math.max(1, s.total_epochs)) * 100));
        const lat = s.latest || {};
        const metrics = [];
        if (lat.train_loss != null) metrics.push(`<div class="metric-item"><span>loss</span><strong>${fmtNum(lat.train_loss, 4)}</strong></div>`);
        if (s.calibrated_val_exact != null) {
          metrics.push(`<div class="metric-item"><span>cal exact</span><strong>${fmtPct(s.calibrated_val_exact)}</strong></div>`);
        } else if (lat.val_exact != null) {
          metrics.push(`<div class="metric-item"><span>val exact</span><strong>${fmtPct(lat.val_exact)}</strong></div>`);
        }
        if (lat.val_recall_at_6 != null) metrics.push(`<div class="metric-item"><span>recall@6</span><strong>${fmtPct(lat.val_recall_at_6)}</strong></div>`);
        if (lat.status_query_acc != null) metrics.push(`<div class="metric-item"><span>status acc</span><strong>${fmtPct(lat.status_query_acc)}</strong></div>`);
        if (lat.val_ppl != null) metrics.push(`<div class="metric-item"><span>ppl</span><strong>${fmtNum(lat.val_ppl, 3)}</strong></div>`);
        return `<div class="stage-card ${esc(s.status)}">
          <div class="stage-top">
            <span class="stage-title">${esc(s.label)}</span>
            <span class="status-tag ${esc(s.status)}">${esc(s.status)} · ${s.current_epoch}/${s.total_epochs}</span>
          </div>
          <div class="prog-track"><div class="prog-fill ${s.status === 'done' ? 'done' : ''}" style="width:${pct}%"></div></div>
          <div class="metrics-row">${metrics.join('')}</div>
        </div>`;
      }).join('');
    }

    // SVG curves for the active stage (or latest stage with epochs)
    const chartStages = stages.filter((s) => (s.epochs || []).length >= 1);
    const focusStage = chartStages.find((s) => s.status === 'running') || chartStages[chartStages.length - 1];
    const chartsEl = document.getElementById('liveCharts');
    if (focusStage) {
      const lossPts = focusStage.epochs.map((e) => ({ x: e.epoch, y: e.train_loss }));
      const accSeries = [
        { color: '#34d399', points: focusStage.epochs.map((e) => ({ x: e.epoch, y: e.val_exact })) },
      ];
      if (focusStage.epochs.some((e) => e.status_query_acc != null)) {
        accSeries.push({ color: '#22d3ee', points: focusStage.epochs.filter((e) => e.status_query_acc != null).map((e) => ({ x: e.epoch, y: e.status_query_acc })) });
      } else if (focusStage.epochs.some((e) => e.val_recall_at_6 != null)) {
        accSeries.push({ color: '#22d3ee', points: focusStage.epochs.filter((e) => e.val_recall_at_6 != null).map((e) => ({ x: e.epoch, y: e.val_recall_at_6 })) });
      }
      chartsEl.innerHTML =
        renderSvgCurve(`${focusStage.label} · Train Loss`, `ep ${focusStage.current_epoch}/${focusStage.total_epochs}`, [{ color: '#3b82f6', points: lossPts }])
        + renderSvgCurve(`${focusStage.label} · Validation Accuracy`, 'emerald=exact · cyan=aux', accSeries);
    } else {
      chartsEl.innerHTML = '';
    }

    // Log tail
    const age = live.last_update_age_sec != null ? `updated ${live.last_update_age_sec}s ago` : '';
    document.getElementById('logMeta').textContent = live.active_log ? `(${live.active_log} · ${age})` : '';
    const pre = document.getElementById('logTail');
    const tailText = (live.log_tail || []).join('\\n') || 'No live training log attached.';
    const atBottom = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 30;
    pre.textContent = tailText;
    if (atBottom) pre.scrollTop = pre.scrollHeight;

    // Artifacts
    const art = data.artifacts || {};
    const ckpts = art.checkpoints || [];
    document.getElementById('ckptCount').textContent = String(ckpts.length);
    document.getElementById('ckptBody').innerHTML = ckpts.length
      ? ckpts.map((c) => `<tr><td><code>${esc(c.path)}</code></td><td class="num">${c.size_mb.toFixed(1)} MB</td><td class="muted">${esc(c.updated_at.replace('T', ' ').replace('Z', ''))}</td></tr>`).join('')
      : '<tr><td colspan="3" class="muted">No checkpoints found.</td></tr>';

    const exps = art.exported || [];
    document.getElementById('expCount').textContent = String(exps.length);
    document.getElementById('expBody').innerHTML = exps.length
      ? exps.map((e) => `<tr><td><code>${esc(e.path)}</code></td><td class="muted">${esc(e.base || e.arch)}</td><td class="num">${e.size_mb.toFixed(1)} MB</td><td class="num">${e.accuracy != null ? fmtPct(e.accuracy) : '—'}</td></tr>`).join('')
      : '<tr><td colspan="4" class="muted">No exported ONNX bundles found.</td></tr>';
  }

  function renderPipeline(status) {
    const stages = status.stages || [];
    const el = document.getElementById('dagStages');
    el.innerHTML = stages.map((st) => {
      const stale = st.staleness?.stale;
      const latest = st.latest;
      const cls = latest && !stale ? 'done' : (stale ? 'stale' : '');
      const lbl = latest ? (stale ? 'stale' : 'fresh') : 'pending';
      return `<div class="dag-node">
        <div class="stage-top">
          <span class="stage-title">${st.order}. ${esc(st.label || st.stage_id)}</span>
          <span class="status-tag ${cls}">${esc(lbl)}</span>
        </div>
        <div class="muted">${esc(st.staleness?.delta_label || st.stage_id)}</div>
        ${latest ? `<div class="muted">snap: <code>${esc(latest.id)}</code></div>` : ''}
      </div>`;
    }).join('');
    const recs = status.recommended_actions || [];
    document.getElementById('dagRec').textContent = recs[0] || 'Pipeline ready.';
    const btn = document.getElementById('triggerTrackBtn');
    const lockInfo = status.gpu_lock || (status.gpu && status.gpu.lock) || null;
    btn.disabled = Boolean(status.active_run || lockInfo);
    btn.textContent = status.active_run
      ? `Running ${status.active_run.current_stage || ''}…`
      : lockInfo
        ? `GPU Busy (${lockInfo.job_id || 'locked'})`
        : `Run ${activeTrack} Track`;
    const stopBtn = document.getElementById('stopServerBtn');
    if (stopBtn && status.idle_timeout_sec > 0) {
      stopBtn.hidden = false;
      stopBtn.disabled = Boolean(status.active_run || lockInfo);
    }
  }

  async function refreshAll() {
    try {
      const [liveData, pipeData] = await Promise.all([
        fetchJson('api/live-training'),
        fetchJson(`api/pipeline/status?track=${encodeURIComponent(activeTrack)}`),
      ]);
      renderLive(liveData);
      renderPipeline(pipeData);
    } catch (err) {
      document.getElementById('livePill').className = 'pill bad';
      document.getElementById('livePillText').textContent = `Offline (${err.message})`;
    }
  }

  document.getElementById('refreshBtn').addEventListener('click', () => void refreshAll());
  const stopServerBtn = document.getElementById('stopServerBtn');
  if (stopServerBtn) {
    stopServerBtn.addEventListener('click', async () => {
      stopServerBtn.disabled = true;
      try {
        await fetchJson('api/pipeline/shutdown', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ force: false }),
        });
        document.getElementById('livePill').className = 'pill warn';
        document.getElementById('livePillText').textContent = 'Server stopped';
      } catch (err) {
        document.getElementById('dagRec').textContent = `Stop failed: ${err.message}`;
        stopServerBtn.disabled = false;
      }
    });
  }
  document.getElementById('trackTabs').addEventListener('click', (ev) => {
    const btn = ev.target.closest('button[data-track]');
    if (!btn) return;
    activeTrack = btn.getAttribute('data-track') || 'cascade';
    document.querySelectorAll('#trackTabs .tab').forEach((t) => t.classList.toggle('active', t === btn));
    void refreshAll();
  });
  document.getElementById('triggerTrackBtn').addEventListener('click', async () => {
    const btn = document.getElementById('triggerTrackBtn');
    btn.disabled = true;
    try {
      await fetchJson('api/pipeline/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ track: activeTrack }),
      });
      await refreshAll();
    } catch (err) {
      document.getElementById('dagRec').textContent = `Trigger failed: ${err.message}`;
      btn.disabled = false;
    }
  });

  void refreshAll();
  pollTimer = setInterval(() => {
    if (!document.hidden) void refreshAll();
  }, 4000);
})();
"""


def main(argv: list[str] | None = None) -> int:
    """Start the stand-alone `nano-voice-agent` Training Dashboard + MLOps API server."""
    from nano_voice_agent.mlops.api import serve_pipeline_api

    parser = argparse.ArgumentParser(description='Serve stand-alone nano-voice-agent Training Dashboard')
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--watch-log', action='append', default=[], help='Log file(s) to parse live epoch progress from')
    args = parser.parse_args(argv)

    if args.watch_log:
        os.environ['NVA_LIVE_LOGS'] = os.pathsep.join(str(Path(p).resolve()) for p in args.watch_log)

    serve_pipeline_api(host=args.host, port=args.port, idle_timeout_sec=None)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
