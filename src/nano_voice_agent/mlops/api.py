"""Zero-dependency workstation HTTP API serving the modular pipeline orchestrator for `voice-harness`."""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from nano_voice_agent.training.common.metrics_log import load_run as load_metric_run, read_run_meta
from nano_voice_agent.mlops.curate import DEFAULT_RUBRIC_PATH, apply_stage2, prepare_stage2
from nano_voice_agent.mlops.engine import PipelineEngine, default_engine
from nano_voice_agent.mlops.store import (
    DEFAULT_STORE_ROOT,
    StageStore,
    format_display_name,
    normalize_version_label,
    synthesize_legacy_test_eval,
    utc_now_iso,
)
from nano_voice_agent.training.common.model_cards import read_model_card
from nano_voice_agent.mlops.tracks.agentic import push_model_to_harness
from nano_voice_agent.mlops.jobs import TrainingService, _is_pid_alive, _tail_text
from nano_voice_agent.mlops.gpu_env import resolve_export_python

_STAGE_SNAPSHOTS_RE = re.compile(r'^/api/pipeline/stages/([^/]+)/snapshots$')
_STAGE_COMMITS_RE = re.compile(r'^/api/pipeline/stages/([^/]+)/commits$')
_SNAPSHOT_DETAIL_RE = re.compile(r'^/api/pipeline/snapshots/([^/]+)$')
_SNAPSHOT_PIN_RE = re.compile(r'^/api/pipeline/snapshots/([^/]+)/pin$')
_RUN_DETAIL_RE = re.compile(r'^/api/pipeline/runs/([^/]+)$')
_RUN_STOP_RE = re.compile(r'^/api/pipeline/runs/([^/]+)/stop$')
_JOB_DETAIL_RE = re.compile(r'^/api/pipeline/jobs/([^/]+)$')
_JOB_STOP_RE = re.compile(r'^/api/pipeline/jobs/([^/]+)/stop$')
_MODEL_NOTE_RE = re.compile(r'^/api/pipeline/models/([^/]+)/note$')
_MODEL_PUSH_RE = re.compile(r'^/api/pipeline/models/([^/]+)/push$')
_MODEL_ITEM_RE = re.compile(r'^/api/pipeline/models/([^/]+)$')
_COMBO_EVAL_STATUS_RE = re.compile(r'^/api/pipeline/models/eval-combo/([^/]+)$')

DEFAULT_HARNESS_URL = os.getenv('VOICE_HARNESS_URL', 'http://127.0.0.1:5006').strip()


def _resolve_stage_selector(engine: PipelineEngine, track_id: str, selector: Any) -> str | None:
    """Resolve a stage identifier from either its `stage_id` string or 1-based stage order number."""
    if selector is None or selector == '':
        return None
    track = engine.get_track(track_id)
    text = str(selector).strip()
    for st in track.stages:
        if st.stage_id == text:
            return st.stage_id
    try:
        num = int(text)
    except ValueError:
        num = None
    if num is not None:
        for st in track.stages:
            if st.order == num:
                return st.stage_id
    # Allow short suffix matching (e.g. 'raw_ingest', 'curate', 'deploy').
    low = text.lower()
    for st in track.stages:
        if low in st.stage_id.lower() or low in st.label.lower():
            return st.stage_id
    raise ValueError(f'Unknown stage {selector!r} for track {track_id!r}')


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    """Read a JSON object safely, returning None on missing or mid-write files."""
    if not path.is_file():
        return None
    try:
        loaded = json.loads(path.read_text(encoding='utf-8'))
        return loaded if isinstance(loaded, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _flatten_metrics(metrics: dict[str, Any] | None) -> dict[str, Any]:
    """Return compact scalar metrics suitable for dashboard badges and side-by-side diffs."""
    if not isinstance(metrics, dict):
        return {}
    skip_keys = {
        'metrics_dir',
        'sample_counts',
        'phase_durations_sec',
        'latency_summary',
        'eval_diff',
        'harness_gaps_details',
        'splits',
        'by_domain_pattern',
    }
    flat: dict[str, Any] = {}
    for k, v in metrics.items():
        if k in skip_keys:
            continue
        if k == 'harness_gaps' and not isinstance(v, (int, float)):
            continue
        if isinstance(v, (int, float, bool, str)) and v is not None:
            flat[k] = v
        elif isinstance(v, dict):
            # Lift common nested eval summaries (`test_eval`, legacy `e2e_eval`, `closed_loop_eval`, `golden_real_eval`).
            for nk, nv in v.items():
                if isinstance(nv, (int, float, bool)) and nv is not None:
                    key = nk if nk not in flat else f'{k}_{nk}'
                    flat[key] = nv
    return flat


def _extract_stage_dirs_for_run(engine: PipelineEngine, run: dict[str, Any]) -> dict[str, Path]:
    """Discover per-stage `metrics_dir` paths linked to `run` (active job, stage results, and runs dir)."""
    stage_dirs: dict[str, Path] = {}
    run_id = str(run.get('run_id') or '')

    # 1. Recorded metrics_dir on completed stage results.
    for st_id, res in (run.get('stage_results') or {}).items():
        if not isinstance(res, dict):
            continue
        m_dir = res.get('metrics_dir') or (res.get('metrics') or {}).get('metrics_dir')
        if m_dir:
            p = Path(m_dir)
            if p.is_dir():
                stage_dirs[str(st_id)] = p
        t_dir = res.get('trigger_metrics_dir') or (res.get('metrics') or {}).get('trigger_metrics_dir')
        if t_dir:
            tp = Path(t_dir)
            if tp.is_dir():
                stage_dirs.setdefault('04_train_trigger', tp)

    # 2. Active GPU job `run_dir` linked to `current_stage`.
    active_job_id = run.get('active_job_id')
    cur_stage = str(run.get('current_stage') or '')
    if active_job_id and engine.training_service is not None:
        try:
            job = engine.training_service.get_job_status(active_job_id, tail_lines=0)
            if job.get('run_dir'):
                p = Path(job['run_dir'])
                if p.is_dir():
                    stage_dirs[cur_stage or 'active'] = p
        except Exception:
            pass

    # 3. Convention-based scan under `runs/<run_id>_<stage_id>`.
    runs_roots: list[Path] = []
    if engine.training_service is not None and hasattr(engine.training_service, 'runs_dir'):
        runs_roots.append(Path(engine.training_service.runs_dir))
    runs_roots.append(engine.repo_root / 'data' / 'runs')
    seen_roots: set[Path] = set()
    for runs_root in runs_roots:
        if runs_root in seen_roots or not runs_root.is_dir() or not run_id:
            continue
        seen_roots.add(runs_root)
        for cand in sorted(runs_root.glob(f'*{run_id}*')):
            if not cand.is_dir():
                continue
            suffix = cand.name
            if suffix.startswith(run_id + '_'):
                st_key = suffix[len(run_id) + 1 :]
            else:
                st_key = cur_stage or suffix
            stage_dirs.setdefault(st_key, cand)

    return stage_dirs


def _resolve_metrics_run_dir(rdir: Path) -> Path | None:
    """Resolve `rdir` or its newest direct child directory containing `metrics.jsonl`."""
    if not rdir.is_dir():
        return None
    if (rdir / 'metrics.jsonl').is_file():
        return rdir
    # `init_run_logger` nests timestamped run folders inside `--metrics-dir` (e.g. Trigger Gate runs).
    nested: list[tuple[float, Path]] = []
    try:
        for child in rdir.iterdir():
            if not child.is_dir():
                continue
            mf = child / 'metrics.jsonl'
            if mf.is_file():
                try:
                    nested.append((mf.stat().st_mtime, child))
                except OSError:
                    nested.append((0.0, child))
    except OSError:
        return None
    if not nested:
        return None
    nested.sort(key=lambda item: item[0], reverse=True)
    return nested[0][1]


_MILESTONE_METRIC_PREFIXES = (
    'val_',
    'test_',
    'post_',
    'pre_',
    'rl_',
    'golden_',
    'e2e_',
    'stepper_sft_',
    'set_state_sft_',
    'speak_state_sft_',
    'stepper_dagger_',
    'set_state_dagger_',
)


def _is_milestone_telemetry_row(point: dict[str, Any]) -> bool:
    """Return True if `point` carries validation, evaluation, RL, or epoch-milestone metrics to preserve verbatim."""
    return any(k.startswith(_MILESTONE_METRIC_PREFIXES) for k in point)


def _average_dense_chunk(chunk: list[tuple[int, dict[str, Any]]]) -> tuple[int, dict[str, Any]]:
    """Average numeric metrics across a contiguous slice of dense step rows at the chunk midpoint."""
    mid_idx, mid_pt = chunk[len(chunk) // 2]
    merged: dict[str, Any] = {}
    if 'step' in mid_pt:
        merged['step'] = mid_pt['step']
    if 'ts' in mid_pt:
        merged['ts'] = mid_pt['ts']
    if 'epoch' in mid_pt:
        merged['epoch'] = mid_pt['epoch']
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for _, row in chunk:
        for k, v in row.items():
            if k in ('step', 'ts', 'epoch') or not isinstance(v, (int, float)) or isinstance(v, bool):
                continue
            sums[k] = sums.get(k, 0.0) + float(v)
            counts[k] = counts.get(k, 0) + 1
    for k, total in sums.items():
        merged[k] = total / counts[k]
    return mid_idx, merged


def _fold_dense_train_into_evals(
    eval_items: list[tuple[int, dict[str, Any]]],
    dense_items: list[tuple[int, dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Pair each periodic validation checkpoint with the mean train metrics over the preceding batches."""
    out: list[dict[str, Any]] = []
    d_pos = 0
    n_dense = len(dense_items)

    for ev_idx, ev_pt in eval_items:
        # Collect dense batch steps recorded between the previous checkpoint and this one.
        span: list[dict[str, Any]] = []
        while d_pos < n_dense and dense_items[d_pos][0] < ev_idx:
            span.append(dense_items[d_pos][1])
            d_pos += 1
        merged = dict(ev_pt)
        if span:
            sums: dict[str, float] = {}
            counts: dict[str, int] = {}
            for row in span:
                for k, v in row.items():
                    if k in ('step', 'ts', 'epoch') or not isinstance(v, (int, float)) or isinstance(v, bool):
                        continue
                    if not k.startswith('train_'):
                        continue
                    sums[k] = sums.get(k, 0.0) + float(v)
                    counts[k] = counts.get(k, 0) + 1
            # Include the checkpoint row's own batch train metric when logged at the same step.
            for k in list(sums.keys()):
                ev_val = ev_pt.get(k)
                if isinstance(ev_val, (int, float)) and not isinstance(ev_val, bool):
                    sums[k] += float(ev_val)
                    counts[k] += 1
            for k, total in sums.items():
                merged[k] = total / counts[k]
        out.append(merged)

    # During live training mid-epoch, append one trailing summary point for batches logged since the last eval.
    if d_pos < n_dense:
        _, tail_pt = _average_dense_chunk(dense_items[d_pos:])
        last_dense = dense_items[-1][1]
        if 'step' in last_dense:
            tail_pt['step'] = last_dense['step']
        if 'ts' in last_dense:
            tail_pt['ts'] = last_dense['ts']
        if 'epoch' in last_dense:
            tail_pt['epoch'] = last_dense['epoch']
        out.append(tail_pt)

    return out


def _downsample_telemetry_series(series: list[dict[str, Any]], max_points: int) -> list[dict[str, Any]]:
    """Aggregate dense batch-step runs onto validation checkpoints, or bucket-average within `max_points`."""
    if max_points <= 0 or not series:
        return series

    eval_items: list[tuple[int, dict[str, Any]]] = []
    dense_items: list[tuple[int, dict[str, Any]]] = []
    for idx, pt in enumerate(series):
        if _is_milestone_telemetry_row(pt):
            eval_items.append((idx, pt))
        else:
            dense_items.append((idx, pt))

    # For dense per-batch training paired with periodic val checkpoints (e.g. Trigger Gate), align curves to checkpoints.
    has_val_evals = sum(1 for _, pt in eval_items if any(k.startswith('val_') for k in pt)) >= 2
    if has_val_evals and len(dense_items) > len(eval_items) * 2:
        folded = _fold_dense_train_into_evals(eval_items, dense_items)
        if len(folded) <= max_points:
            return folded
        if max_points == 1:
            return [folded[-1]]
        n_f = len(folded)
        return [folded[round(i * (n_f - 1) / (max_points - 1))] for i in range(max_points)]

    if len(series) <= max_points:
        return series

    # If milestone rows alone exceed max_points, stride-sample them while preserving first and last points.
    if len(eval_items) >= max_points:
        if max_points == 1:
            return [eval_items[-1][1]]
        n_ev = len(eval_items)
        return [eval_items[round(i * (n_ev - 1) / (max_points - 1))][1] for i in range(max_points)]

    # Partition dense per-step rows into contiguous buckets and average numeric metrics per bucket.
    kept: list[tuple[int, dict[str, Any]]] = list(eval_items)
    budget = max_points - len(eval_items)
    n_dense = len(dense_items)
    if budget > 0 and n_dense > 0:
        if n_dense <= budget:
            kept.extend(dense_items)
        else:
            for b in range(budget):
                start = (b * n_dense) // budget
                end = ((b + 1) * n_dense) // budget
                chunk = dense_items[start:end]
                if chunk:
                    kept.append(_average_dense_chunk(chunk))

    kept.sort(key=lambda item: item[0])
    return [pt for _, pt in kept]


def _load_telemetry_series(rdir: Path, *, max_points: int = 240) -> list[dict[str, Any]]:
    """Parse normalized scalar telemetry rows across the full run (preserving eval points within `max_points`)."""
    resolved = _resolve_metrics_run_dir(rdir)
    if resolved is None:
        return []
    try:
        loaded = load_metric_run(resolved)
    except Exception:
        return []
    rows = loaded.get('rows') or []
    series: list[dict[str, Any]] = []
    prev_step: Any = None
    prev_epoch: float | int | None = None
    for row in rows:
        m = row.get('metrics') if isinstance(row.get('metrics'), dict) else row
        point: dict[str, Any] = {}
        if 'step' in row:
            point['step'] = row['step']
        if 'ts' in row and isinstance(row['ts'], (int, float)):
            point['ts'] = row['ts']
        for k, v in (m or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                clean_k = str(k).replace('/', '_')
                point[clean_k] = v
        # Inherit epoch for same-step post-calibration eval rows so the final X-axis tick stays on the epoch scale.
        if 'epoch' in point:
            prev_epoch = point['epoch']
        elif prev_epoch is not None and 'step' in point and point['step'] == prev_step:
            point['epoch'] = prev_epoch
        if 'step' in point:
            prev_step = point['step']
        if len(point) > sum(1 for k in ('step', 'ts') if k in point):
            series.append(point)
    return _downsample_telemetry_series(series, max_points)


def _extract_stage_telemetry(
    engine: PipelineEngine,
    run: dict[str, Any],
    *,
    max_points: int = 240,
) -> dict[str, list[dict[str, Any]]]:
    """Return `{stage_id: [telemetry_rows...]}` for all stages of `run` that logged metrics."""
    stage_dirs = _extract_stage_dirs_for_run(engine, run)
    out: dict[str, list[dict[str, Any]]] = {}
    for st_id, rdir in stage_dirs.items():
        series = _load_telemetry_series(rdir, max_points=max_points)
        if series:
            out[st_id] = series
    return out


def _extract_run_telemetry(
    engine: PipelineEngine,
    run: dict[str, Any],
    *,
    max_points: int = 240,
) -> list[dict[str, Any]]:
    """Extract live telemetry rows for the active (or latest) stage of `run`."""
    per_stage = _extract_stage_telemetry(engine, run, max_points=max_points)
    cur_stage = str(run.get('current_stage') or '')
    if cur_stage and cur_stage in per_stage:
        return per_stage[cur_stage]
    for st_id in sorted(per_stage.keys(), reverse=True):
        return per_stage[st_id]
    return []


_DEFAULT_STAGE_DURATIONS_SEC: dict[str, float] = {
    '01_raw_ingest': 3.0,
    '02_curate_swarm': 5.0,
    '03_dataset_build': 10.0,
    '04_train_sft': 960.0,
    '05_post_train': 240.0,
    '06_export_eval': 90.0,
    '07_deploy': 10.0,
    '01_dataset_build': 15.0,
    '02_train_trigger': 180.0,
    '03_export_eval': 30.0,
    '04_deploy': 10.0,
}


def _estimate_stage_duration(store: StageStore, track_id: str, stage_id: str) -> float:
    """Estimate a stage's wall duration from its latest snapshot timings, or sensible defaults."""
    latest = store.get_latest(track_id, stage_id)
    if latest is not None:
        pd = (latest.get('metrics') or {}).get('phase_durations_sec')
        if isinstance(pd, dict) and pd:
            total = sum(float(v) for v in pd.values() if isinstance(v, (int, float)) and v > 0)
            if total > 0:
                return total
    return _DEFAULT_STAGE_DURATIONS_SEC.get(stage_id, 60.0)


def _read_stage_progress_json(stage_dir: Path | None) -> dict[str, Any] | None:
    """Read `progress.json` directly from `stage_dir` or its newest direct child run folder."""
    if stage_dir is None or not stage_dir.is_dir():
        return None
    direct = _read_json_safe(stage_dir / 'progress.json')
    if direct is not None:
        return direct
    nested: list[tuple[float, Path]] = []
    try:
        for child in stage_dir.iterdir():
            if not child.is_dir():
                continue
            pf = child / 'progress.json'
            if pf.is_file():
                try:
                    nested.append((pf.stat().st_mtime, pf))
                except OSError:
                    nested.append((0.0, pf))
    except OSError:
        return None
    if not nested:
        return None
    nested.sort(key=lambda pair: pair[0], reverse=True)
    return _read_json_safe(nested[0][1])


def _extract_run_progress(
    engine: PipelineEngine,
    run: dict[str, Any],
    slice_stages: list[Any],
) -> dict[str, Any] | None:
    """Read live stage `progress.json` and combine with multi-stage run progress and remaining ETA."""
    status = str(run.get('status') or '')
    cur_stage = str(run.get('current_stage') or '')
    stage_results = run.get('stage_results') or {}
    stage_ids = [s.stage_id for s in slice_stages]

    done_stages = sum(1 for sid in stage_ids if isinstance(stage_results.get(sid), dict) and stage_results[sid].get('status') == 'passed')
    total_stages = max(1, len(stage_ids))

    if status in ('completed', 'done'):
        return {
            'stage': cur_stage or (stage_ids[-1] if stage_ids else ''),
            'phase': 'done',
            'phase_label': 'Completed',
            'stage_fraction': 1.0,
            'run_fraction': 1.0,
            'stages_done': total_stages,
            'stages_total': total_stages,
            'stage_eta_sec': 0.0,
            'run_eta_sec': 0.0,
            'detail': 'All stages completed',
            'done': True,
        }

    # Read sub-epoch progress.json from the current stage's metrics_dir if available.
    stage_dirs = _extract_stage_dirs_for_run(engine, run)
    runs_root = (
        Path(engine.training_service.runs_dir)
        if (engine.training_service is not None and hasattr(engine.training_service, 'runs_dir'))
        else (engine.repo_root / 'data' / 'runs')
    )
    live: dict[str, Any] | None = None
    if cur_stage and cur_stage in stage_dirs:
        live = _read_stage_progress_json(stage_dirs[cur_stage])
    if live is None and cur_stage:
        # Also check convention path even before metrics.jsonl exists.
        live = _read_stage_progress_json(runs_root / f"{run.get('run_id')}_{cur_stage}")

    # During unified Stage 4 (`04_train_sft`), seamlessly surface Trigger Gate's live epoch progress once it starts.
    stage_frac_override: float | None = None
    elapsed_override: float | None = None
    if cur_stage == '04_train_sft' and status == 'running':
        want_trigger = bool((run.get('params') or {}).get('train_trigger', True))
        trig_dir = stage_dirs.get('04_train_trigger') or (runs_root / f"{run.get('run_id')}_04_train_trigger")
        trig_live = _read_stage_progress_json(trig_dir)
        if trig_live is not None and (
            live is None
            or bool(live.get('done'))
            or float(trig_live.get('updated_ts') or 0.0) > float(live.get('updated_ts') or 0.0)
        ):
            sft_elapsed = float(live.get('elapsed_sec') or 0.0) if live else 0.0
            trig_frac = float(trig_live.get('stage_fraction') or 0.0)
            live = trig_live
            stage_frac_override = 0.78 + 0.22 * max(0.0, min(1.0, trig_frac))
            elapsed_override = sft_elapsed + float(trig_live.get('elapsed_sec') or 0.0)
        elif want_trigger and live is not None:
            raw_sft_frac = float(live.get('stage_fraction') or 0.0)
            stage_frac_override = 0.78 * max(0.0, min(1.0, raw_sft_frac))

    if status != 'running' and live is None:
        return None

    stage_frac = (
        stage_frac_override
        if stage_frac_override is not None
        else (float(live.get('stage_fraction') or 0.0) if live else 0.0)
    )
    est_dur = _estimate_stage_duration(engine.store, run['track'], cur_stage)
    raw_eta = live.get('stage_eta_sec') if live else None
    stage_eta = float(raw_eta) if isinstance(raw_eta, (int, float)) else max(0.0, est_dur * (1.0 - stage_frac))
    elapsed_sec = (
        elapsed_override
        if elapsed_override is not None
        else (float(live.get('elapsed_sec') or 0.0) if live else 0.0)
    )

    # Compute weighted overall run fraction & ETA across all remaining stages in this run slice.
    cur_idx = stage_ids.index(cur_stage) if cur_stage in stage_ids else done_stages
    weights = [_estimate_stage_duration(engine.store, run['track'], sid) for sid in stage_ids]
    total_weight = max(1.0, sum(weights))
    done_weight = sum(weights[:cur_idx]) + (weights[cur_idx] * stage_frac if cur_idx < len(weights) else 0.0)
    remaining_after = sum(weights[cur_idx + 1 :])
    run_frac = max(0.0, min(1.0, done_weight / total_weight))
    run_eta = max(0.0, stage_eta + remaining_after)

    cur_label = next((s.label for s in slice_stages if s.stage_id == cur_stage), cur_stage)
    return {
        **(live or {}),
        'stage': cur_stage,
        'stage_label': cur_label,
        'phase_label': (live or {}).get('phase_label') or cur_label or 'Running',
        'stage_fraction': round(max(0.0, min(1.0, stage_frac)), 4),
        'run_fraction': round(run_frac, 4),
        'stages_done': done_stages,
        'stages_total': total_stages,
        'elapsed_sec': round(elapsed_sec, 1),
        'stage_eta_sec': round(max(0.0, stage_eta), 1),
        'run_eta_sec': round(run_eta, 1),
        'detail': (live or {}).get('detail') or f'Running {cur_label}…',
        'done': False,
    }


def _resolve_upstream_s3_counts(store: StageStore, snap: dict[str, Any]) -> dict[str, Any]:
    """Follow snapshot lineage back to `03_dataset_build` to recover dataset/trained-on sample counts."""
    visited: set[str] = set()
    cur: dict[str, Any] | None = snap
    s3_snap: dict[str, Any] | None = None
    while cur is not None and cur.get('id') not in visited:
        visited.add(str(cur.get('id')))
        if cur.get('stage_id') == '03_dataset_build':
            s3_snap = cur
            break
        refs = cur.get('upstream_refs') or {}
        if '03_dataset_build' in refs:
            s3_snap = store.get_snapshot(refs['03_dataset_build'])
            break
        next_id = next((refs[k] for k in ('06_export_eval', '05_post_train', '04_train_sft') if k in refs), None)
        cur = store.get_snapshot(next_id) if next_id else None

    if s3_snap is None:
        return {}
    m = dict(s3_snap.get('metrics') or {})
    # Enrich older Stage 3 snapshots from dataset_report.json if split/source counts were not copied.
    if s3_snap.get('artifact_dir'):
        rep = _read_json_safe(Path(s3_snap['artifact_dir']) / 'dataset_report.json')
        if rep:
            totals = rep.get('total_counts') or {}
            sim_c = rep.get('sim_counts') or {}
            real_c = rep.get('real_counts') or {}
            aug_c = rep.get('augmented_counts') or {}
            trig_c = rep.get('trigger_counts') or {}
            m.setdefault('train_stepper', totals.get('train_stepper'))
            m.setdefault('train_set_state', totals.get('train_set_state'))
            m.setdefault('train_speak_state', totals.get('train_speak_state'))
            m.setdefault('val_stepper', totals.get('val_stepper'))
            m.setdefault('val_set_state', totals.get('val_set_state'))
            m.setdefault('val_speak_state', totals.get('val_speak_state'))
            m.setdefault('val_episodes', totals.get('val_episodes'))
            m.setdefault('test_episodes', totals.get('test_episodes', totals.get('golden_real_episodes')))
            m.setdefault('sim_train_episodes', sim_c.get('train_episodes'))
            m.setdefault('sim_val_episodes', sim_c.get('val_episodes'))
            m.setdefault('sim_test_episodes', sim_c.get('test_episodes'))
            m.setdefault('real_train', real_c.get('train'))
            m.setdefault('real_val', real_c.get('val'))
            m.setdefault('real_test', real_c.get('test', real_c.get('golden_real')))
            m.setdefault('augmented_train', aug_c.get('train'))
            m.setdefault('augmented_val', aug_c.get('val'))
            m.setdefault('augmented_test', aug_c.get('test'))
            m.setdefault('trigger_train_rows', trig_c.get('train_rows'))
            m.setdefault('trigger_val_rows', trig_c.get('val_rows'))
            m.setdefault('trigger_test_rows', trig_c.get('test_rows'))
    if m.get('real_test') is None:
        m['real_test'] = m.get('real_golden', m.get('golden_real_episodes'))
    if m.get('test_episodes') is None:
        m['test_episodes'] = m.get('golden_real_episodes')
    return m


def _read_stage2_harness_gaps_details(snap: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Read per-item `harness_gaps` records from Stage 2 `curate_report.json` or `harness_gaps.jsonl`."""
    if not isinstance(snap, dict) or not snap.get('artifact_dir'):
        return []
    art_dir = Path(snap['artifact_dir'])
    rep = _read_json_safe(art_dir / 'curate_report.json')
    if rep and isinstance(rep.get('harness_gaps'), list):
        return [dict(item) for item in rep['harness_gaps'] if isinstance(item, dict)]
    gaps_file = art_dir / 'harness_gaps.jsonl'
    if gaps_file.is_file():
        out: list[dict[str, Any]] = []
        try:
            for line in gaps_file.read_text(encoding='utf-8').splitlines():
                text = line.strip()
                if not text:
                    continue
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    out.append(parsed)
        except (OSError, json.JSONDecodeError):
            return []
        return out
    return []


def _enrich_stage6_report_metrics(snap: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Attach full `export_report.json` (`test_eval`, `trigger_eval`, `latency_summary`) & `eval_diff.json` for Stage 6."""
    if not isinstance(snap, dict):
        return {}, None
    raw_m = dict(snap.get('metrics') or {})
    eval_diff: dict[str, Any] | None = None
    art_dir_raw = snap.get('artifact_dir')
    if art_dir_raw:
        art_dir = Path(art_dir_raw)
        report = _read_json_safe(art_dir / 'export_report.json')
        if report:
            te = report.get('test_eval')
            if isinstance(te, dict) and te:
                raw_m['test_eval'] = te
            else:
                synth = synthesize_legacy_test_eval(report.get('e2e_eval'), report.get('golden_real_eval'))
                if synth:
                    raw_m.setdefault('test_eval', synth)
                if isinstance(report.get('e2e_eval'), dict):
                    raw_m.setdefault('e2e_eval', report['e2e_eval'])
                if isinstance(report.get('golden_real_eval'), dict):
                    raw_m.setdefault('golden_real_eval', report['golden_real_eval'])
            if isinstance(report.get('trigger_eval'), dict):
                raw_m.setdefault('trigger_eval', report['trigger_eval'])
            if isinstance(report.get('latency_summary'), dict):
                raw_m.setdefault('latency_summary', report['latency_summary'])
        diff_data = _read_json_safe(art_dir / 'eval_diff.json')
        if diff_data is not None:
            eval_diff = diff_data
    return raw_m, eval_diff


def _build_sample_breakdown(store: StageStore, snap: dict[str, Any] | None) -> dict[str, Any] | None:
    """Build a concise per-stage sample & trained-on breakdown dict for any snapshot."""
    if snap is None:
        return None
    stage_id = str(snap.get('stage_id') or '')
    m = snap.get('metrics') or {}
    sc = m.get('sample_counts') if isinstance(m.get('sample_counts'), dict) else {}
    s3 = _resolve_upstream_s3_counts(store, snap)

    if stage_id == '01_raw_ingest':
        params = snap.get('params') if isinstance(snap.get('params'), dict) else {}
        return {
            'total_turns': m.get('total_turns'),
            'new_turns_added': m.get('new_turns_added'),
            'dropped_external_llm': m.get('dropped_external_llm'),
            'dropped_empty': m.get('dropped_empty'),
            'dropped_dashboard': m.get('dropped_dashboard'),
            'reprocessed_all': bool(m.get('reprocessed_all', params.get('reprocess_all', False))),
        }
    if stage_id == '02_curate_swarm':
        return {
            'total_turns': m.get('total_turns'),
            'accepted': m.get('accepted'),
            'rejected': m.get('rejected'),
            'harness_gaps': m.get('harness_gaps'),
            'augmented_accepted': m.get('augmented_accepted'),
            'real_failures_detected': m.get('real_failures_detected'),
            'cached_hits': m.get('cached_hits'),
            'newly_curated': m.get('newly_curated'),
            'sim_verified_passed': m.get('sim_verified_passed'),
        }
    if stage_id == '03_dataset_build':
        return {
            'real_train': s3.get('real_train'),
            'real_val': s3.get('real_val'),
            'real_test': s3.get('real_test', s3.get('real_golden', s3.get('golden_real_episodes'))),
            'augmented_train': s3.get('augmented_train'),
            'augmented_val': s3.get('augmented_val'),
            'augmented_test': s3.get('augmented_test'),
            'sim_train': s3.get('sim_train_episodes'),
            'sim_val': s3.get('sim_val_episodes'),
            'sim_test': s3.get('sim_test_episodes'),
            'test_episodes': s3.get('test_episodes', s3.get('golden_real_episodes')),
            'train_stepper': s3.get('train_stepper'),
            'train_set_state': s3.get('train_set_state'),
            'train_speak_state': s3.get('train_speak_state'),
            'val_stepper': s3.get('val_stepper'),
            'val_set_state': s3.get('val_set_state'),
            'val_speak_state': s3.get('val_speak_state'),
            'val_episodes': s3.get('val_episodes'),
            'trigger_train_rows': s3.get('trigger_train_rows'),
            'trigger_val_rows': s3.get('trigger_val_rows'),
            'trigger_test_rows': s3.get('trigger_test_rows'),
        }
    if stage_id == '04_train_sft':
        return {
            'real_train': s3.get('real_train', sc.get('real_train_episodes')),
            'sim_train': s3.get('sim_train_episodes'),
            'train_stepper': sc.get('train_stepper', s3.get('train_stepper')),
            'train_set_state': sc.get('train_set_state', s3.get('train_set_state')),
            'train_speak_state': sc.get('train_speak_state', s3.get('train_speak_state')),
            'val_stepper': sc.get('val_stepper', s3.get('val_stepper')),
            'val_set_state': sc.get('val_set_state', s3.get('val_set_state')),
            'val_speak_state': sc.get('val_speak_state', s3.get('val_speak_state')),
            'val_episodes': sc.get('val_episodes', s3.get('val_episodes')),
        }
    if stage_id == '05_post_train':
        # Read summary for older snapshots that did not embed sample_counts in metrics.
        summary = _read_json_safe(Path(snap['artifact_dir']) / 'agentic_train_summary.json') if snap.get('artifact_dir') else None
        rl_sum = (summary or {}).get('rl_summary') or {}
        return {
            'real_train': s3.get('real_train'),
            'sim_train': s3.get('sim_train_episodes'),
            'dagger_rollouts': sc.get('dagger_rollouts'),
            'dagger_harvested': sc.get('dagger_harvested'),
            'rl_algo': m.get('rl_algo'),
            'rl_episodes_scanned': sc.get('rl_episodes_scanned', rl_sum.get('episodes_scanned')),
            'rl_updates': sc.get('rl_updates', rl_sum.get('updates')),
            'val_episodes': sc.get('val_episodes', s3.get('val_episodes')),
            'skipped': bool(m.get('skipped', False)),
        }
    if stage_id == '06_export_eval':
        report = _read_json_safe(Path(snap['artifact_dir']) / 'export_report.json') if snap.get('artifact_dir') else None
        test_ev = (report or {}).get('test_eval') or {}
        golden = (report or {}).get('golden_real_eval') or {}
        e2e = (report or {}).get('e2e_eval') or {}
        legacy_test = golden if golden else e2e
        test_eps = m.get('test_episodes') if m.get('test_episodes') is not None else test_ev.get('total', test_ev.get('episodes'))
        if test_eps is None:
            test_eps = m.get(
                'golden_real_episodes',
                legacy_test.get('episodes', m.get('e2e_episodes', s3.get('test_episodes', s3.get('golden_real_episodes')))),
            )
        test_passed = m.get('test_passed') if m.get('test_passed') is not None else test_ev.get('passed')
        if test_passed is None and isinstance(test_eps, (int, float)):
            sr = m.get('test_success_rate', m.get('success_rate', legacy_test.get('success_rate')))
            if isinstance(sr, (int, float)):
                test_passed = round(float(test_eps) * float(sr))
        return {
            'test_episodes': test_eps,
            'test_passed': test_passed,
            'real_train': s3.get('real_train'),
            'real_test': s3.get('real_test', s3.get('real_golden', s3.get('golden_real_episodes'))),
            'sim_train': s3.get('sim_train_episodes'),
            'sim_test': s3.get('sim_test_episodes'),
            'trigger_test_rows': s3.get('trigger_test_rows'),
        }
    if stage_id == '07_deploy':
        return {
            'real_train': s3.get('real_train'),
            'real_test': s3.get('real_test', s3.get('real_golden', s3.get('golden_real_episodes'))),
            'sim_train': s3.get('sim_train_episodes'),
            'sim_test': s3.get('sim_test_episodes'),
            'test_episodes': s3.get('test_episodes', s3.get('golden_real_episodes')),
            'trigger_test_rows': s3.get('trigger_test_rows'),
        }
    if stage_id in ('01_dataset_build', '02_train_trigger', '03_export_eval', '04_deploy'):
        return {
            'train_rows': m.get('train_rows'),
            'val_rows': m.get('val_rows'),
            'test_rows': m.get('test_rows'),
            'total_rows': m.get('total_rows'),
        }
    return None


def _format_run_detail(
    engine: PipelineEngine,
    run: dict[str, Any],
    *,
    tail_lines: int = 120,
) -> dict[str, Any]:
    """Enrich a stored `pipeline_runs` dict with step pills, log tail, and live sparkline telemetry."""
    track = engine.get_track(run['track'])
    stage_results = run.get('stage_results') or {}
    from_id = run.get('from_stage')
    to_id = run.get('to_stage')

    # Determine ordered stages covered by this run slice.
    ids = [s.stage_id for s in track.stages]
    try:
        start_i = ids.index(from_id) if from_id in ids else 0
        end_i = ids.index(to_id) if to_id in ids else len(ids) - 1
        slice_stages = track.stages[start_i : end_i + 1]
    except ValueError:
        slice_stages = track.stages

    steps: list[dict[str, Any]] = []
    for st in slice_stages:
        res = stage_results.get(st.stage_id)
        if isinstance(res, dict):
            st_status = str(res.get('status') or 'done')
            snap_id = res.get('snapshot_id')
        elif run.get('status') == 'running' and run.get('current_stage') == st.stage_id:
            st_status = 'running'
            snap_id = None
        else:
            st_status = 'pending'
            snap_id = None
        steps.append(
            {
                'id': st.stage_id,
                'stage_id': st.stage_id,
                'number': st.order,
                'title': st.label,
                'status': st_status,
                'snapshot_id': snap_id,
            }
        )

    stage_telemetry = _extract_stage_telemetry(engine, run)
    cur_stage = str(run.get('current_stage') or '')
    primary_telemetry = (
        stage_telemetry[cur_stage]
        if cur_stage and cur_stage in stage_telemetry
        else (stage_telemetry[sorted(stage_telemetry.keys(), reverse=True)[0]] if stage_telemetry else [])
    )

    out = dict(run)
    out['steps'] = steps
    out['log_tail'] = engine.tail_run_log(run['run_id'], lines=tail_lines)
    out['telemetry'] = primary_telemetry
    out['stage_telemetry'] = stage_telemetry
    out['progress'] = _extract_run_progress(engine, run, list(slice_stages))
    return out


# ── Standalone / One-Off Job & External Run Monitoring ────────────────────────

_AGENTIC_EPOCH_RE = re.compile(
    r'^\[(set_state_sft|set_state_dagger|speak_state_sft|stepper_sft|stepper_dagger)\]\s+'
    r'epoch\s+(\d+)/(\d+)\s+\(([\d.]+)s\)\s+(.*)$'
)
_AGENTIC_EVAL_RE = re.compile(
    r'^\[(post_sft|pre_post_train|post_dagger|post_rl|final)\]\s+'
    r'closed-loop\s+\((\d+)\s+eps\):\s+(.*)$'
)
_GENERIC_EPOCH_RE = re.compile(r'\bepoch\s+(\d+)\s*/\s*(\d+)\b', re.IGNORECASE)
_KV_FLOAT_RE = re.compile(r'([a-zA-Z][a-zA-Z0-9_/-]*)=([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)')

_AGENTIC_SHORT_KEY_MAP: dict[str, str] = {
    'strict': 'val_strict_exact',
    'sim': 'val_exact_sim',
    'real': 'val_exact_real',
    'ch': 'val_choice_acc',
    'f1': 'val_noul_f1',
    'span': 'val_span_em',
}
_EVAL_SHORT_KEY_MAP: dict[str, str] = {
    'success': 'success_rate',
    'world': 'world_match',
    'speech': 'speech_match',
    'safe': 'zero_unintended',
    'reward': 'avg_reward',
    'avg_get': 'avg_get_state',
}
_PHASE_LABELS: dict[str, str] = {
    'set_state_sft': 'ParamSelector SFT',
    'set_state_dagger': 'DAgger ParamSelector',
    'speak_state_sft': 'ReadoutSelector SFT',
    'stepper_sft': 'StepPlanner SFT',
    'post_sft': 'Closed-Loop Eval',
    'pre_post_train': 'Baseline Eval',
    'stepper_dagger': 'DAgger Fine-Tuning',
    'post_dagger': 'Post-DAgger Eval',
    'rl': 'RL Post-Training',
    'post_rl': 'Post-RL Eval',
    'final': 'Final Eval',
}
_EXTERNAL_STALE_SEC = 900.0


def _runs_search_roots(engine: PipelineEngine) -> list[Path]:
    """Return deduplicated `data/runs/` roots associated with `engine.training_service`."""
    ts = engine.training_service
    if ts is None or not hasattr(ts, 'runs_dir'):
        return []
    primary = Path(ts.runs_dir)
    roots: list[Path] = [primary]
    # Also scan `voice-harness/data/runs` when using the default workstation runs directory.
    try:
        if primary.resolve() == (engine.repo_root / 'data' / 'runs').resolve():
            vh_runs = engine.voice_harness_root / 'data' / 'runs'
            if vh_runs.is_dir() and vh_runs.resolve() != primary.resolve():
                roots.append(vh_runs)
    except OSError:
        pass
    return roots


def _collect_pipeline_owned_refs(engine: PipelineEngine) -> tuple[set[str], set[str], set[str]]:
    """Collect job IDs, job labels, and run-dir names owned by `pipeline_runs` to avoid duplicates."""
    owned_job_ids: set[str] = set()
    owned_labels: set[str] = set()
    owned_dir_names: set[str] = set()
    owned_run_ids: set[str] = set()

    for run in engine.store.list_runs(limit=100):
        rid = str(run.get('run_id') or '')
        if rid:
            owned_run_ids.add(rid)
            short_rid = rid[-8:]
            owned_labels.add(f'agentic-sft-{short_rid}')
            owned_labels.add(f'agentic-post-{short_rid}')
            owned_labels.add(f'trigger-sft-{short_rid}')
            owned_labels.add(f'trigger-train-{short_rid}')
        if run.get('active_job_id'):
            owned_job_ids.add(str(run['active_job_id']))
        for res in (run.get('stage_results') or {}).values():
            if not isinstance(res, dict):
                continue
            for dir_key in ('metrics_dir', 'trigger_metrics_dir'):
                m_dir = res.get(dir_key) or (res.get('metrics') or {}).get(dir_key)
                if m_dir:
                    owned_dir_names.add(Path(str(m_dir)).name)

    return owned_job_ids, owned_labels, owned_dir_names | {f'{rid}_' for rid in owned_run_ids}


def _is_owned_dir_name(dir_name: str, owned_dir_tokens: set[str]) -> bool:
    """Return True if `dir_name` matches a pipeline stage metrics directory."""
    if not dir_name:
        return False
    if dir_name in owned_dir_tokens:
        return True
    return any(tok.endswith('_') and dir_name.startswith(tok) for tok in owned_dir_tokens)


def _resolve_job_run_dir(engine: PipelineEngine, job: dict[str, Any]) -> Path | None:
    """Locate the metrics directory (`meta.json`/`metrics.jsonl`/`progress.json`) for a service job."""
    candidates: list[Path] = []
    raw_run_dir = job.get('run_dir')
    if raw_run_dir:
        p = Path(str(raw_run_dir))
        candidates.append(p if p.is_absolute() else (engine.repo_root / p))

    # Inspect `--metrics-dir` flag in the job command if worker has not linked `run_dir` yet.
    cmd = job.get('command') or []
    if isinstance(cmd, list):
        for idx, tok in enumerate(cmd):
            if str(tok) == '--metrics-dir' and idx + 1 < len(cmd):
                p = Path(str(cmd[idx + 1]))
                base = Path(str(job.get('cwd') or engine.repo_root))
                candidates.append(p if p.is_absolute() else (base / p))
            elif str(tok).startswith('--metrics-dir='):
                p = Path(str(tok).split('=', 1)[1])
                base = Path(str(job.get('cwd') or engine.repo_root))
                candidates.append(p if p.is_absolute() else (base / p))

    # Check the automatic `ETTIN_METRICS_DIR` convention (`<runs_dir>/<job_id>`).
    job_id = str(job.get('job_id') or '')
    if job_id and engine.training_service is not None and hasattr(engine.training_service, 'runs_dir'):
        candidates.append(Path(engine.training_service.runs_dir) / job_id)

    for cand in candidates:
        if cand.is_dir() and any((cand / f).is_file() for f in ('metrics.jsonl', 'progress.json', 'meta.json')):
            return cand
        nested = _resolve_metrics_run_dir(cand)
        if nested is not None:
            return nested
    return None


def _parse_stdout_telemetry(
    stdout_path: Path | None,
    *,
    max_points: int = 240,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Fallback parser extracting epoch metrics and progress from `stdout.log` when `metrics.jsonl` is absent."""
    if stdout_path is None or not stdout_path.is_file():
        return [], None
    try:
        lines = stdout_path.read_text(encoding='utf-8', errors='replace').splitlines()
    except OSError:
        return [], None

    series: list[dict[str, Any]] = []
    phase_dts: dict[str, list[float]] = {}
    phases_seen: list[str] = []
    cur_phase: str | None = None
    cur_epoch = 0
    cur_total = 0
    last_detail = ''
    last_non_empty = ''
    step_idx = 0

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        last_non_empty = line

        # 1. Agentic training epoch line (`[set_state_sft] epoch 3/12 (98.1s) loss=... val_exact=...`).
        m_ag = _AGENTIC_EPOCH_RE.match(line)
        if m_ag:
            phase, ep_s, tot_s, dt_s, rest = m_ag.groups()
            ep, tot, dt = int(ep_s), int(tot_s), float(dt_s)
            step_idx += 1
            point: dict[str, Any] = {'step': step_idx, 'epoch': ep}
            kv_vals: dict[str, float] = {}
            for k, v_s in _KV_FLOAT_RE.findall(rest):
                try:
                    val = float(v_s)
                except ValueError:
                    continue
                if k == 'ppl':
                    mapped = 'train_ppl'
                elif phase in ('set_state_sft', 'set_state_dagger', 'speak_state_sft'):
                    mapped = _AGENTIC_SHORT_KEY_MAP.get(k, k)
                else:
                    mapped = k
                point[f'{phase}_{mapped}'] = val
                kv_vals[k] = val
            series.append(point)

            if phase not in phases_seen:
                phases_seen.append(phase)
            phase_dts.setdefault(phase, []).append(dt)
            cur_phase, cur_epoch, cur_total = phase, ep, tot
            acc_val = kv_vals.get('val_exact', kv_vals.get('val_acc'))
            acc_txt = f' · val={acc_val * 100:.1f}%' if acc_val is not None else ''
            last_detail = f'Epoch {ep}/{tot}{acc_txt}'
            continue

        # 2. Agentic closed-loop eval line (`[post_sft] closed-loop (350 eps): success=... world=...`).
        m_ev = _AGENTIC_EVAL_RE.match(line)
        if m_ev:
            tag, _, rest = m_ev.groups()
            step_idx += 1
            point = {'step': step_idx}
            for k, v_s in _KV_FLOAT_RE.findall(rest):
                try:
                    val = float(v_s)
                except ValueError:
                    continue
                mapped = _EVAL_SHORT_KEY_MAP.get(k, k)
                point[f'{tag}_{mapped}'] = val
            if len(point) > 1:
                series.append(point)
            if tag not in phases_seen:
                phases_seen.append(tag)
            last_detail = line
            continue

        # 3. Generic script epoch line (`epoch 3/10 ... loss=0.42 val_acc=0.89`).
        m_gen = _GENERIC_EPOCH_RE.search(line)
        if m_gen:
            ep, tot = int(m_gen.group(1)), int(m_gen.group(2))
            kvs = _KV_FLOAT_RE.findall(line)
            if kvs:
                step_idx += 1
                point = {'step': step_idx, 'epoch': ep}
                for k, v_s in kvs:
                    try:
                        point[k.replace('/', '_')] = float(v_s)
                    except ValueError:
                        continue
                if len(point) > 2:
                    series.append(point)
            cur_phase = cur_phase or 'train'
            cur_epoch, cur_total = ep, tot
            last_detail = f'Epoch {ep}/{tot}'

    state = {
        'cur_phase': cur_phase,
        'cur_epoch': cur_epoch,
        'cur_total': cur_total,
        'phase_dts': phase_dts,
        'phases_seen': phases_seen,
        'last_detail': last_detail,
        'last_line': last_non_empty,
    }
    return series[-max_points:], state


def _extract_cmd_phase_plan(cmd: list[Any] | None) -> list[str]:
    """Infer ordered agentic training phases from CLI flags for multi-phase stdout ETA reporting."""
    if not isinstance(cmd, list) or not any('agentic' in str(c) and 'train.py' in str(c) for c in cmd):
        return []
    tokens = [str(c) for c in cmd]

    def _flag_val(flag: str, default: str | None = None) -> str | None:
        for i, t in enumerate(tokens):
            if t == flag and i + 1 < len(tokens):
                return tokens[i + 1]
            if t.startswith(flag + '='):
                return t.split('=', 1)[1]
        return default

    phase = _flag_val('--phase', 'all') or 'all'
    dagger_eps = int(_flag_val('--dagger-episodes', '250') or '0')
    rl_algo = (_flag_val('--rl-algo', 'cispo') or 'none').lower()
    rl_target_raw = _flag_val('--rl-target-updates')
    rl_eps_raw = _flag_val('--rl-episodes')
    rl_active = (
        rl_algo != 'none'
        and (rl_target_raw is None or int(rl_target_raw) > 0)
        and (rl_eps_raw is None or int(rl_eps_raw) > 0)
    )

    if phase == 'post_train':
        plan = ['pre_post_train']
        if dagger_eps > 0:
            plan.extend(['stepper_dagger', 'post_dagger'])
        if rl_active:
            plan.append('rl')
        return plan

    plan = ['set_state_sft', 'speak_state_sft', 'stepper_sft', 'post_sft']
    if phase == 'all' and dagger_eps > 0:
        plan.extend(['stepper_dagger', 'post_dagger'])
    if phase == 'all' and rl_active:
        plan.append('rl')
    return plan


def _synthesize_job_progress(
    job: dict[str, Any],
    run_dir: Path | None,
    telemetry: list[dict[str, Any]],
    stdout_state: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Build live progress & ETA for a standalone job from `progress.json`, `metrics.jsonl`, or stdout."""
    status = str(job.get('status') or '')
    now = time.time()
    start_ts = float(job.get('created_ts') or now)
    end_ts = float(job['finished_ts']) if job.get('finished_ts') else now
    elapsed = round(max(0.0, float(job.get('elapsed_sec') or (end_ts - start_ts))), 1)
    label = str(job.get('label') or job.get('job_id') or 'Job')

    if status in ('done', 'completed'):
        return {
            'phase': 'done',
            'phase_label': 'Completed',
            'stage_label': label,
            'stage_fraction': 1.0,
            'run_fraction': 1.0,
            'elapsed_sec': elapsed,
            'stage_eta_sec': 0.0,
            'detail': 'Completed',
            'done': True,
        }

    if status not in ('running', 'starting'):
        return None

    # 1. Native sub-epoch `progress.json` written by `_ProgressTracker` or `_TriggerProgressWriter`.
    if run_dir is not None:
        live = _read_stage_progress_json(run_dir)
        if live is not None:
            return {
                **live,
                'stage_label': live.get('stage_label') or label,
                'phase_label': live.get('phase_label') or label,
                'elapsed_sec': round(float(live.get('elapsed_sec') or elapsed), 1),
                'done': bool(live.get('done', False)),
            }

    # 2. Epoch progress from `meta.json` (`config.epochs`) + `metrics.jsonl` (`epoch`).
    if run_dir is not None and telemetry:
        meta = read_run_meta(run_dir)
        cfg = meta.get('config') if isinstance(meta.get('config'), dict) else {}
        total_ep = cfg.get('epochs')
        latest_ep = next((r.get('epoch') for r in reversed(telemetry) if isinstance(r.get('epoch'), (int, float))), None)
        if isinstance(total_ep, (int, float)) and total_ep > 0 and isinstance(latest_ep, (int, float)):
            frac = max(0.0, min(1.0, float(latest_ep) / float(total_ep)))
            eta = round(elapsed * (1.0 - frac) / frac, 1) if frac > 0.01 else None
            ep_total_int = int(total_ep)
            ep_whole = int(latest_ep)
            ep_rem = float(latest_ep) - ep_whole
            if ep_rem > 1e-6:
                cur_ep_int = min(ep_total_int, ep_whole + 1)
                ep_frac = max(0.0, min(1.0, ep_rem))
            else:
                cur_ep_int = max(1, min(ep_total_int, ep_whole))
                ep_frac = 1.0 if ep_whole > 0 else 0.0
            return {
                'stage_label': label,
                'phase_label': str(cfg.get('arch') or 'Training'),
                'epoch': cur_ep_int,
                'epochs_total': ep_total_int,
                'epoch_fraction': round(ep_frac, 4),
                'stage_fraction': round(frac, 4),
                'run_fraction': round(frac, 4),
                'elapsed_sec': elapsed,
                'stage_eta_sec': eta,
                'detail': f'Epoch {latest_ep:.2f}/{ep_total_int}' if latest_ep % 1 else f'Epoch {int(latest_ep)}/{ep_total_int}',
                'done': False,
            }

    # 3. Stdout-parsed epoch progress & phase ETA fallback.
    if stdout_state and stdout_state.get('cur_total', 0) > 0:
        cur_phase = str(stdout_state.get('cur_phase') or 'train')
        ep = int(stdout_state['cur_epoch'])
        tot = int(stdout_state['cur_total'])
        phase_frac = max(0.0, min(1.0, ep / max(1, tot)))
        dts = (stdout_state.get('phase_dts') or {}).get(cur_phase) or []
        avg_dt = (sum(dts) / len(dts)) if dts else (elapsed / max(1, ep))
        phase_eta = round(max(0.0, (tot - ep) * avg_dt), 1)
        out: dict[str, Any] = {
            'stage_label': label,
            'phase': cur_phase,
            'phase_label': _PHASE_LABELS.get(cur_phase, cur_phase.replace('_', ' ')),
            'stage_fraction': round(phase_frac, 4),
            'elapsed_sec': elapsed,
            'stage_eta_sec': phase_eta,
            'detail': stdout_state.get('last_detail') or f'Epoch {ep}/{tot}',
            'done': False,
        }
        plan = _extract_cmd_phase_plan(job.get('command'))
        if len(plan) > 1 and cur_phase in plan:
            idx = plan.index(cur_phase)
            if ep >= tot and idx + 1 < len(plan):
                next_phase = plan[idx + 1]
                next_label = _PHASE_LABELS.get(next_phase, next_phase.replace('_', ' '))
                out['phase'] = next_phase
                out['phase_label'] = next_label
                out['stage_fraction'] = None
                out['indeterminate'] = True
                out['stage_eta_sec'] = None
                out['stages_done'] = idx + 1
                out['stages_total'] = len(plan)
                out['run_fraction'] = round((idx + 1) / len(plan), 4)
                out['detail'] = f"Finished {_PHASE_LABELS.get(cur_phase, cur_phase)} · running {next_label}…"
            else:
                out['stages_done'] = idx
                out['stages_total'] = len(plan)
                out['run_fraction'] = round(max(0.0, min(1.0, (idx + phase_frac) / len(plan))), 4)
        return out

    # 4. Indeterminate running job (e.g. startup phase or diagnostic script without epoch counts).
    last_line = (stdout_state or {}).get('last_line') or ''
    if len(last_line) > 120:
        last_line = last_line[:117] + '...'
    return {
        'stage_label': label,
        'phase_label': str(job.get('kind') or 'Job').replace('_', ' ').title(),
        'stage_fraction': None,
        'indeterminate': True,
        'elapsed_sec': elapsed,
        'stage_eta_sec': None,
        'detail': last_line or 'Running…',
        'done': False,
    }


def _external_run_status(run_dir: Path, meta: dict[str, Any]) -> str:
    """Reconcile whether an unlinked `data/runs/` directory is still actively running."""
    status = str(meta.get('status') or 'unknown')
    if status != 'running':
        return status
    prog = _read_json_safe(run_dir / 'progress.json')
    if prog and prog.get('done'):
        return 'done'
    pid = meta.get('pid')
    if isinstance(pid, int) and pid > 0:
        return 'running' if _is_pid_alive(pid) else 'stopped'
    # Older runs without `pid` in `meta.json`: rely on recent file modification time.
    newest_mtime = 0.0
    for fname in ('progress.json', 'metrics.jsonl', 'meta.json'):
        fp = run_dir / fname
        if fp.is_file():
            try:
                newest_mtime = max(newest_mtime, fp.stat().st_mtime)
            except OSError:
                pass
    return 'running' if (time.time() - newest_mtime) <= _EXTERNAL_STALE_SEC else 'done'


def _resolve_external_run_dir(engine: PipelineEngine, ext_job_id: str) -> Path | None:
    """Resolve an `ext:<dir_name>` synthetic job ID safely within known `data/runs/` roots."""
    if not ext_job_id.startswith('ext:'):
        return None
    name = ext_job_id[4:]
    if not name or '/' in name or '\\' in name or '..' in name:
        return None
    for root in _runs_search_roots(engine):
        cand = root / name
        if cand.is_dir() and any((cand / f).is_file() for f in ('meta.json', 'metrics.jsonl', 'progress.json')):
            return cand
    return None


def _list_standalone_jobs(engine: PipelineEngine, *, limit: int = 15) -> list[dict[str, Any]]:
    """List recent standalone `TrainingService` jobs and unlinked `data/runs/` runs, newest-first."""
    ts = engine.training_service
    if ts is None:
        return []

    owned_job_ids, owned_labels, owned_dir_tokens = _collect_pipeline_owned_refs(engine)
    items: list[tuple[float, str, dict[str, Any]]] = []
    linked_run_dirs: set[Path] = set()

    # 1. Standalone `TrainingService` jobs (excluding those spawned by pipeline stages).
    raw_jobs = ts.list_jobs(limit=max(40, int(limit) * 3)) if hasattr(ts, 'list_jobs') else []
    for job in raw_jobs:
        jid = str(job.get('job_id') or '')
        lbl = str(job.get('label') or jid)
        run_dir = _resolve_job_run_dir(engine, job)
        if run_dir is not None:
            try:
                linked_run_dirs.add(run_dir.resolve())
            except OSError:
                pass
        if (
            jid in owned_job_ids
            or lbl in owned_labels
            or (
                run_dir is not None
                and (
                    _is_owned_dir_name(run_dir.name, owned_dir_tokens)
                    or _is_owned_dir_name(run_dir.parent.name, owned_dir_tokens)
                )
            )
        ):
            continue
        created_ts = float(job.get('created_ts') or 0.0)
        end_ts = float(job['finished_ts']) if job.get('finished_ts') else time.time()
        items.append(
            (
                created_ts,
                jid,
                {
                    'job_id': jid,
                    'id': jid,
                    'label': lbl,
                    'kind': str(job.get('kind') or 'custom_script'),
                    'status': str(job.get('status') or 'unknown'),
                    'created_at': job.get('created_at') or '',
                    'finished_at': job.get('finished_at'),
                    'elapsed_sec': round(max(0.0, end_ts - created_ts), 1) if created_ts else 0.0,
                    'run_dir': str(run_dir) if run_dir is not None else job.get('run_dir'),
                    'is_standalone': True,
                    'stoppable': True,
                },
            )
        )

    # 2. Unlinked runs in `data/runs/` started outside `TrainingService` (e.g. direct terminal CLI).
    for root in _runs_search_roots(engine):
        if not root.is_dir():
            continue
        for entry in root.iterdir():
            if not entry.is_dir():
                continue
            if _is_owned_dir_name(entry.name, owned_dir_tokens):
                continue
            try:
                resolved = entry.resolve()
            except OSError:
                continue
            if resolved in linked_run_dirs:
                continue
            if not any((entry / f).is_file() for f in ('meta.json', 'metrics.jsonl')):
                continue
            meta = read_run_meta(entry)
            st = _external_run_status(entry, meta)
            try:
                fallback_ts = (entry / 'meta.json').stat().st_mtime if (entry / 'meta.json').is_file() else entry.stat().st_mtime
            except OSError:
                fallback_ts = 0.0
            started_ts = float(meta.get('started_ts') or fallback_ts)
            finished_ts = float(meta['finished_ts']) if meta.get('finished_ts') else (time.time() if st == 'running' else fallback_ts)
            ext_id = f'ext:{entry.name}'
            items.append(
                (
                    started_ts,
                    ext_id,
                    {
                        'job_id': ext_id,
                        'id': ext_id,
                        'label': str(meta.get('run_name') or entry.name),
                        'kind': 'external',
                        'status': st,
                        'created_at': str(meta.get('started_at') or ''),
                        'finished_at': meta.get('finished_at'),
                        'elapsed_sec': round(max(0.0, finished_ts - started_ts), 1) if started_ts else 0.0,
                        'run_dir': str(entry),
                        'is_standalone': True,
                        'stoppable': False,
                    },
                )
            )

    items.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return [item[2] for item in items[: max(1, int(limit))]]


def _format_job_detail(
    engine: PipelineEngine,
    job_id: str,
    *,
    tail_lines: int = 80,
) -> dict[str, Any]:
    """Build live telemetry, progress, and status detail for a standalone job or external `data/runs/` run."""
    if job_id.startswith('ext:'):
        run_dir = _resolve_external_run_dir(engine, job_id)
        if run_dir is None:
            raise KeyError(f'External run not found: {job_id}')
        meta = read_run_meta(run_dir)
        status = _external_run_status(run_dir, meta)
        telemetry = _load_telemetry_series(run_dir)
        started_ts = float(meta.get('started_ts') or 0.0)
        finished_ts = float(meta['finished_ts']) if meta.get('finished_ts') else None
        fake_job = {
            'job_id': job_id,
            'label': str(meta.get('run_name') or run_dir.name),
            'kind': 'external',
            'status': status,
            'created_ts': started_ts or time.time(),
            'finished_ts': finished_ts,
        }
        progress = _synthesize_job_progress(fake_job, run_dir, telemetry, None)
        return {
            'ok': True,
            'is_standalone': True,
            'stoppable': False,
            'job_id': job_id,
            'run_id': job_id,
            'label': fake_job['label'],
            'kind': 'external',
            'status': status,
            'created_at': str(meta.get('started_at') or ''),
            'finished_at': meta.get('finished_at'),
            'elapsed_sec': progress.get('elapsed_sec', 0.0) if progress else 0.0,
            'run_dir': str(run_dir),
            'config': meta.get('config') or {},
            'error': None,
            'telemetry': telemetry,
            'telemetry_source': 'metrics_jsonl' if telemetry else 'none',
            'progress': progress,
            'stdout_tail': '',
            'stderr_tail': '',
        }

    ts = engine.training_service
    if ts is None or not hasattr(ts, 'get_job_status'):
        raise KeyError(f'Job not found: {job_id}')
    try:
        job = ts.get_job_status(job_id, tail_lines=tail_lines)
    except FileNotFoundError as exc:
        raise KeyError(str(exc)) from exc

    run_dir = _resolve_job_run_dir(engine, job)
    telemetry = _load_telemetry_series(run_dir) if run_dir is not None else []
    telemetry_source = 'metrics_jsonl' if telemetry else 'none'

    stdout_path = Path(job['stdout_log']) if job.get('stdout_log') else None
    stdout_state: dict[str, Any] | None = None
    if not telemetry or (run_dir is None or not (run_dir / 'progress.json').is_file()):
        parsed_rows, stdout_state = _parse_stdout_telemetry(stdout_path)
        if not telemetry and parsed_rows:
            telemetry = parsed_rows
            telemetry_source = 'stdout'

    progress = _synthesize_job_progress(job, run_dir, telemetry, stdout_state)
    error_text: str | None = None
    if job.get('status') == 'failed':
        stderr_tail = (job.get('stderr_tail') or '').strip()
        stdout_tail = (job.get('stdout_tail') or '').strip()
        snippet = stderr_tail or stdout_tail
        if snippet:
            error_text = snippet[-420:]
        elif job.get('exit_code') not in (None, 0):
            error_text = f"Job exited with code {job['exit_code']}"

    meta_cfg = read_run_meta(run_dir).get('config', {}) if run_dir is not None else {}
    return {
        'ok': True,
        'is_standalone': True,
        'stoppable': True,
        'job_id': job['job_id'],
        'run_id': job['job_id'],
        'label': str(job.get('label') or job['job_id']),
        'kind': str(job.get('kind') or 'custom_script'),
        'status': str(job.get('status') or 'unknown'),
        'created_at': str(job.get('created_at') or ''),
        'finished_at': job.get('finished_at'),
        'elapsed_sec': float(job.get('elapsed_sec') or 0.0),
        'exit_code': job.get('exit_code'),
        'command': job.get('command') or [],
        'run_dir': str(run_dir) if run_dir is not None else job.get('run_dir'),
        'config': meta_cfg or (job.get('metadata') or {}),
        'error': error_text,
        'telemetry': telemetry,
        'telemetry_source': telemetry_source,
        'progress': progress,
        'stdout_tail': _tail_text(stdout_path, lines=min(tail_lines, 30)) if stdout_path else '',
        'stderr_tail': job.get('stderr_tail') or '',
    }


def _run_git(repo_dir: Path, args: list[str], *, timeout: float = 5.0) -> tuple[int, str]:
    """Run a read-only git command inside `repo_dir`, returning `(returncode, stdout)`."""
    try:
        proc = subprocess.run(
            ['git', *args],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout
    except (OSError, subprocess.SubprocessError):
        return 1, ''


def _git_commits_for_repo(
    repo_dir: Path,
    repo_label: str,
    rel_paths: list[str],
    *,
    since_sha: str = '',
    since_ts: str = '',
    limit: int = 30,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], str]:
    """Collect recent git commits and dirty files for `rel_paths` inside one repository."""
    if not repo_dir.is_dir():
        return [], [], ''
    rc, head_out = _run_git(repo_dir, ['rev-parse', '--short', 'HEAD'])
    if rc != 0:
        return [], [], ''
    head_sha = head_out.strip()

    # Build revision range from baseline SHA when valid, otherwise fall back to snapshot timestamp.
    rev_args: list[str] = []
    if since_sha:
        chk_rc, _ = _run_git(repo_dir, ['rev-parse', '--verify', '--quiet', f'{since_sha}^{{commit}}'])
        if chk_rc == 0:
            rev_args = [f'{since_sha}..HEAD']
        elif since_ts:
            rev_args = [f'--since={since_ts}']
    elif since_ts:
        rev_args = [f'--since={since_ts}']

    # Query commit log scoped to watched paths when provided.
    cmd = ['log', *rev_args, f'-n{limit}', '--format=%H%x1f%h%x1f%aI%x1f%an%x1f%s']
    if rel_paths:
        cmd.extend(['--', *rel_paths])
    rc, log_out = _run_git(repo_dir, cmd)
    commits: list[dict[str, Any]] = []
    if rc == 0:
        for line in log_out.splitlines():
            parts = line.split('\x1f')
            if len(parts) < 5:
                continue
            commits.append(
                {
                    'repo': repo_label,
                    'sha': parts[0],
                    'short_sha': parts[1],
                    'date': parts[2],
                    'author': parts[3],
                    'subject': parts[4],
                }
            )

    # Check uncommitted local edits affecting the same watched paths.
    status_cmd = ['status', '--porcelain']
    if rel_paths:
        status_cmd.extend(['--', *rel_paths])
    s_rc, status_out = _run_git(repo_dir, status_cmd)
    dirty_files: list[dict[str, str]] = []
    if s_rc == 0:
        for line in status_out.splitlines():
            if len(line) < 4:
                continue
            dirty_files.append({'repo': repo_label, 'path': line[3:].strip()})

    return commits, dirty_files, head_sha


def collect_stage_code_commits(
    engine: PipelineEngine,
    track_id: str,
    stage_id: str,
    *,
    snapshot_id: str | None = None,
    limit: int = 30,
) -> dict[str, Any]:
    """Return git commit messages and uncommitted file edits since a stage's baseline snapshot."""
    track = engine.get_track(track_id)
    stage_def = next((s for s in track.stages if s.stage_id == stage_id), None)
    if stage_def is None:
        raise KeyError(f'Unknown stage {stage_id!r} on track {track_id!r}')

    snap = engine.store.get_snapshot(snapshot_id) if snapshot_id else engine.store.get_latest(track_id, stage_id)
    base_sha = str(snap.get('code_sha') or '').strip() if snap else ''
    since_ts = str(snap.get('created_at') or '').strip() if snap else ''

    # Partition the stage's watched dependency files by repository root.
    ettin_root = engine.repo_root.resolve()
    vh_root = engine.voice_harness_root.resolve()
    ettin_paths: list[str] = []
    vh_paths: list[str] = []
    watched: list[dict[str, str]] = []
    seen_watched: set[tuple[str, str]] = set()
    for dep in stage_def.code_dependency_files():
        p = Path(dep).resolve()
        try:
            rel = p.relative_to(ettin_root).as_posix()
            if ('ettin', rel) not in seen_watched:
                seen_watched.add(('ettin', rel))
                ettin_paths.append(rel)
                watched.append({'repo': 'ettin', 'path': rel})
            continue
        except ValueError:
            pass
        try:
            rel = p.relative_to(vh_root).as_posix()
            if ('voice-harness', rel) not in seen_watched:
                seen_watched.add(('voice-harness', rel))
                vh_paths.append(rel)
                watched.append({'repo': 'voice-harness', 'path': rel})
        except ValueError:
            pass

    all_commits: list[dict[str, Any]] = []
    dirty_all: list[dict[str, str]] = []

    # Query ettin repo commits (scoped to watched files if defined, else repo-wide since base_sha).
    ettin_commits, ettin_dirty, ettin_head = _git_commits_for_repo(
        ettin_root,
        'ettin',
        ettin_paths,
        since_sha=base_sha,
        since_ts=since_ts,
        limit=limit,
    )
    all_commits.extend(ettin_commits)
    dirty_all.extend(ettin_dirty)

    # Query voice-harness commits when this stage depends on files in voice-harness.
    if vh_paths:
        vh_commits, vh_dirty, _ = _git_commits_for_repo(
            vh_root,
            'voice-harness',
            vh_paths,
            since_ts=since_ts,
            limit=limit,
        )
        all_commits.extend(vh_commits)
        dirty_all.extend(vh_dirty)

    # Deduplicate and sort newest-first across both repositories.
    def _sort_key(item: dict[str, Any]) -> float:
        try:
            return datetime.fromisoformat(str(item.get('date') or '')).timestamp()
        except ValueError:
            return 0.0

    deduped: list[dict[str, Any]] = []
    seen_commits: set[tuple[str, str]] = set()
    for c in sorted(all_commits, key=_sort_key, reverse=True):
        key = (c['repo'], c['sha'])
        if key not in seen_commits:
            seen_commits.add(key)
            deduped.append(c)
            if len(deduped) >= limit:
                break

    return {
        'ok': True,
        'track': track_id,
        'stage_id': stage_id,
        'snapshot_id': snap['id'] if snap else None,
        'base_sha': base_sha,
        'head_sha': ettin_head,
        'since': since_ts,
        'commits': deduped,
        'dirty_files': dirty_all,
        'watched_files': watched,
    }


def build_ui_status_payload(
    engine: PipelineEngine,
    *,
    track_id: str = 'agentic',
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the `/api/pipeline/status` JSON payload tailored for both CLI/MCP and the dashboard tab."""
    raw = engine.status(track_id, params=params)
    active_run = raw.get('active_run')
    pending_runs = raw.get('pending_agent_runs') or []
    pending_by_stage = {r.get('current_stage'): r for r in pending_runs if r.get('current_stage')}
    gpu_lock = raw.get('gpu_lock')

    # Enrich each stage with history snapshots and dashboard-compatible status/staleness keys.
    ui_stages: list[dict[str, Any]] = []
    for st in raw['stages']:
        stage_id = st['stage_id']
        latest = st.get('latest')
        deployed = st.get('deployed')
        staleness = st.get('staleness') or {}
        history = engine.store.list_snapshots(track_id, stage_id, limit=15)
        latest_any = history[0] if history else None

        delta_count = staleness.get('delta_count')
        if delta_count is None and stage_id in pending_by_stage:
            p_res = (pending_by_stage[stage_id].get('stage_results') or {}).get(stage_id) or {}
            payload = p_res.get('payload') if isinstance(p_res, dict) else {}
            if isinstance(payload, dict) and payload.get('uncached_turns') is not None:
                delta_count = payload.get('uncached_turns')

        upstream_latest = staleness.get('upstream_latest') or {}
        missing_upstream = bool(st.get('upstream_ids')) and any(
            upstream_latest.get(u) is None for u in (st.get('upstream_ids') or ())
        )

        # Derive clear stage badge state (distinguish waiting on upstream from actionable staleness).
        if active_run is not None and active_run.get('current_stage') == stage_id:
            ui_status = 'running'
        elif stage_id in pending_by_stage:
            ui_status = 'awaiting_agent'
        elif latest_any is not None and latest_any.get('status') == 'failed' and (
            latest is None or latest_any.get('version', 0) > latest.get('version', 0)
        ):
            ui_status = 'gate_failed'
        elif latest is None and missing_upstream and not delta_count:
            ui_status = 'waiting_upstream'
        elif staleness.get('stale') or (delta_count or 0) > 0:
            ui_status = 'stale'
        elif latest is not None:
            ui_status = 'up_to_date'
        else:
            ui_status = 'never_run'

        delta_label = str(staleness.get('delta_label') or '').strip()
        if not delta_label and ui_status == 'waiting_upstream':
            first_missing = next((u for u in (st.get('upstream_ids') or ()) if upstream_latest.get(u) is None), '')
            delta_label = f'Waiting on {first_missing}' if first_missing else 'Waiting on upstream'

        flat_metrics = _flatten_metrics(latest.get('metrics') if latest else None)
        latest_samples = _build_sample_breakdown(engine.store, latest)
        latest_raw_metrics = (latest.get('metrics') or {}) if latest else {}
        latest_eval_diff = None
        latest_gaps_details: list[dict[str, Any]] | None = None
        if latest and stage_id == '06_export_eval':
            latest_raw_metrics, latest_eval_diff = _enrich_stage6_report_metrics(latest)
        elif latest and stage_id == '02_curate_swarm':
            latest_gaps_details = _read_stage2_harness_gaps_details(latest)
        snap_enriched = (
            {
                **latest,
                'snapshot_id': latest['id'],
                'git_sha': latest.get('code_sha', ''),
                'metrics': flat_metrics,
                'raw_metrics': latest_raw_metrics,
                'sample_breakdown': latest_samples,
                **({'eval_diff': latest_eval_diff} if stage_id == '06_export_eval' else {}),
                **({'harness_gaps_details': latest_gaps_details} if stage_id == '02_curate_swarm' else {}),
            }
            if latest
            else None
        )
        history_enriched = []
        for h in history:
            h_raw_m = h.get('metrics') or {}
            h_eval_diff = None
            h_gaps: list[dict[str, Any]] | None = None
            if stage_id == '06_export_eval':
                h_raw_m, h_eval_diff = _enrich_stage6_report_metrics(h)
            elif stage_id == '02_curate_swarm':
                h_gaps = _read_stage2_harness_gaps_details(h)
            history_enriched.append({
                'id': h['id'],
                'snapshot_id': h['id'],
                'version': h['version'],
                'version_label': h.get('version_label', ''),
                'name': h.get('name', ''),
                'display_name': h.get('display_name') or format_display_name(h.get('version_label', ''), h.get('name', ''), h['id']),
                'status': h['status'],
                'code_sha': h.get('code_sha', ''),
                'git_sha': h.get('code_sha', ''),
                'code_fingerprint': h.get('code_fingerprint', ''),
                'note': h.get('note', ''),
                'pinned': h.get('pinned', False),
                'created_at': h.get('created_at', ''),
                'params': h.get('params') or {},
                'metrics': _flatten_metrics(h.get('metrics')),
                'raw_metrics': h_raw_m,
                'sample_breakdown': _build_sample_breakdown(engine.store, h),
                **({'eval_diff': h_eval_diff} if stage_id == '06_export_eval' else {}),
                **({'harness_gaps_details': h_gaps} if stage_id == '02_curate_swarm' else {}),
            })

        pending_run = pending_by_stage.get(stage_id)
        pending_payload = (
            ((pending_run.get('stage_results') or {}).get(stage_id) or {}).get('payload')
            if pending_run is not None
            else None
        )
        reprocess_hint = bool(
            staleness.get('all_samples_stale')
            or (isinstance(pending_payload, dict) and pending_payload.get('reprocess_all'))
        )
        base_cmd = '/pipeline-curate --reprocess-all' if reprocess_hint else '/pipeline-curate'
        agent_cmd = f"{base_cmd} (resume {pending_run['run_id']})" if pending_run is not None else base_cmd

        entry = {
            **st,
            'id': stage_id,
            'number': st['order'],
            'title': st['label'],
            'status': ui_status,
            'stale_count': int(delta_count or 0),
            'delta_count': int(delta_count or 0),
            'delta_label': delta_label,
            'code_changed': bool(staleness.get('code_changed', False)),
            'all_samples_stale': bool(staleness.get('all_samples_stale', False)),
            'uncurated_count': int(delta_count or 0) if st.get('requires_agent') else 0,
            'agent_command': agent_cmd if st.get('requires_agent') else None,
            'snapshot_id': latest['id'] if latest else None,
            'current_snapshot': snap_enriched,
            'latest_snapshot': snap_enriched,
            'deployed_snapshot': deployed,
            'git_sha': latest.get('code_sha', '') if latest else '',
            'updated_at': latest.get('created_at', '') if latest else '',
            'metrics': flat_metrics,
            'raw_metrics': latest_raw_metrics,
            'sample_breakdown': latest_samples,
            'snapshots': history_enriched,
            **({'eval_diff': latest_eval_diff} if stage_id == '06_export_eval' else {}),
            **({'harness_gaps_details': latest_gaps_details} if stage_id == '02_curate_swarm' else {}),
        }
        ui_stages.append(entry)

    # Identify the pre-deploy candidate stage generically (works for both 7-stage agentic and 4-stage trigger).
    deploy_stage = next((s for s in ui_stages if s.get('manual_gate')), None)
    cand_stage_id = (
        deploy_stage['upstream_ids'][0]
        if (deploy_stage is not None and deploy_stage.get('upstream_ids'))
        else '06_export_eval'
    )
    cand_entry = next((s for s in ui_stages if s['stage_id'] == cand_stage_id), None)

    # Build explicit candidate object for the Deploy card.
    candidate: dict[str, Any] | None = None
    if cand_entry is not None and cand_entry.get('current_snapshot') is not None:
        s_cand = cand_entry['current_snapshot']
        val = s_cand.get('validation') or {}
        gate_passed = bool(val.get('ok', s_cand.get('status') == 'passed')) and cand_entry['status'] != 'gate_failed'
        eval_diff = s_cand.get('eval_diff')
        if eval_diff is None and s_cand.get('artifact_dir'):
            diff_file = Path(s_cand['artifact_dir']) / 'eval_diff.json'
            if diff_file.is_file():
                try:
                    eval_diff = json.loads(diff_file.read_text(encoding='utf-8'))
                except Exception:
                    eval_diff = None
        # Resolve exact per-slot model_ids exported by this candidate snapshot (artifact dir + model_versions lineage).
        cand_slots: dict[str, str] = {}
        if s_cand.get('artifact_dir'):
            art_root = Path(s_cand['artifact_dir'])
            exp_root = art_root / 'exported'
            slot_dirs = {
                'trigger': [exp_root / 'trigger', art_root / 'exported_trigger', art_root / 'trigger'],
                'stepper': [exp_root / 'stepper', art_root / 'stepper'],
                'set_state': [exp_root / 'set_state', art_root / 'set_state'],
                'speak_state': [exp_root / 'speak_state', art_root / 'speak_state'],
            }
            for slot_key, candidates in slot_dirs.items():
                for slot_dir in candidates:
                    if not slot_dir.is_dir():
                        continue
                    slot_card = read_model_card(slot_dir) or {}
                    mid = str(slot_card.get('model_id') or '').strip()
                    if mid:
                        cand_slots[slot_key] = mid
                        break
        for slot_key in ('trigger', 'stepper', 'set_state', 'speak_state'):
            if slot_key in cand_slots:
                continue
            for mv in engine.store.list_model_versions(slot_key, limit=20):
                lineage = (mv.get('card') or {}).get('lineage') or {}
                if lineage.get('stage_snapshot_id') == s_cand['id'] and mv.get('model_id'):
                    cand_slots[slot_key] = str(mv['model_id'])
                    break

        deployed_cand = cand_entry.get('deployed_snapshot')
        is_deployed = bool(deployed_cand and deployed_cand.get('id') == s_cand['id'])
        cand_vlabel = str(s_cand.get('version_label') or '')
        cand_name = str(s_cand.get('name') or '')
        candidate = {
            'snapshot_id': s_cand['id'],
            'release_id': s_cand['id'],
            'version_label': cand_vlabel,
            'name': cand_name,
            'display_name': format_display_name(cand_vlabel, cand_name, s_cand['id']),
            'note': str(s_cand.get('note') or ''),
            'slots': cand_slots,
            'is_deployed': is_deployed,
            'export_stage_id': cand_stage_id,
            'deploy_stage_id': deploy_stage['stage_id'] if deploy_stage is not None else '07_deploy',
            'git_sha': s_cand.get('code_sha', ''),
            'created_at': s_cand.get('created_at', ''),
            'status': 'passed' if gate_passed else 'gate_failed',
            'gate_passed': gate_passed,
            'metrics': s_cand.get('metrics') or {},
            'raw_metrics': s_cand.get('raw_metrics') or {},
            'eval_diff': eval_diff,
        }

    # Collect standalone TrainingService jobs and external `data/runs/` runs not owned by pipeline_runs.
    standalone_jobs = _list_standalone_jobs(engine, limit=15)
    lock_job_id = str(gpu_lock.get('job_id')) if isinstance(gpu_lock, dict) and gpu_lock.get('job_id') else None
    active_job = next(
        (j for j in standalone_jobs if j.get('job_id') == lock_job_id and j.get('status') in ('running', 'starting')),
        None,
    ) or next(
        (j for j in standalone_jobs if j.get('status') in ('running', 'starting')),
        None,
    )

    return {
        'ok': True,
        **raw,
        'tracks': [t['track_id'] for t in engine.list_tracks()],
        'stages': ui_stages,
        'candidate': candidate,
        'version_suggestions': engine.store.suggest_next_version(track_id),
        'active_job': active_job,
        'recent_jobs': standalone_jobs,
        'gpu': {
            'busy': gpu_lock is not None,
            'status': 'busy' if gpu_lock is not None else 'idle',
            'lock': gpu_lock,
        },
        'gpu_status': 'busy' if gpu_lock is not None else 'idle',
    }


def _forward_rollback(
    harness_url: str,
    *,
    harness_mode: str = 'agentic',
    history_index: int | None = None,
    restart: bool = True,
) -> dict[str, Any]:
    """Forward a lineup rollback request to `voice-harness` `POST /api/models/rollback-lineup`."""
    url = f"{harness_url.rstrip('/')}/api/models/rollback-lineup"
    body: dict[str, Any] = {'harness_mode': harness_mode, 'restart': bool(restart)}
    if history_index is not None:
        body['history_index'] = int(history_index)
    payload = json.dumps(body).encode('utf-8')
    req = urllib.request.Request(
        url,
        data=payload,
        method='POST',
        headers={'Content-Type': 'application/json', 'Accept': 'application/json'},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode('utf-8'))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode('utf-8', errors='replace')
        raise RuntimeError(f'Harness rollback returned HTTP {exc.code}: {body[:300]}') from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f'Could not reach voice-harness at {url}: {exc}') from exc


def _best_effort_sync_harness_note(
    harness_url: str,
    model_type: str,
    model_id: str,
    *,
    note: str | None = None,
    pinned: bool | None = None,
    name: str | None = None,
    version_label: str | None = None,
) -> bool:
    """Best-effort propagate note/pinned/name/version_label updates to `runtime-host` if installed."""
    if not harness_url:
        return False
    url = f'{harness_url.rstrip("/")}/api/models/{model_type}/{model_id}/note'
    payload: dict[str, Any] = {}
    if note is not None:
        payload['note'] = note
    if pinned is not None:
        payload['pinned'] = pinned
    if name is not None:
        payload['name'] = name
    if version_label is not None:
        payload['version_label'] = version_label
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode('utf-8'),
        method='POST',
        headers={'Content-Type': 'application/json', 'Accept': 'application/json'},
    )
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status == 200
    except Exception:
        return False


class ComboEvalManager:
    """Manages async OpenVINO mix-and-match evaluations across arbitrary `(stepper, set_state, speak_state)` mixes."""

    def __init__(self, engine: PipelineEngine) -> None:
        self.engine = engine
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def _resolve_model_dir(self, slot: str, model_id: str) -> tuple[Path, str]:
        """Resolve `model_id` (`default` or workstation `model_id`) to `(artifact_dir, context_mode)`."""
        mid = str(model_id or '').strip()
        if not mid or mid == 'default' or mid.startswith('default:'):
            folder = self.engine.voice_harness_root / 'models' / 'agentic' / slot
        else:
            rec = self.engine.store.get_model_version(mid)
            if rec is None:
                raise KeyError(f'Unknown workstation {slot} model_id: {mid!r}')
            if rec['model_type'] != slot:
                raise ValueError(f'Model {mid!r} has type {rec["model_type"]!r}, expected {slot!r}')
            folder = Path(rec['artifact_dir'])
        if not folder.is_dir() or not (folder / f'{slot}.onnx').is_file():
            raise FileNotFoundError(f'Exported {slot} artifacts not found at {folder}')
        meta = _read_json_safe(folder / 'meta.json') or {}
        ctx_mode = str(meta.get('context_mode') or 'standard')
        return folder, ctx_mode

    def _resolve_eval_bundle(self, override: str | None = None) -> tuple[Path | None, str]:
        if override:
            p = Path(str(override))
            return (p if p.is_file() else None), ''
        s3 = self.engine.store.get_latest('agentic', '03_dataset_build')
        if s3 is not None and s3.get('artifact_dir'):
            cand = Path(s3['artifact_dir']) / 'dataset_bundle.pt'
            if cand.is_file():
                return cand, str(s3['id'])
        return None, ''

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            ids = list(self._jobs.keys())
        return [self.get_job(eid) for eid in reversed(ids) if self.get_job(eid) is not None]

    def get_job(self, eval_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(eval_id)
            if job is None:
                return None
            out = dict(job)
        metrics_dir = out.get('metrics_dir')
        if metrics_dir and out.get('status') == 'running':
            prog = _read_json_safe(Path(metrics_dir) / 'progress.json')
            if prog:
                out['progress'] = prog
        return out

    def start(
        self,
        stepper_id: str,
        set_state_id: str,
        speak_state_id: str,
        *,
        test_episodes: int | None = None,
        e2e_episodes: int = 40,
        eval_bundle: str | None = None,
        force: bool = False,
        sync: bool = False,
    ) -> dict[str, Any]:
        """Return cached combo eval or launch an OpenVINO `--eval-only` job for the requested 3-model mix."""
        bundle_path, dataset_snap_id = self._resolve_eval_bundle(eval_bundle)
        eff_test_eps = int(test_episodes) if test_episodes is not None else 0

        if not force:
            cached = self.engine.store.get_combo_eval(
                stepper_id,
                set_state_id,
                speak_state_id,
                dataset_snapshot_id=dataset_snap_id or None,
            )
            if cached is not None:
                return {'cached': True, 'status': 'done', 'eval': cached}

        # Resolve local artifact directories and enforce matching context_mode before starting.
        st_dir, st_ctx = self._resolve_model_dir('stepper', stepper_id)
        set_dir, set_ctx = self._resolve_model_dir('set_state', set_state_id)
        spk_dir, spk_ctx = self._resolve_model_dir('speak_state', speak_state_id)
        modes = {'stepper': st_ctx, 'set_state': set_ctx, 'speak_state': spk_ctx}
        if len(set(modes.values())) > 1:
            detail = ', '.join(f'{k}={v}' for k, v in modes.items())
            raise ValueError(f'Incompatible context_mode across combo: {detail}')

        eval_id = f'eval_{uuid.uuid4().hex[:10]}'
        work_dir = self.engine.store.cache_dir / 'combo_evals' / eval_id
        work_dir.mkdir(parents=True, exist_ok=True)
        report_path = work_dir / 'report.json'
        metrics_dir = work_dir / 'metrics'

        job_rec: dict[str, Any] = {
            'eval_id': eval_id,
            'status': 'running',
            'stepper_id': stepper_id,
            'set_state_id': set_state_id,
            'speak_state_id': speak_state_id,
            'dataset_snapshot_id': dataset_snap_id,
            'test_episodes': eff_test_eps,
            'e2e_episodes': int(e2e_episodes),
            'metrics_dir': str(metrics_dir),
            'started_at': utc_now_iso(),
            'finished_at': None,
            'error': None,
            'eval': None,
            'progress': None,
        }
        with self._lock:
            self._jobs[eval_id] = job_rec

        def _worker() -> None:
            try:
                py_exe = str(resolve_export_python())
                if self.engine.training_service is not None and getattr(self.engine.training_service, 'export_python', None):
                    py_exe = str(self.engine.training_service.export_python)
                script = self.engine.voice_harness_root / 'training' / 'agentic' / 'export.py'
                cmd = [
                    py_exe,
                    str(script),
                    '--eval-only',
                    '--stepper-dir', str(st_dir),
                    '--set-state-dir', str(set_dir),
                    '--speak-state-dir', str(spk_dir),
                    '--test-episodes', str(eff_test_eps),
                    '--e2e-episodes', str(int(e2e_episodes)),
                    '--report-out', str(report_path),
                    '--metrics-dir', str(metrics_dir),
                ]
                if bundle_path is not None:
                    cmd.extend(['--eval-bundle', str(bundle_path)])

                env = dict(os.environ)
                env.setdefault('PYTHONUTF8', '1')
                env.setdefault('PYTHONIOENCODING', 'utf-8')
                proc = subprocess.run(
                    cmd,
                    cwd=str(self.engine.voice_harness_root),
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding='utf-8',
                    errors='replace',
                )
                if proc.returncode != 0:
                    err = (proc.stderr or proc.stdout or f'exit code {proc.returncode}')[-1200:]
                    raise RuntimeError(f'Combo eval failed: {err}')
                report = _read_json_safe(report_path) or {}
                saved = self.engine.store.record_combo_eval(
                    stepper_id,
                    set_state_id,
                    speak_state_id,
                    test_eval=report.get('test_eval') or {},
                    e2e=report.get('e2e_eval') or {},
                    golden_real=report.get('golden_real_eval') or {},
                    latency=report.get('latency_summary') or {},
                    dataset_snapshot_id=dataset_snap_id,
                )
                with self._lock:
                    self._jobs[eval_id]['status'] = 'done'
                    self._jobs[eval_id]['eval'] = saved
                    self._jobs[eval_id]['finished_at'] = utc_now_iso()
            except Exception as exc:
                with self._lock:
                    self._jobs[eval_id]['status'] = 'failed'
                    self._jobs[eval_id]['error'] = str(exc)
                    self._jobs[eval_id]['finished_at'] = utc_now_iso()

        if sync:
            _worker()
            final = self.get_job(eval_id) or {}
            return {'cached': False, **final}

        threading.Thread(target=_worker, name=f'combo-{eval_id}', daemon=True).start()
        return {'cached': False, 'eval_id': eval_id, 'status': 'running'}


_SWARM_HEARTBEAT_TTL_SEC = 600.0


def _has_active_swarm_heartbeat(store: StageStore, *, max_age_sec: float = _SWARM_HEARTBEAT_TTL_SEC) -> bool:
    """Return True if any Stage 2 work directory has a recent swarm heartbeat or unconsumed completion marker."""
    work_root = Path(store.cache_dir) / 'stage2_work'
    if not work_root.is_dir():
        return False
    now = time.time()
    for work_dir in work_root.iterdir():
        if not work_dir.is_dir():
            continue
        if (work_dir / 'swarm_complete.json').is_file():
            return True
        hb = work_dir / 'swarm_heartbeat.json'
        if hb.is_file():
            try:
                if (now - hb.stat().st_mtime) <= max_age_sec:
                    data = _read_json_safe(hb) or {}
                    if data.get('phase') != 'completed':
                        return True
            except OSError:
                continue
    return False


def _is_engine_busy(engine: PipelineEngine) -> tuple[bool, str | None]:
    """Return `(busy, reason)` if any pipeline run is running, `gpu.lock` is held, or a swarm is active."""
    for run in engine.store.list_runs(limit=10):
        if run.get('status') == 'running':
            return True, f"Pipeline run {run['run_id']} is currently running (stage {run.get('current_stage')})."
    if engine.training_service is not None and hasattr(engine.training_service, 'get_gpu_lock'):
        try:
            lock = engine.training_service.get_gpu_lock()
            if lock is not None:
                return True, f"GPU lock is held by job {lock.get('job_id')}."
        except Exception:
            pass
    if _has_active_swarm_heartbeat(engine.store):
        return True, 'Antigravity curation/augmentation swarm is active or awaiting auto-resume.'
    return False, None


def _claim_completion_marker(marker_path: Path) -> tuple[Path | None, dict[str, Any] | None]:
    """Atomically claim `swarm_complete.json` by renaming it to `.claiming.json`, preventing double-apply."""
    if not marker_path.is_file():
        return None, None
    claiming_path = marker_path.with_name('swarm_complete.claiming.json')
    try:
        os.replace(marker_path, claiming_path)
    except OSError:
        return None, None
    data = _read_json_safe(claiming_path)
    if not data or data.get('status') != 'completed':
        return claiming_path, None
    return claiming_path, data


def scan_and_resume_completed_swarms(
    engine: PipelineEngine,
    *,
    verify_in_sim: bool = True,
) -> list[dict[str, Any]]:
    """Detect finished `swarm_complete.json` markers, commit Stage 2, and auto-resume or cascade Stages 3-6."""
    handled: list[dict[str, Any]] = []

    # 1. Check all paused `awaiting_agent` runs first (dashboard-initiated entry point).
    pending_runs = engine.store.list_pending_agent_runs()
    pending_by_manifest: dict[Path, dict[str, Any]] = {}
    pending_by_track: dict[str, dict[str, Any]] = {}
    for run in pending_runs:
        track_id = str(run.get('track') or 'agentic')
        pending_by_track.setdefault(track_id, run)
        cur_st = str(run.get('current_stage') or '02_curate_swarm')
        payload = ((run.get('stage_results') or {}).get(cur_st) or {}).get('payload')
        if isinstance(payload, dict) and payload.get('manifest_path'):
            try:
                pending_by_manifest[Path(str(payload['manifest_path'])).resolve()] = run
            except OSError:
                pass

    # 2. Collect candidate `swarm_complete.json` markers from paused runs and `cache/stage2_work/*`.
    candidates: list[Path] = []
    seen_dirs: set[Path] = set()
    for mpath in pending_by_manifest:
        mdir = mpath.parent
        if mdir not in seen_dirs and (mdir / 'swarm_complete.json').is_file():
            seen_dirs.add(mdir)
            candidates.append(mdir / 'swarm_complete.json')

    work_root = Path(engine.store.cache_dir) / 'stage2_work'
    if work_root.is_dir():
        for work_dir in sorted(work_root.iterdir()):
            if not work_dir.is_dir():
                continue
            rdir = work_dir.resolve()
            if rdir in seen_dirs:
                continue
            marker = work_dir / 'swarm_complete.json'
            if marker.is_file():
                seen_dirs.add(rdir)
                candidates.append(marker)

    # 3. Atomically claim and process each completed marker.
    for marker in candidates:
        claiming, data = _claim_completion_marker(marker)
        if claiming is None:
            continue
        if data is None:
            # Invalid/incomplete marker -> move aside so watcher never hot-loops.
            try:
                os.replace(claiming, marker.with_name('swarm_complete.failed.json'))
            except OSError:
                pass
            continue

        manifest_path = Path(str(data.get('manifest_path') or (marker.parent / 'manifest.json')))
        track_id = str(data.get('track') or 'agentic')
        auto_cascade = bool(data.get('auto_cascade', True))

        # Skip launching if the track already has an active running job; restore marker to retry next tick.
        if any(r.get('status') == 'running' for r in engine.store.list_runs(track=track_id, limit=5)):
            try:
                os.replace(claiming, marker)
            except OSError:
                pass
            continue

        matched_run = pending_by_manifest.get(manifest_path.resolve()) if manifest_path.exists() else None
        if matched_run is None:
            matched_run = pending_by_track.get(track_id)

        try:
            res = apply_stage2(
                engine.store,
                manifest_path=manifest_path,
                verify_in_sim=verify_in_sim,
                voice_harness_root=engine.voice_harness_root,
                run_id=matched_run['run_id'] if matched_run is not None else None,
                engine=engine,
                resume_downstream=bool(matched_run is not None),
            )
            resumed = res.get('resumed_run')
            # Direct Antigravity invocation without prior dashboard Run -> auto-cascade Stages 3->6.
            if resumed is None and auto_cascade:
                snap_id = res['snapshot']['id']
                resumed = engine.trigger(
                    track_id,
                    from_stage='03_dataset_build',
                    pinned_inputs={'02_curate_swarm': snap_id},
                    background=True,
                )
            consumed_payload = {
                **data,
                'consumed_at': utc_now_iso(),
                'snapshot_id': res['snapshot']['id'],
                'resumed_run_id': resumed['run_id'] if isinstance(resumed, dict) else None,
            }
            consumed_path = marker.with_name('swarm_complete.consumed.json')
            consumed_path.write_text(json.dumps(consumed_payload, indent=2, default=str) + '\n', encoding='utf-8')
            claiming.unlink(missing_ok=True)
            handled.append({
                'manifest_path': str(manifest_path),
                'snapshot_id': res['snapshot']['id'],
                'resumed_run_id': resumed['run_id'] if isinstance(resumed, dict) else None,
            })
            print(
                f"[completion-watcher] Committed Stage 2 {res['snapshot']['id']} -> "
                f"run={resumed['run_id'] if isinstance(resumed, dict) else 'none'}",
                flush=True,
            )
        except Exception as exc:
            failed_payload = {**data, 'failed_at': utc_now_iso(), 'error': f'{type(exc).__name__}: {exc}'}
            try:
                marker.with_name('swarm_complete.failed.json').write_text(
                    json.dumps(failed_payload, indent=2, default=str) + '\n',
                    encoding='utf-8',
                )
                claiming.unlink(missing_ok=True)
            except OSError:
                pass
            print(f'[completion-watcher] Error applying {manifest_path}: {exc}', flush=True)

    return handled


def create_pipeline_server(
    engine: PipelineEngine | None = None,
    *,
    host: str = '0.0.0.0',
    port: int = 8765,
    harness_url: str = DEFAULT_HARNESS_URL,
    idle_timeout_sec: float | None = None,
    completion_poll_sec: float = 3.0,
    watcher_verify_in_sim: bool = True,
) -> ThreadingHTTPServer:
    """Create a configured `ThreadingHTTPServer` exposing `/api/pipeline/*` endpoints."""
    eng = engine if engine is not None else default_engine(training_service=TrainingService())
    combo_evals = ComboEvalManager(eng)
    default_harness = harness_url.strip().rstrip('/') if harness_url else ''
    timeout_val = float(idle_timeout_sec) if (idle_timeout_sec is not None and float(idle_timeout_sec) > 0) else None
    activity_lock = threading.Lock()
    last_activity = [time.monotonic()]
    watchdog_stop = threading.Event()
    shutdown_started = threading.Event()

    def _touch_activity() -> None:
        with activity_lock:
            last_activity[0] = time.monotonic()

    def _idle_remaining() -> float | None:
        if timeout_val is None:
            return None
        with activity_lock:
            elapsed = time.monotonic() - last_activity[0]
        return max(0.0, round(timeout_val - elapsed, 1))

    class PipelineAPIHandler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, fmt: str, *args: Any) -> None:
            # Keep server stdout concise; suppress noisy per-poll access logs.
            return

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False, default=str).encode('utf-8')
            self.send_response(int(status))
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, body: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
            self.send_response(int(status))
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            raw_len = self.headers.get('Content-Length')
            if not raw_len:
                return {}
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise ValueError('Invalid Content-Length header') from exc
            if length <= 0:
                return {}
            data = self.rfile.read(length)
            parsed = json.loads(data.decode('utf-8'))
            if not isinstance(parsed, dict):
                raise ValueError('Expected a JSON object body')
            return parsed

        def _base_params(self, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
            params: dict[str, Any] = {}
            if default_harness:
                params['harness_url'] = default_harness
            if overrides:
                params.update(overrides)
            return params

        def do_GET(self) -> None:  # noqa: N802
            _touch_activity()
            parsed = urlparse(self.path)
            path = parsed.path.rstrip('/') or '/'
            qs = parse_qs(parsed.query)
            track = (qs.get('track') or ['agentic'])[0]

            try:
                if path == '/':
                    # Serve standalone Training Dashboard HTML for browsers; keep JSON when explicitly requested.
                    accept = (self.headers.get('Accept') or '').lower()
                    if 'application/json' in accept and 'text/html' not in accept:
                        self._send_json(
                            {
                                'ok': True,
                                'tracks': [t['track_id'] for t in eng.list_tracks()],
                                'idle_timeout_sec': timeout_val,
                                'idle_remaining_sec': _idle_remaining(),
                            }
                        )
                        return
                    from nano_voice_agent.mlops.dashboard import render_dashboard_html

                    html_doc = render_dashboard_html(self.headers.get('X-Ingress-Path'))
                    self._send_bytes(html_doc.encode('utf-8'), 'text/html; charset=utf-8')
                    return

                if path == '/styles.css':
                    from nano_voice_agent.mlops.dashboard import DASHBOARD_CSS

                    self._send_bytes(DASHBOARD_CSS.encode('utf-8'), 'text/css; charset=utf-8')
                    return

                if path == '/app.js':
                    from nano_voice_agent.mlops.dashboard import DASHBOARD_JS

                    self._send_bytes(DASHBOARD_JS.encode('utf-8'), 'application/javascript; charset=utf-8')
                    return

                if path == '/api/live-training':
                    from nano_voice_agent.mlops.dashboard import collect_live_training_snapshot

                    self._send_json(collect_live_training_snapshot(eng.repo_root))
                    return

                if path == '/api/pipeline/health':
                    self._send_json(
                        {
                            'ok': True,
                            'tracks': [t['track_id'] for t in eng.list_tracks()],
                            'idle_timeout_sec': timeout_val,
                            'idle_remaining_sec': _idle_remaining(),
                        }
                    )
                    return

                if path == '/api/pipeline/tracks':
                    self._send_json({'ok': True, 'tracks': eng.list_tracks()})
                    return

                if path == '/api/pipeline/status':
                    harness_q = (qs.get('harness_url') or [None])[0]
                    params = self._base_params({'harness_url': harness_q} if harness_q else None)
                    payload = build_ui_status_payload(eng, track_id=track, params=params)
                    payload['idle_timeout_sec'] = timeout_val
                    payload['idle_remaining_sec'] = _idle_remaining()
                    self._send_json(payload)
                    return

                if path == '/api/pipeline/pending-agent':
                    track_q = (qs.get('track') or [None])[0]
                    runs = eng.store.list_pending_agent_runs(track=track_q)
                    self._send_json({'ok': True, 'pending_runs': runs})
                    return

                if path == '/api/pipeline/runs':
                    track_q = (qs.get('track') or [None])[0]
                    limit = int((qs.get('limit') or ['20'])[0])
                    runs = eng.store.list_runs(track=track_q, limit=max(1, min(limit, 100)))
                    self._send_json({'ok': True, 'runs': runs})
                    return

                if path == '/api/pipeline/jobs':
                    limit = int((qs.get('limit') or ['20'])[0])
                    jobs = _list_standalone_jobs(eng, limit=max(1, min(limit, 100)))
                    active = next((j for j in jobs if j.get('status') in ('running', 'starting')), None)
                    self._send_json({'ok': True, 'active_job': active, 'jobs': jobs})
                    return

                if path == '/api/pipeline/diff':
                    snap_a = (qs.get('a') or [''])[0].strip()
                    snap_b = (qs.get('b') or [''])[0].strip()
                    if not snap_a or not snap_b:
                        self._send_json({'ok': False, 'error': 'Query params a and b are required'}, HTTPStatus.BAD_REQUEST)
                        return
                    self._send_json({'ok': True, 'diff': eng.store.diff_snapshots(snap_a, snap_b)})
                    return

                m = _STAGE_SNAPSHOTS_RE.match(path)
                if m:
                    stage_sel = unquote(m.group(1))
                    stage_id = _resolve_stage_selector(eng, track, stage_sel)
                    assert stage_id is not None
                    limit = int((qs.get('limit') or ['30'])[0])
                    snaps = eng.store.list_snapshots(track, stage_id, limit=max(1, min(limit, 200)))
                    self._send_json({'ok': True, 'track': track, 'stage_id': stage_id, 'snapshots': snaps})
                    return

                m = _STAGE_COMMITS_RE.match(path)
                if m:
                    stage_sel = unquote(m.group(1))
                    stage_id = _resolve_stage_selector(eng, track, stage_sel)
                    assert stage_id is not None
                    snap_q = (qs.get('snapshot_id') or [''])[0].strip() or None
                    limit = int((qs.get('limit') or ['30'])[0])
                    payload = collect_stage_code_commits(
                        eng,
                        track,
                        stage_id,
                        snapshot_id=snap_q,
                        limit=max(1, min(limit, 100)),
                    )
                    self._send_json(payload)
                    return

                m = _SNAPSHOT_DETAIL_RE.match(path)
                if m:
                    snap_id = unquote(m.group(1))
                    snap = eng.store.get_snapshot(snap_id)
                    if snap is None:
                        self._send_json({'ok': False, 'error': f'Snapshot not found: {snap_id}'}, HTTPStatus.NOT_FOUND)
                        return
                    self._send_json({'ok': True, 'snapshot': snap})
                    return

                m = _RUN_DETAIL_RE.match(path)
                if m:
                    run_id = unquote(m.group(1))
                    run = eng.store.get_run(run_id)
                    if run is None:
                        self._send_json({'ok': False, 'error': f'Run not found: {run_id}'}, HTTPStatus.NOT_FOUND)
                        return
                    tail_lines = int((qs.get('tail') or ['120'])[0])
                    self._send_json(_format_run_detail(eng, run, tail_lines=max(1, min(tail_lines, 1000))))
                    return

                if path == '/api/pipeline/models':
                    mtype_q = (qs.get('model_type') or [None])[0]
                    limit = int((qs.get('limit') or ['200'])[0])
                    models_list = eng.store.list_model_versions(model_type=mtype_q, limit=max(1, min(limit, 500)))
                    by_type: dict[str, list[dict[str, Any]]] = {}
                    for item in models_list:
                        by_type.setdefault(item['model_type'], []).append(item)
                    self._send_json(
                        {
                            'ok': True,
                            'models': models_list,
                            'by_type': by_type,
                            'combo_evals': eng.store.list_combo_evals(limit=50),
                            'active_evals': combo_evals.list_jobs(),
                        }
                    )
                    return

                if path == '/api/pipeline/models/combo-evals':
                    limit = int((qs.get('limit') or ['50'])[0])
                    self._send_json(
                        {
                            'ok': True,
                            'combo_evals': eng.store.list_combo_evals(limit=max(1, min(limit, 200))),
                            'active_evals': combo_evals.list_jobs(),
                        }
                    )
                    return

                m = _COMBO_EVAL_STATUS_RE.match(path)
                if m:
                    eval_id = unquote(m.group(1))
                    job = combo_evals.get_job(eval_id)
                    if job is None:
                        self._send_json({'ok': False, 'error': f'Combo eval not found: {eval_id}'}, HTTPStatus.NOT_FOUND)
                        return
                    self._send_json({'ok': True, 'eval': job})
                    return

                m = _JOB_DETAIL_RE.match(path)
                if m:
                    job_id = unquote(m.group(1))
                    tail_lines = int((qs.get('tail') or ['80'])[0])
                    self._send_json(_format_job_detail(eng, job_id, tail_lines=max(1, min(tail_lines, 1000))))
                    return

                self._send_json({'ok': False, 'error': f'Unknown route: {path}'}, HTTPStatus.NOT_FOUND)
            except KeyError as exc:
                self._send_json({'ok': False, 'error': str(exc)}, HTTPStatus.NOT_FOUND)
            except ValueError as exc:
                self._send_json({'ok': False, 'error': str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self._send_json({'ok': False, 'error': str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_DELETE(self) -> None:  # noqa: N802
            _touch_activity()
            parsed = urlparse(self.path)
            path = parsed.path.rstrip('/') or '/'
            try:
                m = _MODEL_ITEM_RE.match(path)
                if m:
                    model_id = unquote(m.group(1))
                    deleted = eng.store.delete_model_version(model_id)
                    self._send_json({'ok': True, **deleted})
                    return
                self._send_json({'ok': False, 'error': f'Unknown route: {path}'}, HTTPStatus.NOT_FOUND)
            except KeyError as exc:
                self._send_json({'ok': False, 'error': str(exc)}, HTTPStatus.NOT_FOUND)
            except ValueError as exc:
                self._send_json({'ok': False, 'error': str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self._send_json({'ok': False, 'error': str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_POST(self) -> None:  # noqa: N802
            _touch_activity()
            parsed = urlparse(self.path)
            path = parsed.path.rstrip('/') or '/'

            try:
                body = self._read_json_body()

                if path == '/api/pipeline/models/eval-combo':
                    stepper_id = str(body.get('stepper_id') or 'default').strip()
                    set_state_id = str(body.get('set_state_id') or 'default').strip()
                    speak_state_id = str(body.get('speak_state_id') or 'default').strip()
                    raw_test_eps = body.get('test_episodes')
                    test_eps = int(raw_test_eps) if raw_test_eps is not None else None
                    e2e_eps = int(body.get('e2e_episodes', test_eps if test_eps is not None else 40))
                    force = bool(body.get('force', False))
                    sync = bool(body.get('sync', False))
                    eval_bundle = body.get('eval_bundle')
                    res = combo_evals.start(
                        stepper_id,
                        set_state_id,
                        speak_state_id,
                        test_episodes=test_eps,
                        e2e_episodes=e2e_eps,
                        eval_bundle=str(eval_bundle) if eval_bundle else None,
                        force=force,
                        sync=sync,
                    )
                    status_code = HTTPStatus.OK if (res.get('cached') or sync) else HTTPStatus.ACCEPTED
                    self._send_json({'ok': True, **res}, status_code)
                    return

                m = _MODEL_NOTE_RE.match(path)
                if m:
                    model_id = unquote(m.group(1))
                    note_val = body['note'] if 'note' in body else None
                    pinned_val = bool(body['pinned']) if 'pinned' in body else None
                    name_val = str(body['name']) if 'name' in body and body['name'] is not None else None
                    vlabel_val = (
                        str(body['version_label'])
                        if 'version_label' in body and body['version_label'] is not None
                        else None
                    )
                    updated = eng.store.update_model_version(
                        model_id,
                        note=note_val,
                        pinned=pinned_val,
                        name=name_val,
                        version_label=vlabel_val,
                    )
                    synced = False
                    if bool(body.get('sync_harness', True)):
                        target_url = str(body.get('harness_url') or default_harness).strip().rstrip('/')
                        if target_url:
                            synced = _best_effort_sync_harness_note(
                                target_url,
                                updated['model_type'],
                                updated['model_id'],
                                note=note_val,
                                pinned=pinned_val,
                                name=updated['name'] if name_val is not None else None,
                                version_label=updated['version_label'] if vlabel_val is not None else None,
                            )
                    self._send_json({'ok': True, 'model': updated, 'synced_to_harness': synced})
                    return

                m = _MODEL_PUSH_RE.match(path)
                if m:
                    model_id = unquote(m.group(1))
                    rec = eng.store.get_model_version(model_id)
                    if rec is None:
                        self._send_json({'ok': False, 'error': f'Unknown model_id: {model_id}'}, HTTPStatus.NOT_FOUND)
                        return
                    target_url = str(body.get('harness_url') or default_harness).strip().rstrip('/')
                    if not target_url:
                        self._send_json({'ok': False, 'error': 'harness_url is required to push a model'}, HTTPStatus.BAD_REQUEST)
                        return
                    installed = push_model_to_harness(
                        target_url,
                        rec['model_type'],
                        rec['model_id'],
                        Path(rec['artifact_dir']),
                        card=rec['card'],
                    )
                    self._send_json(
                        {
                            'ok': True,
                            'model_id': rec['model_id'],
                            'model_type': rec['model_type'],
                            'installed': installed,
                        }
                    )
                    return

                if path == '/api/pipeline/shutdown':
                    force = bool(body.get('force', False))
                    busy, reason = _is_engine_busy(eng)
                    if busy and not force:
                        self._send_json(
                            {'ok': False, 'error': f'Cannot stop server while busy: {reason}'},
                            HTTPStatus.CONFLICT,
                        )
                        return
                    if busy and force:
                        for run in eng.store.list_runs(limit=10):
                            if run.get('status') == 'running':
                                try:
                                    eng.stop_run(run['run_id'])
                                except Exception:
                                    pass
                    self._send_json({'ok': True, 'shutting_down': True})
                    if not shutdown_started.is_set():
                        shutdown_started.set()
                        threading.Thread(target=self.server.shutdown, name='pipeline-shutdown', daemon=True).start()
                    return

                if path in ('/api/pipeline/run', '/api/pipeline/trigger'):
                    track = str(body.get('track') or 'agentic')
                    raw_from = body.get('from_stage') or body.get('start_stage') or body.get('stage')
                    from_stage = _resolve_stage_selector(eng, track, raw_from)
                    propagate = body.get('propagate', True)
                    raw_to = body.get('to_stage')
                    if raw_to is not None:
                        to_stage = _resolve_stage_selector(eng, track, raw_to)
                    elif not propagate:
                        to_stage = from_stage
                    else:
                        to_stage = None

                    raw_pinned = body.get('pinned_inputs') or body.get('pinned_snapshots') or {}
                    pinned: dict[str, str] = {}
                    if isinstance(raw_pinned, dict):
                        for k, v in raw_pinned.items():
                            if v:
                                resolved_k = _resolve_stage_selector(eng, track, k)
                                if resolved_k:
                                    pinned[resolved_k] = str(v)

                    params = self._base_params(body.get('params') if isinstance(body.get('params'), dict) else None)
                    # Accept optional top-level model_version / model_name and normalize version label.
                    raw_mv = body.get('model_version') if 'model_version' in body else params.get('model_version')
                    if raw_mv is not None and str(raw_mv).strip():
                        params['model_version'] = normalize_version_label(raw_mv)
                    raw_mn = body.get('model_name') if 'model_name' in body else params.get('model_name')
                    if raw_mn is not None and str(raw_mn).strip():
                        params['model_name'] = str(raw_mn).strip()
                    background = bool(body.get('background', True))
                    run = eng.trigger(
                        track,
                        from_stage=from_stage,
                        to_stage=to_stage,
                        pinned_inputs=pinned or None,
                        params=params,
                        background=background,
                    )
                    self._send_json({'ok': True, 'run_id': run['run_id'], 'run': run}, HTTPStatus.ACCEPTED if background else HTTPStatus.OK)
                    return

                m = _RUN_STOP_RE.match(path)
                if m:
                    run_id = unquote(m.group(1))
                    run = eng.stop_run(run_id)
                    self._send_json({'ok': True, 'run': run})
                    return

                m = _JOB_STOP_RE.match(path)
                if m:
                    job_id = unquote(m.group(1))
                    if job_id.startswith('ext:'):
                        self._send_json(
                            {'ok': False, 'error': 'External CLI runs cannot be stopped remotely from the dashboard.'},
                            HTTPStatus.BAD_REQUEST,
                        )
                        return
                    if eng.training_service is None or not hasattr(eng.training_service, 'stop_job'):
                        self._send_json({'ok': False, 'error': 'Training service unavailable.'}, HTTPStatus.NOT_FOUND)
                        return
                    try:
                        stopped = eng.training_service.stop_job(job_id)
                    except FileNotFoundError as exc:
                        raise KeyError(str(exc)) from exc
                    self._send_json({'ok': True, 'job': stopped})
                    return

                m = _SNAPSHOT_PIN_RE.match(path)
                if m:
                    snap_id = unquote(m.group(1))
                    pinned_flag = bool(body.get('pinned', True))
                    snap = eng.store.pin_snapshot(snap_id, pinned=pinned_flag)
                    self._send_json({'ok': True, 'snapshot': snap})
                    return

                if path == '/api/pipeline/promote':
                    track = str(body.get('track') or 'agentic')
                    track_def = eng.get_track(track)
                    deploy_stage = next((s for s in track_def.stages if s.manual_gate), track_def.stages[-1])
                    export_stage_id = deploy_stage.upstream_ids[0] if deploy_stage.upstream_ids else '06_export_eval'

                    snap_id = body.get('snapshot_id') or body.get('release_id')
                    restart = bool(body.get('restart', True))
                    params = self._base_params(body.get('params') if isinstance(body.get('params'), dict) else None)
                    params['restart'] = restart
                    if body.get('harness_url'):
                        params['harness_url'] = str(body['harness_url']).strip().rstrip('/')
                    pinned = {export_stage_id: str(snap_id)} if snap_id else None
                    run = eng.trigger(
                        track,
                        from_stage=deploy_stage.stage_id,
                        to_stage=deploy_stage.stage_id,
                        pinned_inputs=pinned,
                        params=params,
                        background=False,
                    )
                    if run.get('status') not in ('completed', 'done'):
                        self._send_json(
                            {'ok': False, 'error': run.get('error') or f'{deploy_stage.stage_id} deploy failed', 'run': run},
                            HTTPStatus.INTERNAL_SERVER_ERROR,
                        )
                        return
                    deploy_res = (run.get('stage_results') or {}).get(deploy_stage.stage_id) or {}
                    deploy_snap = eng.store.get_snapshot(deploy_res['snapshot_id']) if deploy_res.get('snapshot_id') else None
                    deploy_metrics = (deploy_snap.get('metrics') or {}) if deploy_snap else {}
                    release_id = deploy_metrics.get('release_id') or snap_id or (deploy_snap['id'] if deploy_snap else '')
                    self._send_json(
                        {
                            'ok': True,
                            'release_id': release_id,
                            'active_release': deploy_metrics.get('active_release') or release_id,
                            'version_label': deploy_snap.get('version_label', '') if deploy_snap else '',
                            'name': deploy_snap.get('name', '') if deploy_snap else '',
                            'display_name': deploy_snap.get('display_name', '') if deploy_snap else '',
                            'slots': deploy_metrics.get('slots') or {},
                            'restarting': bool(deploy_metrics.get('restarting', restart)),
                            'snapshot': deploy_snap,
                            'run': run,
                        }
                    )
                    return

                if path == '/api/pipeline/rollback':
                    track = str(body.get('track') or 'agentic')
                    history_index = body.get('history_index')
                    restart = bool(body.get('restart', True))
                    target_url = str(body.get('harness_url') or default_harness).strip().rstrip('/')
                    if not target_url:
                        self._send_json({'ok': False, 'error': 'harness_url is required for rollback'}, HTTPStatus.BAD_REQUEST)
                        return
                    res = _forward_rollback(
                        target_url,
                        harness_mode=track,
                        history_index=int(history_index) if history_index is not None else None,
                        restart=restart,
                    )
                    self._send_json({'ok': True, **res})
                    return

                if path == '/api/pipeline/prepare-stage2':
                    track = str(body.get('track') or 'agentic')
                    manifest = prepare_stage2(
                        eng.store,
                        track=track,
                        raw_snapshot_id=body.get('raw_snapshot_id'),
                        rubric_path=Path(body['rubric_path']) if body.get('rubric_path') else DEFAULT_RUBRIC_PATH,
                        shard_size=int(body.get('shard_size', 25)),
                        max_bytes=int(body.get('max_bytes', 32_000)),
                        ignore_cache=bool(body.get('reprocess_all', False) or body.get('ignore_cache', False)),
                    )
                    self._send_json({'ok': True, 'manifest': manifest})
                    return

                if path == '/api/pipeline/apply-stage2':
                    manifest_path = body.get('manifest_path')
                    if not manifest_path:
                        self._send_json({'ok': False, 'error': 'manifest_path is required'}, HTTPStatus.BAD_REQUEST)
                        return
                    mpath = Path(str(manifest_path))
                    # Mark any swarm_complete.json consumed so the background watcher doesn't double-apply.
                    marker = mpath.parent / 'swarm_complete.json'
                    if marker.is_file():
                        try:
                            os.replace(marker, mpath.parent / 'swarm_complete.consumed.json')
                        except OSError:
                            pass
                    want_resume = bool(body.get('resume_downstream', False))
                    req_run_id = body.get('run_id')
                    if want_resume and not req_run_id:
                        pending = eng.store.list_pending_agent_runs(track=str(body.get('track') or 'agentic'))
                        if pending:
                            req_run_id = pending[0]['run_id']
                    res = apply_stage2(
                        eng.store,
                        manifest_path=mpath,
                        verdicts_dir=Path(str(body['verdicts_dir'])) if body.get('verdicts_dir') else None,
                        verify_in_sim=bool(body.get('verify_in_sim', True)),
                        voice_harness_root=eng.voice_harness_root,
                        run_id=req_run_id,
                        engine=eng,
                        resume_downstream=want_resume,
                    )
                    if want_resume and res.get('resumed_run') is None:
                        snap = res['snapshot']
                        res['resumed_run'] = eng.trigger(
                            snap['track'],
                            from_stage='03_dataset_build',
                            pinned_inputs={'02_curate_swarm': snap['id']},
                            background=True,
                        )
                    self._send_json({'ok': True, **res})
                    return

                self._send_json({'ok': False, 'error': f'Unknown route: {path}'}, HTTPStatus.NOT_FOUND)
            except KeyError as exc:
                self._send_json({'ok': False, 'error': str(exc)}, HTTPStatus.NOT_FOUND)
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json({'ok': False, 'error': str(exc)}, HTTPStatus.BAD_REQUEST)
            except RuntimeError as exc:
                self._send_json({'ok': False, 'error': str(exc)}, HTTPStatus.CONFLICT)
            except Exception as exc:
                self._send_json({'ok': False, 'error': str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True

        def server_close(self) -> None:
            watchdog_stop.set()
            super().server_close()

    server = _ReusableThreadingHTTPServer((host, int(port)), PipelineAPIHandler)
    server.engine = eng  # type: ignore[attr-defined]

    # Background swarm completion watcher: auto-applies Stage 2 & resumes Stages 3-6 once `swarm_complete.json` lands.
    if completion_poll_sec and float(completion_poll_sec) > 0:
        poll_interval = max(0.05, float(completion_poll_sec))

        def _agent_completion_watcher() -> None:
            while not watchdog_stop.wait(poll_interval):
                try:
                    handled = scan_and_resume_completed_swarms(eng, verify_in_sim=watcher_verify_in_sim)
                    if handled:
                        _touch_activity()
                except Exception as exc:
                    print(f'[completion-watcher] Unexpected error: {exc}', flush=True)

        threading.Thread(target=_agent_completion_watcher, name='pipeline-completion-watcher', daemon=True).start()

    # Auto-shutdown watchdog: exits cleanly after `idle_timeout_sec` with no requests and no active runs/GPU jobs.
    if timeout_val is not None:
        check_interval = max(0.05, min(5.0, timeout_val / 4.0))

        def _idle_watchdog() -> None:
            while not watchdog_stop.wait(check_interval):
                busy, _ = _is_engine_busy(eng)
                if busy:
                    _touch_activity()
                    continue
                rem = _idle_remaining()
                if rem is not None and rem <= 0.0 and not shutdown_started.is_set():
                    shutdown_started.set()
                    print(f'Pipeline API idle for {timeout_val:.0f}s with no active runs; shutting down.', flush=True)
                    server.shutdown()
                    return

        threading.Thread(target=_idle_watchdog, name='pipeline-idle-watchdog', daemon=True).start()

    return server


def detect_lan_ip() -> str:
    """Best-effort LAN IP detection for helpful startup instructions."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(('1.1.1.1', 80))
            return s.getsockname()[0]
    except OSError:
        return '127.0.0.1'


def serve_pipeline_api(
    *,
    host: str = '0.0.0.0',
    port: int = 8765,
    harness_url: str = DEFAULT_HARNESS_URL,
    store_dir: Path | None = None,
    idle_timeout_sec: float | None = None,
    log_file: Path | None = None,
) -> None:
    """Start the blocking workstation pipeline HTTP API server."""
    log_fh = None
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        log_fh = log_file.open('a', encoding='utf-8', buffering=1)
        sys.stdout = log_fh
        sys.stderr = log_fh

    store = StageStore(store_dir) if store_dir is not None else StageStore(DEFAULT_STORE_ROOT)
    engine = default_engine(store=store, training_service=TrainingService())
    server = create_pipeline_server(
        engine,
        host=host,
        port=port,
        harness_url=harness_url,
        idle_timeout_sec=idle_timeout_sec,
    )
    lan_ip = detect_lan_ip()
    print(f'Pipeline API listening on http://{host}:{port}', flush=True)
    print(f'  Set TRAINING_SERVER_URL=http://{lan_ip}:{port} in voice-harness Config tab.', flush=True)
    if harness_url:
        print(f'  Default voice-harness URL: {harness_url}', flush=True)
    if idle_timeout_sec and idle_timeout_sec > 0:
        print(f'  Auto-stop idle timeout: {idle_timeout_sec:.0f}s', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nShutting down pipeline API.', flush=True)
    finally:
        server.server_close()
        if log_fh is not None:
            log_fh.close()
