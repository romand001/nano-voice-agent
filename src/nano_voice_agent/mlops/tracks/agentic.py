"""7-stage `agentic` training, curation, export, and deployment pipeline track."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
import hashlib
import importlib.util
import inspect
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from typing import Any
from urllib.parse import urlencode
import urllib.error
import urllib.request

from nano_voice_agent.training.common.model_cards import read_model_card
from nano_voice_agent.mlops.engine import StageContext, StageDef, StageOutput, TrackDef
from nano_voice_agent.mlops.store import StageStore, git_short_sha, hash_dict, hash_file, utc_now_iso

try:
    from nano_voice_agent.mlops.gpu_env import build_rocm_env, resolve_export_python, resolve_rocm_python
except ImportError:  # pragma: no cover - defensive fallback for minimal test envs
    def build_rocm_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
        env = dict(os.environ)
        if extra_env:
            env.update({str(k): str(v) for k, v in extra_env.items()})
        return env

    def resolve_export_python() -> Path:
        return Path(sys.executable)

    def resolve_rocm_python() -> Path:
        return Path(sys.executable)


DEFAULT_RUBRIC_PATH = Path(__file__).resolve().parents[1] / 'rubrics' / 'agentic_curate.md'
AGENTIC_EXPORT_MODELS: tuple[str, ...] = ('stepper', 'set_state', 'speak_state')
UNIFIED_EXPORT_MODELS: tuple[str, ...] = ('trigger', 'stepper', 'set_state', 'speak_state')


def _entity_dependency_files(vh_root: Path) -> tuple[Path, ...]:
    """Return all `voice-harness/entities/*.py` files + `capability_digest.py` for staleness fingerprinting."""
    files: list[Path] = []
    ent_dir = vh_root / 'entities'
    if ent_dir.is_dir():
        files.extend(sorted(ent_dir.glob('*.py')))
    digest_py = vh_root / 'training' / 'agentic' / 'capability_digest.py'
    if digest_py.is_file():
        files.append(digest_py)
    return tuple(files)

# Clean-Provenance provider filtering constants.
_FORBIDDEN_PROVIDER_SUBSTRS: tuple[str, ...] = ('external_llm', 'claude', 'anthropic', 'sonnet', 'opus', 'haiku')
_ALLOWED_S1_PROVIDERS: frozenset[str] = frozenset({
    '',
    'none',
    'local',
    'ettin',
    'ettin-streaming',
    'ettin-agentic',
    'agentic',
    'teacher_alt',
    'teacher',
})
_S1_EVENT_TYPES: frozenset[str] = frozenset({
    's1',
    'streaming_s1',
    'agentic_s1',
    'stepper',
    'set_state',
    'speak_state',
})
_FORBIDDEN_EVENT_TYPES: frozenset[str] = frozenset({
    'external_llm',
    'claude',
    'llm',
    'llm_reply',
    'answer',
    'reply',
    'assistant',
    'tts',
    'speak',
    'speech',
})
_SAFE_EVENT_KEYS: frozenset[str] = frozenset({
    'type',
    't_ms',
    'ms',
    'purpose',
    'action',
    'op',
    'target',
    'entity_id',
    'service',
    'domain',
    'ok',
    'error',
    'clause',
    'partial',
    'turn_end',
    'acted',
    'dropped',
    'hard_error',
    'should_trigger',
    'confidence',
    'provider',
})
_DAY_RE = re.compile(r'^\d{4}-\d{2}-\d{2}$')
_RELEASE_SAFE_RE = re.compile(r'[^A-Za-z0-9._-]+')


# ---------------------------------------------------------------------------
# Shared IO, Clean-Provenance Filtering, Subprocess & Diff Helpers
# ---------------------------------------------------------------------------


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write UTF-8 JSON to `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False, default=str) + '\n'
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}.', suffix='.tmp')
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as fh:
            fh.write(text)
            fh.flush()
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> int:
    """Atomically write UTF-8 JSONL records to `path` and return row count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}.', suffix='.tmp')
    tmp_path = Path(tmp_name)
    count = 0
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False, default=str) + '\n')
                count += 1
            fh.flush()
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return count


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file, ignoring blank lines and corrupted trailing lines."""
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8', errors='replace') as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _read_json(path: Path) -> dict[str, Any] | None:
    """Read a JSON object from `path`, returning None if missing or invalid."""
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding='utf-8'))
        return obj if isinstance(obj, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _is_forbidden_provider(value: Any) -> bool:
    """Return True if a provider/model string references external LLM/Claude/Anthropic."""
    text = str(value or '').strip().lower()
    return bool(text) and any(tok in text for tok in _FORBIDDEN_PROVIDER_SUBSTRS)


def is_external_llm_or_disallowed_record(record: Mapping[str, Any]) -> bool:
    """Return True if `record` used Claude/external LLM or any non-allowed S1 teacher provider."""
    # Check top-level provider/model markers.
    for key in ('provider', 's1_provider', 'teacher_provider'):
        val = str(record.get(key) or '').strip().lower()
        if _is_forbidden_provider(val) or (val and val not in _ALLOWED_S1_PROVIDERS):
            return True
    for key in ('model', 's1_model', 'teacher_model'):
        if _is_forbidden_provider(record.get(key)):
            return True

    # Check every logged event for external LLM/Claude or disallowed S1 providers.
    raw_events = record.get('events')
    if isinstance(raw_events, list):
        for ev in raw_events:
            if not isinstance(ev, Mapping):
                continue
            ev_type = str(ev.get('type') or '').strip().lower()
            prov = str(ev.get('provider') or '').strip().lower()
            model = str(ev.get('model') or '').strip().lower()
            if _is_forbidden_provider(prov) or _is_forbidden_provider(model):
                return True
            if ev_type in _S1_EVENT_TYPES and prov and prov not in _ALLOWED_S1_PROVIDERS:
                return True
    return False


def is_dashboard_record(record: Mapping[str, Any]) -> bool:
    """Return True if `record` originated from the dashboard text UI rather than live voice."""
    harness = record.get('harness') if isinstance(record.get('harness'), Mapping) else {}
    source = str(record.get('source') or harness.get('source') or '').strip().lower()
    return source == 'dashboard'


def _record_day_and_id(record: Mapping[str, Any], fallback_day: str = '') -> tuple[str, str]:
    """Extract canonical `(day, id)` from a raw voice-harness log record."""
    at = str(record.get('at') or '')
    day = str(record.get('day') or (at[:10] if len(at) >= 10 else fallback_day)).strip()
    rec_id = str(record.get('id') or '').strip()
    if not rec_id and isinstance(record.get('turn_id'), str):
        tid = record['turn_id'].strip()
        if '/' in tid:
            d_part, i_part = tid.split('/', 1)
            day = day or d_part
            rec_id = i_part
        else:
            rec_id = tid
    return day, rec_id


def sanitize_ingested_record(record: Mapping[str, Any], *, day: str, rec_id: str) -> dict[str, Any]:
    """Keep real user voice metadata while stripping external LLM/assistant output fields."""
    turn_id = f'{day}/{rec_id}' if (day and rec_id) else (rec_id or str(record.get('turn_id') or ''))
    transcript = str(record.get('transcript') or record.get('final_transcript') or '').strip()
    command = str(record.get('command') or '').strip()
    harness = record.get('harness') if isinstance(record.get('harness'), Mapping) else {}
    catalog = str(record.get('catalog') or record.get('catalog_hash') or '').strip()

    # Keep only safe structural events without model answers or assistant replies.
    clean_events: list[dict[str, Any]] = []
    for ev in (record.get('events') or ()):
        if not isinstance(ev, Mapping):
            continue
        ev_type = str(ev.get('type') or '').strip().lower()
        if ev_type in _FORBIDDEN_EVENT_TYPES:
            continue
        if _is_forbidden_provider(ev.get('provider')) or _is_forbidden_provider(ev.get('model')):
            continue
        slim = {
            k: ev[k]
            for k in _SAFE_EVENT_KEYS
            if k in ev and isinstance(ev[k], (str, int, float, bool))
        }
        if slim:
            clean_events.append(slim)

    out: dict[str, Any] = {
        'turn_id': turn_id,
        'day': day,
        'id': rec_id,
        'at': str(record.get('at') or ''),
        'schema': record.get('schema', 1),
        'verdict': record.get('verdict'),
        'transcript': transcript,
        'final_transcript': str(record.get('final_transcript') or transcript).strip(),
        'command': command,
        'catalog': catalog,
        'source': str(record.get('source') or harness.get('source') or '').strip(),
        'wake_score': record.get('wake_score'),
        'history': list(record.get('history') or []) if isinstance(record.get('history'), list) else [],
        'events_summary': clean_events,
    }
    if isinstance(record.get('oracle_steps'), list):
        out['oracle_steps'] = record['oracle_steps']
    if isinstance(record.get('expected_states'), Mapping):
        out['expected_states'] = dict(record['expected_states'])
    if isinstance(record.get('expected_spoken_substrings'), list):
        out['expected_spoken_substrings'] = list(record['expected_spoken_substrings'])
    if isinstance(record.get('initial_state_overrides'), Mapping):
        out['initial_state_overrides'] = dict(record['initial_state_overrides'])
    return out


def _is_after_watermark(day: str, rec_id: str, wm_day: str | None, wm_id: str | None) -> bool:
    """Return True when `(day, rec_id)` is strictly newer than `(wm_day, wm_id)`."""
    if not wm_day:
        return True
    if day != wm_day:
        return day > wm_day
    if not wm_id:
        return False
    return rec_id > wm_id


def _default_house_catalog_hash(voice_harness_root: Path) -> str:
    """Return SHA-256 hash of `house_catalog.json` matching `curate.py`."""
    cat_path = voice_harness_root / 'training' / 'agentic' / 'house_catalog.json'
    return hash_file(cat_path) if cat_path.is_file() else 'default'


def _resolve_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _resolve_voice_harness_root(repo_root: Path | None = None) -> Path:
    root = repo_root or _resolve_repo_root()
    return root.parent / 'voice-harness'


def _stage_code_fingerprint(objects: Sequence[Any], files: Sequence[Path]) -> str:
    """Hash a stage's Python implementation objects and external script/rubric dependencies."""
    digest = hashlib.sha256()
    for obj in objects:
        name = getattr(obj, '__qualname__', None) or getattr(obj, '__name__', str(obj))
        digest.update(f'obj:{name}\n'.encode('utf-8'))
        try:
            src = inspect.getsource(obj)
        except (OSError, TypeError):
            src = ''
        digest.update(src.encode('utf-8', errors='replace'))
        digest.update(b'\n\x00')
    for path in files:
        p = Path(path)
        digest.update(f'file:{p.name}\n'.encode('utf-8'))
        if p.is_file():
            try:
                digest.update(hash_file(p).encode('ascii'))
            except OSError:
                digest.update(b'unreadable')
        else:
            digest.update(b'missing')
        digest.update(b'\n\x00')
    return digest.hexdigest()


def _http_get_json(url: str, *, timeout: float = 10.0) -> dict[str, Any]:
    """Fetch JSON via stdlib `urllib.request`."""
    req = urllib.request.Request(url, method='GET', headers={'Accept': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read().decode('utf-8')
    parsed = json.loads(data)
    if not isinstance(parsed, dict):
        raise ValueError(f'Expected JSON object from {url}')
    return parsed


def _run_subprocess_checked(
    cmd: Sequence[str],
    *,
    cwd: Path,
    log_fn: Any,
    cancel_event: Any | None = None,
    env: dict[str, str] | None = None,
    poll_sec: float = 0.2,
) -> subprocess.CompletedProcess[str]:
    """Execute a subprocess with cooperative cancellation, UTF-8 stdio, and log streaming."""
    log_fn(f'Running command: {" ".join(str(c) for c in cmd)}')
    child_env = dict(os.environ if env is None else env)
    child_env.setdefault('PYTHONUTF8', '1')
    child_env.setdefault('PYTHONIOENCODING', 'utf-8')
    proc = subprocess.Popen(
        [str(c) for c in cmd],
        cwd=str(cwd),
        env=child_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding='utf-8',
        errors='replace',
    )
    out_chunks: list[str] = []
    assert proc.stdout is not None
    while True:
        if cancel_event is not None and cancel_event.is_set():
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise RuntimeError('Stage cancelled while subprocess was running')
        line = proc.stdout.readline()
        if line:
            out_chunks.append(line)
            stripped = line.rstrip()
            if stripped:
                log_fn(stripped)
        elif proc.poll() is not None:
            break
        else:
            time.sleep(poll_sec)
    rest = proc.stdout.read()
    if rest:
        out_chunks.append(rest)
    rc = int(proc.wait())
    combined = ''.join(out_chunks)
    if rc != 0:
        tail = combined[-2000:]
        raise RuntimeError(f'Command failed (exit {rc}): {tail}')
    return subprocess.CompletedProcess(list(cmd), rc, combined, '')


def _run_gpu_script(
    ctx: StageContext,
    *,
    script_path: Path,
    args: list[str],
    label: str,
    cwd: Path | None = None,
) -> dict[str, Any]:
    """Run a GPU training script through `TrainingService` (with `gpu.lock`) or subprocess fallback."""
    work_dir = Path(cwd) if cwd is not None else ctx.voice_harness_root
    ts = ctx.training_service
    if ts is not None and hasattr(ts, 'run_custom_script') and hasattr(ts, 'get_job_status'):
        job = ts.run_custom_script(
            script_path=str(script_path),
            args=args,
            cwd=str(work_dir),
            label=label,
            use_gpu_lock=True,
            wait=False,
        )
        job_id = str(job['job_id'])
        ctx.set_active_job(job_id)
        ctx.log_fn(f'Launched TrainingService job {job_id} ({label})')
        poll_interval = float(ctx.params.get('job_poll_sec', 1.0))
        try:
            while True:
                if ctx.cancel_event.is_set():
                    ctx.log_fn(f'Cancel requested; stopping GPU job {job_id}')
                    try:
                        ts.stop_job(job_id)
                    finally:
                        ctx.set_active_job(None)
                    raise RuntimeError(f'Cancelled while running GPU job {job_id}')

                status = ts.get_job_status(job_id, tail_lines=30)
                state = str(status.get('status') or '')
                if state in ('done', 'failed', 'stopped'):
                    if status.get('stdout_tail'):
                        ctx.log_fn(f'[{job_id} stdout tail]\n{status["stdout_tail"]}')
                    if status.get('stderr_tail'):
                        ctx.log_fn(f'[{job_id} stderr tail]\n{status["stderr_tail"]}')
                    if state != 'done' or int(status.get('exit_code') or 0) != 0:
                        raise RuntimeError(
                            f'GPU job {job_id} ended with status={state!r}, exit_code={status.get("exit_code")}'
                        )
                    return status
                time.sleep(poll_interval)
        finally:
            ctx.set_active_job(None)

    # Direct subprocess fallback when no TrainingService is wired (e.g. unit tests / standalone CLI).
    py_exe = str(ctx.params.get('python_exe') or resolve_rocm_python())
    env = build_rocm_env()
    _run_subprocess_checked(
        [py_exe, str(script_path), *args],
        cwd=work_dir,
        log_fn=ctx.log_fn,
        cancel_event=ctx.cancel_event,
        env=env,
    )
    return {'status': 'done', 'exit_code': 0}


def _resolve_bundle_python(ctx: StageContext, *, need_openvino: bool = False) -> str:
    """Resolve Python executable for dataset bundling (torch) or OpenVINO export."""
    if need_openvino:
        if ctx.params.get('export_python'):
            return str(ctx.params['export_python'])
        if ctx.training_service is not None and getattr(ctx.training_service, 'export_python', None):
            return str(ctx.training_service.export_python)
        return str(resolve_export_python())

    if ctx.params.get('python_exe'):
        return str(ctx.params['python_exe'])
    if ctx.training_service is not None:
        for attr in ('export_python', 'rocm_python'):
            cand = getattr(ctx.training_service, attr, None)
            if cand and Path(cand).is_file():
                return str(cand)
    for fn in (resolve_export_python, resolve_rocm_python):
        cand = fn()
        if cand.is_file():
            return str(cand)
    return sys.executable


def _normalize_report_test_eval(report: Mapping[str, Any] | None) -> tuple[dict[str, Any], str]:
    """Return `(test_eval, eval_kind)` from `report`, synthesizing read-only from legacy `golden_real_eval`/`e2e_eval`."""
    if not isinstance(report, Mapping):
        return {}, 'test_eval'
    te = report.get('test_eval')
    if isinstance(te, Mapping) and te:
        return dict(te), 'test_eval'

    golden = report.get('golden_real_eval') if isinstance(report.get('golden_real_eval'), Mapping) else {}
    e2e = report.get('e2e_eval') if isinstance(report.get('e2e_eval'), Mapping) else {}
    if not golden and not e2e:
        return {}, 'legacy_golden_e2e'

    def _norm_slice(src: Mapping[str, Any]) -> dict[str, Any]:
        total = src.get('total', src.get('episodes'))
        sr = src.get('success_rate')
        passed = src.get('passed')
        if passed is None and isinstance(total, (int, float)) and isinstance(sr, (int, float)):
            passed = round(float(total) * float(sr))
        wm = src.get('world_match_rate', src.get('world_match'))
        sm = src.get('spoken_match_rate', src.get('speech_match'))
        out: dict[str, Any] = {}
        if total is not None:
            out['total'] = total
            out['episodes'] = total
        if passed is not None:
            out['passed'] = passed
        if sr is not None:
            out['success_rate'] = sr
        if wm is not None:
            out['world_match_rate'] = wm
            out['world_match'] = wm
        if sm is not None:
            out['spoken_match_rate'] = sm
            out['speech_match'] = sm
        for k in ('zero_unintended', 'avg_reward', 'avg_ms_per_episode'):
            if src.get(k) is not None:
                out[k] = src[k]
        return out

    primary = golden if golden else e2e
    norm = _norm_slice(primary)
    if norm.get('avg_ms_per_episode') is None and e2e.get('avg_ms_per_episode') is not None:
        norm['avg_ms_per_episode'] = e2e['avg_ms_per_episode']
    by_source: dict[str, Any] = {}
    if golden:
        by_source['real'] = _norm_slice(golden)
    if e2e:
        by_source['sim'] = _norm_slice(e2e)
    if by_source:
        norm['by_source'] = by_source
    norm['is_legacy_fallback'] = True
    return norm, 'legacy_golden_e2e'


def compute_eval_diff(
    current_report: Mapping[str, Any],
    deployed_report: Mapping[str, Any] | None,
    *,
    deployed_snapshot_id: str | None = None,
) -> dict[str, Any]:
    """Compute metric deltas between current Stage 6 export report and the currently deployed snapshot."""
    def _delta_section(cur: Any, prev: Any) -> dict[str, dict[str, float]]:
        if not isinstance(cur, Mapping):
            return {}
        prev_map = prev if isinstance(prev, Mapping) else {}
        out: dict[str, dict[str, float]] = {}
        for key, val in cur.items():
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
                continue
            entry: dict[str, float] = {'current': round(float(val), 6)}
            prev_val = prev_map.get(key)
            if isinstance(prev_val, (int, float)) and not isinstance(prev_val, bool) and math.isfinite(float(prev_val)):
                entry['deployed'] = round(float(prev_val), 6)
                entry['delta'] = round(float(val) - float(prev_val), 6)
            out[str(key)] = entry
        return out

    def _delta_nested_slices(cur_map: Any, prev_map: Any) -> dict[str, dict[str, dict[str, float]]]:
        if not isinstance(cur_map, Mapping):
            return {}
        p_map = prev_map if isinstance(prev_map, Mapping) else {}
        out: dict[str, dict[str, dict[str, float]]] = {}
        for slice_key, slice_val in cur_map.items():
            if isinstance(slice_val, Mapping):
                out[str(slice_key)] = _delta_section(slice_val, p_map.get(slice_key))
        return out

    def _norm_trig_split(raw_split: Any, prefix: str) -> dict[str, Any]:
        if not isinstance(raw_split, Mapping):
            return {}
        out: dict[str, Any] = {}
        for k, v in raw_split.items():
            sk = str(k)
            nk = sk[len(prefix) :] if sk.startswith(prefix) else sk
            out[nk] = v
        return out

    prev = deployed_report or {}
    cur_test, _ = _normalize_report_test_eval(current_report)
    prev_test, prev_kind = _normalize_report_test_eval(deployed_report)
    deployed_eval_kind = 'test_eval' if (deployed_report is None or prev_kind == 'test_eval') else 'legacy_golden_e2e'

    test_eval_diff: dict[str, Any] = _delta_section(cur_test, prev_test)
    for axis in ('by_domain', 'by_pattern', 'by_category', 'by_source', 'per_specialist'):
        test_eval_diff[axis] = _delta_nested_slices(
            cur_test.get(axis),
            prev_test.get(axis),
        )

    cur_trig = current_report.get('trigger_eval') if isinstance(current_report.get('trigger_eval'), Mapping) else {}
    prev_trig = prev.get('trigger_eval') if isinstance(prev.get('trigger_eval'), Mapping) else {}
    trigger_diff: dict[str, Any] = {}
    for split_name in ('val', 'test'):
        c_sp = _norm_trig_split(cur_trig.get(split_name), f'{split_name}/')
        p_sp = _norm_trig_split(prev_trig.get(split_name), f'{split_name}/')
        if c_sp:
            sp_diff: dict[str, Any] = _delta_section(c_sp, p_sp)
            sp_diff['by_domain_pattern'] = _delta_nested_slices(c_sp.get('by_domain_pattern'), p_sp.get('by_domain_pattern'))
            sp_diff['by_gate'] = _delta_nested_slices(c_sp.get('by_gate'), p_sp.get('by_gate'))
            trigger_diff[split_name] = sp_diff

    latency_deltas: dict[str, Any] = {}
    cur_lat = current_report.get('latency_summary') or {}
    prev_lat_raw = prev.get('latency_summary')
    prev_lat: dict[str, Any] = dict(prev_lat_raw) if isinstance(prev_lat_raw, Mapping) else {}
    if 'test_avg_ms_per_episode' not in prev_lat:
        legacy_lat = prev_lat.get('golden_real_avg_ms_per_episode', prev_lat.get('e2e_avg_ms_per_episode'))
        if legacy_lat is not None:
            prev_lat['test_avg_ms_per_episode'] = legacy_lat
    if isinstance(cur_lat, Mapping):
        for k, v in cur_lat.items():
            if isinstance(v, Mapping):
                latency_deltas[k] = _delta_section(v, prev_lat.get(k))
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                d = _delta_section({k: v}, {k: prev_lat.get(k)})
                latency_deltas[k] = d.get(k, {})

    return {
        'has_deployed_baseline': deployed_report is not None,
        'deployed_snapshot_id': deployed_snapshot_id,
        'deployed_eval_kind': deployed_eval_kind,
        'test_eval': test_eval_diff,
        'trigger_eval': trigger_diff,
        'latency_summary': latency_deltas,
    }


def package_single_model_tar_gz(model_dir: Path, out_tar_path: Path | None = None) -> bytes:
    """Package a single exported model directory as flat files in a gzip-compressed tar archive."""
    folder = Path(model_dir)
    if not folder.is_dir():
        raise FileNotFoundError(f'Model directory not found: {folder}')
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as tar:
        for child in sorted(folder.rglob('*')):
            if not child.is_file():
                continue
            rel = child.relative_to(folder).as_posix()
            tar.add(child, arcname=rel)
    payload = buf.getvalue()
    if out_tar_path is not None:
        out_tar_path.parent.mkdir(parents=True, exist_ok=True)
        out_tar_path.write_bytes(payload)
    return payload


def push_model_to_harness(
    harness_url: str,
    model_type: str,
    model_id: str,
    model_dir: Path,
    *,
    card: Mapping[str, Any] | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Package and upload a single model iteration to `voice-harness` `POST /api/models/install`."""
    tar_bytes = package_single_model_tar_gz(model_dir)
    url = f'{harness_url.rstrip("/")}/api/models/install'
    headers = {
        'Content-Type': 'application/gzip',
        'Accept': 'application/json',
        'X-Model-Type': str(model_type),
        'X-Model-Id': str(model_id),
    }
    if card:
        # Keep header JSON compact; full model_card.json is also inside the tar archive.
        compact_card = {
            k: card[k]
            for k in (
                'model_id',
                'model_type',
                'version',
                'version_label',
                'name',
                'note',
                'pinned',
                'backbone',
                'weights_sha256',
            )
            if k in card
        }
        headers['X-Model-Card'] = json.dumps(compact_card, separators=(',', ':'), default=str)
    req = urllib.request.Request(url, data=tar_bytes, method='POST', headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        resp_text = resp.read().decode('utf-8')
    parsed = json.loads(resp_text)
    if not isinstance(parsed, dict) or not parsed.get('ok'):
        raise RuntimeError(f'Model install rejected {model_type}/{model_id}: {parsed!r}')
    return parsed


def _load_registry_module(voice_harness_root: Path):
    """Dynamically load `voice-harness/models/registry.py` without polluting global imports."""
    mod_path = voice_harness_root / 'models' / 'registry.py'
    if not mod_path.is_file():
        raise FileNotFoundError(f'registry.py not found at {mod_path}')
    spec = importlib.util.spec_from_file_location('_voice_harness_model_registry', str(mod_path))
    if spec is None or spec.loader is None:
        raise ImportError(f'Unable to load spec for {mod_path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Stage 1: 01_raw_ingest
# ---------------------------------------------------------------------------


class RawIngestStage(StageDef):
    """Pulls raw voice-harness logs incrementally, enforces Clean-Provenance filtering, and deduplicates by `(day, id)`."""

    stage_id = '01_raw_ingest'
    label = 'Raw Log Ingest'
    order = 1
    upstream_ids = ()
    uses_gpu = False
    requires_agent = False
    manual_gate = False

    def param_schema(self) -> list[dict[str, Any]]:
        return [
            {
                'key': 'reprocess_all',
                'label': 'Re-ingest ALL raw logs',
                'type': 'bool',
                'default': False,
                'help': 'Ignore the previous watermark and re-filter every raw log from scratch.',
            },
            {
                'key': 'include_empty_commands',
                'label': 'Include empty commands',
                'type': 'bool',
                'default': False,
                'help': 'Keep turns whose command/transcript text is empty.',
            },
            {
                'key': 'include_dashboard',
                'label': 'Include dashboard test commands',
                'type': 'bool',
                'default': False,
                'help': 'Keep typed turns sent from the dashboard UI instead of live voice.',
            },
        ]

    def code_fingerprint(self) -> str:
        return _stage_code_fingerprint(
            (
                RawIngestStage.run,
                RawIngestStage._pull_remote_logs,
                RawIngestStage._scan_local_logs,
                is_external_llm_or_disallowed_record,
                is_dashboard_record,
                sanitize_ingested_record,
            ),
            (),
        )

    def code_dependency_files(self) -> tuple[Path, ...]:
        return (Path(__file__).resolve(),)

    def config_fingerprint(self, params: dict[str, Any]) -> str:
        return hash_dict({
            'harness_url': str(params.get('harness_url') or '').strip().rstrip('/'),
            'local_logs_dir': str(params.get('local_logs_dir') or '').strip(),
            'include_empty_commands': bool(params.get('include_empty_commands', False)),
            'include_dashboard': bool(params.get('include_dashboard', False)),
        })

    def _resolve_local_logs_dir(self, params: Mapping[str, Any], repo_root: Path) -> Path:
        raw = str(params.get('local_logs_dir') or '').strip()
        return Path(raw) if raw else (repo_root / 'data' / 'raw_logs')

    def _scan_local_logs(
        self,
        logs_dir: Path,
        *,
        since_day: str | None,
        since_id: str | None,
        include_empty: bool,
        include_dashboard: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[str, Path], int, int, int, str | None, str | None]:
        """Read local daily `*.jsonl` logs newer than `(since_day, since_id)` with Clean-Provenance and dashboard filtering."""
        if not logs_dir.is_dir():
            return [], {}, 0, 0, 0, since_day, since_id

        new_records: list[dict[str, Any]] = []
        catalog_files: dict[str, Path] = {}
        dropped_external_llm = 0
        dropped_empty = 0
        dropped_dashboard = 0
        latest_day = since_day
        latest_id = since_id

        for path in sorted(logs_dir.glob('*.jsonl')):
            file_day = path.stem if _DAY_RE.match(path.stem) else ''
            if since_day and file_day and file_day < since_day:
                continue
            for raw in _read_jsonl(path):
                day, rec_id = _record_day_and_id(raw, fallback_day=file_day)
                if not rec_id:
                    dropped_empty += 1
                    continue
                if not _is_after_watermark(day, rec_id, since_day, since_id):
                    continue
                # Track newest scanned watermark even for dropped records so staleness converges cleanly.
                if latest_day is None or (day, rec_id) > (latest_day, latest_id or ''):
                    latest_day, latest_id = day, rec_id

                if is_external_llm_or_disallowed_record(raw):
                    dropped_external_llm += 1
                    continue
                if not include_dashboard and is_dashboard_record(raw):
                    dropped_dashboard += 1
                    continue
                cmd = str(raw.get('command') or raw.get('transcript') or '').strip()
                if not cmd and not include_empty:
                    dropped_empty += 1
                    continue
                new_records.append(sanitize_ingested_record(raw, day=day, rec_id=rec_id))

        cat_dir = logs_dir / 'catalogs'
        if cat_dir.is_dir():
            for cat_file in sorted(cat_dir.glob('*.json')):
                catalog_files[cat_file.stem] = cat_file

        return new_records, catalog_files, dropped_external_llm, dropped_empty, dropped_dashboard, latest_day, latest_id

    def _pull_remote_logs(
        self,
        harness_url: str,
        *,
        since_day: str | None,
        since_id: str | None,
        include_empty: bool,
        include_dashboard: bool = False,
        timeout: float = 15.0,
        max_pages: int = 50,
    ) -> tuple[list[dict[str, Any]], dict[str, Any], int, int, int, str | None, str | None]:
        """Paginate `GET {harness_url}/api/logs/export` and enforce Clean-Provenance and dashboard filtering."""
        base_url = harness_url.rstrip('/')
        cur_day = since_day
        cur_id = since_id
        new_records: list[dict[str, Any]] = []
        catalogs: dict[str, Any] = {}
        dropped_external_llm = 0
        dropped_empty = 0
        dropped_dashboard = 0

        for _ in range(max_pages):
            qs: dict[str, str] = {'limit': '500'}
            if cur_day:
                qs['since_day'] = cur_day
                if cur_id:
                    qs['since_id'] = cur_id
            url = f'{base_url}/api/logs/export?{urlencode(qs)}'
            payload = _http_get_json(url, timeout=timeout)
            batch = payload.get('records') or []
            if isinstance(payload.get('catalogs'), Mapping):
                catalogs.update(payload['catalogs'])

            for raw in batch:
                if not isinstance(raw, Mapping):
                    continue
                day, rec_id = _record_day_and_id(raw)
                if not rec_id:
                    dropped_empty += 1
                    continue
                if is_external_llm_or_disallowed_record(raw):
                    dropped_external_llm += 1
                    continue
                if not include_dashboard and is_dashboard_record(raw):
                    dropped_dashboard += 1
                    continue
                cmd = str(raw.get('command') or raw.get('transcript') or '').strip()
                if not cmd and not include_empty:
                    dropped_empty += 1
                    continue
                new_records.append(sanitize_ingested_record(raw, day=day, rec_id=rec_id))

            next_day = payload.get('latest_day') or cur_day
            next_id = payload.get('latest_id') or cur_id
            if (next_day, next_id) == (cur_day, cur_id) and not batch:
                break
            cur_day, cur_id = next_day, next_id
            if not payload.get('has_more'):
                break

        return new_records, catalogs, dropped_external_llm, dropped_empty, dropped_dashboard, cur_day, cur_id

    _probe_cache_lock = threading.Lock()
    _probe_cache: dict[tuple[str, str | None, str | None, bool, bool], tuple[float, int, int]] = {}
    _probe_ttl_sec = 8.0

    def _count_remote_new_logs(
        self,
        harness_url: str,
        *,
        since_day: str | None,
        since_id: str | None,
        include_empty: bool,
        include_dashboard: bool = False,
    ) -> tuple[int, int]:
        """Count eligible non-external LLM raw logs on `voice-harness` with short TTL caching to keep polling fast."""
        cache_key = (harness_url, since_day, since_id, include_empty, include_dashboard)
        now = time.monotonic()
        with self._probe_cache_lock:
            cached = self._probe_cache.get(cache_key)
            if cached is not None and (now - cached[0]) < self._probe_ttl_sec:
                return cached[1], cached[2]

        cur_day = since_day
        cur_id = since_id
        delta_count = 0
        total_scanned = 0
        for _ in range(20):
            qs: dict[str, str] = {'limit': '1000'}
            if cur_day:
                qs['since_day'] = str(cur_day)
                if cur_id:
                    qs['since_id'] = str(cur_id)
            payload = _http_get_json(f'{harness_url}/api/logs/export?{urlencode(qs)}', timeout=3.0)
            batch = payload.get('records') or []
            total_scanned += len(batch)
            for raw in batch:
                if not isinstance(raw, Mapping) or is_external_llm_or_disallowed_record(raw):
                    continue
                if not include_dashboard and is_dashboard_record(raw):
                    continue
                cmd = str(raw.get('command') or raw.get('transcript') or '').strip()
                if cmd or include_empty:
                    delta_count += 1
            next_day = payload.get('latest_day') or cur_day
            next_id = payload.get('latest_id') or cur_id
            if not payload.get('has_more') or (not batch and (next_day, next_id) == (cur_day, cur_id)):
                break
            cur_day, cur_id = next_day, next_id

        with self._probe_cache_lock:
            self._probe_cache[cache_key] = (time.monotonic(), delta_count, total_scanned)
        return delta_count, total_scanned

    def check_staleness(self, store: StageStore, track: str, params: dict[str, Any]) -> dict[str, Any]:
        base = super().check_staleness(store, track, params)
        current = store.get_latest(track, self.stage_id)
        wm = _read_json(Path(current['artifact_dir']) / 'watermark.json') if current else None
        since_day = wm.get('latest_day') if wm else None
        since_id = wm.get('latest_id') if wm else None
        include_empty = bool(params.get('include_empty_commands', False))
        include_dashboard = bool(params.get('include_dashboard', False))

        delta_count = 0
        probe_error: str | None = None
        harness_url = str(params.get('harness_url') or '').strip().rstrip('/')
        try:
            if harness_url:
                delta_count, _ = self._count_remote_new_logs(
                    harness_url,
                    since_day=since_day,
                    since_id=since_id,
                    include_empty=include_empty,
                    include_dashboard=include_dashboard,
                )
            else:
                logs_dir = self._resolve_local_logs_dir(params, _resolve_repo_root())
                new_recs, _, _, _, _, _, _ = self._scan_local_logs(
                    logs_dir,
                    since_day=since_day,
                    since_id=since_id,
                    include_empty=include_empty,
                    include_dashboard=include_dashboard,
                )
                delta_count = len(new_recs)
        except Exception as exc:
            # Best-effort staleness check must never crash when offline or unreachable.
            delta_count = 0
            probe_error = str(exc)

        if base.get('code_changed') and current is not None:
            prev_total = int((current.get('metrics') or {}).get('total_turns', 0))
            all_total = prev_total + delta_count
            base['stale'] = True
            base['all_samples_stale'] = True
            base['delta_count'] = all_total
            if delta_count > 0:
                base['delta_label'] = (
                    f'Code changed — re-ingest all {all_total:,} turns '
                    f'({prev_total:,} existing + {delta_count:,} new)'
                )
            else:
                base['delta_label'] = f'Code changed — all {all_total:,} turns stale (re-ingest all)'
            return base

        if delta_count > 0:
            label = f'+{delta_count} new raw logs'
            base['stale'] = True
            base['delta_count'] = delta_count
            base['delta_label'] = label
            if label not in base['reasons']:
                base['reasons'].append(label)
        elif probe_error:
            base['probe_error'] = probe_error
            if current is None:
                base['delta_label'] = 'Could not reach harness logs'
        elif current is not None:
            base['delta_count'] = 0
            cfg_reasons = [r for r in base.get('reasons') or () if 'config changed' in str(r)]
            base['delta_label'] = cfg_reasons[0] if (base.get('stale') and cfg_reasons) else 'Up to date (0 new logs)'
        return base

    def run(self, ctx: StageContext) -> StageOutput:
        include_empty = bool(ctx.params.get('include_empty_commands', False))
        include_dashboard = bool(ctx.params.get('include_dashboard', False))
        reprocess_all = bool(ctx.params.get('reprocess_all', False))
        harness_url = str(ctx.params.get('harness_url') or '').strip().rstrip('/')
        catalogs_dir = ctx.staging_dir / 'catalogs'
        catalogs_dir.mkdir(parents=True, exist_ok=True)

        # 1. Inspect prior snapshot so net-new turn counts and cumulative filter totals stay consistent.
        latest_snap = ctx.store.get_latest(ctx.track, self.stage_id)
        prev_turn_keys: set[tuple[str, str]] = set()
        prior_turns: list[dict[str, Any]] = []
        prev_dropped_external_llm = 0
        prev_dropped_empty = 0
        prev_dropped_dashboard = 0
        since_day: str | None = None
        since_id: str | None = None
        if latest_snap is not None:
            prev_dir = Path(latest_snap['artifact_dir'])
            prev_rows = _read_jsonl(prev_dir / 'raw_turns.jsonl')
            prev_turn_keys = {
                (str(rec.get('day') or ''), str(rec.get('id') or rec.get('turn_id') or ''))
                for rec in prev_rows
            }
            if not reprocess_all:
                prior_turns = prev_rows
                prev_wm = _read_json(prev_dir / 'watermark.json') or {}
                prev_metrics = latest_snap.get('metrics') or {}
                since_day = prev_wm.get('latest_day')
                since_id = prev_wm.get('latest_id')
                prev_dropped_external_llm = int(prev_wm.get('dropped_external_llm', prev_metrics.get('dropped_external_llm', 0)) or 0)
                prev_dropped_empty = int(prev_wm.get('dropped_empty', prev_metrics.get('dropped_empty', 0)) or 0)
                prev_dropped_dashboard = int(
                    prev_wm.get('dropped_dashboard', prev_metrics.get('dropped_dashboard', 0)) or 0
                )
                prev_cats = prev_dir / 'catalogs'
                if prev_cats.is_dir():
                    for cat_file in prev_cats.glob('*.json'):
                        shutil.copy2(cat_file, catalogs_dir / cat_file.name)
        if reprocess_all:
            ctx.log_fn('Stage 1 reprocess_all=True: ignoring watermark and re-ingesting all raw logs')

        # 2. Pull newly arrived raw turns from HTTP harness API or local directory.
        if harness_url:
            source_desc = harness_url
            new_turns, remote_cats, dropped_external_llm, dropped_empty, dropped_dashboard, latest_day, latest_id = self._pull_remote_logs(
                harness_url,
                since_day=since_day,
                since_id=since_id,
                include_empty=include_empty,
                include_dashboard=include_dashboard,
            )
            for cat_hash, cat_payload in remote_cats.items():
                if isinstance(cat_hash, str) and cat_hash and '/' not in cat_hash and '..' not in cat_hash:
                    _atomic_write_json(catalogs_dir / f'{cat_hash}.json', cat_payload)
        else:
            logs_dir = self._resolve_local_logs_dir(ctx.params, ctx.repo_root)
            source_desc = str(logs_dir)
            new_turns, local_cats, dropped_external_llm, dropped_empty, dropped_dashboard, latest_day, latest_id = self._scan_local_logs(
                logs_dir,
                since_day=since_day,
                since_id=since_id,
                include_empty=include_empty,
                include_dashboard=include_dashboard,
            )
            for cat_hash, cat_path in local_cats.items():
                shutil.copy2(cat_path, catalogs_dir / f'{cat_hash}.json')

        # 3. Deduplicate combined stream by `(day, id)` preserving chronological order.
        merged: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for rec in prior_turns:
            key = (str(rec.get('day') or ''), str(rec.get('id') or rec.get('turn_id') or ''))
            if key not in seen:
                seen.add(key)
                merged.append(rec)

        new_added = 0
        for rec in new_turns:
            key = (str(rec.get('day') or ''), str(rec.get('id') or rec.get('turn_id') or ''))
            if key in seen:
                continue
            seen.add(key)
            merged.append(rec)
            if key not in prev_turn_keys:
                new_added += 1
            if latest_day is None or key > (latest_day, latest_id or ''):
                latest_day, latest_id = key

        # Keep dropped filter counts cumulative across incremental runs to match `total_turns` scope.
        total_dropped_external_llm = dropped_external_llm if reprocess_all else (prev_dropped_external_llm + dropped_external_llm)
        total_dropped_empty = dropped_empty if reprocess_all else (prev_dropped_empty + dropped_empty)
        total_dropped_dashboard = dropped_dashboard if reprocess_all else (prev_dropped_dashboard + dropped_dashboard)

        # Resolve latest catalog hash from ingested records or fallback to exact house_catalog.json.
        catalog_hash = next(
            (str(r['catalog']) for r in reversed(merged) if r.get('catalog')),
            _default_house_catalog_hash(ctx.voice_harness_root),
        )

        raw_turns_path = ctx.staging_dir / 'raw_turns.jsonl'
        _write_jsonl(raw_turns_path, merged)
        watermark = {
            'latest_day': latest_day,
            'latest_id': latest_id,
            'total_turns': len(merged),
            'new_turns_added': new_added,
            'dropped_external_llm': total_dropped_external_llm,
            'dropped_empty': total_dropped_empty,
            'dropped_dashboard': total_dropped_dashboard,
            'reprocessed_all': reprocess_all,
            'catalog_hash': catalog_hash,
            'source': source_desc,
            'ingested_at': utc_now_iso(),
        }
        _atomic_write_json(ctx.staging_dir / 'watermark.json', watermark)
        ctx.log_fn(
            f'Stage 1 ingest complete: total={len(merged)}, new={new_added}, '
            f'dropped_external_llm={total_dropped_external_llm}, dropped_empty={total_dropped_empty}, '
            f'dropped_dashboard={total_dropped_dashboard}'
        )
        return StageOutput(
            status='passed',
            metrics={
                'total_turns': len(merged),
                'new_turns_added': new_added,
                'dropped_external_llm': total_dropped_external_llm,
                'dropped_empty': total_dropped_empty,
                'dropped_dashboard': total_dropped_dashboard,
                'reprocessed_all': reprocess_all,
                'catalog_hash': catalog_hash,
            },
            config_hash=self.config_fingerprint(ctx.params),
            code_sha=git_short_sha(ctx.repo_root),
        )

    def validate(self, snapshot_dir: Path, output: StageOutput) -> dict[str, Any]:
        errors: list[str] = []
        if not (snapshot_dir / 'raw_turns.jsonl').is_file():
            errors.append('raw_turns.jsonl missing')
        wm = _read_json(snapshot_dir / 'watermark.json')
        if wm is None:
            errors.append('watermark.json missing or invalid')
        return {'ok': len(errors) == 0, 'errors': errors, 'warnings': []}


# ---------------------------------------------------------------------------
# Stage 2: 02_curate_swarm
# ---------------------------------------------------------------------------


class CurateSwarmStage(StageDef):
    """Incremental Stage 2 curation backed by SQLite verdict cache and Antigravity Ultra swarm handoff."""

    stage_id = '02_curate_swarm'
    label = 'Curate Swarm'
    order = 2
    upstream_ids = ('01_raw_ingest',)
    uses_gpu = False
    requires_agent = True
    manual_gate = False

    def _rubric_path(self, params: Mapping[str, Any]) -> Path:
        raw = str(params.get('rubric_path') or '').strip()
        return Path(raw) if raw else DEFAULT_RUBRIC_PATH

    def _rubric_hash(self, params: Mapping[str, Any]) -> str:
        path = self._rubric_path(params)
        if path.is_file():
            return hash_file(path)
        return hash_dict({'missing_rubric': str(path)})

    def param_schema(self) -> list[dict[str, Any]]:
        return [
            {
                'key': 'reprocess_all',
                'label': 'Re-curate ALL turns (ignore cache)',
                'type': 'bool',
                'default': False,
                'help': 'Bypass the SQLite verdict cache and re-curate every turn in Stage 1.',
            },
            {
                'key': 'shard_size',
                'label': 'Turns per shard',
                'type': 'int',
                'default': 25,
                'min': 5,
                'max': 100,
                'help': 'Maximum turns per curation shard.',
            },
        ]

    def code_dependency_files(self) -> tuple[Path, ...]:
        repo = _resolve_repo_root()
        vh = _resolve_voice_harness_root(repo)
        return (
            Path(__file__).resolve(),
            repo / 'ettin' / 'pipeline_runner' / 'curate.py',
            DEFAULT_RUBRIC_PATH,
            vh / 'training' / 'agentic' / 'house_catalog.json',
            vh / 'training' / 'agentic' / 'real_episodes.py',
            *_entity_dependency_files(vh),
        )

    def code_fingerprint(self) -> str:
        return _stage_code_fingerprint(
            (
                CurateSwarmStage.run,
                CurateSwarmStage._extract_turns_and_keys,
                CurateSwarmStage._unwrap_cached_row,
                CurateSwarmStage._prepare_fallback_manifest,
            ),
            self.code_dependency_files()[1:],
        )

    def config_fingerprint(self, params: dict[str, Any]) -> str:
        r_hash = self._rubric_hash(params)
        mode = str(params.get('curate_mode') or 'agent').strip()
        # Match `curate.py` `apply_stage2` config_hash verbatim in normal agent mode so committed snapshots stay fresh.
        if mode == 'agent':
            return r_hash
        return hash_dict({'rubric_hash': r_hash, 'curate_mode': mode})

    def _extract_turns_and_keys(
        self,
        store: StageStore,
        stage1_snap: Mapping[str, Any],
        rubric_hash: str,
        default_catalog_hash: str,
    ) -> tuple[list[dict[str, Any]], dict[str, str]]:
        raw_rows = _read_jsonl(Path(stage1_snap['artifact_dir']) / 'raw_turns.jsonl')
        turns: list[dict[str, Any]] = []
        seen: set[str] = set()
        key_by_turn: dict[str, str] = {}
        for row in raw_rows:
            day, rec_id = _record_day_and_id(row)
            tid = str(row.get('turn_id') or (f'{day}/{rec_id}' if (day and rec_id) else rec_id)).strip()
            if not tid or tid in seen:
                continue
            seen.add(tid)
            cat_hash = str(row.get('catalog_hash') or row.get('catalog') or default_catalog_hash).strip() or default_catalog_hash
            item = {**row, 'turn_id': tid, 'catalog_hash': cat_hash}
            turns.append(item)
            key_by_turn[tid] = store.make_verdict_key(tid, rubric_hash, cat_hash)
        return turns, key_by_turn

    @staticmethod
    def _unwrap_cached_row(row: Mapping[str, Any]) -> dict[str, Any]:
        payload = row.get('payload')
        if isinstance(payload, str):
            payload = json.loads(payload)
        if isinstance(payload, Mapping):
            merged = dict(payload)
            for key in ('turn_id', 'verdict', 'reason', 'error_type', 'worker_model'):
                if key not in merged and row.get(key) is not None:
                    merged[key] = row[key]
            return merged
        return dict(row)

    def check_staleness(self, store: StageStore, track: str, params: dict[str, Any]) -> dict[str, Any]:
        base = super().check_staleness(store, track, params)
        rubric_hash = self._rubric_hash(params)
        default_cat_hash = _default_house_catalog_hash(_resolve_voice_harness_root())
        stage1 = store.get_latest(track, '01_raw_ingest')
        if stage1 is None:
            base['rubric_hash'] = rubric_hash
            base['catalog_hash'] = default_cat_hash
            base['uncached_turns'] = 0
            base['delta_count'] = 0
            base['delta_label'] = 'Waiting on Stage 1 (Raw Log Ingest)'
            return base

        turns, key_by_turn = self._extract_turns_and_keys(store, stage1, rubric_hash, default_cat_hash)
        cached_map = store.get_verdicts_by_keys(list(key_by_turn.values())) if key_by_turn else {}
        cached_resolved = sum(
            1
            for tid, vkey in key_by_turn.items()
            if vkey in cached_map and self._unwrap_cached_row(cached_map[vkey]).get('verdict') in ('accept', 'reject')
        )
        uncached = len(turns) - cached_resolved

        base['rubric_hash'] = rubric_hash
        base['catalog_hash'] = default_cat_hash
        base['total_turns'] = len(turns)
        base['cached_turns'] = cached_resolved
        base['uncached_turns'] = uncached
        if base.get('code_changed') and turns:
            base['stale'] = True
            base['all_samples_stale'] = True
            base['uncached_turns'] = len(turns)
            base['delta_count'] = len(turns)
            base['delta_label'] = f'Code/approach changed — all {len(turns):,} turns stale'
            return base
        if uncached > 0:
            label = f'+{uncached} uncached turns'
            base['stale'] = True
            base['delta_count'] = uncached
            base['delta_label'] = label
            if label not in base['reasons']:
                base['reasons'].append(label)
        return base

    def _prepare_fallback_manifest(
        self,
        ctx: StageContext,
        stage1_snap: Mapping[str, Any],
        uncached: Sequence[dict[str, Any]],
        *,
        total_count: int,
        cached_count: int,
        rubric_path: Path,
        rubric_hash: str,
        default_catalog_hash: str,
    ) -> dict[str, Any]:
        """Fallback shard/manifest writer when `ettin.pipeline_runner.curate` is unavailable."""
        work_dir = ctx.store.cache_dir / 'stage2_work' / f"{stage1_snap['id']}_{rubric_hash[:8]}"
        verdicts_dir = work_dir / 'verdicts'
        escalations_dir = work_dir / 'escalations'
        work_dir.mkdir(parents=True, exist_ok=True)
        verdicts_dir.mkdir(parents=True, exist_ok=True)
        escalations_dir.mkdir(parents=True, exist_ok=True)

        shards: list[dict[str, Any]] = []
        shard_size = int(ctx.params.get('shard_size', 25))
        for idx in range(0, len(uncached), max(1, shard_size)):
            chunk = list(uncached[idx : idx + max(1, shard_size)])
            shard_id = f'shard_{len(shards) + 1:02d}'
            shard_path = work_dir / f'{shard_id}.jsonl'
            _write_jsonl(shard_path, chunk)
            shards.append({
                'shard_id': shard_id,
                'path': str(shard_path),
                'count': len(chunk),
                'turn_ids': [str(t['turn_id']) for t in chunk],
            })

        manifest_path = work_dir / 'manifest.json'
        house_cat = ctx.voice_harness_root / 'training' / 'agentic' / 'house_catalog.json'
        manifest = {
            'track': ctx.track,
            'raw_snapshot_id': stage1_snap['id'],
            'raw_turns_path': str(Path(stage1_snap['artifact_dir']) / 'raw_turns.jsonl'),
            'rubric_path': str(rubric_path),
            'rubric_hash': rubric_hash,
            'house_catalog_path': str(house_cat) if house_cat.is_file() else None,
            'default_catalog_hash': default_catalog_hash,
            'total_raw_turns': total_count,
            'cached_count': cached_count,
            'uncached_count': len(uncached),
            'shards': shards,
            'verdicts_dir': str(verdicts_dir),
            'escalations_dir': str(escalations_dir),
            'manifest_path': str(manifest_path),
            'prepared_at': utc_now_iso(),
        }
        _atomic_write_json(manifest_path, manifest)
        return manifest

    def run(self, ctx: StageContext) -> StageOutput:
        stage1_snap = ctx.upstream_snapshots['01_raw_ingest']
        rubric_path = self._rubric_path(ctx.params)
        rubric_hash = self._rubric_hash(ctx.params)
        default_cat_hash = _default_house_catalog_hash(ctx.voice_harness_root)
        curate_mode = str(ctx.params.get('curate_mode') or 'agent').strip()
        reprocess_all = bool(ctx.params.get('reprocess_all', False) or ctx.params.get('ignore_cache', False))

        turns, key_by_turn = self._extract_turns_and_keys(ctx.store, stage1_snap, rubric_hash, default_cat_hash)
        cached_map = {} if reprocess_all else (ctx.store.get_verdicts_by_keys(list(key_by_turn.values())) if key_by_turn else {})

        uncached: list[dict[str, Any]] = []
        for turn in turns:
            vkey = key_by_turn[turn['turn_id']]
            row = cached_map.get(vkey)
            if reprocess_all or row is None or self._unwrap_cached_row(row).get('verdict') not in ('accept', 'reject'):
                uncached.append(turn)

        # Deterministic smoke-test pass OR 100% verdict cache hit -> materialize Stage 2 snapshot immediately.
        if curate_mode == 'deterministic_pass' or (len(uncached) == 0 and not reprocess_all):
            accepted: list[dict[str, Any]] = []
            rejected: list[dict[str, Any]] = []
            for turn in turns:
                tid = turn['turn_id']
                vkey = key_by_turn[tid]
                if vkey in cached_map:
                    rec = self._unwrap_cached_row(cached_map[vkey])
                    verdict = rec.get('verdict')
                    merged_rec = {
                        'turn_id': tid,
                        'command': str(rec.get('command') or turn.get('command') or turn.get('transcript') or '').strip(),
                        'family': str(rec.get('family') or 'real_log'),
                        'verdict': verdict,
                        'reason': str(rec.get('reason') or ''),
                        'error_type': str(rec.get('error_type') or ''),
                        'history': rec.get('history') if isinstance(rec.get('history'), list) else list(turn.get('history') or []),
                        'oracle_steps': rec.get('oracle_steps') or [],
                        'expected_states': rec.get('expected_states') or {},
                        'expected_spoken_substrings': rec.get('expected_spoken_substrings') or [],
                        'initial_state_overrides': rec.get('initial_state_overrides') or {},
                        'worker_model': str(rec.get('worker_model') or ''),
                    }
                    if verdict == 'accept':
                        accepted.append(merged_rec)
                    else:
                        rejected.append(merged_rec)
                else:
                    # Deterministic pass mode: accept turns already carrying oracle_steps, else reject cleanly.
                    steps = turn.get('oracle_steps') if isinstance(turn.get('oracle_steps'), list) else []
                    cmd = str(turn.get('command') or turn.get('transcript') or '').strip()
                    if steps and cmd:
                        accepted.append({
                            'turn_id': tid,
                            'command': cmd,
                            'family': str(turn.get('family') or 'real_log'),
                            'verdict': 'accept',
                            'reason': 'deterministic_pass',
                            'history': list(turn.get('history') or []),
                            'oracle_steps': steps,
                            'expected_states': dict(turn.get('expected_states') or {}),
                            'expected_spoken_substrings': list(turn.get('expected_spoken_substrings') or []),
                            'initial_state_overrides': dict(turn.get('initial_state_overrides') or {}),
                            'worker_model': 'deterministic_pass',
                        })
                    else:
                        rejected.append({
                            'turn_id': tid,
                            'command': cmd,
                            'family': 'real_log',
                            'verdict': 'reject',
                            'error_type': 'no_oracle_steps',
                            'reason': 'Turn lacks oracle_steps in deterministic_pass mode',
                            'history': list(turn.get('history') or []),
                            'worker_model': 'deterministic_pass',
                        })

            _write_jsonl(ctx.staging_dir / 'accepted_real.jsonl', accepted)
            _write_jsonl(ctx.staging_dir / 'rejected_real.jsonl', rejected)
            total = len(turns)
            metrics = {
                'total_turns': total,
                'cached_hits': total - len(uncached),
                'newly_curated': 0,
                'accepted': len(accepted),
                'rejected': len(rejected),
                'acceptance_rate': round(len(accepted) / total, 4) if total else 0.0,
            }
            report = {
                'track': ctx.track,
                'raw_snapshot_id': stage1_snap['id'],
                'rubric_hash': rubric_hash,
                'catalog_hash': default_cat_hash,
                'curate_mode': curate_mode,
                'metrics': metrics,
                'error_type_counts': dict(Counter(r.get('error_type') or 'unknown' for r in rejected)),
                'completed_at': utc_now_iso(),
            }
            _atomic_write_json(ctx.staging_dir / 'curate_report.json', report)
            ctx.log_fn(
                f'Stage 2 materialized directly (mode={curate_mode}): '
                f'total={total}, accepted={len(accepted)}, rejected={len(rejected)}'
            )
            return StageOutput(
                status='passed',
                metrics=metrics,
                config_hash=self.config_fingerprint(ctx.params),
                code_sha=git_short_sha(ctx.repo_root),
            )

        # Uncached turns remain -> prepare persistent shards/manifest and pause for Antigravity Ultra curation.
        house_cat = ctx.voice_harness_root / 'training' / 'agentic' / 'house_catalog.json'
        try:
            from nano_voice_agent.mlops.curate import prepare_stage2

            manifest = prepare_stage2(
                ctx.store,
                track=ctx.track,
                raw_snapshot_id=stage1_snap['id'],
                rubric_path=rubric_path,
                shard_size=int(ctx.params.get('shard_size', 25)),
                house_catalog_path=house_cat if house_cat.is_file() else None,
                voice_harness_root=ctx.voice_harness_root,
                ignore_cache=reprocess_all,
            )
        except Exception as exc:
            ctx.log_fn(f'prepare_stage2 import/call fallback ({exc}); writing manifest directly')
            manifest = self._prepare_fallback_manifest(
                ctx,
                stage1_snap,
                uncached,
                total_count=len(turns),
                cached_count=0 if reprocess_all else (len(turns) - len(uncached)),
                rubric_path=rubric_path,
                rubric_hash=rubric_hash,
                default_catalog_hash=default_cat_hash,
            )

        payload = {
            'run_id': ctx.run_id,
            'track': ctx.track,
            'stage_id': self.stage_id,
            'raw_snapshot_id': stage1_snap['id'],
            'uncached_turns': int(manifest.get('uncached_count', len(uncached))),
            'cached_turns': int(manifest.get('cached_count', 0 if reprocess_all else (len(turns) - len(uncached)))),
            'total_turns': int(manifest.get('total_raw_turns', len(turns))),
            'reprocess_all': bool(reprocess_all),
            'shard_count': len(manifest.get('shards') or []),
            'rubric_hash': rubric_hash,
            'catalog_hash': str(manifest.get('default_catalog_hash') or default_cat_hash),
            'digest_hash': str(manifest.get('digest_hash') or ''),
            'digest_changed_groups': list(manifest.get('digest_changed_groups') or []),
            'manifest_path': str(manifest['manifest_path']),
            'swarm_complete_path': str(manifest.get('swarm_complete_path') or ''),
            'swarm_heartbeat_path': str(manifest.get('swarm_heartbeat_path') or ''),
            'workflow_path': str(ctx.repo_root / 'ettin' / 'pipeline_runner' / 'workflows' / 'curate_agentic.py'),
            'skill_hint': '/pipeline-curate --reprocess-all' if reprocess_all else '/pipeline-curate',
        }
        ctx.log_fn(
            f"Stage 2 pausing awaiting_agent: {payload['uncached_turns']} uncached turns "
            f"(manifest={payload['manifest_path']})"
        )
        return StageOutput(
            status='awaiting_agent',
            metrics={
                'total_turns': payload['total_turns'],
                'cached_turns': payload['cached_turns'],
                'uncached_turns': payload['uncached_turns'],
            },
            config_hash=self.config_fingerprint(ctx.params),
            code_sha=git_short_sha(ctx.repo_root),
            pending_agent_payload=payload,
        )

    def validate(self, snapshot_dir: Path, output: StageOutput) -> dict[str, Any]:
        errors: list[str] = []
        for fname in ('accepted_real.jsonl', 'rejected_real.jsonl', 'curate_report.json'):
            if not (snapshot_dir / fname).is_file():
                errors.append(f'{fname} missing')
        if _read_json(snapshot_dir / 'curate_report.json') is None:
            errors.append('curate_report.json is invalid JSON')
        return {'ok': len(errors) == 0, 'errors': errors, 'warnings': []}


# ---------------------------------------------------------------------------
# Stage 3: 03_dataset_build
# ---------------------------------------------------------------------------

_AUTO_CONTEXT_MODE = 'compressed'
_REAL_TRAIN_AUG_COPIES = 2
_FALLBACK_SIM_TRAIN = 5000


def compute_symmetrical_sim_counts(
    *,
    real_train: int,
    real_val: int,
    real_test: int,
    synthetic_pct: float = 90.0,
    val_pct: float = 10.0,
    test_pct: float = 10.0,
    real_aug_copies: int = _REAL_TRAIN_AUG_COPIES,
    llm_aug_train: int = 0,
    llm_aug_val: int = 0,
    llm_aug_test: int = 0,
    fallback_sim_train: int = _FALLBACK_SIM_TRAIN,
) -> tuple[int, int, int]:
    """Compute `(n_sim_train, n_sim_val, n_sim_test)` mirroring the exact `real:aug:sim` ratio across all 3 splits."""
    p = max(0.0, min(99.0, float(synthetic_pct))) / 100.0
    v = max(0.0, min(45.0, float(val_pct))) / 100.0
    t = max(0.0, min(45.0, float(test_pct))) / 100.0
    train_share = max(0.05, 1.0 - v - t)

    aug_mult = 1 + max(0, int(real_aug_copies))
    non_sim_train = max(0, int(real_train)) * aug_mult + max(0, int(llm_aug_train))
    # `real_aug` is train-only, so val and test non-sim bases exclude `real_aug` inflation.
    non_sim_val = max(0, int(real_val)) + max(0, int(llm_aug_val))
    non_sim_test = max(0, int(real_test)) + max(0, int(llm_aug_test))

    if p <= 0.0:
        n_sim_train = 0
        n_sim_val = 1 if (v > 0.0 and non_sim_val == 0) else 0
        n_sim_test = 1 if (t > 0.0 and non_sim_test == 0) else 0
        return n_sim_train, n_sim_val, n_sim_test

    n_sim_train = round(non_sim_train * p / (1.0 - p)) if non_sim_train > 0 else max(0, int(fallback_sim_train))
    n_sim_val = (
        round(non_sim_val * p / (1.0 - p))
        if non_sim_val > 0
        else (round(n_sim_train * v / train_share) if v > 0.0 else 0)
    )
    n_sim_test = (
        round(non_sim_test * p / (1.0 - p))
        if non_sim_test > 0
        else (round(n_sim_train * t / train_share) if t > 0.0 else 0)
    )
    return int(n_sim_train), int(n_sim_val), int(n_sim_test)


def compute_sim_episode_counts(
    *,
    real_train: int,
    real_val: int,
    synthetic_pct: float = 90.0,
    val_pct: float = 10.0,
    real_train_aug_copies: int = _REAL_TRAIN_AUG_COPIES,
    fallback_sim_train: int = _FALLBACK_SIM_TRAIN,
) -> tuple[int, int]:
    """Compute `(n_sim_train, n_sim_val)` from target synthetic train share and total val percentage."""
    p = max(0.0, min(99.0, float(synthetic_pct))) / 100.0
    v = max(0.0, min(50.0, float(val_pct))) / 100.0

    # Derive simulated training episodes from the effective real training base (real + aug copies).
    real_train_eff = max(0, int(real_train)) * (1 + max(0, int(real_train_aug_copies)))
    if p <= 0.0:
        n_sim_train = 0
    elif real_train_eff > 0:
        n_sim_train = round(real_train_eff * p / (1.0 - p))
    else:
        n_sim_train = max(0, int(fallback_sim_train))

    # Derive simulated validation episodes so `(real_val + n_sim_val)` hits `val_pct` of `(train + val)`.
    total_train_eff = real_train_eff + n_sim_train
    if v <= 0.0 or total_train_eff <= 0:
        n_sim_val = 0
    else:
        target_val = round(total_train_eff * v / (1.0 - v))
        if int(real_val) <= 0 and target_val <= 0:
            target_val = 1
        n_sim_val = max(0, target_val - max(0, int(real_val)))

    return int(n_sim_train), int(n_sim_val)


def _resolve_s3_context_mode(stage3_dir: Path) -> str:
    """Read `context_mode` from Stage 3 `dataset_report.json`, falling back to `_AUTO_CONTEXT_MODE`."""
    report = _read_json(stage3_dir / 'dataset_report.json') or {}
    mode = str(report.get('context_mode') or '').strip().lower()
    return mode if mode in ('compressed', 'standard') else _AUTO_CONTEXT_MODE


class DatasetBuildStage(StageDef):
    """Assigns sticky splits for curated real turns and builds the combined `.pt` dataset bundle."""

    stage_id = '03_dataset_build'
    label = 'Dataset Build'
    order = 3
    upstream_ids = ('02_curate_swarm',)
    uses_gpu = False
    requires_agent = False
    manual_gate = False

    def param_schema(self) -> list[dict[str, Any]]:
        return [
            {
                'key': 'synthetic_pct',
                'label': 'Portion synthetic (%)',
                'type': 'float',
                'default': 90,
                'min': 0,
                'max': 99,
                'step': 1,
                'help': 'Target % of simulated episodes out of all data (mirrored symmetrically across train, val, and test).',
            },
            {
                'key': 'val_pct',
                'label': 'Validation split (%)',
                'type': 'float',
                'default': 10,
                'min': 1,
                'max': 40,
                'step': 1,
                'help': 'Target % of real clusters and episodes allocated to validation.',
            },
            {
                'key': 'test_pct',
                'label': 'Test split (%)',
                'type': 'float',
                'default': 10,
                'min': 1,
                'max': 40,
                'step': 1,
                'help': 'Target % of real clusters and episodes allocated to the held-out test set.',
            },
            {'key': 'seed', 'label': 'Random seed', 'type': 'int', 'default': 42, 'min': 0, 'max': 999999},
        ]

    def code_dependency_files(self) -> tuple[Path, ...]:
        repo = _resolve_repo_root()
        vh = _resolve_voice_harness_root(repo)
        return (
            Path(__file__).resolve(),
            vh / 'ettin_contract' / 'splits.py',
            vh / 'training' / 'agentic' / 'data_gen.py',
            vh / 'training' / 'agentic' / 'augment.py',
            vh / 'training' / 'agentic' / 'real_episodes.py',
            vh / 'training' / 'agentic' / 'house_catalog.json',
            vh / 'models' / 'agentic' / 'types.py',
            repo / 'ettin' / 'pipeline' / 'data_core' / 'splits.py',
            repo / 'ettin' / 'pipeline' / 'data_core' / 'augment.py',
            repo / 'ettin' / 'pipeline' / 'data_core' / 'synthesize.py',
            *_entity_dependency_files(vh),
        )

    def code_fingerprint(self) -> str:
        return _stage_code_fingerprint((DatasetBuildStage.run,), self.code_dependency_files()[1:])

    def config_fingerprint(self, params: dict[str, Any]) -> str:
        cfg: dict[str, Any] = {
            'synthetic_pct': float(params.get('synthetic_pct', 90.0)),
            'val_pct': float(params.get('val_pct', 10.0)),
            'test_pct': float(params.get('test_pct', 10.0)),
            'seed': int(params.get('seed', 42)),
            'context_mode': _AUTO_CONTEXT_MODE,
            'split_ratios': list(params.get('split_ratios', [0.8, 0.1, 0.1])),
        }
        # Preserve legacy direct-count overrides if passed programmatically without percentage params.
        if 'n_sim_train' in params and 'synthetic_pct' not in params:
            cfg['n_sim_train'] = int(params['n_sim_train'])
        if 'n_sim_val' in params and 'val_pct' not in params:
            cfg['n_sim_val'] = int(params['n_sim_val'])
        if 'n_sim_test' in params and 'test_pct' not in params:
            cfg['n_sim_test'] = int(params['n_sim_test'])
        return hash_dict(cfg)

    def check_staleness(self, store: StageStore, track: str, params: dict[str, Any]) -> dict[str, Any]:
        base = super().check_staleness(store, track, params)
        s2_snap = store.get_latest(track, '02_curate_swarm')
        if s2_snap is None:
            base['delta_count'] = 0
            base['delta_label'] = 'Waiting on Stage 2 (Curate Swarm)'
            return base

        current = store.get_latest(track, self.stage_id)
        up_accepted = int((s2_snap.get('metrics') or {}).get('accepted', 0))
        cur_m = (current.get('metrics') or {}) if current is not None else {}
        prev_real = int(cur_m.get('real_train', 0)) + int(cur_m.get('real_val', 0)) + int(cur_m.get('real_test', cur_m.get('real_golden', 0)))

        # Estimate simulated training episodes from current or expected real train count.
        if 'n_sim_train' in params and 'synthetic_pct' not in params:
            n_sim_train = int(params['n_sim_train'])
        else:
            val_pct = float(params.get('val_pct', 10.0))
            test_pct = float(params.get('test_pct', 10.0))
            if current is not None and prev_real == up_accepted and cur_m.get('real_train') is not None:
                est_real_train = int(cur_m['real_train'])
            else:
                train_frac = max(0.1, (100.0 - val_pct - test_pct) / 100.0)
                est_real_train = round(up_accepted * train_frac)
            n_sim_train, _, _ = compute_symmetrical_sim_counts(
                real_train=est_real_train,
                real_val=0,
                real_test=0,
                synthetic_pct=float(params.get('synthetic_pct', 90.0)),
                val_pct=val_pct,
                test_pct=test_pct,
            )

        if current is None:
            if up_accepted > 0:
                base['delta_count'] = up_accepted
                base['delta_label'] = f'+{up_accepted} curated samples (+{n_sim_train:,} sim)'
            else:
                base['delta_count'] = n_sim_train
                base['delta_label'] = f'+{n_sim_train:,} sim episodes ready'
        elif base.get('code_changed'):
            base['delta_count'] = up_accepted + n_sim_train
            base['all_samples_stale'] = True
            base['delta_label'] = f'Code changed — rebuild all ({up_accepted} real + {n_sim_train:,} sim)'
        elif base['stale']:
            diff = max(0, up_accepted - prev_real)
            base['delta_count'] = diff
            if diff > 0:
                base['delta_label'] = f'+{diff} new curated samples'
            else:
                base['delta_label'] = f"Rebuild needed ({s2_snap['id'][:5]})"
        else:
            base['delta_count'] = 0
            base['delta_label'] = 'Up to date'
        return base

    def run(self, ctx: StageContext) -> StageOutput:
        from nano_voice_agent.training.trigger.splits import categorize_record, fuzzy_canonical_command

        stage2_dir = Path(ctx.upstream_snapshots['02_curate_swarm']['artifact_dir'])
        accepted_path = stage2_dir / 'accepted_real.jsonl'
        rejected_path = stage2_dir / 'rejected_real.jsonl'
        gaps_path = stage2_dir / 'harness_gaps.jsonl'
        aug_path = stage2_dir / 'augmented_episodes.jsonl'

        records = _read_jsonl(accepted_path)
        rejected_real = _read_jsonl(rejected_path) if rejected_path.is_file() else []
        harness_gaps = _read_jsonl(gaps_path) if gaps_path.is_file() else []
        augmented_recs = _read_jsonl(aug_path) if aug_path.is_file() else []

        seed = int(ctx.params.get('seed', 42))
        synthetic_pct = float(ctx.params.get('synthetic_pct', 90.0))
        val_pct = float(ctx.params.get('val_pct', 10.0))
        test_pct = float(ctx.params.get('test_pct', 10.0))
        if 'split_ratios' in ctx.params and 'val_pct' not in ctx.params and 'test_pct' not in ctx.params:
            rr = ctx.params['split_ratios']
            rs = sum(float(x) for x in rr) or 1.0
            val_pct = round(100.0 * float(rr[1]) / rs, 4)
            test_pct = round(100.0 * float(rr[2]) / rs, 4)
        train_pct = max(0.0, 100.0 - val_pct - test_pct)
        ratios = (train_pct, val_pct, test_pct)
        context_mode = _AUTO_CONTEXT_MODE

        # Fuzzy-cluster and categorize ALL real turns (`accepted + rejected + harness_gaps`)
        # before assigning sticky `(domain, pattern)`-stratified splits in SQLite.
        all_real_records = [*records, *rejected_real, *harness_gaps]
        categories_by_cluster: dict[str, tuple[str, str]] = {}
        turn_clusters: dict[str, str] = {}
        forced_clusters: dict[str, str] = {}
        force_splits_in = ctx.params.get('force_splits') if isinstance(ctx.params.get('force_splits'), Mapping) else {}
        priority = {'test': 3, 'val': 2, 'train': 1}

        for idx, rec in enumerate(all_real_records):
            tid = str(rec.get('turn_id') or rec.get('id') or f'real_{idx}')
            ck = str(rec.get('cluster_key') or '').strip() or fuzzy_canonical_command(str(rec.get('command') or '')) or tid
            turn_clusters[tid] = ck
            dom, pat = categorize_record(rec)
            if ck not in categories_by_cluster or rec.get('verdict') == 'accept':
                categories_by_cluster[ck] = (dom, pat)
            raw_force = force_splits_in.get(tid) or force_splits_in.get(ck)
            if raw_force:
                sp = str(raw_force).strip().lower()
                sp = 'test' if sp == 'golden_real' else sp
                if sp in priority:
                    prev = forced_clusters.get(ck)
                    if prev is None or priority[sp] > priority[prev]:
                        forced_clusters[ck] = sp

        cluster_splits = ctx.store.get_or_assign_splits(
            ctx.track,
            list(categories_by_cluster.keys()),
            ratios=ratios,
            seed=seed,
            force_splits=forced_clusters or None,
            categories=categories_by_cluster,
        )

        # Map each turn_id to its cluster split (respecting explicit conflicting force_splits so leakage is caught).
        turn_splits: dict[str, str] = {}
        for idx, rec in enumerate(all_real_records):
            tid = str(rec.get('turn_id') or rec.get('id') or f'real_{idx}')
            ck = turn_clusters[tid]
            raw_force = force_splits_in.get(tid)
            if raw_force:
                sp = str(raw_force).strip().lower()
                sp = 'test' if sp == 'golden_real' else sp
                turn_splits[tid] = sp if sp in priority else cluster_splits.get(ck, 'train')
            else:
                turn_splits[tid] = cluster_splits.get(ck, 'train')

        # Count accepted real + LLM-aug episodes per split for symmetrical `real:aug:sim` sizing.
        real_split_counts = {'train': 0, 'val': 0, 'test': 0}
        for idx, rec in enumerate(records):
            tid = str(rec.get('turn_id') or rec.get('id') or f'real_{idx}')
            sp = turn_splits.get(tid, 'train')
            if sp in real_split_counts:
                real_split_counts[sp] += 1

        llm_aug_split_counts = {'train': 0, 'val': 0, 'test': 0}
        for rec in augmented_recs:
            if rec.get('verdict', 'accept') != 'accept':
                continue
            sp = str(rec.get('split') or '').strip().lower()
            if sp in llm_aug_split_counts:
                llm_aug_split_counts[sp] += 1

        calc_sim_train, calc_sim_val, calc_sim_test = compute_symmetrical_sim_counts(
            real_train=real_split_counts['train'],
            real_val=real_split_counts['val'],
            real_test=real_split_counts['test'],
            synthetic_pct=synthetic_pct,
            val_pct=val_pct,
            test_pct=test_pct,
            llm_aug_train=llm_aug_split_counts['train'],
            llm_aug_val=llm_aug_split_counts['val'],
            llm_aug_test=llm_aug_split_counts['test'],
        )
        n_sim_train = (
            int(ctx.params['n_sim_train'])
            if ('n_sim_train' in ctx.params and 'synthetic_pct' not in ctx.params)
            else calc_sim_train
        )
        n_sim_val = (
            int(ctx.params['n_sim_val'])
            if ('n_sim_val' in ctx.params and 'val_pct' not in ctx.params)
            else calc_sim_val
        )
        n_sim_test = (
            int(ctx.params['n_sim_test'])
            if ('n_sim_test' in ctx.params and 'test_pct' not in ctx.params)
            else calc_sim_test
        )

        ctx.log_fn(
            f'Dataset sizing: real(train={real_split_counts["train"]}, val={real_split_counts["val"]}, test={real_split_counts["test"]}), '
            f'target(synthetic={synthetic_pct:g}%, val={val_pct:g}%, test={test_pct:g}%) '
            f'-> sim(train={n_sim_train:,}, val={n_sim_val:,}, test={n_sim_test:,}), context_mode={context_mode}'
        )

        split_map_path = ctx.staging_dir / 'split_map.json'
        bundle_path = ctx.staging_dir / 'dataset_bundle.pt'
        report_path = ctx.staging_dir / 'dataset_report.json'
        stt_confusions_path = ctx.staging_dir / 'stt_confusions.json'
        _atomic_write_json(split_map_path, {'turn_splits': turn_splits, 'cluster_splits': cluster_splits})

        # Mine empirical train-only STT confusions from curated train turns, house catalog names, and Stage 1 raw logs.
        from nano_voice_agent.training.trigger.augment import mine_empirical_stt_confusions

        catalog_entity_names: dict[str, str] = {}
        house_cat_path = ctx.voice_harness_root / 'training' / 'agentic' / 'house_catalog.json'
        cat_obj = _read_json(house_cat_path)
        if isinstance(cat_obj, dict):
            for ent in cat_obj.get('entities') or ():
                if isinstance(ent, Mapping) and ent.get('entity_id') and ent.get('friendly_name'):
                    catalog_entity_names[str(ent['entity_id'])] = str(ent['friendly_name'])
            areas_obj = cat_obj.get('areas')
            if isinstance(areas_obj, Mapping):
                for aid, aname in areas_obj.items():
                    if aname:
                        catalog_entity_names[str(aid)] = str(aname)
            elif isinstance(areas_obj, list):
                for a in areas_obj:
                    if isinstance(a, Mapping) and a.get('area_id') and a.get('name'):
                        catalog_entity_names[str(a['area_id'])] = str(a['name'])

        raw_turns_by_id: dict[str, dict[str, Any]] = {}
        s2_snap = ctx.upstream_snapshots['02_curate_swarm']
        s1_ref_id = (s2_snap.get('upstream_refs') or {}).get('01_raw_ingest')
        s1_snap = ctx.store.get_snapshot(s1_ref_id) if s1_ref_id else ctx.store.get_latest(ctx.track, '01_raw_ingest')
        if s1_snap is not None:
            raw_turns_file = Path(s1_snap['artifact_dir']) / 'raw_turns.jsonl'
            for raw_row in _read_jsonl(raw_turns_file):
                rtid = str(raw_row.get('turn_id') or '').strip()
                if rtid:
                    raw_turns_by_id[rtid] = raw_row

        mined_single, mined_multi = mine_empirical_stt_confusions(
            records,
            split_map={'turn_splits': turn_splits, 'cluster_splits': cluster_splits},
            catalog_entity_names=catalog_entity_names,
            raw_turns_by_id=raw_turns_by_id,
        )
        # Flatten single + multi-word confusions for voice-harness `real_episodes.py` / `train.py` (train-only).
        flat_stt_confusions: dict[str, list[str]] = {}
        for k, reps in mined_single.items():
            flat_stt_confusions[k] = [' '.join(r) for r in reps]
        for k_tup, reps in mined_multi.items():
            flat_stt_confusions[' '.join(k_tup)] = [' '.join(r) for r in reps]
        _atomic_write_json(stt_confusions_path, flat_stt_confusions)
        ctx.log_fn(
            f'Mined {len(mined_single)} single-word + {len(mined_multi)} multi-word empirical train-only STT confusions'
        )

        py_exe = _resolve_bundle_python(ctx, need_openvino=False)
        cmd = [
            py_exe,
            '-m',
            'training.agentic.real_episodes',
            'build-bundle',
            '--out',
            str(bundle_path),
            '--n-sim-train',
            str(n_sim_train),
            '--n-sim-val',
            str(n_sim_val),
            '--n-sim-test',
            str(n_sim_test),
            '--val-pct',
            str(val_pct),
            '--test-pct',
            str(test_pct),
            '--real-aug-copies',
            str(_REAL_TRAIN_AUG_COPIES),
            '--accepted-real',
            str(accepted_path),
            '--split-map',
            str(split_map_path),
            '--stt-confusions',
            str(stt_confusions_path),
            '--seed',
            str(seed),
            '--context-mode',
            context_mode,
            '--report-out',
            str(report_path),
        ]
        if rejected_path.is_file():
            cmd.extend(['--rejected-real', str(rejected_path)])
        if gaps_path.is_file():
            cmd.extend(['--harness-gaps', str(gaps_path)])
        if aug_path.is_file():
            cmd.extend(['--augmented', str(aug_path)])
        _run_subprocess_checked(
            cmd,
            cwd=ctx.voice_harness_root,
            log_fn=ctx.log_fn,
            cancel_event=ctx.cancel_event,
        )

        # Also build unified 5-class Trigger Gate splits from curated real + LLM-augmented + scrubbed base data.
        trigger_report: dict[str, Any] = {}
        if ctx.params.get('build_trigger', True):
            from nano_voice_agent.training.trigger.synthesize import build_unified_trigger_splits

            base_trig = ctx.repo_root / 'data' / 'pipeline' / 'trigger'
            trigger_report = build_unified_trigger_splits(
                out_dir=ctx.staging_dir / 'trigger',
                accepted_real=records,
                rejected_real=rejected_real,
                harness_gaps=harness_gaps,
                augmented_episodes=augmented_recs,
                split_map={'turn_splits': turn_splits, 'cluster_splits': cluster_splits},
                base_trigger_dir=base_trig if base_trig.is_dir() else None,
                val_pct=val_pct,
                test_pct=test_pct,
                extra_single_confusions=mined_single,
                extra_multi_confusions=mined_multi,
                seed=seed,
            )
            ctx.log_fn(
                f"Unified trigger dataset: train={trigger_report.get('train_rows', 0)}, "
                f"val={trigger_report.get('val_rows', 0)}, test={trigger_report.get('test_rows', 0)}, "
                f"scrubbed_legacy={trigger_report.get('scrubbed_legacy_collisions', 0)}, "
                f"post_collisions={trigger_report.get('post_build_fuzzy_collisions', 0)}"
            )

        report = _read_json(report_path) or {}
        if trigger_report:
            report['trigger_counts'] = trigger_report
            _atomic_write_json(report_path, report)

        leak_check = report.get('leakage_check') or {}
        if report.get('leakage_ok') is not True or leak_check.get('passed') is not True:
            raise RuntimeError(
                f"Stage 3 leakage check failed: {leak_check or report.get('leaked_commands')}"
            )

        totals = report.get('total_counts') or {}
        real_counts = report.get('real_counts') or {}
        sim_counts = report.get('sim_counts') or {}
        aug_counts = report.get('augmented_counts') or {}
        metrics = {
            'leakage_ok': bool(report.get('leakage_ok', False)),
            'context_mode': str(report.get('context_mode') or context_mode),
            'synthetic_pct': synthetic_pct,
            'val_pct': val_pct,
            'test_pct': test_pct,
            'train_episodes': int(totals.get('train_episodes', 0)),
            'val_episodes': int(totals.get('val_episodes', 0)),
            'test_episodes': int(totals.get('test_episodes', 0)),
            'train_stepper': int(totals.get('train_stepper', 0)),
            'train_set_state': int(totals.get('train_set_state', 0)),
            'train_speak_state': int(totals.get('train_speak_state', 0)),
            'val_stepper': int(totals.get('val_stepper', 0)),
            'val_set_state': int(totals.get('val_set_state', 0)),
            'val_speak_state': int(totals.get('val_speak_state', 0)),
            'augmented_train': int(aug_counts.get('train', 0)),
            'augmented_val': int(aug_counts.get('val', 0)),
            'augmented_test': int(aug_counts.get('test', 0)),
            'sim_train_episodes': int(sim_counts.get('train_episodes', n_sim_train)),
            'sim_val_episodes': int(sim_counts.get('val_episodes', n_sim_val)),
            'sim_test_episodes': int(sim_counts.get('test_episodes', n_sim_test)),
            'real_train': int(real_counts.get('train', 0)),
            'real_val': int(real_counts.get('val', 0)),
            'real_test': int(real_counts.get('test', 0)),
            'splits': report.get('splits') or {},
            'by_domain_pattern': report.get('by_domain_pattern') or {},
            'trigger_train_rows': int(trigger_report.get('train_rows', 0)),
            'trigger_val_rows': int(trigger_report.get('val_rows', 0)),
            'trigger_test_rows': int(trigger_report.get('test_rows', 0)),
            'trigger_by_domain_pattern': trigger_report.get('by_domain_pattern') or {},
            'trigger_by_gate': trigger_report.get('by_gate') or {},
            'trigger_scrubbed_legacy_collisions': int(trigger_report.get('scrubbed_legacy_collisions', 0)),
            'trigger_post_build_fuzzy_collisions': int(trigger_report.get('post_build_fuzzy_collisions', 0)),
            'trigger_leakage_ok': bool(trigger_report.get('leakage_ok', True)),
        }
        return StageOutput(
            status='passed',
            metrics=metrics,
            config_hash=self.config_fingerprint(ctx.params),
            code_sha=git_short_sha(ctx.repo_root),
        )

    def validate(self, snapshot_dir: Path, output: StageOutput) -> dict[str, Any]:
        errors: list[str] = []
        bundle_path = snapshot_dir / 'dataset_bundle.pt'
        if not bundle_path.is_file() or bundle_path.stat().st_size == 0:
            errors.append('dataset_bundle.pt missing or empty')

        report = _read_json(snapshot_dir / 'dataset_report.json')
        if report is None:
            errors.append('dataset_report.json missing or invalid')
        else:
            leak_check = report.get('leakage_check') or {}
            if report.get('leakage_ok') is not True or leak_check.get('passed') is False:
                errors.append(f"Dataset cross-split leakage detected: {leak_check or report.get('leaked_commands')}")
            totals = report.get('total_counts') or {}
            if int(totals.get('train_stepper', 0)) <= 0:
                errors.append('train_stepper count must be > 0')
            if int(totals.get('val_stepper', 0)) <= 0:
                errors.append('val_stepper count must be > 0')
            trig_counts = report.get('trigger_counts')
            if isinstance(trig_counts, dict):
                if trig_counts.get('leakage_ok') is False:
                    errors.append(
                        f"Trigger dataset cross-split leakage detected: {trig_counts.get('leakage_check')}"
                    )
                if int(trig_counts.get('post_build_fuzzy_collisions', 0)) > 0:
                    errors.append(
                        f"Trigger dataset has {trig_counts.get('post_build_fuzzy_collisions')} post-build fuzzy collisions"
                    )

        return {'ok': len(errors) == 0, 'errors': errors, 'warnings': []}


# ---------------------------------------------------------------------------
# Stage 4: 04_train_sft
# ---------------------------------------------------------------------------


class TrainSftStage(StageDef):
    """Trains `ParamSelectorStudent`, `ReadoutSelectorStudent`, and `StepPlannerStudent` SFT on Radeon GPU."""

    stage_id = '04_train_sft'
    label = 'Train SFT'
    order = 4
    upstream_ids = ('03_dataset_build',)
    uses_gpu = True
    requires_agent = False
    manual_gate = False

    def param_schema(self) -> list[dict[str, Any]]:
        backbones = ['jhu-clsp/ettin-encoder-17m', 'jhu-clsp/ettin-encoder-32m', 'jhu-clsp/ettin-encoder-68m']
        return [
            {'key': 'train_trigger', 'label': 'Train TriggerGate', 'type': 'bool', 'default': True},
            {'key': 'train_stepper', 'label': 'Train StepPlanner', 'type': 'bool', 'default': True},
            {'key': 'train_set_state', 'label': 'Train ParamSelector', 'type': 'bool', 'default': True},
            {'key': 'train_speak_state', 'label': 'Train ReadoutSelector', 'type': 'bool', 'default': True},
            {'key': 'trigger_epochs', 'label': 'TriggerGate epochs', 'type': 'int', 'default': 8, 'min': 1, 'max': 30},
            {'key': 'set_epochs', 'label': 'ParamSelector epochs', 'type': 'int', 'default': 12, 'min': 1, 'max': 40},
            {'key': 'speak_epochs', 'label': 'ReadoutSelector epochs', 'type': 'int', 'default': 12, 'min': 1, 'max': 40},
            {'key': 'stepper_epochs', 'label': 'StepPlanner epochs', 'type': 'int', 'default': 5, 'min': 1, 'max': 30},
            {'key': 'sim_epoch_frac', 'label': 'Sim fraction / epoch', 'type': 'float', 'default': 1.0, 'min': 0.2, 'max': 1.0, 'step': 0.1},
            {'key': 'warm_start', 'label': 'Warm-start from latest Stage 4', 'type': 'bool', 'default': False},
            {'key': 'batch_size', 'label': 'Batch size', 'type': 'int', 'default': 16, 'min': 4, 'max': 128},
            {'key': 'trigger_base', 'label': 'TriggerGate backbone', 'type': 'select', 'default': 'jhu-clsp/ettin-encoder-32m', 'options': backbones},
            {'key': 'stepper_base', 'label': 'StepPlanner backbone', 'type': 'select', 'default': 'jhu-clsp/ettin-encoder-32m', 'options': backbones},
            {'key': 'set_base', 'label': 'ParamSelector backbone', 'type': 'select', 'default': 'jhu-clsp/ettin-encoder-32m', 'options': backbones},
            {'key': 'speak_base', 'label': 'ReadoutSelector backbone', 'type': 'select', 'default': 'jhu-clsp/ettin-encoder-17m', 'options': backbones},
            {'key': 'seed', 'label': 'Random seed', 'type': 'int', 'default': 42, 'min': 0, 'max': 999999},
            {'key': 'min_sft_acc', 'label': 'Min SFT accuracy gate', 'type': 'float', 'default': 0.0, 'min': 0.0, 'max': 1.0, 'step': 0.01},
        ]

    def code_dependency_files(self) -> tuple[Path, ...]:
        repo = _resolve_repo_root()
        vh = _resolve_voice_harness_root(repo)
        return (
            Path(__file__).resolve(),
            vh / 'training' / 'agentic' / 'train.py',
            vh / 'training' / 'agentic' / 'students.py',
            vh / 'models' / 'agentic' / 'types.py',
            repo / 'ettin' / 'pipeline' / 'trigger' / 'train.py',
            repo / 'ettin' / 'pipeline' / 'trigger' / 'evaluate.py',
            repo / 'ettin' / 'pipeline' / 'trigger' / 'model.py',
            repo / 'scripts' / 'train_trigger.py',
        )

    def code_fingerprint(self) -> str:
        return _stage_code_fingerprint((TrainSftStage.run,), self.code_dependency_files()[1:])

    def config_fingerprint(self, params: dict[str, Any]) -> str:
        cfg: dict[str, Any] = {
            'base': params.get('base'),
            'trigger_base': str(params.get('trigger_base') or 'jhu-clsp/ettin-encoder-32m'),
            'stepper_base': params.get('stepper_base') or 'jhu-clsp/ettin-encoder-32m',
            'set_base': params.get('set_base') or 'jhu-clsp/ettin-encoder-32m',
            'speak_base': params.get('speak_base') or 'jhu-clsp/ettin-encoder-17m',
            'max_tokens': params.get('max_tokens'),
            'context_mode': _AUTO_CONTEXT_MODE,
            'set_epochs': int(params.get('set_epochs', 12)),
            'speak_epochs': int(params.get('speak_epochs', 12)),
            'stepper_epochs': int(params.get('stepper_epochs', 5)),
            'sim_epoch_frac': float(params.get('sim_epoch_frac', 1.0)),
            'batch_size': int(params.get('batch_size', 16)),
            'seed': int(params.get('seed', 42)),
            'min_sft_acc': float(params.get('min_sft_acc', 0.0)),
        }
        if bool(params.get('warm_start', False)):
            cfg['warm_start'] = True
        # Only alter fingerprint for partial-retrain flags when explicitly disabled, preserving existing SFT hashes.
        for mflag in ('train_trigger', 'train_stepper', 'train_set_state', 'train_speak_state'):
            if mflag in params and not bool(params[mflag]):
                cfg[mflag] = False
        if params.get('trigger_epochs') is not None and int(params['trigger_epochs']) != 8:
            cfg['trigger_epochs'] = int(params['trigger_epochs'])
        for opt_k in ('set_lr', 'set_head_lr', 'weight_decay', 'llrd', 'balance_alpha', 'rdrop_alpha'):
            if params.get(opt_k) is not None:
                cfg[opt_k] = params[opt_k]
        return hash_dict(cfg)

    def check_staleness(self, store: StageStore, track: str, params: dict[str, Any]) -> dict[str, Any]:
        base = super().check_staleness(store, track, params)
        s3_snap = store.get_latest(track, '03_dataset_build')
        if s3_snap is None:
            base['delta_count'] = 0
            base['delta_label'] = 'Waiting on Stage 3 (Dataset Build)'
            return base

        s3_m = s3_snap.get('metrics') or {}
        up_total = (
            int(s3_m.get('train_stepper', 0))
            + int(s3_m.get('train_set_state', 0))
            + int(s3_m.get('train_speak_state', 0))
        )
        up_real = int(s3_m.get('real_train', 0))
        current = store.get_latest(track, self.stage_id)
        if current is None:
            base['delta_count'] = up_total
            base['delta_label'] = f'+{up_total:,} SFT examples ready' if up_total > 0 else 'Dataset ready for SFT'
        elif base.get('code_changed'):
            base['delta_count'] = up_total
            base['all_samples_stale'] = True
            base['delta_label'] = f'Code changed — all {up_total:,} SFT examples stale'
        elif base['stale']:
            prev_s3_id = (current.get('upstream_refs') or {}).get('03_dataset_build')
            prev_s3 = store.get_snapshot(prev_s3_id) if prev_s3_id else None
            prev_m = (prev_s3.get('metrics') or {}) if prev_s3 else {}
            prev_total = (
                int(prev_m.get('train_stepper', 0))
                + int(prev_m.get('train_set_state', 0))
                + int(prev_m.get('train_speak_state', 0))
            )
            prev_real = int(prev_m.get('real_train', 0))
            real_diff = max(0, up_real - prev_real)
            ex_diff = max(0, up_total - prev_total)
            if real_diff > 0:
                base['delta_count'] = real_diff
                extra = f' (+{ex_diff:,} examples)' if ex_diff > 0 else ''
                base['delta_label'] = f'+{real_diff} new real samples{extra}'
            elif ex_diff > 0:
                base['delta_count'] = ex_diff
                base['delta_label'] = f'+{ex_diff:,} new SFT examples'
            else:
                base['delta_count'] = 0
                cfg_reasons = [r for r in base.get('reasons') or () if 'config changed' in str(r)]
                if prev_s3_id == s3_snap['id'] and cfg_reasons:
                    base['delta_label'] = cfg_reasons[0]
                else:
                    base['delta_label'] = f"New dataset {s3_snap['id'][:5]} ready"
        else:
            base['delta_count'] = 0
            base['delta_label'] = 'Up to date'
        return base

    def run(self, ctx: StageContext) -> StageOutput:
        stage3_dir = Path(ctx.upstream_snapshots['03_dataset_build']['artifact_dir'])
        bundle_path = stage3_dir / 'dataset_bundle.pt'
        runs_dir = (
            Path(ctx.training_service.runs_dir)
            if (ctx.training_service is not None and getattr(ctx.training_service, 'runs_dir', None))
            else (ctx.repo_root / 'data' / 'runs')
        )
        metrics_dir = runs_dir / f'{ctx.run_id}_04_train_sft'
        note = str(ctx.params.get('note') or '')

        args: list[str] = [
            '--phase', 'sft',
            '--dataset-bundle', str(bundle_path),
            '--checkpoint-dir', str(ctx.staging_dir),
            '--metrics-dir', str(metrics_dir),
            '--context-mode', _resolve_s3_context_mode(stage3_dir),
            '--set-epochs', str(int(ctx.params.get('set_epochs', 12))),
            '--speak-epochs', str(int(ctx.params.get('speak_epochs', 12))),
            '--stepper-epochs', str(int(ctx.params.get('stepper_epochs', 5))),
            '--sim-epoch-frac', str(float(ctx.params.get('sim_epoch_frac', 1.0))),
            '--batch-size', str(int(ctx.params.get('batch_size', 16))),
            '--seed', str(int(ctx.params.get('seed', 42))),
        ]
        if bool(ctx.params.get('warm_start', False)):
            prev_s4 = ctx.store.get_latest(ctx.track, self.stage_id)
            if prev_s4 is not None and Path(prev_s4['artifact_dir']).is_dir():
                args.extend(['--warm-start-dir', str(prev_s4['artifact_dir'])])
        # Support partial specialist retrains while preserving untouched checkpoints from previous Stage 4.
        selected_models = [
            name
            for name, flag in (
                ('stepper', 'train_stepper'),
                ('set_state', 'train_set_state'),
                ('speak_state', 'train_speak_state'),
            )
            if bool(ctx.params.get(flag, True))
        ]
        if not selected_models:
            raise ValueError('At least one of train_stepper, train_set_state, train_speak_state must be True')
        if len(selected_models) < 3:
            init_ckpt_dir = str(ctx.params.get('init_checkpoint_dir') or '').strip()
            if not init_ckpt_dir:
                prev_s4 = ctx.store.get_latest(ctx.track, self.stage_id)
                if prev_s4 is not None:
                    init_ckpt_dir = str(prev_s4['artifact_dir'])
            if not init_ckpt_dir:
                raise ValueError(
                    f'Partial SFT ({selected_models}) requires an existing Stage 4 snapshot or params["init_checkpoint_dir"]'
                )
            args.extend(['--models', *selected_models, '--init-checkpoint-dir', init_ckpt_dir])
        if note:
            args.extend(['--note', note])

        for pkey, flag in (
            ('base', '--base'),
            ('stepper_base', '--stepper-base'),
            ('set_base', '--set-base'),
            ('speak_base', '--speak-base'),
            ('max_tokens', '--max-tokens'),
            ('set_lr', '--set-lr'),
            ('set_head_lr', '--set-head-lr'),
            ('weight_decay', '--weight-decay'),
            ('llrd', '--llrd'),
            ('balance_alpha', '--balance-alpha'),
            ('rdrop_alpha', '--rdrop-alpha'),
            ('set_rdrop_start_epoch', '--set-rdrop-start-epoch'),
            ('set_patience', '--set-patience'),
            ('init_set_state', '--init-set-state'),
            ('init_speak_state', '--init-speak-state'),
            ('init_stepper', '--init-stepper'),
            ('warm_start_dir', '--warm-start-dir'),
        ):
            if ctx.params.get(pkey) is not None:
                args.extend([flag, str(ctx.params[pkey])])

        script = ctx.voice_harness_root / 'training' / 'agentic' / 'train.py'
        _run_gpu_script(ctx, script_path=script, args=args, label=f'agentic-sft-{ctx.run_id[-8:]}')

        # Unified 4-model training: also train Trigger Gate on Stage 3's unified trigger splits when enabled.
        trigger_summary: dict[str, Any] = {}
        trig_metrics_dir: Path | None = None
        trig_data_dir = stage3_dir / 'trigger'
        want_trigger = bool(ctx.params.get('train_trigger', True))
        trig_script = ctx.repo_root / 'scripts' / 'train_trigger.py'
        if want_trigger and (trig_data_dir / 'train.jsonl').is_file() and trig_script.is_file():
            trig_ckpt = ctx.staging_dir / 'pipeline_trigger.pt'
            trig_metrics_out = ctx.staging_dir / 'trigger_metrics.json'
            trig_metrics_dir = runs_dir / f'{ctx.run_id}_04_train_trigger'
            trig_args = [
                '--data-dir', str(trig_data_dir),
                '--checkpoint', str(trig_ckpt),
                '--metrics-out', str(trig_metrics_out),
                '--metrics-dir', str(trig_metrics_dir),
                '--run-name', f'trigger_{ctx.run_id[-8:]}',
                '--base', str(ctx.params.get('trigger_base') or 'jhu-clsp/ettin-encoder-32m'),
                '--epochs', str(int(ctx.params.get('trigger_epochs', 8))),
                '--batch-size', str(int(ctx.params.get('trigger_batch_size', 128))),
                '--boundary-neg-weight', str(float(ctx.params.get('boundary_neg_weight', 1.8))),
                '--skip-test',
                '--no-export',
                '--no-wandb',
            ]
            if note:
                trig_args.extend(['--note', note])
            _run_gpu_script(
                ctx,
                script_path=trig_script,
                args=trig_args,
                label=f'trigger-sft-{ctx.run_id[-8:]}',
                cwd=ctx.repo_root,
            )
            trigger_summary = _read_json(trig_metrics_out) or {}
        elif not want_trigger:
            prev_s4 = ctx.store.get_latest(ctx.track, self.stage_id)
            if prev_s4 is not None:
                prev_trig = Path(prev_s4['artifact_dir']) / 'pipeline_trigger.pt'
                if prev_trig.is_file():
                    shutil.copy2(prev_trig, ctx.staging_dir / 'pipeline_trigger.pt')
                prev_tm = Path(prev_s4['artifact_dir']) / 'trigger_metrics.json'
                if prev_tm.is_file():
                    shutil.copy2(prev_tm, ctx.staging_dir / 'trigger_metrics.json')
                    trigger_summary = _read_json(prev_tm) or {}

        summary = _read_json(ctx.staging_dir / 'agentic_train_summary.json') or {}
        cl = summary.get('closed_loop_eval') or {}
        trig_val = trigger_summary.get('val') if isinstance(trigger_summary.get('val'), dict) else {}
        min_sft_acc = float(ctx.params.get('min_sft_acc', 0.0))
        _atomic_write_json(ctx.staging_dir / 'gate_config.json', {'min_sft_acc': min_sft_acc})

        metrics: dict[str, Any] = {
            'set_state_val_exact': summary.get('set_state_val_exact'),
            'speak_state_val_exact': summary.get('speak_state_val_exact'),
            'stepper_sft_val_acc': summary.get('stepper_sft_val_acc'),
            'trigger_gate_accuracy': trig_val.get('val/gate_accuracy'),
            'trigger_val_perplexity': trig_val.get('val/perplexity'),
            'trigger_action_f1': trig_val.get('val/action_f1'),
            'trigger_boundary_fpr': trig_val.get('val/boundary_fpr'),
            'trigger_val_by_domain_pattern': trig_val.get('val/by_domain_pattern') or {},
            'trigger_val_by_domain': trig_val.get('val/by_domain') or {},
            'trigger_val_by_pattern': trig_val.get('val/by_pattern') or {},
            'trigger_val_by_gate': trig_val.get('val/by_gate') or {},
            'success_rate': cl.get('success_rate'),
            'world_match': cl.get('world_match'),
            'speech_match': cl.get('speech_match'),
            'zero_unintended': cl.get('zero_unintended'),
            'avg_reward': cl.get('avg_reward'),
            'sample_counts': summary.get('sample_counts') or {},
            'phase_durations_sec': summary.get('phase_durations_sec') or {},
            'per_model': summary.get('per_model') or {},
            'metrics_dir': str(metrics_dir),
            **({'trigger_metrics_dir': str(trig_metrics_dir)} if trig_metrics_dir is not None else {}),
        }
        return StageOutput(
            status='passed',
            metrics=metrics,
            note=note,
            config_hash=self.config_fingerprint(ctx.params),
            code_sha=git_short_sha(ctx.repo_root),
        )

    def validate(self, snapshot_dir: Path, output: StageOutput) -> dict[str, Any]:
        errors: list[str] = []
        for ckpt in ('agentic_set_state.pt', 'agentic_speak_state.pt', 'agentic_stepper.pt'):
            if not (snapshot_dir / ckpt).is_file():
                errors.append(f'Missing checkpoint {ckpt}')

        summary = _read_json(snapshot_dir / 'agentic_train_summary.json')
        gate_cfg = _read_json(snapshot_dir / 'gate_config.json') or {}
        floor = float(gate_cfg.get('min_sft_acc', 0.0))

        if summary is None:
            errors.append('agentic_train_summary.json missing or invalid')
        else:
            for key in ('set_state_val_exact', 'speak_state_val_exact', 'stepper_sft_val_acc'):
                val = summary.get(key)
                if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
                    errors.append(f'{key} is missing or non-finite: {val!r}')
                elif float(val) < floor:
                    errors.append(f'{key}={float(val):.4f} below min_sft_acc={floor:.4f}')

        return {'ok': len(errors) == 0, 'errors': errors, 'warnings': []}


# ---------------------------------------------------------------------------
# Stage 5: 05_post_train
# ---------------------------------------------------------------------------


def _resolve_post_train_params(params: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize Stage 5 UI percentage/target-update settings (with legacy parameter fallback)."""
    dagger_episodes = max(0, int(params.get('dagger_episodes', 300)))
    dagger_epochs = max(1, int(params.get('dagger_epochs', 2)))
    rl_algo = str(params.get('rl_algo', 'cispo')).strip().lower()
    rl_groups_per_update = max(1, int(params.get('rl_groups_per_update', 16)))

    # Resolve target RL updates and automatic 4x episode scan cap, preserving legacy `rl_episodes`-only calls.
    if 'rl_target_updates' in params or 'rl_episodes' not in params:
        rl_target_updates: int | None = max(0, int(params.get('rl_target_updates', 8)))
        rl_episodes = (
            max(0, int(params['rl_episodes']))
            if 'rl_episodes' in params
            else (rl_target_updates * rl_groups_per_update * 4)
        )
    else:
        rl_target_updates = None
        rl_episodes = max(0, int(params['rl_episodes']))

    rl_group_size = max(2, int(params.get('rl_group_size', 8)))
    rl_real_pct = max(0.0, min(100.0, float(params.get('rl_real_pct', 25.0))))

    # Map percentage UI controls directly to trainer fractions, falling back to legacy raw floats when passed.
    if 'rl_kl_pct' in params or 'rl_kl_coef' not in params:
        rl_kl_pct = max(0.0, float(params.get('rl_kl_pct', 25.0)))
        rl_kl_coef = round(rl_kl_pct / 100.0, 4)
    else:
        rl_kl_coef = max(0.0, float(params['rl_kl_coef']))
        rl_kl_pct = round(rl_kl_coef * 100.0, 2)

    if 'rl_explore_pct' in params or 'rl_temp' not in params:
        rl_explore_pct = max(0.0, float(params.get('rl_explore_pct', 20.0)))
        rl_temp = round(1.0 + rl_explore_pct / 100.0, 4)
    else:
        rl_temp = float(params['rl_temp'])
        rl_explore_pct = round(max(0.0, (rl_temp - 1.0) * 100.0), 2)

    if 'max_regression_pct' in params or 'max_regression' not in params:
        max_regression_pct = max(0.0, float(params.get('max_regression_pct', 2.0)))
        max_regression = round(max_regression_pct / 100.0, 4)
    else:
        max_regression = max(0.0, float(params['max_regression']))
        max_regression_pct = round(max_regression * 100.0, 2)

    rl_enabled = rl_algo != 'none' and rl_episodes > 0 and (rl_target_updates is None or rl_target_updates > 0)
    return {
        'dagger_episodes': dagger_episodes,
        'dagger_epochs': dagger_epochs,
        'rl_algo': rl_algo,
        'rl_target_updates': rl_target_updates,
        'rl_episodes': rl_episodes,
        'rl_group_size': rl_group_size,
        'rl_groups_per_update': rl_groups_per_update,
        'rl_real_pct': rl_real_pct,
        'rl_kl_pct': rl_kl_pct,
        'rl_kl_coef': rl_kl_coef,
        'rl_explore_pct': rl_explore_pct,
        'rl_temp': rl_temp,
        'max_regression_pct': max_regression_pct,
        'max_regression': max_regression,
        'batch_size': int(params.get('batch_size', 16)),
        'seed': int(params.get('seed', 42)),
        'rl_enabled': rl_enabled,
        'is_noop': dagger_episodes <= 0 and not rl_enabled,
    }


class PostTrainStage(StageDef):
    """Runs closed-loop Online DAgger + RL post-training over Stage 4 SFT checkpoints."""

    stage_id = '05_post_train'
    label = 'Post-Train (DAgger + RL)'
    order = 5
    upstream_ids = ('04_train_sft', '03_dataset_build')
    uses_gpu = True
    requires_agent = False
    manual_gate = False

    def param_schema(self) -> list[dict[str, Any]]:
        return [
            {
                'key': 'dagger_episodes',
                'label': 'DAgger sim episodes',
                'type': 'int',
                'default': 300,
                'min': 0,
                'max': 2000,
                'step': 50,
                'tooltip': (
                    'Simulated episodes rolled out alongside all real train episodes to harvest oracle fixes for '
                    'both StepPlanner and ParamSelector. Set 0 to disable DAgger; 200–500 is usually plenty since real '
                    'train failures are always checked.'
                ),
            },
            {
                'key': 'dagger_epochs',
                'label': 'DAgger fine-tune epochs',
                'type': 'int',
                'default': 2,
                'min': 1,
                'max': 5,
                'tooltip': (
                    'Fine-tuning passes over replayed SFT data plus newly harvested DAgger fixes. Keep at 1–3; '
                    'higher values risk overfitting when only a handful of fixes are harvested.'
                ),
            },
            {
                'key': 'rl_algo',
                'label': 'RL method',
                'type': 'select',
                'default': 'cispo',
                'options': ['cispo', 'awr', 'dapo', 'none'],
                'tooltip': (
                    'Policy optimization algorithm for StepPlanner. cispo: best all-around (on-policy + step-level '
                    'credit + non-starving weights); awr: safest positive-only polish of winning rollouts; '
                    'dapo: clipped PPO-style; none: run DAgger only.'
                ),
            },
            {
                'key': 'rl_target_updates',
                'label': 'Target RL updates',
                'type': 'int',
                'default': 8,
                'min': 0,
                'max': 50,
                'step': 1,
                'tooltip': (
                    'Number of RL gradient updates to perform (16 non-unanimous episode groups per update, with '
                    'an automatic 4x episode scan cap and validation every 4 updates). Use 4–8 for routine polish, '
                    '12–16 for deeper tuning, or 0 to skip RL.'
                ),
            },
            {
                'key': 'rl_group_size',
                'label': 'Rollouts per episode',
                'type': 'int',
                'default': 8,
                'min': 2,
                'max': 12,
                'tooltip': (
                    'Stochastic trajectories sampled per episode to compare rewards and assign step credit. Use '
                    '6–8 for on-policy RL so borderline episodes generate learning variance without raising '
                    'temperature; higher values cost proportionally more rollout time.'
                ),
            },
            {
                'key': 'rl_real_pct',
                'label': 'RL real-episode mix (%)',
                'type': 'float',
                'default': 25,
                'min': 0,
                'max': 100,
                'step': 5,
                'tooltip': (
                    'Percentage of RL rollout episodes drawn from your real curated train split vs. fresh '
                    'simulated scenarios (shuffled evenly across updates). Use 20–40% to optimize on real '
                    'phrasing while keeping simulated breadth, or 0% for sim-only.'
                ),
            },
            {
                'key': 'rl_kl_pct',
                'label': 'SFT anchor strength (%)',
                'type': 'float',
                'default': 25,
                'min': 0,
                'max': 100,
                'step': 5,
                'tooltip': (
                    'Weight of the reverse-KL penalty anchoring RL to the Stage 4 SFT model (maps directly to '
                    'kl_coef = pct / 100). Lower (5–10%) lets the policy move faster; 15% is balanced; 25–50% '
                    'tightly prevents drift.'
                ),
            },
            {
                'key': 'rl_explore_pct',
                'label': 'RL exploration boost (%)',
                'type': 'float',
                'default': 20,
                'min': 0,
                'max': 30,
                'step': 5,
                'tooltip': (
                    'Raises rollout sampling temperature above 1.0 (T = 1 + boost/100) to generate non-trivial '
                    'rollout variance on a sharp SFT policy. Default 20% (T=1.20) for CISPO; use 0% for strictly '
                    'on-policy rollouts or 15–25% for AWR.'
                ),
            },
            {
                'key': 'max_regression_pct',
                'label': 'Max world regression (%)',
                'type': 'float',
                'default': 2,
                'min': 0,
                'max': 20,
                'step': 0.5,
                'tooltip': (
                    'Maximum drop in closed-loop world match (percentage points) allowed relative to Stage 4 SFT '
                    'before failing Stage 5 validation. Use 1–2% normally, or 0% to reject any regression.'
                ),
            },
        ]

    def code_dependency_files(self) -> tuple[Path, ...]:
        vh = _resolve_voice_harness_root()
        return (
            Path(__file__).resolve(),
            vh / 'training' / 'agentic' / 'rl.py',
            vh / 'training' / 'agentic' / 'train.py',
            vh / 'sim' / 'env.py',
            vh / 'sim' / 'ha_sim.py',
        )

    def code_fingerprint(self) -> str:
        return _stage_code_fingerprint((PostTrainStage.run,), self.code_dependency_files()[1:])

    def config_fingerprint(self, params: dict[str, Any]) -> str:
        cfg = _resolve_post_train_params(params)
        return hash_dict({
            'context_mode': _AUTO_CONTEXT_MODE,
            'dagger_episodes': cfg['dagger_episodes'],
            'dagger_epochs': cfg['dagger_epochs'],
            'rl_algo': cfg['rl_algo'],
            'rl_target_updates': cfg['rl_target_updates'],
            'rl_episodes': cfg['rl_episodes'],
            'rl_group_size': cfg['rl_group_size'],
            'rl_groups_per_update': cfg['rl_groups_per_update'],
            'rl_real_pct': cfg['rl_real_pct'],
            'rl_kl_coef': cfg['rl_kl_coef'],
            'rl_temp': cfg['rl_temp'],
            'batch_size': cfg['batch_size'],
            'seed': cfg['seed'],
            'max_regression': cfg['max_regression'],
        })

    def check_staleness(self, store: StageStore, track: str, params: dict[str, Any]) -> dict[str, Any]:
        base = super().check_staleness(store, track, params)
        s4_snap = store.get_latest(track, '04_train_sft')
        s3_snap = store.get_latest(track, '03_dataset_build')
        if s4_snap is None or s3_snap is None:
            base['delta_count'] = 0
            base['delta_label'] = 'Waiting on Stage 4 (Train SFT)'
            return base

        current = store.get_latest(track, self.stage_id)
        cfg = _resolve_post_train_params(params)
        budget_parts: list[str] = []
        if cfg['dagger_episodes'] > 0:
            budget_parts.append(f"{cfg['dagger_episodes']} DAgger")
        if cfg['rl_enabled']:
            if cfg['rl_target_updates'] is not None:
                budget_parts.append(f"{cfg['rl_target_updates']} RL upd")
            else:
                budget_parts.append(f"{cfg['rl_episodes']} RL eps")
        budget_desc = ' + '.join(budget_parts) if budget_parts else 'pass-through'
        rollout_budget = cfg['dagger_episodes'] + (cfg['rl_episodes'] if cfg['rl_enabled'] else 0)
        if current is None:
            base['delta_count'] = rollout_budget
            base['delta_label'] = f"SFT {s4_snap['id'][:5]} ready ({budget_desc})"
        elif base.get('code_changed'):
            base['delta_count'] = rollout_budget
            base['all_samples_stale'] = True
            base['delta_label'] = f'Code changed — re-run post-train ({budget_desc})'
        elif base['stale']:
            prev_s3_id = (current.get('upstream_refs') or {}).get('03_dataset_build')
            prev_s3 = store.get_snapshot(prev_s3_id) if prev_s3_id else None
            up_real = int((s3_snap.get('metrics') or {}).get('real_train', 0))
            prev_real = int((prev_s3.get('metrics') or {}).get('real_train', 0)) if prev_s3 else 0
            real_diff = max(0, up_real - prev_real)
            base['delta_count'] = real_diff
            if real_diff > 0:
                base['delta_label'] = f"+{real_diff} new real samples · SFT {s4_snap['id'][:5]}"
            else:
                base['delta_label'] = f"New SFT {s4_snap['id'][:5]} ready"
        else:
            base['delta_count'] = 0
            base['delta_label'] = 'Up to date'
        return base

    def run(self, ctx: StageContext) -> StageOutput:
        stage4_snap = ctx.upstream_snapshots['04_train_sft']
        stage4_dir = Path(stage4_snap['artifact_dir'])
        stage3_dir = Path(ctx.upstream_snapshots['03_dataset_build']['artifact_dir'])
        bundle_path = stage3_dir / 'dataset_bundle.pt'

        s4_summary = _read_json(stage4_dir / 'agentic_train_summary.json') or {}
        s4_cl = s4_summary.get('closed_loop_eval') or {}
        sft_world_match = stage4_snap.get('metrics', {}).get('world_match')
        if sft_world_match is None:
            sft_world_match = s4_cl.get('world_match')
        cfg = _resolve_post_train_params(ctx.params)
        max_regression = cfg['max_regression']

        if cfg['is_noop']:
            # Pass-through when both DAgger and RL budgets are zero: carry Stage 4 checkpoints into Stage 5 cleanly.
            for ckpt in ('agentic_set_state.pt', 'agentic_speak_state.pt', 'agentic_stepper.pt'):
                shutil.copy2(stage4_dir / ckpt, ctx.staging_dir / ckpt)
            for opt_file in ('pipeline_trigger.pt', 'trigger_metrics.json'):
                if (stage4_dir / opt_file).is_file():
                    shutil.copy2(stage4_dir / opt_file, ctx.staging_dir / opt_file)
            summary = {
                **s4_summary,
                'phase': 'post_train',
                'skipped': True,
                'pre_closed_loop_eval': s4_cl,
                'closed_loop_eval': s4_cl,
                'rl_algo': 'none',
                'rl_summary': None,
            }
            _atomic_write_json(ctx.staging_dir / 'agentic_train_summary.json', summary)
            _atomic_write_json(
                ctx.staging_dir / 'gate_config.json',
                {'sft_world_match': sft_world_match, 'max_regression': max_regression},
            )
            ctx.log_fn('Stage 5 no-op (DAgger=0 and RL disabled); copied Stage 4 checkpoints.')
            return StageOutput(
                status='passed',
                metrics={
                    'skipped': True,
                    'world_match': s4_cl.get('world_match'),
                    'success_rate': s4_cl.get('success_rate'),
                    'speech_match': s4_cl.get('speech_match'),
                    'zero_unintended': s4_cl.get('zero_unintended'),
                    'avg_reward': s4_cl.get('avg_reward'),
                },
                config_hash=self.config_fingerprint(ctx.params),
                code_sha=git_short_sha(ctx.repo_root),
            )

        runs_dir = (
            Path(ctx.training_service.runs_dir)
            if (ctx.training_service is not None and getattr(ctx.training_service, 'runs_dir', None))
            else (ctx.repo_root / 'data' / 'runs')
        )
        metrics_dir = runs_dir / f'{ctx.run_id}_05_post_train'

        args: list[str] = [
            '--phase', 'post_train',
            '--context-mode', _resolve_s3_context_mode(stage3_dir),
            '--dataset-bundle', str(bundle_path),
            '--init-checkpoint-dir', str(stage4_dir),
            '--checkpoint-dir', str(ctx.staging_dir),
            '--metrics-dir', str(metrics_dir),
            '--dagger-episodes', str(cfg['dagger_episodes']),
            '--dagger-epochs', str(cfg['dagger_epochs']),
            '--rl-algo', cfg['rl_algo'],
            '--rl-episodes', str(cfg['rl_episodes']),
            '--rl-group-size', str(cfg['rl_group_size']),
            '--rl-groups-per-update', str(cfg['rl_groups_per_update']),
            '--rl-real-pct', str(cfg['rl_real_pct']),
            '--rl-kl-coef', str(cfg['rl_kl_coef']),
            '--rl-temp', str(cfg['rl_temp']),
            '--batch-size', str(cfg['batch_size']),
            '--seed', str(cfg['seed']),
        ]
        if cfg['rl_target_updates'] is not None:
            args.extend(['--rl-target-updates', str(cfg['rl_target_updates'])])
        script = ctx.voice_harness_root / 'training' / 'agentic' / 'train.py'
        _run_gpu_script(ctx, script_path=script, args=args, label=f'agentic-post-{ctx.run_id[-8:]}')
        # Carry unified Trigger checkpoint forward untouched alongside DAgger/RL-updated specialist checkpoints.
        for opt_file in ('pipeline_trigger.pt', 'trigger_metrics.json'):
            if (stage4_dir / opt_file).is_file():
                shutil.copy2(stage4_dir / opt_file, ctx.staging_dir / opt_file)

        summary = _read_json(ctx.staging_dir / 'agentic_train_summary.json') or {}
        cl = summary.get('closed_loop_eval') or {}
        pre_cl = summary.get('pre_closed_loop_eval') or {}
        baseline_wm = sft_world_match if sft_world_match is not None else pre_cl.get('world_match')
        _atomic_write_json(
            ctx.staging_dir / 'gate_config.json',
            {'sft_world_match': baseline_wm, 'max_regression': max_regression},
        )

        metrics = {
            'skipped': False,
            'rl_algo': summary.get('rl_algo', 'none'),
            'pre_world_match': pre_cl.get('world_match'),
            'world_match': cl.get('world_match'),
            'success_rate': cl.get('success_rate'),
            'speech_match': cl.get('speech_match'),
            'zero_unintended': cl.get('zero_unintended'),
            'avg_reward': cl.get('avg_reward'),
            'sample_counts': summary.get('sample_counts') or {},
            'phase_durations_sec': summary.get('phase_durations_sec') or {},
            'metrics_dir': str(metrics_dir),
        }
        return StageOutput(
            status='passed',
            metrics=metrics,
            config_hash=self.config_fingerprint(ctx.params),
            code_sha=git_short_sha(ctx.repo_root),
        )

    def validate(self, snapshot_dir: Path, output: StageOutput) -> dict[str, Any]:
        errors: list[str] = []
        for ckpt in ('agentic_stepper.pt', 'agentic_set_state.pt', 'agentic_speak_state.pt'):
            if not (snapshot_dir / ckpt).is_file():
                errors.append(f'Missing checkpoint {ckpt}')

        summary = _read_json(snapshot_dir / 'agentic_train_summary.json')
        gate_cfg = _read_json(snapshot_dir / 'gate_config.json') or {}
        if summary is None:
            errors.append('agentic_train_summary.json missing or invalid')
        else:
            cl = summary.get('closed_loop_eval') or {}
            post_wm = cl.get('world_match')
            base_wm = gate_cfg.get('sft_world_match')
            tol = float(gate_cfg.get('max_regression', 0.02))
            if isinstance(base_wm, (int, float)) and isinstance(post_wm, (int, float)):
                if float(post_wm) + tol < float(base_wm):
                    errors.append(
                        f'Post-train world_match={float(post_wm):.4f} regressed beyond tolerance {tol:.4f} '
                        f'vs Stage 4 SFT world_match={float(base_wm):.4f}'
                    )
        return {'ok': len(errors) == 0, 'errors': errors, 'warnings': []}


# ---------------------------------------------------------------------------
# Stage 6: 06_export_eval
# ---------------------------------------------------------------------------


class ExportEvalStage(StageDef):
    """Exports all 3 specialists to OpenVINO-verified ONNX on CPU and computes diff vs deployed."""

    stage_id = '06_export_eval'
    label = 'Export & Eval (OpenVINO)'
    order = 6
    upstream_ids = ('05_post_train', '03_dataset_build')
    uses_gpu = False
    requires_agent = False
    manual_gate = False

    def param_schema(self) -> list[dict[str, Any]]:
        return [
            {'key': 'test_episodes', 'label': 'Test eval episode cap (0 = full test split)', 'type': 'int', 'default': 0, 'min': 0, 'max': 5000, 'step': 10},
            {'key': 'e2e_episodes', 'label': 'Fallback sim episodes (when no bundle)', 'type': 'int', 'default': 120, 'min': 0, 'max': 500, 'step': 10},
            {'key': 'benchmark_runs', 'label': 'Latency benchmark runs', 'type': 'int', 'default': 20, 'min': 0, 'max': 200, 'step': 5},
            {'key': 'min_success_rate', 'label': 'Min test success gate', 'type': 'float', 'default': 0.0, 'min': 0.0, 'max': 1.0, 'step': 0.01},
        ]

    def code_dependency_files(self) -> tuple[Path, ...]:
        repo = _resolve_repo_root()
        vh = _resolve_voice_harness_root(repo)
        return (
            Path(__file__).resolve(),
            vh / 'training' / 'agentic' / 'export.py',
            vh / 'models' / 'agentic' / 'stepper.py',
            vh / 'models' / 'agentic' / 'set_state.py',
            vh / 'models' / 'agentic' / 'speak_state.py',
            repo / 'ettin' / 'pipeline' / 'trigger' / 'export.py',
            repo / 'ettin' / 'pipeline' / 'trigger' / 'evaluate.py',
            repo / 'scripts' / 'train_trigger.py',
        )

    def code_fingerprint(self) -> str:
        return _stage_code_fingerprint((ExportEvalStage.run,), self.code_dependency_files()[1:])

    def config_fingerprint(self, params: dict[str, Any]) -> str:
        return hash_dict({
            'benchmark_runs': int(params.get('benchmark_runs', 20)),
            'test_episodes': int(params.get('test_episodes', 0)),
            'e2e_episodes': int(params.get('e2e_episodes', 120)),
            'min_success_rate': float(params.get('min_success_rate', 0.0)),
        })

    def check_staleness(self, store: StageStore, track: str, params: dict[str, Any]) -> dict[str, Any]:
        base = super().check_staleness(store, track, params)
        s5_snap = store.get_latest(track, '05_post_train')
        s3_snap = store.get_latest(track, '03_dataset_build')
        if s5_snap is None or s3_snap is None:
            base['delta_count'] = 0
            base['delta_label'] = 'Waiting on Stage 5 (Post-Train)'
            return base

        current = store.get_latest(track, self.stage_id)
        s3_m = s3_snap.get('metrics') or {}
        up_test = int(s3_m.get('test_episodes', s3_m.get('golden_real_episodes', 0)) or 0)
        fallback_eps = int(params.get('e2e_episodes', 120))
        test_cap = int(params.get('test_episodes', 0))
        eff_test = min(up_test, test_cap) if (up_test > 0 and test_cap > 0) else (up_test or fallback_eps)
        if current is None:
            base['delta_count'] = eff_test
            test_txt = f'{up_test} test eps' if up_test > 0 else f'{eff_test} eval eps'
            base['delta_label'] = f"Checkpoint {s5_snap['id'][:5]} ready ({test_txt})"
        elif base.get('code_changed'):
            base['delta_count'] = eff_test
            base['all_samples_stale'] = True
            base['delta_label'] = f'Code changed — re-export & test eval ({eff_test} eps)'
        elif base['stale']:
            prev_s3_id = (current.get('upstream_refs') or {}).get('03_dataset_build')
            prev_s3 = store.get_snapshot(prev_s3_id) if prev_s3_id else None
            prev_m = (prev_s3.get('metrics') or {}) if prev_s3 else {}
            prev_test = int(prev_m.get('test_episodes', prev_m.get('golden_real_episodes', 0)) or 0)
            t_diff = max(0, up_test - prev_test)
            base['delta_count'] = t_diff
            if t_diff > 0:
                base['delta_label'] = f"+{t_diff} new test eval samples · {s5_snap['id'][:5]}"
            else:
                base['delta_label'] = f"New checkpoint {s5_snap['id'][:5]} ready"
        else:
            base['delta_count'] = 0
            base['delta_label'] = 'Up to date'
        return base

    def run(self, ctx: StageContext) -> StageOutput:
        stage5_snap = ctx.upstream_snapshots['05_post_train']
        stage3_snap = ctx.upstream_snapshots['03_dataset_build']
        stage5_dir = Path(stage5_snap['artifact_dir'])
        stage3_dir = Path(stage3_snap['artifact_dir'])
        bundle_path = stage3_dir / 'dataset_bundle.pt'
        exported_root = ctx.staging_dir / 'exported'
        report_path = ctx.staging_dir / 'export_report.json'

        runs_dir = (
            Path(ctx.training_service.runs_dir)
            if (ctx.training_service is not None and getattr(ctx.training_service, 'runs_dir', None))
            else (ctx.repo_root / 'data' / 'runs')
        )
        metrics_dir = runs_dir / f'{ctx.run_id}_06_export_eval'
        note = str(ctx.params.get('note') or stage5_snap.get('note') or '')
        lineage = {
            'track': ctx.track,
            'run_id': ctx.run_id,
            'post_train_snapshot_id': stage5_snap['id'],
            'dataset_snapshot_id': stage3_snap['id'],
            'git_sha': git_short_sha(ctx.repo_root),
        }

        py_exe = _resolve_bundle_python(ctx, need_openvino=True)
        script = ctx.voice_harness_root / 'training' / 'agentic' / 'export.py'
        cmd = [
            py_exe,
            str(script),
            '--checkpoint-dir', str(stage5_dir),
            '--out-root', str(exported_root),
            '--report-out', str(report_path),
            '--eval-bundle', str(bundle_path),
            '--metrics-dir', str(metrics_dir),
            '--benchmark-runs', str(int(ctx.params.get('benchmark_runs', 20))),
            '--test-episodes', str(int(ctx.params.get('test_episodes', 0))),
            '--e2e-episodes', str(int(ctx.params.get('e2e_episodes', 120))),
            '--lineage-json', json.dumps(lineage, separators=(',', ':')),
        ]
        if note:
            cmd.extend(['--note', note])
        _run_subprocess_checked(
            cmd,
            cwd=ctx.voice_harness_root,
            log_fn=ctx.log_fn,
            cancel_event=ctx.cancel_event,
        )

        report = _read_json(report_path) or {}

        # Unified 4-model export: also export Trigger Gate when Stage 5 carries `pipeline_trigger.pt`.
        trig_ckpt = stage5_dir / 'pipeline_trigger.pt'
        trig_script = ctx.repo_root / 'scripts' / 'train_trigger.py'
        trigger_eval: dict[str, Any] = {}
        if trig_ckpt.is_file() and trig_script.is_file():
            trig_export_dir = exported_root / 'trigger'
            trig_metrics_out = ctx.staging_dir / 'trigger_metrics.json'
            if (stage5_dir / 'trigger_metrics.json').is_file():
                shutil.copy2(stage5_dir / 'trigger_metrics.json', trig_metrics_out)
            trig_cmd = [
                py_exe,
                str(trig_script),
                '--export-only',
                '--checkpoint', str(trig_ckpt),
                '--export-dir', str(trig_export_dir),
                '--metrics-out', str(trig_metrics_out),
                '--benchmark-runs', str(int(ctx.params.get('benchmark_runs', 20))),
                '--lineage-json', json.dumps(lineage, separators=(',', ':')),
            ]
            trig_data_dir = stage3_dir / 'trigger'
            if trig_data_dir.is_dir():
                trig_cmd.extend(['--eval-data-dir', str(trig_data_dir)])
            if note:
                trig_cmd.extend(['--note', note])
            _run_subprocess_checked(
                trig_cmd,
                cwd=ctx.repo_root,
                log_fn=ctx.log_fn,
                cancel_event=ctx.cancel_event,
            )
            trigger_eval = _read_json(trig_metrics_out) or {}
            report['trigger_eval'] = trigger_eval
            models_dict = dict(report.get('models') or {})
            models_dict['trigger'] = _read_json(trig_export_dir / 'meta.json') or {'exported': True}
            report['models'] = models_dict
            # Merge Trigger Gate test metrics into `test_eval.per_specialist.trigger` before writing report/diff.
            trig_test_raw = trigger_eval.get('test') if isinstance(trigger_eval.get('test'), dict) else {}
            if trig_test_raw:
                test_ev_dict = dict(report.get('test_eval') or {})
                per_spec = dict(test_ev_dict.get('per_specialist') or {})
                g_acc = trig_test_raw.get('test/gate_accuracy', trig_test_raw.get('gate_accuracy'))
                t_ppl = trig_test_raw.get('test/perplexity', trig_test_raw.get('perplexity'))
                a_f1 = trig_test_raw.get('test/action_f1', trig_test_raw.get('action_f1'))
                b_fpr = trig_test_raw.get('test/boundary_fpr', trig_test_raw.get('boundary_fpr'))
                trajs = trig_test_raw.get('test/trajectories', trig_test_raw.get('trajectories'))
                rows_n = trig_test_raw.get('test/rows', trig_test_raw.get('rows'))
                trig_spec_entry: dict[str, Any] = {}
                if isinstance(rows_n, (int, float)):
                    trig_spec_entry['total'] = int(rows_n)
                if isinstance(trajs, (int, float)):
                    trig_spec_entry['trajectories'] = int(trajs)
                if isinstance(g_acc, (int, float)):
                    trig_spec_entry['accuracy'] = round(float(g_acc), 4)
                    trig_spec_entry['gate_accuracy'] = round(float(g_acc), 4)
                if isinstance(t_ppl, (int, float)):
                    trig_spec_entry['perplexity'] = round(float(t_ppl), 4)
                if isinstance(a_f1, (int, float)):
                    trig_spec_entry['action_f1'] = round(float(a_f1), 4)
                if isinstance(b_fpr, (int, float)):
                    trig_spec_entry['boundary_fpr'] = round(float(b_fpr), 4)
                if trig_spec_entry:
                    per_spec['trigger'] = trig_spec_entry
                    test_ev_dict['per_specialist'] = per_spec
                    report['test_eval'] = test_ev_dict
            _atomic_write_json(report_path, report)

        # Compare against currently deployed Stage 6 snapshot if one exists.
        deployed_snap = ctx.store.get_latest(ctx.track, self.stage_id, pointer_name='deployed')
        deployed_report = (
            _read_json(Path(deployed_snap['artifact_dir']) / 'export_report.json')
            if deployed_snap is not None
            else None
        )
        eval_diff = compute_eval_diff(
            report,
            deployed_report,
            deployed_snapshot_id=deployed_snap['id'] if deployed_snap is not None else None,
        )
        _atomic_write_json(ctx.staging_dir / 'eval_diff.json', eval_diff)
        _atomic_write_json(
            ctx.staging_dir / 'gate_config.json',
            {'min_success_rate': float(ctx.params.get('min_success_rate', 0.0))},
        )

        test_eval = report.get('test_eval') or {}
        trig_val = trigger_eval.get('val') if isinstance(trigger_eval.get('val'), dict) else {}
        trig_test = trigger_eval.get('test') if isinstance(trigger_eval.get('test'), dict) else {}
        world_m = test_eval.get('world_match', test_eval.get('world_match_rate'))
        speech_m = test_eval.get('speech_match', test_eval.get('spoken_match_rate'))
        metrics: dict[str, Any] = {
            'success_rate': test_eval.get('success_rate'),
            'world_match': world_m,
            'world_match_rate': test_eval.get('world_match_rate', world_m),
            'speech_match': speech_m,
            'spoken_match_rate': test_eval.get('spoken_match_rate', speech_m),
            'zero_unintended': test_eval.get('zero_unintended'),
            'avg_reward': test_eval.get('avg_reward'),
            'avg_ms_per_episode': test_eval.get('avg_ms_per_episode'),
            'test_episodes': test_eval.get('total', test_eval.get('episodes')),
            'test_passed': test_eval.get('passed'),
            'test_success_rate': test_eval.get('success_rate'),
            'test_world_match_rate': test_eval.get('world_match_rate', world_m),
            'test_spoken_match_rate': test_eval.get('spoken_match_rate', speech_m),
            'test_zero_unintended': test_eval.get('zero_unintended'),
            'test_by_domain': test_eval.get('by_domain') or {},
            'test_by_pattern': test_eval.get('by_pattern') or {},
            'test_by_category': test_eval.get('by_category') or {},
            'test_by_source': test_eval.get('by_source') or {},
            'test_per_specialist': test_eval.get('per_specialist') or {},
            'test_eval': test_eval,
            'trigger_gate_accuracy': trig_val.get('val/gate_accuracy'),
            'trigger_val_perplexity': trig_val.get('val/perplexity'),
            'trigger_action_f1': trig_val.get('val/action_f1'),
            'trigger_boundary_fpr': trig_val.get('val/boundary_fpr'),
            'trigger_test_gate_accuracy': trig_test.get('test/gate_accuracy'),
            'trigger_test_perplexity': trig_test.get('test/perplexity'),
            'trigger_test_action_f1': trig_test.get('test/action_f1'),
            'trigger_test_boundary_fpr': trig_test.get('test/boundary_fpr'),
            'trigger_val_by_domain_pattern': trig_val.get('val/by_domain_pattern') or {},
            'trigger_val_by_gate': trig_val.get('val/by_gate') or {},
            'trigger_test_by_domain_pattern': trig_test.get('test/by_domain_pattern') or {},
            'trigger_test_by_gate': trig_test.get('test/by_gate') or {},
            'latency_summary': report.get('latency_summary') or {},
            'metrics_dir': str(metrics_dir),
            'deployed_snapshot_id': deployed_snap['id'] if deployed_snap is not None else None,
        }
        return StageOutput(
            status='passed',
            metrics=metrics,
            note=note,
            config_hash=self.config_fingerprint(ctx.params),
            code_sha=git_short_sha(ctx.repo_root),
        )

    def on_commit(self, ctx: StageContext, snapshot: dict[str, Any]) -> None:
        """Register each exported specialist in `model_versions` and record the evaluated combo."""
        snap_dir = Path(snapshot['artifact_dir'])
        exported_root = snap_dir / 'exported'
        if not exported_root.is_dir():
            return
        cat_hash = _default_house_catalog_hash(ctx.voice_harness_root)
        dataset_snap_id = str((snapshot.get('upstream_refs') or {}).get('03_dataset_build') or '')
        registered_ids: dict[str, str] = {}
        for mtype in UNIFIED_EXPORT_MODELS:
            mdir = exported_root / mtype
            if not mdir.is_dir():
                continue
            card = read_model_card(mdir) or {}
            compat = dict(card.get('compatibility') or {})
            compat.setdefault('catalog_hash', cat_hash)
            card['compatibility'] = compat
            lineage = dict(card.get('lineage') or {})
            lineage.update({
                'track': ctx.track,
                'run_id': ctx.run_id,
                'stage_snapshot_id': snapshot['id'],
                'dataset_snapshot_id': dataset_snap_id,
                'git_sha': snapshot.get('code_sha') or git_short_sha(ctx.repo_root),
            })
            card['lineage'] = lineage
            rec = ctx.store.register_model_version(
                mtype,
                mdir,
                card,
                note=snapshot.get('note') or card.get('note') or '',
                version_label=snapshot.get('version_label') or card.get('version_label') or '',
                name=snapshot.get('name') or card.get('name') or '',
            )
            registered_ids[mtype] = rec['model_id']
            ctx.log_fn(f"Registered {mtype} iteration: {rec['model_id']}")

        if all(k in registered_ids for k in AGENTIC_EXPORT_MODELS):
            report = _read_json(snap_dir / 'export_report.json') or {}
            ctx.store.record_combo_eval(
                registered_ids['stepper'],
                registered_ids['set_state'],
                registered_ids['speak_state'],
                test_eval=report.get('test_eval') or {},
                latency=report.get('latency_summary') or {},
                dataset_snapshot_id=dataset_snap_id,
                track=ctx.track,
            )

    def validate(self, snapshot_dir: Path, output: StageOutput) -> dict[str, Any]:
        errors: list[str] = []
        exported_root = snapshot_dir / 'exported'
        for model_name in AGENTIC_EXPORT_MODELS:
            model_dir = exported_root / model_name
            for fname in (f'{model_name}.onnx', f'{model_name}-tokenizer.json', 'meta.json'):
                if not (model_dir / fname).is_file():
                    errors.append(f'Missing exported artifact {model_name}/{fname}')

        report = _read_json(snapshot_dir / 'export_report.json')
        gate_cfg = _read_json(snapshot_dir / 'gate_config.json') or {}
        min_sr = float(gate_cfg.get('min_success_rate', 0.0))
        if report is None:
            errors.append('export_report.json missing or invalid')
        else:
            models_meta = report.get('models') or {}
            for model_name in AGENTIC_EXPORT_MODELS:
                if not isinstance(models_meta.get(model_name), Mapping):
                    errors.append(f'export_report.json missing metadata for {model_name}')
            te = report.get('test_eval')
            eval_label = 'test_eval'
            if not isinstance(te, Mapping):
                te = report.get('e2e_eval')
                eval_label = 'e2e_eval'
            if isinstance(te, Mapping):
                sr = te.get('success_rate')
                if not isinstance(sr, (int, float)) or isinstance(sr, bool) or not math.isfinite(float(sr)):
                    errors.append(f'Invalid {eval_label}.success_rate: {sr!r}')
                elif float(sr) < min_sr:
                    errors.append(f'{eval_label}.success_rate={float(sr):.4f} below min_success_rate={min_sr:.4f}')
            elif min_sr > 0.0:
                errors.append(f'test_eval missing while min_success_rate={min_sr:.4f}')

        return {'ok': len(errors) == 0, 'errors': errors, 'warnings': []}


# ---------------------------------------------------------------------------
# Stage 7: 07_deploy (Manual Gate)
# ---------------------------------------------------------------------------


class DeployStage(StageDef):
    """Packages exported ONNX bundles and promotes them to `voice-harness` (HTTP or local releases)."""

    stage_id = '07_deploy'
    label = 'Deploy Release'
    order = 7
    upstream_ids = ('06_export_eval',)
    uses_gpu = False
    requires_agent = False
    manual_gate = True

    def param_schema(self) -> list[dict[str, Any]]:
        return [
            {'key': 'restart', 'label': 'Restart voice harness after promote', 'type': 'bool', 'default': True},
        ]

    def code_dependency_files(self) -> tuple[Path, ...]:
        vh = _resolve_voice_harness_root()
        return (
            Path(__file__).resolve(),
            vh / 'models' / 'registry.py',
        )

    def code_fingerprint(self) -> str:
        return _stage_code_fingerprint((DeployStage.run,), self.code_dependency_files()[1:])

    def config_fingerprint(self, params: dict[str, Any]) -> str:
        return hash_dict({
            'harness_url': str(params.get('harness_url') or '').strip().rstrip('/'),
            'local_releases_dir': str(params.get('local_releases_dir') or '').strip(),
            'activate': bool(params.get('activate', True)),
            'restart': bool(params.get('restart', True)),
        })

    def check_staleness(self, store: StageStore, track: str, params: dict[str, Any]) -> dict[str, Any]:
        base = super().check_staleness(store, track, params)
        s6_snap = store.get_latest(track, '06_export_eval')
        if s6_snap is None:
            base['delta_count'] = 0
            base['delta_label'] = 'Waiting on Stage 6 (Export & Eval)'
            return base
        deployed_s6 = store.get_latest(track, '06_export_eval', pointer_name='deployed')
        if deployed_s6 is None or deployed_s6['id'] != s6_snap['id']:
            base['stale'] = True
            base['delta_count'] = 1
            base['delta_label'] = f"Candidate {s6_snap['id'][:5]} ready to promote"
        else:
            base['delta_count'] = 0
            base['delta_label'] = f"Live ({deployed_s6['id'][:5]})"
        return base

    @staticmethod
    def _arm_post_commit_deploy_pointer(store: StageStore, track: str, target_staging_dir: Path) -> None:
        """Advance `('agentic', '07_deploy', 'deployed')` immediately once `engine.py` commits Stage 7."""
        if not hasattr(store, 'commit_snapshot'):
            return
        orig_commit = store.commit_snapshot
        resolved_target = target_staging_dir.resolve()

        def _wrapped_commit(*args: Any, **kwargs: Any) -> dict[str, Any]:
            # Clean up wrapper automatically if target staging dir was discarded on cancel/error.
            if not resolved_target.exists():
                store.commit_snapshot = orig_commit  # type: ignore[method-assign]
                return orig_commit(*args, **kwargs)

            matched = False
            if len(args) >= 3:
                c_track, c_stage, c_staging = args[0], args[1], Path(args[2]).resolve()
                matched = (c_track == track and c_stage == '07_deploy' and c_staging == resolved_target)
            if not matched:
                return orig_commit(*args, **kwargs)

            try:
                snap = orig_commit(*args, **kwargs)
            finally:
                store.commit_snapshot = orig_commit  # type: ignore[method-assign]
            if snap.get('status') == 'passed':
                store.set_pointer(track, '07_deploy', snap['id'], pointer_name='deployed')
            return snap

        store.commit_snapshot = _wrapped_commit  # type: ignore[method-assign]

    def run(self, ctx: StageContext) -> StageOutput:
        stage6_snap = ctx.upstream_snapshots['06_export_eval']
        stage6_dir = Path(stage6_snap['artifact_dir'])
        exported_dir = stage6_dir / 'exported'
        raw_release_id = str(ctx.params.get('release_id') or stage6_snap['id']).strip()
        release_id = _RELEASE_SAFE_RE.sub('_', raw_release_id).strip('._-') or 'release'
        version_label = str(ctx.params.get('model_version') or stage6_snap.get('version_label') or '').strip()
        release_name = str(ctx.params.get('model_name') or stage6_snap.get('name') or '').strip()

        # Load Stage 6 export_report combo evaluation so runtime-host records metrics alongside lineup history.
        s6_report = _read_json(stage6_dir / 'export_report.json') or {}
        combo_eval_payload: dict[str, Any] | None = None
        if isinstance(s6_report.get('test_eval'), Mapping) and s6_report['test_eval']:
            combo_eval_payload = {
                'test_eval': dict(s6_report['test_eval']),
                'latency_summary': dict(s6_report.get('latency_summary') or {}),
            }
        elif isinstance(s6_report.get('e2e_eval'), Mapping) or isinstance(s6_report.get('golden_real_eval'), Mapping):
            combo_eval_payload = {
                'e2e_eval': dict(s6_report.get('e2e_eval') or {}),
                'golden_real_eval': dict(s6_report.get('golden_real_eval') or {}),
                'latency_summary': dict(s6_report.get('latency_summary') or {}),
            }

        activate = bool(ctx.params.get('activate', True))
        restart = bool(ctx.params.get('restart', True))
        harness_url = str(ctx.params.get('harness_url') or '').strip().rstrip('/')
        local_releases_raw = str(ctx.params.get('local_releases_dir') or '').strip()

        if not harness_url and not local_releases_raw:
            raise ValueError('07_deploy requires either params["harness_url"] or params["local_releases_dir"]')

        missing_dirs = [m for m in AGENTIC_EXPORT_MODELS if not (exported_dir / m).is_dir()]
        if missing_dirs:
            raise FileNotFoundError(f'Missing exported model directories in {exported_dir}: {missing_dirs}')
        models_to_deploy = [m for m in UNIFIED_EXPORT_MODELS if (exported_dir / m).is_dir()]

        metadata: dict[str, Any] = {
            'snapshot_id': stage6_snap['id'],
            'release_id': release_id,
            'version_label': version_label,
            'name': release_name,
            'track': ctx.track,
            'run_id': ctx.run_id,
            'git_sha': git_short_sha(ctx.repo_root),
            'metrics': stage6_snap.get('metrics') or {},
            'promoted_at': utc_now_iso(),
        }
        archive_bytes = 0

        if local_releases_raw:
            # Offline/local promotion directly through voice-harness unified `models/registry.py`.
            releases_root = Path(local_releases_raw)
            registry_mod = _load_registry_module(ctx.voice_harness_root)
            slots_to_activate: dict[str, str] = {}
            installed_summary: dict[str, Any] = {}
            for mtype in models_to_deploy:
                mdir = exported_dir / mtype
                card = read_model_card(mdir) or {}
                if version_label and not card.get('version_label'):
                    card['version_label'] = version_label
                if release_name and not card.get('name'):
                    card['name'] = release_name
                mid = str(card.get('model_id') or f'{mtype}_{release_id}')
                model_tar = package_single_model_tar_gz(mdir)
                archive_bytes += len(model_tar)
                installed = registry_mod.install_model_tar(
                    mtype,
                    mid,
                    model_tar,
                    card=card,
                    releases_root=releases_root,
                    root=ctx.voice_harness_root,
                )
                slots_to_activate[mtype] = str(installed['model_id'])
                installed_summary[mtype] = {'installed': True, 'model_id': slots_to_activate[mtype]}
            if activate:
                registry_mod.activate_models(
                    'agentic',
                    slots_to_activate,
                    note=str(ctx.params.get('note') or stage6_snap.get('note') or ''),
                    combo_eval=combo_eval_payload,
                    version_label=version_label,
                    release_name=release_name,
                    stage6_snapshot_id=str(stage6_snap['id']),
                    releases_root=releases_root,
                    root=ctx.voice_harness_root,
                )
            promote_response: dict[str, Any] = {
                'ok': True,
                'mode': 'local_registry',
                'releases_root': str(releases_root),
                'release_id': release_id,
                'active_release': release_id if activate else None,
                'slots': slots_to_activate,
                'installed': installed_summary,
                'restarting': False,
            }
            target_desc = str(releases_root)
        else:
            # Per-model install + activate via unified `/api/models/*`, skipping unchanged weights.
            timeout = float(ctx.params.get('promote_timeout_sec', 120.0))
            existing_models = _http_get_json(f'{harness_url}/api/models', timeout=10.0)
            if not isinstance(existing_models, dict) or not existing_models.get('ok'):
                raise RuntimeError(f'Harness /api/models returned invalid payload: {existing_models!r}')
            by_type = existing_models.get('models') or {}
            slots_to_activate = {}
            installed_summary = {}
            for mtype in models_to_deploy:
                mdir = exported_dir / mtype
                card = read_model_card(mdir) or {}
                if version_label and not card.get('version_label'):
                    card['version_label'] = version_label
                if release_name and not card.get('name'):
                    card['name'] = release_name
                mid = str(card.get('model_id') or f'{mtype}_{release_id}')
                sha = str(card.get('weights_sha256') or '')
                already = None
                if sha and isinstance(by_type.get(mtype), list):
                    already = next(
                        (
                            it
                            for it in by_type[mtype]
                            if isinstance(it, dict)
                            and (it.get('location') == 'installed' or it.get('source') == 'installed')
                            and it.get('weights_sha256') == sha
                        ),
                        None,
                    )
                if already is not None:
                    already_id = str(already['model_id'])
                    slots_to_activate[mtype] = already_id
                    installed_summary[mtype] = {'skipped_unchanged': True, 'model_id': already_id}
                    ctx.log_fn(f'Skipped uploading unchanged {mtype} (already installed as {already_id})')
                    # Keep name/version_label/note synced on runtime-host even when weights are unchanged.
                    meta_patch: dict[str, Any] = {}
                    if card.get('version_label') and card.get('version_label') != already.get('version_label'):
                        meta_patch['version_label'] = str(card['version_label'])
                    if card.get('name') and card.get('name') != already.get('name'):
                        meta_patch['name'] = str(card['name'])
                    if card.get('note') and card.get('note') != already.get('note'):
                        meta_patch['note'] = str(card['note'])
                    if meta_patch:
                        try:
                            patch_req = urllib.request.Request(
                                f'{harness_url}/api/models/{mtype}/{already_id}/note',
                                data=json.dumps(meta_patch).encode('utf-8'),
                                method='POST',
                                headers={'Content-Type': 'application/json', 'Accept': 'application/json'},
                            )
                            with urllib.request.urlopen(patch_req, timeout=10.0):
                                pass
                        except Exception:
                            pass
                else:
                    archive_bytes += sum(p.stat().st_size for p in mdir.rglob('*') if p.is_file())
                    inst_resp = push_model_to_harness(
                        harness_url, mtype, mid, mdir, card=card, timeout=timeout
                    )
                    slots_to_activate[mtype] = str(inst_resp.get('model_id') or mid)
                    installed_summary[mtype] = {'uploaded': True, 'model_id': slots_to_activate[mtype]}

            act_resp: dict[str, Any] = {'ok': True, 'restarting': False}
            if activate:
                act_body: dict[str, Any] = {
                    'harness_mode': 'agentic',
                    'slots': slots_to_activate,
                    'note': str(ctx.params.get('note') or stage6_snap.get('note') or ''),
                    'version_label': version_label,
                    'release_name': release_name,
                    'stage6_snapshot_id': str(stage6_snap['id']),
                    'restart': restart,
                }
                if combo_eval_payload is not None:
                    act_body['combo_eval'] = combo_eval_payload
                act_req = urllib.request.Request(
                    f'{harness_url}/api/models/activate',
                    data=json.dumps(act_body).encode('utf-8'),
                    method='POST',
                    headers={'Content-Type': 'application/json', 'Accept': 'application/json'},
                )
                with urllib.request.urlopen(act_req, timeout=30.0) as resp:
                    act_resp = json.loads(resp.read().decode('utf-8'))
                if not isinstance(act_resp, dict) or not act_resp.get('ok'):
                    raise RuntimeError(f'Activate endpoint rejected lineup: {act_resp!r}')

            promote_response = {
                'ok': True,
                'mode': 'per_model_registry',
                'release_id': release_id,
                'active_release': release_id if activate else None,
                'slots': slots_to_activate,
                'installed': installed_summary,
                'restarting': bool(act_resp.get('restarting', False)),
            }
            target_desc = f'{harness_url}/api/models/activate'

        deploy_record = {
            'release_id': release_id,
            'version_label': version_label,
            'name': release_name,
            'stage6_snapshot_id': stage6_snap['id'],
            'archive_bytes': archive_bytes,
            'target': target_desc,
            'activate': activate,
            'restart': restart,
            'metadata': metadata,
            'response': promote_response,
            'deployed_at': utc_now_iso(),
        }
        _atomic_write_json(ctx.staging_dir / 'deploy_record.json', deploy_record)

        # Advance `deployed` pointer for Stage 6 immediately and arm Stage 7 `deployed` pointer upon commit.
        ctx.store.set_pointer(ctx.track, '06_export_eval', stage6_snap['id'], pointer_name='deployed')
        self._arm_post_commit_deploy_pointer(ctx.store, ctx.track, ctx.staging_dir)

        ctx.log_fn(
            f'Promoted release {release_id} ({archive_bytes} bytes) -> {target_desc}'
        )
        return StageOutput(
            status='passed',
            metrics={
                'release_id': release_id,
                'stage6_snapshot_id': stage6_snap['id'],
                'archive_bytes': archive_bytes,
                'active_release': promote_response.get('active_release'),
                'restarting': bool(promote_response.get('restarting', False)),
                'slots': dict(slots_to_activate),
            },
            version_label=version_label,
            name=release_name,
            config_hash=self.config_fingerprint(ctx.params),
            code_sha=git_short_sha(ctx.repo_root),
        )

    def validate(self, snapshot_dir: Path, output: StageOutput) -> dict[str, Any]:
        errors: list[str] = []
        rec = _read_json(snapshot_dir / 'deploy_record.json')
        if rec is None:
            errors.append('deploy_record.json missing or invalid')
        elif not (rec.get('response') or {}).get('ok'):
            errors.append('deploy_record.json indicates promote failed')
        return {'ok': len(errors) == 0, 'errors': errors, 'warnings': []}


# ---------------------------------------------------------------------------
# Track Factory
# ---------------------------------------------------------------------------


def build_agentic_track() -> TrackDef:
    """Build the 7-stage `agentic` training, curation, export, and deployment track."""
    return TrackDef(
        track_id='agentic',
        label='Agentic S1 Specialists',
        stages=(
            RawIngestStage(),
            CurateSwarmStage(),
            DatasetBuildStage(),
            TrainSftStage(),
            PostTrainStage(),
            ExportEvalStage(),
            DeployStage(),
        ),
    )
