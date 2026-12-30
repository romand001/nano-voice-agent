"""Detached worker wrapper that executes a job, captures logs, tracks `data/runs/`, and releases the GPU lock."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_METRICS_LOG_RE = re.compile(r'^Local metrics log:\s*(.+?)\s*$')


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON with brief retry for concurrent Windows readers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=False)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}.', suffix='.tmp')
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(text)
            f.flush()
        for attempt in range(5):
            try:
                os.replace(tmp_path, path)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.02)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _update_job(job_path: Path, updates: dict[str, Any]) -> dict[str, Any]:
    """Read, merge, and atomically rewrite `job.json`."""
    try:
        meta = json.loads(job_path.read_text(encoding='utf-8'))
    except Exception:
        meta = {}
    meta.update(updates)
    _atomic_write_json(job_path, meta)
    return meta


def _release_lock_if_owned(lock_path: Path | None, job_id: str) -> None:
    """Delete `lock_path` only if it is still held by `job_id`."""
    if lock_path is None or not lock_path.exists():
        return
    try:
        lock_data = json.loads(lock_path.read_text(encoding='utf-8'))
    except Exception:
        lock_data = {}
    if lock_data.get('job_id') == job_id:
        lock_path.unlink(missing_ok=True)


def _lease_request(base_url: str, endpoint: str, payload: dict[str, Any], *, timeout_sec: float = 90.0) -> dict[str, Any]:
    """Send a JSON POST request to an optional local GPU lease controller."""
    url = f"{base_url.rstrip('/')}/{endpoint.lstrip('/')}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode('utf-8'),
        method='POST',
        headers={'Content-Type': 'application/json', 'Accept': 'application/json'},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return json.loads(resp.read().decode('utf-8'))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode('utf-8', errors='replace')
        raise RuntimeError(f'gpu-lease {endpoint} returned HTTP {exc.code}: {body[:300]}') from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f'gpu-lease {endpoint} unreachable at {url}: {exc}') from exc


def _wrap_linux_cgroup_cmd(cmd: list[str]) -> list[str]:
    """Optionally wrap a Linux GPU worker command in a `systemd-run --user --scope` memory limit."""
    if os.name == 'nt':
        return cmd
    mem_max = (os.getenv('NVA_CGROUP_MEM_MAX') or os.getenv('GPU_CGROUP_MEM_MAX') or '').strip()
    if not mem_max or mem_max.lower() in ('0', 'off', 'none', 'false'):
        return cmd
    if not shutil.which('systemd-run'):
        return cmd
    uid = os.getuid() if hasattr(os, 'getuid') else None
    if uid is not None:
        runtime_dir = Path(os.getenv('XDG_RUNTIME_DIR') or f'/run/user/{uid}')
        if not (runtime_dir / 'bus').exists():
            return cmd
        os.environ.setdefault('XDG_RUNTIME_DIR', str(runtime_dir))
    mem_high = (os.getenv('NVA_CGROUP_MEM_HIGH') or os.getenv('GPU_CGROUP_MEM_HIGH') or '').strip()
    wrapped = ['systemd-run', '--user', '--scope', '--quiet']
    if mem_high:
        wrapped.extend(['-p', f'MemoryHigh={mem_high}'])
    wrapped.extend(['-p', f'MemoryMax={mem_max}', '--'])
    wrapped.extend(cmd)
    return wrapped


def _raise_child_oom_score() -> None:
    """Prefer OOM-killing the training worker before system services if host RAM is exhausted."""
    oom_adj = (os.getenv('NVA_OOM_SCORE_ADJ') or '500').strip()
    if not oom_adj:
        return
    try:
        Path('/proc/self/oom_score_adj').write_text(f'{int(oom_adj)}\n', encoding='utf-8')
    except (OSError, ValueError):
        pass


def run_worker(job_path: Path) -> int:
    """Execute the command stored in `job_path`, streaming stdout/stderr, managing optional GPU lease, and releasing lock."""
    meta = json.loads(job_path.read_text(encoding='utf-8'))
    job_id = str(meta['job_id'])
    cmd = list(meta['command'])
    cwd = str(meta['cwd'])
    stdout_path = Path(meta['stdout_log'])
    stderr_path = Path(meta['stderr_log'])
    lock_path = Path(meta['lock_path']) if meta.get('lock_path') else None
    use_gpu_lock = bool(meta.get('use_gpu_lock'))
    lease_url = (os.getenv('GPU_LEASE_URL') or '').strip()

    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)

    exit_code = -1
    run_dir: str | None = meta.get('run_dir')
    final_status = 'failed'
    lease_id: str | None = None
    hb_stop = threading.Event()
    hb_thread: threading.Thread | None = None
    try:
        with stdout_path.open('a', encoding='utf-8', buffering=1) as out_f, stderr_path.open(
            'a', encoding='utf-8', buffering=1
        ) as err_f:
            if use_gpu_lock and lease_url:
                out_f.write(f'[gpu-lease] Acquiring GPU lease from {lease_url} for {job_id}...\n')
                out_f.flush()
                ttl_sec = float(os.getenv('GPU_LEASE_TTL_SEC') or '1800')
                acq = _lease_request(
                    lease_url,
                    '/acquire',
                    {'owner': job_id, 'pid': os.getpid(), 'ttl_sec': ttl_sec},
                    timeout_sec=120.0,
                )
                lease_id = str(acq.get('lease_id') or '') or None
                _update_job(job_path, {'gpu_lease_id': lease_id})
                out_f.write(f'[gpu-lease] Acquired lease {lease_id}.\n')
                out_f.flush()

                if lease_id:
                    hb_interval = max(15.0, min(60.0, ttl_sec / 4.0))

                    def _heartbeat() -> None:
                        while not hb_stop.wait(hb_interval):
                            try:
                                _lease_request(lease_url, '/renew', {'lease_id': lease_id, 'ttl_sec': ttl_sec}, timeout_sec=15.0)
                            except Exception:
                                pass

                    hb_thread = threading.Thread(target=_heartbeat, name='gpu-lease-hb', daemon=True)
                    hb_thread.start()

            launch_cmd = _wrap_linux_cgroup_cmd(cmd) if use_gpu_lock else cmd
            popen_kwargs: dict[str, Any] = {}
            if os.name != 'nt' and use_gpu_lock:
                popen_kwargs['preexec_fn'] = _raise_child_oom_score
            proc = subprocess.Popen(
                launch_cmd,
                cwd=cwd,
                env=dict(os.environ),
                stdout=subprocess.PIPE,
                stderr=err_f,
                text=True,
                encoding='utf-8',
                errors='replace',
                bufsize=1,
                **popen_kwargs,
            )
            _update_job(job_path, {'child_pid': proc.pid, 'status': 'running'})

            # Stream stdout line-by-line so `Local metrics log:` links immediately to `data/runs/`.
            assert proc.stdout is not None
            for line in proc.stdout:
                out_f.write(line)
                out_f.flush()
                if run_dir is None:
                    match = _METRICS_LOG_RE.match(line.strip())
                    if match:
                        run_dir = match.group(1)
                        _update_job(job_path, {'run_dir': run_dir})

            exit_code = int(proc.wait())
            final_status = 'done' if exit_code == 0 else 'failed'
    except BaseException as exc:
        with stderr_path.open('a', encoding='utf-8') as err_f:
            err_f.write(f'\n[worker exception] {type(exc).__name__}: {exc}\n')
        final_status = 'failed'
    finally:
        hb_stop.set()
        if hb_thread is not None:
            hb_thread.join(timeout=2.0)
        if lease_id and lease_url:
            try:
                _lease_request(lease_url, '/release', {'lease_id': lease_id, 'reason': f'job-{final_status}'}, timeout_sec=90.0)
                with stdout_path.open('a', encoding='utf-8') as out_f:
                    out_f.write(f'[gpu-lease] Released lease {lease_id}.\n')
            except Exception as exc:
                with stderr_path.open('a', encoding='utf-8') as err_f:
                    err_f.write(f'\n[gpu-lease] Release warning: {exc}\n')
        # Preserve 'stopped' status if stop_job already marked this job as terminated.
        try:
            current = json.loads(job_path.read_text(encoding='utf-8'))
        except Exception:
            current = {}
        if current.get('status') == 'stopped':
            final_status = 'stopped'
        _update_job(
            job_path,
            {
                'status': final_status,
                'exit_code': exit_code,
                'run_dir': run_dir,
                'finished_at': _utc_now_iso(),
                'finished_ts': time.time(),
            },
        )
        _release_lock_if_owned(lock_path, job_id)
    return exit_code


if __name__ == '__main__':
    if len(sys.argv) != 2:
        print('Usage: python -m ettin.service.worker <path/to/job.json>', file=sys.stderr)
        sys.exit(2)
    sys.exit(run_worker(Path(sys.argv[1])))
