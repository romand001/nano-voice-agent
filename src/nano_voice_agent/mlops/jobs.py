"""Disk-backed Radeon GPU training service with detached workers, 1-at-a-time GPU lock, and run tracking."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import psutil
except ImportError:  # pragma: no cover - fallback when running in CPU-only venv
    psutil = None

from nano_voice_agent.training.common.metrics_log import list_runs as _list_metric_runs, load_run as _load_metric_run
from nano_voice_agent.config import CATALOG_PATH, DATA_DIR, RUNS_DIR
from nano_voice_agent.mlops.presets import list_presets, resolve_training_settings
from nano_voice_agent.mlops.gpu_env import (
    REPO_ROOT,
    benchmark_radeon_gpu,
    build_rocm_env,
    probe_gpu_status,
    resolve_export_python,
    resolve_rocm_python,
)
from nano_voice_agent.mlops.worker import _atomic_write_json

_SAFE_SLUG_RE = re.compile(r'[^a-zA-Z0-9._-]+')


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _slug(text: str | None, default: str = 'job') -> str:
    cleaned = _SAFE_SLUG_RE.sub('_', (text or '').strip()).strip('._-')
    return cleaned[:48] if cleaned else default


def _is_pid_alive(pid: int | None, expected_create_time: float | None = None) -> bool:
    """Return True if `pid` is still alive and (when provided) matches its original start time."""
    if not pid or pid <= 0:
        return False
    if psutil is not None:
        try:
            proc = psutil.Process(int(pid))
            if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
                return False
            if expected_create_time is not None:
                if abs(proc.create_time() - float(expected_create_time)) > 2.0:
                    return False
            return True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return False

    # Stdlib fallback when `psutil` is not installed (e.g. legacy CPU-only venv).
    if os.name == 'nt':
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            return bool(ok and exit_code.value == STILL_ACTIVE)
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def _tail_text(path: Path, lines: int = 40) -> str:
    """Return the last `lines` lines of `path`, or empty string if missing."""
    if not path.is_file() or lines <= 0:
        return ''
    try:
        content = path.read_text(encoding='utf-8', errors='replace').splitlines()
        return '\n'.join(content[-lines:])
    except OSError:
        return ''


def _detached_popen_kwargs() -> dict[str, Any]:
    """Return OS-specific `Popen` flags so worker subprocesses survive MCP server restarts."""
    if os.name == 'nt':
        flags = (
            getattr(subprocess, 'DETACHED_PROCESS', 0)
            | getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0)
            | getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        )
        return {'creationflags': flags, 'close_fds': True}
    return {'start_new_session': True, 'close_fds': True}


class TrainingService:
    """Manages Radeon ROCm training, evaluation, export, and custom script jobs on disk."""

    def __init__(
        self,
        *,
        state_dir: Path | None = None,
        runs_dir: Path | None = None,
        repo_root: Path | None = None,
        rocm_python: Path | None = None,
        export_python: Path | None = None,
        lock_path: Path | None = None,
    ) -> None:
        self.repo_root = Path(repo_root) if repo_root is not None else REPO_ROOT
        self.state_dir = Path(state_dir) if state_dir is not None else (self.repo_root / DATA_DIR / 'training_service')
        self.jobs_dir = self.state_dir / 'jobs'
        self.lock_path = Path(lock_path) if lock_path is not None else (self.state_dir / 'gpu.lock')
        self.runs_dir = Path(runs_dir) if runs_dir is not None else (self.repo_root / RUNS_DIR)
        self.rocm_python = Path(rocm_python) if rocm_python is not None else resolve_rocm_python()
        self.export_python = Path(export_python) if export_python is not None else resolve_export_python()
        self.jobs_dir.mkdir(parents=True, exist_ok=True)

    # ── GPU Lock Management ───────────────────────────────────────────────────────

    def get_gpu_lock(self) -> dict[str, Any] | None:
        """Return active GPU lock info, automatically reaping any stale lock whose PID exited."""
        if not self.lock_path.is_file():
            return None
        try:
            lock_data = json.loads(self.lock_path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            self.lock_path.unlink(missing_ok=True)
            return None

        pid = lock_data.get('pid')
        ctime = lock_data.get('create_time')
        # A freshly written 'spawning' lock is given a short grace period before PID is recorded.
        if pid is None:
            age = time.time() - float(lock_data.get('acquired_ts') or 0.0)
            if age > 30.0:
                self.lock_path.unlink(missing_ok=True)
                return None
            return lock_data
        if not _is_pid_alive(pid, ctime):
            self.lock_path.unlink(missing_ok=True)
            return None
        return lock_data

    def _acquire_gpu_lock(self, job_id: str, kind: str) -> None:
        """Atomically claim `gpu.lock` (1 GPU job at a time), raising if another live job holds it."""
        active = self.get_gpu_lock()
        if active is not None:
            raise RuntimeError(
                f"GPU is currently busy with job {active.get('job_id')!r} "
                f"(kind={active.get('kind')}, pid={active.get('pid')}). "
                f"Wait for it to finish or call stop_job first."
            )
        self.state_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            'job_id': job_id,
            'kind': kind,
            'pid': None,
            'create_time': None,
            'acquired_at': _utc_now_iso(),
            'acquired_ts': time.time(),
        }
        try:
            fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            active_now = self.get_gpu_lock()
            raise RuntimeError(f'GPU lock already held by {active_now}') from exc
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                json.dump(payload, f, indent=2)
        except BaseException:
            self.lock_path.unlink(missing_ok=True)
            raise

    def _bind_lock_pid(self, job_id: str, pid: int, create_time: float | None) -> None:
        """Record the detached worker PID/create_time inside `gpu.lock`."""
        if not self.lock_path.is_file():
            return
        try:
            data = json.loads(self.lock_path.read_text(encoding='utf-8'))
        except Exception:
            return
        if data.get('job_id') != job_id:
            return
        data['pid'] = int(pid)
        data['create_time'] = create_time
        _atomic_write_json(self.lock_path, data)

    def _release_gpu_lock(self, job_id: str) -> None:
        """Release `gpu.lock` if owned by `job_id`."""
        if not self.lock_path.is_file():
            return
        try:
            data = json.loads(self.lock_path.read_text(encoding='utf-8'))
        except Exception:
            data = {}
        if data.get('job_id') == job_id:
            self.lock_path.unlink(missing_ok=True)

    # ── Job Lifecycle Helpers ─────────────────────────────────────────────────────

    def _allocate_job_id(self, label: str) -> str:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
        slug = _slug(label)
        candidate = f'{stamp}_{slug}'
        suffix = 1
        while (self.jobs_dir / candidate).exists():
            suffix += 1
            candidate = f'{stamp}_{slug}_{suffix}'
        return candidate

    def _spawn_detached_job(
        self,
        *,
        kind: str,
        label: str,
        command: list[str],
        cwd: Path | None = None,
        extra_env: dict[str, str] | None = None,
        use_gpu_lock: bool = True,
        metadata: dict[str, Any] | None = None,
        worker_python: Path | None = None,
    ) -> dict[str, Any]:
        """Persist `job.json`, claim optional GPU lock, and launch detached `worker.py`."""
        job_id = self._allocate_job_id(label)
        job_dir = self.jobs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        job_path = job_dir / 'job.json'
        stdout_log = job_dir / 'stdout.log'
        stderr_log = job_dir / 'stderr.log'
        work_cwd = Path(cwd) if cwd is not None else self.repo_root

        if use_gpu_lock:
            self._acquire_gpu_lock(job_id, kind)

        now_ts = time.time()
        job_meta: dict[str, Any] = {
            'job_id': job_id,
            'kind': kind,
            'label': label,
            'status': 'starting',
            'command': command,
            'cwd': str(work_cwd),
            'stdout_log': str(stdout_log),
            'stderr_log': str(stderr_log),
            'lock_path': str(self.lock_path) if use_gpu_lock else None,
            'use_gpu_lock': bool(use_gpu_lock),
            'worker_pid': None,
            'worker_create_time': None,
            'child_pid': None,
            'exit_code': None,
            'run_dir': None,
            'created_at': _utc_now_iso(),
            'created_ts': now_ts,
            'finished_at': None,
            'finished_ts': None,
            'metadata': metadata or {},
        }
        _atomic_write_json(job_path, job_meta)

        py = worker_python or self.rocm_python
        worker_cmd = [str(py), '-m', 'nano_voice_agent.mlops.worker', str(job_path)]
        env = build_rocm_env(extra_env)
        # Ensure `nano_voice_agent` package is importable even if `cwd` is outside `repo_root`.
        py_entries = [str(self.repo_root / 'src')] if (self.repo_root / 'src').is_dir() else []
        py_entries.append(str(self.repo_root))
        existing_pypath = env.get('PYTHONPATH', '')
        if existing_pypath:
            py_entries.append(existing_pypath)
        env['PYTHONPATH'] = os.pathsep.join(py_entries)
        # Provide a default metrics directory so one-off scripts log live telemetry automatically.
        env.setdefault('ETTIN_METRICS_DIR', str(self.runs_dir / job_id))

        try:
            proc = subprocess.Popen(
                worker_cmd,
                cwd=str(self.repo_root),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                **_detached_popen_kwargs(),
            )
            ctime = None
            if psutil is not None:
                try:
                    ctime = psutil.Process(proc.pid).create_time()
                except Exception:
                    pass
            job_meta['worker_pid'] = proc.pid
            job_meta['worker_create_time'] = ctime
            job_meta['status'] = 'running'
            _atomic_write_json(job_path, job_meta)
            if use_gpu_lock:
                self._bind_lock_pid(job_id, proc.pid, ctime)
        except BaseException:
            job_meta['status'] = 'failed'
            job_meta['finished_at'] = _utc_now_iso()
            job_meta['finished_ts'] = time.time()
            _atomic_write_json(job_path, job_meta)
            if use_gpu_lock:
                self._release_gpu_lock(job_id)
            raise

        return job_meta

    def _refresh_job(self, job_path: Path) -> dict[str, Any]:
        """Load `job.json` and reconcile status if the worker process died unexpectedly."""
        meta = json.loads(job_path.read_text(encoding='utf-8'))
        if meta.get('status') in ('starting', 'running'):
            worker_alive = _is_pid_alive(meta.get('worker_pid'), meta.get('worker_create_time'))
            child_alive = _is_pid_alive(meta.get('child_pid'))
            if not worker_alive and not child_alive:
                # Re-read once in case worker just finished writing final status.
                meta = json.loads(job_path.read_text(encoding='utf-8'))
                if meta.get('status') in ('starting', 'running'):
                    meta['status'] = 'failed'
                    meta['finished_at'] = _utc_now_iso()
                    meta['finished_ts'] = time.time()
                    _atomic_write_json(job_path, meta)
                    if meta.get('use_gpu_lock'):
                        self._release_gpu_lock(str(meta.get('job_id')))
        return meta

    # ── Public Service Operations ─────────────────────────────────────────────────

    def gpu_status(self) -> dict[str, Any]:
        """Return Radeon GPU telemetry, permanent ROCm env health, and active GPU lock state."""
        status = probe_gpu_status(python_exe=self.rocm_python)
        status['gpu_lock'] = self.get_gpu_lock()
        status['export_python'] = str(self.export_python)
        status['state_dir'] = str(self.state_dir)
        status['runs_dir'] = str(self.runs_dir)
        return status

    def list_presets(self) -> list[dict[str, Any]]:
        """Return Radeon-optimized training presets."""
        return list_presets()

    def benchmark_gpu(
        self,
        *,
        batch_size: int = 128,
        seq_len: int = 48,
        precision: str = 'bf16',
        steps: int = 12,
        warmup: int = 3,
        fused_adamw: bool = True,
        include_entity_bank: bool = True,
        aotriton: bool = True,
        allow_concurrent: bool = False,
    ) -> dict[str, Any]:
        """Run a live forward+backward+AdamW benchmark on the Radeon 890M GPU."""
        if not allow_concurrent:
            active = self.get_gpu_lock()
            if active is not None:
                raise RuntimeError(
                    f"GPU is busy with job {active.get('job_id')!r}; pass allow_concurrent=True to override."
                )
        return benchmark_radeon_gpu(
            batch_size=batch_size,
            seq_len=seq_len,
            precision=precision,
            steps=steps,
            warmup=warmup,
            fused_adamw=fused_adamw,
            include_entity_bank=include_entity_bank,
            aotriton=aotriton,
        )

    def start_training(
        self,
        *,
        model: str | None = None,
        preset: str | None = None,
        run_name: str | None = None,
        data: str | None = None,
        catalog: str | None = None,
        checkpoint_name: str | None = None,
        base: str | None = None,
        epochs: int | None = None,
        batch_size: int | None = None,
        grad_accum: int | None = None,
        lr: float | None = None,
        head_lr: float | None = None,
        precision: str | None = None,
        device: str | None = None,
        eval_batch_size: int | None = None,
        patience: int | None = None,
        boundary_neg_weight: float | None = None,
        val_evals_per_epoch: int | None = None,
        val_every: int | None = None,
        separate_synthetic: bool | None = None,
        no_wandb: bool | None = None,
        fused_adamw: bool | None = None,
        seed: int | None = None,
        threads: int | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Launch an optimized local Radeon GPU training job for (`agentic`, `cascade`, or `trigger`)."""
        overrides = {
            'epochs': epochs,
            'batch_size': batch_size,
            'grad_accum': grad_accum,
            'lr': lr,
            'head_lr': head_lr,
            'precision': precision,
            'device': device,
            'eval_batch_size': eval_batch_size,
            'patience': patience,
            'boundary_neg_weight': boundary_neg_weight,
            'val_evals_per_epoch': val_evals_per_epoch,
            'separate_synthetic': separate_synthetic,
            'no_wandb': no_wandb,
            'fused_adamw': fused_adamw,
        }
        cfg = resolve_training_settings(model=model, preset=preset, overrides=overrides)
        target_model = cfg['model']
        effective_run_name = run_name or f"{cfg['name']}-rocm"

        # Assemble `scripts/train.py --local` CLI flags from resolved preset + overrides.
        cmd: list[str] = [
            str(self.rocm_python),
            str(self.repo_root / 'scripts' / 'train.py'),
            '--local',
            '--model', target_model,
            '--device', str(cfg['device']),
            '--precision', str(cfg['precision']),
            '--run-name', effective_run_name,
            '--epochs', str(int(cfg['epochs'])),
            '--batch-size', str(int(cfg['batch_size'])),
            '--grad-accum', str(int(cfg['grad_accum'])),
            '--lr', str(float(cfg['lr'])),
            '--head-lr', str(float(cfg['head_lr'])),
            '--patience', str(int(cfg['patience'])),
            '--val-evals-per-epoch', str(int(cfg['val_evals_per_epoch'])),
        ]
        if cfg.get('eval_batch_size'):
            cmd.extend(['--eval-batch-size', str(int(cfg['eval_batch_size']))])
        if cfg.get('no_wandb', True):
            cmd.append('--no-wandb')
        if cfg.get('separate_synthetic'):
            cmd.append('--separate-synthetic')
        if cfg.get('fused_adamw') is False:
            cmd.append('--no-fused-adamw')
        if cfg['device'] == 'cpu' and cfg['precision'] == 'bf16':
            cmd.append('--cpu-bf16')
        if data:
            cmd.extend(['--data', str(data)])
        if catalog:
            cmd.extend(['--catalog', str(catalog)])
        elif target_model in ('agentic', 'cascade'):
            cmd.extend(['--catalog', str(self.repo_root / CATALOG_PATH)])
        if checkpoint_name:
            cmd.extend(['--checkpoint-name', str(checkpoint_name)])
        if base:
            cmd.extend(['--base', str(base)])
        if val_every is not None and val_every >= 0:
            cmd.extend(['--val-every', str(int(val_every))])
        if seed is not None and seed >= 0:
            cmd.extend(['--seed', str(int(seed))])
        if threads is not None and threads > 0:
            cmd.extend(['--threads', str(int(threads))])

        use_gpu_lock = cfg['device'] != 'cpu'
        job = self._spawn_detached_job(
            kind='train',
            label=effective_run_name,
            command=cmd,
            cwd=self.repo_root,
            extra_env=extra_env,
            use_gpu_lock=use_gpu_lock,
            metadata={
                'model': target_model,
                'preset': cfg['name'],
                'run_name': effective_run_name,
                'settings': cfg,
                'data': data,
                'checkpoint_name': checkpoint_name,
            },
        )
        return job

    def run_custom_script(
        self,
        *,
        script_path: str,
        args: list[str] | None = None,
        cwd: str | None = None,
        label: str | None = None,
        extra_env: dict[str, str] | None = None,
        use_gpu_lock: bool = True,
        wait: bool = False,
        timeout_sec: int = 300,
    ) -> dict[str, Any]:
        """Run an arbitrary Python script inside the permanent `venv-rocm` environment."""
        resolved_script = Path(script_path)
        if not resolved_script.is_absolute():
            resolved_script = (self.repo_root / resolved_script).resolve()
        if not resolved_script.is_file():
            raise FileNotFoundError(f'Script not found: {resolved_script}')

        work_cwd = Path(cwd).resolve() if cwd else self.repo_root
        cmd = [str(self.rocm_python), str(resolved_script), *[str(a) for a in (args or [])]]
        job_label = label or resolved_script.stem

        if wait:
            if use_gpu_lock:
                active = self.get_gpu_lock()
                if active is not None:
                    raise RuntimeError(f"GPU is busy with job {active.get('job_id')!r}.")
            env = build_rocm_env(extra_env)
            proc = subprocess.run(
                cmd,
                cwd=str(work_cwd),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            return {
                'kind': 'custom_script',
                'status': 'done' if proc.returncode == 0 else 'failed',
                'exit_code': proc.returncode,
                'command': cmd,
                'cwd': str(work_cwd),
                'stdout': proc.stdout[-8000:],
                'stderr': proc.stderr[-4000:],
            }

        return self._spawn_detached_job(
            kind='custom_script',
            label=job_label,
            command=cmd,
            cwd=work_cwd,
            extra_env=extra_env,
            use_gpu_lock=use_gpu_lock,
            metadata={'script_path': str(resolved_script), 'args': list(args or [])},
        )

    def evaluate_checkpoint(
        self,
        *,
        model: str = 'auto',
        checkpoint: str | None = None,
        exported_dir: str | None = None,
        data: str | None = None,
        catalog: str | None = None,
        device: str = 'cuda',
        batch_size: int = 0,
        max_queries: int = 0,
        threshold: float | None = None,
        separate_synthetic: bool = False,
        wait: bool = True,
        timeout_sec: int = 600,
    ) -> dict[str, Any]:
        """Evaluate an Ettin checkpoint (on Radeon GPU by default) or exported ONNX directory."""
        # Exported OpenVINO/ORT dirs need `venv` if OpenVINO isn't installed in `venv-rocm`.
        py = self.export_python if exported_dir else self.rocm_python
        cmd = [str(py), str(self.repo_root / 'scripts' / 'evaluate.py'), '--model', model, '--device', device]
        if checkpoint:
            cmd.extend(['--checkpoint', str(checkpoint)])
        if exported_dir:
            cmd.extend(['--exported-dir', str(exported_dir)])
        if data:
            cmd.extend(['--data', str(data)])
        if catalog:
            cmd.extend(['--catalog', str(catalog)])
        if batch_size > 0:
            cmd.extend(['--batch-size', str(int(batch_size))])
        if max_queries > 0:
            cmd.extend(['--max-queries', str(int(max_queries))])
        if threshold is not None:
            cmd.extend(['--threshold', str(float(threshold))])
        if separate_synthetic:
            cmd.append('--separate-synthetic')

        use_gpu_lock = (device != 'cpu') and (exported_dir is None)
        if wait:
            if use_gpu_lock:
                active = self.get_gpu_lock()
                if active is not None:
                    raise RuntimeError(f"GPU is busy with job {active.get('job_id')!r}.")
            proc = subprocess.run(
                cmd,
                cwd=str(self.repo_root),
                env=build_rocm_env(),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            parsed_metrics: dict[str, Any] | None = None
            try:
                parsed_metrics = json.loads(proc.stdout)
            except Exception:
                pass
            return {
                'kind': 'evaluate',
                'status': 'done' if proc.returncode == 0 else 'failed',
                'exit_code': proc.returncode,
                'command': cmd,
                'metrics': parsed_metrics,
                'stdout': proc.stdout[-8000:],
                'stderr': proc.stderr[-4000:],
            }

        return self._spawn_detached_job(
            kind='evaluate',
            label=f'eval-{model}',
            command=cmd,
            cwd=self.repo_root,
            use_gpu_lock=use_gpu_lock,
            worker_python=self.rocm_python,
            metadata={'model': model, 'checkpoint': checkpoint, 'device': device},
        )

    def export_model(
        self,
        *,
        model: str = 'cascade',
        checkpoint: str | None = None,
        out_dir: str | None = None,
        stream_threshold: float | None = None,
        turn_end_threshold: float | None = None,
        wait: bool = True,
        timeout_sec: int = 600,
    ) -> dict[str, Any]:
        """Export a trained Ettin checkpoint to ONNX + OpenVINO-verified artifacts."""
        cmd = [str(self.export_python), str(self.repo_root / 'scripts' / 'export_models.py'), '--model', model]
        if checkpoint:
            cmd.extend(['--checkpoint', str(checkpoint)])
        if out_dir:
            cmd.extend(['--out', str(out_dir)])
        if stream_threshold is not None:
            cmd.extend(['--stream-threshold', str(float(stream_threshold))])
        if turn_end_threshold is not None:
            cmd.extend(['--turn-end-threshold', str(float(turn_end_threshold))])

        if wait:
            proc = subprocess.run(
                cmd,
                cwd=str(self.repo_root),
                env=build_rocm_env(),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            return {
                'kind': 'export',
                'status': 'done' if proc.returncode == 0 else 'failed',
                'exit_code': proc.returncode,
                'command': cmd,
                'stdout': proc.stdout[-8000:],
                'stderr': proc.stderr[-4000:],
            }

        return self._spawn_detached_job(
            kind='export',
            label=f'export-{model}',
            command=cmd,
            cwd=self.repo_root,
            use_gpu_lock=False,
            worker_python=self.rocm_python,
            metadata={'model': model, 'checkpoint': checkpoint, 'out_dir': out_dir},
        )

    def list_jobs(self, *, limit: int = 20, status: str | None = None) -> list[dict[str, Any]]:
        """List recent service jobs sorted newest-first with reconciled live status."""
        if not self.jobs_dir.is_dir():
            return []
        jobs: list[dict[str, Any]] = []
        for entry in self.jobs_dir.iterdir():
            job_path = entry / 'job.json'
            if not job_path.is_file():
                continue
            try:
                meta = self._refresh_job(job_path)
            except Exception:
                continue
            if status and meta.get('status') != status:
                continue
            jobs.append(meta)
        jobs.sort(key=lambda j: (float(j.get('created_ts') or 0.0), str(j.get('job_id') or '')), reverse=True)
        return jobs[: max(1, int(limit))]

    def get_job_status(self, job_id: str, *, tail_lines: int = 40) -> dict[str, Any]:
        """Return detailed status, log tails, and linked `data/runs/` live metrics for `job_id`."""
        job_path = self.jobs_dir / job_id / 'job.json'
        if not job_path.is_file():
            raise FileNotFoundError(f'Unknown job_id {job_id!r}')
        meta = self._refresh_job(job_path)

        now = time.time()
        end_ts = float(meta['finished_ts']) if meta.get('finished_ts') else now
        start_ts = float(meta.get('created_ts') or now)
        result = dict(meta)
        result['elapsed_sec'] = round(max(0.0, end_ts - start_ts), 1)
        result['stdout_tail'] = _tail_text(Path(meta['stdout_log']), lines=tail_lines)
        result['stderr_tail'] = _tail_text(Path(meta['stderr_log']), lines=tail_lines)

        # Attach live metrics summary from linked `data/runs/<run_dir>` if present.
        run_dir_raw = meta.get('run_dir')
        if run_dir_raw:
            run_path = Path(run_dir_raw)
            if not run_path.is_absolute():
                run_path = self.repo_root / run_path
            if run_path.is_dir():
                loaded = _load_metric_run(run_path)
                rows = loaded.get('rows') or []
                result['run_meta'] = loaded.get('meta')
                result['latest_metrics'] = rows[-1] if rows else None
                result['logged_steps'] = len(rows)
        return result

    def stop_job(self, job_id: str) -> dict[str, Any]:
        """Gracefully terminate a running job (worker + child processes) and release the GPU lock."""
        job_path = self.jobs_dir / job_id / 'job.json'
        if not job_path.is_file():
            raise FileNotFoundError(f'Unknown job_id {job_id!r}')
        meta = self._refresh_job(job_path)

        # Mark 'stopped' first so the worker's finally block preserves stopped status.
        meta['status'] = 'stopped'
        _atomic_write_json(job_path, meta)

        killed_pids: list[int] = []
        pids_to_stop = [p for p in (meta.get('child_pid'), meta.get('worker_pid')) if p]
        if psutil is not None:
            procs: list[Any] = []
            for pid in pids_to_stop:
                try:
                    p = psutil.Process(int(pid))
                    procs.extend(p.children(recursive=True))
                    procs.append(p)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue

            # Deduplicate processes and terminate gracefully before forcing kill.
            seen: set[int] = set()
            unique_procs: list[Any] = []
            for p in procs:
                if p.pid not in seen:
                    seen.add(p.pid)
                    unique_procs.append(p)

            for p in unique_procs:
                try:
                    p.terminate()
                    killed_pids.append(p.pid)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            _, alive = psutil.wait_procs(unique_procs, timeout=5.0)
            for p in alive:
                try:
                    p.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        else:
            for pid in pids_to_stop:
                try:
                    if os.name == 'nt':
                        subprocess.run(
                            ['taskkill', '/PID', str(int(pid)), '/T', '/F'],
                            capture_output=True,
                            timeout=10,
                        )
                    else:
                        os.kill(int(pid), signal.SIGTERM)
                    killed_pids.append(int(pid))
                except Exception:
                    pass
            # Wait briefly so OS releases open log handles before callers inspect or clean up files.
            deadline = time.time() + 3.0
            while time.time() < deadline and any(_is_pid_alive(p) for p in killed_pids):
                time.sleep(0.05)

        meta['status'] = 'stopped'
        meta['finished_at'] = _utc_now_iso()
        meta['finished_ts'] = time.time()
        _atomic_write_json(job_path, meta)
        if meta.get('use_gpu_lock'):
            self._release_gpu_lock(job_id)

        return {'job_id': job_id, 'status': 'stopped', 'terminated_pids': killed_pids}

    # ── Live Training Run Metrics (`data/runs/`) ──────────────────────────────────

    def list_runs(self, *, limit: int = 20) -> list[dict[str, Any]]:
        """List local training runs from `data/runs/` sorted newest-first."""
        return _list_metric_runs(self.runs_dir)[: max(1, int(limit))]

    def get_run_metrics(self, run_id: str, *, tail_rows: int = 30) -> dict[str, Any]:
        """Return metadata, best validation checkpoint step, and recent metric rows for `run_id`."""
        run_dir = self.runs_dir / run_id
        if not run_dir.is_dir():
            raise FileNotFoundError(f'Unknown run_id {run_id!r} under {self.runs_dir}')
        loaded = _load_metric_run(run_dir)
        rows = loaded['rows']

        # Identify best validation loss row across the full history.
        best_val_row: dict[str, Any] | None = None
        best_val_loss = float('inf')
        for row in rows:
            vloss = row.get('metrics', {}).get('val/loss')
            if isinstance(vloss, (int, float)) and vloss < best_val_loss:
                best_val_loss = float(vloss)
                best_val_row = row

        return {
            'meta': loaded['meta'],
            'total_rows': len(rows),
            'latest_row': rows[-1] if rows else None,
            'best_val_row': best_val_row,
            'recent_rows': rows[-max(1, int(tail_rows)) :] if rows else [],
        }
