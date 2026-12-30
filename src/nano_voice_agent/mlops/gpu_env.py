"""Portable GPU/CPU training environment detection, subprocess env helpers, and live benchmarks (CUDA, ROCm, MPS, CPU)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from nano_voice_agent.config import REPO_ROOT

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

DEFAULT_TRAIN_ENV: dict[str, str] = {
    'PYTHONUNBUFFERED': '1',
    'TOKENIZERS_PARALLELISM': 'true',
    'HF_HUB_DISABLE_PROGRESS_BARS': '1',
}


def _venv_python(venv_dir: Path) -> Path | None:
    """Resolve the Python executable inside a virtual environment on Windows or POSIX."""
    for rel in (Path('Scripts') / 'python.exe', Path('bin') / 'python'):
        cand = venv_dir / rel
        if cand.is_file():
            return cand
    return None


def resolve_rocm_python() -> Path:
    """Resolve the preferred GPU training Python executable (env override, `venv-rocm`, `.venv`, or `sys.executable`)."""
    override = (os.getenv('NVA_TRAIN_PYTHON') or '').strip()
    if override and Path(override).is_file():
        return Path(override)
    for name in ('venv-rocm', '.venv', 'venv'):
        found = _venv_python(REPO_ROOT / name)
        if found is not None:
            return found
    return Path(sys.executable)


def resolve_export_python() -> Path:
    """Resolve the ONNX/OpenVINO export Python executable (env override, `venv`, `.venv`, or `sys.executable`)."""
    override = (os.getenv('NVA_EXPORT_PYTHON') or '').strip()
    if override and Path(override).is_file():
        return Path(override)
    for name in ('venv', '.venv'):
        found = _venv_python(REPO_ROOT / name)
        if found is not None:
            return found
    return resolve_rocm_python()


def build_rocm_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build a portable subprocess environment for GPU/CPU training (enabling AOTriton automatically on ROCm)."""
    env = dict(os.environ)
    for k, v in DEFAULT_TRAIN_ENV.items():
        env.setdefault(k, v)
    # Enable experimental AOTriton SDPA on ROCm without forcing an eager `import torch` inside lightweight servers.
    torch_mod = sys.modules.get('torch')
    if torch_mod is not None and getattr(getattr(torch_mod, 'version', None), 'hip', None):
        env.setdefault('TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL', '1')
    elif 'venv-rocm' in str(resolve_rocm_python()).lower():
        env.setdefault('TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL', '1')
    if extra_env:
        for k, v in extra_env.items():
            env[str(k)] = str(v)
    return env


def _detect_accelerator(torch_mod: Any) -> str:
    """Return active PyTorch accelerator label: `'rocm'`, `'cuda'`, `'mps'`, or `'cpu'`."""
    if torch_mod.cuda.is_available():
        return 'rocm' if getattr(torch_mod.version, 'hip', None) else 'cuda'
    if hasattr(torch_mod.backends, 'mps') and torch_mod.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def _probe_in_process() -> dict[str, Any]:
    """Collect PyTorch accelerator and host memory telemetry inside the current interpreter."""
    import torch

    accel = _detect_accelerator(torch)
    info: dict[str, Any] = {
        'python_executable': sys.executable,
        'python_version': sys.version.split()[0],
        'torch_version': torch.__version__,
        'accelerator': accel,
        'cuda_version': getattr(torch.version, 'cuda', None),
        'rocm_hip_version': getattr(torch.version, 'hip', None),
        'cuda_available': bool(torch.cuda.is_available()),
        'rocm_available': accel == 'rocm',
        'mps_available': accel == 'mps',
        'device_count': int(torch.cuda.device_count()) if torch.cuda.is_available() else (1 if accel == 'mps' else 0),
        'devices': [],
    }
    if psutil is not None:
        vm = psutil.virtual_memory()
        info['host_ram_total_gb'] = round(vm.total / 1e9, 2)
        info['host_ram_available_gb'] = round(vm.available / 1e9, 2)
        info['host_ram_percent'] = float(vm.percent)
    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            free_b, total_b = torch.cuda.mem_get_info(idx)
            info['devices'].append({
                'index': idx,
                'name': props.name,
                'arch': getattr(props, 'gcnArchName', None) or f'sm_{props.major}{props.minor}',
                'compute_units': int(props.multi_processor_count),
                'vram_total_gb': round(total_b / 1e9, 2),
                'vram_free_gb': round(free_b / 1e9, 2),
                'bf16_supported': bool(torch.cuda.is_bf16_supported()),
            })
    return info


def probe_gpu_status(
    *,
    python_exe: Path | None = None,
    timeout_sec: int = 30,
    prefer_subprocess: bool = False,
) -> dict[str, Any]:
    """Probe accelerator health in-process or in an isolated subprocess (keeping server RAM minimal)."""
    exe = Path(python_exe) if python_exe is not None else resolve_rocm_python()
    use_subproc = bool(prefer_subprocess or os.getenv('NVA_SUBPROCESS_GPU_PROBE') == '1')
    if not use_subproc and exe.resolve() == Path(sys.executable).resolve():
        try:
            return _probe_in_process()
        except Exception as exc:
            return {'error': str(exc), 'cuda_available': False, 'accelerator': 'cpu'}
    # Avoid invoking windowless `pythonw.exe` when capturing stdout from a probe subprocess.
    if exe.name.lower() == 'pythonw.exe':
        cand = exe.with_name('python.exe')
        if cand.is_file():
            exe = cand
    code = (
        'import json; '
        'from nano_voice_agent.mlops.gpu_env import _probe_in_process; '
        'print(json.dumps(_probe_in_process()))'
    )
    env = build_rocm_env()
    src_dir = REPO_ROOT / 'src'
    if src_dir.is_dir():
        existing = env.get('PYTHONPATH', '')
        env['PYTHONPATH'] = f'{src_dir}{os.pathsep}{existing}' if existing else str(src_dir)
    kwargs: dict[str, Any] = {}
    if os.name == 'nt':
        kwargs['creationflags'] = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    proc = subprocess.run(
        [str(exe), '-c', code],
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        env=env,
        **kwargs,
    )
    if proc.returncode != 0:
        return {
            'error': (proc.stderr or proc.stdout).strip() or f'exit {proc.returncode}',
            'cuda_available': False,
            'accelerator': 'cpu',
        }
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _run_benchmark_in_process(
    *,
    batch_size: int = 64,
    seq_len: int = 48,
    precision: str = 'bf16',
    steps: int = 10,
    warmup: int = 3,
    fused_adamw: bool = True,
    base_model: str = 'jhu-clsp/ettin-encoder-17m',
) -> dict[str, Any]:
    """Benchmark TriggerGateStudent forward + backward + optimizer throughput on the active device."""
    import torch
    from nano_voice_agent.training.trigger.model import TriggerGateStudent

    accel = _detect_accelerator(torch)
    device = torch.device('cuda' if accel in ('cuda', 'rocm') else ('mps' if accel == 'mps' else 'cpu'))
    model = TriggerGateStudent(base=base_model).to(device)
    model.train()

    use_fused = bool(fused_adamw and device.type == 'cuda')
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=use_fused)
    amp_dtype = torch.bfloat16 if precision == 'bf16' else (torch.float16 if precision == 'fp16' else None)

    vocab_size = getattr(model.backbone.config, 'vocab_size', 50368)
    ids = torch.randint(1, min(vocab_size, 30000), (batch_size, seq_len), device=device)
    mask = torch.ones((batch_size, seq_len), dtype=torch.long, device=device)

    def _step() -> None:
        opt.zero_grad(set_to_none=True)
        if amp_dtype is not None and device.type == 'cuda':
            with torch.amp.autocast(device_type='cuda', dtype=amp_dtype):
                gate_logits = model(ids, mask)
                loss = gate_logits.float().square().mean()
        else:
            gate_logits = model(ids, mask)
            loss = gate_logits.square().mean()
        loss.backward()
        opt.step()

    for _ in range(max(1, warmup)):
        _step()
    if device.type == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    for _ in range(max(1, steps)):
        _step()
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elapsed = max(1e-6, time.perf_counter() - t0)

    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / 1e9, 3) if device.type == 'cuda' else 0.0
    )
    return {
        'accelerator': accel,
        'device': str(device),
        'base_model': base_model,
        'batch_size': batch_size,
        'seq_len': seq_len,
        'precision': precision,
        'steps': steps,
        'elapsed_sec': round(elapsed, 4),
        'step_ms': round((elapsed / steps) * 1000.0, 2),
        'examples_per_sec': round((batch_size * steps) / elapsed, 1),
        'peak_vram_gb': peak_vram_gb,
    }


def benchmark_gpu(
    *,
    batch_size: int = 64,
    seq_len: int = 48,
    precision: str = 'bf16',
    steps: int = 10,
    warmup: int = 3,
    fused_adamw: bool = True,
    include_entity_bank: bool = True,
    aotriton: bool = True,
    python_exe: Path | None = None,
) -> dict[str, Any]:
    """Run a live `TriggerGateStudent` throughput benchmark on the active accelerator."""
    del include_entity_bank
    exe = Path(python_exe) if python_exe is not None else resolve_rocm_python()
    if exe.resolve() == Path(sys.executable).resolve():
        return _run_benchmark_in_process(
            batch_size=batch_size,
            seq_len=seq_len,
            precision=precision,
            steps=steps,
            warmup=warmup,
            fused_adamw=fused_adamw,
        )
    extra = {'TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL': '1' if aotriton else '0'}
    code = (
        'import json; '
        'from nano_voice_agent.mlops.gpu_env import _run_benchmark_in_process; '
        f'print(json.dumps(_run_benchmark_in_process(batch_size={batch_size!r}, seq_len={seq_len!r}, '
        f'precision={precision!r}, steps={steps!r}, warmup={warmup!r}, fused_adamw={fused_adamw!r})))'
    )
    proc = subprocess.run(
        [str(exe), '-c', code],
        capture_output=True,
        text=True,
        timeout=300,
        env=build_rocm_env(extra),
    )
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout).strip() or f'Benchmark failed with exit {proc.returncode}')
    return json.loads(proc.stdout.strip().splitlines()[-1])


# Preserve backward-compatible name for callers expecting `benchmark_radeon_gpu`.
benchmark_radeon_gpu = benchmark_gpu
