"""Shared training utilities for `ettin-harness` and `ettin-cmd-trigger`."""

from __future__ import annotations

import contextlib
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import torch

from nano_voice_agent.training.common.metrics_log import CompositeRunLogger, LocalMetricsLogger
from nano_voice_agent.config import RUNS_DIR, SEED, WARMUP_FRACTION


def student_device(student: torch.nn.Module) -> torch.device:
    """Return the device holding `student`'s head or first parameter."""
    head = getattr(student, 'head', None)
    if head is not None and hasattr(head, 'weight'):
        return head.weight.device
    param = next(student.parameters(), None) if hasattr(student, 'parameters') else None
    return param.device if param is not None else torch.device('cpu')


def is_rocm_available() -> bool:
    """Return True when PyTorch is running with an active AMD ROCm/HIP GPU backend."""
    return bool(torch.cuda.is_available() and getattr(torch.version, 'hip', None))


def resolve_device(device: str | None = None) -> str:
    """Resolve `'auto'`, `None`, `'cuda'`, or `'cpu'` into a concrete device string."""
    if not device or device == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return device


def normalize_precision(
    precision: str | None,
    device: torch.device,
    *,
    cpu_bf16: bool = False,
) -> str:
    """Resolve `'auto'`, `'bf16'`, `'fp16'`, or `'fp32'` for `device`."""
    mode = (precision or 'auto').strip().lower()
    if mode not in ('auto', 'bf16', 'fp16', 'fp32'):
        raise ValueError(f'Unknown precision {precision!r}; expected auto, bf16, fp16, or fp32')
    if mode == 'auto':
        if device.type == 'cuda':
            return 'bf16' if torch.cuda.is_bf16_supported() else 'fp16'
        return 'bf16' if cpu_bf16 else 'fp32'
    if device.type == 'cpu' and mode == 'fp16':
        return 'bf16' if cpu_bf16 else 'fp32'
    return mode


def configure_cpu_threads(threads: int | None) -> None:
    """Configure PyTorch intra-op CPU threads (and single inter-op thread) when specified."""
    if threads is not None and threads > 0:
        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass


def autocast_context(device: torch.device, *, cpu_bf16: bool = False, precision: str = 'auto'):
    """Return an autocast context for CUDA/ROCm (`bf16`/`fp16`/`fp32`) or CPU (`bf16`/`fp32`)."""
    mode = normalize_precision(precision, device, cpu_bf16=cpu_bf16)
    if device.type == 'cuda':
        if mode == 'bf16':
            return torch.amp.autocast('cuda', dtype=torch.bfloat16)
        if mode == 'fp16':
            return torch.amp.autocast('cuda', dtype=torch.float16)
        return contextlib.nullcontext()
    if device.type == 'cpu' and mode == 'bf16':
        return torch.amp.autocast('cpu', dtype=torch.bfloat16)
    return contextlib.nullcontext()


def make_grad_scaler(device: torch.device, *, precision: str = 'auto') -> torch.amp.GradScaler:
    """Create a CUDA/ROCm GradScaler enabled only when training in FP16."""
    mode = normalize_precision(precision, device)
    return torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda' and mode == 'fp16'))


def make_adamw(
    params: Any,
    *,
    lr: float | None = None,
    weight_decay: float | None = None,
    device: torch.device | str | None = None,
    fused: bool | None = None,
) -> torch.optim.AdamW:
    """Create AdamW, enabling fused GPU kernels on CUDA/ROCm by default with safe fallback."""
    kwargs: dict[str, Any] = {}
    if lr is not None:
        kwargs['lr'] = lr
    if weight_decay is not None:
        kwargs['weight_decay'] = weight_decay
    dev_str = str(device) if device is not None else ''
    use_fused = dev_str.startswith('cuda') if fused is None else bool(fused)
    if use_fused:
        try:
            return torch.optim.AdamW(params, fused=True, **kwargs)
        except (RuntimeError, TypeError, ValueError):
            pass
    return torch.optim.AdamW(params, **kwargs)


def seed_everything(seed: int = SEED) -> None:
    """Seed torch RNG and enable high-precision / TF32 matmul on CUDA/ROCm when available."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.set_float32_matmul_precision('high')
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        except Exception:
            pass


def save_checkpoint(state_dict: dict[str, Any], path: Path) -> None:
    """Atomically write `state_dict` to `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(
        mode='wb',
        dir=path.parent,
        prefix=f'.{path.name}.',
        suffix='.tmp',
        delete=False,
    )
    tmp_path = Path(tmp.name)
    try:
        with tmp:
            torch.save(state_dict, tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def make_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_fraction: float = WARMUP_FRACTION,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Build linear-warmup + cosine-decay LR schedule."""
    warmup_steps = round(total_steps * warmup_fraction) if total_steps > 1 else 0

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return (current_step + 1) / warmup_steps
        decay_steps = max(1, total_steps - warmup_steps)
        progress = min(1.0, (current_step - warmup_steps) / decay_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def build_differential_param_groups(
    backbone: torch.nn.Module,
    head: torch.nn.Module,
    *,
    lr: float,
    head_lr: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Separate backbone and classification head learning rates while decaying weights cleanly."""
    no_decay_terms = ('bias', 'LayerNorm', 'layer_norm', 'norm')
    backbone_decay, backbone_no_decay = [], []
    for name, param in backbone.named_parameters():
        if not param.requires_grad:
            continue
        if any(term in name for term in no_decay_terms):
            backbone_no_decay.append(param)
        else:
            backbone_decay.append(param)
    head_params = [p for p in head.parameters() if p.requires_grad]
    groups: list[dict[str, Any]] = []
    if backbone_decay:
        groups.append({'params': backbone_decay, 'lr': lr, 'weight_decay': weight_decay})
    if backbone_no_decay:
        groups.append({'params': backbone_no_decay, 'lr': lr, 'weight_decay': 0.0})
    if head_params:
        groups.append({'params': head_params, 'lr': head_lr, 'weight_decay': 0.0})
    return groups


def init_wandb(
    project: str | None,
    *,
    run_name: str | None = None,
    config: dict[str, Any] | None = None,
):
    """Initialize a W&B run when `project` is provided, returning `None` when disabled."""
    if not project or os.environ.get('WANDB_MODE') == 'disabled':
        return None
    import wandb

    return wandb.init(project=project, name=run_name, config=config)


def finish_wandb(run: Any) -> None:
    """Finish an active W&B run if present."""
    if run is not None:
        run.finish()


def init_run_logger(
    wandb_project: str | None,
    *,
    run_name: str | None = None,
    config: dict[str, Any] | None = None,
    metrics_dir: Path | None = RUNS_DIR,
) -> CompositeRunLogger | None:
    """Initialize local JSONL metrics logging plus optional W&B under a unified interface."""
    local_logger = (
        LocalMetricsLogger.from_runs_dir(metrics_dir, run_name=run_name, config=config)
        if metrics_dir is not None
        else None
    )
    wandb_run = init_wandb(wandb_project, run_name=run_name, config=config)
    if local_logger is None and wandb_run is None:
        return None
    if local_logger is not None:
        print(f'Local metrics log: {local_logger.run_dir}', flush=True)
    return CompositeRunLogger(local_logger, wandb_run)


def finish_run_logger(run: Any, *, status: str = 'done') -> None:
    """Finish a `CompositeRunLogger`, `LocalMetricsLogger`, or W&B run if present."""
    if run is None:
        return
    if isinstance(run, (CompositeRunLogger, LocalMetricsLogger)):
        run.finish(status=status)
    else:
        run.finish()
