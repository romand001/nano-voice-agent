"""Radeon 890M (`gfx1150`) optimized training presets and settings resolution."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class TrainingPreset:
    """Named bundle of hardware-tuned training hyperparameters for Radeon 890M (`gfx1150`)."""

    name: str
    model: str
    description: str
    epochs: int
    batch_size: int
    grad_accum: int
    lr: float
    head_lr: float
    precision: str = 'bf16'
    eval_batch_size: int = 256
    patience: int = 5
    boundary_neg_weight: float = 1.5
    val_evals_per_epoch: int = 2
    separate_synthetic: bool = False
    no_wandb: bool = True
    device: str = 'cuda'
    fused_adamw: bool = True


# Tuned against Radeon 890M (gfx1150, 46.8 GB UMA, ROCm 10.2.0 + fused AdamW):
# - cascade entity/action (32M) @ bsz=32-64 bf16 trains in ~2-4 min on demo datasets.
# - agentic stepper/set_state/speak_state trains in ~3-6 min on demo datasets.
PRESETS: dict[str, TrainingPreset] = {
    'cascade_full': TrainingPreset(
        name='cascade_full',
        model='cascade',
        description='Production 3-Stage Cascade (32M EntitySelector + Reranker + 32M ActionSelector) run.',
        epochs=14,
        batch_size=48,
        grad_accum=1,
        lr=4.0e-5,
        head_lr=5.0e-4,
        precision='bf16',
        eval_batch_size=128,
        patience=5,
        val_evals_per_epoch=2,
    ),
    'cascade_fast': TrainingPreset(
        name='cascade_fast',
        model='cascade',
        description='Fast 3-Stage Cascade iteration run (6 epochs, BF16).',
        epochs=6,
        batch_size=64,
        grad_accum=1,
        lr=5.0e-5,
        head_lr=6.0e-4,
        precision='bf16',
        eval_batch_size=128,
        patience=3,
        val_evals_per_epoch=1,
    ),
    'cascade_debug': TrainingPreset(
        name='cascade_debug',
        model='cascade',
        description='Single-epoch smoke test to validate Cascade dataset, checkpointing, and GPU health.',
        epochs=1,
        batch_size=32,
        grad_accum=1,
        lr=4.0e-5,
        head_lr=5.0e-4,
        precision='bf16',
        eval_batch_size=64,
        patience=0,
        val_evals_per_epoch=1,
    ),
    'agentic_full': TrainingPreset(
        name='agentic_full',
        model='agentic',
        description='Production Agentic Loop (StepPlanner + ParamSelector + ReadoutSelector) run.',
        epochs=12,
        batch_size=24,
        grad_accum=1,
        lr=4.0e-5,
        head_lr=5.0e-4,
        precision='bf16',
        eval_batch_size=64,
        patience=5,
        val_evals_per_epoch=2,
    ),
    'agentic_fast': TrainingPreset(
        name='agentic_fast',
        model='agentic',
        description='Fast Agentic Loop iteration run (5 epochs, BF16).',
        epochs=5,
        batch_size=32,
        grad_accum=1,
        lr=5.0e-5,
        head_lr=6.0e-4,
        precision='bf16',
        eval_batch_size=64,
        patience=3,
        val_evals_per_epoch=1,
    ),
    'trigger_full': TrainingPreset(
        name='trigger_full',
        model='trigger',
        description='Stage 1 TriggerGate 5-class streaming classifier run (17M/32M, BF16).',
        epochs=8,
        batch_size=128,
        grad_accum=1,
        lr=1.0e-4,
        head_lr=3.0e-4,
        precision='bf16',
        eval_batch_size=256,
        patience=4,
        val_evals_per_epoch=2,
    ),
}

DEFAULT_PRESET_FOR_MODEL: dict[str, str] = {
    'cascade': 'cascade_full',
    'agentic': 'agentic_full',
    'trigger': 'trigger_full',
}


def list_presets() -> list[dict[str, Any]]:
    """Return all training presets as JSON-serializable dictionaries."""
    return [asdict(preset) for preset in PRESETS.values()]


def resolve_training_settings(
    *,
    model: str | None = None,
    preset: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge a named preset (or model default preset) with explicit user overrides and validate."""
    # Determine preset from explicit name or model default.
    if preset:
        if preset not in PRESETS:
            raise ValueError(f'Unknown preset {preset!r}; available: {sorted(PRESETS)}')
        base_preset = PRESETS[preset]
    else:
        target_model = (model or 'agentic').strip().lower()
        default_name = DEFAULT_PRESET_FOR_MODEL.get(target_model)
        if not default_name:
            raise ValueError(f'Unknown model {model!r}; expected agentic, cascade, or trigger')
        base_preset = PRESETS[default_name]

    settings = asdict(base_preset)
    if model:
        settings['model'] = model.strip().lower()
    if settings['model'] not in ('agentic', 'cascade', 'trigger'):
        raise ValueError(f"Unsupported model {settings['model']!r}")

    # Apply non-None overrides cleanly.
    for key, val in (overrides or {}).items():
        if val is not None:
            settings[key] = val

    # Validate key numeric & enum bounds before spawning a GPU worker.
    if int(settings['epochs']) < 1:
        raise ValueError('epochs must be >= 1')
    if int(settings['batch_size']) < 1:
        raise ValueError('batch_size must be >= 1')
    if int(settings['grad_accum']) < 1:
        raise ValueError('grad_accum must be >= 1')
    if settings['precision'] not in ('auto', 'bf16', 'fp16', 'fp32'):
        raise ValueError(f"precision must be auto|bf16|fp16|fp32, got {settings['precision']!r}")
    if settings['device'] not in ('auto', 'cuda', 'cpu'):
        raise ValueError(f"device must be auto|cuda|cpu, got {settings['device']!r}")
    return settings
