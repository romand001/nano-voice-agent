"""Training loop for Model 1 (`TriggerGateStudent`) with length-bucketed batching and 5-class calibration."""

from __future__ import annotations

import contextlib
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from nano_voice_agent.training.common.dataset import split_turns
from nano_voice_agent.training.common.metrics_log import _atomic_write_json
from nano_voice_agent.training.common.train_utils import (
    autocast_context,
    configure_cpu_threads,
    finish_run_logger,
    init_run_logger,
    make_adamw,
    make_grad_scaler,
    make_scheduler,
    resolve_device,
    save_checkpoint,
    seed_everything,
    student_device,
)
from nano_voice_agent.config import MAX_GRAD_NORM, RUNS_DIR, SEED, WANDB_PROJECT
from nano_voice_agent.training.trigger.augment import SINGLE_WORD_STT_CONFUSIONS
from nano_voice_agent.training.trigger.evaluate import (
    CHITCHAT_CATEGORIES,
    DEFAULT_MAX_FALSE_EARLY_DROP_RATE,
    compute_trigger_metrics,
    sweep_trigger_thresholds,
)
from nano_voice_agent.training.trigger.model import (
    DEFAULT_ACCIDENTAL_STREAM_THRESHOLD,
    DEFAULT_STREAM_THRESHOLD,
    DEFAULT_TURN_END_THRESHOLD,
    GATE_LABELS,
    GATE_TO_ID,
    MIN_ACCIDENTAL_WORDS,
    TRIGGER_BASE,
    TRIGGER_MAX_TOKENS,
    TriggerGateStudent,
)

TRIGGER_EPOCHS = 8
TRIGGER_BATCH_SIZE = 128
TRIGGER_GRAD_ACCUM = 1
TRIGGER_LR = 6.5e-5
TRIGGER_HEAD_LR = 2.5e-4
TRIGGER_LABEL_SMOOTHING = 0.02
TRIGGER_LLRD = 0.92
TRIGGER_WEIGHT_DECAY = 0.015
TRIGGER_WARMUP_FRACTION = 0.08
TRIGGER_PATIENCE = 5
TRIGGER_BOUNDARY_NEG_WEIGHT = 1.8
TRIGGER_CHITCHAT_NEG_WEIGHT = 1.8
TRIGGER_ACCIDENTAL_WEIGHT = 1.6
TRIGGER_EXECUTE_PREV_WEIGHT = 2.4
TRIGGER_CONVERSATION_WEIGHT = 2.3
TRIGGER_EMA_DECAY = 0.995
TRIGGER_DROPOUT = 0.12
TRIGGER_CONSISTENCY_ALPHA = 0.25
TURN_END_VALID_SOFT_WAIT = 0.75
TURN_END_VALID_SOFT_EXEC = 0.25

_ENCODER_LAYER_RE = re.compile(r'(?:^|\.)layers?\.(\d+)\.')
_NO_DECAY_TERMS: tuple[str, ...] = ('bias', 'LayerNorm', 'layer_norm', 'norm', 'embeddings')
_TRIG_CONT_MARKER = 'User continues the command as such:'
_TRIG_PUNCT_RE = re.compile(r"[,.;:!?'\"’]")
_TRIG_SAFE_FILLERS: tuple[str, ...] = ('please', 'hey', 'uh', 'um')


def _online_jitter_trigger_state(state: str, *, gate_id: int, rng: random.Random) -> str:
    """Apply fast, label-preserving STT/casing/filler jitter to the active utterance of a Trigger Gate state."""
    text = str(state or '')
    if not text:
        return text
    if _TRIG_CONT_MARKER in text:
        prefix, active = text.rsplit(_TRIG_CONT_MARKER, 1)
        has_hist = True
        active = active.strip()
    else:
        prefix, active = '', text.strip()
        has_hist = False

    words = active.split()
    if not words:
        return text

    # Safe STT homophone swap (never mutate the final clause-joiner word on `execute_prev`).
    if rng.random() < 0.30:
        max_idx = len(words) - 1 if gate_id == 2 else len(words)
        cands = [
            i for i in range(max_idx)
            if words[i].lower().strip(".,!?;:'\"") in SINGLE_WORD_STT_CONFUSIONS
        ]
        if cands:
            idx = rng.choice(cands)
            key = words[idx].lower().strip(".,!?;:'\"")
            rep = rng.choice(SINGLE_WORD_STT_CONFUSIONS[key])
            words = [*words[:idx], *rep, *words[idx + 1 :]]

    # Leading polite/hesitation filler only on complete non-history `execute_now`/`conversation` rows.
    if not has_hist and gate_id in (1, 3) and len(words) >= 2 and rng.random() < 0.18:
        filler = rng.choice(_TRIG_SAFE_FILLERS)
        if words[0].lower() != filler:
            words = [filler, *words]

    # Mid-utterance hesitation (`uh`/`um`) strictly inside [1 .. len-2] on longer complete rows.
    if gate_id in (1, 3) and len(words) >= 4 and rng.random() < 0.15:
        pos = rng.randint(1, len(words) - 2)
        words = [*words[:pos], rng.choice(('uh', 'um')), *words[pos:]]

    # Casing and punctuation jitter.
    if rng.random() < 0.50:
        words = [w.lower() for w in words]
    if rng.random() < 0.50:
        words = [(_TRIG_PUNCT_RE.sub('', w) or w) for w in words]

    out_active = ' '.join(words)
    return f'{prefix}{_TRIG_CONT_MARKER}\n{out_active}' if has_hist else out_active


def _trigger_consistency_kl(logits1: torch.Tensor, logits2: torch.Tensor) -> torch.Tensor:
    """Compute symmetric KL consistency between clean and noisy 5-class Trigger Gate logits."""
    lp1 = F.log_softmax(logits1.float(), dim=-1)
    lp2 = F.log_softmax(logits2.float(), dim=-1)
    p1 = lp1.exp()
    p2 = lp2.exp()
    kl12 = (p1 * (lp1 - lp2)).sum(dim=-1)
    kl21 = (p2 * (lp2 - lp1)).sum(dim=-1)
    return (0.5 * (kl12 + kl21)).mean()


class _TriggerEMA:
    """Exponential Moving Average of trigger weights with fused `_foreach_lerp_` updates."""

    def __init__(self, model: torch.nn.Module, decay: float = TRIGGER_EMA_DECAY) -> None:
        self.decay = float(decay)
        self.steps = 0
        self.shadow: dict[str, torch.Tensor] = {}
        self._shadow_refs: list[torch.Tensor] = []
        self._param_refs: list[torch.Tensor] = []
        for name, param in model.named_parameters():
            if param.is_floating_point():
                sh = param.detach().float().clone()
                self.shadow[name] = sh
                self._shadow_refs.append(sh)
                self._param_refs.append(param.detach())
        for name, buf in model.named_buffers():
            if buf.is_floating_point() and name not in self.shadow:
                sh = buf.detach().float().clone()
                self.shadow[name] = sh
                self._shadow_refs.append(sh)
                self._param_refs.append(buf.detach())

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        """Update EMA shadow weights after one optimizer step."""
        self.steps += 1
        d = min(self.decay, (1.0 + self.steps) / (10.0 + self.steps))
        one_m_d = 1.0 - d
        if (
            self._shadow_refs
            and self._shadow_refs[0].dtype == self._param_refs[0].dtype
            and self._shadow_refs[0].device == self._param_refs[0].device
        ):
            torch._foreach_lerp_(self._shadow_refs, self._param_refs, one_m_d)
            return
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=one_m_d)

    @contextlib.contextmanager
    def apply_to(self, model: torch.nn.Module):
        """Temporarily swap EMA shadow weights into `model` for validation or checkpoint saving."""
        backup: dict[str, torch.Tensor] = {}
        state = model.state_dict()
        with torch.no_grad():
            for k, s_val in self.shadow.items():
                if k in state:
                    backup[k] = state[k].detach().clone()
                    state[k].copy_(s_val.to(dtype=state[k].dtype, device=state[k].device))
        try:
            yield
        finally:
            with torch.no_grad():
                for k, orig in backup.items():
                    state[k].copy_(orig)


class _TriggerProgressWriter:
    """Throttled atomic `progress.json` writer for live Trigger Gate epoch and stage progress."""

    def __init__(self, progress_path: Path | None, *, epochs: int, min_interval_sec: float = 1.5) -> None:
        self.progress_path = progress_path
        self.epochs = max(1, int(epochs))
        self.min_interval_sec = float(min_interval_sec)
        self.stage_started_ts = time.time()
        self._epoch: int | None = None
        self._epoch_started_ts = self.stage_started_ts
        self._epoch_durations: list[float] = []
        self._last_write_mono = 0.0

    def update(
        self,
        *,
        epoch: int | None = None,
        step: int | None = None,
        steps_total: int | None = None,
        stage_fraction: float | None = None,
        detail: str = '',
        force: bool = False,
    ) -> None:
        """Write live epoch/stage progress and remaining ETA to `progress.json`."""
        if self.progress_path is None:
            return
        now = time.time()

        # Track epoch boundaries before throttling so epoch elapsed/ETA stays accurate.
        if epoch is not None and epoch != self._epoch:
            if self._epoch is not None:
                prev_dur = max(0.0, now - self._epoch_started_ts)
                if prev_dur > 0.0:
                    self._epoch_durations = [*self._epoch_durations[-3:], prev_dur]
                self._epoch_started_ts = now
            else:
                self._epoch_started_ts = self.stage_started_ts
            self._epoch = epoch
            force = True

        now_mono = time.monotonic()
        if not force and (now_mono - self._last_write_mono) < self.min_interval_sec:
            return
        self._last_write_mono = now_mono

        epoch_frac: float | None = None
        epoch_elapsed: float | None = None
        epoch_eta: float | None = None
        if epoch is not None and step is not None and steps_total is not None and steps_total > 0:
            epoch_frac = max(0.0, min(1.0, float(step) / float(steps_total)))
            epoch_elapsed = max(0.0, now - self._epoch_started_ts)
            if epoch_frac >= 1.0:
                epoch_eta = 0.0
            elif epoch_frac >= 0.05 and epoch_elapsed > 0.5:
                epoch_eta = max(0.0, (epoch_elapsed / epoch_frac) * (1.0 - epoch_frac))
            elif self._epoch_durations:
                avg_ep = sum(self._epoch_durations) / len(self._epoch_durations)
                epoch_eta = max(0.0, avg_ep * (1.0 - epoch_frac))

        if stage_fraction is None:
            if epoch is not None and epoch_frac is not None:
                stage_frac = ((epoch - 1) + epoch_frac) / self.epochs * 0.94
            else:
                stage_frac = 0.0
        else:
            stage_frac = float(stage_fraction)
        stage_frac = max(0.0, min(1.0, stage_frac))

        stage_elapsed = max(0.0, now - self.stage_started_ts)
        stage_eta: float | None = None
        if stage_frac >= 1.0:
            stage_eta = 0.0
        elif stage_frac >= 0.03 and stage_elapsed > 0.5:
            stage_eta = max(0.0, (stage_elapsed / stage_frac) * (1.0 - stage_frac))

        payload = {
            'stage': '02_train_trigger',
            'phase': 'trigger_sft',
            'phase_label': 'Trigger Gate SFT',
            'epoch': epoch,
            'epochs_total': self.epochs if epoch is not None else None,
            'step': step,
            'steps_total': steps_total,
            'epoch_fraction': round(epoch_frac, 4) if epoch_frac is not None else None,
            'epoch_elapsed_sec': round(epoch_elapsed, 1) if epoch_elapsed is not None else None,
            'epoch_eta_sec': round(epoch_eta, 1) if epoch_eta is not None else None,
            'phase_fraction': round(stage_frac, 4),
            'stage_fraction': round(stage_frac, 4),
            'elapsed_sec': round(stage_elapsed, 1),
            'stage_eta_sec': round(stage_eta, 1) if stage_eta is not None else None,
            'stage_started_ts': self.stage_started_ts,
            'updated_ts': now,
            'detail': detail,
            'done': False,
        }
        try:
            _atomic_write_json(self.progress_path, payload)
        except OSError:
            pass

    def finish(self, status: str = 'done') -> None:
        """Write terminal `progress.json` once Trigger Gate training finishes."""
        if self.progress_path is None:
            return
        now = time.time()
        done_ok = status == 'done'
        try:
            _atomic_write_json(
                self.progress_path,
                {
                    'stage': '02_train_trigger',
                    'phase': 'trigger_sft',
                    'phase_label': 'Trigger Gate SFT',
                    'phase_fraction': 1.0 if done_ok else 0.0,
                    'stage_fraction': 1.0 if done_ok else 0.0,
                    'elapsed_sec': round(max(0.0, now - self.stage_started_ts), 1),
                    'stage_eta_sec': 0.0,
                    'stage_started_ts': self.stage_started_ts,
                    'updated_ts': now,
                    'detail': 'Completed' if done_ok else f'Ended ({status})',
                    'done': True,
                    'status': status,
                },
            )
        except OSError:
            pass


def _build_trigger_param_groups(
    backbone: torch.nn.Module,
    head: torch.nn.Module,
    *,
    lr: float,
    head_lr: float,
    weight_decay: float,
    llrd: float = TRIGGER_LLRD,
) -> list[dict[str, Any]]:
    """Build differential AdamW param groups with Layer-wise LR Decay (LLRD) over encoder layers."""
    layer_indices = [
        int(m.group(1))
        for name, _ in backbone.named_parameters()
        if (m := _ENCODER_LAYER_RE.search(name)) is not None
    ]
    num_layers = (max(layer_indices) + 1) if layer_indices else 0
    apply_llrd = num_layers > 0 and 0.0 < float(llrd) < 1.0

    # Group backbone params by (effective_lr, weight_decay), applying depth decay to lower layers & embeddings.
    grouped: dict[tuple[float, float], list[torch.nn.Parameter]] = {}
    for name, param in backbone.named_parameters():
        if not param.requires_grad:
            continue
        wd = 0.0 if any(term in name for term in _NO_DECAY_TERMS) else float(weight_decay)
        m = _ENCODER_LAYER_RE.search(name)
        if apply_llrd and m is not None:
            depth = (num_layers - 1) - int(m.group(1))
            eff_lr = float(lr) * (float(llrd) ** depth)
        elif apply_llrd and 'embeddings' in name.lower():
            eff_lr = float(lr) * (float(llrd) ** num_layers)
        else:
            eff_lr = float(lr)
        grouped.setdefault((eff_lr, wd), []).append(param)

    # Order highest backbone LR first so `optimizer.param_groups[0]['lr']` reports the nominal backbone LR.
    groups: list[dict[str, Any]] = [
        {'params': params, 'lr': eff_lr, 'weight_decay': wd}
        for (eff_lr, wd), params in sorted(grouped.items(), key=lambda kv: (-kv[0][0], -kv[0][1]))
        if params
    ]
    # Apply weight decay to non-norm/non-bias head weights (e.g. `head.gate.weight`) to curb head overfitting.
    head_decay = [
        p for name, p in head.named_parameters()
        if p.requires_grad and not any(term in name for term in _NO_DECAY_TERMS)
    ]
    head_no_decay = [
        p for name, p in head.named_parameters()
        if p.requires_grad and any(term in name for term in _NO_DECAY_TERMS)
    ]
    if head_decay:
        groups.append({'params': head_decay, 'lr': float(head_lr), 'weight_decay': float(weight_decay)})
    if head_no_decay:
        groups.append({'params': head_no_decay, 'lr': float(head_lr), 'weight_decay': 0.0})
    return groups


def _trigger_val_score(metrics: Mapping[str, Any], prefix: str = 'val') -> tuple[float, float]:
    """Compute composite validation checkpoint-selection score penalizing calibration drift (`val/loss`)."""
    kp = f'{prefix}/' if prefix else ''
    val_loss = float(metrics.get(f'{kp}loss', float('inf')))
    neg_loss = -val_loss
    if f'{kp}traj_exact_boundary_rate' not in metrics:
        return (neg_loss, neg_loss)
    loss_penalty = 0.15 * val_loss if math.isfinite(val_loss) else 0.0
    composite = (
        0.45 * float(metrics.get(f'{kp}traj_exact_boundary_rate', 0.0))
        + 0.25 * float(metrics.get(f'{kp}action_f1', 0.0))
        + 0.20 * float(metrics.get(f'{kp}accidental_f1', 0.0))
        - 0.10 * float(metrics.get(f'{kp}traj_neg_fpr', 0.0))
        + 0.10 * float(metrics.get(f'{kp}gate_accuracy', 0.0))
        - loss_penalty
    )
    return (composite, neg_loss)


def fit_temperature(
    logits: np.ndarray | torch.Tensor,
    rows: Sequence[Mapping[str, Any]],
    *,
    t_min: float = 0.5,
    t_max: float = 4.0,
) -> float:
    """Fit post-hoc scalar temperature `T` in `[t_min, t_max]` minimizing unweighted validation CE NLL."""
    if len(rows) == 0:
        return 1.0
    log_t = torch.as_tensor(logits, dtype=torch.float64)
    if log_t.ndim != 2 or log_t.size(0) != len(rows):
        raise ValueError(f'Expected (N, C) logits matching {len(rows)} rows, got {tuple(log_t.shape)}')
    n_classes = log_t.size(-1)

    # Build unweighted target distribution matching evaluation NLL (no label smoothing).
    targets = torch.zeros((len(rows), n_classes), dtype=torch.float64)
    for idx, row in enumerate(rows):
        gate_id = int(row.get('gate_id', GATE_TO_ID[str(row['gate'])]))
        if gate_id == 0 and row.get('is_turn_end_valid') and n_classes >= 2:
            targets[idx, 0] = TURN_END_VALID_SOFT_WAIT
            targets[idx, 1] = TURN_END_VALID_SOFT_EXEC
        else:
            targets[idx, gate_id] = 1.0

    def _nll(temp: float) -> float:
        return float(-(targets * F.log_softmax(log_t / float(temp), dim=-1)).sum(dim=-1).mean().item())

    # Coarse grid search over [t_min, t_max] followed by golden-section refinement for exact global optimum.
    grid = np.linspace(float(t_min), float(t_max), 71)
    best_idx = int(np.argmin([_nll(float(t)) for t in grid]))
    lo = float(grid[max(0, best_idx - 1)])
    hi = float(grid[min(len(grid) - 1, best_idx + 1)])
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = _nll(c), _nll(d)
    for _ in range(32):
        if fc <= fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = _nll(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = _nll(d)
    return float(max(float(t_min), min(float(t_max), 0.5 * (lo + hi))))


def fold_temperature_into_head(student: TriggerGateStudent, temperature: float) -> None:
    """Fold `1 / temperature` directly into `student.head.gate` weight and bias for zero-overhead inference."""
    t_val = float(temperature)
    if not math.isfinite(t_val) or t_val <= 0.0:
        raise ValueError(f'temperature must be positive and finite, got {temperature!r}')
    with torch.no_grad():
        student.head.gate.weight.div_(t_val)
        if student.head.gate.bias is not None:
            student.head.gate.bias.div_(t_val)


def _item_gate_weight(
    gate_id: int,
    *,
    is_boundary_neg: bool,
    category: str,
    boundary_neg_weight: float,
    chitchat_neg_weight: float,
    accidental_weight: float = TRIGGER_ACCIDENTAL_WEIGHT,
    execute_prev_weight: float = TRIGGER_EXECUTE_PREV_WEIGHT,
    conversation_weight: float = TRIGGER_CONVERSATION_WEIGHT,
    trigger_category: str = '',
    input_type: str = '',
) -> float:
    """Compute per-example loss weight emphasizing hard negatives, rare triggers, and accidental drops."""
    if gate_id == 0 and is_boundary_neg:
        return float(boundary_neg_weight)
    if gate_id == 0 and (
        category in CHITCHAT_CATEGORIES
        or trigger_category in CHITCHAT_CATEGORIES
        or input_type in CHITCHAT_CATEGORIES
    ):
        return float(chitchat_neg_weight)
    if gate_id == 2:
        return float(execute_prev_weight)
    if gate_id == 3:
        return float(conversation_weight)
    if gate_id == 4:
        return float(accidental_weight)
    return 1.0


def _prepare_items(
    student: TriggerGateStudent,
    rows: Sequence[dict[str, Any]],
    *,
    boundary_neg_weight: float,
    chitchat_neg_weight: float,
    accidental_weight: float = TRIGGER_ACCIDENTAL_WEIGHT,
    execute_prev_weight: float = TRIGGER_EXECUTE_PREV_WEIGHT,
    conversation_weight: float = TRIGGER_CONVERSATION_WEIGHT,
) -> list[dict[str, Any]]:
    """Pre-tokenize trigger rows and precompute gate IDs, flags, and loss weights."""
    encoded = student.encode_texts([r['state'] for r in rows]) if rows else []
    items: list[dict[str, Any]] = []
    for row, ids in zip(rows, encoded):
        gate_id = int(row.get('gate_id', GATE_TO_ID[row['gate']]))
        is_boundary_neg = bool(row.get('is_boundary_neg', False))
        category = str(row.get('category') or '')
        trigger_category = str(row.get('trigger_category') or '')
        input_type = str(row.get('input_type') or '')
        weight = _item_gate_weight(
            gate_id,
            is_boundary_neg=is_boundary_neg,
            category=category,
            boundary_neg_weight=boundary_neg_weight,
            chitchat_neg_weight=chitchat_neg_weight,
            accidental_weight=accidental_weight,
            execute_prev_weight=execute_prev_weight,
            conversation_weight=conversation_weight,
            trigger_category=trigger_category,
            input_type=input_type,
        )
        items.append({
            'row': row,
            'input_ids': ids,
            'length': len(ids),
            'gate_id': gate_id,
            'gate_weight': weight,
            'is_turn_end_valid': bool(row.get('is_turn_end_valid', False)),
            'is_boundary_neg': is_boundary_neg,
            'category': category,
            'trigger_category': trigger_category,
            'input_type': input_type,
        })
    return items


def _length_bucketed_batches(
    items: Sequence[dict[str, Any]],
    batch_size: int,
    rng: random.Random,
) -> list[list[dict[str, Any]]]:
    """Group similar-length examples with wide length jitter to mix short `wait` and actionable classes per batch."""
    ordered = sorted(items, key=lambda x: x['length'] + rng.uniform(-12.0, 12.0))
    batches = [list(ordered[i:i + batch_size]) for i in range(0, len(ordered), batch_size)]
    rng.shuffle(batches)
    return batches


def _safe_ppl(mean_nll: float) -> float:
    """Convert mean negative log-likelihood (nats) to perplexity `exp(nll)`, safely clamped."""
    return math.exp(max(0.0, min(20.0, float(mean_nll))))


def trigger_batch_loss(
    gate_logits: torch.Tensor,
    batch_items: Sequence[dict[str, Any]],
    *,
    boundary_neg_weight: float = TRIGGER_BOUNDARY_NEG_WEIGHT,
    chitchat_neg_weight: float = TRIGGER_CHITCHAT_NEG_WEIGHT,
    accidental_weight: float = TRIGGER_ACCIDENTAL_WEIGHT,
    execute_prev_weight: float = TRIGGER_EXECUTE_PREV_WEIGHT,
    conversation_weight: float = TRIGGER_CONVERSATION_WEIGHT,
    label_smoothing: float = 0.0,
    return_nll: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, float]:
    """Weighted 5-class CE with soft `[0.75, 0.25, 0.0, 0.0, 0.0]` targets on turn-end-valid waits and optional smoothing."""
    dev = gate_logits.device
    n_classes = int(gate_logits.size(-1))
    eps = max(0.0, min(0.5, float(label_smoothing)))
    g_soft = torch.zeros((len(batch_items), n_classes), dtype=torch.float32, device=dev)
    weights: list[float] = []

    # Build soft target distribution and per-example loss weights.
    for idx, x in enumerate(batch_items):
        gate_id = int(x['gate_id']) if 'gate_id' in x else GATE_TO_ID[str(x['gate'])]
        if gate_id == 0 and x.get('is_turn_end_valid'):
            g_soft[idx, 0] = TURN_END_VALID_SOFT_WAIT
            g_soft[idx, 1] = TURN_END_VALID_SOFT_EXEC
        elif eps > 0.0:
            g_soft[idx].fill_(eps / n_classes)
            g_soft[idx, gate_id] = 1.0 - eps + (eps / n_classes)
        else:
            g_soft[idx, gate_id] = 1.0

        if 'gate_weight' in x:
            weights.append(float(x['gate_weight']))
        else:
            weights.append(
                _item_gate_weight(
                    gate_id,
                    is_boundary_neg=bool(x.get('is_boundary_neg', False)),
                    category=str(x.get('category') or ''),
                    boundary_neg_weight=boundary_neg_weight,
                    chitchat_neg_weight=chitchat_neg_weight,
                    accidental_weight=accidental_weight,
                    execute_prev_weight=execute_prev_weight,
                    conversation_weight=conversation_weight,
                    trigger_category=str(x.get('trigger_category') or ''),
                    input_type=str(x.get('input_type') or ''),
                )
            )

    g_weights = torch.tensor(weights, dtype=torch.float32, device=dev)
    per_ex = -(g_soft * F.log_softmax(gate_logits.float(), dim=-1)).sum(dim=-1)
    weighted_loss = (per_ex * g_weights).sum() / g_weights.sum().clamp(min=1e-6)
    if return_nll:
        return weighted_loss, float(per_ex.mean().detach().item())
    return weighted_loss


def _scalar_metrics(metrics: Mapping[str, Any]) -> dict[str, float]:
    """Extract finite numeric scalar entries for clean W&B / metrics.jsonl logging."""
    return {
        k: float(v)
        for k, v in metrics.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }


def _eval_prepared(
    student: TriggerGateStudent,
    items: Sequence[dict[str, Any]],
    *,
    prefix: str = 'val',
    batch_size: int = 256,
    cpu_bf16: bool = False,
    precision: str = 'auto',
    stream_threshold: float = DEFAULT_STREAM_THRESHOLD,
    turn_end_threshold: float = DEFAULT_TURN_END_THRESHOLD,
    accidental_stream_threshold: float = DEFAULT_ACCIDENTAL_STREAM_THRESHOLD,
    min_accidental_words: int = MIN_ACCIDENTAL_WORDS,
    include_breakdowns: bool = False,
) -> tuple[dict[str, Any], np.ndarray]:
    """Evaluate pre-tokenized trigger items sorted by length and return `(metrics, gate_logits)`."""
    if not items:
        return {}, np.zeros((0, len(GATE_LABELS)), dtype=np.float32)

    was_training = student.training
    student.eval()
    dev = student_device(student)
    order = sorted(range(len(items)), key=lambda i: items[i]['length'])
    sorted_items = [items[i] for i in order]
    chunks: list[np.ndarray] = []
    loss_sum = 0.0
    total_n = 0
    try:
        with torch.inference_mode():
            for start in range(0, len(sorted_items), batch_size):
                chunk = sorted_items[start:start + batch_size]
                batch = {
                    k: v.to(dev)
                    for k, v in student.collate_ids([x['input_ids'] for x in chunk]).items()
                }
                with autocast_context(dev, cpu_bf16=cpu_bf16, precision=precision):
                    g_log = student(**batch)
                loss = trigger_batch_loss(g_log, chunk)
                loss_sum += float(loss.item()) * len(chunk)
                total_n += len(chunk)
                chunks.append(g_log.float().cpu().numpy())
    finally:
        student.train(was_training)

    g_sorted = np.concatenate(chunks, axis=0)
    g_all = np.empty_like(g_sorted)
    g_all[np.asarray(order, dtype=np.int64)] = g_sorted

    metrics = compute_trigger_metrics(
        [x['row'] for x in items],
        g_all,
        stream_threshold=stream_threshold,
        turn_end_threshold=turn_end_threshold,
        accidental_stream_threshold=accidental_stream_threshold,
        min_accidental_words=min_accidental_words,
        prefix=prefix,
        include_breakdowns=include_breakdowns,
    )
    metrics[f'{prefix}/loss'] = float(loss_sum / max(1, total_n))
    return metrics, g_all


def _split_rows(
    examples: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Use pre-assigned `'split'` labels when present, else group-split by group_id/trajectory/turn."""
    if any('split' in ex for ex in examples):
        return (
            [ex for ex in examples if ex.get('split') == 'train'],
            [ex for ex in examples if ex.get('split') == 'val'],
            [ex for ex in examples if ex.get('split') == 'test'],
        )
    return split_turns(
        examples,
        group_key=lambda ex: str(ex.get('group_id') or ex.get('trajectory_id') or ex.get('turn') or ex['state']),
    )


def _save_trigger_ckpt(
    student: TriggerGateStudent,
    path: Path,
    *,
    stream_threshold: float,
    turn_end_threshold: float,
    accidental_stream_threshold: float,
    min_accidental_words: int,
    training_info: dict[str, Any] | None = None,
) -> None:
    """Atomically save a 5-class `TriggerGateStudent` checkpoint with calibrated thresholds."""
    payload: dict[str, Any] = {
        'arch': 'trigger_gate',
        'base': student.base,
        'max_tokens': student.max_tokens,
        'gate_labels': list(GATE_LABELS),
        'stream_threshold': float(stream_threshold),
        'turn_end_threshold': float(turn_end_threshold),
        'accidental_stream_threshold': float(accidental_stream_threshold),
        'min_accidental_words': int(min_accidental_words),
        'state_dict': student.state_dict(),
    }
    if training_info:
        payload['training_info'] = training_info
    save_checkpoint(payload, path)


def _format_summary(metrics: dict[str, float], prefix: str = 'val') -> str:
    """Format key 5-class trigger metrics for concise console logging."""
    if not metrics:
        return 'no eval data'
    keys = (
        'loss',
        'perplexity',
        'gate_accuracy',
        'action_f1',
        'accidental_f1',
        'boundary_fpr',
        'traj_premature_rate',
        'traj_trigger_recall',
        'traj_false_early_drop_rate',
        'traj_accidental_early_drop_recall',
        'traj_neg_fpr',
    )
    return ', '.join(f'{k}={metrics[f"{prefix}/{k}"]:.4f}' for k in keys if f'{prefix}/{k}' in metrics)


def train_trigger_student(
    examples: list[dict[str, Any]],
    checkpoint_path: Path,
    *,
    base: str = TRIGGER_BASE,
    max_tokens: int = TRIGGER_MAX_TOKENS,
    device: str = 'auto',
    precision: str = 'auto',
    wandb_project: str | None = WANDB_PROJECT,
    run_name: str | None = None,
    metrics_dir: Path | None = RUNS_DIR,
    metrics_out: Path | None = None,
    epochs: int = TRIGGER_EPOCHS,
    batch_size: int = TRIGGER_BATCH_SIZE,
    grad_accum_steps: int = TRIGGER_GRAD_ACCUM,
    lr: float = TRIGGER_LR,
    head_lr: float = TRIGGER_HEAD_LR,
    label_smoothing: float = TRIGGER_LABEL_SMOOTHING,
    llrd: float = TRIGGER_LLRD,
    dropout: float = TRIGGER_DROPOUT,
    backbone_dropout: float = TRIGGER_DROPOUT,
    weight_decay: float = TRIGGER_WEIGHT_DECAY,
    warmup_fraction: float = TRIGGER_WARMUP_FRACTION,
    patience: int = TRIGGER_PATIENCE,
    val_evals_per_epoch: int = 2,
    boundary_neg_weight: float = TRIGGER_BOUNDARY_NEG_WEIGHT,
    chitchat_neg_weight: float = TRIGGER_CHITCHAT_NEG_WEIGHT,
    accidental_weight: float = TRIGGER_ACCIDENTAL_WEIGHT,
    execute_prev_weight: float = TRIGGER_EXECUTE_PREV_WEIGHT,
    conversation_weight: float = TRIGGER_CONVERSATION_WEIGHT,
    consistency_alpha: float = TRIGGER_CONSISTENCY_ALPHA,
    ema_decay: float = TRIGGER_EMA_DECAY,
    max_false_early_drop_rate: float = DEFAULT_MAX_FALSE_EARLY_DROP_RATE,
    evaluate_test: bool = True,
    cpu_bf16: bool = False,
    threads: int | None = None,
    note: str = '',
) -> tuple[TriggerGateStudent, dict[str, Any]]:
    """Fine-tune Model 1 (`TriggerGateStudent`), temperature-calibrate & sweep thresholds on val, and optionally eval test."""
    if grad_accum_steps < 1 or batch_size < 1 or epochs < 1:
        raise ValueError('batch_size, grad_accum_steps, and epochs must all be >= 1')

    # 1. Seed RNGs, resolve device, split rows, and pre-tokenize train/val (and test when evaluate_test=True).
    t_start = time.perf_counter()
    configure_cpu_threads(threads)
    seed_everything(SEED)
    rng = random.Random(SEED)
    resolved_device = resolve_device(device)

    train_rows, val_rows, test_rows = _split_rows(examples)
    if not train_rows:
        raise ValueError('no trigger training examples')

    student = (
        TriggerGateStudent(
            base=base,
            max_tokens=max_tokens,
            dropout=dropout,
            backbone_dropout=backbone_dropout,
        )
        .to(resolved_device)
        .train()
    )
    train_items = _prepare_items(
        student,
        train_rows,
        boundary_neg_weight=boundary_neg_weight,
        chitchat_neg_weight=chitchat_neg_weight,
        accidental_weight=accidental_weight,
        execute_prev_weight=execute_prev_weight,
        conversation_weight=conversation_weight,
    )
    val_items = _prepare_items(
        student,
        val_rows,
        boundary_neg_weight=boundary_neg_weight,
        chitchat_neg_weight=chitchat_neg_weight,
        accidental_weight=accidental_weight,
        execute_prev_weight=execute_prev_weight,
        conversation_weight=conversation_weight,
    )
    test_items = (
        _prepare_items(
            student,
            test_rows,
            boundary_neg_weight=boundary_neg_weight,
            chitchat_neg_weight=chitchat_neg_weight,
            accidental_weight=accidental_weight,
            execute_prev_weight=execute_prev_weight,
            conversation_weight=conversation_weight,
        )
        if evaluate_test
        else []
    )

    # 2. Configure LLRD differential AdamW optimizer, GradScaler, cosine schedule, EMA, and run logger.
    dev = student_device(student)
    param_groups = _build_trigger_param_groups(
        student.backbone,
        student.head,
        lr=lr,
        head_lr=head_lr,
        weight_decay=weight_decay,
        llrd=llrd,
    )
    optimizer = make_adamw(param_groups, device=dev)
    scaler = make_grad_scaler(dev, precision=precision)
    steps_per_epoch = math.ceil(math.ceil(len(train_items) / batch_size) / grad_accum_steps)
    total_opt_steps = max(1, epochs * steps_per_epoch)
    scheduler = make_scheduler(optimizer, total_opt_steps, warmup_fraction=warmup_fraction)
    ema = _TriggerEMA(student, decay=ema_decay) if ema_decay > 0.0 else None

    run = init_run_logger(
        wandb_project,
        run_name=run_name,
        metrics_dir=metrics_dir,
        config={
            'arch': 'trigger_gate',
            'student_base': base,
            'gate_labels': list(GATE_LABELS),
            'max_tokens': max_tokens,
            'precision': precision,
            'epochs': epochs,
            'batch_size': batch_size,
            'grad_accum_steps': grad_accum_steps,
            'lr': lr,
            'head_lr': head_lr,
            'label_smoothing': label_smoothing,
            'llrd': llrd,
            'dropout': dropout,
            'backbone_dropout': backbone_dropout,
            'weight_decay': weight_decay,
            'ema_decay': ema_decay,
            'boundary_neg_weight': boundary_neg_weight,
            'chitchat_neg_weight': chitchat_neg_weight,
            'accidental_weight': accidental_weight,
            'execute_prev_weight': execute_prev_weight,
            'conversation_weight': conversation_weight,
            'consistency_alpha': consistency_alpha,
            'max_false_early_drop_rate': max_false_early_drop_rate,
            'train_rows': len(train_items),
            'val_rows': len(val_items),
            'test_rows': len(test_rows),
            'note': str(note or ''),
        },
    )

    best_val_score: tuple[float, float] = (float('-inf'), float('-inf'))
    best_val_loss = float('inf')
    best_train_loss: float | None = None
    best_train_ppl: float | None = None
    best_epoch = 0.0
    best_used_ema = False
    last_train_loss: float | None = None
    last_train_ppl: float | None = None
    best_stream_t = float(DEFAULT_STREAM_THRESHOLD)
    best_turn_end_t = float(DEFAULT_TURN_END_THRESHOLD)
    best_acc_t = float(DEFAULT_ACCIDENTAL_STREAM_THRESHOLD)
    best_min_acc_words = int(MIN_ACCIDENTAL_WORDS)
    calibrated_temperature = 1.0
    saved_best = False
    no_improve = 0
    early_stopped = False
    eval_bs = max(256, batch_size * 2)
    # Guard against underfit warmup epochs (e.g. ep 1.0 fluke low uncalibrated neg_fpr) locking out converged peaks.
    min_select_epoch = 1.5 if epochs >= 3 else 0.0
    min_patience_epoch = 2.0 if epochs >= 3 else 0.0
    cal_metrics: dict[str, Any] = {}
    test_metrics: dict[str, Any] = {}

    # 3. Run training epochs with evenly spaced validation, EMA selection, best-checkpoint saving, and early stopping.
    progress_writer = _TriggerProgressWriter(
        (run.run_dir / 'progress.json') if (run is not None and run.run_dir is not None) else None,
        epochs=epochs,
    )
    run_status = 'failed'
    try:
        if val_items:
            val_m, _ = _eval_prepared(
                student,
                val_items,
                prefix='val',
                batch_size=eval_bs,
                cpu_bf16=cpu_bf16,
                precision=precision,
                include_breakdowns=False,
            )
            if run is not None and val_m:
                run.log({'epoch': 0.0, **_scalar_metrics(val_m)}, step=0)
            print(f'step 0: {_format_summary(val_m)}', flush=True)

        opt_step = 0
        for epoch in range(epochs):
            batches = _length_bucketed_batches(train_items, batch_size, rng)
            n_batches = len(batches)
            # Schedule `val_evals_per_epoch` evenly spaced eval points per epoch without epoch-boundary duplicates.
            if val_evals_per_epoch > 0 and n_batches > 0:
                eval_targets = {
                    max(1, min(n_batches, int(round(k * n_batches / val_evals_per_epoch))))
                    for k in range(1, val_evals_per_epoch + 1)
                }
                eval_targets.add(n_batches)
            else:
                eval_targets = {n_batches} if n_batches > 0 else set()

            total_loss = 0.0
            total_nll = 0.0
            used_items = 0
            last_val: dict[str, float] = {}

            for w_start in range(0, n_batches, grad_accum_steps):
                window = batches[w_start:w_start + grad_accum_steps]
                window_n = sum(len(b) for b in window)
                optimizer.zero_grad(set_to_none=True)
                window_loss_sum = 0.0
                window_nll_sum = 0.0

                # Ramp clean<->noisy R-Drop consistency after epoch 1 (or immediately on 1-epoch runs if explicitly set).
                eff_cons = (
                    float(consistency_alpha) * min(1.0, float(epoch) / 2.0)
                    if (consistency_alpha > 0.0 and epochs >= 2 and epoch >= 1)
                    else (float(consistency_alpha) if (consistency_alpha > 0.0 and epochs == 1) else 0.0)
                )
                for micro in window:
                    clean_ids = [x['input_ids'] for x in micro]
                    if eff_cons > 0.0:
                        noisy_texts = [
                            _online_jitter_trigger_state(str(x['row']['state']), gate_id=x['gate_id'], rng=rng)
                            for x in micro
                        ]
                        noisy_ids = student.encode_texts(noisy_texts)
                        batch_2b = {
                            k: v.to(dev)
                            for k, v in student.collate_ids([*clean_ids, *noisy_ids]).items()
                        }
                        with autocast_context(dev, cpu_bf16=cpu_bf16, precision=precision):
                            g_log1, g_log2 = student(**batch_2b).chunk(2, dim=0)
                            loss1, micro_nll1 = trigger_batch_loss(
                                g_log1,
                                micro,
                                label_smoothing=label_smoothing,
                                return_nll=True,
                            )
                            loss2, micro_nll2 = trigger_batch_loss(
                                g_log2,
                                micro,
                                label_smoothing=label_smoothing,
                                return_nll=True,
                            )
                            kl = _trigger_consistency_kl(g_log1, g_log2)
                            loss = 0.5 * (loss1 + loss2) + eff_cons * kl
                            micro_nll = 0.5 * (micro_nll1 + micro_nll2)
                    else:
                        batch = {
                            k: v.to(dev)
                            for k, v in student.collate_ids(clean_ids).items()
                        }
                        with autocast_context(dev, cpu_bf16=cpu_bf16, precision=precision):
                            g_log = student(**batch)
                            loss, micro_nll = trigger_batch_loss(
                                g_log,
                                micro,
                                label_smoothing=label_smoothing,
                                return_nll=True,
                            )
                    scaled_loss = loss * (len(micro) / window_n)
                    scaler.scale(scaled_loss).backward()
                    window_loss_sum += float(loss.item()) * len(micro)
                    window_nll_sum += micro_nll * len(micro)

                current_lr = optimizer.param_groups[0]['lr']
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(student.parameters(), MAX_GRAD_NORM)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                if ema is not None:
                    ema.update(student)
                optimizer.zero_grad(set_to_none=True)

                used_items += window_n
                total_loss += window_loss_sum
                total_nll += window_nll_sum
                opt_step += 1

                batches_done = w_start + len(window)
                is_last = batches_done >= n_batches
                should_eval = is_last or any(w_start < t <= batches_done for t in eval_targets)
                cur_train_loss = total_loss / max(1, used_items)
                cur_train_ppl = _safe_ppl(total_nll / max(1, used_items))
                last_train_loss = cur_train_loss
                last_train_ppl = cur_train_ppl
                cur_epoch = epoch + used_items / len(train_items)
                progress_writer.update(
                    epoch=epoch + 1,
                    step=batches_done,
                    steps_total=n_batches,
                    detail=f'Epoch {epoch + 1}/{epochs} · batch {batches_done}/{n_batches}',
                    force=is_last,
                )
                metrics: dict[str, float] = {
                    'train/loss': window_loss_sum / window_n,
                    'train/perplexity': _safe_ppl(window_nll_sum / window_n),
                    'train/lr': current_lr,
                    'epoch': cur_epoch,
                }
                if is_last:
                    metrics['train/epoch_loss'] = cur_train_loss
                    metrics['train/epoch_perplexity'] = cur_train_ppl

                if val_items and should_eval:
                    raw_val, _ = _eval_prepared(
                        student,
                        val_items,
                        prefix='val',
                        batch_size=eval_bs,
                        cpu_bf16=cpu_bf16,
                        precision=precision,
                    )
                    last_val = raw_val
                    val_score = _trigger_val_score(raw_val, prefix='val')
                    used_ema = False
                    if ema is not None and epoch >= 1:
                        with ema.apply_to(student):
                            ema_val, _ = _eval_prepared(
                                student,
                                val_items,
                                prefix='val',
                                batch_size=eval_bs,
                                cpu_bf16=cpu_bf16,
                                precision=precision,
                            )
                        ema_score = _trigger_val_score(ema_val, prefix='val')
                        if ema_score > val_score:
                            last_val = ema_val
                            val_score = ema_score
                            used_ema = True
                    last_val['val/selection_score'] = float(val_score[0])
                    metrics.update(last_val)
                    force_post_warmup = (
                        min_select_epoch > 0.0
                        and cur_epoch >= min_select_epoch
                        and best_epoch < min_select_epoch
                    )
                    if force_post_warmup or val_score > best_val_score:
                        best_val_score = val_score
                        best_val_loss = float(last_val['val/loss'])
                        best_train_loss = cur_train_loss
                        best_train_ppl = cur_train_ppl
                        best_epoch = round(cur_epoch, 3)
                        best_used_ema = used_ema
                        if used_ema and ema is not None:
                            with ema.apply_to(student):
                                _save_trigger_ckpt(
                                    student,
                                    checkpoint_path,
                                    stream_threshold=best_stream_t,
                                    turn_end_threshold=best_turn_end_t,
                                    accidental_stream_threshold=best_acc_t,
                                    min_accidental_words=best_min_acc_words,
                                )
                        else:
                            _save_trigger_ckpt(
                                student,
                                checkpoint_path,
                                stream_threshold=best_stream_t,
                                turn_end_threshold=best_turn_end_t,
                                accidental_stream_threshold=best_acc_t,
                                min_accidental_words=best_min_acc_words,
                            )
                        saved_best = True
                        no_improve = 0
                    elif cur_epoch >= min_patience_epoch:
                        no_improve += 1

                if run is not None:
                    run.log(_scalar_metrics(metrics), step=opt_step)

                if patience > 0 and no_improve >= patience:
                    early_stopped = True
                    print(
                        f'Early stopping at step {opt_step}: '
                        f'best val/selection_score {best_val_score[0]:.4f} (val/loss {best_val_loss:.4f})',
                        flush=True,
                    )
                    break

            print(
                f'epoch {epoch + 1}/{epochs}: train loss {total_loss / max(1, used_items):.4f} '
                f'ppl {_safe_ppl(total_nll / max(1, used_items)):.3f}, {_format_summary(last_val)}',
                flush=True,
            )
            if early_stopped:
                break

        # 4. Restore best checkpoint, fit & fold post-hoc temperature into head, sweep thresholds, evaluate test, and save.
        progress_writer.update(
            stage_fraction=0.95,
            detail='Calibrating temperature & thresholds…',
            force=True,
        )
        if saved_best:
            ckpt = torch.load(checkpoint_path, map_location=resolved_device, weights_only=True)
            student.load_state_dict(ckpt['state_dict'])

        if val_items:
            val_rows_ordered = [x['row'] for x in val_items]
            _, vg_raw = _eval_prepared(
                student,
                val_items,
                prefix='val',
                batch_size=eval_bs,
                cpu_bf16=cpu_bf16,
                precision=precision,
                include_breakdowns=False,
            )
            # Fit scalar temperature on validation logits and fold 1/T into head weights before threshold sweep/export.
            calibrated_temperature = fit_temperature(vg_raw, val_rows_ordered)
            fold_temperature_into_head(student, calibrated_temperature)

            val_raw_m, vg = _eval_prepared(
                student,
                val_items,
                prefix='val',
                batch_size=eval_bs,
                cpu_bf16=cpu_bf16,
                precision=precision,
                include_breakdowns=False,
            )
            cal = sweep_trigger_thresholds(
                val_rows_ordered,
                vg,
                max_false_early_drop_rate=max_false_early_drop_rate,
            )
            best_stream_t = cal.stream_threshold
            best_turn_end_t = cal.turn_end_threshold
            best_acc_t = cal.accidental_stream_threshold
            best_min_acc_words = cal.min_accidental_words
            cal_metrics = dict(cal.metrics)
            cal_metrics['val/loss'] = val_raw_m['val/loss']
            cal_metrics['val/calibrated_temperature'] = float(calibrated_temperature)
            print(
                f'Calibrated T={calibrated_temperature:.4f}, '
                f'stream_threshold={best_stream_t:.2f}, '
                f'turn_end_threshold={best_turn_end_t:.2f}, '
                f'accidental_stream_threshold={best_acc_t:.2f}, '
                f'min_accidental_words={best_min_acc_words}: {_format_summary(cal_metrics)}',
                flush=True,
            )
            if run is not None:
                run.log(_scalar_metrics(cal_metrics), step=opt_step)

        if evaluate_test and test_items:
            test_metrics, _ = _eval_prepared(
                student,
                test_items,
                prefix='test',
                batch_size=eval_bs,
                cpu_bf16=cpu_bf16,
                precision=precision,
                stream_threshold=best_stream_t,
                turn_end_threshold=best_turn_end_t,
                accidental_stream_threshold=best_acc_t,
                min_accidental_words=best_min_acc_words,
                include_breakdowns=True,
            )
            print(f'Test ({len(test_items)} rows): {_format_summary(test_metrics, prefix="test")}', flush=True)
            if run is not None:
                run.log(_scalar_metrics(test_metrics), step=opt_step)

        duration_sec = round(time.perf_counter() - t_start, 2)
        eff_train_loss = best_train_loss if best_train_loss is not None else last_train_loss
        eff_train_ppl = best_train_ppl if best_train_ppl is not None else last_train_ppl
        eff_val_loss = cal_metrics.get('val/loss', best_val_loss if saved_best else None)
        eff_val_ppl = cal_metrics.get('val/perplexity')
        primary_acc = cal_metrics.get('val/gate_accuracy', test_metrics.get('test/gate_accuracy'))
        breakdown: dict[str, Any] = {}
        for key in (
            'perplexity',
            'gate_accuracy',
            'action_f1',
            'accidental_f1',
            'boundary_fpr',
            'traj_trigger_recall',
            'traj_premature_rate',
            'traj_false_early_drop_rate',
            'traj_accidental_early_drop_recall',
            'traj_neg_fpr',
        ):
            if f'val/{key}' in cal_metrics:
                breakdown[f'val_{key}'] = round(float(cal_metrics[f'val/{key}']), 5)
            if f'test/{key}' in test_metrics:
                breakdown[f'test_{key}'] = round(float(test_metrics[f'test/{key}']), 5)
        if 'test/loss' in test_metrics:
            breakdown['test_loss'] = round(float(test_metrics['test/loss']), 5)

        training_info: dict[str, Any] = {
            'stage': '02_train_trigger',
            'method': 'sft',
            'epochs': int(epochs),
            'best_epoch': float(best_epoch),
            'duration_sec': duration_sec,
            'calibrated_temperature': round(float(calibrated_temperature), 5),
            'train_loss': round(float(eff_train_loss), 5) if eff_train_loss is not None else None,
            'val_loss': round(float(eff_val_loss), 5) if eff_val_loss is not None else None,
            'train_ppl': round(float(eff_train_ppl), 4) if eff_train_ppl is not None else None,
            'val_ppl': round(float(eff_val_ppl), 4) if eff_val_ppl is not None else None,
            'accuracy': round(float(primary_acc), 5) if primary_acc is not None else None,
            'primary_metric': 'gate_accuracy',
            'breakdown': breakdown,
            'samples': {
                'train': len(train_items),
                'val': len(val_items),
                'test': len(test_rows),
            },
            'hyperparams': {
                'batch_size': int(batch_size),
                'grad_accum_steps': int(grad_accum_steps),
                'lr': float(lr),
                'head_lr': float(head_lr),
                'label_smoothing': float(label_smoothing),
                'llrd': float(llrd),
                'dropout': float(dropout),
                'backbone_dropout': float(backbone_dropout),
                'weight_decay': float(weight_decay),
                'ema_decay': float(ema_decay),
                'used_ema': bool(best_used_ema),
                'patience': int(patience),
                'boundary_neg_weight': float(boundary_neg_weight),
                'chitchat_neg_weight': float(chitchat_neg_weight),
                'accidental_weight': float(accidental_weight),
                'execute_prev_weight': float(execute_prev_weight),
                'conversation_weight': float(conversation_weight),
                'consistency_alpha': float(consistency_alpha),
                'max_false_early_drop_rate': float(max_false_early_drop_rate),
            },
            'note': str(note or ''),
        }

        _save_trigger_ckpt(
            student,
            checkpoint_path,
            stream_threshold=best_stream_t,
            turn_end_threshold=best_turn_end_t,
            accidental_stream_threshold=best_acc_t,
            min_accidental_words=best_min_acc_words,
            training_info=training_info,
        )

        run_status = 'done'
    finally:
        progress_writer.finish(status=run_status)
        finish_run_logger(run, status=run_status)
        if dev.type == 'cuda' and torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 5. Assemble and optionally persist the JSON training summary.
    summary: dict[str, Any] = {
        'arch': 'trigger_gate',
        'base': base,
        'gate_labels': list(GATE_LABELS),
        'max_tokens': max_tokens,
        'checkpoint': str(checkpoint_path),
        'calibrated_temperature': round(float(calibrated_temperature), 5),
        'stream_threshold': float(best_stream_t),
        'turn_end_threshold': float(best_turn_end_t),
        'accidental_stream_threshold': float(best_acc_t),
        'min_accidental_words': int(best_min_acc_words),
        'train_rows': len(train_items),
        'val_rows': len(val_items),
        'test_rows': len(test_rows),
        'best_train_loss': round(float(eff_train_loss), 5) if eff_train_loss is not None else None,
        'best_val_loss': float(best_val_loss) if saved_best else None,
        'best_train_ppl': round(float(eff_train_ppl), 4) if eff_train_ppl is not None else None,
        'best_val_ppl': round(float(eff_val_ppl), 4) if eff_val_ppl is not None else None,
        'best_epoch': float(best_epoch),
        'duration_sec': duration_sec,
        'note': str(note or ''),
        'training_info': training_info,
        'val': cal_metrics,
        'test': test_metrics,
    }
    if metrics_out is not None:
        metrics_out.parent.mkdir(parents=True, exist_ok=True)
        metrics_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    return student, summary
