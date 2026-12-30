"""3-phase ROCm trainer for `StepPlannerStudent`, `ParamSelectorStudent`, and `ReadoutSelectorStudent`: SFT -> DAgger -> RL."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from collections.abc import Callable, Sequence
import contextlib
from contextlib import nullcontext
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

# Ensure repository root is importable when invoked as a script.
_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from nano_voice_agent.contract.splits import fuzzy_canonical_command
from nano_voice_agent.runtime.agentic.harness import format_agentic_context
from nano_voice_agent.runtime.agentic.set_state import decode_span_answers
from nano_voice_agent.runtime.agentic.speak_state import collate_speak_packed_numpy, decode_speak_to_response
from nano_voice_agent.runtime.agentic.types import (
    AGENTIC_MAX_TOKENS,
    CONTEXT_MODES,
    DEFAULT_CONTEXT_MODE,
    build_agentic_candidates,
    format_agentic_entity_texts,
    invalidate_entity_cache,
    normalize_context_mode,
    set_state_prompt_suffix,
)
from nano_voice_agent.runtime.trigger.action_packing import CHOICE_CHANNEL, NOUL_CHANNEL, collate_action_packed_numpy, decode_action_to_response
from nano_voice_agent.sim.env import AgenticEnv, EpisodeEval
from nano_voice_agent.sim.ha_sim import SimulatedHATools
from nano_voice_agent.training.agentic.augment import apply_empirical_stt_confusion
from nano_voice_agent.training.agentic.data_gen import (
    OracleEpisode,
    SetStateExample,
    StepperExample,
    load_or_build_dataset,
    materialize_dataset,
    sample_episodes,
)
from nano_voice_agent.training.agentic.calibration import CalibrationTracker
from nano_voice_agent.training.agentic.rl import RL_ALGOS, RLConfig, train_stepper_rl
from nano_voice_agent.training.agentic.students import (
    DEFAULT_ARCH_VERSION,
    DEFAULT_BACKBONE,
    DEFAULT_SPEAK_BACKBONE,
    StepPlannerStudent,
    ParamSelectorStudent,
    ReadoutSelectorStudent,
    _ORDINAL_CHOICE_SLOTS,
    build_stepper_valid_mask_np,
    collate_stepper_batch,
    collect_set_state_calibration,
    collect_speak_state_calibration,
    inactive_timer_slots,
    set_state_sequence_loss,
    set_state_sequence_loss_and_nll,
    set_state_sequence_nll,
    speak_state_sequence_loss,
    speak_state_sequence_loss_and_nll,
    speak_state_sequence_nll,
    stepper_action_index,
    stepper_batch_loss_and_nll,
    stepper_masked_flat_logits,
)


def _safe_ppl(nll: float) -> float:
    """Convert mean negative log-likelihood (nats) into bounded finite perplexity (`exp(clamp(nll, 0, 20))`)."""
    val = float(nll)
    if not math.isfinite(val):
        return math.exp(20.0)
    return math.exp(max(0.0, min(20.0, val)))


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.set_float32_matmul_precision('high')
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        except Exception:
            pass


def _resolve_device() -> torch.device:
    return torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')


def _autocast(device: torch.device):
    if device.type == 'cuda':
        return torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16)
    return nullcontext()


_LAYER_IDX_RE = re.compile(r'^encoder\.layers\.(\d+)\.')
_ONLINE_TENSE_SWAPS: tuple[tuple[str, str], ...] = (
    (r'\bturn on\b', 'turned on'),
    (r'\bturn off\b', 'turned off'),
    (r'\bopen\b', 'opened'),
    (r'\bmake\b', 'made'),
    (r'\bdim\b', 'dimmed'),
    (r'\bbrighten\b', 'brightened'),
)


def _make_optimizer(
    model: torch.nn.Module,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float = 0.01,
    *,
    head_weight_decay: float = 1e-3,
    llrd: float = 0.92,
):
    """Build AdamW with Layer-wise LR Decay (LLRD) on encoder layers and calibrated low weight decay."""
    layer_indices = [
        int(m.group(1))
        for name, _ in model.named_parameters()
        if (m := _LAYER_IDX_RE.match(name)) is not None
    ]
    num_layers = (max(layer_indices) + 1) if layer_indices else 0

    grouped: dict[tuple[float, float], list[torch.nn.Parameter]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        low = name.lower()
        is_no_decay = name.endswith('.bias') or 'norm' in low or 'layernorm' in low or 'embeddings' in low
        if name.startswith('encoder.'):
            wd = 0.0 if is_no_decay else float(weight_decay)
            m = _LAYER_IDX_RE.match(name)
            if m is not None and num_layers > 0 and llrd < 1.0:
                depth = (num_layers - 1) - int(m.group(1))
                lr = float(backbone_lr) * (float(llrd) ** depth)
            elif 'embeddings' in low and num_layers > 0 and llrd < 1.0:
                lr = float(backbone_lr) * (float(llrd) ** num_layers)
            else:
                lr = float(backbone_lr)
        else:
            wd = 0.0 if is_no_decay else float(head_weight_decay)
            lr = float(head_lr)
        grouped.setdefault((lr, wd), []).append(param)

    groups = [{'params': params, 'lr': lr, 'weight_decay': wd} for (lr, wd), params in grouped.items() if params]
    # Prefer fused GPU AdamW kernels on CUDA/ROCm to avoid ~20+ per-group kernel launches every step.
    first_param = next((p for g in groups for p in g['params']), None)
    if first_param is not None and first_param.device.type == 'cuda':
        try:
            return torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-6, fused=True)
        except (RuntimeError, TypeError, ValueError):
            pass
    return torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-6)


def _wsd_schedule(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    *,
    warmup_ratio: float = 0.10,
    stable_ratio: float = 0.50,
    min_lr_ratio: float = 0.05,
):
    """Warmup-Stable-Decay schedule: linear warmup, constant peak plateau, cosine anneal."""
    warmup = max(1, int(total_steps * warmup_ratio))
    stable_end = max(warmup, int(total_steps * (warmup_ratio + stable_ratio)))
    decay_steps = max(1, total_steps - stable_end)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        if step < stable_end:
            return 1.0
        progress = min(1.0, float(step - stable_end) / float(decay_steps))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class _ModelEMA:
    """Exponential Moving Average of model weights with fused `_foreach_lerp_` updates and zero extra forward compute."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.steps = 0
        self.shadow: dict[str, torch.Tensor] = {}
        self._shadow_refs: list[torch.Tensor] = []
        self._param_refs: list[torch.Tensor] = []
        # Cache direct tensor references once so updates avoid `state_dict()` allocations and per-param GPU launches.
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


def _iter_prefetched_batches(
    batches: Sequence[Any],
    collate_fn: Callable[[Any], tuple[dict[str, torch.Tensor], Any]],
    device: torch.device,
):
    """Collate and transfer each batch synchronously on the main thread (safe on Windows ROCm unified memory)."""
    for chunk in batches:
        tensors, meta = collate_fn(chunk)
        yield {k: v.to(device) for k, v in tensors.items()}, meta


_OOV_MEDIA_TITLES: tuple[str, ...] = (
    'Midnight and Echoes',
    'The Salt on Glass',
    'Rain on Tin Roofs',
    'Signal and Static',
    'Atlas and Ember',
    'Velvet Radio 94',
    'Paper Boats on Sunday',
    'The Copper Fox Podcast',
    'Solstice Over Kyoto',
    'Kestrel Morning Show',
    'Saffron and Smoke',
    'Starlight on 5th',
    'Blue Heron Sessions',
    'Cinder Block Blues',
    'Glass Harbor Live',
    'Quiet Storm Vol 2',
    'Neon Orchard',
    'Northern Lights and Rain',
    'Cedar Trail Mix',
    'Drifting Westward',
    'Amber and Ash',
    'Sunday Drive on Vinyl',
    'Silver Pines Acoustic',
    'Harbor Lights and Fog',
)
_OOV_SPAN_TOKENS: tuple[str, ...] = (
    'Vesper', 'Koval', 'Solis', 'Brindle', 'Tarkin', 'Marlow', 'Oakhaven', 'Halcyon',
    'Calypso', 'Monolith', 'Verbena', 'Kestrel', 'Bramble', 'Alder', 'Morrow', 'Sable',
)


def _online_oov_span_augment(
    context: str,
    questions: dict[str, Any],
    targets: dict[str, Any],
    rng: random.Random,
    *,
    prob: float = 0.15,
) -> tuple[str, dict[str, Any]]:
    """Swap an active extractive span (`media_query`) with an OOV phrase identically in `Q:` and `targets`."""
    if prob <= 0.0 or rng.random() >= prob:
        return context, targets

    # Find an active non-empty span target (e.g. `media_query`).
    span_qname: str | None = None
    old_span = ''
    for qname, qspec in questions.items():
        if qspec.get('type') == 'span' and targets.get(f'include_{qname}', True):
            val = targets.get(qname)
            if isinstance(val, str) and val.strip():
                span_qname = qname
                old_span = val.strip()
                break
    if not span_qname or not old_span:
        return context, targets

    lines = context.split('\n')
    q_idx = next((i for i, ln in enumerate(lines) if ln.startswith('Q:')), None)
    if q_idx is None:
        return context, targets
    q_body = lines[q_idx][2:]
    m = re.search(re.escape(old_span), q_body, flags=re.IGNORECASE)
    if m is None:
        return context, targets

    # Alternate full OOV multi-word titles (with `and`/`on`) and partial in-span token substitutions.
    old_toks = old_span.split()
    if len(old_toks) >= 2 and rng.random() < 0.50:
        new_toks = list(old_toks)
        n_swap = min(len(new_toks), rng.choice((1, 2)))
        for pos in rng.sample(range(len(new_toks)), k=n_swap):
            tok = rng.choice(_OOV_SPAN_TOKENS)
            new_toks[pos] = tok.lower() if new_toks[pos].islower() else tok
        new_span = ' '.join(new_toks)
    else:
        new_span = rng.choice(_OOV_MEDIA_TITLES)
        if q_body.islower():
            new_span = new_span.lower()

    if not new_span or new_span.lower() == old_span.lower():
        return context, targets

    new_q_body = q_body[: m.start()] + new_span + q_body[m.end() :]
    if new_span.lower() not in new_q_body.lower():
        return context, targets
    lines[q_idx] = 'Q:' + new_q_body
    new_targets = dict(targets)
    new_targets[span_qname] = new_span
    return '\n'.join(lines), new_targets


def _online_augment_q_line(
    text: str,
    rng: random.Random,
    *,
    extra_stt_confusions: dict[str, list[str]] | None = None,
) -> str:
    """Apply fast, label-preserving voice/STT jitter to a single `Q:` utterance line."""
    out = text
    # Past-tense Whisper verb hallucinations ("turn on" -> "turned on", "open" -> "opened").
    if rng.random() < 0.25:
        pat, rep = rng.choice(_ONLINE_TENSE_SWAPS)
        out = re.sub(pat, rep, out, count=1, flags=re.IGNORECASE)
    # Train-mined empirical STT confusion swap when available.
    if extra_stt_confusions and rng.random() < 0.20:
        out = apply_empirical_stt_confusion(rng, out, extra_stt_confusions)
    # Toggle `%` vs ` percent` on numeric percentages.
    if rng.random() < 0.30:
        if re.search(r'\d+\s+percent\b', out, flags=re.IGNORECASE):
            out = re.sub(r'(\d+)\s+percent\b', r'\1%', out, count=1, flags=re.IGNORECASE)
        elif re.search(r'\d+%', out):
            out = re.sub(r'(\d+)%', r'\1 percent', out, count=1)
    # Mild mid-utterance filler ("the " -> "uh the ") or polite prefix.
    if rng.random() < 0.15 and ' the ' in out:
        filler = rng.choice(('uh', 'um'))
        out = out.replace(' the ', f' {filler} the ', 1)
    elif rng.random() < 0.12 and not out.lower().startswith(('please ', 'can you ', 'could you ', 'if ', 'what', 'is ', 'are ')):
        out = rng.choice(('please ', 'can you ', 'hey ')) + out
    # Casing and trailing period jitter.
    if rng.random() < 0.35:
        out = out.lower()
    if out.endswith('.') and rng.random() < 0.40:
        out = out[:-1]
    elif not out.endswith(('?', '.', '!')) and rng.random() < 0.20:
        out = out + '.'
    return out


def _online_augment_context(
    context: str,
    rng: random.Random,
    *,
    prob: float = 0.40,
    protected_spans: Sequence[str] = (),
    extra_stt_confusions: dict[str, list[str]] | None = None,
) -> str:
    """Augment only the active `Q:` line of a packed agentic context string, preserving any `protected_spans`."""
    if prob <= 0.0 or rng.random() >= prob:
        return context
    lines = context.split('\n')
    changed = False
    for idx, line in enumerate(lines):
        if line.startswith('Q:'):
            cand_q = _online_augment_q_line(line[2:], rng, extra_stt_confusions=extra_stt_confusions)
            if protected_spans:
                low_q = cand_q.lower()
                if any(sp.strip().lower() not in low_q for sp in protected_spans if sp and sp.strip()):
                    return context
            lines[idx] = 'Q:' + cand_q
            changed = True
            break
    return '\n'.join(lines) if changed else context


def _permute_set_questions(
    questions: dict[str, Any],
    rng: random.Random,
    *,
    prob: float = 0.65,
) -> dict[str, Any]:
    """Shuffle question order and unordered choice option order while preserving ordinal numeric order."""
    if prob <= 0.0 or rng.random() >= prob or len(questions) <= 1:
        return questions
    keys = list(questions.keys())
    rng.shuffle(keys)
    out: dict[str, Any] = {}
    for k in keys:
        spec = questions[k]
        if (
            spec.get('type') == 'choice'
            and k not in _ORDINAL_CHOICE_SLOTS
            and isinstance(spec.get('choices'), dict)
            and len(spec['choices']) > 1
            and rng.random() < prob
        ):
            ckeys = list(spec['choices'].keys())
            rng.shuffle(ckeys)
            out[k] = {**spec, 'choices': {ck: spec['choices'][ck] for ck in ckeys}}
        else:
            out[k] = spec
    return out


def _stepper_balance_key(ex: Any) -> str:
    """Group key `op:real|sim` for mild op/source balancing in `train_stepper_sft`."""
    op = str(getattr(ex, 'target_op', '') or 'unknown')
    fam = str(getattr(ex, 'family', '') or '')
    src = 'real' if fam.startswith('real') else 'sim'
    return f'{op}:{src}'


def _epoch_sim_frac(
    ep: int,
    epochs: int,
    *,
    base_frac: float = 1.0,
    anneal_end_frac: float = 0.35,
) -> float:
    """Keep `base_frac` sim early, then linearly anneal down to `anneal_end_frac` during final LR-decay epochs."""
    start_f = max(0.05, min(1.0, float(base_frac)))
    end_f = max(0.05, min(start_f, float(anneal_end_frac)))
    if epochs < 4 or end_f >= start_f - 1e-3:
        return start_f
    anneal_start = max(2, int(math.ceil(epochs * 0.60)))
    if ep < anneal_start:
        return start_f
    span = max(1, epochs - anneal_start + 1)
    prog = min(1.0, float(ep - anneal_start + 1) / float(span))
    return start_f + (end_f - start_f) * prog


class _RotatingSimDeck:
    """Keep 100% of real/real_aug/llm_aug/DAgger examples every epoch while rotating/annealing synthetic sim slices."""

    def __init__(self, examples: Sequence[Any], *, sim_epoch_frac: float = 1.0) -> None:
        self.total_n = len(examples)
        self.sim_epoch_frac = max(0.05, min(1.0, float(sim_epoch_frac)))
        self.pinned: list[int] = []
        self.sim: list[int] = []
        for idx, ex in enumerate(examples):
            src = str(getattr(ex, 'source', 'sim') or 'sim').strip().lower()
            fam = str(getattr(ex, 'family', '') or '')
            if src in ('real', 'real_aug', 'llm_aug', 'dagger') or fam.startswith(('real', 'dagger', 'failure_', 'cap_')):
                self.pinned.append(idx)
            else:
                self.sim.append(idx)
        # Bypass rotation on tiny datasets (e.g. unit tests) unless explicitly active on a large sim pool.
        self.active = self.sim_epoch_frac < 0.999 and len(self.sim) > 64
        self._deck: list[int] = []
        self._cursor = 0

    def next_indices(self, rng: random.Random, *, sim_frac: float | None = None) -> list[int]:
        """Return this epoch's index subset: all pinned examples plus the next rotating synthetic slice."""
        eff_frac = self.sim_epoch_frac if sim_frac is None else max(0.05, min(1.0, float(sim_frac)))
        # Keep 100% of data on tiny sets or when no real/pinned examples exist and base frac is 1.0.
        if eff_frac >= 0.999 or len(self.sim) <= 64 or (not self.pinned and not self.active):
            return list(range(self.total_n))
        take = max(1, min(len(self.sim), int(round(len(self.sim) * eff_frac))))
        chosen: list[int] = []
        while len(chosen) < take:
            if not self._deck or self._cursor >= len(self._deck):
                self._deck = list(self.sim)
                rng.shuffle(self._deck)
                self._cursor = 0
            rem = take - len(chosen)
            end = min(len(self._deck), self._cursor + rem)
            chosen.extend(self._deck[self._cursor : end])
            self._cursor = end
        return [*self.pinned, *chosen]


def _build_balanced_indices(
    examples: Sequence[Any],
    *,
    alpha: float = 0.5,
    max_repeat: float = 3.0,
    rng: random.Random,
    key_fn: Callable[[Any], str] | None = None,
) -> list[int]:
    """Return temperature-scaled group-balanced training indices (`p_g ~ n_g^alpha`) capped at `max_repeat`."""
    n = len(examples)
    if n == 0 or alpha >= 1.0:
        return list(range(n))
    by_grp: dict[str, list[int]] = {}
    for idx, ex in enumerate(examples):
        grp = key_fn(ex) if key_fn is not None else str(getattr(ex, 'family', 'default') or 'default')
        by_grp.setdefault(grp, []).append(idx)
    if len(by_grp) <= 1:
        return list(range(n))

    counts = {g: len(idxs) for g, idxs in by_grp.items()}
    # Anchor to the sample-weighted median group size so count-1 stray families do not suppress upsampling.
    sorted_cnts = sorted(counts.values())
    half = 0.5 * float(n)
    cum = 0.0
    anchor_cnt = float(sorted_cnts[-1])
    for c in sorted_cnts:
        cum += float(c)
        if cum >= half:
            anchor_cnt = float(c)
            break
    out: list[int] = []
    for grp, idxs in by_grp.items():
        cnt = len(idxs)
        ratio = (anchor_cnt / max(1.0, float(cnt))) ** (1.0 - float(alpha))
        mult = max(1.0, min(float(max_repeat), ratio))
        whole = int(mult)
        frac = mult - whole
        for _ in range(whole):
            out.extend(idxs)
        if frac > 0.0:
            extra = int(round(frac * cnt))
            if extra > 0:
                out.extend(rng.sample(idxs, min(extra, cnt)))
    return out


def _stepper_consistency_kl(
    g1: torch.Tensor,
    e1: torch.Tensor,
    g2: torch.Tensor,
    e2: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute NaN-safe symmetric KL consistency between clean and noisy Stepper action distributions."""
    bsz = g1.size(0)
    flat1 = torch.cat([g1.float(), e1.float().reshape(bsz, -1)], dim=1).masked_fill(~valid_mask, float('-inf'))
    flat2 = torch.cat([g2.float(), e2.float().reshape(bsz, -1)], dim=1).masked_fill(~valid_mask, float('-inf'))
    lp1 = F.log_softmax(flat1, dim=1)
    lp2 = F.log_softmax(flat2, dim=1)
    safe_lp1 = torch.where(valid_mask, lp1, torch.zeros_like(lp1))
    safe_lp2 = torch.where(valid_mask, lp2, torch.zeros_like(lp2))
    p1 = torch.where(valid_mask, safe_lp1.exp(), torch.zeros_like(safe_lp1))
    p2 = torch.where(valid_mask, safe_lp2.exp(), torch.zeros_like(safe_lp2))
    kl12 = (p1 * (safe_lp1 - safe_lp2)).sum(dim=1)
    kl21 = (p2 * (safe_lp2 - safe_lp1)).sum(dim=1)
    return (0.5 * (kl12 + kl21)).mean()


def _set_state_rdrop_kl(
    logits1: torch.Tensor,
    logits2: torch.Tensor,
    seqs: Sequence[Any],
) -> torch.Tensor | None:
    """Compute symmetric KL consistency between two dropout forward passes over choice & noul heads."""
    terms: list[torch.Tensor] = []
    for i, seq in enumerate(seqs):
        row1 = logits1[i].float()
        row2 = logits2[i].float()
        noul_idx: list[int] = []
        for sl in seq.slices:
            if sl.q_type == 'choice' and len(sl.option_names) >= 2:
                z1 = row1[sl.start : sl.end, CHOICE_CHANNEL]
                z2 = row2[sl.start : sl.end, CHOICE_CHANNEL]
                lp1 = F.log_softmax(z1, dim=0)
                lp2 = F.log_softmax(z2, dim=0)
                p1 = lp1.exp()
                p2 = lp2.exp()
                kl = 0.5 * ((p1 * (lp1 - lp2)).sum() + (p2 * (lp2 - lp1)).sum())
                terms.append(kl)
            elif sl.q_type == 'noul':
                noul_idx.append(sl.start)
        if noul_idx:
            z1 = row1[noul_idx, NOUL_CHANNEL]
            z2 = row2[noul_idx, NOUL_CHANNEL]
            p1 = torch.sigmoid(z1).clamp(1e-6, 1.0 - 1e-6)
            p2 = torch.sigmoid(z2).clamp(1e-6, 1.0 - 1e-6)
            kl12 = p1 * (p1.log() - p2.log()) + (1.0 - p1) * ((1.0 - p1).log() - (1.0 - p2).log())
            kl21 = p2 * (p2.log() - p1.log()) + (1.0 - p2) * ((1.0 - p2).log() - (1.0 - p1).log())
            terms.append(0.5 * (kl12 + kl21).mean())
    return torch.stack(terms).mean() if terms else None


def _speak_state_rdrop_kl(
    logits1: torch.Tensor,
    logits2: torch.Tensor,
    seqs: Sequence[Any],
) -> torch.Tensor | None:
    """Compute symmetric binary KL consistency between two dropout forward passes over `speak_*` markers."""
    terms: list[torch.Tensor] = []
    for i, seq in enumerate(seqs):
        n = len(seq.question_names)
        if n <= 0:
            continue
        z1 = logits1[i, :n].float()
        z2 = logits2[i, :n].float()
        p1 = torch.sigmoid(z1).clamp(1e-6, 1.0 - 1e-6)
        p2 = torch.sigmoid(z2).clamp(1e-6, 1.0 - 1e-6)
        kl12 = p1 * (p1.log() - p2.log()) + (1.0 - p1) * ((1.0 - p1).log() - (1.0 - p2).log())
        kl21 = p2 * (p2.log() - p1.log()) + (1.0 - p2) * ((1.0 - p2).log() - (1.0 - p1).log())
        terms.append(0.5 * (kl12 + kl21).mean())
    return torch.stack(terms).mean() if terms else None


def _make_length_bucketed_batches(items: list, length_fn, batch_size: int, rng: random.Random) -> list[list]:
    """Group similarly-sized sequences into batches with noisy length sorting to minimize padding waste."""
    noisy = sorted(items, key=lambda x: length_fn(x) + rng.uniform(-16.0, 16.0))
    batches = [noisy[i : i + batch_size] for i in range(0, len(noisy), batch_size)]
    rng.shuffle(batches)
    return batches


# ---------------------------------------------------------------------------
# Phase 1: Supervised Oracle SFT (SetState + SpeakState + Stepper)
# ---------------------------------------------------------------------------


def _count_real_sim(examples: Sequence[Any]) -> dict[str, int]:
    """Count total, real-log, synthetic-sim, and DAgger-harvested examples by family prefix."""
    real = sim = dagger = 0
    for ex in examples:
        fam = str(getattr(ex, 'family', '') or '')
        if fam.startswith('dagger'):
            dagger += 1
        elif fam.startswith('real'):
            real += 1
        else:
            sim += 1
    return {'total': len(examples), 'real': real, 'sim': sim, 'dagger': dagger}


def _eval_stepper_accuracy(
    model: StepPlannerStudent,
    examples: Sequence[StepperExample],
    device: torch.device,
    batch_size: int = 128,
    *,
    _prepacked: Sequence[tuple[dict[str, np.ndarray], StepperExample]] | None = None,
) -> dict[str, float]:
    """Evaluate `StepPlannerStudent` accuracy (overall + per-op), masked CE loss, perplexity, and calibration."""
    model.eval()
    correct = 0
    total = 0
    cal = CalibrationTracker()
    per_op_correct: Counter[str] = Counter()
    per_op_total: Counter[str] = Counter()
    per_op_loss_sum: dict[str, float] = {}
    per_op_loss_cnt: Counter[str] = Counter()
    real_loss_sum = sim_loss_sum = 0.0
    real_loss_cnt = sim_loss_cnt = 0
    pad_id = model.special_ids['pad_id']

    # Reuse pre-packed & length-bucketed validation items when supplied so EMA/epoch evals skip re-packing.
    if _prepacked is not None:
        ordered = _prepacked
    else:
        ordered = sorted(
            ((model.pack(ex.context, ex.candidates), ex) for ex in examples),
            key=lambda it: int(it[0]['input_ids'].shape[1]),
        )

    with torch.inference_mode():
        for start in range(0, len(ordered), batch_size):
            chunk = ordered[start : start + batch_size]
            feeds = [it[0] for it in chunk]
            exs = [it[1] for it in chunk]
            batch = {k: v.to(device) for k, v in collate_stepper_batch(feeds, pad_id).items()}
            with _autocast(device):
                g_logits, e_logits = model(**batch)
            # Transfer the entire batch to CPU once to avoid O(N) GPU syncs during per-example decoding.
            g_cpu = g_logits.detach().float().cpu()
            e_cpu = e_logits.detach().float().cpu()
            for i, ex in enumerate(exs):
                flat = stepper_masked_flat_logits(g_cpu[i], e_cpu[i], ex.candidates)
                pred_idx = int(flat.argmax().item())
                want_idx = stepper_action_index(ex.target_op, ex.target_entity_id, ex.candidates)
                # Compute masked cross-entropy loss and calibration stats over valid unmasked actions only.
                valid = flat > -1e8
                v_logits = flat[valid]
                v_idx = int(valid[:want_idx].sum().item())
                if 0 <= v_idx < v_logits.numel():
                    nll_i = cal.add_categorical_logits(v_logits.numpy(), v_idx)
                    per_op_loss_sum[ex.target_op] = per_op_loss_sum.get(ex.target_op, 0.0) + nll_i
                    per_op_loss_cnt[ex.target_op] += 1
                    is_real = str(getattr(ex, 'family', '') or '').startswith('real')
                    if is_real:
                        real_loss_sum += nll_i
                        real_loss_cnt += 1
                    else:
                        sim_loss_sum += nll_i
                        sim_loss_cnt += 1
                ok = pred_idx == want_idx
                correct += int(ok)
                total += 1
                per_op_total[ex.target_op] += 1
                per_op_correct[ex.target_op] += int(ok)

    cal_summary = cal.summarize()
    metrics = {
        'acc': correct / max(1, total),
        'loss': cal_summary['nll'],
        'ppl': cal_summary['ppl'],
        'calibrated_ppl': cal_summary['calibrated_ppl'],
        'cal_temp': cal_summary['cal_temp'],
        'uniform_ppl': cal_summary['uniform_ppl'],
        'ce_skill': cal_summary['ce_skill'],
        'ece': cal_summary['ece'],
    }
    if real_loss_cnt > 0:
        metrics['ppl_real'] = _safe_ppl(real_loss_sum / real_loss_cnt)
    if sim_loss_cnt > 0:
        metrics['ppl_sim'] = _safe_ppl(sim_loss_sum / sim_loss_cnt)
    for op, cnt in sorted(per_op_total.items()):
        metrics[f'acc_{op}'] = per_op_correct[op] / max(1, cnt)
        if per_op_loss_cnt[op] > 0:
            metrics[f'ppl_{op}'] = _safe_ppl(per_op_loss_sum[op] / per_op_loss_cnt[op])
    return metrics


def train_stepper_sft(
    model: StepPlannerStudent,
    train_examples: Sequence[StepperExample],
    val_examples: Sequence[StepperExample],
    *,
    device: torch.device,
    epochs: int = 5,
    batch_size: int = 16,
    backbone_lr: float = 8e-5,
    head_lr: float = 3e-4,
    weight_decay: float = 0.01,
    llrd: float = 0.92,
    label_smoothing: float = 0.012,
    balance_alpha: float = 0.65,
    online_aug_prob: float = 0.30,
    consistency_alpha: float = 0.25,
    consistency_start_epoch: int | None = None,
    ema_decay: float = 0.995,
    stable_ratio: float = 0.15,
    sim_epoch_frac: float = 1.0,
    sim_anneal_end_frac: float = 0.35,
    stt_confusions: dict[str, list[str]] | None = None,
    init_best_acc: float = -1.0,
    seed: int = 42,
    label: str = 'stepper_sft',
    save_path: Path | None = None,
    metrics_cb: Callable[[dict[str, Any]], None] | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    out_stats: dict[str, Any] | None = None,
    note: str = '',
    method: str = 'sft',
) -> float:
    """Train `StepPlannerStudent` with op/source balancing, Sim->Real annealing, clean<->noisy KL, WSD, and EMA."""
    t_start = time.perf_counter()
    rng = random.Random(seed)
    pad_id = model.special_ids['pad_id']
    eff_cons_start = (
        max(1, int(consistency_start_epoch))
        if consistency_start_epoch is not None
        else (max(1, epochs - 1) if epochs >= 4 else 1)
    )
    # Estimate exact total WSD steps across the annealed per-epoch schedule.
    est_deck = _RotatingSimDeck(train_examples, sim_epoch_frac=sim_epoch_frac)
    est_rng = random.Random(seed)
    total_est_steps = 0
    for ep_i in range(1, epochs + 1):
        ep_frac = _epoch_sim_frac(ep_i, epochs, base_frac=sim_epoch_frac, anneal_end_frac=sim_anneal_end_frac)
        est_pool = est_deck.next_indices(est_rng, sim_frac=ep_frac)
        est_sub = [train_examples[i] for i in est_pool]
        est_indices = _build_balanced_indices(
            est_sub,
            alpha=balance_alpha,
            max_repeat=2.0,
            rng=est_rng,
            key_fn=_stepper_balance_key,
        )
        total_est_steps += max(1, math.ceil(len(est_indices) / batch_size))
    sim_deck = _RotatingSimDeck(train_examples, sim_epoch_frac=sim_epoch_frac)
    opt = _make_optimizer(model, backbone_lr=backbone_lr, head_lr=head_lr, weight_decay=weight_decay, llrd=llrd)
    sched = _wsd_schedule(
        opt,
        total_steps=max(1, total_est_steps),
        warmup_ratio=0.08,
        stable_ratio=stable_ratio,
        min_lr_ratio=0.01,
    )
    ema = _ModelEMA(model, decay=ema_decay) if ema_decay > 0.0 else None

    train_split = _count_real_sim(train_examples)
    val_split = _count_real_sim(val_examples)
    best_score = (float(init_best_acc), float('-inf'))
    best_acc = float(init_best_acc)
    best_epoch = 0
    best_train_loss: float | None = None
    best_train_ppl: float | None = None
    best_val_metrics: dict[str, float] = {}
    best_used_ema = False
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def _make_training_info() -> dict[str, Any]:
        return {
            'stage': label,
            'method': method,
            'epochs': int(epochs),
            'best_epoch': int(best_epoch),
            'duration_sec': round(time.perf_counter() - t_start, 2),
            'train_loss': round(float(best_train_loss), 5) if best_train_loss is not None else None,
            'val_loss': round(float(best_val_metrics['loss']), 5) if 'loss' in best_val_metrics else None,
            'train_ppl': round(float(best_train_ppl), 4) if best_train_ppl is not None else None,
            'val_ppl': round(float(best_val_metrics['ppl']), 4) if 'ppl' in best_val_metrics else None,
            'accuracy': round(float(best_acc), 5) if best_acc >= 0.0 else None,
            'primary_metric': 'val_acc',
            'breakdown': {
                **{k: round(float(v), 5) for k, v in best_val_metrics.items() if k != 'loss'},
                'used_ema': bool(best_used_ema),
            },
            'samples': {
                'train': len(train_examples),
                'val': len(val_examples),
                'train_real': train_split['real'],
                'train_sim': train_split['sim'],
                'train_dagger': train_split['dagger'],
                'val_real': val_split['real'],
                'val_sim': val_split['sim'],
            },
            'hyperparams': {
                'batch_size': int(batch_size),
                'backbone_lr': float(backbone_lr),
                'head_lr': float(head_lr),
                'weight_decay': float(weight_decay),
                'llrd': float(llrd),
                'label_smoothing': float(label_smoothing),
                'balance_alpha': float(balance_alpha),
                'online_aug_prob': float(online_aug_prob),
                'consistency_alpha': float(consistency_alpha),
                'sim_anneal_end_frac': float(sim_anneal_end_frac),
                'ema_decay': float(ema_decay),
                'seed': int(seed),
            },
            'note': str(note or ''),
        }

    # Pre-pack validation examples once (length-sorted) and cache un-augmented training feeds across epochs.
    val_prepacked = sorted(
        ((model.pack(ex.context, ex.candidates), ex) for ex in val_examples),
        key=lambda it: int(it[0]['input_ids'].shape[1]),
    )
    base_packed_cache: dict[int, dict[str, np.ndarray]] = {}

    def _collate_stepper_train(chunk: list[Any]) -> tuple[dict[str, torch.Tensor], tuple[int, dict[str, torch.Tensor] | None, bool]]:
        is_paired = len(chunk[0]) == 3
        if is_paired:
            feeds1 = [item[0] for item in chunk]
            feeds2 = [item[1] for item in chunk]
            exs = [item[2] for item in chunk]
            max_len = max(
                max(int(f['input_ids'].shape[1]) for f in feeds1),
                max(int(f['input_ids'].shape[1]) for f in feeds2),
            )
            fuse_2b = max_len <= 512
            if fuse_2b:
                collated = collate_stepper_batch([*feeds1, *feeds2], pad_id)
                batch2 = None
            else:
                collated = collate_stepper_batch(feeds1, pad_id)
                batch2 = collate_stepper_batch(feeds2, pad_id)
        else:
            feeds1 = [item[0] for item in chunk]
            exs = [item[1] for item in chunk]
            collated = collate_stepper_batch(feeds1, pad_id)
            batch2 = None
            fuse_2b = False
        max_ent = int(collated['ent_pos'].shape[1])
        valid_np = build_stepper_valid_mask_np([ex.candidates for ex in exs], max_ent)
        targets_np = np.asarray(
            [stepper_action_index(ex.target_op, ex.target_entity_id, ex.candidates) for ex in exs],
            dtype=np.int64,
        )
        collated['_valid_mask'] = torch.from_numpy(valid_np)
        collated['_target_indices'] = torch.from_numpy(targets_np)
        return collated, (len(exs), batch2, fuse_2b)

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        eff_cons = float(consistency_alpha) if (consistency_alpha > 0.0 and ep >= eff_cons_start) else 0.0
        # Select 100% of real/real_aug/llm_aug/DAgger + this epoch's annealed sim slice, then balance op/source groups.
        ep_sim_frac = _epoch_sim_frac(ep, epochs, base_frac=sim_epoch_frac, anneal_end_frac=sim_anneal_end_frac)
        epoch_pool = sim_deck.next_indices(rng, sim_frac=ep_sim_frac)
        pool_exs = [train_examples[i] for i in epoch_pool]
        ep_rel = _build_balanced_indices(
            pool_exs,
            alpha=balance_alpha,
            max_repeat=2.0,
            rng=rng,
            key_fn=_stepper_balance_key,
        )
        ep_indices = [epoch_pool[r] for r in ep_rel]
        packed: list[Any] = []
        for idx in ep_indices:
            ex = train_examples[idx]
            if eff_cons > 0.0:
                feed1 = base_packed_cache.get(idx)
                if feed1 is None:
                    feed1 = model.pack(ex.context, ex.candidates)
                    base_packed_cache[idx] = feed1
                ctx2 = _online_augment_context(ex.context, rng, prob=1.0, extra_stt_confusions=stt_confusions)
                feed2 = feed1 if ctx2 == ex.context else model.pack(ctx2, ex.candidates)
                packed.append((feed1, feed2, ex))
            else:
                ctx = _online_augment_context(ex.context, rng, prob=online_aug_prob, extra_stt_confusions=stt_confusions)
                if ctx == ex.context:
                    feed = base_packed_cache.get(idx)
                    if feed is None:
                        feed = model.pack(ex.context, ex.candidates)
                        base_packed_cache[idx] = feed
                else:
                    feed = model.pack(ctx, ex.candidates)
                packed.append((feed, ex))
        batches = _make_length_bucketed_batches(
            packed,
            lambda it: max(int(it[0]['input_ids'].shape[1]), int(it[1]['input_ids'].shape[1])) if len(it) == 3 else int(it[0]['input_ids'].shape[1]),
            batch_size,
            rng,
        )
        running_loss = 0.0
        train_nll_t = torch.zeros((), device=device, dtype=torch.float32)
        train_nll_cnt = 0
        n_batches = 0
        total_batches = max(1, len(batches))

        for b_idx, (batch_all, (ex_cnt, batch2_cpu, fuse_2b)) in enumerate(_iter_prefetched_batches(batches, _collate_stepper_train, device), start=1):
            valid_mask = batch_all.pop('_valid_mask')
            target_indices = batch_all.pop('_target_indices')

            opt.zero_grad(set_to_none=True)
            with _autocast(device):
                if eff_cons > 0.0 and fuse_2b:
                    g_2b, e_2b = model(**batch_all)
                    g_logits, g_logits2 = g_2b.chunk(2, dim=0)
                    e_logits, e_logits2 = e_2b.chunk(2, dim=0)
                else:
                    g_logits, e_logits = model(**batch_all)
                    if eff_cons > 0.0:
                        b2_dev = {k: v.to(device) for k, v in batch2_cpu.items()} if batch2_cpu is not None else batch_all
                        g_logits2, e_logits2 = model(**b2_dev)
                    else:
                        g_logits2 = e_logits2 = None

                loss, batch_nll = stepper_batch_loss_and_nll(
                    g_logits,
                    e_logits,
                    valid_mask,
                    target_indices,
                    label_smoothing=label_smoothing,
                )
                if eff_cons > 0.0 and g_logits2 is not None and e_logits2 is not None:
                    loss2, batch_nll2 = stepper_batch_loss_and_nll(
                        g_logits2,
                        e_logits2,
                        valid_mask,
                        target_indices,
                        label_smoothing=label_smoothing,
                    )
                    kl = _stepper_consistency_kl(g_logits, e_logits, g_logits2, e_logits2, valid_mask)
                    loss = 0.5 * (loss + loss2) + eff_cons * kl
                    batch_nll = 0.5 * (batch_nll + batch_nll2)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if ema is not None:
                ema.update(model)
            # One sync per step prevents Windows WDDM GPU command-queue backlog / TDR timeouts.
            running_loss += float(loss.item())
            train_nll_t += batch_nll
            train_nll_cnt += ex_cnt
            n_batches += 1
            if progress_cb is not None:
                frac = ((ep - 1) + (b_idx / total_batches) * 0.92) / max(1, epochs)
                progress_cb({
                    'epoch': ep,
                    'epochs_total': epochs,
                    'step': b_idx,
                    'steps_total': total_batches,
                    'phase_fraction': frac,
                    'detail': f'Epoch {ep}/{epochs} · batch {b_idx}/{total_batches}',
                })

        train_nll_sum = float(train_nll_t.item())
        raw_val = _eval_stepper_accuracy(model, val_examples, device, _prepacked=val_prepacked)
        val = raw_val
        used_ema = False
        if ema is not None and ep >= 2:
            with ema.apply_to(model):
                ema_val = _eval_stepper_accuracy(model, val_examples, device, _prepacked=val_prepacked)
            if (ema_val['acc'], -ema_val['loss']) > (raw_val['acc'], -raw_val['loss']):
                val = ema_val
                used_ema = True

        dt = time.perf_counter() - t0
        avg_loss = running_loss / max(1, n_batches)
        train_ppl = _safe_ppl(train_nll_sum / max(1, train_nll_cnt))
        val_ppl = val['ppl']
        if progress_cb is not None:
            progress_cb({
                'epoch': ep,
                'epochs_total': epochs,
                'step': total_batches,
                'steps_total': total_batches,
                'phase_fraction': ep / max(1, epochs),
                'detail': f'Epoch {ep}/{epochs} · val_acc={val["acc"] * 100:.1f}% · ppl={val_ppl:.2f}',
                'force': True,
            })
        ema_tag = ' [ema]' if used_ema else ''
        print(
            f'[{label}] epoch {ep}/{epochs} ({dt:.1f}s) '
            f'loss={avg_loss:.4f} val_loss={val["loss"]:.4f} '
            f'ppl={train_ppl:.3f} val_ppl={val_ppl:.3f} '
            f'cal_ppl={val.get("calibrated_ppl", val_ppl):.3f} '
            f'val_acc={val["acc"]:.4f} '
            + ' '.join(
                f'{k}={v:.3f}'
                for k, v in val.items()
                if k.startswith('acc_')
            )
            + ema_tag,
            flush=True,
        )
        if metrics_cb is not None:
            metrics_cb({
                'epoch': ep,
                f'{label}/loss': avg_loss,
                f'{label}/val_loss': val['loss'],
                f'{label}/train_ppl': train_ppl,
                f'{label}/val_ppl': val_ppl,
                f'{label}/val_acc': val['acc'],
                **{f'{label}/{k}': v for k, v in val.items() if k not in ('acc', 'loss', 'ppl')},
            })
        cand_score = (val['acc'], -val['loss'])
        if cand_score >= best_score:
            best_score = cand_score
            best_acc = val['acc']
            best_epoch = ep
            best_train_loss = avg_loss
            best_train_ppl = train_ppl
            best_val_metrics = dict(val)
            best_used_ema = used_ema
            if used_ema and ema is not None:
                with ema.apply_to(model):
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if save_path is not None:
                torch.save(
                    {
                        'arch': 'agentic_stepper',
                        'arch_version': getattr(model, 'arch_version', 1),
                        'base': model.base,
                        'max_tokens': model.max_tokens,
                        'context_mode': model.context_mode,
                        'val_acc': best_acc,
                        'val_loss': val['loss'],
                        'val_ppl': val_ppl,
                        'training_info': _make_training_info(),
                        'state_dict': best_state,
                    },
                    save_path,
                )

    model.load_state_dict(best_state)
    model.to(device)
    if out_stats is not None:
        out_stats.clear()
        out_stats.update(_make_training_info())
    return best_acc


def _prepack_set_state_val(
    model: ParamSelectorStudent,
    examples: Sequence[Any],
) -> tuple[list[tuple[Any, int]], list[list[str]]]:
    """Pack and length-sort `set_state` validation sequences once for reuse across epochs and EMA evals."""
    all_seqs: list[tuple[Any, int]] = []
    empty_choices: list[list[str]] = [[] for _ in range(len(examples))]
    for ex_idx, ex in enumerate(examples):
        for seq in model.pack(ex.context, ex.questions):
            if seq.empty_choice_names:
                empty_choices[ex_idx].extend(seq.empty_choice_names)
            if seq.marker_pos or any(sl.q_type == 'span' for sl in seq.slices):
                all_seqs.append((seq, ex_idx))
    all_seqs.sort(key=lambda item: len(item[0].input_ids))
    return all_seqs, empty_choices


def _eval_set_state_metrics(
    model: ParamSelectorStudent,
    examples: Sequence[Any],
    device: torch.device,
    *,
    batch_size: int = 128,
    _prepacked: tuple[list[tuple[Any, int]], list[list[str]]] | None = None,
) -> dict[str, float]:
    """Batched evaluation returning exact match (canonical & strict), val loss, perplexity, choice acc, and noul F1."""
    from nano_voice_agent.runtime.types import ChoiceAnswer, SystemOneResponse

    model.eval()
    pad_id = model.special_ids['pad_id']
    n = len(examples)
    if n == 0:
        return {
            'exact': 0.0,
            'strict_exact': 0.0,
            'loss': 0.0,
            'ppl': 1.0,
            'calibrated_ppl': 1.0,
            'cal_temp': 1.0,
            'uniform_ppl': 1.0,
            'ce_skill': 1.0,
            'ece': 0.0,
            'choice_acc': 0.0,
            'noul_f1': 0.0,
            'span_em': 0.0,
            'exact_sim': 0.0,
            'exact_real': 0.0,
        }

    # Reuse pre-packed & length-sorted validation sequences when provided to avoid re-tokenizing every epoch.
    all_seqs, empty_choices = _prepacked if _prepacked is not None else _prepack_set_state_val(model, examples)
    merged_resps = [SystemOneResponse() for _ in range(n)]
    for ex_idx, names in enumerate(empty_choices):
        for name in names:
            merged_resps[ex_idx][name] = ChoiceAnswer([])

    val_losses: list[float] = []
    cal = CalibrationTracker()
    head_nll: dict[str, float] = {'choice': 0.0, 'noul': 0.0, 'span': 0.0}
    head_cnt: dict[str, int] = {'choice': 0, 'noul': 0, 'span': 0}
    real_nll_sum = sim_nll_sum = 0.0
    real_nll_cnt = sim_nll_cnt = 0
    with torch.inference_mode():
        for start in range(0, len(all_seqs), batch_size):
            chunk = all_seqs[start : start + batch_size]
            seqs = [item[0] for item in chunk]
            feed_np = collate_action_packed_numpy(seqs, pad_id)
            batch = {k: torch.from_numpy(v).to(device) for k, v in feed_np.items()}
            with _autocast(device):
                out = model(**batch)
            if isinstance(out, tuple):
                logits, span_logits = out
            else:
                logits, span_logits = out, None
            # Transfer batch logits to CPU once so loss, calibration, and decoding trigger zero per-example GPU syncs.
            logits_cpu = logits.detach().float().cpu()
            span_cpu = span_logits.detach().float().cpu() if span_logits is not None else None
            logits_np = logits_cpu.numpy()
            span_np = span_cpu.numpy() if span_cpu is not None else None
            for i, (seq, ex_idx) in enumerate(chunk):
                span_row = span_cpu[i] if span_cpu is not None else None
                l_i = set_state_sequence_loss(
                    logits_cpu[i],
                    seq,
                    examples[ex_idx].targets,
                    span_logits_row=span_row,
                )
                if l_i is not None:
                    val_losses.append(float(l_i.item()))
                by_head = collect_set_state_calibration(
                    logits_cpu[i],
                    seq,
                    examples[ex_idx].targets,
                    cal,
                    span_logits_row=span_row,
                )
                seq_nll = 0.0
                seq_cnt = 0
                for h_name, (hn, hc) in by_head.items():
                    head_nll[h_name] += hn
                    head_cnt[h_name] += hc
                    seq_nll += hn
                    seq_cnt += hc
                is_real = str(getattr(examples[ex_idx], 'family', '') or '').startswith('real')
                if is_real:
                    real_nll_sum += seq_nll
                    real_nll_cnt += seq_cnt
                else:
                    sim_nll_sum += seq_nll
                    sim_nll_cnt += seq_cnt
                for name, ans in decode_action_to_response([seq], logits_np[i : i + 1]):
                    merged_resps[ex_idx][name] = ans
                if span_np is not None:
                    for name, ans in decode_span_answers([seq], span_np[i : i + 1]).items():
                        merged_resps[ex_idx][name] = ans

    exact = 0
    strict_exact = 0
    sim_ok = sim_tot = real_ok = real_tot = 0
    choice_ok = choice_tot = 0
    span_ok = span_tot = 0
    tp = fp = fn = 0

    for ex, pred in zip(examples, merged_resps):
        skipped = inactive_timer_slots(ex.questions, ex.targets)
        ok_canon = True
        ok_strict = True
        for qname, qspec in ex.questions.items():
            if qspec['type'] == 'noul':
                want = bool(ex.targets.get(qname, False))
                got = bool(pred.noul_answers[qname].noul > 0.5) if qname in pred.noul_answers else False
                if got and want:
                    tp += 1
                elif got and not want:
                    fp += 1
                elif not got and want:
                    fn += 1
                if got != want:
                    ok_canon = False
                    ok_strict = False
            elif qspec['type'] == 'span':
                if qname in ex.targets and ex.targets.get(f'include_{qname}', True):
                    want_txt = str(ex.targets[qname]).strip().lower()
                    ans_s = pred.span_answers.get(qname)
                    got_txt = ans_s.text.strip().lower() if ans_s is not None else ''
                    span_tot += 1
                    matched = bool(want_txt) and got_txt == want_txt
                    span_ok += int(matched)
                    if not matched:
                        ok_canon = False
                        ok_strict = False
            elif qname in ex.targets:
                want_lbl = str(ex.targets[qname])
                ans = pred.choice_answers.get(qname)
                got_lbl = max(ans.choices, key=lambda c: c.confidence).name if ans and ans.choices else None
                if qname not in skipped:
                    choice_tot += 1
                    choice_ok += int(got_lbl == want_lbl)
                if got_lbl != want_lbl:
                    ok_strict = False
                    if qname not in skipped:
                        ok_canon = False
        exact += int(ok_canon)
        strict_exact += int(ok_strict)
        is_real = str(getattr(ex, 'family', '') or '').startswith('real')
        if is_real:
            real_tot += 1
            real_ok += int(ok_canon)
        else:
            sim_tot += 1
            sim_ok += int(ok_canon)

    f1 = (2.0 * tp) / max(1.0, float(2 * tp + fp + fn))
    cal_summary = cal.summarize()
    out_metrics = {
        'exact': exact / max(1, n),
        'strict_exact': strict_exact / max(1, n),
        'loss': sum(val_losses) / max(1, len(val_losses)),
        'ppl': cal_summary['ppl'],
        'calibrated_ppl': cal_summary['calibrated_ppl'],
        'cal_temp': cal_summary['cal_temp'],
        'uniform_ppl': cal_summary['uniform_ppl'],
        'ce_skill': cal_summary['ce_skill'],
        'ece': cal_summary['ece'],
        'choice_acc': choice_ok / max(1, choice_tot),
        'noul_f1': f1,
        'span_em': span_ok / max(1, span_tot) if span_tot > 0 else 1.0,
        'exact_sim': sim_ok / max(1, sim_tot),
        'exact_real': real_ok / max(1, real_tot),
    }
    for h_name in ('choice', 'noul', 'span'):
        if head_cnt[h_name] > 0:
            out_metrics[f'ppl_{h_name}'] = _safe_ppl(head_nll[h_name] / head_cnt[h_name])
    if real_nll_cnt > 0:
        out_metrics['ppl_real'] = _safe_ppl(real_nll_sum / real_nll_cnt)
    if sim_nll_cnt > 0:
        out_metrics['ppl_sim'] = _safe_ppl(sim_nll_sum / sim_nll_cnt)
    return out_metrics


def train_set_state_sft(
    model: ParamSelectorStudent,
    train_examples: Sequence[Any],
    val_examples: Sequence[Any],
    *,
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 16,
    backbone_lr: float = 8e-5,
    head_lr: float = 3.5e-4,
    weight_decay: float = 0.01,
    llrd: float = 0.92,
    balance_alpha: float = 0.5,
    online_aug_prob: float = 0.40,
    oov_span_prob: float = 0.15,
    permute_prob: float = 0.65,
    rdrop_alpha: float = 0.3,
    rdrop_start_epoch: int | None = None,
    sim_epoch_frac: float = 1.0,
    sim_anneal_end_frac: float = 0.35,
    stt_confusions: dict[str, list[str]] | None = None,
    patience: int = 4,
    ema_decay: float = 0.995,
    stable_ratio: float = 0.25,
    seed: int = 42,
    label: str = 'set_state_sft',
    save_path: Path | None = None,
    metrics_cb: Callable[[dict[str, Any]], None] | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    out_stats: dict[str, Any] | None = None,
    note: str = '',
    method: str = 'sft',
) -> float:
    """Train `ParamSelectorStudent` with LLRD, WSD, EMA, Sim->Real annealing, clean<->noisy R-Drop, and OOV span noise."""
    t_start = time.perf_counter()
    rng = random.Random(seed)
    pad_id = model.special_ids['pad_id']
    # Apply clean<->noisy R-Drop during the final annealing epochs (last 4 when epochs >= 6) so early epochs run fast.
    eff_rdrop_start = (
        max(1, int(rdrop_start_epoch))
        if rdrop_start_epoch is not None
        else (max(1, epochs - 3) if epochs >= 6 else 1)
    )
    # Estimate total WSD steps across the annealed per-epoch sim curriculum.
    est_deck = _RotatingSimDeck(train_examples, sim_epoch_frac=sim_epoch_frac)
    est_rng = random.Random(seed)
    total_est_steps = 0
    for ep_i in range(1, epochs + 1):
        ep_frac = _epoch_sim_frac(ep_i, epochs, base_frac=sim_epoch_frac, anneal_end_frac=sim_anneal_end_frac)
        est_pool = est_deck.next_indices(est_rng, sim_frac=ep_frac)
        est_sub = [train_examples[i] for i in est_pool]
        est_indices = _build_balanced_indices(est_sub, alpha=balance_alpha, max_repeat=2.5, rng=est_rng)
        total_est_steps += max(1, math.ceil(len(est_indices) / batch_size))
    sim_deck = _RotatingSimDeck(train_examples, sim_epoch_frac=sim_epoch_frac)
    opt = _make_optimizer(model, backbone_lr=backbone_lr, head_lr=head_lr, weight_decay=weight_decay, llrd=llrd)
    sched = _wsd_schedule(
        opt,
        total_steps=max(1, total_est_steps),
        warmup_ratio=0.10,
        stable_ratio=stable_ratio,
        min_lr_ratio=0.01,
    )
    ema = _ModelEMA(model, decay=ema_decay) if ema_decay > 0.0 else None

    train_split = _count_real_sim(train_examples)
    val_split = _count_real_sim(val_examples)
    best_score = (-1.0, float('-inf'))
    best_exact = -1.0
    best_epoch = 0
    best_train_loss: float | None = None
    best_train_ppl: float | None = None
    best_val_metrics: dict[str, float] = {}
    best_used_ema = False
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_improve = 0

    def _make_training_info() -> dict[str, Any]:
        return {
            'stage': label,
            'method': method,
            'epochs': int(epochs),
            'best_epoch': int(best_epoch),
            'duration_sec': round(time.perf_counter() - t_start, 2),
            'train_loss': round(float(best_train_loss), 5) if best_train_loss is not None else None,
            'val_loss': round(float(best_val_metrics['loss']), 5) if 'loss' in best_val_metrics else None,
            'train_ppl': round(float(best_train_ppl), 4) if best_train_ppl is not None else None,
            'val_ppl': round(float(best_val_metrics['ppl']), 4) if 'ppl' in best_val_metrics else None,
            'accuracy': round(float(best_exact), 5) if best_exact >= 0.0 else None,
            'primary_metric': 'val_exact',
            'breakdown': {
                **{k: round(float(v), 5) for k, v in best_val_metrics.items() if k != 'loss'},
                'used_ema': bool(best_used_ema),
            },
            'samples': {
                'train': len(train_examples),
                'val': len(val_examples),
                'train_real': train_split['real'],
                'train_sim': train_split['sim'],
                'train_dagger': train_split['dagger'],
                'val_real': val_split['real'],
                'val_sim': val_split['sim'],
            },
            'hyperparams': {
                'batch_size': int(batch_size),
                'backbone_lr': float(backbone_lr),
                'head_lr': float(head_lr),
                'weight_decay': float(weight_decay),
                'llrd': float(llrd),
                'balance_alpha': float(balance_alpha),
                'online_aug_prob': float(online_aug_prob),
                'oov_span_prob': float(oov_span_prob),
                'permute_prob': float(permute_prob),
                'rdrop_alpha': float(rdrop_alpha),
                'sim_anneal_end_frac': float(sim_anneal_end_frac),
                'ema_decay': float(ema_decay),
                'seed': int(seed),
            },
            'note': str(note or ''),
        }

    # Pre-pack validation once (length-sorted) and cache un-augmented/un-permuted training items across epochs.
    val_prepacked = _prepack_set_state_val(model, val_examples)
    base_packed_cache: dict[int, list[Any]] = {}

    def _slice_sig(seq: Any) -> tuple[tuple[str, str, int, int], ...]:
        return tuple((sl.name, sl.q_type, sl.start, sl.end) for sl in seq.slices)

    def _collate_set_train(
        chunk: list[Any],
    ) -> tuple[dict[str, torch.Tensor], tuple[list[Any], list[Any] | None, list[Any], dict[str, torch.Tensor] | None, bool]]:
        is_paired = len(chunk[0]) == 3
        if is_paired:
            seqs1 = [item[0] for item in chunk]
            seqs2 = [item[1] for item in chunk]
            targs = [item[2] for item in chunk]
            max_len = max(
                max(len(s.input_ids) for s in seqs1),
                max(len(s.input_ids) for s in seqs2),
            )
            fuse_2b = max_len <= 512
            if fuse_2b:
                feed_np = collate_action_packed_numpy([*seqs1, *seqs2], pad_id)
                batch2_t = None
            else:
                feed_np = collate_action_packed_numpy(seqs1, pad_id)
                feed2_np = collate_action_packed_numpy(seqs2, pad_id)
                batch2_t = {k: torch.from_numpy(v) for k, v in feed2_np.items()}
            return {k: torch.from_numpy(v) for k, v in feed_np.items()}, (seqs1, seqs2, targs, batch2_t, fuse_2b)

        seqs = [item[0] for item in chunk]
        targs = [item[1] for item in chunk]
        feed_np = collate_action_packed_numpy(seqs, pad_id)
        return {k: torch.from_numpy(v) for k, v in feed_np.items()}, (seqs, None, targs, None, False)

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        # Enable clean<->noisy R-Drop from `eff_rdrop_start` onward with a 2-epoch ramp.
        if rdrop_alpha > 0.0 and ep >= eff_rdrop_start:
            eff_rdrop = float(rdrop_alpha) * min(1.0, (ep - eff_rdrop_start + 1) / 2.0)
        else:
            eff_rdrop = 0.0

        # Select 100% of real/real_aug/llm_aug/DAgger + this epoch's annealed sim slice, then family-balance and pack.
        ep_sim_frac = _epoch_sim_frac(ep, epochs, base_frac=sim_epoch_frac, anneal_end_frac=sim_anneal_end_frac)
        epoch_pool = sim_deck.next_indices(rng, sim_frac=ep_sim_frac)
        pool_exs = [train_examples[i] for i in epoch_pool]
        ep_rel = _build_balanced_indices(pool_exs, alpha=balance_alpha, max_repeat=2.5, rng=rng)
        ep_indices = [epoch_pool[r] for r in ep_rel]
        packed_items: list[Any] = []
        for idx in ep_indices:
            ex = train_examples[idx]
            # Optional OOV span-internal swap on extractive `media_query` targets before any Q: jitter.
            base_ctx, eff_targets = _online_oov_span_augment(ex.context, ex.questions, ex.targets, rng, prob=oov_span_prob)
            span_targets = tuple(
                str(eff_targets[qn])
                for qn, qs_spec in ex.questions.items()
                if qs_spec.get('type') == 'span' and isinstance(eff_targets.get(qn), str) and eff_targets[qn].strip()
            )
            qs = _permute_set_questions(ex.questions, rng, prob=permute_prob)

            if eff_rdrop > 0.0:
                # Build Clean View 1 + Noisy View 2 sharing identical `qs` order so marker slices align 1-to-1.
                if base_ctx == ex.context and qs is ex.questions:
                    seqs1 = base_packed_cache.get(idx)
                    if seqs1 is None:
                        seqs1 = [
                            seq for seq in model.pack(ex.context, ex.questions)
                            if seq.marker_pos or any(sl.q_type == 'span' for sl in seq.slices)
                        ]
                        base_packed_cache[idx] = seqs1
                else:
                    seqs1 = [
                        seq for seq in model.pack(base_ctx, qs)
                        if seq.marker_pos or any(sl.q_type == 'span' for sl in seq.slices)
                    ]
                ctx2 = _online_augment_context(
                    base_ctx,
                    rng,
                    prob=1.0,
                    protected_spans=span_targets,
                    extra_stt_confusions=stt_confusions,
                )
                if ctx2 != base_ctx:
                    seqs2 = [
                        seq for seq in model.pack(ctx2, qs)
                        if seq.marker_pos or any(sl.q_type == 'span' for sl in seq.slices)
                    ]
                else:
                    seqs2 = seqs1
                aligned = len(seqs1) == len(seqs2) and all(_slice_sig(a) == _slice_sig(b) for a, b in zip(seqs1, seqs2))
                for s1, s2 in zip(seqs1, seqs2 if aligned else seqs1):
                    packed_items.append((s1, s2, eff_targets))
            else:
                ctx = _online_augment_context(
                    base_ctx,
                    rng,
                    prob=online_aug_prob,
                    protected_spans=span_targets,
                    extra_stt_confusions=stt_confusions,
                )
                if ctx == ex.context and qs is ex.questions and eff_targets is ex.targets:
                    seqs_for_ex = base_packed_cache.get(idx)
                    if seqs_for_ex is None:
                        seqs_for_ex = [
                            seq for seq in model.pack(ex.context, ex.questions)
                            if seq.marker_pos or any(sl.q_type == 'span' for sl in seq.slices)
                        ]
                        base_packed_cache[idx] = seqs_for_ex
                    for seq in seqs_for_ex:
                        packed_items.append((seq, eff_targets))
                else:
                    for seq in model.pack(ctx, qs):
                        if seq.marker_pos or any(sl.q_type == 'span' for sl in seq.slices):
                            packed_items.append((seq, eff_targets))

        batches = _make_length_bucketed_batches(
            packed_items,
            lambda it: max(len(it[0].input_ids), len(it[1].input_ids)) if len(it) == 3 else len(it[0].input_ids),
            batch_size,
            rng,
        )
        running_loss = 0.0
        train_nll_t = torch.zeros((), device=device, dtype=torch.float32)
        train_nll_cnt = 0
        n_batches = 0
        total_batches = max(1, len(batches))

        for b_idx, (batch, (seqs, seqs2, targs, batch2_cpu, fuse_2b)) in enumerate(
            _iter_prefetched_batches(batches, _collate_set_train, device), start=1
        ):
            opt.zero_grad(set_to_none=True)
            with _autocast(device):
                if eff_rdrop > 0.0 and fuse_2b:
                    # Fuse Clean View 1 + Noisy View 2 into one 2*B encoder pass for short/medium batches (WDDM-safe).
                    out_2b = model(**batch)
                    if isinstance(out_2b, tuple):
                        logits_2b, span_2b = out_2b
                        logits, logits2 = logits_2b.chunk(2, dim=0)
                        span_logits, span_logits2 = span_2b.chunk(2, dim=0)
                    else:
                        logits, logits2 = out_2b.chunk(2, dim=0)
                        span_logits = span_logits2 = None
                else:
                    out = model(**batch)
                    if isinstance(out, tuple):
                        logits, span_logits = out
                    else:
                        logits, span_logits = out, None
                    logits2 = span_logits2 = None

                losses = []
                nll_parts = []
                for i, (seq, tgt) in enumerate(zip(seqs, targs)):
                    span_row = span_logits[i] if span_logits is not None else None
                    l_i, s_nll, s_cnt = set_state_sequence_loss_and_nll(
                        logits[i],
                        seq,
                        tgt,
                        span_logits_row=span_row,
                    )
                    if l_i is not None:
                        losses.append(l_i)
                    if s_nll is not None:
                        nll_parts.append(s_nll)
                    train_nll_cnt += s_cnt
                if not losses:
                    continue
                loss = torch.stack(losses).mean()

                if eff_rdrop > 0.0:
                    if logits2 is None:
                        b2_dev = {k: v.to(device) for k, v in batch2_cpu.items()} if batch2_cpu is not None else batch
                        out2 = model(**b2_dev)
                        if isinstance(out2, tuple):
                            logits2, span_logits2 = out2
                        else:
                            logits2, span_logits2 = out2, None
                    eff_seqs2 = seqs2 if seqs2 is not None else seqs
                    losses2 = []
                    for i, (seq2, tgt) in enumerate(zip(eff_seqs2, targs)):
                        span_row2 = span_logits2[i] if span_logits2 is not None else None
                        l_i2, s_nll2, s_cnt2 = set_state_sequence_loss_and_nll(
                            logits2[i],
                            seq2,
                            tgt,
                            span_logits_row=span_row2,
                        )
                        if l_i2 is not None:
                            losses2.append(l_i2)
                        if s_nll2 is not None:
                            nll_parts.append(s_nll2)
                        train_nll_cnt += s_cnt2
                    if losses2:
                        loss = 0.5 * (loss + torch.stack(losses2).mean())
                        kl = _set_state_rdrop_kl(logits, logits2, seqs)
                        if kl is not None:
                            loss = loss + eff_rdrop * kl

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if ema is not None:
                ema.update(model)
            # One sync per step prevents Windows WDDM GPU command-queue backlog / TDR timeouts.
            running_loss += float(loss.item())
            if nll_parts:
                train_nll_t += torch.stack(nll_parts).sum()
            n_batches += 1
            if progress_cb is not None:
                frac = ((ep - 1) + (b_idx / total_batches) * 0.92) / max(1, epochs)
                progress_cb({
                    'epoch': ep,
                    'epochs_total': epochs,
                    'step': b_idx,
                    'steps_total': total_batches,
                    'phase_fraction': frac,
                    'detail': f'Epoch {ep}/{epochs} · batch {b_idx}/{total_batches}',
                })

        train_nll_sum = float(train_nll_t.item())
        raw_m = _eval_set_state_metrics(model, val_examples, device, _prepacked=val_prepacked)
        chosen_m = raw_m
        used_ema = False
        # Skip EMA validation during early coarse-learning epochs; evaluate EMA in the final convergence window.
        ema_eval_start = max(2, epochs - 4)
        if ema is not None and (ep >= ema_eval_start or ep == epochs):
            with ema.apply_to(model):
                ema_m = _eval_set_state_metrics(model, val_examples, device, _prepacked=val_prepacked)
            # Break exact-match ties on unweighted perplexity (true NLL) rather than span/ASL-weighted loss.
            if (ema_m['exact'], -ema_m['ppl']) > (raw_m['exact'], -raw_m['ppl']):
                chosen_m = ema_m
                used_ema = True

        val_exact = chosen_m['exact']
        dt = time.perf_counter() - t0
        avg_loss = running_loss / max(1, n_batches)
        train_ppl = _safe_ppl(train_nll_sum / max(1, train_nll_cnt)) if train_nll_cnt > 0 else 1.0
        val_ppl = chosen_m['ppl']
        if progress_cb is not None:
            progress_cb({
                'epoch': ep,
                'epochs_total': epochs,
                'step': total_batches,
                'steps_total': total_batches,
                'phase_fraction': ep / max(1, epochs),
                'detail': f'Epoch {ep}/{epochs} · val_exact={val_exact * 100:.1f}% · ppl={val_ppl:.2f}',
                'force': True,
            })
        ema_tag = ' [ema]' if used_ema else ''
        print(
            f'[{label}] epoch {ep}/{epochs} ({dt:.1f}s) '
            f'loss={avg_loss:.4f} val_loss={chosen_m["loss"]:.4f} '
            f'ppl={train_ppl:.3f} val_ppl={val_ppl:.3f} '
            f'val_exact={val_exact:.4f} (strict={chosen_m["strict_exact"]:.4f} '
            f'sim={chosen_m["exact_sim"]:.3f} real={chosen_m["exact_real"]:.3f} '
            f'ch={chosen_m["choice_acc"]:.3f} f1={chosen_m["noul_f1"]:.3f} '
            f'span={chosen_m["span_em"]:.3f}){ema_tag}',
            flush=True,
        )
        if metrics_cb is not None:
            payload = {
                'epoch': ep,
                f'{label}/loss': avg_loss,
                f'{label}/val_loss': chosen_m['loss'],
                f'{label}/train_ppl': train_ppl,
                f'{label}/val_ppl': val_ppl,
                f'{label}/val_calibrated_ppl': chosen_m['calibrated_ppl'],
                f'{label}/val_ce_skill': chosen_m['ce_skill'],
                f'{label}/val_ece': chosen_m['ece'],
                f'{label}/val_exact': val_exact,
                f'{label}/val_strict_exact': chosen_m['strict_exact'],
                f'{label}/val_choice_acc': chosen_m['choice_acc'],
                f'{label}/val_noul_f1': chosen_m['noul_f1'],
                f'{label}/val_span_em': chosen_m['span_em'],
                f'{label}/val_exact_sim': chosen_m['exact_sim'],
                f'{label}/val_exact_real': chosen_m['exact_real'],
            }
            for opt_k in ('ppl_choice', 'ppl_noul', 'ppl_span', 'ppl_real', 'ppl_sim'):
                if opt_k in chosen_m:
                    payload[f'{label}/val_{opt_k}'] = chosen_m[opt_k]
            metrics_cb(payload)

        # Break exact-match ties on unweighted val_ppl so multi-head NLL improvements win over span-loss noise.
        cand_score = (val_exact, -chosen_m['ppl'])
        improved = cand_score > best_score
        if cand_score >= best_score:
            best_score = cand_score
            best_exact = val_exact
            best_epoch = ep
            best_train_loss = avg_loss
            best_train_ppl = train_ppl
            best_val_metrics = dict(chosen_m)
            best_used_ema = used_ema
            if used_ema and ema is not None:
                with ema.apply_to(model):
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if save_path is not None:
                torch.save(
                    {
                        'arch': 'agentic_set_state',
                        'arch_version': getattr(model, 'arch_version', 1),
                        'base': model.base,
                        'max_tokens': model.max_tokens,
                        'compact_choice_labels': model.compact_choice_labels,
                        'context_mode': model.context_mode,
                        'val_exact': best_exact,
                        'val_loss': chosen_m['loss'],
                        'val_ppl': val_ppl,
                        'training_info': _make_training_info(),
                        'state_dict': best_state,
                    },
                    save_path,
                )
        # Early-stop once SetState plateaus after R-Drop has activated so flat tail epochs don't waste GPU time.
        no_improve = 0 if improved else (no_improve + 1)
        min_stop_ep = max(5, eff_rdrop_start + 1) if rdrop_alpha > 0.0 else 5
        if patience > 0 and ep >= min_stop_ep and no_improve >= patience:
            print(
                f'[{label}] early stopping at epoch {ep}/{epochs} '
                f'(no improvement for {no_improve} epochs; best epoch {best_epoch})',
                flush=True,
            )
            break

    model.load_state_dict(best_state)
    model.to(device)
    if out_stats is not None:
        out_stats.clear()
        out_stats.update(_make_training_info())
    return best_exact


def _prepack_speak_state_val(
    model: ReadoutSelectorStudent,
    examples: Sequence[Any],
) -> list[tuple[Any, int]]:
    """Pack and length-sort `speak_state` validation sequences once for reuse across epochs and EMA evals."""
    all_seqs: list[tuple[Any, int]] = []
    for ex_idx, ex in enumerate(examples):
        for seq in model.pack(ex.context, ex.questions):
            if seq.marker_pos:
                all_seqs.append((seq, ex_idx))
    all_seqs.sort(key=lambda item: len(item[0].input_ids))
    return all_seqs


def _eval_speak_state_metrics(
    model: ReadoutSelectorStudent,
    examples: Sequence[Any],
    device: torch.device,
    *,
    batch_size: int = 128,
    _prepacked: list[tuple[Any, int]] | None = None,
) -> dict[str, float]:
    """Batched evaluation returning exact match, val loss, perplexity, and noul F1 for `ReadoutSelectorStudent`."""
    from nano_voice_agent.runtime.types import SystemOneResponse

    model.eval()
    pad_id = model.special_ids['pad_id']
    n = len(examples)
    if n == 0:
        return {
            'exact': 0.0,
            'loss': 0.0,
            'ppl': 1.0,
            'calibrated_ppl': 1.0,
            'cal_temp': 1.0,
            'uniform_ppl': 2.0,
            'ce_skill': 1.0,
            'ece': 0.0,
            'noul_f1': 0.0,
        }

    all_seqs = _prepacked if _prepacked is not None else _prepack_speak_state_val(model, examples)
    merged_resps = [SystemOneResponse() for _ in range(n)]

    val_losses: list[float] = []
    cal = CalibrationTracker()
    real_nll_sum = sim_nll_sum = 0.0
    real_nll_cnt = sim_nll_cnt = 0
    with torch.inference_mode():
        for start in range(0, len(all_seqs), batch_size):
            chunk = all_seqs[start : start + batch_size]
            seqs = [item[0] for item in chunk]
            feed_np = collate_speak_packed_numpy(seqs, pad_id)
            batch = {k: torch.from_numpy(v).to(device) for k, v in feed_np.items()}
            with _autocast(device):
                logits = model(**batch)
            # Transfer batch logits to CPU once to avoid per-example GPU syncs during loss/calibration/decoding.
            logits_cpu = logits.detach().float().cpu()
            logits_np = logits_cpu.numpy()
            for i, (seq, ex_idx) in enumerate(chunk):
                l_i = speak_state_sequence_loss(logits_cpu[i], seq, examples[ex_idx].targets)
                if l_i is not None:
                    val_losses.append(float(l_i.item()))
                s_nll, s_cnt = collect_speak_state_calibration(logits_cpu[i], seq, examples[ex_idx].targets, cal)
                is_real = str(getattr(examples[ex_idx], 'family', '') or '').startswith('real')
                if is_real:
                    real_nll_sum += s_nll
                    real_nll_cnt += s_cnt
                else:
                    sim_nll_sum += s_nll
                    sim_nll_cnt += s_cnt
                for name, ans in decode_speak_to_response([seq], logits_np[i : i + 1]):
                    merged_resps[ex_idx][name] = ans

    exact = 0
    tp = fp = fn = 0
    for ex, pred in zip(examples, merged_resps):
        ok = True
        for qname in ex.questions:
            want = bool(ex.targets.get(qname, False))
            got = bool(pred.noul_answers[qname].noul > 0.5) if qname in pred.noul_answers else False
            if got and want:
                tp += 1
            elif got and not want:
                fp += 1
            elif not got and want:
                fn += 1
            if got != want:
                ok = False
        exact += int(ok)
    f1 = (2.0 * tp) / max(1.0, float(2 * tp + fp + fn))
    cal_summary = cal.summarize()
    out_metrics = {
        'exact': exact / max(1, n),
        'loss': sum(val_losses) / max(1, len(val_losses)),
        'ppl': cal_summary['ppl'],
        'calibrated_ppl': cal_summary['calibrated_ppl'],
        'cal_temp': cal_summary['cal_temp'],
        'uniform_ppl': cal_summary['uniform_ppl'],
        'ce_skill': cal_summary['ce_skill'],
        'ece': cal_summary['ece'],
        'noul_f1': f1,
    }
    if real_nll_cnt > 0:
        out_metrics['ppl_real'] = _safe_ppl(real_nll_sum / real_nll_cnt)
    if sim_nll_cnt > 0:
        out_metrics['ppl_sim'] = _safe_ppl(sim_nll_sum / sim_nll_cnt)
    return out_metrics


def train_speak_state_sft(
    model: ReadoutSelectorStudent,
    train_examples: Sequence[Any],
    val_examples: Sequence[Any],
    *,
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 16,
    backbone_lr: float = 6.5e-5,
    head_lr: float = 2.5e-4,
    weight_decay: float = 0.02,
    head_weight_decay: float = 0.01,
    llrd: float = 0.92,
    balance_alpha: float = 0.50,
    online_aug_prob: float = 0.40,
    permute_prob: float = 0.65,
    rdrop_alpha: float = 0.3,
    stt_confusions: dict[str, list[str]] | None = None,
    ema_decay: float = 0.99,
    stable_ratio: float = 0.15,
    patience: int = 4,
    seed: int = 42,
    label: str = 'speak_state_sft',
    save_path: Path | None = None,
    metrics_cb: Callable[[dict[str, Any]], None] | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    out_stats: dict[str, Any] | None = None,
    note: str = '',
    method: str = 'sft',
) -> float:
    """Train `ReadoutSelectorStudent` on noul-only `speak_state` queries with LLRD, WSD, EMA, R-Drop, and balancing."""
    t_start = time.perf_counter()
    rng = random.Random(seed)
    pad_id = model.special_ids['pad_id']

    # Estimate epoch size from one balanced pass so WSD total_steps is calibrated cleanly.
    est_indices = _build_balanced_indices(train_examples, alpha=balance_alpha, max_repeat=3.0, rng=random.Random(seed))
    opt = _make_optimizer(
        model,
        backbone_lr=backbone_lr,
        head_lr=head_lr,
        weight_decay=weight_decay,
        head_weight_decay=head_weight_decay,
        llrd=llrd,
    )
    steps_per_epoch = max(1, math.ceil(len(est_indices) / batch_size))
    sched = _wsd_schedule(
        opt,
        total_steps=max(1, epochs * steps_per_epoch),
        warmup_ratio=0.10,
        stable_ratio=stable_ratio,
        min_lr_ratio=0.02,
    )
    ema = _ModelEMA(model, decay=ema_decay) if ema_decay > 0.0 else None

    train_split = _count_real_sim(train_examples)
    val_split = _count_real_sim(val_examples)
    best_score = (-1.0, float('-inf'))
    best_exact = -1.0
    best_epoch = 0
    best_train_loss: float | None = None
    best_train_ppl: float | None = None
    best_val_metrics: dict[str, float] = {}
    best_used_ema = False
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_improve = 0

    def _make_training_info() -> dict[str, Any]:
        return {
            'stage': label,
            'method': method,
            'epochs': int(epochs),
            'best_epoch': int(best_epoch),
            'duration_sec': round(time.perf_counter() - t_start, 2),
            'train_loss': round(float(best_train_loss), 5) if best_train_loss is not None else None,
            'val_loss': round(float(best_val_metrics['loss']), 5) if 'loss' in best_val_metrics else None,
            'train_ppl': round(float(best_train_ppl), 4) if best_train_ppl is not None else None,
            'val_ppl': round(float(best_val_metrics['ppl']), 4) if 'ppl' in best_val_metrics else None,
            'accuracy': round(float(best_exact), 5) if best_exact >= 0.0 else None,
            'primary_metric': 'val_exact',
            'breakdown': {
                **{k: round(float(v), 5) for k, v in best_val_metrics.items() if k != 'loss'},
                'used_ema': bool(best_used_ema),
            },
            'samples': {
                'train': len(train_examples),
                'val': len(val_examples),
                'train_real': train_split['real'],
                'train_sim': train_split['sim'],
                'train_dagger': train_split['dagger'],
                'val_real': val_split['real'],
                'val_sim': val_split['sim'],
            },
            'hyperparams': {
                'batch_size': int(batch_size),
                'backbone_lr': float(backbone_lr),
                'head_lr': float(head_lr),
                'weight_decay': float(weight_decay),
                'llrd': float(llrd),
                'balance_alpha': float(balance_alpha),
                'online_aug_prob': float(online_aug_prob),
                'permute_prob': float(permute_prob),
                'rdrop_alpha': float(rdrop_alpha),
                'ema_decay': float(ema_decay),
                'seed': int(seed),
            },
            'note': str(note or ''),
        }

    # Pre-pack validation once (length-sorted) and cache un-augmented/un-permuted training items across epochs.
    val_prepacked = _prepack_speak_state_val(model, val_examples)
    base_packed_cache: dict[int, list[Any]] = {}

    def _collate_speak_train(
        chunk: list[Any],
    ) -> tuple[dict[str, torch.Tensor], tuple[list[Any], list[Any] | None, list[Any], dict[str, torch.Tensor] | None, bool]]:
        is_paired = len(chunk[0]) == 3
        if is_paired:
            seqs1 = [item[0] for item in chunk]
            seqs2 = [item[1] for item in chunk]
            targs = [item[2] for item in chunk]
            max_len = max(
                max(len(s.input_ids) for s in seqs1),
                max(len(s.input_ids) for s in seqs2),
            )
            fuse_2b = max_len <= 512
            if fuse_2b:
                feed_np = collate_speak_packed_numpy([*seqs1, *seqs2], pad_id)
                batch2_t = None
            else:
                feed_np = collate_speak_packed_numpy(seqs1, pad_id)
                feed2_np = collate_speak_packed_numpy(seqs2, pad_id)
                batch2_t = {k: torch.from_numpy(v) for k, v in feed2_np.items()}
            return {k: torch.from_numpy(v) for k, v in feed_np.items()}, (seqs1, seqs2, targs, batch2_t, fuse_2b)

        seqs = [item[0] for item in chunk]
        targs = [item[1] for item in chunk]
        feed_np = collate_speak_packed_numpy(seqs, pad_id)
        return {k: torch.from_numpy(v) for k, v in feed_np.items()}, (seqs, None, targs, None, False)

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        # Ramp clean<->noisy R-Drop weight gently over the first 2 epochs when enabled.
        eff_rdrop = float(rdrop_alpha) * min(1.0, ep / 2.0) if rdrop_alpha > 0.0 else 0.0
        ep_indices = _build_balanced_indices(train_examples, alpha=balance_alpha, max_repeat=3.0, rng=rng)
        packed_items: list[Any] = []
        for idx in ep_indices:
            ex = train_examples[idx]
            qs = _permute_set_questions(ex.questions, rng, prob=permute_prob)
            if eff_rdrop > 0.0:
                if qs is ex.questions:
                    seqs1 = base_packed_cache.get(idx)
                    if seqs1 is None:
                        seqs1 = [seq for seq in model.pack(ex.context, ex.questions) if seq.marker_pos]
                        base_packed_cache[idx] = seqs1
                else:
                    seqs1 = [seq for seq in model.pack(ex.context, qs) if seq.marker_pos]
                ctx2 = _online_augment_context(ex.context, rng, prob=1.0, extra_stt_confusions=stt_confusions)
                seqs2 = [seq for seq in model.pack(ctx2, qs) if seq.marker_pos] if ctx2 != ex.context else seqs1
                aligned = len(seqs1) == len(seqs2) and all(a.question_names == b.question_names for a, b in zip(seqs1, seqs2))
                for s1, s2 in zip(seqs1, seqs2 if aligned else seqs1):
                    packed_items.append((s1, s2, ex.targets))
            else:
                ctx = _online_augment_context(ex.context, rng, prob=online_aug_prob, extra_stt_confusions=stt_confusions)
                if ctx == ex.context and qs is ex.questions:
                    seqs_for_ex = base_packed_cache.get(idx)
                    if seqs_for_ex is None:
                        seqs_for_ex = [seq for seq in model.pack(ex.context, ex.questions) if seq.marker_pos]
                        base_packed_cache[idx] = seqs_for_ex
                    for seq in seqs_for_ex:
                        packed_items.append((seq, ex.targets))
                else:
                    for seq in model.pack(ctx, qs):
                        if seq.marker_pos:
                            packed_items.append((seq, ex.targets))

        batches = _make_length_bucketed_batches(
            packed_items,
            lambda it: max(len(it[0].input_ids), len(it[1].input_ids)) if len(it) == 3 else len(it[0].input_ids),
            batch_size,
            rng,
        )
        running_loss = 0.0
        train_nll_t = torch.zeros((), device=device, dtype=torch.float32)
        train_nll_cnt = 0
        n_batches = 0
        total_batches = max(1, len(batches))

        for b_idx, (batch, (seqs, seqs2, targs, batch2_cpu, fuse_2b)) in enumerate(
            _iter_prefetched_batches(batches, _collate_speak_train, device), start=1
        ):
            opt.zero_grad(set_to_none=True)
            with _autocast(device):
                if eff_rdrop > 0.0 and fuse_2b:
                    # Fuse Clean View 1 + Noisy View 2 into a single 2*B encoder pass for short/medium batches.
                    logits, logits2 = model(**batch).chunk(2, dim=0)
                else:
                    logits = model(**batch)
                    logits2 = None

                losses = []
                nll_parts = []
                for i, (seq, tgt) in enumerate(zip(seqs, targs)):
                    l_i, s_nll, s_cnt = speak_state_sequence_loss_and_nll(logits[i], seq, tgt)
                    if l_i is not None:
                        losses.append(l_i)
                    if s_nll is not None:
                        nll_parts.append(s_nll)
                    train_nll_cnt += s_cnt
                if not losses:
                    continue
                loss = torch.stack(losses).mean()

                if eff_rdrop > 0.0:
                    if logits2 is None:
                        b2_dev = {k: v.to(device) for k, v in batch2_cpu.items()} if batch2_cpu is not None else batch
                        logits2 = model(**b2_dev)
                    eff_seqs2 = seqs2 if seqs2 is not None else seqs
                    losses2 = []
                    for i, (seq2, tgt) in enumerate(zip(eff_seqs2, targs)):
                        l_i2, s_nll2, s_cnt2 = speak_state_sequence_loss_and_nll(logits2[i], seq2, tgt)
                        if l_i2 is not None:
                            losses2.append(l_i2)
                        if s_nll2 is not None:
                            nll_parts.append(s_nll2)
                        train_nll_cnt += s_cnt2
                    if losses2:
                        loss = 0.5 * (loss + torch.stack(losses2).mean())
                        kl = _speak_state_rdrop_kl(logits, logits2, seqs)
                        if kl is not None:
                            loss = loss + eff_rdrop * kl

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if ema is not None:
                ema.update(model)
            # One sync per step prevents Windows WDDM GPU command-queue backlog / TDR timeouts.
            running_loss += float(loss.item())
            if nll_parts:
                train_nll_t += torch.stack(nll_parts).sum()
            n_batches += 1
            if progress_cb is not None:
                frac = ((ep - 1) + (b_idx / total_batches) * 0.92) / max(1, epochs)
                progress_cb({
                    'epoch': ep,
                    'epochs_total': epochs,
                    'step': b_idx,
                    'steps_total': total_batches,
                    'phase_fraction': frac,
                    'detail': f'Epoch {ep}/{epochs} · batch {b_idx}/{total_batches}',
                })

        train_nll_sum = float(train_nll_t.item())
        raw_m = _eval_speak_state_metrics(model, val_examples, device, _prepacked=val_prepacked)
        chosen_m = raw_m
        used_ema = False
        if ema is not None and ep >= 2:
            with ema.apply_to(model):
                ema_m = _eval_speak_state_metrics(model, val_examples, device, _prepacked=val_prepacked)
            if (ema_m['exact'], -ema_m['loss']) > (raw_m['exact'], -raw_m['loss']):
                chosen_m = ema_m
                used_ema = True

        val_exact = chosen_m['exact']
        dt = time.perf_counter() - t0
        avg_loss = running_loss / max(1, n_batches)
        train_ppl = _safe_ppl(train_nll_sum / max(1, train_nll_cnt)) if train_nll_cnt > 0 else 1.0
        val_ppl = chosen_m['ppl']
        if progress_cb is not None:
            progress_cb({
                'epoch': ep,
                'epochs_total': epochs,
                'step': total_batches,
                'steps_total': total_batches,
                'phase_fraction': ep / max(1, epochs),
                'detail': f'Epoch {ep}/{epochs} · val_exact={val_exact * 100:.1f}% · ppl={val_ppl:.2f}',
                'force': True,
            })
        ema_tag = ' [ema]' if used_ema else ''
        print(
            f'[{label}] epoch {ep}/{epochs} ({dt:.1f}s) '
            f'loss={avg_loss:.4f} val_loss={chosen_m["loss"]:.4f} '
            f'ppl={train_ppl:.3f} val_ppl={val_ppl:.3f} '
            f'val_exact={val_exact:.4f} f1={chosen_m["noul_f1"]:.3f}{ema_tag}',
            flush=True,
        )
        if metrics_cb is not None:
            payload = {
                'epoch': ep,
                f'{label}/loss': avg_loss,
                f'{label}/val_loss': chosen_m['loss'],
                f'{label}/train_ppl': train_ppl,
                f'{label}/val_ppl': val_ppl,
                f'{label}/val_calibrated_ppl': chosen_m['calibrated_ppl'],
                f'{label}/val_ce_skill': chosen_m['ce_skill'],
                f'{label}/val_ece': chosen_m['ece'],
                f'{label}/val_exact': val_exact,
                f'{label}/val_noul_f1': chosen_m['noul_f1'],
            }
            for opt_k in ('ppl_real', 'ppl_sim'):
                if opt_k in chosen_m:
                    payload[f'{label}/val_{opt_k}'] = chosen_m[opt_k]
            metrics_cb(payload)
        cand_score = (val_exact, -chosen_m['loss'])
        improved = cand_score > best_score
        if cand_score >= best_score:
            best_score = cand_score
            best_exact = val_exact
            best_epoch = ep
            best_train_loss = avg_loss
            best_train_ppl = train_ppl
            best_val_metrics = dict(chosen_m)
            best_used_ema = used_ema
            if used_ema and ema is not None:
                with ema.apply_to(model):
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if save_path is not None:
                torch.save(
                    {
                        'arch': 'agentic_speak_state',
                        'arch_version': getattr(model, 'arch_version', 1),
                        'base': model.base,
                        'max_tokens': model.max_tokens,
                        'context_mode': model.context_mode,
                        'val_exact': best_exact,
                        'val_loss': chosen_m['loss'],
                        'val_ppl': val_ppl,
                        'training_info': _make_training_info(),
                        'state_dict': best_state,
                    },
                    save_path,
                )
        # Early-stop once SpeakState plateaus or starts overfitting on the compact ~2k dataset.
        no_improve = 0 if improved else (no_improve + 1)
        if patience > 0 and ep >= 4 and no_improve >= patience:
            print(
                f'[{label}] early stopping at epoch {ep}/{epochs} '
                f'(no improvement for {no_improve} epochs; best epoch {best_epoch})',
                flush=True,
            )
            break

    model.load_state_dict(best_state)
    model.to(device)
    if out_stats is not None:
        out_stats.clear()
        out_stats.update(_make_training_info())
    return best_exact


# ---------------------------------------------------------------------------
# Closed-Loop End-to-End Evaluation in AgenticEnv
# ---------------------------------------------------------------------------


def evaluate_closed_loop(
    stepper: StepPlannerStudent,
    set_state_model: ParamSelectorStudent,
    speak_state_model: ReadoutSelectorStudent,
    episodes: Sequence[OracleEpisode],
    *,
    tag: str = 'eval',
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, float]:
    """Run real `AgenticHarness` closed-loop inside `SimulatedHATools` across held-out episodes."""
    stepper.eval()
    set_state_model.eval()
    speak_state_model.eval()
    env = AgenticEnv(
        stepper=stepper,
        set_state_model=set_state_model,
        speak_state_model=speak_state_model,
        max_steps=6,
    )

    total_eps = max(1, len(episodes))

    async def _run() -> list[EpisodeEval]:
        out: list[EpisodeEval] = []
        with contextlib.redirect_stdout(io.StringIO()):
            for idx, ep in enumerate(episodes, start=1):
                ev = await env.run_episode(ep.scenario, ep.home.build_entities, area_names=ep.home.area_names)
                out.append(ev)
                if progress_cb is not None and (idx % 5 == 0 or idx == total_eps):
                    progress_cb({
                        'step': idx,
                        'steps_total': total_eps,
                        'phase_fraction': idx / total_eps,
                        'detail': f'Evaluating {idx}/{total_eps} episodes',
                        'force': idx == total_eps,
                    })
        return out

    evals = asyncio.run(_run())
    n = max(1, len(evals))
    summary = {
        'success_rate': sum(1 for e in evals if e.world_match and e.speech_match) / n,
        'world_match': sum(1 for e in evals if e.world_match) / n,
        'speech_match': sum(1 for e in evals if e.speech_match) / n,
        'zero_unintended': sum(1 for e in evals if not e.unintended_writes) / n,
        'avg_reward': sum(e.reward for e in evals) / n,
        'avg_get_state': sum(e.get_state_count for e in evals) / n,
    }
    print(
        f'[{tag}] closed-loop ({len(evals)} eps): '
        f'success={summary["success_rate"]:.3f} '
        f'world={summary["world_match"]:.3f} '
        f'speech={summary["speech_match"]:.3f} '
        f'safe={summary["zero_unintended"]:.3f} '
        f'reward={summary["avg_reward"]:.3f} '
        f'avg_get={summary["avg_get_state"]:.2f}',
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# Phase 2: Closed-Loop Online DAgger in SimulatedHATools
# ---------------------------------------------------------------------------


def collect_dagger_bundle(
    stepper: StepPlannerStudent,
    set_state_model: ParamSelectorStudent,
    speak_state_model: ReadoutSelectorStudent,
    episodes: Sequence[OracleEpisode],
    *,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[list[StepperExample], list[SetStateExample]]:
    """Roll out closed-loop and harvest corrective `StepperExample` and `SetStateExample` targets."""
    stepper.eval()
    set_state_model.eval()
    speak_state_model.eval()
    mode = getattr(stepper, 'context_mode', DEFAULT_CONTEXT_MODE)
    env = AgenticEnv(
        stepper=stepper,
        set_state_model=set_state_model,
        speak_state_model=speak_state_model,
        max_steps=6,
        context_mode=mode,
    )
    harvested_stepper: list[StepperExample] = []
    harvested_set: list[SetStateExample] = []
    total_eps = max(1, len(episodes))

    async def _run() -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            for idx, ep in enumerate(episodes, start=1):
                if progress_cb is not None and (idx % 5 == 0 or idx == total_eps):
                    progress_cb({
                        'step': idx,
                        'steps_total': total_eps,
                        'phase_fraction': idx / total_eps,
                        'detail': f'DAgger rollout {idx}/{total_eps} (stepper={len(harvested_stepper)}, set={len(harvested_set)})',
                        'force': idx == total_eps,
                    })
                ev = await env.run_episode(ep.scenario, ep.home.build_entities, area_names=ep.home.area_names)
                if ev.world_match and ev.speech_match and not ev.unintended_writes:
                    continue

                # Replay the student's visited trace prefix up to deviation, harvesting stepper or set_state fixes.
                sim = SimulatedHATools(
                    ep.scenario.initial_states,
                    ep.scenario.forecasts,
                    faults=ep.scenario.faults,
                    valid_vacuum_areas=ep.scenario.valid_vacuum_areas,
                )
                entities = ep.home.build_entities(sim)
                try:
                    ent_texts = format_agentic_entity_texts(entities, ep.home.area_names, context_mode=mode)
                    trace_lines: list[str] = []
                    state_cache: dict[str, Any] = {}
                    fresh_fetched: set[str] = set()

                    for step_idx, rec in enumerate(ev.loop_result.steps):
                        cands = tuple(build_agentic_candidates(entities, ent_texts, fresh_fetched))
                        ctx = format_agentic_context(
                            ep.scenario.command,
                            trace_lines,
                            ep.scenario.history,
                            context_mode=mode,
                        )
                        oracle_step = (
                            ep.oracle_steps[step_idx]
                            if step_idx < len(ep.oracle_steps)
                            else ep.oracle_steps[-1]
                        )
                        if rec.op != oracle_step.op or rec.entity_id != oracle_step.entity_id:
                            # Only add valid unmasked oracle target for this visited state.
                            valid = (
                                oracle_step.op in ('stop', 'answer')
                                or any(
                                    c.entity_id == oracle_step.entity_id
                                    and (
                                        (oracle_step.op == 'get_state' and c.can_get)
                                        or (oracle_step.op == 'set_state' and c.can_set)
                                        or (oracle_step.op == 'speak_state' and c.can_speak)
                                    )
                                    for c in cands
                                )
                            )
                            if valid:
                                harvested_stepper.append(
                                    StepperExample(
                                        context=ctx,
                                        candidates=cands,
                                        target_op=oracle_step.op,
                                        target_entity_id=oracle_step.entity_id,
                                        family=f'dagger_{ep.family}',
                                    )
                                )
                            break

                        # Stepper chose the right op+entity; if it is `set_state`, harvest the visited query for SetState DAgger.
                        if rec.op == 'set_state' and rec.entity_id and rec.entity_id in entities and oracle_step.property_targets:
                            entity = entities[rec.entity_id]
                            cached_data = state_cache.get(entity.id)
                            data_for_set = cached_data if cached_data is not None else entity.static_attrs
                            qs = entity.questions(data_for_set)
                            if qs:
                                prop_ctx = format_agentic_context(
                                    ep.scenario.command,
                                    trace_lines,
                                    ep.scenario.history,
                                    prompt_suffix=set_state_prompt_suffix(entity.friendly_name, context_mode=mode),
                                    context_mode=mode,
                                )
                                harvested_set.append(
                                    SetStateExample(
                                        context=prop_ctx,
                                        questions=qs,
                                        targets=dict(oracle_step.property_targets),
                                        family=f'dagger_{ep.family}',
                                    )
                                )

                        if rec.trace_line:
                            trace_lines.append(rec.trace_line)
                        if rec.op in ('get_state', 'speak_state') and rec.ok and rec.entity_id and rec.entity_id in entities:
                            state_cache[rec.entity_id] = await entities[rec.entity_id].fetch()
                            fresh_fetched.add(rec.entity_id)
                        elif rec.op == 'set_state' and rec.entity_id and rec.entity_id in entities:
                            invalidate_entity_cache(entities[rec.entity_id], entities, state_cache, fresh_fetched)
                finally:
                    if 'harness.timer' in entities:
                        timers = entities['harness.timer']._timers
                        while timers.cancel_next() is not None:
                            pass

    asyncio.run(_run())
    print(
        f'[dagger] harvested stepper={len(harvested_stepper)} set_state={len(harvested_set)} '
        f'from {len(episodes)} rollouts',
        flush=True,
    )
    return harvested_stepper, harvested_set


# ---------------------------------------------------------------------------
# Phase 3: Discrete-Action RL Fine-Tuning (`training/agentic/rl.py`)
# ---------------------------------------------------------------------------
# Implemented cleanly in `training/agentic/rl.py` (`train_stepper_rl`, `RLConfig`, `RL_ALGOS`).


# ---------------------------------------------------------------------------
# Main CLI Entrypoint
# ---------------------------------------------------------------------------


def _load_or_build_set_state(
    ckpt_path: Path,
    default_base: str,
    max_tokens: int,
    device: torch.device,
    *,
    default_context_mode: str = DEFAULT_CONTEXT_MODE,
) -> tuple[ParamSelectorStudent, float]:
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    model = ParamSelectorStudent(
        base=str(ckpt.get('base', default_base)),
        max_tokens=int(ckpt.get('max_tokens', max_tokens)),
        compact_choice_labels=bool(ckpt.get('compact_choice_labels', True)),
        context_mode=normalize_context_mode(ckpt.get('context_mode', default_context_mode)),
        arch_version=int(ckpt.get('arch_version', 1)),
    )
    model.load_state_dict(ckpt['state_dict'])
    return model.to(device), float(ckpt.get('val_exact', 1.0))


def _load_or_build_speak_state(
    ckpt_path: Path,
    default_base: str,
    max_tokens: int,
    device: torch.device,
    *,
    default_context_mode: str = DEFAULT_CONTEXT_MODE,
) -> tuple[ReadoutSelectorStudent, float]:
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    model = ReadoutSelectorStudent(
        base=str(ckpt.get('base', default_base)),
        max_tokens=int(ckpt.get('max_tokens', max_tokens)),
        context_mode=normalize_context_mode(ckpt.get('context_mode', default_context_mode)),
        arch_version=int(ckpt.get('arch_version', 1)),
    )
    model.load_state_dict(ckpt['state_dict'])
    return model.to(device), float(ckpt.get('val_exact', 1.0))


def _load_stepper(
    ckpt_path: Path,
    default_base: str,
    max_tokens: int,
    device: torch.device,
    *,
    default_context_mode: str = DEFAULT_CONTEXT_MODE,
) -> tuple[StepPlannerStudent, float]:
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    model = StepPlannerStudent(
        base=str(ckpt.get('base', default_base)),
        max_tokens=int(ckpt.get('max_tokens', max_tokens)),
        context_mode=normalize_context_mode(ckpt.get('context_mode', default_context_mode)),
        arch_version=int(ckpt.get('arch_version', 1)),
    )
    model.load_state_dict(ckpt['state_dict'])
    return model.to(device), float(ckpt.get('val_acc', 1.0))


def _read_ckpt_training_info(ckpt_path: Path, model_type: str) -> dict[str, Any]:
    """Read embedded `training_info` from a checkpoint, synthesizing minimal fields for older checkpoints."""
    if not ckpt_path.is_file():
        return {}
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    if isinstance(ckpt.get('training_info'), dict):
        return dict(ckpt['training_info'])
    acc = ckpt.get('val_acc') if model_type == 'stepper' else ckpt.get('val_exact')
    return {
        'accuracy': float(acc) if acc is not None else None,
        'val_loss': float(ckpt['val_loss']) if ckpt.get('val_loss') is not None else None,
        'val_ppl': float(ckpt['val_ppl']) if ckpt.get('val_ppl') is not None else None,
        'primary_metric': 'val_acc' if model_type == 'stepper' else 'val_exact',
    }


def _load_or_materialize_dataset(
    cache_path: Path | None,
    n_train: int,
    n_val: int,
    *,
    seed: int,
    context_mode: str,
) -> tuple[list[OracleEpisode], list[OracleEpisode], list[StepperExample], list[Any], list[Any], list[StepperExample], list[Any], list[Any]]:
    """Sample & materialize train/val datasets, optionally reading/writing a `.pt` cache on disk."""
    if cache_path is not None and cache_path.is_file():
        cached = torch.load(cache_path, map_location='cpu', weights_only=False)
        if (
            cached.get('context_mode') == context_mode
            and cached.get('n_train') == n_train
            and cached.get('n_val') == n_val
            and cached.get('seed') == seed
        ):
            print(f'[data] loaded cached dataset from {cache_path}', flush=True)
            return (
                cached['train_eps'],
                cached['val_eps'],
                cached['train_s'],
                cached['train_set'],
                cached['train_speak'],
                cached['val_s'],
                cached['val_set'],
                cached['val_speak'],
            )

    with contextlib.redirect_stdout(io.StringIO()):
        train_s, train_set, train_speak = load_or_build_dataset(
            n_train,
            seed=seed,
            context_mode=context_mode,
        )
        val_eps = sample_episodes(n_val, seed=seed + 10_000, media_split='val')
        val_s, val_set, val_speak = materialize_dataset(val_eps, context_mode=context_mode)
        train_eps: list[OracleEpisode] = []

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                'context_mode': context_mode,
                'n_train': n_train,
                'n_val': n_val,
                'seed': seed,
                'train_eps': train_eps,
                'val_eps': val_eps,
                'train_s': train_s,
                'train_set': train_set,
                'train_speak': train_speak,
                'val_s': val_s,
                'val_set': val_set,
                'val_speak': val_speak,
            },
            cache_path,
        )
        print(f'[data] saved dataset cache -> {cache_path}', flush=True)
    return train_eps, val_eps, train_s, train_set, train_speak, val_s, val_set, val_speak


class _SimpleMetricsLogger:
    """Minimal stdlib JSONL metrics writer compatible with `ettin/scripts/monitor.py`."""

    def __init__(self, metrics_dir: Path, *, run_name: str, config: dict[str, Any]) -> None:
        self.metrics_dir = Path(metrics_dir)
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.metrics_dir / 'meta.json'
        self.metrics_path = self.metrics_dir / 'metrics.jsonl'
        self._step = -1
        self._finished = False
        self._meta: dict[str, Any] = {
            'run_id': self.metrics_dir.name,
            'run_name': run_name,
            'pid': os.getpid(),
            'started_at': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
            'started_ts': time.time(),
            'status': 'running',
            'config': config,
        }
        self._write_meta()
        self._fp = self.metrics_path.open('a', encoding='utf-8')
        # Emit canonical log line so `ettin.service.worker` links `run_dir` immediately.
        print(f'Local metrics log: {self.metrics_dir}', flush=True)

    def _write_meta(self) -> None:
        text = json.dumps(self._meta, indent=2, default=str)
        fd, tmp_name = tempfile.mkstemp(dir=self.metrics_dir, prefix='.meta.json.', suffix='.tmp')
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as fh:
                fh.write(text)
                fh.flush()
            os.replace(tmp_path, self.meta_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    def update_config(self, updates: dict[str, Any]) -> None:
        """Update logged run config fields (e.g., resolved bundle `context_mode`) and rewrite `meta.json`."""
        self._meta['config'].update(updates)
        self._write_meta()

    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:
        if not metrics:
            return
        self._step = int(step) if step is not None else self._step + 1
        clean: dict[str, Any] = {}
        for k, v in metrics.items():
            if isinstance(v, float) and not math.isfinite(v):
                continue
            clean[str(k)] = v
        if not clean:
            return
        if self._fp.closed:
            self._fp = self.metrics_path.open('a', encoding='utf-8')
        row = {'step': self._step, 'ts': time.time(), 'metrics': clean}
        self._fp.write(json.dumps(row, default=str) + '\n')
        self._fp.flush()

    def finish(self, status: str = 'done', summary: dict[str, Any] | None = None) -> None:
        if not self._fp.closed:
            self._fp.flush()
            self._fp.close()
        if self._finished:
            return
        self._finished = True
        self._meta['status'] = status
        self._meta['finished_at'] = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
        self._meta['finished_ts'] = time.time()
        if summary:
            self._meta['summary'] = summary
        self._write_meta()


class _ProgressTracker:
    """Throttled atomic `progress.json` writer computing smooth stage fraction and remaining ETA."""

    def __init__(
        self,
        progress_path: Path | None,
        *,
        stage_id: str,
        phases: Sequence[tuple[str, str, float]],
        min_interval_sec: float = 1.5,
    ) -> None:
        self.progress_path = progress_path
        self.stage_id = stage_id
        self.phases = [(pid, label, max(1.0, float(est_sec))) for pid, label, est_sec in phases]
        self.min_interval_sec = float(min_interval_sec)
        self.stage_started_ts = time.time()
        self._phase_idx = 0
        self._phase_started_ts = self.stage_started_ts
        self._epoch_key: tuple[int, int] | None = None
        self._epoch_started_ts = self.stage_started_ts
        self._phase_epoch_durations: list[float] = []
        self._last_write_mono = 0.0
        self.phase_durations_sec: dict[str, float] = {}
        self._total_est = max(1.0, sum(est for _, _, est in self.phases))

    def _write(self, payload: dict[str, Any]) -> None:
        if self.progress_path is None:
            return
        self.progress_path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(payload, indent=2, default=str)
        fd, tmp_name = tempfile.mkstemp(dir=self.progress_path.parent, prefix='.progress.json.', suffix='.tmp')
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as fh:
                fh.write(text)
                fh.flush()
            for attempt in range(4):
                try:
                    os.replace(tmp_path, self.progress_path)
                    return
                except PermissionError:
                    if attempt == 3:
                        raise
                    time.sleep(0.02)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    def start_phase(self, phase_id: str, detail: str = '') -> None:
        """Mark the start of a named sub-phase and emit an immediate progress update."""
        now = time.time()
        for idx, (pid, _, _) in enumerate(self.phases):
            if pid == phase_id:
                self._phase_idx = idx
                break
        self._phase_started_ts = now
        self._epoch_key = None
        self._epoch_started_ts = now
        self._phase_epoch_durations = []
        self.update({'phase_fraction': 0.0, 'detail': detail or 'Starting…', 'force': True})

    def finish_phase(self, phase_id: str) -> None:
        """Record actual elapsed duration of a completed sub-phase."""
        self.phase_durations_sec[phase_id] = round(max(0.0, time.time() - self._phase_started_ts), 2)

    def _speed_scale(self, cur_est: float, phase_elapsed: float, phase_frac: float) -> float:
        """Blend observed phase speed with nominal GPU priors to keep multi-phase ETAs stable."""
        done_actual = 0.0
        done_est = 0.0
        for pid, _, est in self.phases[: self._phase_idx]:
            if pid in self.phase_durations_sec:
                done_actual += self.phase_durations_sec[pid]
                done_est += est
        if phase_frac >= 0.08 and phase_elapsed > 1.0:
            done_actual += phase_elapsed
            done_est += cur_est * phase_frac
        if done_est <= 0.0:
            return 1.0
        return max(0.25, min(4.0, done_actual / done_est))

    def update(self, info: dict[str, Any]) -> None:
        """Update current phase progress and recompute remaining ETA (throttled unless `force=True`)."""
        if self.progress_path is None or not self.phases:
            return
        now = time.time()
        force = bool(info.get('force', False))

        # Track epoch boundaries before throttling so epoch elapsed/ETA stays accurate across transitions.
        ep_raw = info.get('epoch')
        ep_total_raw = info.get('epochs_total')
        ep_num = int(ep_raw) if isinstance(ep_raw, (int, float)) and ep_raw > 0 else None
        ep_total = int(ep_total_raw) if isinstance(ep_total_raw, (int, float)) and ep_total_raw > 0 else None
        if ep_num is not None and ep_total is not None:
            cur_ep_key = (self._phase_idx, ep_num)
            if cur_ep_key != self._epoch_key:
                if self._epoch_key is not None and self._epoch_key[0] == self._phase_idx:
                    prev_dur = max(0.0, now - self._epoch_started_ts)
                    if prev_dur > 0.0:
                        self._phase_epoch_durations = [*self._phase_epoch_durations[-3:], prev_dur]
                    self._epoch_started_ts = now
                else:
                    self._epoch_started_ts = self._phase_started_ts if ep_num == 1 else now
                self._epoch_key = cur_ep_key
                force = True

        now_mono = time.monotonic()
        if not force and (now_mono - self._last_write_mono) < self.min_interval_sec:
            return
        self._last_write_mono = now_mono

        pid, label, cur_est = self.phases[min(self._phase_idx, len(self.phases) - 1)]
        if 'phase_fraction' in info:
            phase_frac = float(info['phase_fraction'])
        elif info.get('steps_total'):
            phase_frac = float(info.get('step', 0)) / max(1.0, float(info['steps_total']))
        else:
            phase_frac = 0.0
        phase_frac = max(0.0, min(1.0, phase_frac))

        # Compute within-epoch progress fraction, elapsed time, and remaining epoch ETA when in an epoch loop.
        epoch_frac: float | None = None
        epoch_elapsed: float | None = None
        epoch_eta: float | None = None
        if ep_num is not None and ep_total is not None:
            step_raw = info.get('step')
            steps_total_raw = info.get('steps_total')
            if 'epoch_fraction' in info and isinstance(info['epoch_fraction'], (int, float)):
                epoch_frac = max(0.0, min(1.0, float(info['epoch_fraction'])))
            elif (
                isinstance(step_raw, (int, float))
                and isinstance(steps_total_raw, (int, float))
                and steps_total_raw > 0
            ):
                epoch_frac = max(0.0, min(1.0, float(step_raw) / float(steps_total_raw)))
            epoch_elapsed = max(0.0, now - self._epoch_started_ts)
            if epoch_frac is not None:
                if epoch_frac >= 1.0:
                    epoch_eta = 0.0
                elif epoch_frac >= 0.05 and epoch_elapsed > 0.5:
                    epoch_eta = max(0.0, (epoch_elapsed / epoch_frac) * (1.0 - epoch_frac))
                elif self._phase_epoch_durations:
                    avg_ep = sum(self._phase_epoch_durations) / len(self._phase_epoch_durations)
                    epoch_eta = max(0.0, avg_ep * (1.0 - epoch_frac))

        phase_elapsed = max(0.0, now - self._phase_started_ts)
        stage_elapsed = max(0.0, now - self.stage_started_ts)
        scale = self._speed_scale(cur_est, phase_elapsed, phase_frac)

        # Estimate remaining time inside this phase + all downstream phases in this stage.
        if phase_frac >= 0.05 and phase_elapsed > 0.5:
            phase_eta = max(0.0, (phase_elapsed / phase_frac) * (1.0 - phase_frac))
        else:
            phase_eta = max(0.0, cur_est * scale * (1.0 - phase_frac))
        rem_downstream = sum(est for _, _, est in self.phases[self._phase_idx + 1 :]) * scale
        stage_eta = phase_eta + rem_downstream

        done_weight = sum(est for _, _, est in self.phases[: self._phase_idx]) + cur_est * phase_frac
        stage_frac = max(0.0, min(1.0, done_weight / self._total_est))

        payload = {
            'stage': self.stage_id,
            'phase': pid,
            'phase_label': label,
            'phase_index': self._phase_idx + 1,
            'phase_total': len(self.phases),
            'epoch': info.get('epoch'),
            'epochs_total': info.get('epochs_total'),
            'step': info.get('step'),
            'steps_total': info.get('steps_total'),
            'epoch_fraction': round(epoch_frac, 4) if epoch_frac is not None else None,
            'epoch_elapsed_sec': round(epoch_elapsed, 1) if epoch_elapsed is not None else None,
            'epoch_eta_sec': round(epoch_eta, 1) if epoch_eta is not None else None,
            'phase_fraction': round(phase_frac, 4),
            'stage_fraction': round(stage_frac, 4),
            'elapsed_sec': round(stage_elapsed, 1),
            'phase_elapsed_sec': round(phase_elapsed, 1),
            'phase_eta_sec': round(phase_eta, 1),
            'stage_eta_sec': round(stage_eta, 1),
            'stage_started_ts': self.stage_started_ts,
            'updated_ts': now,
            'detail': str(info.get('detail') or ''),
            'done': False,
        }
        try:
            self._write(payload)
        except OSError:
            pass

    def finish(self, status: str = 'done') -> None:
        """Write final 100% progress state once the stage finishes."""
        if self.progress_path is None:
            return
        now = time.time()
        pid, label, _ = self.phases[-1] if self.phases else ('done', 'Done', 1.0)
        try:
            self._write({
                'stage': self.stage_id,
                'phase': pid,
                'phase_label': label,
                'phase_index': len(self.phases),
                'phase_total': len(self.phases),
                'phase_fraction': 1.0 if status == 'done' else 0.0,
                'stage_fraction': 1.0 if status == 'done' else 0.0,
                'elapsed_sec': round(max(0.0, now - self.stage_started_ts), 1),
                'phase_eta_sec': 0.0,
                'stage_eta_sec': 0.0,
                'stage_started_ts': self.stage_started_ts,
                'updated_ts': now,
                'detail': 'Completed' if status == 'done' else f'Ended ({status})',
                'done': True,
                'status': status,
            })
        except OSError:
            pass


def _episode_fuzzy_key(ep: Any) -> str:
    """Extract fuzzy canonical command string from an `OracleEpisode` or test stub."""
    scen = getattr(ep, 'scenario', None)
    if scen is not None:
        cmd = getattr(scen, 'command', None)
        if cmd:
            return fuzzy_canonical_command(str(cmd))
        if isinstance(scen, str):
            return fuzzy_canonical_command(scen)
    if isinstance(ep, str):
        return fuzzy_canonical_command(ep)
    return ''


def _sample_clean_sim_episodes(
    n: int,
    *,
    seed: int,
    blocked_fuzzy_keys: frozenset[str] | set[str] = frozenset(),
    sim_sampler: Callable[..., Sequence[Any]] = sample_episodes,
) -> list[Any]:
    """Sample `n` simulated episodes, rejecting any candidate colliding with `blocked_fuzzy_keys`."""
    if n <= 0:
        return []
    blocked = frozenset(k for k in blocked_fuzzy_keys if k)
    uses_default_sampler = sim_sampler is sample_episodes

    def _draw(count: int, cur_seed: int) -> Sequence[Any]:
        if uses_default_sampler:
            return sim_sampler(count, seed=cur_seed, media_split='train')
        return sim_sampler(count, seed=cur_seed)

    if not blocked:
        return list(_draw(n, seed))[:n]

    collected: list[Any] = []
    for attempt in range(20):
        remaining = n - len(collected)
        if remaining <= 0:
            break
        batch_n = remaining if attempt == 0 else max(remaining * 2, 16)
        for ep in _draw(batch_n, seed + attempt * 131):
            fk = _episode_fuzzy_key(ep)
            if fk and fk in blocked:
                continue
            collected.append(ep)
            if len(collected) >= n:
                break
    return collected


def _load_dataset_bundle(
    bundle_path: Path,
    default_context_mode: str,
) -> tuple[
    str,
    list[OracleEpisode],
    list[OracleEpisode],
    int,
    frozenset[str],
    list[StepperExample],
    list[Any],
    list[Any],
    list[StepperExample],
    list[Any],
    list[Any],
]:
    """Load a pre-materialized `.pt` dataset bundle; never exposes `test_eps` to Stages 4-5."""
    cached = torch.load(bundle_path, map_location='cpu', weights_only=False)
    bundle_mode = normalize_context_mode(cached.get('context_mode', default_context_mode))
    train_eps = list(cached.get('train_eps') or ())
    val_eps = list(cached.get('val_eps') or ())
    test_eps = list(cached.get('test_eps') or cached.get('golden_real_eps') or ())
    test_count = len(test_eps)
    heldout_fuzzy_keys = frozenset(
        str(k) for k in (cached.get('heldout_fuzzy_keys') or ()) if str(k)
    ) | frozenset(
        fk for fk in (_episode_fuzzy_key(ep) for ep in (*val_eps, *test_eps)) if fk
    )
    train_s = list(cached['train_s'])
    train_set = list(cached['train_set'])
    train_speak = list(cached['train_speak'])
    val_s = list(cached['val_s'])
    val_set = list(cached['val_set'])
    val_speak = list(cached['val_speak'])
    print(
        f'[data] loaded dataset bundle from {bundle_path} (context_mode={bundle_mode}): '
        f'train(stepper={len(train_s)}, set={len(train_set)}, speak={len(train_speak)}, eps={len(train_eps)}) '
        f'val(stepper={len(val_s)}, set={len(val_set)}, speak={len(val_speak)}, eps={len(val_eps)}), '
        f'heldout_test={test_count} (untouched), blocked_fuzzy={len(heldout_fuzzy_keys)}',
        flush=True,
    )
    return (
        bundle_mode,
        train_eps,
        val_eps,
        test_count,
        heldout_fuzzy_keys,
        train_s,
        train_set,
        train_speak,
        val_s,
        val_set,
        val_speak,
    )


DAGGER_MIN_HARVEST_STEPPER = 15
DAGGER_MIN_HARVEST_SET = 10
_CHALLENGING_PATTERNS: frozenset[str] = frozenset({
    'conditional',
    'compound',
    'relative',
    'status',
    'continuation',
    'active_only',
    'forecast',
    'media_query',
})


def _dagger_finetune_decisions(
    n_stepper: int,
    n_set: int,
    *,
    min_stepper: int = DAGGER_MIN_HARVEST_STEPPER,
    min_set: int = DAGGER_MIN_HARVEST_SET,
) -> tuple[bool, bool]:
    """Decide whether harvested DAgger counts meet minimum thresholds to justify fine-tuning each specialist."""
    return int(n_stepper) >= int(min_stepper), int(n_set) >= int(min_set)


def _is_challenging_episode(ep: Any) -> bool:
    """Return True for multi-step, conditional, compound, status, relative, or non-direct episodes."""
    steps = getattr(ep, 'oracle_steps', None)
    if steps:
        if len(steps) >= 3:
            return True
        if any(getattr(st, 'op', '') in ('get_state', 'speak_state', 'answer') for st in steps):
            return True
    pattern = str(getattr(ep, 'pattern', '') or '').strip().lower()
    if pattern in _CHALLENGING_PATTERNS:
        return True
    family = str(getattr(ep, 'family', '') or '').strip().lower()
    if family and not family.startswith(('direct_', 'real_log')):
        return True
    return False


def _select_prioritized_episodes(
    candidates: Sequence[Any],
    n: int,
    *,
    rng: random.Random,
    hard_frac: float = 0.80,
) -> list[Any]:
    """Select `n` episodes prioritizing challenging multi-step/conditional/status cases while preserving fallback behavior."""
    if n <= 0 or not candidates:
        return []
    hard = [ep for ep in candidates if _is_challenging_episode(ep)]
    easy = [ep for ep in candidates if not _is_challenging_episode(ep)]

    # Fall back to standard shuffled sampling (cycling if n > len) when all candidates are homogeneous or stubs.
    if not hard or not easy:
        out: list[Any] = []
        base = list(candidates)
        while len(out) < n:
            order = list(base)
            rng.shuffle(order)
            out.extend(order[: n - len(out)])
        return out

    rng.shuffle(hard)
    rng.shuffle(easy)
    want_hard = round(n * max(0.0, min(1.0, float(hard_frac))))
    want_easy = n - want_hard

    if len(candidates) >= n:
        chosen_hard = hard[: min(len(hard), want_hard)]
        chosen_easy = easy[: min(len(easy), want_easy)]
        rem = n - (len(chosen_hard) + len(chosen_easy))
        if rem > 0:
            extra_hard = hard[len(chosen_hard) : len(chosen_hard) + rem]
            chosen_hard.extend(extra_hard)
            rem -= len(extra_hard)
        if rem > 0:
            chosen_easy.extend(easy[len(chosen_easy) : len(chosen_easy) + rem])
        out = [*chosen_hard, *chosen_easy]
        rng.shuffle(out)
        return out

    # When n > len(candidates), include every candidate once and fill surplus primarily from challenging episodes.
    out = list(candidates)
    while len(out) < n:
        order = list(hard)
        rng.shuffle(order)
        out.extend(order[: n - len(out)])
    rng.shuffle(out)
    return out


def _build_rl_episode_pool(
    train_eps: Sequence[Any],
    pool_size: int,
    *,
    real_pct: float,
    seed: int,
    sim_sampler: Callable[..., Sequence[Any]] = sample_episodes,
    blocked_fuzzy_keys: frozenset[str] | set[str] = frozenset(),
) -> tuple[list[Any], int, int]:
    """Build a shuffled mixed real+synthetic RL episode pool prioritizing challenging non-trivial episodes."""
    if pool_size <= 0:
        return [], 0, 0

    blocked = frozenset(k for k in blocked_fuzzy_keys if k)
    clean_real = [
        ep for ep in train_eps
        if not blocked or (_episode_fuzzy_key(ep) not in blocked)
    ]

    # Compute exact real vs simulated slot counts, falling back to 100% synthetic if no real episodes exist.
    pct = max(0.0, min(100.0, float(real_pct)))
    n_real = round(pool_size * (pct / 100.0)) if clean_real else 0
    n_real = max(0, min(pool_size, n_real))
    n_sim = pool_size - n_real

    rng = random.Random(seed + 30_001)

    # Prioritize multi-step/conditional/compound/status real episodes over trivial 1-step direct turns.
    real_chunk = _select_prioritized_episodes(clean_real, n_real, rng=rng, hard_frac=0.80) if (n_real > 0 and clean_real) else []

    # Oversample clean sim candidates and prioritize challenging episodes so dynamic_sampling gets informative groups.
    sim_chunk: list[Any] = []
    if n_sim > 0:
        sim_cand_n = min(n_sim * 2, n_sim + 1500)
        sim_cands = _sample_clean_sim_episodes(
            sim_cand_n,
            seed=seed + 30_000,
            blocked_fuzzy_keys=blocked,
            sim_sampler=sim_sampler,
        )
        sim_chunk = _select_prioritized_episodes(sim_cands, n_sim, rng=rng, hard_frac=0.85)

    pool = [*real_chunk, *sim_chunk]
    rng.shuffle(pool)
    return pool, len(real_chunk), len(sim_chunk)


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Train Agentic S1 Specialist Models: StepPlanner, ParamSelector, and ReadoutSelector (SFT -> DAgger -> RL).'
    )
    parser.add_argument('--base', default=DEFAULT_BACKBONE, help='Default HuggingFace Ettin backbone for stepper & set_state')
    parser.add_argument('--stepper-base', default=None, help='Optional backbone override for StepPlannerStudent')
    parser.add_argument('--set-base', default=None, help='Optional backbone override for ParamSelectorStudent')
    parser.add_argument('--speak-base', default=DEFAULT_SPEAK_BACKBONE, help='HuggingFace Ettin backbone for ReadoutSelectorStudent')
    parser.add_argument('--max-tokens', type=int, default=AGENTIC_MAX_TOKENS)
    parser.add_argument('--context-mode', choices=CONTEXT_MODES, default=DEFAULT_CONTEXT_MODE, help='Context & entity formatting mode')
    parser.add_argument('--phase', choices=('all', 'sft', 'post_train'), default='all', help='Training phase to execute')
    parser.add_argument('--dataset-bundle', type=Path, default=None, help='Pre-materialized .pt bundle (loaded directly without count/seed rejection)')
    parser.add_argument('--dataset-cache', type=Path, default=None, help='Optional .pt path to cache sampled/materialized episodes')
    parser.add_argument('--train-episodes', type=int, default=1600)
    parser.add_argument('--val-episodes', type=int, default=200)
    parser.add_argument('--set-epochs', type=int, default=12)
    parser.add_argument('--speak-epochs', type=int, default=12)
    parser.add_argument('--stepper-epochs', type=int, default=5)
    parser.add_argument('--set-lr', type=float, default=8e-5, help='Backbone LR for ParamSelectorStudent')
    parser.add_argument('--set-head-lr', type=float, default=3.5e-4, help='Head LR for ParamSelectorStudent')
    parser.add_argument('--speak-lr', type=float, default=6.5e-5, help='Backbone LR for ReadoutSelectorStudent')
    parser.add_argument('--speak-head-lr', type=float, default=2.5e-4, help='Head LR for ReadoutSelectorStudent')
    parser.add_argument('--stepper-lr', type=float, default=8e-5, help='Backbone LR for StepPlannerStudent')
    parser.add_argument('--stepper-head-lr', type=float, default=3e-4, help='Head LR for StepPlannerStudent')
    parser.add_argument('--weight-decay', type=float, default=0.01, help='Encoder backbone weight decay')
    parser.add_argument('--llrd', type=float, default=0.92, help='Layer-wise LR decay factor across encoder layers')
    parser.add_argument('--balance-alpha', type=float, default=0.5, help='Family oversampling temperature for SetState SFT (1.0=off)')
    parser.add_argument('--sim-epoch-frac', type=float, default=1.0, help='Fraction of synthetic sim rotated per epoch for SetState/Stepper (real/DAgger always 100%)')
    parser.add_argument('--sim-anneal-end-frac', type=float, default=0.35, help='Final-epoch sim fraction for Sim->Real annealing curriculum (1.0=off)')
    parser.add_argument('--online-aug-prob', type=float, default=0.40, help='Per-epoch online Q: voice/STT jitter probability')
    parser.add_argument('--oov-span-prob', type=float, default=0.15, help='Per-epoch OOV span-internal swap probability for media_query targets')
    parser.add_argument('--stepper-consistency-alpha', type=float, default=0.25, help='Clean<->noisy symmetric KL weight for Stepper late epochs (0=off)')
    parser.add_argument('--permute-prob', type=float, default=0.65, help='Per-epoch question & unordered-option shuffle probability')
    parser.add_argument('--rdrop-alpha', type=float, default=0.3, help='R-Drop symmetric KL weight for SetState & SpeakState SFT')
    parser.add_argument('--set-rdrop-start-epoch', type=int, default=None, help='Epoch to activate SetState R-Drop (default: final 4 epochs when epochs >= 6)')
    parser.add_argument('--set-patience', type=int, default=4, help='Early-stop patience for SetState SFT after R-Drop activates (0=off)')
    parser.add_argument('--ema-decay', type=float, default=0.995, help='EMA weight decay for SetState/SpeakState/Stepper (0=off)')
    parser.add_argument('--speak-batch-size', type=int, default=16, help='Batch size for ReadoutSelectorStudent')
    parser.add_argument('--dagger-episodes', type=int, default=300)
    parser.add_argument('--dagger-epochs', type=int, default=2)
    parser.add_argument('--rl-algo', choices=('none', *RL_ALGOS), default='cispo', help='Phase 3 RL algorithm')
    parser.add_argument('--rl-target-updates', type=int, default=None, help='Target Phase 3 RL gradient updates (auto-sizes episode cap)')
    parser.add_argument('--rl-episodes', type=int, default=None, help='Max Phase 3 RL rollout episode cap (auto-sized from --rl-target-updates when omitted)')
    parser.add_argument('--rl-group-size', type=int, default=8)
    parser.add_argument('--rl-groups-per-update', type=int, default=16)
    parser.add_argument('--rl-real-pct', type=float, default=25.0, help='Target %% of RL rollout episodes drawn from real curated train episodes (0-100)')
    parser.add_argument('--rl-kl-coef', type=float, default=0.25)
    parser.add_argument('--rl-temp', type=float, default=1.2)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument(
        '--models',
        nargs='+',
        choices=('stepper', 'set_state', 'speak_state'),
        default=None,
        help='Optional subset of specialists to train during SFT; untouched models are preserved from --init-checkpoint-dir',
    )
    parser.add_argument('--note', default='', help='Optional human note stored in checkpoint metadata and summary')
    parser.add_argument('--init-set-state', type=Path, default=None, help='Optional existing ParamSelectorStudent checkpoint for warm-start')
    parser.add_argument('--init-speak-state', type=Path, default=None, help='Optional existing ReadoutSelectorStudent checkpoint for warm-start')
    parser.add_argument('--init-stepper', type=Path, default=None, help='Optional existing StepPlannerStudent checkpoint for warm-start')
    parser.add_argument('--warm-start-dir', type=Path, default=None, help='Optional Stage 4 checkpoint directory to warm-start all selected SFT models at reduced LR')
    parser.add_argument('--init-checkpoint-dir', type=Path, default=None, help='Source checkpoint directory for --phase post_train or partial SFT')
    parser.add_argument('--metrics-dir', type=Path, default=None, help='Optional directory for monitor.py-compatible meta.json + metrics.jsonl')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--checkpoint-dir', type=Path, default=_REPO_ROOT / 'data' / 'checkpoints')
    args = parser.parse_args()

    stepper_base = args.stepper_base or args.base
    set_base = args.set_base or args.base
    speak_base = args.speak_base
    context_mode = normalize_context_mode(args.context_mode)

    selected_models = set(args.models) if args.models else {'stepper', 'set_state', 'speak_state'}

    _seed_all(args.seed)
    device = _resolve_device()
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Resolve metrics directory: explicit --metrics-dir > ETTIN_METRICS_DIR env > auto-timestamped runs dir.
    effective_metrics_dir: Path | None = args.metrics_dir
    if effective_metrics_dir is not None and str(effective_metrics_dir).strip().lower() in ('none', 'off', 'disable'):
        effective_metrics_dir = None
    elif effective_metrics_dir is None:
        env_metrics_dir = os.environ.get('ETTIN_METRICS_DIR', '').strip()
        if env_metrics_dir:
            effective_metrics_dir = Path(env_metrics_dir)
        else:
            from nano_voice_agent.config import RUNS_DIR

            stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
            effective_metrics_dir = RUNS_DIR / f'{stamp}_agentic_{args.phase}'

    metrics_logger: _SimpleMetricsLogger | None = None
    if effective_metrics_dir is not None:
        metrics_logger = _SimpleMetricsLogger(
            effective_metrics_dir,
            run_name=f'agentic_{args.phase}',
            config={
                'arch': f'agentic_{args.phase}',
                'arch_version': DEFAULT_ARCH_VERSION,
                'phase': args.phase,
                'selected_models': sorted(selected_models),
                'note': str(args.note or ''),
                'context_mode': context_mode,
                'stepper_base': stepper_base,
                'set_base': set_base,
                'speak_base': speak_base,
                'max_tokens': args.max_tokens,
                'set_epochs': args.set_epochs,
                'speak_epochs': args.speak_epochs,
                'stepper_epochs': args.stepper_epochs,
                'set_lr': args.set_lr,
                'weight_decay': args.weight_decay,
                'llrd': args.llrd,
                'balance_alpha': args.balance_alpha,
                'online_aug_prob': args.online_aug_prob,
                'rdrop_alpha': args.rdrop_alpha,
                'seed': args.seed,
            },
        )
    metrics_cb = metrics_logger.log if metrics_logger is not None else None
    progress_path = (effective_metrics_dir / 'progress.json') if effective_metrics_dir is not None else None
    tracker: _ProgressTracker | None = None

    try:
        # 1. Load pre-materialized dataset bundle or generate/cache exact-house splits (test remains untouched).
        t0 = time.perf_counter()
        test_count = 0
        heldout_fuzzy_keys: frozenset[str] = frozenset()
        stt_confusions: dict[str, list[str]] | None = None
        if args.dataset_bundle is not None:
            (
                context_mode,
                train_eps,
                val_eps,
                test_count,
                heldout_fuzzy_keys,
                train_s,
                train_set,
                train_speak,
                val_s,
                val_set,
                val_speak,
            ) = _load_dataset_bundle(args.dataset_bundle, context_mode)
            stt_sidecar = args.dataset_bundle.parent / 'stt_confusions.json'
            if stt_sidecar.is_file():
                try:
                    raw_stt = json.loads(stt_sidecar.read_text(encoding='utf-8'))
                    if isinstance(raw_stt, dict) and raw_stt:
                        stt_confusions = {str(k): [str(v) for v in vs] for k, vs in raw_stt.items() if isinstance(vs, list) and vs}
                except (OSError, json.JSONDecodeError):
                    stt_confusions = None
        else:
            train_eps, val_eps, train_s, train_set, train_speak, val_s, val_set, val_speak = (
                _load_or_materialize_dataset(
                    args.dataset_cache,
                    args.train_episodes,
                    args.val_episodes,
                    seed=args.seed,
                    context_mode=context_mode,
                )
            )
            heldout_fuzzy_keys = frozenset(
                fk for fk in (_episode_fuzzy_key(ep) for ep in val_eps) if fk
            )
            print(
                f'[data] materialized in {time.perf_counter() - t0:.1f}s: '
                f'train(stepper={len(train_s)}, set={len(train_set)}, speak={len(train_speak)}) '
                f'val(stepper={len(val_s)}, set={len(val_set)}, speak={len(val_speak)})',
                flush=True,
            )
        real_train_eps = [
            ep for ep in train_eps
            if getattr(ep, 'source', 'real') == 'real'
            and _episode_fuzzy_key(ep) not in heldout_fuzzy_keys
        ]
        if metrics_logger is not None:
            metrics_logger.update_config({'context_mode': context_mode})
        print(
            f'[train] phase={args.phase} models={sorted(selected_models)} device={device} context_mode={context_mode} '
            f'stepper_base={stepper_base} set_base={set_base} speak_base={speak_base} max_tokens={args.max_tokens}',
            flush=True,
        )

        # Resolve RL target updates vs max episode safety cap cleanly (supporting both new and legacy CLI flags).
        rl_target_updates: int | None = max(0, int(args.rl_target_updates)) if args.rl_target_updates is not None else None
        if rl_target_updates is not None:
            if rl_target_updates == 0:
                rl_episodes = 0
            elif args.rl_episodes is not None:
                rl_episodes = max(0, int(args.rl_episodes))
            else:
                rl_episodes = max(1, rl_target_updates * max(1, int(args.rl_groups_per_update)) * 4)
        else:
            rl_episodes = 120 if args.rl_episodes is None else max(0, int(args.rl_episodes))

        # Initialize calibrated multi-phase progress & ETA tracker using empirical GPU rates.
        rl_active = args.rl_algo != 'none' and rl_episodes > 0 and (rl_target_updates is None or rl_target_updates > 0)
        rl_expected_eps = (
            min(rl_episodes, rl_target_updates * max(1, int(args.rl_groups_per_update)) * 2)
            if rl_target_updates is not None
            else rl_episodes
        )
        rl_est_sec = max(15.0, 0.16 * max(1, int(args.rl_group_size)) * rl_expected_eps)
        if args.phase == 'post_train':
            phase_plan: list[tuple[str, str, float]] = [
                ('pre_post_train', 'Baseline Closed-Loop Eval', max(8.0, 0.18 * len(val_eps))),
            ]
            if args.dagger_episodes > 0:
                phase_plan.append(('dagger_rollouts', 'DAgger Rollouts', max(10.0, 0.16 * args.dagger_episodes)))
                phase_plan.append(('stepper_dagger', 'DAgger Fine-Tuning', max(10.0, 18.0 * args.dagger_epochs)))
                phase_plan.append(('post_dagger', 'Post-DAgger Eval', max(8.0, 0.18 * len(val_eps))))
            if rl_active:
                phase_plan.append(('rl', f'RL ({args.rl_algo.upper()})', rl_est_sec))
            tracker = _ProgressTracker(progress_path, stage_id='05_post_train', phases=phase_plan)
        else:
            # Calibrate ETA priors for rotating sim slices and late-epoch R-Drop.
            sim_scale = max(0.25, min(1.0, float(args.sim_epoch_frac)))
            rdrop_scale = 0.68 if (args.rdrop_alpha > 0.0 and args.set_epochs >= 6 and args.set_rdrop_start_epoch is None) else 1.0
            phase_plan = []
            if 'set_state' in selected_models:
                phase_plan.append(('set_state_sft', 'SetState SFT', max(10.0, 0.015 * sim_scale * rdrop_scale * len(train_set) * args.set_epochs)))
            if 'speak_state' in selected_models:
                phase_plan.append(('speak_state_sft', 'SpeakState SFT', max(5.0, 0.005 * len(train_speak) * args.speak_epochs)))
            if 'stepper' in selected_models:
                phase_plan.append(('stepper_sft', 'Stepper SFT', max(15.0, 0.019 * sim_scale * len(train_s) * args.stepper_epochs)))
            phase_plan.append(('post_sft', 'Closed-Loop Eval', max(8.0, 0.14 * len(val_eps))))
            if args.phase == 'all' and args.dagger_episodes > 0:
                phase_plan.append(('dagger_rollouts', 'DAgger Rollouts', max(10.0, 0.16 * args.dagger_episodes)))
                phase_plan.append(('stepper_dagger', 'DAgger Fine-Tuning', max(10.0, 18.0 * args.dagger_epochs)))
            if args.phase == 'all' and rl_active:
                phase_plan.append(('rl', f'RL ({args.rl_algo.upper()})', rl_est_sec))
            tracker = _ProgressTracker(progress_path, stage_id='04_train_sft', phases=phase_plan)

        sample_counts: dict[str, Any] = {
            'train_stepper': len(train_s),
            'train_set_state': len(train_set),
            'train_speak_state': len(train_speak),
            'val_stepper': len(val_s),
            'val_set_state': len(val_set),
            'val_speak_state': len(val_speak),
            'val_episodes': len(val_eps),
            'train_episodes': len(train_eps),
            'real_train_episodes': len(real_train_eps),
            'test_episodes': test_count,
        }

        set_ckpt = args.checkpoint_dir / 'agentic_set_state.pt'
        speak_ckpt = args.checkpoint_dir / 'agentic_speak_state.pt'
        stepper_ckpt = args.checkpoint_dir / 'agentic_stepper.pt'
        summary_path = args.checkpoint_dir / 'agentic_train_summary.json'
        per_model_stats: dict[str, dict[str, Any]] = {}

        pre_eval: dict[str, float] | None = None
        if args.phase == 'post_train':
            # Load pre-trained SFT specialists from --init-checkpoint-dir and mirror frozen specialists into output dir.
            init_dir = args.init_checkpoint_dir or args.checkpoint_dir
            init_set_ckpt = init_dir / 'agentic_set_state.pt'
            init_speak_ckpt = init_dir / 'agentic_speak_state.pt'
            init_stepper_ckpt = init_dir / 'agentic_stepper.pt'

            set_model, set_exact = _load_or_build_set_state(
                init_set_ckpt, set_base, args.max_tokens, device, default_context_mode=context_mode
            )
            speak_model, speak_exact = _load_or_build_speak_state(
                init_speak_ckpt, speak_base, args.max_tokens, device, default_context_mode=context_mode
            )
            stepper, stepper_acc = _load_stepper(
                init_stepper_ckpt, stepper_base, args.max_tokens, device, default_context_mode=context_mode
            )
            per_model_stats['set_state'] = _read_ckpt_training_info(init_set_ckpt, 'set_state')
            per_model_stats['speak_state'] = _read_ckpt_training_info(init_speak_ckpt, 'speak_state')
            per_model_stats['stepper'] = _read_ckpt_training_info(init_stepper_ckpt, 'stepper')
            if init_dir.resolve() != args.checkpoint_dir.resolve():
                shutil.copy2(init_set_ckpt, set_ckpt)
                shutil.copy2(init_speak_ckpt, speak_ckpt)

            tracker.start_phase('pre_post_train', f'Baseline eval ({len(val_eps)} eps)')
            pre_eval = evaluate_closed_loop(
                stepper, set_model, speak_model, val_eps, tag='pre_post_train', progress_cb=tracker.update
            )
            pre_eval['val_ppl'] = _eval_stepper_accuracy(stepper, val_s, device)['ppl']
            tracker.finish_phase('pre_post_train')
            if metrics_cb is not None:
                metrics_cb({f'pre_post_train/{k}': v for k, v in pre_eval.items()})
            final_eval = pre_eval
        else:
            src_dir = args.init_checkpoint_dir or args.checkpoint_dir
            # Resolve optional directory-wide warm-start checkpoints when --warm-start-dir is supplied.
            init_set_path = args.init_set_state
            init_speak_path = args.init_speak_state
            init_stepper_path = args.init_stepper
            if args.warm_start_dir is not None and args.warm_start_dir.is_dir():
                if init_set_path is None and (args.warm_start_dir / 'agentic_set_state.pt').is_file():
                    init_set_path = args.warm_start_dir / 'agentic_set_state.pt'
                if init_speak_path is None and (args.warm_start_dir / 'agentic_speak_state.pt').is_file():
                    init_speak_path = args.warm_start_dir / 'agentic_speak_state.pt'
                if init_stepper_path is None and (args.warm_start_dir / 'agentic_stepper.pt').is_file():
                    init_stepper_path = args.warm_start_dir / 'agentic_stepper.pt'

            # 2. Phase 1a: Train or preserve ParamSelectorStudent (`set_state` choice + noul specialist).
            src_set_ckpt = src_dir / 'agentic_set_state.pt'
            if 'set_state' not in selected_models and src_set_ckpt.is_file():
                set_model, set_exact = _load_or_build_set_state(
                    src_set_ckpt, set_base, args.max_tokens, device, default_context_mode=context_mode
                )
                per_model_stats['set_state'] = _read_ckpt_training_info(src_set_ckpt, 'set_state')
                if src_set_ckpt.resolve() != set_ckpt.resolve():
                    shutil.copy2(src_set_ckpt, set_ckpt)
            else:
                set_model = ParamSelectorStudent(base=set_base, max_tokens=args.max_tokens, context_mode=context_mode)
                set_bb_lr, set_hd_lr = args.set_lr, args.set_head_lr
                if init_set_path is not None:
                    init_ckpt = torch.load(init_set_path, map_location='cpu', weights_only=True)
                    set_model = ParamSelectorStudent(
                        base=str(init_ckpt.get('base', set_base)),
                        max_tokens=int(init_ckpt.get('max_tokens', args.max_tokens)),
                        compact_choice_labels=bool(init_ckpt.get('compact_choice_labels', True)),
                        context_mode=normalize_context_mode(init_ckpt.get('context_mode', context_mode)),
                        arch_version=int(init_ckpt.get('arch_version', 1)),
                    )
                    set_model.load_state_dict(init_ckpt['state_dict'])
                    set_bb_lr, set_hd_lr = min(set_bb_lr, 4e-5), min(set_hd_lr, 1.5e-4)
                    print(f'[init] warm-started ParamSelectorStudent from {init_set_path}', flush=True)
                set_model.to(device)
                tracker.start_phase('set_state_sft', f'ParamSelector SFT ({args.set_epochs} epochs)')
                set_stats: dict[str, Any] = {}
                set_exact = train_set_state_sft(
                    set_model,
                    train_set,
                    val_set,
                    device=device,
                    epochs=args.set_epochs,
                    batch_size=args.batch_size,
                    backbone_lr=set_bb_lr,
                    head_lr=set_hd_lr,
                    weight_decay=args.weight_decay,
                    llrd=args.llrd,
                    balance_alpha=args.balance_alpha,
                    online_aug_prob=args.online_aug_prob,
                    oov_span_prob=args.oov_span_prob,
                    permute_prob=args.permute_prob,
                    rdrop_alpha=args.rdrop_alpha,
                    rdrop_start_epoch=args.set_rdrop_start_epoch,
                    sim_epoch_frac=args.sim_epoch_frac,
                    sim_anneal_end_frac=args.sim_anneal_end_frac,
                    stt_confusions=stt_confusions,
                    patience=args.set_patience,
                    ema_decay=args.ema_decay,
                    seed=args.seed,
                    save_path=set_ckpt,
                    metrics_cb=metrics_cb,
                    progress_cb=tracker.update,
                    out_stats=set_stats,
                    note=args.note,
                )
                per_model_stats['set_state'] = set_stats
                tracker.finish_phase('set_state_sft')
                print(f'[save] wrote {set_ckpt} (val_exact={set_exact:.4f})', flush=True)

            # 3. Phase 1b: Train or preserve ReadoutSelectorStudent (lightweight noul-only `speak_state` specialist).
            src_speak_ckpt = src_dir / 'agentic_speak_state.pt'
            if 'speak_state' not in selected_models and src_speak_ckpt.is_file():
                speak_model, speak_exact = _load_or_build_speak_state(
                    src_speak_ckpt, speak_base, args.max_tokens, device, default_context_mode=context_mode
                )
                per_model_stats['speak_state'] = _read_ckpt_training_info(src_speak_ckpt, 'speak_state')
                if src_speak_ckpt.resolve() != speak_ckpt.resolve():
                    shutil.copy2(src_speak_ckpt, speak_ckpt)
            else:
                speak_model = ReadoutSelectorStudent(base=speak_base, max_tokens=args.max_tokens, context_mode=context_mode)
                speak_bb_lr, speak_hd_lr = args.speak_lr, args.speak_head_lr
                if init_speak_path is not None:
                    init_ckpt = torch.load(init_speak_path, map_location='cpu', weights_only=True)
                    speak_model = ReadoutSelectorStudent(
                        base=str(init_ckpt.get('base', speak_base)),
                        max_tokens=int(init_ckpt.get('max_tokens', args.max_tokens)),
                        context_mode=normalize_context_mode(init_ckpt.get('context_mode', context_mode)),
                        arch_version=int(init_ckpt.get('arch_version', 1)),
                    )
                    speak_model.load_state_dict(init_ckpt['state_dict'])
                    speak_bb_lr, speak_hd_lr = min(speak_bb_lr, 4e-5), min(speak_hd_lr, 1.5e-4)
                    print(f'[init] warm-started ReadoutSelectorStudent from {init_speak_path}', flush=True)
                speak_model.to(device)
                tracker.start_phase('speak_state_sft', f'ReadoutSelector SFT ({args.speak_epochs} epochs)')
                speak_stats: dict[str, Any] = {}
                speak_exact = train_speak_state_sft(
                    speak_model,
                    train_speak,
                    val_speak,
                    device=device,
                    epochs=args.speak_epochs,
                    batch_size=args.speak_batch_size,
                    backbone_lr=speak_bb_lr,
                    head_lr=speak_hd_lr,
                    weight_decay=max(0.02, args.weight_decay),
                    llrd=args.llrd,
                    balance_alpha=args.balance_alpha,
                    online_aug_prob=args.online_aug_prob,
                    permute_prob=args.permute_prob,
                    rdrop_alpha=args.rdrop_alpha,
                    stt_confusions=stt_confusions,
                    ema_decay=min(args.ema_decay, 0.99),
                    seed=args.seed,
                    save_path=speak_ckpt,
                    metrics_cb=metrics_cb,
                    progress_cb=tracker.update,
                    out_stats=speak_stats,
                    note=args.note,
                )
                per_model_stats['speak_state'] = speak_stats
                tracker.finish_phase('speak_state_sft')
                print(f'[save] wrote {speak_ckpt} (val_exact={speak_exact:.4f})', flush=True)

            # 4. Phase 1c: Train or preserve StepPlannerStudent (SFT).
            src_stepper_ckpt = src_dir / 'agentic_stepper.pt'
            if 'stepper' not in selected_models and src_stepper_ckpt.is_file():
                stepper, stepper_acc = _load_stepper(
                    src_stepper_ckpt, stepper_base, args.max_tokens, device, default_context_mode=context_mode
                )
                per_model_stats['stepper'] = _read_ckpt_training_info(src_stepper_ckpt, 'stepper')
                if src_stepper_ckpt.resolve() != stepper_ckpt.resolve():
                    shutil.copy2(src_stepper_ckpt, stepper_ckpt)
            else:
                stepper = StepPlannerStudent(base=stepper_base, max_tokens=args.max_tokens, context_mode=context_mode)
                stepper_bb_lr, stepper_hd_lr = args.stepper_lr, args.stepper_head_lr
                if init_stepper_path is not None:
                    init_ckpt = torch.load(init_stepper_path, map_location='cpu', weights_only=True)
                    stepper = StepPlannerStudent(
                        base=str(init_ckpt.get('base', stepper_base)),
                        max_tokens=int(init_ckpt.get('max_tokens', args.max_tokens)),
                        context_mode=normalize_context_mode(init_ckpt.get('context_mode', context_mode)),
                        arch_version=int(init_ckpt.get('arch_version', 1)),
                    )
                    stepper.load_state_dict(init_ckpt['state_dict'])
                    stepper_bb_lr, stepper_hd_lr = min(stepper_bb_lr, 4e-5), min(stepper_hd_lr, 1.5e-4)
                    print(f'[init] warm-started StepPlannerStudent from {init_stepper_path}', flush=True)
                stepper.to(device)
                tracker.start_phase('stepper_sft', f'StepPlanner SFT ({args.stepper_epochs} epochs)')
                stepper_stats: dict[str, Any] = {}
                stepper_acc = train_stepper_sft(
                    stepper,
                    train_s,
                    val_s,
                    device=device,
                    epochs=args.stepper_epochs,
                    batch_size=args.batch_size,
                    backbone_lr=stepper_bb_lr,
                    head_lr=stepper_hd_lr,
                    weight_decay=args.weight_decay,
                    llrd=args.llrd,
                    online_aug_prob=min(0.30, args.online_aug_prob),
                    consistency_alpha=args.stepper_consistency_alpha,
                    ema_decay=args.ema_decay,
                    sim_epoch_frac=args.sim_epoch_frac,
                    sim_anneal_end_frac=args.sim_anneal_end_frac,
                    stt_confusions=stt_confusions,
                    seed=args.seed,
                    save_path=stepper_ckpt,
                    metrics_cb=metrics_cb,
                    progress_cb=tracker.update,
                    out_stats=stepper_stats,
                    note=args.note,
                )
                per_model_stats['stepper'] = stepper_stats
                tracker.finish_phase('stepper_sft')

            eval_tag = 'post_sft'
            tracker.start_phase('post_sft', f'Closed-loop eval ({len(val_eps)} eps)')
            sft_eval = evaluate_closed_loop(
                stepper, set_model, speak_model, val_eps, tag=eval_tag, progress_cb=tracker.update
            )
            stepper_val_ppl = per_model_stats.get('stepper', {}).get('val_ppl')
            if stepper_val_ppl is None:
                stepper_val_ppl = _eval_stepper_accuracy(stepper, val_s, device)['ppl']
            sft_eval['val_ppl'] = float(stepper_val_ppl)
            tracker.finish_phase('post_sft')
            if metrics_cb is not None:
                metrics_cb({f'post_sft/{k}': v for k, v in sft_eval.items()})

            # Stop after SFT when running decoupled Stage 4 (`--phase sft`).
            if args.phase == 'sft':
                if 'stepper' in selected_models:
                    torch.save(
                        {
                            'arch': 'agentic_stepper',
                            'arch_version': getattr(stepper, 'arch_version', 1),
                            'base': stepper.base,
                            'max_tokens': stepper.max_tokens,
                            'context_mode': stepper.context_mode,
                            'val_acc': stepper_acc,
                            'val_loss': per_model_stats.get('stepper', {}).get('val_loss'),
                            'val_ppl': per_model_stats.get('stepper', {}).get('val_ppl'),
                            'closed_loop': sft_eval,
                            'training_info': per_model_stats.get('stepper', {}),
                            'state_dict': {k: v.detach().cpu() for k, v in stepper.state_dict().items()},
                        },
                        stepper_ckpt,
                    )
                    print(f'[save] wrote {stepper_ckpt}', flush=True)
                sft_summary = {
                    'phase': args.phase,
                    'selected_models': sorted(selected_models),
                    'note': str(args.note or ''),
                    'context_mode': context_mode,
                    'stepper_base': stepper.base,
                    'set_base': set_model.base,
                    'speak_base': speak_model.base,
                    'max_tokens': stepper.max_tokens,
                    'set_state_val_exact': set_exact,
                    'speak_state_val_exact': speak_exact,
                    'stepper_sft_val_acc': stepper_acc,
                    'per_model': per_model_stats,
                    'closed_loop_eval': sft_eval,
                    'sample_counts': sample_counts,
                    'phase_durations_sec': tracker.phase_durations_sec,
                }
                summary_path.write_text(json.dumps(sft_summary, indent=2), encoding='utf-8')
                print(f'[done] summary -> {summary_path}', flush=True)
                tracker.finish('done')
                if metrics_logger is not None:
                    metrics_logger.finish('done', summary=sft_summary)
                return

            final_eval = sft_eval

        # 5. Phase 2: Closed-loop Online DAgger in SimulatedHATools (with strict monotonic rollback).
        dagger_harvested = 0
        dagger_set_harvested = 0
        dagger_replay_used = 0
        dagger_rolled_back = False
        stepper_dagger_kept = False
        if args.dagger_episodes > 0:
            # Bias DAgger sim rollouts toward harder multi-step/conditional/status cases while blocking val/test keys.
            sim_dagger_cands = _sample_clean_sim_episodes(
                args.dagger_episodes * 2,
                seed=args.seed + 20_000,
                blocked_fuzzy_keys=heldout_fuzzy_keys,
            )
            sim_dagger_eps = _select_prioritized_episodes(
                sim_dagger_cands,
                args.dagger_episodes,
                rng=random.Random(args.seed + 20_001),
                hard_frac=0.80,
            )
            dagger_eps = [*real_train_eps, *sim_dagger_eps] if real_train_eps else sim_dagger_eps
            tracker.start_phase('dagger_rollouts', f'DAgger rollouts ({len(dagger_eps)} eps)')
            dagger_s, dagger_set = collect_dagger_bundle(
                stepper, set_model, speak_model, dagger_eps, progress_cb=tracker.update
            )
            tracker.finish_phase('dagger_rollouts')
            dagger_harvested = len(dagger_s)
            dagger_set_harvested = len(dagger_set)

            # Gate fine-tuning on minimum harvest thresholds to avoid noisy updates on a handful of diluted examples.
            run_stepper_dagger, run_set_dagger = _dagger_finetune_decisions(dagger_harvested, dagger_set_harvested)
            if not run_stepper_dagger:
                print(
                    f'[dagger] skipping stepper fine-tune: harvested {dagger_harvested} < '
                    f'min_harvest_stepper={DAGGER_MIN_HARVEST_STEPPER}',
                    flush=True,
                )
            if not run_set_dagger:
                print(
                    f'[dagger] skipping set_state fine-tune: harvested {dagger_set_harvested} < '
                    f'min_harvest_set={DAGGER_MIN_HARVEST_SET}',
                    flush=True,
                )

            if run_stepper_dagger or run_set_dagger:
                # Fine-tune and gate stepper and set_state independently so one never discards a gain in the other.
                tracker.start_phase('stepper_dagger', f'DAgger fine-tune ({args.dagger_epochs} epochs)')
                if run_stepper_dagger:
                    pre_stepper_eval = dict(final_eval)
                    pre_stepper_state = {k: v.detach().cpu().clone() for k, v in stepper.state_dict().items()}
                    pre_stepper_acc = stepper_acc
                    pre_stepper_info = dict(per_model_stats.get('stepper') or {})
                    replay_n = min(len(train_s), max(len(dagger_s) * 8, 1600))
                    replay_s = random.Random(args.seed).sample(train_s, replay_n)
                    dagger_replay_used = len(replay_s)
                    # Oversample harvested corrective examples 3x against broad replay to fix errors without forgetting.
                    cand_stepper_stats: dict[str, Any] = {}
                    cand_stepper_acc = train_stepper_sft(
                        stepper,
                        [*replay_s, *(dagger_s * 3)],
                        val_s,
                        device=device,
                        epochs=args.dagger_epochs,
                        batch_size=args.batch_size,
                        backbone_lr=5e-6,
                        head_lr=2e-5,
                        weight_decay=args.weight_decay,
                        llrd=args.llrd,
                        balance_alpha=1.0,
                        online_aug_prob=0.20,
                        consistency_alpha=0.0,
                        sim_anneal_end_frac=1.0,
                        ema_decay=0.0,
                        stable_ratio=0.0,
                        init_best_acc=pre_stepper_acc,
                        seed=args.seed + 1,
                        label='stepper_dagger',
                        save_path=stepper_ckpt,
                        metrics_cb=metrics_cb,
                        progress_cb=tracker.update,
                        out_stats=cand_stepper_stats,
                        note=args.note or pre_stepper_info.get('note', ''),
                        method='sft+dagger',
                    )
                    cand_step_eval = evaluate_closed_loop(stepper, set_model, speak_model, val_eps, tag='post_dagger_stepper')
                    if (cand_step_eval['success_rate'], cand_step_eval['avg_reward']) >= (
                        pre_stepper_eval['success_rate'],
                        pre_stepper_eval['avg_reward'],
                    ):
                        final_eval = cand_step_eval
                        stepper_acc = cand_stepper_acc
                        stepper_dagger_kept = True
                        merged_samples = dict(pre_stepper_info.get('samples') or {})
                        merged_samples.setdefault('train', len(train_s))
                        merged_samples['val'] = len(val_s)
                        merged_samples['dagger_harvested'] = int(dagger_harvested)
                        merged_samples['dagger_replay'] = int(dagger_replay_used)
                        cand_stepper_stats['samples'] = merged_samples
                        per_model_stats['stepper'] = cand_stepper_stats
                    else:
                        dagger_rolled_back = True
                        print(
                            f'[dagger] rolling back stepper '
                            f'(success {cand_step_eval["success_rate"]:.3f} < {pre_stepper_eval["success_rate"]:.3f}, '
                            f'reward {cand_step_eval["avg_reward"]:.3f} vs {pre_stepper_eval["avg_reward"]:.3f})',
                            flush=True,
                        )
                        stepper.load_state_dict(pre_stepper_state)
                        stepper.to(device)
                        stepper_acc = pre_stepper_acc
                        per_model_stats['stepper'] = pre_stepper_info

                if run_set_dagger:
                    pre_set_eval = dict(final_eval)
                    pre_set_state = {k: v.detach().cpu().clone() for k, v in set_model.state_dict().items()}
                    pre_set_exact = set_exact
                    pre_set_info = dict(per_model_stats.get('set_state') or {})
                    # Keep harvested fixes ~10-20% of fine-tune data and anneal smoothly at low post-SFT LR.
                    replay_set_n = min(len(train_set), max(len(dagger_set) * 15, 400))
                    replay_set = random.Random(args.seed + 7).sample(train_set, replay_set_n)
                    cand_set_stats: dict[str, Any] = {}
                    cand_set_exact = train_set_state_sft(
                        set_model,
                        [*replay_set, *(dagger_set * 4)],
                        val_set,
                        device=device,
                        epochs=args.dagger_epochs,
                        batch_size=args.batch_size,
                        backbone_lr=5e-6,
                        head_lr=2e-5,
                        weight_decay=args.weight_decay,
                        llrd=args.llrd,
                        balance_alpha=0.8,
                        online_aug_prob=0.25,
                        oov_span_prob=0.0,
                        permute_prob=0.50,
                        rdrop_alpha=0.0,
                        sim_anneal_end_frac=1.0,
                        ema_decay=0.0,
                        stable_ratio=0.0,
                        seed=args.seed + 2,
                        label='set_state_dagger',
                        save_path=set_ckpt,
                        metrics_cb=metrics_cb,
                        out_stats=cand_set_stats,
                        note=args.note or pre_set_info.get('note', ''),
                        method='sft+dagger',
                    )
                    cand_set_eval = evaluate_closed_loop(stepper, set_model, speak_model, val_eps, tag='post_dagger_set')
                    if (cand_set_eval['success_rate'], cand_set_eval['avg_reward'], cand_set_exact) >= (
                        pre_set_eval['success_rate'],
                        pre_set_eval['avg_reward'],
                        pre_set_exact,
                    ):
                        final_eval = cand_set_eval
                        set_exact = cand_set_exact
                        merged_samples = dict(pre_set_info.get('samples') or {})
                        merged_samples.setdefault('train', len(train_set))
                        merged_samples['val'] = len(val_set)
                        merged_samples['dagger_harvested'] = int(dagger_set_harvested)
                        cand_set_stats['samples'] = merged_samples
                        per_model_stats['set_state'] = cand_set_stats
                        torch.save(
                            {
                                'arch': 'agentic_set_state',
                                'arch_version': getattr(set_model, 'arch_version', 1),
                                'base': set_model.base,
                                'max_tokens': set_model.max_tokens,
                                'compact_choice_labels': set_model.compact_choice_labels,
                                'context_mode': set_model.context_mode,
                                'val_exact': set_exact,
                                'val_loss': cand_set_stats.get('val_loss'),
                                'val_ppl': cand_set_stats.get('val_ppl'),
                                'training_info': cand_set_stats,
                                'state_dict': {k: v.detach().cpu() for k, v in set_model.state_dict().items()},
                            },
                            set_ckpt,
                        )
                        print(
                            f'[dagger] kept set_state_dagger '
                            f'(success={cand_set_eval["success_rate"]:.3f}, set_val_exact={cand_set_exact:.4f})',
                            flush=True,
                        )
                    else:
                        dagger_rolled_back = True
                        print(
                            f'[dagger] rolling back set_state '
                            f'(success {cand_set_eval["success_rate"]:.3f} < {pre_set_eval["success_rate"]:.3f}, '
                            f'reward {cand_set_eval["avg_reward"]:.3f} vs {pre_set_eval["avg_reward"]:.3f}, '
                            f'set_exact {cand_set_exact:.4f} vs {pre_set_exact:.4f})',
                            flush=True,
                        )
                        set_model.load_state_dict(pre_set_state)
                        set_model.to(device)
                        set_exact = pre_set_exact
                        per_model_stats['set_state'] = pre_set_info
                        torch.save(
                            {
                                'arch': 'agentic_set_state',
                                'arch_version': getattr(set_model, 'arch_version', 1),
                                'base': set_model.base,
                                'max_tokens': set_model.max_tokens,
                                'compact_choice_labels': set_model.compact_choice_labels,
                                'context_mode': set_model.context_mode,
                                'val_exact': set_exact,
                                'val_loss': pre_set_info.get('val_loss'),
                                'val_ppl': pre_set_info.get('val_ppl'),
                                'training_info': pre_set_info,
                                'state_dict': pre_set_state,
                            },
                            set_ckpt,
                        )
                tracker.finish_phase('stepper_dagger')

                tracker.start_phase('post_dagger', f'Post-DAgger summary ({len(val_eps)} eps)')
                final_eval['val_ppl'] = _eval_stepper_accuracy(stepper, val_s, device)['ppl']
                tracker.finish_phase('post_dagger')
                if metrics_cb is not None:
                    metrics_cb({f'post_dagger/{k}': v for k, v in final_eval.items()})

        # 6. Phase 3: Batched discrete-action RL fine-tuning in AgenticEnv (mixed real + simulated episodes).
        rl_summary: dict[str, Any] | None = None
        rl_real_in_pool = 0
        rl_sim_in_pool = 0
        if rl_active:
            rl_eps, rl_real_in_pool, rl_sim_in_pool = _build_rl_episode_pool(
                real_train_eps,
                rl_episodes,
                real_pct=args.rl_real_pct,
                seed=args.seed,
                blocked_fuzzy_keys=heldout_fuzzy_keys,
            )
            print(
                f'[rl] pool={len(rl_eps)} (real={rl_real_in_pool}, sim={rl_sim_in_pool}, '
                f'target_real_pct={args.rl_real_pct:g}%, target_updates={rl_target_updates})',
                flush=True,
            )
            rl_cfg = RLConfig(
                algo=args.rl_algo,
                group_size=args.rl_group_size,
                groups_per_update=args.rl_groups_per_update,
                max_episodes=len(rl_eps),
                target_updates=rl_target_updates,
                batch_size=max(args.batch_size, 24),
                kl_coef=args.rl_kl_coef,
                temperature=args.rl_temp,
                context_mode=context_mode,
                seed=args.seed,
            )
            rl_desc = (
                f'RL ({args.rl_algo.upper()}, {rl_target_updates} upd)'
                if rl_target_updates is not None
                else f'RL ({args.rl_algo.upper()}, {rl_episodes} eps)'
            )
            tracker.start_phase('rl', rl_desc)
            rl_summary = train_stepper_rl(
                stepper,
                rl_eps,
                val_eps,
                device=device,
                cfg=rl_cfg,
                set_state_model=set_model,
                speak_state_model=speak_model,
                pre_eval=final_eval,
                metrics_cb=metrics_cb,
                progress_cb=tracker.update,
                val_ppl_fn=lambda st: _eval_stepper_accuracy(st, val_s, device)['ppl'],
            )
            tracker.finish_phase('rl')
            final_eval = rl_summary['best_eval']
            if metrics_cb is not None:
                metrics_cb({f'post_rl/{k}': v for k, v in final_eval.items()})

        stepper_val_final = _eval_stepper_accuracy(stepper, val_s, device)
        stepper_acc = stepper_val_final['acc']

        sample_counts.update({
            'dagger_rollouts': int(args.dagger_episodes),
            'dagger_harvested': int(dagger_harvested),
            'dagger_set_harvested': int(dagger_set_harvested),
            'dagger_replay': int(dagger_replay_used),
            'dagger_rolled_back': bool(dagger_rolled_back),
            'rl_target_updates': rl_target_updates,
            'rl_real_pct': float(args.rl_real_pct) if rl_active else 0.0,
            'rl_real_episodes_in_pool': int(rl_real_in_pool),
            'rl_sim_episodes_in_pool': int(rl_sim_in_pool),
            'rl_episodes_budget': int(rl_episodes if rl_active else 0),
            'rl_episodes_scanned': int((rl_summary or {}).get('episodes_scanned', 0)),
            'rl_updates': int((rl_summary or {}).get('updates', 0)),
        })

        # Update final stepper training_info with post-DAgger/RL accuracy, val loss, and sample counts.
        final_stepper_info = dict(per_model_stats.get('stepper') or {})
        final_stepper_samples = dict(final_stepper_info.get('samples') or {})
        final_stepper_samples.setdefault('train', len(train_s))
        final_stepper_samples['val'] = len(val_s)
        if dagger_harvested:
            final_stepper_samples['dagger_harvested'] = int(dagger_harvested)
        if rl_summary is not None:
            final_stepper_samples['rl_episodes'] = int(rl_summary.get('episodes_scanned', 0))
        method_parts = ['sft']
        if stepper_dagger_kept:
            method_parts.append('dagger')
        if rl_summary is not None and int(rl_summary.get('updates', 0)) > 0:
            method_parts.append(str(args.rl_algo))
        final_stepper_info.update({
            'stage': '05_post_train' if args.phase == 'post_train' else 'stepper_final',
            'method': '+'.join(method_parts),
            'accuracy': round(float(stepper_acc), 5),
            'val_loss': round(float(stepper_val_final['loss']), 5),
            'val_ppl': round(float(stepper_val_final['ppl']), 4),
            'primary_metric': 'val_acc',
            'breakdown': {k: round(float(v), 5) for k, v in stepper_val_final.items() if k != 'loss'},
            'samples': final_stepper_samples,
            'rl_algo': args.rl_algo if rl_summary is not None else 'none',
            'rl_updates': int((rl_summary or {}).get('updates', 0)),
            'note': str(args.note or final_stepper_info.get('note') or ''),
        })
        per_model_stats['stepper'] = final_stepper_info

        torch.save(
            {
                'arch': 'agentic_stepper',
                'arch_version': getattr(stepper, 'arch_version', 1),
                'base': stepper.base,
                'max_tokens': stepper.max_tokens,
                'context_mode': stepper.context_mode,
                'rl_algo': args.rl_algo if rl_summary is not None else 'none',
                'val_acc': stepper_acc,
                'val_loss': stepper_val_final['loss'],
                'val_ppl': stepper_val_final['ppl'],
                'closed_loop': final_eval,
                'training_info': final_stepper_info,
                'state_dict': {k: v.detach().cpu() for k, v in stepper.state_dict().items()},
            },
            stepper_ckpt,
        )
        print(f'[save] wrote {stepper_ckpt}', flush=True)

        summary_payload: dict[str, Any] = {
            'phase': args.phase,
            'note': str(args.note or ''),
            'context_mode': context_mode,
            'stepper_base': stepper.base,
            'set_base': set_model.base,
            'speak_base': speak_model.base,
            'max_tokens': stepper.max_tokens,
            'set_state_val_exact': set_exact,
            'speak_state_val_exact': speak_exact,
            'stepper_sft_val_acc': stepper_acc,
            'per_model': per_model_stats,
            'rl_algo': args.rl_algo if rl_summary is not None else 'none',
            'rl_summary': rl_summary,
            'closed_loop_eval': final_eval,
            'sample_counts': sample_counts,
            'phase_durations_sec': tracker.phase_durations_sec,
        }
        if pre_eval is not None:
            summary_payload['pre_closed_loop_eval'] = pre_eval
        summary_path.write_text(json.dumps(summary_payload, indent=2), encoding='utf-8')
        print(f'[done] summary -> {summary_path}', flush=True)
        tracker.finish('done')
        if metrics_logger is not None:
            metrics_logger.finish('done', summary=summary_payload)
    except BaseException:
        if tracker is not None:
            tracker.finish('failed')
        if metrics_logger is not None:
            metrics_logger.finish('failed')
        raise


if __name__ == '__main__':
    main()
