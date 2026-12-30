"""Batched discrete-action RL algorithms for `StepPlannerStudent` (GRPO, RLOO, DAPO, CISPO, AWR)."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Callable, Sequence
import contextlib
import copy
from dataclasses import dataclass
import io
import math
import random
import re
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from nano_voice_agent.runtime.agentic.types import EntityCandidate, StepPrediction, normalize_context_mode
from nano_voice_agent.sim.env import AgenticEnv, EpisodeEval
from nano_voice_agent.training.agentic.students import (
    StepPlannerStudent,
    collate_stepper_batch,
    stepper_masked_flat_logits,
)

RL_ALGOS: tuple[str, ...] = ('grpo', 'rloo', 'dapo', 'cispo', 'awr')
_ENTITY_OPS: tuple[str, str, str] = ('get_state', 'set_state', 'speak_state')


@dataclass(frozen=True)
class RLConfig:
    """Hyperparameters for closed-loop RL fine-tuning of `StepPlannerStudent`."""

    algo: str = 'cispo'
    group_size: int = 8
    groups_per_update: int = 16
    max_episodes: int = 512
    target_updates: int | None = None
    ppo_epochs: int = 1
    batch_size: int = 24
    macro_steps_per_update: int = 2
    backbone_lr: float = 2.5e-6
    head_lr: float = 1e-5
    llrd: float = 0.92
    weight_decay: float = 0.01
    kl_coef: float = 0.25
    kl_anchor_weight: float = 0.25
    entropy_coef: float = 0.025
    temperature: float = 1.2
    clip_low: float = 0.2
    clip_high: float = 0.28
    gigpo_weight: float = 0.5
    awr_beta: float = 0.25
    awr_max_weight: float = 20.0
    dynamic_sampling: bool = True
    max_steps: int = 6
    eval_every_updates: int = 4
    context_mode: str = 'standard'
    seed: int = 42

    def __post_init__(self) -> None:
        if self.algo not in RL_ALGOS:
            raise ValueError(f'Unknown rl algo {self.algo!r}; expected one of {RL_ALGOS}')
        if self.group_size < 2:
            raise ValueError(f'group_size must be >= 2, got {self.group_size}')
        if self.temperature <= 0.0:
            raise ValueError(f'temperature must be > 0, got {self.temperature}')
        if self.target_updates is not None and self.target_updates < 0:
            raise ValueError(f'target_updates must be >= 0, got {self.target_updates}')


@dataclass(frozen=True)
class RecordedStep:
    """One discrete decision recorded during a stochastic rollout."""

    context: str
    candidates: tuple[EntityCandidate, ...]
    action_idx: int
    force_terminal: bool
    beh_log_prob: float


@dataclass(frozen=True)
class RLStepSample:
    """One training transition with pre-computed advantage, anchor flag, and OMA trajectory weight."""

    context: str
    candidates: tuple[EntityCandidate, ...]
    action_idx: int
    force_terminal: bool
    beh_log_prob: float
    advantage: float
    step_weight: float
    traj_return: float
    is_anchor: bool = False


def _valid_action_flags(
    candidates: Sequence[EntityCandidate],
    *,
    force_terminal: bool = False,
) -> list[bool]:
    """Build CPU boolean flags `[2 + 3*N]` for valid unmasked actions without GPU syncs."""
    flags: list[bool] = [True, True]
    if force_terminal:
        flags.extend([False] * (3 * len(candidates)))
    else:
        for cand in candidates:
            flags.append(bool(cand.can_get))
            flags.append(bool(cand.can_set))
            flags.append(bool(cand.can_speak))
    return flags


def action_index_to_op(action_idx: int, candidates: Sequence[EntityCandidate]) -> tuple[str, str | None]:
    """Decode a flat stepper action index back into `(op, entity_id)`."""
    if action_idx == 0:
        return 'stop', None
    if action_idx == 1:
        return 'answer', None
    ent_i = (action_idx - 2) // 3
    ch = (action_idx - 2) % 3
    return _ENTITY_OPS[ch], candidates[ent_i].entity_id


def exact_discrete_reverse_kl_and_entropy(
    flat_logits: torch.Tensor,
    ref_flat_logits: torch.Tensor,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact masked `log_probs`, reverse KL `D_KL(pi || pi_ref)`, and Shannon entropy.

    Slices strictly to valid unmasked actions so `-1e9` masked entries never contaminate
    probabilities, KL divergence, entropy, or backward gradients.
    """
    valid_logits = flat_logits.float()[valid_mask]
    valid_ref_logits = ref_flat_logits.float()[valid_mask]

    log_p = F.log_softmax(valid_logits, dim=0)
    ref_log_p = F.log_softmax(valid_ref_logits, dim=0)
    p = log_p.exp()

    reverse_kl = (p * (log_p - ref_log_p)).sum()
    entropy = -(p * log_p).sum()
    return log_p, reverse_kl, entropy


def compute_group_samples(
    trajectories: Sequence[Sequence[RecordedStep]],
    rewards: Sequence[float],
    *,
    algo: str,
    gigpo_weight: float = 0.5,
) -> list[RLStepSample]:
    """Convert one episode's group of trajectories into `RLStepSample`s with OMA and GiGPO advantages.

    Returns an empty list when the group has zero reward spread (unanimous outcomes).
    """
    g = len(trajectories)
    if g < 2 or len(rewards) != g:
        return []

    r_arr = np.asarray(rewards, dtype=np.float64)
    if float(r_arr.max() - r_arr.min()) < 1e-6:
        return []

    # 1. Compute trajectory-level (macro) advantages once per unique trajectory (Outcome Alignment).
    mean_r = float(r_arr.mean())
    if algo == 'grpo':
        std_r = float(r_arr.std())
        macro_advs = ((r_arr - mean_r) / (std_r + 1e-6)).tolist()
    elif algo == 'dapo':
        # Dr. GRPO: unbiased mean-centered advantage without local std-division distortion.
        macro_advs = (r_arr - mean_r).tolist()
    else:
        # RLOO (also base for CISPO and AWR): exact unbiased Leave-One-Out baseline.
        scale = float(g) / float(g - 1)
        macro_advs = (scale * (r_arr - mean_r)).tolist()

    # 2. Retroactively group deep shared anchor states (GiGPO) for step-level micro credit assignment.
    use_gigpo = algo in ('dapo', 'cispo', 'awr') and gigpo_weight > 0.0
    micro_adv_map: dict[tuple[int, int], float] = {}
    if use_gigpo:
        anchor_groups: dict[tuple[str, bool], list[tuple[int, int, float]]] = defaultdict(list)
        for traj_idx, traj in enumerate(trajectories):
            for step_idx, st in enumerate(traj):
                # Skip root step 0 when all G trajectories share it (already captured by macro advantage).
                if step_idx > 0:
                    anchor_groups[(st.context, st.force_terminal)].append((traj_idx, step_idx, float(rewards[traj_idx])))

        for occs in anchor_groups.values():
            m = len(occs)
            if m < 2:
                continue
            occ_r = np.asarray([o[2] for o in occs], dtype=np.float64)
            if float(occ_r.max() - occ_r.min()) < 1e-6:
                continue
            occ_mean = float(occ_r.mean())
            occ_scale = float(m) / float(m - 1)
            for (traj_idx, step_idx, r_val) in occs:
                micro_adv_map[(traj_idx, step_idx)] = occ_scale * (r_val - occ_mean)

    # 3. Materialize step samples with Outcome-Mass Alignment (`1 / len(traj)` equalizes trajectory mass).
    samples: list[RLStepSample] = []
    for traj_idx, (traj, m_adv, ret) in enumerate(zip(trajectories, macro_advs, rewards)):
        if not traj:
            continue
        step_w = 1.0 / float(len(traj))
        for step_idx, st in enumerate(traj):
            adv = float(m_adv) + gigpo_weight * micro_adv_map.get((traj_idx, step_idx), 0.0)
            samples.append(
                RLStepSample(
                    context=st.context,
                    candidates=st.candidates,
                    action_idx=st.action_idx,
                    force_terminal=st.force_terminal,
                    beh_log_prob=st.beh_log_prob,
                    advantage=adv,
                    step_weight=step_w,
                    traj_return=float(ret),
                )
            )
    return samples


def _rescale_batch_advantages(samples: list[RLStepSample], algo: str) -> list[RLStepSample]:
    """Apply REINFORCE++-style global batch scaling with a variance floor so small deltas never explode."""
    active_advs = [s.advantage for s in samples if not s.is_anchor]
    if algo not in ('dapo', 'cispo') or len(active_advs) < 2:
        return samples
    advs = np.asarray(active_advs, dtype=np.float64)
    # Floor global std at 0.25 so batches with only tiny (-0.02) efficiency deltas keep small gradients.
    denom = max(float(advs.std()), 0.25)
    return [
        RLStepSample(
            context=s.context,
            candidates=s.candidates,
            action_idx=s.action_idx,
            force_terminal=s.force_terminal,
            beh_log_prob=s.beh_log_prob,
            advantage=0.0 if s.is_anchor else s.advantage / denom,
            step_weight=s.step_weight,
            traj_return=s.traj_return,
            is_anchor=s.is_anchor,
        )
        for s in samples
    ]


def compute_batch_rl_loss(
    global_logits: torch.Tensor,
    ent_logits: torch.Tensor,
    ref_global_logits: torch.Tensor,
    ref_ent_logits: torch.Tensor,
    samples: Sequence[RLStepSample],
    cfg: RLConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact batched discrete-action RL objective for `grpo`, `rloo`, `dapo`, `cispo`, or `awr`."""
    device = global_logits.device
    pg_losses: list[torch.Tensor] = []
    pg_weights_cpu: list[float] = []
    kl_vals: list[torch.Tensor] = []
    ent_vals: list[torch.Tensor] = []
    kl_weights_cpu: list[float] = []
    awr_weights_cpu: list[float] = []
    awr_log_probs: list[torch.Tensor] = []
    ratio_vals: list[torch.Tensor] = []
    approx_kl_vals: list[torch.Tensor] = []

    clip_lo = 1.0 - cfg.clip_low
    clip_hi = 1.0 + (cfg.clip_high if cfg.algo in ('dapo', 'cispo') else cfg.clip_low)

    # Build all per-sample valid masks on CPU once so the batch loop avoids repeated GPU mask allocations.
    all_flags = [_valid_action_flags(s.candidates, force_terminal=s.force_terminal) for s in samples]
    for i, (sample, flags) in enumerate(zip(samples, all_flags)):
        valid_idx = sum(1 for ok in flags[: sample.action_idx] if ok)
        valid_mask = torch.tensor(flags, dtype=torch.bool, device=device)

        n_c = len(sample.candidates)
        flat = torch.cat([global_logits[i].float(), ent_logits[i, :n_c, :3].float().reshape(-1)], dim=0) if n_c > 0 else global_logits[i].float()
        ref_flat = torch.cat([ref_global_logits[i].float(), ref_ent_logits[i, :n_c, :3].float().reshape(-1)], dim=0) if n_c > 0 else ref_global_logits[i].float()

        # Exact closed-form reverse KL and Shannon entropy over valid actions.
        log_p, rev_kl, ent = exact_discrete_reverse_kl_and_entropy(flat, ref_flat, valid_mask)
        kl_weights_cpu.append(float(sample.step_weight))
        kl_vals.append(rev_kl)
        ent_vals.append(ent)

        if sample.is_anchor:
            continue

        new_log_prob = log_p[valid_idx]
        beh_lp = float(sample.beh_log_prob)
        log_ratio = (new_log_prob - beh_lp).clamp(-10.0, 10.0)
        ratio = torch.exp(log_ratio)
        adv = float(sample.advantage)

        ratio_vals.append(ratio.detach())
        approx_kl_vals.append((beh_lp - new_log_prob).detach())

        if cfg.algo == 'awr':
            # Filtered Advantage-Weighted Regression: only reinforce positive-advantage successful
            # transitions so all-failed groups ([0, 0, 0, -0.5]) never clone timid `stop` behavior.
            if adv > 0.0 and sample.traj_return > 0.5:
                raw_w = math.exp(max(-20.0, min(20.0, adv / max(1e-4, cfg.awr_beta))))
                awr_weights_cpu.append(min(raw_w, cfg.awr_max_weight) * sample.step_weight)
                awr_log_probs.append(new_log_prob)
        elif cfg.algo == 'cispo':
            # CISPO (MiniMax-M1): upper-clamped stop-gradient IS weight prevents both
            # positive-action gradient starvation and negative-action KL blowup when r -> 0.
            is_coeff = ratio.detach().clamp(0.0, clip_hi)
            pg_losses.append(-is_coeff * adv * new_log_prob)
            pg_weights_cpu.append(float(sample.step_weight))
        else:
            # GRPO / RLOO / DAPO: pessimistic clipped surrogate objective (symmetric or Clip-Higher).
            surr1 = ratio * adv
            surr2 = ratio.clamp(clip_lo, clip_hi) * adv
            pg_losses.append(-torch.minimum(surr1, surr2))
            pg_weights_cpu.append(float(sample.step_weight))

    kl_w = torch.tensor(kl_weights_cpu, dtype=torch.float32, device=device)
    kl_w_sum = kl_w.sum().clamp_min(1e-6)
    kl_mean = (torch.stack(kl_vals) * kl_w).sum() / kl_w_sum
    ent_mean = (torch.stack(ent_vals) * kl_w).sum() / kl_w_sum

    if cfg.algo == 'awr':
        if awr_log_probs:
            aw_tensor = torch.tensor(awr_weights_cpu, dtype=torch.float32, device=device)
            pg_mean = -(aw_tensor * torch.stack(awr_log_probs)).sum() / aw_tensor.sum().clamp_min(1e-6)
        else:
            pg_mean = kl_mean * 0.0
    elif pg_losses:
        pg_w = torch.tensor(pg_weights_cpu, dtype=torch.float32, device=device)
        pg_mean = (torch.stack(pg_losses) * pg_w).sum() / pg_w.sum().clamp_min(1e-6)
    else:
        pg_mean = kl_mean * 0.0

    total_loss = pg_mean + cfg.kl_coef * kl_mean - cfg.entropy_coef * ent_mean

    # Single batched host transfer for diagnostics.
    if ratio_vals:
        ratios_cpu = torch.stack(ratio_vals).cpu()
        if cfg.algo == 'cispo':
            clip_frac = float((ratios_cpu > clip_hi).float().mean().item())
        elif cfg.algo == 'awr':
            clip_frac = 0.0
        else:
            clip_frac = float(((ratios_cpu < clip_lo) | (ratios_cpu > clip_hi)).float().mean().item())
        approx_kl = float(torch.stack(approx_kl_vals).mean().item())
    else:
        clip_frac = 0.0
        approx_kl = 0.0

    ent_val = float(ent_mean.detach().item())
    metrics = {
        'loss': float(total_loss.detach().item()),
        'pg_loss': float(pg_mean.detach().item()),
        'kl': float(kl_mean.detach().item()),
        'entropy': ent_val,
        'perplexity': math.exp(max(0.0, min(20.0, ent_val))),
        'clip_frac': clip_frac,
        'approx_kl': approx_kl,
    }
    return total_loss, metrics


class _SamplingStepper:
    """Stochastic `StepPlannerProtocol` adapter that samples actions and logs exact behavior log-probs."""

    name = 'rl-sampler'

    def __init__(
        self,
        stepper: StepPlannerStudent,
        device: torch.device,
        temperature: float,
        generator: torch.Generator | None = None,
    ) -> None:
        self._stepper = stepper
        self.model = stepper.model
        self.context_mode = getattr(stepper, 'context_mode', 'standard')
        self._device = device
        self._temperature = float(temperature)
        self._generator = generator
        self.recorded: list[RecordedStep] = []
        # Cache valid distribution per identical `(context, cand_flags, force_terminal)` across group_size rollouts.
        self._dist_cache: dict[tuple[str, tuple[tuple[str, bool, bool, bool], ...], bool], tuple[list[int], torch.Tensor, torch.Tensor]] = {}

    def clear_cache(self) -> None:
        """Clear cached rollout distributions (call once per episode group or policy update)."""
        self._dist_cache.clear()

    def reset(self) -> list[RecordedStep]:
        prev = self.recorded
        self.recorded = []
        return prev

    def predict(
        self,
        context: str,
        candidates: Sequence[EntityCandidate],
        *,
        force_terminal: bool = False,
    ) -> StepPrediction:
        self._stepper.eval()
        cache_key = (
            context,
            tuple((c.entity_id, bool(c.can_get), bool(c.can_set), bool(c.can_speak)) for c in candidates),
            bool(force_terminal),
        )
        cached = self._dist_cache.get(cache_key)
        with torch.inference_mode():
            if cached is not None:
                valid_indices, beh_log_probs, probs = cached
            else:
                feed_np = self._stepper.pack(context, candidates)
                feed = {k: torch.from_numpy(v).to(self._device) for k, v in feed_np.items()}
                autocast_ctx = (
                    torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16)
                    if self._device.type == 'cuda'
                    else contextlib.nullcontext()
                )
                with autocast_ctx:
                    g_l, e_l = self._stepper(**feed)

                flat = stepper_masked_flat_logits(g_l[0], e_l[0], candidates, force_terminal=force_terminal).detach().cpu()
                flags = _valid_action_flags(candidates, force_terminal=force_terminal)
                valid_indices = [idx for idx, ok in enumerate(flags) if ok]
                valid_logits = flat[torch.tensor(valid_indices, dtype=torch.long)]

                # Sample from temperature-scaled valid distribution on CPU and log exact behavior log-prob.
                beh_log_probs = F.log_softmax(valid_logits / self._temperature, dim=0)
                probs = beh_log_probs.exp()
                self._dist_cache[cache_key] = (valid_indices, beh_log_probs, probs)
            if self._generator is not None:
                valid_choice = int(torch.multinomial(probs, num_samples=1, generator=self._generator).item())
            else:
                valid_choice = int(torch.multinomial(probs, num_samples=1).item())
            action_idx = valid_indices[valid_choice]
            beh_lp = float(beh_log_probs[valid_choice].item())
            conf = float(probs[valid_choice].item())

            self.recorded.append(
                RecordedStep(
                    context=context,
                    candidates=tuple(candidates),
                    action_idx=action_idx,
                    force_terminal=force_terminal,
                    beh_log_prob=beh_lp,
                )
            )
            op, eid = action_index_to_op(action_idx, candidates)
            return StepPrediction(op=op, entity_id=eid, confidence=conf)


_RL_LAYER_IDX_RE = re.compile(r'^encoder\.layers\.(\d+)\.')


def _make_rl_optimizer(
    model: StepPlannerStudent,
    *,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
    llrd: float = 0.92,
) -> torch.optim.AdamW:
    """Build differential backbone/head AdamW with Layer-wise LR Decay (LLRD) and zero decay on biases/norms."""
    layer_indices = [
        int(m.group(1))
        for name, _ in model.named_parameters()
        if (m := _RL_LAYER_IDX_RE.match(name)) is not None
    ]
    num_layers = (max(layer_indices) + 1) if layer_indices else 0
    apply_llrd = num_layers > 0 and 0.0 < float(llrd) < 1.0

    grouped: dict[tuple[float, float], list[torch.nn.Parameter]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        low = name.lower()
        no_decay = name.endswith('.bias') or 'norm' in low or 'embeddings' in low
        wd = 0.0 if no_decay else float(weight_decay)
        if name.startswith('encoder.'):
            m = _RL_LAYER_IDX_RE.match(name)
            if apply_llrd and m is not None:
                depth = (num_layers - 1) - int(m.group(1))
                lr = float(backbone_lr) * (float(llrd) ** depth)
            elif apply_llrd and 'embeddings' in low:
                lr = float(backbone_lr) * (float(llrd) ** num_layers)
            else:
                lr = float(backbone_lr)
        else:
            lr = float(head_lr)
        grouped.setdefault((lr, wd), []).append(param)

    groups = [{'params': params, 'lr': lr, 'weight_decay': wd} for (lr, wd), params in grouped.items() if params]
    first_param = next((p for g in groups for p in g['params']), None)
    if first_param is not None and first_param.device.type == 'cuda':
        try:
            return torch.optim.AdamW(groups, fused=True)
        except (RuntimeError, TypeError, ValueError):
            pass
    return torch.optim.AdamW(groups)


def build_agentic_env(
    stepper: Any,
    *,
    set_state_model: Any,
    speak_state_model: Any,
    max_steps: int = 6,
    context_mode: str = 'standard',
) -> AgenticEnv:
    """Construct `AgenticEnv` bound to the specialist `ParamSelectorModel` and `ReadoutSelectorModel`."""
    return AgenticEnv(
        planner_model=stepper,
        param_model=set_state_model,
        readout_model=speak_state_model,
        max_steps=max_steps,
        context_mode=normalize_context_mode(context_mode),
    )


def _eval_closed_loop(
    stepper: StepPlannerStudent,
    val_episodes: Sequence[Any],
    *,
    env_factory: Callable[[Any], AgenticEnv],
    tag: str,
) -> dict[str, float]:
    """Run closed-loop validation episodes in a single async loop and print summary metrics."""
    stepper.eval()
    env = env_factory(stepper)

    async def _run() -> list[EpisodeEval]:
        out: list[EpisodeEval] = []
        with contextlib.redirect_stdout(io.StringIO()):
            for ep in val_episodes:
                ev = await env.run_episode(ep.scenario, ep.home.build_entities, area_names=ep.home.area_names)
                out.append(ev)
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


def train_stepper_rl(
    stepper: StepPlannerStudent,
    episodes: Sequence[Any],
    val_episodes: Sequence[Any],
    *,
    device: torch.device,
    cfg: RLConfig = RLConfig(),
    set_state_model: Any = None,
    speak_state_model: Any = None,
    env_factory: Callable[[Any], AgenticEnv] | None = None,
    eval_fn: Callable[[StepPlannerStudent, Sequence[Any], str], dict[str, float]] | None = None,
    val_ppl_fn: Callable[[StepPlannerStudent], float] | None = None,
    pre_eval: dict[str, float] | None = None,
    metrics_cb: Callable[[dict[str, Any]], None] | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Fine-tune `StepPlannerStudent` in `AgenticEnv` using the selected batched discrete-action RL algorithm.

    Returns a dictionary containing `best_eval`, `pre_eval`, `post_eval`, `rolled_back`,
    `updates`, `episodes_scanned`, `informative_groups`, `wall_seconds`, and `last_metrics`.
    """
    t_start = time.perf_counter()
    rng = random.Random(cfg.seed)
    gen = torch.Generator(device='cpu')
    gen.manual_seed(cfg.seed)

    # Freeze reference snapshot for exact closed-form reverse KL regularization.
    ref_stepper = copy.deepcopy(stepper).to(device).eval()
    for p in ref_stepper.parameters():
        p.requires_grad_(False)

    for m in (set_state_model, speak_state_model):
        if m is not None and hasattr(m, 'eval'):
            m.eval()

    if env_factory is None:
        if set_state_model is None or speak_state_model is None:
            raise ValueError('train_stepper_rl requires set_state_model and speak_state_model (or custom env_factory)')

        def env_factory(active_stepper: Any) -> AgenticEnv:
            return build_agentic_env(
                active_stepper,
                set_state_model=set_state_model,
                speak_state_model=speak_state_model,
                max_steps=cfg.max_steps,
                context_mode=cfg.context_mode,
            )

    def _run_eval(tag: str) -> dict[str, float]:
        if eval_fn is not None:
            res = dict(eval_fn(stepper, val_episodes, tag))
        else:
            res = _eval_closed_loop(stepper, val_episodes, env_factory=env_factory, tag=tag)
        if val_ppl_fn is not None and 'val_ppl' not in res:
            ppl = val_ppl_fn(stepper)
            if isinstance(ppl, (int, float)) and math.isfinite(float(ppl)):
                res['val_ppl'] = float(ppl)
        return res

    opt = _make_rl_optimizer(
        stepper,
        backbone_lr=cfg.backbone_lr,
        head_lr=cfg.head_lr,
        weight_decay=cfg.weight_decay,
        llrd=cfg.llrd,
    )
    base_lrs = [float(g['lr']) for g in opt.param_groups]
    pad_id = stepper.special_ids['pad_id']
    autocast_ctx_fn = (
        (lambda: torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16))
        if device.type == 'cuda'
        else contextlib.nullcontext
    )

    pre_eval = dict(pre_eval) if pre_eval is not None else _run_eval(f'pre_{cfg.algo}')
    best_eval = dict(pre_eval)
    best_state = {k: v.detach().cpu().clone() for k, v in stepper.state_dict().items()}

    # Iterate through episodes, collecting batches of informative groups via dynamic sampling.
    ep_pool = list(episodes[: cfg.max_episodes])
    ep_cursor = 0
    total_updates = 0
    total_informative_groups = 0
    total_episodes_scanned = 0
    last_metrics: dict[str, float] = {}
    last_eval_update = -1
    last_eval_result: dict[str, float] | None = None

    while ep_cursor < len(ep_pool) and (cfg.target_updates is None or total_updates < cfg.target_updates):
        # 1. Collect `groups_per_update` informative groups (or until episode budget is exhausted).
        sampler = _SamplingStepper(stepper, device=device, temperature=cfg.temperature, generator=gen)
        env = env_factory(sampler)
        batch_samples: list[RLStepSample] = []
        groups_collected = 0
        non_empty_seen = 0

        async def _collect_batch() -> None:
            nonlocal ep_cursor, groups_collected, non_empty_seen, total_episodes_scanned, total_informative_groups
            with contextlib.redirect_stdout(io.StringIO()):
                while ep_cursor < len(ep_pool) and groups_collected < cfg.groups_per_update:
                    ep = ep_pool[ep_cursor]
                    ep_cursor += 1
                    total_episodes_scanned += 1

                    trajs: list[list[RecordedStep]] = []
                    rewards: list[float] = []
                    sampler.clear_cache()
                    for _ in range(cfg.group_size):
                        sampler.reset()
                        ev = await env.run_episode(
                            ep.scenario,
                            ep.home.build_entities,
                            area_names=ep.home.area_names,
                        )
                        trajs.append(sampler.reset())
                        rewards.append(float(ev.reward))

                    grp_samples = compute_group_samples(
                        trajs,
                        rewards,
                        algo=cfg.algo,
                        gigpo_weight=cfg.gigpo_weight,
                    )
                    if grp_samples:
                        batch_samples.extend(grp_samples)
                        groups_collected += 1
                        total_informative_groups += 1
                    else:
                        # Retain 1 trajectory from unanimous-success groups as a KL-only anchor
                        # so dynamic sampling does not cause forgetting on already-solved tasks.
                        if cfg.kl_anchor_weight > 0.0 and trajs and trajs[0] and (sum(rewards) / len(rewards)) >= 0.5:
                            anchor_traj = trajs[0]
                            aw = cfg.kl_anchor_weight / float(len(anchor_traj))
                            for st in anchor_traj:
                                batch_samples.append(
                                    RLStepSample(
                                        context=st.context,
                                        candidates=st.candidates,
                                        action_idx=st.action_idx,
                                        force_terminal=st.force_terminal,
                                        beh_log_prob=st.beh_log_prob,
                                        advantage=0.0,
                                        step_weight=aw,
                                        traj_return=rewards[0],
                                        is_anchor=True,
                                    )
                                )
                        if not cfg.dynamic_sampling:
                            groups_collected += 1
                    non_empty_seen += int(bool(grp_samples))
                    if progress_cb is not None:
                        if cfg.target_updates is not None and cfg.target_updates > 0:
                            target_groups = max(1, cfg.target_updates * cfg.groups_per_update)
                            progress_cb({
                                'step': min(total_informative_groups, target_groups),
                                'steps_total': target_groups,
                                'detail': (
                                    f'RL ({cfg.algo}) update {total_updates}/{cfg.target_updates} '
                                    f'· eps={total_episodes_scanned}/{len(ep_pool)}'
                                ),
                            })
                        else:
                            progress_cb({
                                'step': total_episodes_scanned,
                                'steps_total': max(1, len(ep_pool)),
                                'detail': f'RL ({cfg.algo}) rollout {total_episodes_scanned}/{len(ep_pool)} · updates={total_updates}',
                            })

        asyncio.run(_collect_batch())
        active_samples = [s for s in batch_samples if not s.is_anchor]
        if not active_samples:
            continue
        # Cap KL-only anchors to <= 1x active samples so unanimous-success groups never drown out RL gradients.
        anchor_samples = [s for s in batch_samples if s.is_anchor]
        if len(anchor_samples) > len(active_samples):
            anchor_samples = rng.sample(anchor_samples, len(active_samples))
        batch_samples = active_samples + anchor_samples

        # 2. Pre-pack inputs and compute reference logits once per rollout batch (batched on GPU).
        batch_samples = _rescale_batch_advantages(batch_samples, cfg.algo)
        packed_feeds = [stepper.pack(s.context, s.candidates) for s in batch_samples]
        ref_cache: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(batch_samples)
        ref_bs = max(64, int(cfg.batch_size))
        ref_order = sorted(range(len(batch_samples)), key=lambda idx: int(packed_feeds[idx]['input_ids'].shape[1]))
        with torch.inference_mode():
            for start in range(0, len(ref_order), ref_bs):
                chunk_idx = ref_order[start : start + ref_bs]
                feeds_chunk = [packed_feeds[i] for i in chunk_idx]
                collated = {k: v.to(device) for k, v in collate_stepper_batch(feeds_chunk, pad_id).items()}
                with autocast_ctx_fn():
                    rg_l, re_l = ref_stepper(**collated)
                rg_cpu = rg_l.detach().float().cpu()
                re_cpu = re_l.detach().float().cpu()
                for row_i, orig_idx in enumerate(chunk_idx):
                    ref_cache[orig_idx] = (rg_cpu[row_i], re_cpu[row_i])

        # 3. Run `ppo_epochs` gradient-accumulated macro-step updates with cosine LR decay to prevent entropy collapse.
        if cfg.target_updates is not None and cfg.target_updates > 1:
            progress = min(1.0, float(total_updates) / float(cfg.target_updates - 1))
            lr_mult = 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * progress))
            for grp, base_lr in zip(opt.param_groups, base_lrs):
                grp['lr'] = base_lr * lr_mult

        stepper.eval()
        indices = list(range(len(batch_samples)))
        metric_accum: dict[str, float] = defaultdict(float)
        n_mbs = 0

        for _ in range(cfg.ppo_epochs):
            rng.shuffle(indices)
            # Sort with mild jitter inside epoch for length-bucketed batching without losing randomness.
            ordered = sorted(indices, key=lambda idx: int(packed_feeds[idx]['input_ids'].shape[1]) + rng.uniform(-16.0, 16.0))
            mb_starts = list(range(0, len(ordered), cfg.batch_size))
            rng.shuffle(mb_starts)

            # Accumulate mini-batches into at most `macro_steps_per_update` optimizer steps to curb off-policy drift.
            accum_size = max(1, math.ceil(len(mb_starts) / max(1, int(cfg.macro_steps_per_update))))
            for w_pos in range(0, len(mb_starts), accum_size):
                window = mb_starts[w_pos : w_pos + accum_size]
                window_n = sum(len(ordered[s : s + cfg.batch_size]) for s in window)
                opt.zero_grad(set_to_none=True)

                for start in window:
                    mb_idx = ordered[start : start + cfg.batch_size]
                    mb_feeds = [packed_feeds[i] for i in mb_idx]
                    mb_samples = [batch_samples[i] for i in mb_idx]
                    collated = {k: v.to(device) for k, v in collate_stepper_batch(mb_feeds, pad_id).items()}

                    max_ent = int(collated['ent_pos'].shape[1])
                    ref_g_cpu = torch.stack([ref_cache[i][0] for i in mb_idx], dim=0)
                    ref_e_cpu = torch.zeros((len(mb_idx), max_ent, 3), dtype=torch.float32)
                    for row_i, idx in enumerate(mb_idx):
                        n_e = min(max_ent, int(ref_cache[idx][1].shape[0]))
                        ref_e_cpu[row_i, :n_e] = ref_cache[idx][1][:n_e]
                    ref_g = ref_g_cpu.to(device)
                    ref_e = ref_e_cpu.to(device)

                    with autocast_ctx_fn():
                        g_l, e_l = stepper(**collated)
                    loss, mb_metrics = compute_batch_rl_loss(g_l, e_l, ref_g, ref_e, mb_samples, cfg)
                    (loss * (len(mb_idx) / max(1, window_n))).backward()

                    for k, v in mb_metrics.items():
                        metric_accum[k] += v
                    n_mbs += 1

                torch.nn.utils.clip_grad_norm_(stepper.parameters(), 1.0)
                opt.step()

        total_updates += 1
        last_metrics = {k: v / max(1, n_mbs) for k, v in metric_accum.items()}
        ent_mean_upd = float(last_metrics.get('entropy', 0.0))
        policy_ppl = math.exp(max(0.0, min(20.0, ent_mean_upd)))
        last_metrics['perplexity'] = policy_ppl
        upd_label = f'{total_updates}/{cfg.target_updates}' if cfg.target_updates is not None else str(total_updates)
        print(
            f'[{cfg.algo}] update {upd_label} (eps={total_episodes_scanned}/{len(ep_pool)} '
            f'groups={non_empty_seen} steps={len(batch_samples)}): '
            f'loss={last_metrics.get("loss", 0.0):.4f} '
            f'kl={last_metrics.get("kl", 0.0):.4f} '
            f'ent={ent_mean_upd:.4f} '
            f'ppl={policy_ppl:.3f} '
            f'clip={last_metrics.get("clip_frac", 0.0):.3f}',
            flush=True,
        )
        if metrics_cb is not None:
            metrics_cb({
                'rl/update': total_updates,
                'rl/episodes_scanned': total_episodes_scanned,
                'rl/episodes_total': len(ep_pool),
                'rl/informative_groups': total_informative_groups,
                'rl/loss': last_metrics.get('loss', 0.0),
                'rl/kl': last_metrics.get('kl', 0.0),
                'rl/entropy': ent_mean_upd,
                'rl/perplexity': policy_ppl,
                'rl/clip_frac': last_metrics.get('clip_frac', 0.0),
            })

        # 4. Periodic held-out closed-loop evaluation to track best checkpoint and detect collapse early.
        if cfg.eval_every_updates > 0 and total_updates % cfg.eval_every_updates == 0:
            cur_eval = _run_eval(f'{cfg.algo}_u{total_updates}')
            last_eval_update = total_updates
            last_eval_result = cur_eval
            if metrics_cb is not None:
                metrics_cb({
                    'rl_eval/update': total_updates,
                    **{f'rl_eval/{k}': v for k, v in cur_eval.items()},
                })
            if (cur_eval['avg_reward'], cur_eval['success_rate']) >= (best_eval['avg_reward'], best_eval['success_rate']):
                best_eval = dict(cur_eval)
                best_state = {k: v.detach().cpu().clone() for k, v in stepper.state_dict().items()}

    # Avoid repeating an identical closed-loop eval when the final update already triggered a periodic eval.
    if total_updates > 0 and last_eval_update == total_updates and last_eval_result is not None:
        post_eval = dict(last_eval_result)
    else:
        post_eval = _run_eval(f'post_{cfg.algo} ({total_updates} updates)')
    rolled_back = False
    if (post_eval['avg_reward'], post_eval['success_rate']) >= (best_eval['avg_reward'], best_eval['success_rate']):
        best_eval = dict(post_eval)
    else:
        rolled_back = True
        print(f'[{cfg.algo}] restoring best checkpoint (reward={best_eval["avg_reward"]:.3f})', flush=True)
        stepper.load_state_dict(best_state)
        stepper.to(device)

    return {
        'algo': cfg.algo,
        'pre_eval': pre_eval,
        'post_eval': post_eval,
        'best_eval': best_eval,
        'rolled_back': rolled_back,
        'updates': total_updates,
        'target_updates': cfg.target_updates,
        'episodes_scanned': total_episodes_scanned,
        'informative_groups': total_informative_groups,
        'wall_seconds': round(time.perf_counter() - t_start, 2),
        'last_metrics': last_metrics,
    }

