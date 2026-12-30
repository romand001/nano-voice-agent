"""Controlled 5-algorithm RL head-to-head benchmark (GRPO, RLOO, DAPO, CISPO, AWR).

Runs two complementary experiments on identical demo-house episode pools and held-out validation splits:
- Experiment A (Constrained Base): Starts from an under-trained 1-epoch/small-data stepper so all
  5 RL algorithms have clear headroom to improve closed-loop world-state accuracy.
- Experiment B (Converged SFT+DAgger): Starts from the converged SFT+DAgger stepper to demonstrate
  the SFT ceiling and verify the monotonic rollback safety gate.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time
from typing import Any

import torch

from nano_voice_agent.config import DATA_DIR, REPO_ROOT
from nano_voice_agent.training.agentic.rl import RL_ALGOS, RLConfig, train_stepper_rl
from nano_voice_agent.training.agentic.students import (
    JointStepperStudent,
    SetStateStudent,
    SpeakStateStudent,
)


def _load_specialists(ckpt_dir: Path, device: torch.device) -> tuple[SetStateStudent, SpeakStateStudent]:
    """Load frozen SetState and SpeakState specialists for closed-loop RL rollouts."""
    set_ckpt = torch.load(ckpt_dir / 'agentic_set_state.pt', map_location='cpu', weights_only=True)
    set_model = SetStateStudent(
        base=str(set_ckpt['base']),
        max_tokens=int(set_ckpt.get('max_tokens', 2048)),
        compact_choice_labels=bool(set_ckpt.get('compact_choice_labels', True)),
        context_mode=str(set_ckpt.get('context_mode', 'compressed')),
        arch_version=int(set_ckpt.get('arch_version', 1)),
    )
    set_model.load_state_dict(set_ckpt['state_dict'], strict=True)
    set_model.to(device).eval()

    spk_ckpt = torch.load(ckpt_dir / 'agentic_speak_state.pt', map_location='cpu', weights_only=True)
    spk_model = SpeakStateStudent(
        base=str(spk_ckpt['base']),
        max_tokens=int(spk_ckpt.get('max_tokens', 2048)),
        context_mode=str(spk_ckpt.get('context_mode', 'compressed')),
        arch_version=int(spk_ckpt.get('arch_version', 1)),
    )
    spk_model.load_state_dict(spk_ckpt['state_dict'], strict=True)
    spk_model.to(device).eval()
    return set_model, spk_model


def _load_stepper(stepper_path: Path, device: torch.device) -> tuple[JointStepperStudent, dict[str, Any]]:
    """Load a JointStepperStudent checkpoint onto `device`."""
    ckpt = torch.load(stepper_path, map_location='cpu', weights_only=True)
    model = JointStepperStudent(
        base=str(ckpt['base']),
        max_tokens=int(ckpt.get('max_tokens', 2048)),
        context_mode=str(ckpt.get('context_mode', 'compressed')),
        arch_version=int(ckpt.get('arch_version', 1)),
    )
    model.load_state_dict(ckpt['state_dict'], strict=True)
    model.to(device)
    return model, ckpt


def run_ablation(
    *,
    stepper_ckpt_path: Path,
    specialists_dir: Path,
    bundle_path: Path,
    out_path: Path,
    algos: tuple[str, ...],
    target_updates: int,
    group_size: int,
    groups_per_update: int,
    max_episodes: int,
    val_cap: int,
    episode_offset: int,
    backbone_lr: float,
    head_lr: float,
    kl_coef: float,
    temperature: float,
    seed: int,
    experiment_label: str,
) -> dict[str, Any]:
    """Run each RL algorithm in `algos` from identical initial weights and record comparable metrics."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bundle = torch.load(bundle_path, map_location='cpu', weights_only=False)
    context_mode = str(bundle.get('context_mode', 'compressed'))
    train_eps = list(bundle['train_eps'])[episode_offset:]
    val_eps = list(bundle['val_eps'])[:val_cap]

    set_model, spk_model = _load_specialists(specialists_dir, device)
    base_stepper, base_ckpt = _load_stepper(stepper_ckpt_path, device)
    base_state = {k: v.detach().cpu().clone() for k, v in base_stepper.state_dict().items()}

    results: dict[str, Any] = {
        'experiment': experiment_label,
        'stepper_checkpoint': str(stepper_ckpt_path.name),
        'backbone': str(base_ckpt['base']),
        'context_mode': context_mode,
        'device': str(device),
        'n_val_episodes': len(val_eps),
        'config': {
            'target_updates': target_updates,
            'group_size': group_size,
            'groups_per_update': groups_per_update,
            'max_episodes': max_episodes,
            'backbone_lr': backbone_lr,
            'head_lr': head_lr,
            'kl_coef': kl_coef,
            'temperature': temperature,
            'seed': seed,
        },
        'algorithms': {},
    }

    shared_pre_eval: dict[str, float] | None = None
    for algo in algos:
        print(f'\n[rl-ablation:{experiment_label}] === Running {algo.upper()} ===', flush=True)
        # Reset stepper to bit-identical initial weights before every algorithm.
        base_stepper.load_state_dict(copy.deepcopy(base_state), strict=True)
        base_stepper.to(device)
        t0 = time.perf_counter()
        cfg = RLConfig(
            algo=algo,
            group_size=group_size,
            groups_per_update=groups_per_update,
            max_episodes=max_episodes,
            target_updates=target_updates,
            backbone_lr=backbone_lr,
            head_lr=head_lr,
            kl_coef=kl_coef,
            temperature=temperature,
            eval_every_updates=max(2, target_updates // 3),
            context_mode=context_mode,
            seed=seed,
        )
        rl_summary = train_stepper_rl(
            base_stepper,
            train_eps,
            val_eps,
            set_state_model=set_model,
            speak_state_model=spk_model,
            cfg=cfg,
            device=device,
            pre_eval=shared_pre_eval,
        )
        elapsed = round(time.perf_counter() - t0, 2)
        pre = dict(rl_summary.get('pre_eval') or {})
        if shared_pre_eval is None and pre:
            shared_pre_eval = dict(pre)
        best = dict(rl_summary.get('best_eval') or {})
        delta_world = round(float(best.get('world_match', 0.0)) - float(pre.get('world_match', 0.0)), 4)
        delta_success = round(float(best.get('success_rate', 0.0)) - float(pre.get('success_rate', 0.0)), 4)
        delta_reward = round(float(best.get('avg_reward', 0.0)) - float(pre.get('avg_reward', 0.0)), 4)
        results['algorithms'][algo] = {
            'pre_eval': pre,
            'post_eval': dict(rl_summary.get('post_eval') or {}),
            'best_eval': best,
            'delta_world_match': delta_world,
            'delta_success_rate': delta_success,
            'delta_mean_reward': delta_reward,
            'updates': int(rl_summary.get('updates', 0)),
            'episodes_scanned': int(rl_summary.get('episodes_scanned', 0)),
            'informative_groups': int(rl_summary.get('informative_groups', 0)),
            'rolled_back': bool(rl_summary.get('rolled_back', False)),
            'elapsed_sec': elapsed,
        }
        print(
            f'[rl-ablation:{experiment_label}] {algo.upper()} done in {elapsed:.1f}s: '
            f'world {pre.get("world_match", 0.0):.3f} -> {best.get("world_match", 0.0):.3f} '
            f'(delta={delta_world:+.4f}, success_delta={delta_success:+.4f}, reward_delta={delta_reward:+.4f}, '
            f'updates={rl_summary.get("updates", 0)})',
            flush=True,
        )
        # Flush incremental JSON after each algorithm so progress is never lost.
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description='Run 5-algorithm RL head-to-head ablations.')
    parser.add_argument('--experiment', choices=('constrained', 'converged'), required=True)
    parser.add_argument('--stepper-ckpt', type=Path, required=True)
    parser.add_argument('--specialists-dir', type=Path, default=DATA_DIR / 'checkpoints' / 'agentic_compressed')
    parser.add_argument('--bundle', type=Path, default=DATA_DIR / 'datasets' / 'demo_agentic_compressed.pt')
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--algos', nargs='+', choices=RL_ALGOS, default=None)
    parser.add_argument('--target-updates', type=int, default=12)
    parser.add_argument('--group-size', type=int, default=8)
    parser.add_argument('--groups-per-update', type=int, default=8)
    parser.add_argument('--max-episodes', type=int, default=450)
    parser.add_argument('--val-cap', type=int, default=150)
    parser.add_argument('--episode-offset', type=int, default=400)
    parser.add_argument('--backbone-lr', type=float, default=5e-6)
    parser.add_argument('--head-lr', type=float, default=2e-5)
    parser.add_argument('--kl-coef', type=float, default=0.15)
    parser.add_argument('--temperature', type=float, default=1.2)
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()

    default_algos = RL_ALGOS if args.experiment == 'constrained' else ('cispo', 'grpo')
    algos = tuple(args.algos) if args.algos else default_algos
    out_path = args.out or (REPO_ROOT / 'benchmarks' / 'results' / f'rl_ablation_{args.experiment}.json')

    run_ablation(
        stepper_ckpt_path=args.stepper_ckpt,
        specialists_dir=args.specialists_dir,
        bundle_path=args.bundle,
        out_path=out_path,
        algos=algos,
        target_updates=args.target_updates,
        group_size=args.group_size,
        groups_per_update=args.groups_per_update,
        max_episodes=args.max_episodes,
        val_cap=args.val_cap,
        episode_offset=args.episode_offset,
        backbone_lr=args.backbone_lr,
        head_lr=args.head_lr,
        kl_coef=args.kl_coef,
        temperature=args.temperature,
        seed=args.seed,
        experiment_label=args.experiment,
    )


if __name__ == '__main__':
    main()
