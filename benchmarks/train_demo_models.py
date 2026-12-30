"""Train TriggerGate (17M), 3-Stage Cascade (32M), and Standard StepPlanner ablation on demo house datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

from nano_voice_agent.config import DATA_DIR, RUNS_DIR
from nano_voice_agent.training.agentic.students import DEFAULT_BACKBONE, StepPlannerStudent
from nano_voice_agent.training.agentic.train import train_stepper_sft
from nano_voice_agent.training.cascade.train import train_all_cascade
from nano_voice_agent.training.common.dataset import read_jsonl
from nano_voice_agent.training.trigger.train import train_trigger_student


def train_trigger(
    dataset_path: Path,
    checkpoint_path: Path,
    *,
    epochs: int = 6,
    batch_size: int = 128,
    metrics_dir: Path | None = None,
) -> dict[str, Any]:
    """Train `TriggerGateStudent` (17M) and return calibrated test metrics."""
    rows = read_jsonl(dataset_path)
    out_dir = metrics_dir or (RUNS_DIR / 'demo_trigger')
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_out = out_dir / 'trigger_metrics.json'
    t0 = time.perf_counter()
    _, summary = train_trigger_student(
        rows,
        checkpoint_path,
        base='jhu-clsp/ettin-encoder-17m',
        device='auto',
        precision='bf16',
        wandb_project=None,
        run_name='demo_trigger_17m',
        metrics_dir=out_dir,
        metrics_out=metrics_out,
        epochs=epochs,
        batch_size=batch_size,
        evaluate_test=True,
        note='Public demo house TriggerGate 17M',
    )
    elapsed = round(time.perf_counter() - t0, 2)
    summary['wall_sec'] = elapsed
    metrics_out.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(f'[trigger] finished in {elapsed:.1f}s -> {checkpoint_path}', flush=True)
    return summary


def train_cascade(
    dataset_path: Path,
    out_dir: Path,
    *,
    entity_epochs: int = 18,
    reranker_epochs: int = 12,
    action_epochs: int = 14,
    speak_epochs: int = 12,
    speak_save_path: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Train 3-Stage Cascade (32M Entity bi-encoder + 32M Reranker + 32M ActionSelector + shared ReadoutSelector)."""
    t0 = time.perf_counter()
    results = train_all_cascade(
        dataset_path,
        out_dir,
        stage='all',
        entity_epochs=entity_epochs,
        reranker_epochs=reranker_epochs,
        action_epochs=action_epochs,
        speak_epochs=speak_epochs,
        speak_save_path=speak_save_path,
        seed=seed,
    )
    results['wall_sec'] = round(time.perf_counter() - t0, 2)
    print(f'[cascade] finished in {results["wall_sec"]:.1f}s -> {out_dir}', flush=True)
    return results


def train_standard_stepper(
    bundle_path: Path,
    checkpoint_path: Path,
    *,
    epochs: int = 6,
    batch_size: int = 16,
    seed: int = 2026,
) -> dict[str, Any]:
    """Train standard-context `JointStepperStudent` (32M) with identical hyperparams to compressed SFT."""
    import torch

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bundle = torch.load(bundle_path, map_location='cpu', weights_only=False)
    train_s = list(bundle['train_s'])
    val_s = list(bundle['val_s'])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    stepper = StepPlannerStudent(base=DEFAULT_BACKBONE, max_tokens=2048, context_mode='standard').to(device)
    out_stats: dict[str, Any] = {}
    t0 = time.perf_counter()
    val_acc = train_stepper_sft(
        stepper,
        train_s,
        val_s,
        device=device,
        epochs=epochs,
        batch_size=batch_size,
        backbone_lr=8e-5,
        head_lr=3e-4,
        weight_decay=0.01,
        llrd=0.92,
        online_aug_prob=0.30,
        consistency_alpha=0.25,
        ema_decay=0.995,
        sim_epoch_frac=1.0,
        sim_anneal_end_frac=1.0,
        seed=seed,
        save_path=checkpoint_path,
        out_stats=out_stats,
        note='Public demo house JointStepper 32M (standard context ablation)',
    )
    elapsed = round(time.perf_counter() - t0, 2)
    out_stats['wall_sec'] = elapsed
    out_stats['val_acc'] = val_acc
    out_dir = RUNS_DIR / 'demo_agentic_standard_stepper'
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'stepper_metrics.json').write_text(json.dumps(out_stats, indent=2) + '\n', encoding='utf-8')
    print(f'[standard_stepper] finished in {elapsed:.1f}s (val_acc={val_acc:.4f}) -> {checkpoint_path}', flush=True)
    return out_stats


def main() -> None:
    parser = argparse.ArgumentParser(description='Train TriggerGate, 3-Stage Cascade, and Standard StepPlanner on demo datasets.')
    parser.add_argument('--only', choices=('all', 'trigger', 'cascade', 'standard_stepper'), default='all')
    parser.add_argument('--datasets-dir', type=Path, default=DATA_DIR / 'datasets')
    parser.add_argument('--checkpoints-dir', type=Path, default=DATA_DIR / 'checkpoints')
    parser.add_argument('--trigger-epochs', type=int, default=6)
    parser.add_argument('--entity-epochs', type=int, default=18)
    parser.add_argument('--reranker-epochs', type=int, default=12)
    parser.add_argument('--action-epochs', type=int, default=14)
    parser.add_argument('--stepper-epochs', type=int, default=6)
    args = parser.parse_args()

    args.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    if args.only in ('all', 'trigger'):
        train_trigger(
            args.datasets_dir / 'demo_trigger.jsonl',
            args.checkpoints_dir / 'trigger_gate.pt',
            epochs=args.trigger_epochs,
        )
    if args.only in ('all', 'cascade'):
        train_cascade(
            args.datasets_dir / 'demo_agentic_compressed.pt',
            args.checkpoints_dir / 'cascade_v1',
            entity_epochs=args.entity_epochs,
            reranker_epochs=args.reranker_epochs,
            action_epochs=args.action_epochs,
            speak_save_path=args.checkpoints_dir / 'cascade_v1' / 'agentic_speak_state_shared.pt',
        )
    if args.only in ('all', 'standard_stepper'):
        train_standard_stepper(
            args.datasets_dir / 'demo_agentic_standard.pt',
            args.checkpoints_dir / 'agentic_standard' / 'agentic_stepper.pt',
            epochs=args.stepper_epochs,
        )


if __name__ == '__main__':
    main()
