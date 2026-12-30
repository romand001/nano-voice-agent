"""4-stage `trigger` (Model 1 Streaming Trigger Gate) dataset, training, export, and deployment track."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import urllib.error
import urllib.request
from typing import Any, Mapping

from nano_voice_agent.training.common.model_cards import read_model_card
from nano_voice_agent.mlops.engine import StageContext, StageDef, StageOutput, TrackDef
from nano_voice_agent.mlops.store import StageStore, git_short_sha, hash_dict, utc_now_iso
from nano_voice_agent.mlops.tracks.agentic import (
    _atomic_write_json,
    _read_json,
    _resolve_bundle_python,
    _resolve_repo_root,
    _run_gpu_script,
    _run_subprocess_checked,
    _stage_code_fingerprint,
    package_single_model_tar_gz,
    push_model_to_harness,
)


def _count_jsonl_rows(path: Path) -> int:
    """Count non-empty lines in a JSONL file."""
    if not path.is_file():
        return 0
    count = 0
    with path.open('r', encoding='utf-8', errors='replace') as fh:
        for line in fh:
            if line.strip():
                count += 1
    return count


def _compute_trigger_eval_diff(
    current_metrics: Mapping[str, Any],
    deployed_metrics: Mapping[str, Any] | None,
    *,
    deployed_snapshot_id: str | None = None,
) -> dict[str, Any]:
    """Compute scalar validation/test deltas between the candidate trigger snapshot and deployed trigger."""
    prev = deployed_metrics or {}
    val_deltas: dict[str, dict[str, float]] = {}
    test_deltas: dict[str, dict[str, float]] = {}

    cur_val = current_metrics.get('val') if isinstance(current_metrics.get('val'), Mapping) else {}
    prev_val = prev.get('val') if isinstance(prev.get('val'), Mapping) else {}
    cur_test = current_metrics.get('test') if isinstance(current_metrics.get('test'), Mapping) else {}
    prev_test = prev.get('test') if isinstance(prev.get('test'), Mapping) else {}

    for target, c_map, p_map in ((val_deltas, cur_val, prev_val), (test_deltas, cur_test, prev_test)):
        for k, v in c_map.items():
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)):
                continue
            short_k = str(k).split('/', 1)[-1]
            entry: dict[str, float] = {'current': round(float(v), 6)}
            pv = p_map.get(k)
            if isinstance(pv, (int, float)) and not isinstance(pv, bool) and math.isfinite(float(pv)):
                entry['deployed'] = round(float(pv), 6)
                entry['delta'] = round(float(v) - float(pv), 6)
            target[short_k] = entry

    return {
        'has_deployed_baseline': deployed_metrics is not None,
        'deployed_snapshot_id': deployed_snapshot_id,
        'val': val_deltas,
        'test': test_deltas,
    }


# ---------------------------------------------------------------------------
# Stage 1: 01_dataset_build
# ---------------------------------------------------------------------------


class TriggerDatasetStage(StageDef):
    """Builds or snapshots leak-free 5-class streaming trigger splits (`train/val/test.jsonl`)."""

    stage_id = '01_dataset_build'
    label = 'Trigger Dataset'
    order = 1
    upstream_ids = ()
    uses_gpu = False
    requires_agent = False
    manual_gate = False

    def param_schema(self) -> list[dict[str, Any]]:
        return [
            {
                'key': 'use_existing_data',
                'label': 'Use existing data/pipeline/trigger splits',
                'type': 'bool',
                'default': True,
                'help': 'Snapshot current validated trigger splits; uncheck to regenerate from scratch.',
            },
            {'key': 'n_train_homes', 'label': 'Synthetic train homes', 'type': 'int', 'default': 16, 'min': 2, 'max': 64},
            {'key': 'n_val_homes', 'label': 'Synthetic val homes', 'type': 'int', 'default': 4, 'min': 1, 'max': 16},
            {'key': 'n_test_homes', 'label': 'Synthetic test homes', 'type': 'int', 'default': 4, 'min': 1, 'max': 16},
            {'key': 'seed', 'label': 'Random seed', 'type': 'int', 'default': 42, 'min': 0, 'max': 999999},
        ]

    def code_dependency_files(self) -> tuple[Path, ...]:
        root = _resolve_repo_root()
        return (
            Path(__file__).resolve(),
            root / 'ettin' / 'pipeline' / 'data_core' / 'synthesize.py',
        )

    def code_fingerprint(self) -> str:
        return _stage_code_fingerprint((TriggerDatasetStage.run,), self.code_dependency_files()[1:])

    def config_fingerprint(self, params: dict[str, Any]) -> str:
        return hash_dict({
            'use_existing_data': bool(params.get('use_existing_data', True)),
            'source_data_dir': str(params.get('source_data_dir') or '').strip(),
            'n_train_homes': int(params.get('n_train_homes', 16)),
            'n_val_homes': int(params.get('n_val_homes', 4)),
            'n_test_homes': int(params.get('n_test_homes', 4)),
            'seed': int(params.get('seed', 42)),
        })

    def run(self, ctx: StageContext) -> StageOutput:
        use_existing = bool(ctx.params.get('use_existing_data', True))
        src_override = str(ctx.params.get('source_data_dir') or '').strip()
        src_dir = Path(src_override) if src_override else (ctx.repo_root / 'data' / 'pipeline' / 'trigger')

        if use_existing and src_dir.is_dir() and any((src_dir / f'{s}.jsonl').is_file() for s in ('train', 'val', 'test')):
            # Snapshot the existing validated trigger splits immutably into staging_dir.
            for fname in ('train.jsonl', 'val.jsonl', 'test.jsonl', 'dataset.jsonl'):
                src_file = src_dir / fname
                if src_file.is_file():
                    shutil.copy2(src_file, ctx.staging_dir / fname)
            source = str(src_dir)
            ctx.log_fn(f'Snapshotted existing trigger dataset from {src_dir}')
        else:
            # Regenerate leak-free 5-class trigger dataset splits from scratch.
            from nano_voice_agent.training.trigger.catalog import generate_synthetic_homes, load_real_catalog
            from nano_voice_agent.training.trigger.synthesize import (
                _load_split_teacher_commands,
                _write_split_files,
                build_trigger_dataset,
                extract_golden_real,
            )

            seed = int(ctx.params.get('seed', 42))
            n_train = int(ctx.params.get('n_train_homes', 16))
            n_val = int(ctx.params.get('n_val_homes', 4))
            n_test = int(ctx.params.get('n_test_homes', 4))

            ctx.log_fn(f'Synthesizing trigger dataset (homes={n_train}/{n_val}/{n_test}, seed={seed})')
            real_catalog = load_real_catalog()
            synth_catalogs = generate_synthetic_homes(n_train=n_train, n_val=n_val, n_test=n_test, seed=seed)
            golden = extract_golden_real(real_catalog, seed=seed)
            teacher_by_split = _load_split_teacher_commands(
                real_catalog,
                golden['quarantined_turns'],
                golden['quarantined_texts'],
                seed=seed,
            )
            trigger_rows = build_trigger_dataset(
                real_catalog,
                synth_catalogs,
                teacher_by_split,
                quarantined_texts=golden['quarantined_texts'],
                seed=seed,
            )
            _write_split_files(ctx.staging_dir, trigger_rows)
            source = 'synthesized'

        train_rows = _count_jsonl_rows(ctx.staging_dir / 'train.jsonl')
        val_rows = _count_jsonl_rows(ctx.staging_dir / 'val.jsonl')
        test_rows = _count_jsonl_rows(ctx.staging_dir / 'test.jsonl')
        total_rows = train_rows + val_rows + test_rows

        report = {
            'source': source,
            'train_rows': train_rows,
            'val_rows': val_rows,
            'test_rows': test_rows,
            'total_rows': total_rows,
            'created_at': utc_now_iso(),
        }
        _atomic_write_json(ctx.staging_dir / 'dataset_report.json', report)
        return StageOutput(
            status='passed',
            metrics=report,
            note=str(ctx.params.get('note') or ''),
            config_hash=self.config_fingerprint(ctx.params),
            code_sha=git_short_sha(ctx.repo_root),
        )

    def validate(self, snapshot_dir: Path, output: StageOutput) -> dict[str, Any]:
        errors: list[str] = []
        if not (snapshot_dir / 'train.jsonl').is_file() and not (snapshot_dir / 'dataset.jsonl').is_file():
            errors.append('Missing train.jsonl or dataset.jsonl in trigger dataset snapshot')
        rep = _read_json(snapshot_dir / 'dataset_report.json')
        if rep is None:
            errors.append('dataset_report.json missing or invalid')
        elif int(rep.get('train_rows', 0)) <= 0 and _count_jsonl_rows(snapshot_dir / 'dataset.jsonl') <= 0:
            errors.append('Trigger training split has 0 rows')
        return {'ok': len(errors) == 0, 'errors': errors, 'warnings': []}


# ---------------------------------------------------------------------------
# Stage 2: 02_train_trigger
# ---------------------------------------------------------------------------


class TrainTriggerStage(StageDef):
    """Fine-tunes `TriggerGateStudent` on Radeon GPU and calibrates 5-class streaming thresholds."""

    stage_id = '02_train_trigger'
    label = 'Train Trigger Gate'
    order = 2
    upstream_ids = ('01_dataset_build',)
    uses_gpu = True
    requires_agent = False
    manual_gate = False

    def param_schema(self) -> list[dict[str, Any]]:
        backbones = ['jhu-clsp/ettin-encoder-17m', 'jhu-clsp/ettin-encoder-32m', 'jhu-clsp/ettin-encoder-68m']
        return [
            {'key': 'base', 'label': 'Backbone', 'type': 'select', 'default': 'jhu-clsp/ettin-encoder-17m', 'options': backbones},
            {'key': 'epochs', 'label': 'Epochs', 'type': 'int', 'default': 10, 'min': 1, 'max': 30},
            {'key': 'batch_size', 'label': 'Batch size', 'type': 'int', 'default': 128, 'min': 8, 'max': 512},
            {'key': 'lr', 'label': 'Backbone LR', 'type': 'float', 'default': 0.00015, 'min': 0.00001, 'max': 0.002, 'step': 0.00005},
            {'key': 'head_lr', 'label': 'Head LR', 'type': 'float', 'default': 0.0004, 'min': 0.00005, 'max': 0.005, 'step': 0.0001},
            {'key': 'patience', 'label': 'Early-stop patience', 'type': 'int', 'default': 5, 'min': 0, 'max': 20},
            {'key': 'boundary_neg_weight', 'label': 'Boundary neg weight', 'type': 'float', 'default': 1.8, 'min': 0.5, 'max': 5.0, 'step': 0.1},
            {'key': 'chitchat_neg_weight', 'label': 'Chitchat neg weight', 'type': 'float', 'default': 1.5, 'min': 0.5, 'max': 5.0, 'step': 0.1},
            {'key': 'accidental_weight', 'label': 'Accidental weight', 'type': 'float', 'default': 1.5, 'min': 0.5, 'max': 5.0, 'step': 0.1},
            {'key': 'max_false_early_drop_rate', 'label': 'Max false early-drop', 'type': 'float', 'default': 0.005, 'min': 0.001, 'max': 0.05, 'step': 0.001},
            {'key': 'min_gate_accuracy', 'label': 'Min gate accuracy gate', 'type': 'float', 'default': 0.0, 'min': 0.0, 'max': 1.0, 'step': 0.01},
        ]

    def code_dependency_files(self) -> tuple[Path, ...]:
        root = _resolve_repo_root()
        return (
            Path(__file__).resolve(),
            root / 'ettin' / 'pipeline' / 'trigger' / 'train.py',
            root / 'ettin' / 'pipeline' / 'trigger' / 'model.py',
            root / 'ettin' / 'pipeline' / 'trigger' / 'evaluate.py',
        )

    def code_fingerprint(self) -> str:
        return _stage_code_fingerprint((TrainTriggerStage.run,), self.code_dependency_files()[1:])

    def config_fingerprint(self, params: dict[str, Any]) -> str:
        return hash_dict({
            'base': str(params.get('base') or 'jhu-clsp/ettin-encoder-17m'),
            'max_tokens': int(params.get('max_tokens', 128)),
            'epochs': int(params.get('epochs', 10)),
            'batch_size': int(params.get('batch_size', 128)),
            'lr': float(params.get('lr', 1.5e-4)),
            'head_lr': float(params.get('head_lr', 4e-4)),
            'patience': int(params.get('patience', 5)),
            'boundary_neg_weight': float(params.get('boundary_neg_weight', 1.8)),
            'chitchat_neg_weight': float(params.get('chitchat_neg_weight', 1.5)),
            'accidental_weight': float(params.get('accidental_weight', 1.5)),
            'max_false_early_drop_rate': float(params.get('max_false_early_drop_rate', 0.005)),
            'min_gate_accuracy': float(params.get('min_gate_accuracy', 0.0)),
        })

    def run(self, ctx: StageContext) -> StageOutput:
        s1_dir = Path(ctx.upstream_snapshots['01_dataset_build']['artifact_dir'])
        ckpt_path = ctx.staging_dir / 'pipeline_trigger.pt'
        metrics_out = ctx.staging_dir / 'metrics.json'
        runs_dir = (
            Path(ctx.training_service.runs_dir)
            if (ctx.training_service is not None and getattr(ctx.training_service, 'runs_dir', None))
            else (ctx.repo_root / 'data' / 'runs')
        )
        metrics_dir = runs_dir / f'{ctx.run_id}_02_train_trigger'
        note = str(ctx.params.get('note') or '')

        args: list[str] = [
            '--data-dir', str(s1_dir),
            '--checkpoint', str(ckpt_path),
            '--metrics-out', str(metrics_out),
            '--metrics-dir', str(metrics_dir),
            '--run-name', f'trigger_{ctx.run_id[-8:]}',
            '--base', str(ctx.params.get('base') or 'jhu-clsp/ettin-encoder-17m'),
            '--max-tokens', str(int(ctx.params.get('max_tokens', 128))),
            '--epochs', str(int(ctx.params.get('epochs', 10))),
            '--batch-size', str(int(ctx.params.get('batch_size', 128))),
            '--lr', str(float(ctx.params.get('lr', 1.5e-4))),
            '--head-lr', str(float(ctx.params.get('head_lr', 4e-4))),
            '--patience', str(int(ctx.params.get('patience', 5))),
            '--boundary-neg-weight', str(float(ctx.params.get('boundary_neg_weight', 1.8))),
            '--chitchat-neg-weight', str(float(ctx.params.get('chitchat_neg_weight', 1.5))),
            '--accidental-weight', str(float(ctx.params.get('accidental_weight', 1.5))),
            '--max-false-early-drop-rate', str(float(ctx.params.get('max_false_early_drop_rate', 0.005))),
            '--no-export',
            '--no-wandb',
        ]
        if note:
            args.extend(['--note', note])

        script = ctx.repo_root / 'scripts' / 'train_trigger.py'
        _run_gpu_script(
            ctx,
            script_path=script,
            args=args,
            label=f'trigger-train-{ctx.run_id[-8:]}',
            cwd=ctx.repo_root,
        )

        summary = _read_json(metrics_out) or {}
        val_m = summary.get('val') if isinstance(summary.get('val'), dict) else {}
        test_m = summary.get('test') if isinstance(summary.get('test'), dict) else {}
        _atomic_write_json(
            ctx.staging_dir / 'gate_config.json',
            {'min_gate_accuracy': float(ctx.params.get('min_gate_accuracy', 0.0))},
        )

        metrics: dict[str, Any] = {
            'gate_accuracy': val_m.get('val/gate_accuracy'),
            'val_loss': val_m.get('val/loss', summary.get('best_val_loss')),
            'train_loss': summary.get('best_train_loss'),
            'val_perplexity': val_m.get('val/perplexity', summary.get('best_val_ppl')),
            'train_perplexity': summary.get('best_train_ppl'),
            'action_f1': val_m.get('val/action_f1'),
            'accidental_f1': val_m.get('val/accidental_f1'),
            'boundary_fpr': val_m.get('val/boundary_fpr'),
            'traj_trigger_recall': val_m.get('val/traj_trigger_recall'),
            'traj_premature_rate': val_m.get('val/traj_premature_rate'),
            'traj_false_early_drop_rate': val_m.get('val/traj_false_early_drop_rate'),
            'test_gate_accuracy': test_m.get('test/gate_accuracy'),
            'test_action_f1': test_m.get('test/action_f1'),
            'test_loss': test_m.get('test/loss'),
            'test_perplexity': test_m.get('test/perplexity'),
            'train_rows': summary.get('train_rows'),
            'val_rows': summary.get('val_rows'),
            'test_rows': summary.get('test_rows'),
            'stream_threshold': summary.get('stream_threshold'),
            'turn_end_threshold': summary.get('turn_end_threshold'),
            'accidental_stream_threshold': summary.get('accidental_stream_threshold'),
            'duration_sec': summary.get('duration_sec'),
            'metrics_dir': str(metrics_dir),
        }
        return StageOutput(
            status='passed',
            metrics=metrics,
            note=note,
            config_hash=self.config_fingerprint(ctx.params),
            code_sha=git_short_sha(ctx.repo_root),
        )

    def validate(self, snapshot_dir: Path, output: StageOutput) -> dict[str, Any]:
        errors: list[str] = []
        if not (snapshot_dir / 'pipeline_trigger.pt').is_file():
            errors.append('Missing pipeline_trigger.pt checkpoint')
        summary = _read_json(snapshot_dir / 'metrics.json')
        gate_cfg = _read_json(snapshot_dir / 'gate_config.json') or {}
        floor = float(gate_cfg.get('min_gate_accuracy', 0.0))
        if summary is None:
            errors.append('metrics.json missing or invalid')
        else:
            val_m = summary.get('val') or {}
            acc = val_m.get('val/gate_accuracy')
            if floor > 0.0:
                if not isinstance(acc, (int, float)) or float(acc) < floor:
                    errors.append(f'val/gate_accuracy={acc!r} below min_gate_accuracy={floor:.4f}')
        return {'ok': len(errors) == 0, 'errors': errors, 'warnings': []}


# ---------------------------------------------------------------------------
# Stage 3: 03_export_eval
# ---------------------------------------------------------------------------


class ExportTriggerStage(StageDef):
    """Exports `TriggerGateStudent` to OpenVINO-verified ONNX, benchmarks latency, and registers the model version."""

    stage_id = '03_export_eval'
    label = 'Export & Benchmark'
    order = 3
    upstream_ids = ('02_train_trigger',)
    uses_gpu = False
    requires_agent = False
    manual_gate = False

    def param_schema(self) -> list[dict[str, Any]]:
        return [
            {'key': 'benchmark_runs', 'label': 'Latency benchmark runs', 'type': 'int', 'default': 50, 'min': 0, 'max': 200, 'step': 10},
        ]

    def code_dependency_files(self) -> tuple[Path, ...]:
        root = _resolve_repo_root()
        return (
            Path(__file__).resolve(),
            root / 'ettin' / 'pipeline' / 'trigger' / 'export.py',
        )

    def code_fingerprint(self) -> str:
        return _stage_code_fingerprint((ExportTriggerStage.run,), self.code_dependency_files()[1:])

    def config_fingerprint(self, params: dict[str, Any]) -> str:
        return hash_dict({
            'benchmark_runs': int(params.get('benchmark_runs', 50)),
        })

    def run(self, ctx: StageContext) -> StageOutput:
        s2_snap = ctx.upstream_snapshots['02_train_trigger']
        s2_dir = Path(s2_snap['artifact_dir'])
        ckpt_path = s2_dir / 'pipeline_trigger.pt'
        export_dir = ctx.staging_dir / 'exported' / 'trigger'
        metrics_out = ctx.staging_dir / 'metrics.json'

        # Seed staging metrics.json from Stage 2 so export_trigger merges val/test metrics + benchmarks cleanly.
        if (s2_dir / 'metrics.json').is_file():
            shutil.copy2(s2_dir / 'metrics.json', metrics_out)

        note = str(ctx.params.get('note') or s2_snap.get('note') or '')
        s1_id = str((s2_snap.get('upstream_refs') or {}).get('01_dataset_build') or '')
        lineage = {
            'track': ctx.track,
            'run_id': ctx.run_id,
            'train_snapshot_id': s2_snap['id'],
            'dataset_snapshot_id': s1_id,
            'git_sha': git_short_sha(ctx.repo_root),
        }

        py_exe = _resolve_bundle_python(ctx, need_openvino=True)
        script = ctx.repo_root / 'scripts' / 'train_trigger.py'
        cmd = [
            py_exe,
            str(script),
            '--export-only',
            '--checkpoint', str(ckpt_path),
            '--export-dir', str(export_dir),
            '--metrics-out', str(metrics_out),
            '--benchmark-runs', str(int(ctx.params.get('benchmark_runs', 50))),
            '--lineage-json', json.dumps(lineage, separators=(',', ':')),
        ]
        if note:
            cmd.extend(['--note', note])

        _run_subprocess_checked(
            cmd,
            cwd=ctx.repo_root,
            log_fn=ctx.log_fn,
            cancel_event=ctx.cancel_event,
        )

        merged = _read_json(metrics_out) or {}
        deployed_snap = ctx.store.get_latest(ctx.track, self.stage_id, pointer_name='deployed')
        deployed_metrics = (
            _read_json(Path(deployed_snap['artifact_dir']) / 'metrics.json')
            if deployed_snap is not None
            else None
        )
        eval_diff = _compute_trigger_eval_diff(
            merged,
            deployed_metrics,
            deployed_snapshot_id=deployed_snap['id'] if deployed_snap is not None else None,
        )
        _atomic_write_json(ctx.staging_dir / 'eval_diff.json', eval_diff)

        val_m = merged.get('val') if isinstance(merged.get('val'), dict) else {}
        test_m = merged.get('test') if isinstance(merged.get('test'), dict) else {}
        bench = merged.get('benchmark') if isinstance(merged.get('benchmark'), dict) else {}
        seq16_p50 = (bench.get('seq_16') or {}).get('p50_ms') if isinstance(bench.get('seq_16'), dict) else None
        seq48_p50 = (bench.get('seq_48') or {}).get('p50_ms') if isinstance(bench.get('seq_48'), dict) else None

        metrics: dict[str, Any] = {
            'gate_accuracy': val_m.get('val/gate_accuracy'),
            'val_loss': val_m.get('val/loss', merged.get('best_val_loss')),
            'train_loss': merged.get('best_train_loss'),
            'val_perplexity': val_m.get('val/perplexity', merged.get('best_val_ppl')),
            'train_perplexity': merged.get('best_train_ppl'),
            'action_f1': val_m.get('val/action_f1'),
            'accidental_f1': val_m.get('val/accidental_f1'),
            'boundary_fpr': val_m.get('val/boundary_fpr'),
            'traj_trigger_recall': val_m.get('val/traj_trigger_recall'),
            'traj_premature_rate': val_m.get('val/traj_premature_rate'),
            'test_gate_accuracy': test_m.get('test/gate_accuracy'),
            'test_action_f1': test_m.get('test/action_f1'),
            'test_loss': test_m.get('test/loss'),
            'test_perplexity': test_m.get('test/perplexity'),
            'train_rows': merged.get('train_rows'),
            'val_rows': merged.get('val_rows'),
            'test_rows': merged.get('test_rows'),
            'seq16_p50_ms': seq16_p50,
            'seq48_p50_ms': seq48_p50,
            'latency_summary': bench,
            'deployed_snapshot_id': deployed_snap['id'] if deployed_snap is not None else None,
        }
        return StageOutput(
            status='passed',
            metrics=metrics,
            note=note,
            config_hash=self.config_fingerprint(ctx.params),
            code_sha=git_short_sha(ctx.repo_root),
        )

    def validate(self, snapshot_dir: Path, output: StageOutput) -> dict[str, Any]:
        errors: list[str] = []
        trig_dir = snapshot_dir / 'exported' / 'trigger'
        for fname in ('trigger.onnx', 'trigger-tokenizer.json', 'meta.json'):
            if not (trig_dir / fname).is_file():
                errors.append(f'Missing exported trigger artifact: {fname}')
        return {'ok': len(errors) == 0, 'errors': errors, 'warnings': []}

    def on_commit(self, ctx: StageContext, snapshot: dict[str, Any]) -> None:
        """Register the immutable exported trigger directory in `model_versions`."""
        trig_dir = Path(snapshot['artifact_dir']) / 'exported' / 'trigger'
        if not trig_dir.is_dir():
            return
        card = read_model_card(trig_dir) or {}
        lineage = dict(card.get('lineage') or {})
        lineage.update({
            'track': ctx.track,
            'run_id': ctx.run_id,
            'stage_snapshot_id': snapshot['id'],
            'git_sha': snapshot.get('code_sha') or git_short_sha(ctx.repo_root),
        })
        card['lineage'] = lineage
        rec = ctx.store.register_model_version(
            'trigger',
            trig_dir,
            card,
            note=snapshot.get('note') or card.get('note') or '',
            version_label=snapshot.get('version_label') or card.get('version_label') or '',
            name=snapshot.get('name') or card.get('name') or '',
        )
        ctx.log_fn(f"Registered trigger model iteration: {rec['model_id']}")


# ---------------------------------------------------------------------------
# Stage 4: 04_deploy (Manual Gate)
# ---------------------------------------------------------------------------


class DeployTriggerStage(StageDef):
    """Pushes the exported trigger iteration to `voice-harness` and activates it on selected harnesses."""

    stage_id = '04_deploy'
    label = 'Deploy Trigger'
    order = 4
    upstream_ids = ('03_export_eval',)
    uses_gpu = False
    requires_agent = False
    manual_gate = True

    def param_schema(self) -> list[dict[str, Any]]:
        return [
            {
                'key': 'target_harnesses',
                'label': 'Activate on harness(es)',
                'type': 'select',
                'default': 'both',
                'options': ['both', 'agentic', 'pipeline'],
            },
            {'key': 'restart', 'label': 'Restart voice harness after deploy', 'type': 'bool', 'default': True},
        ]

    def code_dependency_files(self) -> tuple[Path, ...]:
        return (Path(__file__).resolve(),)

    def code_fingerprint(self) -> str:
        return _stage_code_fingerprint((DeployTriggerStage.run,), ())

    def config_fingerprint(self, params: dict[str, Any]) -> str:
        return hash_dict({
            'harness_url': str(params.get('harness_url') or '').strip().rstrip('/'),
            'local_releases_dir': str(params.get('local_releases_dir') or '').strip(),
            'target_harnesses': str(params.get('target_harnesses') or 'both'),
            'activate': bool(params.get('activate', True)),
            'restart': bool(params.get('restart', True)),
        })

    def check_staleness(self, store: StageStore, track: str, params: dict[str, Any]) -> dict[str, Any]:
        base = super().check_staleness(store, track, params)
        s3_snap = store.get_latest(track, '03_export_eval')
        if s3_snap is None:
            base['delta_count'] = 0
            base['delta_label'] = 'Waiting on Stage 3 (Export & Benchmark)'
            return base
        deployed_s3 = store.get_latest(track, '03_export_eval', pointer_name='deployed')
        if deployed_s3 is None or deployed_s3['id'] != s3_snap['id']:
            base['stale'] = True
            base['delta_count'] = 1
            base['delta_label'] = f"Candidate {s3_snap['id'][:5]} ready to deploy"
        else:
            base['delta_count'] = 0
            base['delta_label'] = f"Live ({deployed_s3['id'][:5]})"
        return base

    def run(self, ctx: StageContext) -> StageOutput:
        s3_snap = ctx.upstream_snapshots['03_export_eval']
        trig_dir = Path(s3_snap['artifact_dir']) / 'exported' / 'trigger'
        card = read_model_card(trig_dir) or {}
        version_label = str(ctx.params.get('model_version') or s3_snap.get('version_label') or card.get('version_label') or '').strip()
        release_name = str(ctx.params.get('model_name') or s3_snap.get('name') or card.get('name') or '').strip()
        if version_label and not card.get('version_label'):
            card['version_label'] = version_label
        if release_name and not card.get('name'):
            card['name'] = release_name
        model_id = str(card.get('model_id') or f"trigger_{s3_snap['id']}")
        target_sel = str(ctx.params.get('target_harnesses') or 'both').strip().lower()
        target_harnesses = ['agentic', 'pipeline'] if target_sel == 'both' else [target_sel]
        activate = bool(ctx.params.get('activate', True))
        restart = bool(ctx.params.get('restart', True))
        harness_url = str(ctx.params.get('harness_url') or '').strip().rstrip('/')
        local_releases_raw = str(ctx.params.get('local_releases_dir') or '').strip()

        if not harness_url and not local_releases_raw:
            raise ValueError('04_deploy requires either params["harness_url"] or params["local_releases_dir"]')

        if local_releases_raw:
            # Offline/local install directly through voice-harness `models/registry.py`.
            import importlib.util

            reg_path = ctx.voice_harness_root / 'models' / 'registry.py'
            spec = importlib.util.spec_from_file_location('_vh_models_registry', str(reg_path))
            assert spec is not None and spec.loader is not None
            reg = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(reg)

            releases_root = Path(local_releases_raw)
            tar_bytes = package_single_model_tar_gz(trig_dir)
            installed = reg.install_model_tar(
                'trigger',
                model_id,
                tar_bytes,
                card=card,
                releases_root=releases_root,
                root=ctx.voice_harness_root,
            )
            activations: dict[str, Any] = {}
            if activate:
                for hmode in target_harnesses:
                    activations[hmode] = reg.activate_models(
                        hmode,
                        {'trigger': model_id},
                        note=str(ctx.params.get('note') or card.get('note') or ''),
                        releases_root=releases_root,
                        root=ctx.voice_harness_root,
                    )
            deploy_resp = {
                'ok': True,
                'mode': 'local_releases',
                'model_id': installed['model_id'],
                'activations': activations,
                'restarting': False,
            }
            target_desc = str(releases_root)
        else:
            installed = push_model_to_harness(
                harness_url,
                'trigger',
                model_id,
                trig_dir,
                card=card,
                timeout=float(ctx.params.get('promote_timeout_sec', 120.0)),
            )
            activations = {}
            restarting = False
            if activate:
                for idx, hmode in enumerate(target_harnesses):
                    do_restart = restart and (idx == len(target_harnesses) - 1)
                    act_url = f'{harness_url}/api/models/activate'
                    req = urllib.request.Request(
                        act_url,
                        data=json.dumps({
                            'harness_mode': hmode,
                            'slots': {'trigger': model_id},
                            'note': str(ctx.params.get('note') or card.get('note') or ''),
                            'version_label': version_label,
                            'release_name': release_name,
                            'restart': do_restart,
                        }).encode('utf-8'),
                        method='POST',
                        headers={'Content-Type': 'application/json', 'Accept': 'application/json'},
                    )
                    with urllib.request.urlopen(req, timeout=30.0) as resp:
                        act_resp = json.loads(resp.read().decode('utf-8'))
                    if not isinstance(act_resp, dict) or not act_resp.get('ok'):
                        raise RuntimeError(f'Failed to activate trigger {model_id} on {hmode}: {act_resp!r}')
                    activations[hmode] = act_resp
                    restarting = restarting or bool(act_resp.get('restarting', False))
            deploy_resp = {
                'ok': True,
                'model_id': model_id,
                'installed': installed,
                'activations': activations,
                'restarting': restarting,
            }
            target_desc = harness_url

        _atomic_write_json(
            ctx.staging_dir / 'deploy_record.json',
            {
                'model_id': model_id,
                'export_snapshot_id': s3_snap['id'],
                'target_harnesses': target_harnesses,
                'target': target_desc,
                'activate': activate,
                'restart': restart,
                'response': deploy_resp,
                'deployed_at': utc_now_iso(),
            },
        )
        ctx.store.set_pointer(ctx.track, '03_export_eval', s3_snap['id'], pointer_name='deployed')
        return StageOutput(
            status='passed',
            metrics={
                'model_id': model_id,
                'release_id': model_id,
                'active_release': model_id,
                'export_snapshot_id': s3_snap['id'],
                'target_harnesses': ','.join(target_harnesses),
                'restarting': bool(deploy_resp.get('restarting', False)),
            },
            note=str(ctx.params.get('note') or ''),
            config_hash=self.config_fingerprint(ctx.params),
            code_sha=git_short_sha(ctx.repo_root),
        )

    def validate(self, snapshot_dir: Path, output: StageOutput) -> dict[str, Any]:
        errors: list[str] = []
        rec = _read_json(snapshot_dir / 'deploy_record.json')
        if rec is None:
            errors.append('deploy_record.json missing or invalid')
        elif not (rec.get('response') or {}).get('ok'):
            errors.append('deploy_record.json indicates deploy failed')
        return {'ok': len(errors) == 0, 'errors': errors, 'warnings': []}

    def on_commit(self, ctx: StageContext, snapshot: dict[str, Any]) -> None:
        ctx.store.set_pointer(ctx.track, self.stage_id, snapshot['id'], pointer_name='deployed')


def build_trigger_track() -> TrackDef:
    """Build the 4-stage `trigger` (Model 1 Streaming Trigger Gate) pipeline track."""
    return TrackDef(
        track_id='trigger',
        label='Trigger Gate (Model 1)',
        stages=(
            TriggerDatasetStage(),
            TrainTriggerStage(),
            ExportTriggerStage(),
            DeployTriggerStage(),
        ),
    )
