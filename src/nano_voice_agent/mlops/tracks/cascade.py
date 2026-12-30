"""4-stage `cascade` (3-Stage Cascade: 32M Entity + Reranker + 32M Action) MLOps pipeline track.

Consumes the exact same curated `dataset_bundle.pt` produced by the `agentic` track's
`03_dataset_build` stage so both architectures train and evaluate on identical house data.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
from typing import Any

from nano_voice_agent.config import CASCADE_EXPORT_DIR, DATA_DIR
from nano_voice_agent.mlops.engine import StageContext, StageDef, StageOutput, TrackDef
from nano_voice_agent.mlops.gpu_env import resolve_export_python
from nano_voice_agent.mlops.store import StageStore, hash_dict, utc_now_iso
from nano_voice_agent.mlops.tracks.agentic import (
    _atomic_write_json,
    _read_json,
    _resolve_repo_root,
    _run_gpu_script,
    _run_subprocess_checked,
    _stage_code_fingerprint,
)


def _resolve_agentic_dataset_bundle(ctx: StageContext) -> tuple[Path, str | None]:
    """Locate the shared `dataset_bundle.pt` from explicit params, `agentic/03_dataset_build`, or demo default."""
    explicit = str(ctx.params.get('dataset_bundle') or '').strip()
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = ctx.repo_root / p
        if not p.is_file():
            raise FileNotFoundError(f'Explicit dataset_bundle not found: {p}')
        return p, None

    agentic_snap = ctx.store.get_latest('agentic', '03_dataset_build')
    if agentic_snap is not None:
        candidate = Path(agentic_snap['artifact_dir']) / 'dataset_bundle.pt'
        if candidate.is_file():
            return candidate, str(agentic_snap['id'])

    fallback = ctx.repo_root / DATA_DIR / 'datasets' / 'demo_agentic_compressed.pt'
    if fallback.is_file():
        return fallback, None

    raise FileNotFoundError(
        'No shared dataset_bundle.pt found. Run agentic 03_dataset_build first or pass dataset_bundle.'
    )


class CascadePrepareDataStage(StageDef):
    """Derives exact-house Cascade Stage 2 & Stage 3 datasets from `agentic`'s shared `dataset_bundle.pt`."""

    stage_id = '01_prepare_cascade_data'
    label = 'Cascade Data Prep'
    order = 1
    upstream_ids = ()
    uses_gpu = False
    requires_agent = False
    manual_gate = False

    def param_schema(self) -> list[dict[str, Any]]:
        return [
            {
                'key': 'dataset_bundle',
                'label': 'Shared dataset_bundle.pt override',
                'type': 'str',
                'default': '',
                'help': 'Optional path to dataset_bundle.pt; defaults to latest agentic/03_dataset_build snapshot.',
            },
        ]

    def code_dependency_files(self) -> tuple[Path, ...]:
        root = _resolve_repo_root()
        return (
            Path(__file__).resolve(),
            root / 'src' / 'nano_voice_agent' / 'training' / 'cascade' / 'data.py',
        )

    def code_fingerprint(self) -> str:
        return _stage_code_fingerprint((CascadePrepareDataStage.run,), self.code_dependency_files()[1:])

    def config_fingerprint(self, params: dict[str, Any]) -> str:
        return hash_dict({'dataset_bundle': str(params.get('dataset_bundle') or '')})

    def run(self, ctx: StageContext) -> StageOutput:
        # Import lazily so initializing the pipeline engine in a lightweight HTTP server never loads PyTorch.
        from nano_voice_agent.training.cascade.data import load_or_build_cascade_bundle, summarize_cascade_bundle

        bundle_path, agentic_snap_id = _resolve_agentic_dataset_bundle(ctx)
        ctx.log_fn(f'Deriving Cascade datasets from {bundle_path}')
        cache_out = ctx.staging_dir / 'cascade_dataset_bundle.pt'
        bundle, _ = load_or_build_cascade_bundle(bundle_path, cache_path=cache_out, force_rebuild=True)
        summary = summarize_cascade_bundle(bundle)
        manifest = {
            'source_dataset_bundle': str(bundle_path),
            'agentic_dataset_snapshot_id': agentic_snap_id,
            'created_at': utc_now_iso(),
            'summary': summary,
        }
        _atomic_write_json(ctx.staging_dir / 'manifest.json', manifest)
        return StageOutput(
            metrics=summary,
            validation={'ok': summary['train_entity']['total'] > 0 and summary['train_action']['total'] > 0, 'errors': [], 'warnings': []},
            note=f"Derived {summary['train_entity']['total']} entity + {summary['train_action']['total']} action rows",
        )


class CascadeTrainStage(StageDef):
    """Trains 32M Stage 2 bi-encoder + 32M top-K reranker + 32M Stage 3 ActionSelector on Radeon/CUDA GPU."""

    stage_id = '02_train_cascade'
    label = 'Train Cascade Models'
    order = 2
    upstream_ids = ('01_prepare_cascade_data',)
    uses_gpu = True
    requires_agent = False
    manual_gate = False

    def param_schema(self) -> list[dict[str, Any]]:
        return [
            {'key': 'entity_epochs', 'label': 'Bi-encoder epochs', 'type': 'int', 'default': 18, 'min': 1, 'max': 40},
            {'key': 'reranker_epochs', 'label': 'Reranker epochs', 'type': 'int', 'default': 12, 'min': 1, 'max': 30},
            {'key': 'action_epochs', 'label': 'ActionSelector epochs', 'type': 'int', 'default': 14, 'min': 1, 'max': 30},
            {'key': 'seed', 'label': 'Random seed', 'type': 'int', 'default': 42, 'min': 0, 'max': 999999},
        ]

    def code_dependency_files(self) -> tuple[Path, ...]:
        root = _resolve_repo_root()
        return (
            Path(__file__).resolve(),
            root / 'src' / 'nano_voice_agent' / 'training' / 'cascade' / 'models.py',
            root / 'src' / 'nano_voice_agent' / 'training' / 'cascade' / 'train.py',
        )

    def code_fingerprint(self) -> str:
        return _stage_code_fingerprint((CascadeTrainStage.run,), self.code_dependency_files()[1:])

    def config_fingerprint(self, params: dict[str, Any]) -> str:
        return hash_dict({
            'entity_epochs': int(params.get('entity_epochs', 18)),
            'reranker_epochs': int(params.get('reranker_epochs', 12)),
            'action_epochs': int(params.get('action_epochs', 14)),
            'seed': int(params.get('seed', 42)),
        })

    def run(self, ctx: StageContext) -> StageOutput:
        data_snap = ctx.upstream_snapshots['01_prepare_cascade_data']
        manifest = _read_json(Path(data_snap['artifact_dir']) / 'manifest.json') or {}
        source_bundle = Path(str(manifest.get('source_dataset_bundle') or ''))
        if not source_bundle.is_file():
            raise FileNotFoundError(f'Source dataset bundle missing: {source_bundle}')

        train_script = ctx.repo_root / 'src' / 'nano_voice_agent' / 'training' / 'cascade' / 'train.py'
        args = [
            '--dataset', str(source_bundle),
            '--out-dir', str(ctx.staging_dir),
            '--stage', 'all',
            '--entity-epochs', str(int(ctx.params.get('entity_epochs', 18))),
            '--reranker-epochs', str(int(ctx.params.get('reranker_epochs', 12))),
            '--action-epochs', str(int(ctx.params.get('action_epochs', 14))),
            '--seed', str(int(ctx.params.get('seed', 42))),
        ]
        _run_gpu_script(ctx, train_script, args, label='cascade_train')
        summary = _read_json(ctx.staging_dir / 'cascade_train_summary.json') or {}

        missing = [
            name
            for name in ('cascade_entity.pt', 'cascade_entity_reranker.pt', 'cascade_action.pt')
            if not (ctx.staging_dir / name).is_file()
        ]
        return StageOutput(
            metrics=summary,
            validation={'ok': not missing, 'errors': [f'Missing {m}' for m in missing], 'warnings': []},
            note='Trained 32M Cascade entity bi-encoder, reranker, and action selector.',
        )


class CascadeExportEvalStage(StageDef):
    """Exports Cascade checkpoints to OpenVINO-verified ONNX and runs closed-loop `CascadeEnv` test eval."""

    stage_id = '03_export_eval'
    label = 'Export ONNX & Closed-Loop Eval'
    order = 3
    upstream_ids = ('01_prepare_cascade_data', '02_train_cascade')
    uses_gpu = False
    requires_agent = False
    manual_gate = False

    def param_schema(self) -> list[dict[str, Any]]:
        return [
            {'key': 'benchmark_runs', 'label': 'OpenVINO benchmark runs', 'type': 'int', 'default': 20, 'min': 0, 'max': 100},
            {'key': 'threads', 'label': 'OpenVINO CPU threads', 'type': 'int', 'default': 4, 'min': 1, 'max': 16},
            {'key': 'speak_dir', 'label': 'Shared speak_state ONNX dir', 'type': 'str', 'default': ''},
        ]

    def code_dependency_files(self) -> tuple[Path, ...]:
        root = _resolve_repo_root()
        return (
            Path(__file__).resolve(),
            root / 'src' / 'nano_voice_agent' / 'training' / 'cascade' / 'export.py',
        )

    def code_fingerprint(self) -> str:
        return _stage_code_fingerprint((CascadeExportEvalStage.run,), self.code_dependency_files()[1:])

    def config_fingerprint(self, params: dict[str, Any]) -> str:
        return hash_dict({
            'benchmark_runs': int(params.get('benchmark_runs', 20)),
            'threads': int(params.get('threads', 4)),
            'speak_dir': str(params.get('speak_dir') or ''),
        })

    def run(self, ctx: StageContext) -> StageOutput:
        data_snap = ctx.upstream_snapshots['01_prepare_cascade_data']
        train_snap = ctx.upstream_snapshots['02_train_cascade']
        manifest = _read_json(Path(data_snap['artifact_dir']) / 'manifest.json') or {}
        source_bundle = Path(str(manifest.get('source_dataset_bundle') or ''))

        speak_dir_raw = str(ctx.params.get('speak_dir') or '').strip()
        speak_dir = Path(speak_dir_raw) if speak_dir_raw else (ctx.repo_root / 'data' / 'exported' / 'agentic' / 'speak_state')

        export_py = resolve_export_python()
        export_script = ctx.repo_root / 'src' / 'nano_voice_agent' / 'training' / 'cascade' / 'export.py'
        cmd = [
            str(export_py),
            str(export_script),
            '--ckpt-dir', str(train_snap['artifact_dir']),
            '--out-root', str(ctx.staging_dir),
            '--benchmark-runs', str(int(ctx.params.get('benchmark_runs', 20))),
            '--threads', str(int(ctx.params.get('threads', 4))),
        ]
        if source_bundle.is_file() and speak_dir.is_dir():
            cmd.extend(['--dataset', str(source_bundle), '--speak-dir', str(speak_dir)])

        _run_subprocess_checked(ctx, cmd, cwd=ctx.repo_root, label='cascade_export_eval')
        summary = _read_json(ctx.staging_dir / 'cascade_export_summary.json') or {}

        required = (
            ctx.staging_dir / 'entity' / 'entity.onnx',
            ctx.staging_dir / 'entity' / 'entity_reranker.onnx',
            ctx.staging_dir / 'entity' / 'meta.json',
            ctx.staging_dir / 'action' / 'action.onnx',
            ctx.staging_dir / 'action' / 'meta.json',
        )
        missing = [str(p.relative_to(ctx.staging_dir)) for p in required if not p.is_file()]
        return StageOutput(
            metrics=summary,
            validation={'ok': not missing, 'errors': [f'Missing {m}' for m in missing], 'warnings': []},
            note='Exported OpenVINO-verified Cascade ONNX bundle and ran closed-loop eval.',
        )


class CascadeDeployStage(StageDef):
    """Manual promotion gate copying validated Cascade ONNX models into `data/exported/cascade/`."""

    stage_id = '04_deploy'
    label = 'Promote Cascade Bundle'
    order = 4
    upstream_ids = ('03_export_eval',)
    uses_gpu = False
    requires_agent = False
    manual_gate = True

    def code_dependency_files(self) -> tuple[Path, ...]:
        return (Path(__file__).resolve(),)

    def code_fingerprint(self) -> str:
        return _stage_code_fingerprint((CascadeDeployStage.run,), ())

    def run(self, ctx: StageContext) -> StageOutput:
        export_snap = ctx.upstream_snapshots['03_export_eval']
        src_root = Path(export_snap['artifact_dir'])
        dest_root = ctx.repo_root / 'data' / 'exported' / 'cascade'

        promoted: list[str] = []
        for slot in ('entity', 'action'):
            src = src_root / slot
            if not src.is_dir():
                continue
            dst = dest_root / slot
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
            promoted.append(slot)

        receipt = {
            'promoted_at': utc_now_iso(),
            'source_snapshot': export_snap['id'],
            'dest_root': str(dest_root),
            'slots': promoted,
        }
        _atomic_write_json(ctx.staging_dir / 'deploy_receipt.json', receipt)
        return StageOutput(
            metrics=receipt,
            validation={'ok': set(promoted) == {'entity', 'action'}, 'errors': [], 'warnings': []},
            note=f'Promoted Cascade slots ({", ".join(promoted)}) into {dest_root}',
        )


def build_cascade_track() -> TrackDef:
    """Build the 4-stage `cascade` (3-Stage Cascade) MLOps pipeline track."""
    return TrackDef(
        track_id='cascade',
        label='3-Stage Cascade',
        stages=(
            CascadePrepareDataStage(),
            CascadeTrainStage(),
            CascadeExportEvalStage(),
            CascadeDeployStage(),
        ),
    )
