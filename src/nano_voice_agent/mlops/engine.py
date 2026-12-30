"""Track-agnostic DAG pipeline engine, staleness inspection, and background run executor."""

from __future__ import annotations

import shutil
import threading
import traceback
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from nano_voice_agent.mlops.store import (
    StageStore,
    git_short_sha,
    hash_dict,
    normalize_version_label,
    utc_now_iso,
)


@dataclass
class StageContext:
    """Execution context passed into `StageDef.run()`."""

    store: StageStore
    track: str
    stage_id: str
    run_id: str
    upstream_snapshots: dict[str, dict[str, Any]]
    staging_dir: Path
    params: dict[str, Any]
    training_service: Any | None
    repo_root: Path
    voice_harness_root: Path
    log_fn: Callable[[str], None]
    cancel_event: threading.Event
    set_active_job: Callable[[str | None], None]


@dataclass
class StageOutput:
    """Result returned by `StageDef.run()` before validation and snapshot commit."""

    metrics: dict[str, Any] = field(default_factory=dict)
    validation: dict[str, Any] | None = None
    status: str = 'passed'  # 'passed' | 'failed' | 'awaiting_agent'
    note: str = ''
    version_label: str = ''
    name: str = ''
    config_hash: str = ''
    code_sha: str = ''
    code_fingerprint: str = ''
    params: dict[str, Any] | None = None
    pending_agent_payload: dict[str, Any] | None = None


class StageDef(ABC):
    """Abstract base class defining a single stage node in a pipeline track DAG."""

    stage_id: str
    label: str
    order: int
    upstream_ids: tuple[str, ...] = ()
    uses_gpu: bool = False
    requires_agent: bool = False
    manual_gate: bool = False

    def param_schema(self) -> list[dict[str, Any]]:
        """Return UI-editable launch parameter definitions for this stage."""
        return []

    def code_fingerprint(self) -> str:
        """Return a deterministic content hash covering this stage's implementation and approach."""
        return ''

    def code_dependency_files(self) -> tuple[Path, ...]:
        """Return repo files whose commits affect this stage's outputs (for git history inspection)."""
        return ()

    def config_fingerprint(self, params: dict[str, Any]) -> str:
        """Compute the config hash for this stage given run parameters."""
        return hash_dict(params)

    def check_staleness(
        self,
        store: StageStore,
        track: str,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        """Derive staleness by comparing this stage's latest snapshot against upstreams, config, and code."""
        cfg_hash = self.config_fingerprint(params)
        cur_code_fp = self.code_fingerprint()
        current = store.get_latest(track, self.stage_id)

        upstream_latest: dict[str, str | None] = {}
        for upstream_id in self.upstream_ids:
            u_snap = store.get_latest(track, upstream_id)
            upstream_latest[upstream_id] = u_snap['id'] if u_snap is not None else None

        reasons: list[str] = []
        code_changed = False
        all_samples_stale = False
        if current is None:
            reasons.append('no snapshot yet')
        else:
            recorded_refs = current.get('upstream_refs') or {}
            for upstream_id, latest_id in upstream_latest.items():
                recorded_id = recorded_refs.get(upstream_id)
                if latest_id is None:
                    reasons.append(f'upstream {upstream_id} has no snapshot')
                elif recorded_id != latest_id:
                    reasons.append(
                        f'upstream {upstream_id} advanced ({recorded_id or "none"} -> {latest_id})'
                    )
            if current.get('config_hash') != cfg_hash:
                old_cfg = str(current.get('config_hash') or '')[:8]
                reasons.append(f'config changed ({old_cfg} -> {cfg_hash[:8]})')

            # Detect per-stage code/approach changes (backfilling legacy snapshots once on migration).
            if cur_code_fp:
                recorded_fp = str(current.get('code_fingerprint') or '')
                if not recorded_fp:
                    store.stamp_missing_code_fingerprint(track, self.stage_id, cur_code_fp)
                    recorded_fp = cur_code_fp
                if recorded_fp != cur_code_fp:
                    code_changed = True
                    all_samples_stale = True
                    reasons.append(f'code/approach changed ({recorded_fp[:8]} -> {cur_code_fp[:8]})')

        return {
            'stale': bool(reasons),
            'reasons': reasons,
            'code_changed': code_changed,
            'all_samples_stale': all_samples_stale,
            'code_fingerprint': cur_code_fp,
            'delta_count': None,
            'delta_label': '; '.join(reasons) if reasons else 'up to date',
            'upstream_latest': upstream_latest,
            'current_snapshot_id': current['id'] if current is not None else None,
            'config_hash': cfg_hash,
        }

    @abstractmethod
    def run(self, ctx: StageContext) -> StageOutput:
        """Execute this stage, writing any artifacts into `ctx.staging_dir`."""

    def validate(self, snapshot_dir: Path, output: StageOutput) -> dict[str, Any]:
        """Validate stage artifacts before commit; defaults to `output.validation` or status check."""
        return output.validation or {
            'ok': output.status == 'passed',
            'errors': [],
            'warnings': [],
        }

    def on_commit(self, ctx: StageContext, snapshot: dict[str, Any]) -> None:
        """Optional post-commit hook run once `snapshot` is finalized at its immutable `artifact_dir`."""
        return


@dataclass
class TrackDef:
    """Ordered collection of `StageDef` nodes representing one pipeline track."""

    track_id: str
    label: str
    stages: tuple[StageDef, ...]

    def __post_init__(self) -> None:
        self.stages = tuple(sorted(self.stages, key=lambda s: s.order))


def format_status_markdown(status_dict: dict[str, Any]) -> str:
    """Render a `PipelineEngine.status()` dict as concise GitHub-flavored Markdown."""
    track_id = status_dict.get('track_id', 'unknown')
    label = status_dict.get('label', track_id)
    lines: list[str] = [f'# Pipeline Status: {label} (`{track_id}`)', '']

    # High-level runtime state summary.
    checked_at = status_dict.get('checked_at', '')
    active_run = status_dict.get('active_run')
    gpu_lock = status_dict.get('gpu_lock')
    pending_runs = status_dict.get('pending_agent_runs') or []

    summary_parts: list[str] = []
    if checked_at:
        summary_parts.append(f'Checked: `{checked_at}`')
    if active_run:
        summary_parts.append(
            f"Active run: `{active_run['run_id']}` (stage `{active_run.get('current_stage')}`)"
        )
    else:
        summary_parts.append('Active run: none')
    if gpu_lock:
        summary_parts.append(f"GPU lock: `{gpu_lock.get('job_id')}`")
    else:
        summary_parts.append('GPU lock: idle')
    if pending_runs:
        summary_parts.append(f'Pending agent runs: {len(pending_runs)}')
    lines.append(' | '.join(summary_parts))
    lines.append('')

    # Stage table with latest snapshot, staleness, and execution flags.
    lines.append('| # | Stage | Latest Snapshot | Deployed | Staleness | Snaps | Flags |')
    lines.append('|---|-------|-----------------|----------|-----------|-------|-------|')
    for st in status_dict.get('stages') or []:
        latest = st.get('latest')
        deployed = st.get('deployed')
        staleness = st.get('staleness') or {}
        latest_cell = f"`{latest['id']}` ({latest['status']})" if latest else '_none_'
        deployed_cell = f"`{deployed['id']}`" if deployed else '-'
        if staleness.get('stale'):
            delta = staleness.get('delta_label') or 'stale'
            stale_cell = f'STALE: {delta}'
        else:
            stale_cell = 'fresh'
        flags = []
        if st.get('uses_gpu'):
            flags.append('GPU')
        if st.get('requires_agent'):
            flags.append('Agent')
        if st.get('manual_gate'):
            flags.append('Manual')
        flags_cell = ', '.join(flags) if flags else '-'
        lines.append(
            f"| {st.get('order')} | `{st.get('stage_id')}` ({st.get('label')}) "
            f"| {latest_cell} | {deployed_cell} | {stale_cell} "
            f"| {st.get('snapshot_count', 0)} | {flags_cell} |"
        )
    lines.append('')

    # Pending agent runs awaiting resumption.
    if pending_runs:
        lines.append('## Pending Agent Runs')
        for run in pending_runs:
            lines.append(
                f"- `{run['run_id']}` paused at `{run.get('current_stage')}` "
                f"(slice `{run['from_stage']}` -> `{run['to_stage']}`)"
            )
        lines.append('')

    # Recommended next actions.
    actions = status_dict.get('recommended_actions') or []
    if actions:
        lines.append('## Recommended Actions')
        for action in actions:
            lines.append(f'- {action}')
        lines.append('')

    # Recent run history.
    recent_runs = status_dict.get('recent_runs') or []
    if recent_runs:
        lines.append('## Recent Runs')
        lines.append('| Run ID | Slice | Status | Stage | Created |')
        lines.append('|--------|-------|--------|-------|---------|')
        for run in recent_runs[:5]:
            lines.append(
                f"| `{run['run_id']}` | `{run['from_stage']}` -> `{run['to_stage']}` "
                f"| `{run['status']}` | `{run.get('current_stage') or '-'}` | `{run['created_at']}` |"
            )

    return '\n'.join(lines).rstrip() + '\n'


class PipelineEngine:
    """Orchestrates track registration, staleness reporting, and DAG execution over `StageStore`."""

    def __init__(
        self,
        store: StageStore | None = None,
        *,
        training_service: Any | None = None,
        repo_root: Path | None = None,
        voice_harness_root: Path | None = None,
    ) -> None:
        self.store = store if store is not None else StageStore()
        self.training_service = training_service
        self.repo_root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
        self.voice_harness_root = (
            Path(voice_harness_root) if voice_harness_root is not None else (self.repo_root.parent / 'voice-harness')
        )
        self._tracks: dict[str, TrackDef] = {}
        self._lock = threading.RLock()
        self._threads: dict[str, threading.Thread] = {}
        self._cancel_events: dict[str, threading.Event] = {}

    def register_track(self, track_def: TrackDef) -> None:
        """Register a pipeline track definition by its `track_id`."""
        with self._lock:
            self._tracks[track_def.track_id] = track_def

    def list_tracks(self) -> list[dict[str, Any]]:
        """Return metadata summaries for all registered tracks and their stages."""
        with self._lock:
            tracks = list(self._tracks.values())
        return [
            {
                'track_id': t.track_id,
                'label': t.label,
                'stages': [
                    {
                        'stage_id': s.stage_id,
                        'label': s.label,
                        'order': s.order,
                        'upstream_ids': list(s.upstream_ids),
                        'uses_gpu': bool(s.uses_gpu),
                        'requires_agent': bool(s.requires_agent),
                        'manual_gate': bool(s.manual_gate),
                    }
                    for s in t.stages
                ],
            }
            for t in tracks
        ]

    def get_track(self, track_id: str) -> TrackDef:
        """Return the registered `TrackDef` for `track_id` or raise `KeyError`."""
        with self._lock:
            if track_id not in self._tracks:
                raise KeyError(f'Unknown pipeline track: {track_id!r}')
            return self._tracks[track_id]

    def status(
        self,
        track_id: str = 'agentic',
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Compute complete stage staleness, run history, GPU lock state, and recommended actions."""
        track = self.get_track(track_id)
        effective_params = dict(params or {})

        # Inspect every stage in DAG order.
        stage_entries: list[dict[str, Any]] = []
        for stage in track.stages:
            latest = self.store.get_latest(track_id, stage.stage_id, pointer_name='latest')
            deployed = self.store.get_latest(track_id, stage.stage_id, pointer_name='deployed')
            staleness = stage.check_staleness(self.store, track_id, effective_params)
            snap_count = self.store.count_snapshots(track_id, stage.stage_id)
            schema = stage.param_schema()
            stage_entries.append(
                {
                    'stage_id': stage.stage_id,
                    'label': stage.label,
                    'order': stage.order,
                    'upstream_ids': list(stage.upstream_ids),
                    'uses_gpu': bool(stage.uses_gpu),
                    'requires_agent': bool(stage.requires_agent),
                    'manual_gate': bool(stage.manual_gate),
                    'param_schema': schema,
                    'default_params': {p['key']: p.get('default') for p in schema if isinstance(p, dict) and 'key' in p},
                    'latest': latest,
                    'deployed': deployed,
                    'staleness': staleness,
                    'snapshot_count': snap_count,
                }
            )

        # Gather active run, recent runs, pending agent runs, and optional GPU lock telemetry.
        recent_runs = self.store.list_runs(track=track_id, limit=10)
        active_run = next((r for r in recent_runs if r['status'] == 'running'), None)
        pending_agent_runs = self.store.list_pending_agent_runs(track=track_id)

        gpu_lock: dict[str, Any] | None = None
        if self.training_service is not None and hasattr(self.training_service, 'get_gpu_lock'):
            try:
                gpu_lock = self.training_service.get_gpu_lock()
            except Exception:
                gpu_lock = None

        # Derive prioritized, human-readable recommended next actions.
        recommended_actions: list[str] = []
        if active_run is not None:
            recommended_actions.append(
                f"Monitor active run {active_run['run_id']} currently at stage {active_run.get('current_stage')}."
            )
        for pending in pending_agent_runs:
            recommended_actions.append(
                f"Resume paused run {pending['run_id']} after completing agent stage {pending.get('current_stage')}."
            )
        if gpu_lock is not None:
            recommended_actions.append(
                f"Wait for active GPU job {gpu_lock.get('job_id')} to finish before starting GPU stages."
            )

        stale_auto = [s for s in stage_entries if not s['manual_gate'] and s['staleness']['stale']]
        if stale_auto and active_run is None:
            first = stale_auto[0]
            note = ' (requires agent)' if first['requires_agent'] else ''
            recommended_actions.append(
                f"Trigger track '{track_id}' from {first['stage_id']} ({first['label']}){note}: "
                f"{first['staleness']['delta_label']}."
            )

        # Surface manual-gate promotion only when its upstreams are already fresh and available.
        stage_by_id = {s['stage_id']: s for s in stage_entries}
        for entry in stage_entries:
            if not entry['manual_gate'] or not entry['staleness']['stale']:
                continue
            upstreams_ready = all(
                stage_by_id[u]['latest'] is not None and not stage_by_id[u]['staleness']['stale']
                for u in entry['upstream_ids']
                if u in stage_by_id
            )
            if upstreams_ready:
                recommended_actions.append(
                    f"Manual gate ready: explicitly trigger {entry['stage_id']} ({entry['label']}) when ready to deploy."
                )

        if not recommended_actions:
            recommended_actions.append('Pipeline is up to date; no action needed.')

        return {
            'track_id': track.track_id,
            'label': track.label,
            'checked_at': utc_now_iso(),
            'stages': stage_entries,
            'active_run': active_run,
            'recent_runs': recent_runs,
            'pending_agent_runs': pending_agent_runs,
            'gpu_lock': gpu_lock,
            'recommended_actions': recommended_actions,
        }

    def _resolve_stage_slice(
        self,
        track: TrackDef,
        from_stage: str | None,
        to_stage: str | None,
    ) -> tuple[StageDef, ...]:
        """Resolve ordered stage slice, defaulting `to_stage` to stop before any manual gate."""
        if not track.stages:
            raise ValueError(f'Track {track.track_id!r} defines no stages')

        stage_ids = [s.stage_id for s in track.stages]
        if from_stage is None:
            start_idx = 0
        else:
            if from_stage not in stage_ids:
                raise ValueError(f'Unknown from_stage {from_stage!r} for track {track.track_id!r}')
            start_idx = stage_ids.index(from_stage)

        if to_stage is not None:
            if to_stage not in stage_ids:
                raise ValueError(f'Unknown to_stage {to_stage!r} for track {track.track_id!r}')
            end_idx = stage_ids.index(to_stage)
            if end_idx < start_idx:
                raise ValueError(f'to_stage {to_stage!r} comes before from_stage {from_stage!r}')
        else:
            # Stop right before the first manual gate unless starting directly on that manual gate.
            scan_start = start_idx + 1 if track.stages[start_idx].manual_gate else start_idx
            gate_idx = next(
                (i for i in range(scan_start, len(track.stages)) if track.stages[i].manual_gate),
                None,
            )
            if gate_idx is not None:
                if gate_idx == start_idx:
                    raise ValueError(
                        f'Stage {track.stages[start_idx].stage_id!r} is a manual gate; '
                        f'pass from_stage or to_stage explicitly to run it.'
                    )
                end_idx = gate_idx - 1
            else:
                end_idx = len(track.stages) - 1

        return track.stages[start_idx : end_idx + 1]

    def _assert_no_active_run(self, track_id: str) -> None:
        """Raise `RuntimeError` if another run on `track_id` is currently active."""
        for run in self.store.list_runs(track=track_id, limit=20):
            if run['status'] == 'running':
                raise RuntimeError(
                    f"Track {track_id!r} already has an active run {run['run_id']!r} "
                    f"(stage={run.get('current_stage')!r}). Stop it or wait for completion first."
                )

    def trigger(
        self,
        track_id: str = 'agentic',
        from_stage: str | None = None,
        to_stage: str | None = None,
        *,
        pinned_inputs: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        background: bool = True,
    ) -> dict[str, Any]:
        """Start a pipeline run over `[from_stage .. to_stage]` in the background or synchronously."""
        track = self.get_track(track_id)
        stage_slice = self._resolve_stage_slice(track, from_stage, to_stage)

        with self._lock:
            self._assert_no_active_run(track_id)
            run = self.store.create_run(
                track_id,
                stage_slice[0].stage_id,
                stage_slice[-1].stage_id,
                params=params,
                pinned_inputs=pinned_inputs,
            )
            run_id = run['run_id']
            cancel_event = threading.Event()
            self._cancel_events[run_id] = cancel_event

            if background:
                thread = threading.Thread(
                    target=self._execute_run,
                    args=(run_id, track, stage_slice, cancel_event),
                    name=f'pipeline-{run_id}',
                    daemon=True,
                )
                self._threads[run_id] = thread
                thread.start()
                return run

        # Synchronous execution path (used by CLI --sync and tests).
        self._execute_run(run_id, track, stage_slice, cancel_event)
        final_run = self.store.get_run(run_id)
        assert final_run is not None
        return final_run

    def resume_after_stage(
        self,
        run_id: str,
        completed_stage_id: str,
        snapshot_id: str,
        *,
        background: bool = True,
    ) -> dict[str, Any]:
        """Resume a paused `awaiting_agent` run after an agent commits `snapshot_id` for `completed_stage_id`."""
        run = self.store.get_run(run_id)
        if run is None:
            raise ValueError(f'Unknown run_id: {run_id!r}')
        if run['status'] != 'awaiting_agent':
            raise RuntimeError(f"Run {run_id!r} is in status {run['status']!r}, expected 'awaiting_agent'")

        snapshot = self.store.get_snapshot(snapshot_id)
        if snapshot is None:
            raise ValueError(f'Unknown snapshot_id: {snapshot_id!r}')
        if snapshot['track'] != run['track'] or snapshot['stage_id'] != completed_stage_id:
            raise ValueError(
                f"Snapshot {snapshot_id!r} belongs to ({snapshot['track']}, {snapshot['stage_id']}), "
                f"not ({run['track']}, {completed_stage_id})"
            )

        track = self.get_track(run['track'])
        stage_ids = [s.stage_id for s in track.stages]
        if completed_stage_id not in stage_ids:
            raise ValueError(f'Unknown stage {completed_stage_id!r} in track {track.track_id!r}')
        if run['to_stage'] not in stage_ids:
            raise ValueError(f"Unknown to_stage {run['to_stage']!r} in track {track.track_id!r}")

        completed_idx = stage_ids.index(completed_stage_id)
        end_idx = stage_ids.index(run['to_stage'])
        remaining = track.stages[completed_idx + 1 : end_idx + 1]

        pinned_inputs = dict(run['pinned_inputs'])
        pinned_inputs[completed_stage_id] = snapshot_id
        stage_results = dict(run['stage_results'])
        stage_results[completed_stage_id] = {
            'status': snapshot['status'],
            'snapshot_id': snapshot_id,
            'metrics': snapshot['metrics'],
            'validation': snapshot['validation'],
        }

        # Halt if the agent-committed snapshot itself failed validation.
        if snapshot['status'] != 'passed':
            return self.store.update_run(
                run_id,
                status='failed',
                current_stage=completed_stage_id,
                pinned_inputs=pinned_inputs,
                stage_results=stage_results,
                error=f'Agent stage {completed_stage_id} committed snapshot {snapshot_id} with status={snapshot["status"]}',
                finished_at=utc_now_iso(),
            )

        # Complete immediately if no downstream stages remain in the run's target slice.
        if not remaining:
            self._append_log(Path(run['log_path']), f'Stage {completed_stage_id} completed ({snapshot_id}); run done.')
            return self.store.update_run(
                run_id,
                status='completed',
                current_stage=None,
                pinned_inputs=pinned_inputs,
                stage_results=stage_results,
                error=None,
                finished_at=utc_now_iso(),
            )

        with self._lock:
            self._assert_no_active_run(track.track_id)
            updated = self.store.update_run(
                run_id,
                status='running',
                current_stage=remaining[0].stage_id,
                pinned_inputs=pinned_inputs,
                stage_results=stage_results,
                error=None,
            )
            cancel_event = threading.Event()
            self._cancel_events[run_id] = cancel_event

            if background:
                thread = threading.Thread(
                    target=self._execute_run,
                    args=(run_id, track, remaining, cancel_event),
                    name=f'pipeline-{run_id}',
                    daemon=True,
                )
                self._threads[run_id] = thread
                thread.start()
                return updated

        self._execute_run(run_id, track, remaining, cancel_event)
        final_run = self.store.get_run(run_id)
        assert final_run is not None
        return final_run

    def stop_run(self, run_id: str) -> dict[str, Any]:
        """Cancel an active or paused pipeline run and terminate any active GPU job."""
        run = self.store.get_run(run_id)
        if run is None:
            raise ValueError(f'Unknown run_id: {run_id!r}')

        with self._lock:
            cancel_event = self._cancel_events.get(run_id)
            if cancel_event is not None:
                cancel_event.set()

        # Stop active GPU training/eval job if the stage registered one.
        active_job_id = run.get('active_job_id')
        if active_job_id and self.training_service is not None and hasattr(self.training_service, 'stop_job'):
            try:
                self.training_service.stop_job(active_job_id)
            except Exception as exc:
                self._append_log(Path(run['log_path']), f'Warning stopping job {active_job_id}: {exc}')

        self._append_log(Path(run['log_path']), f'Run {run_id} stopped by request.')
        return self.store.update_run(
            run_id,
            status='stopped',
            active_job_id=None,
            finished_at=utc_now_iso(),
        )

    def tail_run_log(self, run_id: str, lines: int = 80) -> str:
        """Return the last `lines` lines from a pipeline run's log file."""
        run = self.store.get_run(run_id)
        if run is None:
            raise ValueError(f'Unknown run_id: {run_id!r}')
        log_path = Path(run['log_path'])
        if not log_path.is_file() or lines <= 0:
            return ''
        content = log_path.read_text(encoding='utf-8', errors='replace').splitlines()
        return '\n'.join(content[-int(lines):])

    @staticmethod
    def _append_log(log_path: Path, message: str) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open('a', encoding='utf-8') as handle:
            handle.write(f'[{utc_now_iso()}] {message}\n')

    def _is_cancelled(self, run_id: str, cancel_event: threading.Event) -> bool:
        if cancel_event.is_set():
            return True
        current = self.store.get_run(run_id)
        return current is not None and current['status'] == 'stopped'

    def _execute_run(
        self,
        run_id: str,
        track: TrackDef,
        stages: tuple[StageDef, ...],
        cancel_event: threading.Event,
    ) -> None:
        """Execute `stages` sequentially for `run_id`, handling gates, pauses, and cancellation."""
        run = self.store.get_run(run_id)
        if run is None:
            return

        log_path = Path(run['log_path'])
        params = dict(run['params'])
        pinned_inputs = dict(run['pinned_inputs'])
        stage_results = dict(run['stage_results'])

        # Seed run-local snapshots from any stages completed before an agent pause.
        run_snapshots: dict[str, dict[str, Any]] = {}
        for prev_stage_id, res in stage_results.items():
            if isinstance(res, dict) and res.get('status') == 'passed' and res.get('snapshot_id'):
                prev_snap = self.store.get_snapshot(res['snapshot_id'])
                if prev_snap is not None:
                    run_snapshots[prev_stage_id] = prev_snap

        def log_fn(msg: str) -> None:
            self._append_log(log_path, msg)

        def set_active_job(job_id: str | None) -> None:
            self.store.update_run(run_id, active_job_id=job_id)

        try:
            for stage in stages:
                if self._is_cancelled(run_id, cancel_event):
                    log_fn(f'Cancelled before stage {stage.stage_id}')
                    self.store.update_run(run_id, status='stopped', active_job_id=None, finished_at=utc_now_iso())
                    return

                self.store.update_run(run_id, status='running', current_stage=stage.stage_id, error=None)
                log_fn(f'Starting stage {stage.stage_id} ({stage.label})')

                # Resolve upstream snapshots: pinned_inputs > earlier stage in this run > store latest.
                upstream_snapshots: dict[str, dict[str, Any]] = {}
                try:
                    for u_id in stage.upstream_ids:
                        if u_id in pinned_inputs:
                            snap = self.store.get_snapshot(pinned_inputs[u_id])
                            if snap is None:
                                raise ValueError(
                                    f'Pinned snapshot {pinned_inputs[u_id]!r} for upstream {u_id!r} not found'
                                )
                        elif u_id in run_snapshots:
                            snap = run_snapshots[u_id]
                        else:
                            snap = self.store.get_latest(track.track_id, u_id)
                            if snap is None:
                                raise RuntimeError(
                                    f'Required upstream stage {u_id!r} has no latest snapshot '
                                    f'for track {track.track_id!r}'
                                )
                        upstream_snapshots[u_id] = snap
                except Exception as exc:
                    err_msg = f'{type(exc).__name__}: {exc}'
                    log_fn(f'Stage {stage.stage_id} upstream resolution failed: {err_msg}')
                    stage_results[stage.stage_id] = {'status': 'failed', 'error': err_msg}
                    self.store.update_run(
                        run_id,
                        status='failed',
                        current_stage=stage.stage_id,
                        stage_results=stage_results,
                        error=err_msg,
                        active_job_id=None,
                        finished_at=utc_now_iso(),
                    )
                    return

                upstream_refs = {u_id: snap['id'] for u_id, snap in upstream_snapshots.items()}
                staging_dir = self.store.create_staging_dir(track.track_id, stage.stage_id)

                # Overlay optional stage-scoped params (e.g. per-stage `reprocess_all`) onto run-wide params.
                stage_params = {k: v for k, v in params.items() if k != 'stage_params'}
                per_stage_map = params.get('stage_params')
                if isinstance(per_stage_map, dict) and isinstance(per_stage_map.get(stage.stage_id), dict):
                    stage_params.update(per_stage_map[stage.stage_id])

                ctx = StageContext(
                    store=self.store,
                    track=track.track_id,
                    stage_id=stage.stage_id,
                    run_id=run_id,
                    upstream_snapshots=upstream_snapshots,
                    staging_dir=staging_dir,
                    params=stage_params,
                    training_service=self.training_service,
                    repo_root=self.repo_root,
                    voice_harness_root=self.voice_harness_root,
                    log_fn=log_fn,
                    cancel_event=cancel_event,
                    set_active_job=set_active_job,
                )

                # Execute stage body and handle unexpected exceptions cleanly.
                try:
                    output = stage.run(ctx)
                except Exception as exc:
                    shutil.rmtree(staging_dir, ignore_errors=True)
                    if self._is_cancelled(run_id, cancel_event):
                        log_fn(f'Stage {stage.stage_id} aborted due to cancellation.')
                        self.store.update_run(run_id, status='stopped', active_job_id=None, finished_at=utc_now_iso())
                        return
                    err_msg = f'{type(exc).__name__}: {exc}'
                    log_fn(f'Stage {stage.stage_id} raised exception:\n{traceback.format_exc()}')
                    stage_results[stage.stage_id] = {'status': 'failed', 'error': err_msg}
                    self.store.update_run(
                        run_id,
                        status='failed',
                        current_stage=stage.stage_id,
                        stage_results=stage_results,
                        error=err_msg,
                        active_job_id=None,
                        finished_at=utc_now_iso(),
                    )
                    return

                # Discard staging and preserve stopped status if cancelled during execution.
                if self._is_cancelled(run_id, cancel_event):
                    shutil.rmtree(staging_dir, ignore_errors=True)
                    log_fn(f'Cancelled during stage {stage.stage_id}')
                    self.store.update_run(run_id, status='stopped', active_job_id=None, finished_at=utc_now_iso())
                    return

                set_active_job(None)

                # Pause cleanly without minting a snapshot when an agent must complete the stage.
                if output.status == 'awaiting_agent':
                    shutil.rmtree(staging_dir, ignore_errors=True)
                    stage_results[stage.stage_id] = {
                        'status': 'awaiting_agent',
                        'payload': output.pending_agent_payload,
                    }
                    self.store.update_run(
                        run_id,
                        status='awaiting_agent',
                        current_stage=stage.stage_id,
                        stage_results=stage_results,
                        active_job_id=None,
                    )
                    log_fn(f'Stage {stage.stage_id} paused awaiting_agent')
                    return

                # Validate staged artifacts and commit either a passed or failed snapshot.
                try:
                    validation = stage.validate(staging_dir, output)
                except Exception as exc:
                    shutil.rmtree(staging_dir, ignore_errors=True)
                    err_msg = f'Validation exception: {type(exc).__name__}: {exc}'
                    log_fn(f'Stage {stage.stage_id} {err_msg}')
                    stage_results[stage.stage_id] = {'status': 'failed', 'error': err_msg}
                    self.store.update_run(
                        run_id,
                        status='failed',
                        current_stage=stage.stage_id,
                        stage_results=stage_results,
                        error=err_msg,
                        active_job_id=None,
                        finished_at=utc_now_iso(),
                    )
                    return

                val_ok = bool(validation.get('ok', False))
                code_sha = output.code_sha or git_short_sha(self.repo_root)
                code_fp = output.code_fingerprint or stage.code_fingerprint()
                config_hash = output.config_hash or stage.config_fingerprint(stage_params)
                snap_params = output.params if output.params is not None else dict(stage_params)

                # Resolve Major.Minor version_label & model name (explicit > run params > primary upstream).
                snap_vlabel = normalize_version_label(
                    output.version_label
                    or stage_params.get('model_version')
                    or stage_params.get('version_label')
                    or ''
                )
                snap_name = str(
                    output.name
                    or stage_params.get('model_name')
                    or stage_params.get('name')
                    or ''
                ).strip()
                if (not snap_vlabel or not snap_name) and stage.upstream_ids:
                    for u_id in stage.upstream_ids:
                        if u_id in ('01_raw_ingest', '02_curate_swarm', '03_dataset_build', '01_dataset_build'):
                            continue
                        u_snap = upstream_snapshots.get(u_id)
                        if u_snap:
                            if not snap_vlabel and u_snap.get('version_label'):
                                snap_vlabel = normalize_version_label(u_snap['version_label'])
                            if not snap_name and u_snap.get('name'):
                                snap_name = str(u_snap['name']).strip()

                if not val_ok or output.status == 'failed':
                    snap = self.store.commit_snapshot(
                        track.track_id,
                        stage.stage_id,
                        staging_dir,
                        upstream_refs=upstream_refs,
                        code_sha=code_sha,
                        code_fingerprint=code_fp,
                        config_hash=config_hash,
                        params=snap_params,
                        metrics=output.metrics,
                        validation=validation,
                        status='failed',
                        note=output.note,
                        version_label=snap_vlabel,
                        name=snap_name,
                        advance_latest=False,
                    )
                    errors = validation.get('errors') or []
                    err_msg = '; '.join(str(e) for e in errors) if errors else (output.note or 'Validation failed')
                    stage_results[stage.stage_id] = {
                        'status': 'failed',
                        'snapshot_id': snap['id'],
                        'metrics': snap['metrics'],
                        'validation': validation,
                    }
                    self.store.update_run(
                        run_id,
                        status='failed',
                        current_stage=stage.stage_id,
                        stage_results=stage_results,
                        error=err_msg,
                        active_job_id=None,
                        finished_at=utc_now_iso(),
                    )
                    log_fn(f"Stage {stage.stage_id} failed gate (snapshot {snap['id']}): {err_msg}")
                    return

                # Passed validation: commit immutable snapshot and advance `latest`.
                snap = self.store.commit_snapshot(
                    track.track_id,
                    stage.stage_id,
                    staging_dir,
                    upstream_refs=upstream_refs,
                    code_sha=code_sha,
                    code_fingerprint=code_fp,
                    config_hash=config_hash,
                    params=snap_params,
                    metrics=output.metrics,
                    validation=validation,
                    status='passed',
                    note=output.note,
                    version_label=snap_vlabel,
                    name=snap_name,
                    advance_latest=True,
                )
                try:
                    stage.on_commit(ctx, snap)
                except Exception as exc:
                    log_fn(f"Warning: on_commit hook for {stage.stage_id} raised {type(exc).__name__}: {exc}")
                run_snapshots[stage.stage_id] = snap
                stage_results[stage.stage_id] = {
                    'status': 'passed',
                    'snapshot_id': snap['id'],
                    'metrics': snap['metrics'],
                    'validation': validation,
                }
                self.store.update_run(run_id, stage_results=stage_results)
                log_fn(f"Stage {stage.stage_id} passed -> {snap['id']}")

            # All stages in slice finished cleanly.
            if not self._is_cancelled(run_id, cancel_event):
                self.store.update_run(
                    run_id,
                    status='completed',
                    current_stage=None,
                    active_job_id=None,
                    finished_at=utc_now_iso(),
                )
                log_fn(f'Run {run_id} completed successfully.')
        finally:
            with self._lock:
                self._threads.pop(run_id, None)
                self._cancel_events.pop(run_id, None)


def default_engine(
    store: StageStore | None = None,
    *,
    training_service: Any | None = None,
    repo_root: Path | None = None,
    voice_harness_root: Path | None = None,
) -> PipelineEngine:
    """Create a `PipelineEngine` and auto-register built-in tracks if available."""
    engine = PipelineEngine(
        store=store,
        training_service=training_service,
        repo_root=repo_root,
        voice_harness_root=voice_harness_root,
    )
    try:
        from nano_voice_agent.mlops.tracks.agentic import build_agentic_track

        engine.register_track(build_agentic_track())
    except ImportError:
        pass
    try:
        from nano_voice_agent.mlops.tracks.trigger import build_trigger_track

        engine.register_track(build_trigger_track())
    except ImportError:
        pass
    try:
        from nano_voice_agent.mlops.tracks.cascade import build_cascade_track

        engine.register_track(build_cascade_track())
    except ImportError:
        pass
    return engine
