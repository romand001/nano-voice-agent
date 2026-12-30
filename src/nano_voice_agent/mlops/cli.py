"""Unified CLI for the modular smart-home training pipeline (status, run, Stage 2 curation, deploy, and HTTP server)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nano_voice_agent.mlops.api import (
    DEFAULT_HARNESS_URL,
    _forward_rollback,
    _resolve_stage_selector,
    detect_lan_ip,
    serve_pipeline_api,
)
from nano_voice_agent.mlops.curate import DEFAULT_RUBRIC_PATH, apply_stage2, prepare_stage2
from nano_voice_agent.mlops.engine import PipelineEngine, default_engine, format_status_markdown
from nano_voice_agent.mlops.store import DEFAULT_STORE_ROOT, StageStore
from nano_voice_agent.mlops.jobs import TrainingService

URL_SCHEME = 'ettin-pipeline'
DEFAULT_IDLE_TIMEOUT_SEC = 1800


def _parse_kv_pairs(items: list[str] | None) -> dict[str, Any]:
    """Parse `--param key=value` CLI items with JSON/scalar coercion."""
    out: dict[str, Any] = {}
    for raw in items or []:
        if '=' not in raw:
            raise ValueError(f'Expected key=value, got {raw!r}')
        key, val = raw.split('=', 1)
        key = key.strip()
        val_s = val.strip()
        try:
            out[key] = json.loads(val_s)
        except json.JSONDecodeError:
            out[key] = val_s
    return out


def _build_engine(store_dir: Path | None, *, with_training_service: bool = True) -> PipelineEngine:
    store = StageStore(store_dir) if store_dir is not None else StageStore(DEFAULT_STORE_ROOT)
    svc = TrainingService() if with_training_service else None
    return default_engine(store=store, training_service=svc)


def _cmd_status(args: argparse.Namespace) -> int:
    engine = _build_engine(args.store_dir)
    params: dict[str, Any] = _parse_kv_pairs(args.param)
    if args.harness_url:
        params['harness_url'] = args.harness_url
    if args.local_logs_dir:
        params['local_logs_dir'] = str(args.local_logs_dir)
    status = engine.status(args.track, params=params)
    if args.format == 'json':
        print(json.dumps(status, indent=2, ensure_ascii=False, default=str))
    else:
        print(format_status_markdown(status), end='')
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    engine = _build_engine(args.store_dir)
    params = _parse_kv_pairs(args.param)
    if args.harness_url:
        params['harness_url'] = args.harness_url
    if args.local_logs_dir:
        params['local_logs_dir'] = str(args.local_logs_dir)

    from_stage = _resolve_stage_selector(engine, args.track, args.from_stage) if args.from_stage else None
    to_stage = _resolve_stage_selector(engine, args.track, args.to_stage) if args.to_stage else None
    pinned = {}
    for raw in args.pin or []:
        if '=' not in raw:
            raise ValueError(f'--pin expects stage=snapshot_id, got {raw!r}')
        st_k, snap_v = raw.split('=', 1)
        resolved = _resolve_stage_selector(engine, args.track, st_k.strip())
        if resolved:
            pinned[resolved] = snap_v.strip()

    run = engine.trigger(
        args.track,
        from_stage=from_stage,
        to_stage=to_stage,
        pinned_inputs=pinned or None,
        params=params,
        background=bool(args.background),
    )
    if args.json:
        print(json.dumps(run, indent=2, ensure_ascii=False, default=str))
    else:
        print(f"Run {run['run_id']}: status={run['status']} ({run['from_stage']} -> {run['to_stage']})")
        if run.get('error'):
            print(f"  Error: {run['error']}")
        for sid, res in (run.get('stage_results') or {}).items():
            if isinstance(res, dict):
                print(f"  - {sid}: {res.get('status')} snapshot={res.get('snapshot_id') or '-'}")
    return 0 if run.get('status') in ('completed', 'done', 'running', 'awaiting_agent') else 1


def _cmd_prepare_stage2(args: argparse.Namespace) -> int:
    engine = _build_engine(args.store_dir, with_training_service=False)
    # Optionally pull fresh Stage 1 raw logs if none exist yet or `--sync-first` is requested.
    if args.sync_first or engine.store.get_latest(args.track, '01_raw_ingest') is None:
        sync_params: dict[str, Any] = {}
        if args.harness_url:
            sync_params['harness_url'] = args.harness_url
        if args.local_logs_dir:
            sync_params['local_logs_dir'] = str(args.local_logs_dir)
        sync_run = engine.trigger(
            args.track,
            from_stage='01_raw_ingest',
            to_stage='01_raw_ingest',
            params=sync_params,
            background=False,
        )
        if sync_run.get('status') not in ('completed', 'done'):
            raise SystemExit(f"Stage 1 sync failed: {sync_run.get('error')}")

    manifest = prepare_stage2(
        engine.store,
        track=args.track,
        raw_snapshot_id=args.raw_snapshot,
        rubric_path=args.rubric,
        out_dir=args.out_dir,
        shard_size=args.shard_size,
        max_bytes=args.max_bytes,
        voice_harness_root=engine.voice_harness_root,
        ignore_cache=bool(getattr(args, 'reprocess_all', False)),
    )
    pending = engine.store.list_pending_agent_runs(track=args.track)
    manifest['pending_run_id'] = pending[0]['run_id'] if pending else None
    manifest['pending_runs'] = [r['run_id'] for r in pending]

    if args.json:
        print(json.dumps(manifest, indent=2, ensure_ascii=False, default=str))
    else:
        print(
            f"Prepared Stage 2 ({manifest['raw_snapshot_id']}): "
            f"{manifest['uncached_count']} uncached / {manifest['cached_count']} cached "
            f"({len(manifest['shards'])} shards) -> {manifest['manifest_path']}"
        )
        if manifest.get('pending_run_id'):
            print(f"  Pending run awaiting Stage 2: {manifest['pending_run_id']}")
    return 0


def _cmd_apply_stage2(args: argparse.Namespace) -> int:
    engine = _build_engine(args.store_dir)
    run_id = args.resume_run
    resume_downstream = bool(args.resume_downstream or run_id)
    if args.resume_downstream and not run_id:
        pending = engine.store.list_pending_agent_runs(track=args.track)
        if pending:
            run_id = pending[0]['run_id']

    result = apply_stage2(
        engine.store,
        manifest_path=args.manifest,
        verdicts_dir=args.verdicts_dir,
        verify_in_sim=not args.no_sim_verify,
        voice_harness_root=engine.voice_harness_root,
        run_id=run_id,
        engine=engine,
        resume_downstream=resume_downstream,
    )
    # If the user asked for `--resume-downstream` with no paused run, start a fresh Stage 3->6 cascade.
    if args.resume_downstream and result.get('resumed_run') is None:
        snap_id = result['snapshot']['id']
        cascade = engine.trigger(
            args.track,
            from_stage='03_dataset_build',
            pinned_inputs={'02_curate_swarm': snap_id},
            background=bool(args.background),
        )
        result['resumed_run'] = cascade

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    else:
        snap = result['snapshot']
        m = result['metrics']
        print(
            f"Committed Stage 2 snapshot {snap['id']}: "
            f"accepted={m.get('accepted', 0)} rejected={m.get('rejected', 0)} "
            f"(cached={m.get('cached_hits', 0)}, newly_curated={m.get('newly_curated', 0)})"
        )
        if result.get('resumed_run'):
            rr = result['resumed_run']
            print(f"  Downstream run: {rr['run_id']} status={rr['status']}")
    return 0


def _cmd_snapshots(args: argparse.Namespace) -> int:
    engine = _build_engine(args.store_dir, with_training_service=False)
    stage_id = _resolve_stage_selector(engine, args.track, args.stage)
    assert stage_id is not None
    snaps = engine.store.list_snapshots(args.track, stage_id, limit=args.limit)
    if args.json:
        print(json.dumps(snaps, indent=2, ensure_ascii=False, default=str))
    else:
        for s in snaps:
            pin = ' [PINNED]' if s.get('pinned') else ''
            print(f"{s['id']}  v{s['version']}  {s['status']}  {s['code_sha']}  {s['created_at']}{pin}")
    return 0


def _cmd_diff(args: argparse.Namespace) -> int:
    store = StageStore(args.store_dir) if args.store_dir is not None else StageStore(DEFAULT_STORE_ROOT)
    diff = store.diff_snapshots(args.a, args.b)
    print(json.dumps(diff, indent=2, ensure_ascii=False, default=str))
    return 0


def _cmd_pin(args: argparse.Namespace) -> int:
    store = StageStore(args.store_dir) if args.store_dir is not None else StageStore(DEFAULT_STORE_ROOT)
    snap = store.pin_snapshot(args.snapshot, pinned=not args.unpin)
    print(json.dumps(snap, indent=2, ensure_ascii=False, default=str))
    return 0


def _cmd_promote(args: argparse.Namespace) -> int:
    """Run the track's deploy stage to push a candidate export snapshot to the target runtime."""
    engine = _build_engine(args.store_dir)
    track = engine.get_track(args.track)
    deploy_stage = track.stages[-1].stage_id
    export_stage = track.stages[-2].stage_id if len(track.stages) >= 2 else deploy_stage
    params: dict[str, Any] = {'restart': not args.no_restart}
    if args.harness_url:
        params['harness_url'] = args.harness_url
    if args.local_releases_dir:
        params['local_releases_dir'] = str(args.local_releases_dir)
    pinned = {export_stage: args.snapshot} if args.snapshot else None
    run = engine.trigger(
        args.track,
        from_stage=deploy_stage,
        to_stage=deploy_stage,
        pinned_inputs=pinned,
        params=params,
        background=False,
    )
    if args.json:
        print(json.dumps(run, indent=2, ensure_ascii=False, default=str))
    else:
        print(f"Promote run {run['run_id']}: status={run['status']}")
        if run.get('error'):
            print(f"  Error: {run['error']}")
    return 0 if run.get('status') in ('completed', 'done') else 1


def _cmd_rollback(args: argparse.Namespace) -> int:
    """Roll back the active lineup on the target voice runtime."""
    target_url = (args.harness_url or DEFAULT_HARNESS_URL).strip().rstrip('/')
    if not target_url:
        raise SystemExit('Specify --harness-url (or set VOICE_HARNESS_URL)')
    res = _forward_rollback(
        target_url,
        harness_mode=args.track,
        history_index=args.history_index,
        restart=not args.no_restart,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False, default=str))
    return 0


def _cmd_curate(args: argparse.Namespace) -> int:
    """Run the provider-agnostic async Stage 2 blind-oracle curation pipeline."""
    import asyncio
    from nano_voice_agent.mlops.curation_runner import CurationConfig, run_curation_swarm

    cfg = CurationConfig(
        provider=args.provider,
        worker_model=args.worker_model,
        critic_model=args.critic_model,
        base_url=args.base_url,
        api_key=os.getenv('OPENAI_API_KEY') or os.getenv('GEMINI_API_KEY') or '',
    )
    summary = asyncio.run(run_curation_swarm(Path(args.work_dir), cfg))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    serve_pipeline_api(
        host=args.host,
        port=args.port,
        harness_url=args.harness_url,
        store_dir=args.store_dir,
        idle_timeout_sec=args.idle_timeout if args.idle_timeout and args.idle_timeout > 0 else None,
        log_file=args.log_file,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Modular Smart-Home Training Pipeline CLI')
    parser.add_argument('--store-dir', type=Path, default=None, help='Override pipeline_store directory')
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_st = sub.add_parser('status', help='Print current stage snapshots, staleness deltas, and next actions')
    p_st.add_argument('--track', default='agentic')
    p_st.add_argument('--format', choices=('markdown', 'json'), default='markdown')
    p_st.add_argument('--harness-url', default='')
    p_st.add_argument('--local-logs-dir', type=Path, default=None)
    p_st.add_argument('--param', action='append', default=[])
    p_st.set_defaults(func=_cmd_status)

    p_run = sub.add_parser('run', help='Trigger pipeline propagation from any stage')
    p_run.add_argument('--track', default='agentic')
    p_run.add_argument('--from', dest='from_stage', default=None, help='Stage ID or 1-based stage number')
    p_run.add_argument('--to', dest='to_stage', default=None, help='Optional end stage (defaults to stopping before Deploy)')
    p_run.add_argument('--pin', action='append', default=[], help='Pin upstream stage snapshot (stage=snapshot_id)')
    p_run.add_argument('--harness-url', default='')
    p_run.add_argument('--local-logs-dir', type=Path, default=None)
    p_run.add_argument('--param', action='append', default=[], help='Extra stage param (key=value)')
    p_run.add_argument('--background', action='store_true')
    p_run.add_argument('--json', action='store_true')
    p_run.set_defaults(func=_cmd_run)

    p_prep = sub.add_parser('prepare-stage2', help='Prepare incremental Stage 2 curation shards for Antigravity workflow')
    p_prep.add_argument('--track', default='agentic')
    p_prep.add_argument('--raw-snapshot', default=None)
    p_prep.add_argument('--rubric', type=Path, default=DEFAULT_RUBRIC_PATH)
    p_prep.add_argument('--out-dir', type=Path, default=None)
    p_prep.add_argument('--shard-size', type=int, default=25)
    p_prep.add_argument('--max-bytes', type=int, default=32_000)
    p_prep.add_argument('--sync-first', action='store_true', help='Run Stage 1 raw_ingest before preparing Stage 2 shards')
    p_prep.add_argument('--reprocess-all', action='store_true', help='Ignore verdict cache and re-curate all Stage 1 turns')
    p_prep.add_argument('--harness-url', default='')
    p_prep.add_argument('--local-logs-dir', type=Path, default=None)
    p_prep.add_argument('--json', action='store_true')
    p_prep.set_defaults(func=_cmd_prepare_stage2)

    p_app = sub.add_parser('apply-stage2', help='Validate Stage 2 verdicts, verify in simulator, and commit Stage 2 snapshot')
    p_app.add_argument('--track', default='agentic')
    p_app.add_argument('--manifest', type=Path, required=True)
    p_app.add_argument('--verdicts-dir', type=Path, default=None)
    p_app.add_argument('--no-sim-verify', action='store_true')
    p_app.add_argument('--resume-run', default=None, help='Resume a paused dashboard-queued run_id after committing Stage 2')
    p_app.add_argument('--resume-downstream', action='store_true', help='Continue propagating through Stages 3->6')
    p_app.add_argument('--background', action='store_true')
    p_app.add_argument('--json', action='store_true')
    p_app.set_defaults(func=_cmd_apply_stage2)

    p_snaps = sub.add_parser('snapshots', help='List versioned snapshots for a stage')
    p_snaps.add_argument('--track', default='agentic')
    p_snaps.add_argument('--stage', required=True)
    p_snaps.add_argument('--limit', type=int, default=20)
    p_snaps.add_argument('--json', action='store_true')
    p_snaps.set_defaults(func=_cmd_snapshots)

    p_diff = sub.add_parser('diff', help='Compare metrics and lineage between two snapshots')
    p_diff.add_argument('--a', required=True)
    p_diff.add_argument('--b', required=True)
    p_diff.add_argument('--json', action='store_true')
    p_diff.set_defaults(func=_cmd_diff)

    p_pin = sub.add_parser('pin', help='Pin or unpin a snapshot to protect it from pruning')
    p_pin.add_argument('--snapshot', required=True)
    p_pin.add_argument('--unpin', action='store_true')
    p_pin.set_defaults(func=_cmd_pin)

    p_prom = sub.add_parser('promote', help='Run the track deploy stage to push a candidate export snapshot')
    p_prom.add_argument('--track', default='agentic')
    p_prom.add_argument('--snapshot', default=None, help='Specific export snapshot ID (defaults to latest)')
    p_prom.add_argument('--harness-url', default=DEFAULT_HARNESS_URL)
    p_prom.add_argument('--local-releases-dir', type=Path, default=None)
    p_prom.add_argument('--no-restart', action='store_true')
    p_prom.add_argument('--json', action='store_true')
    p_prom.set_defaults(func=_cmd_promote)

    p_rb = sub.add_parser('rollback', help='Roll back the active release lineup on the target voice runtime')
    p_rb.add_argument('--track', default='agentic')
    p_rb.add_argument('--history-index', type=int, default=None)
    p_rb.add_argument('--harness-url', default=DEFAULT_HARNESS_URL)
    p_rb.add_argument('--no-restart', action='store_true')
    p_rb.set_defaults(func=_cmd_rollback)

    p_cur = sub.add_parser('curate', help='Run the provider-agnostic Stage 2 blind-oracle curation pipeline')
    p_cur.add_argument('--work-dir', required=True, help='Prepared stage2_work directory')
    p_cur.add_argument('--provider', default='dry_run', choices=('dry_run', 'openai', 'gemini'))
    p_cur.add_argument('--worker-model', default='gpt-4o-mini')
    p_cur.add_argument('--critic-model', default='gpt-4o')
    p_cur.add_argument('--base-url', default='https://api.openai.com/v1')
    p_cur.set_defaults(func=_cmd_curate)

    p_srv = sub.add_parser('serve', help='Serve the local pipeline HTTP API')
    p_srv.add_argument('--host', default='127.0.0.1')
    p_srv.add_argument('--port', type=int, default=8765)
    p_srv.add_argument('--harness-url', default=DEFAULT_HARNESS_URL)
    p_srv.add_argument('--idle-timeout', type=float, default=0.0, help='Auto-stop after N idle seconds with no active runs (0 = never)')
    p_srv.add_argument('--log-file', type=Path, default=None, help='Optional log file for detached runs')
    p_srv.set_defaults(func=_cmd_serve)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == '__main__':
    raise SystemExit(main())
