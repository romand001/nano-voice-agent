"""Portable stdio MCP server exposing the local GPU/CPU training service and SQLite MLOps DAG."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from nano_voice_agent.mlops.api import _format_run_detail, _resolve_stage_selector, build_ui_status_payload
from nano_voice_agent.mlops.curate import DEFAULT_RUBRIC_PATH, apply_stage2, prepare_stage2
from nano_voice_agent.mlops.engine import PipelineEngine, default_engine, format_status_markdown
from nano_voice_agent.mlops.jobs import TrainingService


def create_mcp_server(
    service: TrainingService | None = None,
    pipeline_engine: PipelineEngine | None = None,
) -> MCPServer:
    """Create and configure the `ettin-rocm-trainer` MCP server with training and pipeline tools."""
    svc = service or TrainingService()
    pipe = pipeline_engine or default_engine(training_service=svc)
    mcp = MCPServer(
        name='nano-voice-trainer',
        instructions=(
            'Portable local CUDA/ROCm/CPU training service and SQLite snapshot DAG orchestrator '
            'for nano-voice-agent models (agentic, cascade, trigger) with exclusive gpu.lock '
            'management, live run metrics, ONNX/OpenVINO export, and Stage 2 curation controls.'
        ),
    )

    @mcp.tool()
    def gpu_status() -> dict[str, Any]:
        """Inspect accelerator health (CUDA/ROCm/MPS/CPU), PyTorch version, available VRAM/RAM, and active GPU lock."""
        return svc.gpu_status()

    @mcp.tool()
    def list_presets() -> dict[str, Any]:
        """List all hardware-tuned training presets."""
        return {'presets': svc.list_presets()}

    @mcp.tool()
    def benchmark_gpu(
        batch_size: int = 128,
        seq_len: int = 48,
        precision: str = 'bf16',
        steps: int = 12,
        warmup: int = 3,
        fused_adamw: bool = True,
        include_entity_bank: bool = True,
        aotriton: bool = True,
    ) -> dict[str, Any]:
        """Run a live Ettin-17M forward+backward+AdamW benchmark on the Radeon GPU with custom settings."""
        return svc.benchmark_gpu(
            batch_size=batch_size,
            seq_len=seq_len,
            precision=precision,
            steps=steps,
            warmup=warmup,
            fused_adamw=fused_adamw,
            include_entity_bank=include_entity_bank,
            aotriton=aotriton,
        )

    @mcp.tool()
    def start_training(
        model: str | None = None,
        preset: str | None = None,
        run_name: str | None = None,
        data: str | None = None,
        catalog: str | None = None,
        checkpoint_name: str | None = None,
        base: str | None = None,
        epochs: int | None = None,
        batch_size: int | None = None,
        grad_accum: int | None = None,
        lr: float | None = None,
        head_lr: float | None = None,
        precision: str | None = None,
        device: str | None = None,
        eval_batch_size: int | None = None,
        patience: int | None = None,
        boundary_neg_weight: float | None = None,
        val_evals_per_epoch: int | None = None,
        val_every: int | None = None,
        separate_synthetic: bool | None = None,
        no_wandb: bool | None = None,
        fused_adamw: bool | None = None,
        seed: int | None = None,
        threads: int | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Start a detached Radeon GPU training job for (`agentic`, `cascade`, or `trigger`).

        Select a `preset` (see `list_presets`) and optionally override any hyperparameter or path.
        Returns `job_id` immediately so you can monitor progress via `get_job_status` or `get_run_metrics`.
        """
        return svc.start_training(
            model=model,
            preset=preset,
            run_name=run_name,
            data=data,
            catalog=catalog,
            checkpoint_name=checkpoint_name,
            base=base,
            epochs=epochs,
            batch_size=batch_size,
            grad_accum=grad_accum,
            lr=lr,
            head_lr=head_lr,
            precision=precision,
            device=device,
            eval_batch_size=eval_batch_size,
            patience=patience,
            boundary_neg_weight=boundary_neg_weight,
            val_evals_per_epoch=val_evals_per_epoch,
            val_every=val_every,
            separate_synthetic=separate_synthetic,
            no_wandb=no_wandb,
            fused_adamw=fused_adamw,
            seed=seed,
            threads=threads,
            extra_env=extra_env,
        )

    @mcp.tool()
    def run_custom_script(
        script_path: str,
        args: list[str] | None = None,
        cwd: str | None = None,
        label: str | None = None,
        extra_env: dict[str, str] | None = None,
        use_gpu_lock: bool = True,
        wait: bool = False,
        timeout_sec: int = 300,
    ) -> dict[str, Any]:
        """Execute any custom Python training/evaluation script inside the permanent `venv-rocm` environment."""
        return svc.run_custom_script(
            script_path=script_path,
            args=args,
            cwd=cwd,
            label=label,
            extra_env=extra_env,
            use_gpu_lock=use_gpu_lock,
            wait=wait,
            timeout_sec=timeout_sec,
        )

    @mcp.tool()
    def list_jobs(limit: int = 20, status: str | None = None) -> dict[str, Any]:
        """List recent training/eval/export/custom jobs managed by the service (newest first)."""
        return {'jobs': svc.list_jobs(limit=limit, status=status)}

    @mcp.tool()
    def get_job_status(job_id: str, tail_lines: int = 40) -> dict[str, Any]:
        """Get live status, elapsed time, log tails, and linked `data/runs/` metrics for a job."""
        return svc.get_job_status(job_id, tail_lines=tail_lines)

    @mcp.tool()
    def stop_job(job_id: str) -> dict[str, Any]:
        """Gracefully terminate a running job (including child GPU processes) and release the GPU lock."""
        return svc.stop_job(job_id)

    @mcp.tool()
    def list_runs(limit: int = 20) -> dict[str, Any]:
        """List local training runs recorded in `data/runs/` with config and latest step/epoch."""
        return {'runs': svc.list_runs(limit=limit)}

    @mcp.tool()
    def get_run_metrics(run_id: str, tail_rows: int = 30) -> dict[str, Any]:
        """Get metadata, best validation step, latest row, and recent metric history for a run in `data/runs/`."""
        return svc.get_run_metrics(run_id, tail_rows=tail_rows)

    @mcp.tool()
    def evaluate_checkpoint(
        model: str = 'auto',
        checkpoint: str | None = None,
        exported_dir: str | None = None,
        data: str | None = None,
        catalog: str | None = None,
        device: str = 'cuda',
        batch_size: int = 0,
        max_queries: int = 0,
        threshold: float | None = None,
        separate_synthetic: bool = False,
        wait: bool = True,
        timeout_sec: int = 600,
    ) -> dict[str, Any]:
        """Evaluate an Ettin checkpoint on held-out test data using Radeon GPU (`cuda`) or CPU."""
        return svc.evaluate_checkpoint(
            model=model,
            checkpoint=checkpoint,
            exported_dir=exported_dir,
            data=data,
            catalog=catalog,
            device=device,
            batch_size=batch_size,
            max_queries=max_queries,
            threshold=threshold,
            separate_synthetic=separate_synthetic,
            wait=wait,
            timeout_sec=timeout_sec,
        )

    @mcp.tool()
    def export_model(
        model: str = 'cascade',
        checkpoint: str | None = None,
        out_dir: str | None = None,
        stream_threshold: float | None = None,
        turn_end_threshold: float | None = None,
        wait: bool = True,
        timeout_sec: int = 600,
    ) -> dict[str, Any]:
        """Export a trained checkpoint (`agentic`, `cascade`, or `trigger`) to ONNX + OpenVINO-verified artifacts."""
        return svc.export_model(
            model=model,
            checkpoint=checkpoint,
            out_dir=out_dir,
            stream_threshold=stream_threshold,
            turn_end_threshold=turn_end_threshold,
            wait=wait,
            timeout_sec=timeout_sec,
        )

    # ── Modular Training Pipeline Tools ───────────────────────────────────────────

    @mcp.tool()
    def pipeline_status(
        track: str = 'agentic',
        format: str = 'json',
        harness_url: str | None = None,
    ) -> dict[str, Any]:
        """Inspect stage snapshots (Stages 1-7), staleness deltas, pending Stage 2 queues, and next actions."""
        params = {'harness_url': harness_url} if harness_url else None
        payload = build_ui_status_payload(pipe, track_id=track, params=params)
        if format == 'markdown':
            return {
                'track_id': payload['track_id'],
                'markdown': format_status_markdown(payload),
                'recommended_actions': payload.get('recommended_actions') or [],
            }
        return payload

    @mcp.tool()
    def pipeline_trigger(
        track: str = 'agentic',
        from_stage: str | None = None,
        to_stage: str | None = None,
        pinned_inputs: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        background: bool = True,
    ) -> dict[str, Any]:
        """Trigger pipeline propagation from any stage (stops automatically before Stage 7 Deploy unless targeted)."""
        resolved_from = _resolve_stage_selector(pipe, track, from_stage) if from_stage else None
        resolved_to = _resolve_stage_selector(pipe, track, to_stage) if to_stage else None
        resolved_pins: dict[str, str] | None = None
        if pinned_inputs:
            resolved_pins = {}
            for k, v in pinned_inputs.items():
                rk = _resolve_stage_selector(pipe, track, k)
                if rk:
                    resolved_pins[rk] = str(v)
        return pipe.trigger(
            track,
            from_stage=resolved_from,
            to_stage=resolved_to,
            pinned_inputs=resolved_pins,
            params=params,
            background=background,
        )

    @mcp.tool()
    def pipeline_prepare_stage2(
        track: str = 'agentic',
        raw_snapshot_id: str | None = None,
        rubric_path: str | None = None,
        shard_size: int = 25,
        max_bytes: int = 32_000,
    ) -> dict[str, Any]:
        """Prepare byte-bounded incremental Stage 2 curation shards for only uncached turns."""
        manifest = prepare_stage2(
            pipe.store,
            track=track,
            raw_snapshot_id=raw_snapshot_id,
            rubric_path=Path(rubric_path) if rubric_path else DEFAULT_RUBRIC_PATH,
            shard_size=shard_size,
            max_bytes=max_bytes,
        )
        pending = pipe.store.list_pending_agent_runs(track=track)
        manifest['pending_run_id'] = pending[0]['run_id'] if pending else None
        return manifest

    @mcp.tool()
    def pipeline_apply_stage2(
        manifest_path: str,
        verdicts_dir: str | None = None,
        verify_in_sim: bool = True,
        resume_run_id: str | None = None,
        resume_downstream: bool = False,
    ) -> dict[str, Any]:
        """Validate Stage 2 verdicts, verify accepted turns in simulator, commit snapshot, and optionally resume downstream."""
        return apply_stage2(
            pipe.store,
            manifest_path=Path(manifest_path),
            verdicts_dir=Path(verdicts_dir) if verdicts_dir else None,
            verify_in_sim=verify_in_sim,
            voice_harness_root=pipe.voice_harness_root,
            run_id=resume_run_id,
            engine=pipe,
            resume_downstream=resume_downstream,
        )

    @mcp.tool()
    def pipeline_get_run(run_id: str, tail_lines: int = 80) -> dict[str, Any]:
        """Inspect a pipeline run's per-stage step states, live log tail, and linked training metrics."""
        run = pipe.store.get_run(run_id)
        if run is None:
            raise KeyError(f'Run not found: {run_id}')
        return _format_run_detail(pipe, run, tail_lines=tail_lines)

    @mcp.tool()
    def pipeline_stop_run(run_id: str) -> dict[str, Any]:
        """Cancel an active pipeline run and stop any linked GPU job cleanly."""
        return pipe.stop_run(run_id)

    @mcp.tool()
    def pipeline_diff_snapshots(snap_a_id: str, snap_b_id: str) -> dict[str, Any]:
        """Compare metrics, lineage upstream refs, and config/code hashes between two stage snapshots."""
        return pipe.store.diff_snapshots(snap_a_id, snap_b_id)

    return mcp


def main() -> None:
    """Run the `nano-voice-trainer` stdio MCP server."""
    create_mcp_server().run()
