"""Tests for SQLite MLOps DAG, provider-agnostic curation runner, synthetic episode generation, and RL configs."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from nano_voice_agent.mlops.curation_runner import CurationConfig, diff_blind_vs_actual, run_curation_swarm
from nano_voice_agent.mlops.engine import PipelineEngine, StageContext, StageDef, StageOutput, TrackDef
from nano_voice_agent.mlops.gpu_env import build_rocm_env, resolve_export_python, resolve_rocm_python
from nano_voice_agent.mlops.store import StageStore
from nano_voice_agent.sim.catalog import load_house_catalog
from nano_voice_agent.training.agentic.data_gen import materialize_dataset, sample_episodes
from nano_voice_agent.training.common.metrics_log import LocalMetricsLogger, create_run_dir, load_run


def test_sqlite_stage_store_and_dag_staleness(tmp_path: Path) -> None:
    store = StageStore(tmp_path / "store")
    calls: list[str] = []

    class _S1(StageDef):
        stage_id = "01_data"
        label = "Data"
        order = 1

        def run(self, ctx: StageContext) -> StageOutput:
            calls.append("s1")
            (ctx.staging_dir / "artifact.json").write_text(json.dumps({"v": 1}), encoding="utf-8")
            return StageOutput(metrics={"rows": 10})

    class _S2(StageDef):
        stage_id = "02_train"
        label = "Train"
        order = 2
        upstream_ids = ("01_data",)

        def run(self, ctx: StageContext) -> StageOutput:
            calls.append("s2")
            (ctx.staging_dir / "model.txt").write_text("ok", encoding="utf-8")
            return StageOutput(metrics={"acc": 0.99})

    class _S3(StageDef):
        stage_id = "03_deploy"
        label = "Deploy"
        order = 3
        upstream_ids = ("02_train",)
        manual_gate = True

        def run(self, ctx: StageContext) -> StageOutput:
            calls.append("s3")
            return StageOutput(metrics={"deployed": True})

    track = TrackDef(track_id="demo_track", label="Demo Track", stages=(_S1(), _S2(), _S3()))
    engine = PipelineEngine(store)
    engine.register_track(track)

    run1 = engine.trigger("demo_track", background=False)
    assert run1["status"] == "completed"
    assert calls == ["s1", "s2"]

    st = {row["stage_id"]: row for row in engine.status("demo_track")["stages"]}
    assert st["01_data"]["staleness"]["stale"] is False
    assert st["02_train"]["staleness"]["stale"] is False
    assert st["03_deploy"]["staleness"]["stale"] is True

    stale_check = track.stages[0].check_staleness(store, "demo_track", {"epochs": 99})
    assert stale_check["stale"] is True


def test_provider_agnostic_curation_dry_run_and_diff(tmp_path: Path) -> None:
    async def _run() -> None:
        reasons = diff_blind_vs_actual(
            {"verdict": "accept", "expected_gate": "execute_now", "oracle_steps": [{"op": "set_state", "entity_id": "light.a"}]},
            {"ops": [{"op": "set_state", "entity_id": "light.b"}], "hard_error": False, "dropped": False},
        )
        assert "entity_mismatch" in reasons

        work = tmp_path / "stage2_work"
        work.mkdir()
        (work / "shard_00.jsonl").write_text(
            json.dumps({"turn_id": "t1", "command": "turn on office desk lamp"}) + "\n",
            encoding="utf-8",
        )
        (work / "actual_traces.json").write_text(json.dumps({"t1": {"ops": []}}), encoding="utf-8")
        summary = await run_curation_swarm(work, CurationConfig(provider="dry_run"))
        assert summary["status"] == "complete"
        assert summary["total_turns"] == 1
        assert (work / "swarm_complete.json").is_file()
        assert (work / "verdicts.jsonl").is_file()

    asyncio.run(_run())


def test_metrics_logger_and_gpu_env_helpers(tmp_path: Path) -> None:
    run_dir = create_run_dir(tmp_path / "runs", run_name="unit_test")
    logger = LocalMetricsLogger(run_dir, run_name="unit_test", config={"model": "demo"})
    logger.log({"train_loss": 0.42, "lr": 1e-4}, step=1)
    logger.finish(status="completed")
    loaded = load_run(run_dir)
    assert loaded["meta"]["status"] == "completed"
    assert len(loaded["rows"]) == 1

    assert resolve_rocm_python().is_file()
    assert resolve_export_python().is_file()
    env = build_rocm_env({"CUSTOM_KEY": "1"})
    assert env["CUSTOM_KEY"] == "1"


def test_synthetic_data_gen_on_demo_catalog_and_rl_configs() -> None:
    catalog = load_house_catalog()
    episodes = sample_episodes(60, seed=42, catalog=catalog)
    assert len(episodes) == 60
    stepper_ex, set_ex, speak_ex = materialize_dataset(episodes, context_mode="compressed")
    assert len(stepper_ex) >= 60
    assert len(set_ex) >= 15
    assert len(speak_ex) >= 1


def test_rl_configs() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from nano_voice_agent.training.agentic.rl import RL_ALGOS, RLConfig

    for algo in RL_ALGOS:
        cfg = RLConfig(algo=algo)
        assert cfg.algo == algo


def test_standalone_training_dashboard_csp_and_log_parser(tmp_path: Path) -> None:
    from nano_voice_agent.mlops.dashboard import (
        DASHBOARD_CSS,
        DASHBOARD_JS,
        parse_training_logs,
        render_dashboard_html,
    )

    # Verify CSP compliance (zero inline script execution or onclick handlers) and safe ingress base rewriting.
    html_direct = render_dashboard_html(None)
    assert '<base href="/" />' in html_direct
    assert 'onclick=' not in html_direct
    assert '<script src="./app.js" defer></script>' in html_direct
    assert '<script>' not in html_direct

    html_proxied = render_dashboard_html('/api/voice_harness/nano_proxy')
    assert '<base href="/api/voice_harness/nano_proxy/" />' in html_proxied
    assert '<base href="/" />' in render_dashboard_html('https://evil.example')
    assert 'fetchJson' in DASHBOARD_JS and '--bg:' in DASHBOARD_CSS

    # Verify live CLI training log parser extracts per-stage epoch histories cleanly.
    log_file = tmp_path / 'train.log'
    log_file.write_text(
        '[cascade-entity] ep 01/18 train_loss=1.2000 val_exact@0.5=0.8100 val_recall@6=0.9800 scale=15.0\n'
        '[cascade-entity] calibrated val_exact=0.9543 thresholds={}\n'
        '[cascade-action] ep 02/14 train_loss=0.9500 val_exact=0.6200 sq_acc=0.9900 val_ppl=1.310\n',
        encoding='utf-8',
    )
    parsed = parse_training_logs([log_file])
    assert parsed['active'] is True
    assert parsed['active_stage_id'] == 'cascade-action'
    by_id = {s['id']: s for s in parsed['stages']}
    assert by_id['cascade-entity']['status'] == 'done'
    assert by_id['cascade-entity']['calibrated_val_exact'] == 0.9543
    assert by_id['cascade-action']['status'] == 'running'
    assert by_id['cascade-action']['latest']['status_query_acc'] == 0.99
