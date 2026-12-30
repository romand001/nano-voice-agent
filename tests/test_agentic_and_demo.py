"""Tests for AgenticHarness offline assembly, zero-key DemoSession CLI, and interactive web simulator API."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer
import pytest

from nano_voice_agent.config import load_config
from nano_voice_agent.demo.cli import (
    DemoSession,
    _RuleMockParamSelector,
    _RuleMockReadoutSelector,
    _RuleMockStepPlanner,
    _RuleMockTrigger,
)
from nano_voice_agent.demo.web import create_web_app
from nano_voice_agent.runtime.agentic import (
    AgenticHarness,
    JointStepperModel,
    JointStepperProtocol,
    ParamSelectorModel,
    ParamSelectorPrediction,
    ParamSelectorProtocol,
    ReadoutSelectorModel,
    ReadoutSelectorPrediction,
    ReadoutSelectorProtocol,
    SetStateModel,
    SetStateModelProtocol,
    SetStatePrediction,
    SpeakStateModel,
    SpeakStateModelProtocol,
    SpeakStatePrediction,
    StepPlannerModel,
    StepPlannerProtocol,
)
from nano_voice_agent.runtime.agentic.set_state import _ParamSelectorSpec
from nano_voice_agent.runtime.agentic.speak_state import _ReadoutSelectorSpec
from nano_voice_agent.runtime.agentic.stepper import _StepPlannerSpec
from nano_voice_agent.runtime.hub import resolve_local_model_dir
from nano_voice_agent.runtime.llm import DemoAnswerer, LLMQuery
from nano_voice_agent.sim.catalog import load_house_catalog, sample_house_episode_state
from nano_voice_agent.sim.env import AgenticEnv
from nano_voice_agent.sim.ha_sim import SimulatedHATools


def test_demo_answerer_zero_key_grounding() -> None:
    async def _run() -> None:
        llm = DemoAnswerer()
        resp = await llm.query(
            LLMQuery(
                system_prompt="Answer concisely.",
                prompt="Home data:\nLiving Room Floor Lamp: on, 75%, warm\n\nUser question:\nIs the floor lamp on?",
            )
        )
        assert not resp.error
        assert "Living Room Floor Lamp" in resp.output

    asyncio.run(_run())


def test_demo_session_executes_and_drops_accidental() -> None:
    async def _run() -> None:
        sess = DemoSession(seed=42, allow_mock=True)
        sess.sim.states["light.office_desk_lamp"]["state"] = "off"
        turn = await sess.run_command("turn on the office desk lamp")
        assert turn.trigger_action == "execute_now"
        assert [s["op"] for s in turn.steps] == ["set_state", "stop"]
        assert turn.steps[0]["entity_id"] == "light.office_desk_lamp"
        assert sess.sim.states["light.office_desk_lamp"]["state"] == "on"

        acc = await sess.run_command("oh sorry I wasn't talking to you")
        assert acc.trigger_action == "accidental"
        assert acc.state_diff == {}
        assert acc.reply == ""

    asyncio.run(_run())


def test_web_demo_api_roundtrip() -> None:
    async def _run() -> None:
        sess = DemoSession(seed=42, allow_mock=True)
        app = create_web_app(sess)
        async with TestClient(TestServer(app)) as client:
            r_index = await client.get("/")
            assert r_index.status == 200
            html = await r_index.text()
            assert "nano-voice-agent" in html
            assert "TriggerGate → StepPlanner ↔ ParamSelector / ReadoutSelector" in html
            assert "TriggerGate → EntitySelector → ActionSelector / ReadoutSelector" in html

            r_health = await client.get("/api/health")
            assert r_health.status == 200
            assert (await r_health.json())["ok"] is True

            r_state = await client.get("/api/state")
            assert r_state.status == 200
            state_payload = await r_state.json()
            assert len(state_payload["rooms"]) >= 8
            assert isinstance(state_payload["timers"], list)

            r_toggle = await client.post("/api/toggle", json={"entity_id": "light.office_desk_lamp"})
            assert r_toggle.status == 200
            toggle_payload = await r_toggle.json()
            assert toggle_payload["entity_id"] == "light.office_desk_lamp"

            r_run = await client.post("/api/run", json={"command": "turn on the office desk lamp"})
            assert r_run.status == 200
            run_payload = await r_run.json()
            assert run_payload["turn"]["trigger_action"] == "execute_now"
            assert isinstance(run_payload["timers"], list)

            r_reset = await client.post("/api/reset")
            assert r_reset.status == 200

    asyncio.run(_run())


def test_scheme1_naming_aliases_specs_and_env_compat(tmp_path: Path, monkeypatch: object) -> None:
    """Verify Scheme 1 class names, legacy aliases, meta.json arch compat, env fallback, and kwarg compat."""
    # 1. Verify runtime classes, names, and backwards-compatible aliases.
    assert StepPlannerModel is JointStepperModel
    assert ParamSelectorModel is SetStateModel
    assert ReadoutSelectorModel is SpeakStateModel
    assert StepPlannerProtocol is JointStepperProtocol
    assert ParamSelectorProtocol is SetStateModelProtocol
    assert ReadoutSelectorProtocol is SpeakStateModelProtocol
    assert ParamSelectorPrediction is SetStatePrediction
    assert ReadoutSelectorPrediction is SpeakStatePrediction
    assert StepPlannerModel.name == "step-planner"
    assert ParamSelectorModel.name == "param-selector"
    assert ReadoutSelectorModel.name == "readout-selector"

    # 2. Verify specs accept BOTH new Scheme 1 and legacy `meta.json` arch values and filenames.
    base_tokens = {"cls_id": 1, "sep_id": 2, "pad_id": 3}
    for arch in ("step_planner", "agentic_stepper"):
        d = tmp_path / f"planner_{arch}"
        d.mkdir()
        (d / "meta.json").write_text(
            json.dumps({**base_tokens, "arch": arch, "stop_id": 4, "answer_id": 5, "ent_id": 6}),
            encoding="utf-8",
        )
        assert _StepPlannerSpec.load(d).stop_id == 4

    for arch in ("param_selector", "agentic_set_state"):
        d = tmp_path / f"param_{arch}"
        d.mkdir()
        (d / "meta.json").write_text(
            json.dumps({**base_tokens, "arch": arch, "q_id": 4, "opt_id": 5, "noul_id": 6}),
            encoding="utf-8",
        )
        assert _ParamSelectorSpec.load(d).q_id == 4

    for arch in ("readout_selector", "agentic_speak_state"):
        d = tmp_path / f"readout_{arch}"
        d.mkdir()
        (d / "meta.json").write_text(
            json.dumps({**base_tokens, "arch": arch, "noul_id": 4}),
            encoding="utf-8",
        )
        assert _ReadoutSelectorSpec.load(d).noul_id == 4

    # 4. Verify preferred new env vars win over legacy env vars, and legacy env vars work as fallback.
    legacy_dir = tmp_path / "legacy_bundle"
    preferred_dir = tmp_path / "preferred_bundle"
    for folder in (legacy_dir, preferred_dir):
        folder.mkdir()
        (folder / "meta.json").write_text("{}", encoding="utf-8")
        (folder / "stepper.onnx").write_bytes(b"stub")

    for k in (
        "AGENTIC_PLANNER_MODEL_DIR",
        "AGENTIC_STEPPER_MODEL_DIR",
        "AGENTIC_PARAM_MODEL_DIR",
        "AGENTIC_SET_STATE_MODEL_DIR",
        "AGENTIC_READOUT_MODEL_DIR",
        "AGENTIC_SPEAK_STATE_MODEL_DIR",
    ):
        monkeypatch.delenv(k, raising=False)  # type: ignore[attr-defined]

    monkeypatch.setenv("AGENTIC_STEPPER_MODEL_DIR", str(legacy_dir))  # type: ignore[attr-defined]
    monkeypatch.setenv("AGENTIC_SET_STATE_MODEL_DIR", str(legacy_dir))  # type: ignore[attr-defined]
    monkeypatch.setenv("AGENTIC_SPEAK_STATE_MODEL_DIR", str(legacy_dir))  # type: ignore[attr-defined]
    cfg_legacy = load_config()
    assert cfg_legacy.agentic_dirs["stepper"] == str(legacy_dir)
    assert cfg_legacy.agentic_dirs["set_state"] == str(legacy_dir)
    assert cfg_legacy.agentic_dirs["speak_state"] == str(legacy_dir)
    assert cfg_legacy.cascade_dirs["speak_state"] == str(legacy_dir)
    assert resolve_local_model_dir("planner") == legacy_dir

    monkeypatch.setenv("AGENTIC_PLANNER_MODEL_DIR", str(preferred_dir))  # type: ignore[attr-defined]
    monkeypatch.setenv("AGENTIC_PARAM_MODEL_DIR", str(preferred_dir))  # type: ignore[attr-defined]
    monkeypatch.setenv("AGENTIC_READOUT_MODEL_DIR", str(preferred_dir))  # type: ignore[attr-defined]
    cfg_pref = load_config()
    assert cfg_pref.agentic_dirs["stepper"] == str(preferred_dir)
    assert cfg_pref.agentic_dirs["set_state"] == str(preferred_dir)
    assert cfg_pref.agentic_dirs["speak_state"] == str(preferred_dir)
    assert cfg_pref.cascade_dirs["speak_state"] == str(preferred_dir)
    assert resolve_local_model_dir("stepper") == preferred_dir

    # 5. Verify AgenticHarness.from_components and AgenticEnv accept both new and legacy kwargs.
    import random

    catalog = load_house_catalog()
    home = sample_house_episode_state(catalog, random.Random(11))
    entities = catalog.build_entities(SimulatedHATools(home.initial_states, home.forecasts), include_timer=True)
    planner = _RuleMockStepPlanner()
    param = _RuleMockParamSelector()
    readout = _RuleMockReadoutSelector()
    trig = _RuleMockTrigger()
    llm = DemoAnswerer()

    h_new = AgenticHarness.from_components(
        entities=entities,
        llm=llm,
        trigger_model=trig,
        planner_model=planner,
        param_model=param,
        readout_model=readout,
    )
    h_old = AgenticHarness.from_components(
        entities=entities,
        llm=llm,
        trigger_model=trig,
        stepper_model=planner,
        set_state_model=param,
        speak_state_model=readout,
    )
    assert h_new._stepper_model is planner and h_old._stepper_model is planner

    env_new = AgenticEnv(planner_model=planner, param_model=param, readout_model=readout)
    env_old = AgenticEnv(stepper=planner, set_state_model=param, speak_state_model=readout)
    assert env_new._stepper is planner and env_old._stepper is planner


def test_scheme1_training_student_aliases() -> None:
    """Verify Scheme 1 training student aliases resolve cleanly when PyTorch is installed."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from nano_voice_agent.training.agentic import (
        JointStepperStudent,
        ParamSelectorStudent,
        ReadoutSelectorStudent,
        SetStateStudent,
        SpeakStateStudent,
        StepPlannerStudent,
    )

    assert StepPlannerStudent is JointStepperStudent
    assert ParamSelectorStudent is SetStateStudent
    assert ReadoutSelectorStudent is SpeakStateStudent
