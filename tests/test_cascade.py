"""Unit tests for the 3-Stage Cascade runtime, CascadeEnv, data derivation, MLOps track, and dual-mode demo."""

from __future__ import annotations

import asyncio
from pathlib import Path
import random
from typing import Any

from aiohttp.test_utils import TestClient, TestServer
import pytest

from nano_voice_agent.demo.cli import DemoSession
from nano_voice_agent.demo.web import create_web_app
from nano_voice_agent.mlops.engine import default_engine
from nano_voice_agent.mlops.store import StageStore
from nano_voice_agent.runtime.agentic.types import ReadoutSelectorPrediction
from nano_voice_agent.runtime.cascade.harness import CascadeHarness
from nano_voice_agent.runtime.cascade.types import (
    ActionPrediction,
    CASCADE_RERANKER_TOP_K,
    EntitySelection,
    STATUS_QUERY_QUESTION_NAME,
    ensure_status_query_question,
    format_cascade_action_context,
)
from nano_voice_agent.runtime.llm import LLM, LLMQuery, LLMResponse
from nano_voice_agent.runtime.trigger.types import TriggerPrediction
from nano_voice_agent.runtime.types import Choice, ChoiceAnswer, NoulAnswer, SystemOneResponse
from nano_voice_agent.sim.catalog import load_house_catalog, sample_house_episode_state
from nano_voice_agent.sim.env import CascadeEnv, SimScenario
from nano_voice_agent.sim.ha_sim import SimulatedHATools
from nano_voice_agent.training.agentic.data_gen import sample_episodes


class _StubTrigger:
    name = 'stub-trigger'
    model = 'stub'

    def predict(self, state: str, *, turn_end: bool = False) -> TriggerPrediction:
        del state
        return TriggerPrediction(turn_end, 'execute_now' if turn_end else 'wait', 0.99, {'execute_now': 0.99})


class _StubEntity:
    name = 'stub-entity'
    model = 'stub'

    def __init__(self, mapping: dict[str, tuple[str, ...]]) -> None:
        self._mapping = mapping
        self.indexed_count = 0

    def index_entities(self, entities: Any, area_names: dict[str, str] | None = None) -> None:
        del area_names
        self.indexed_count = len(list(entities))

    def select(self, context: str, *, top_k: int = CASCADE_RERANKER_TOP_K) -> EntitySelection:
        del top_k
        low = context.lower()
        for key, eids in self._mapping.items():
            if key in low:
                return EntitySelection(
                    entity_ids=eids,
                    confidence=0.95 if eids else 0.90,
                    scores={eid: 0.95 for eid in eids},
                    top_k=tuple((eid, 0.95) for eid in eids),
                )
        return EntitySelection(entity_ids=(), confidence=0.90)


class _StubAction:
    name = 'stub-action'
    model = 'stub'

    def __init__(self) -> None:
        self.seen_contexts: list[str] = []

    def predict_batch(self, items: Any) -> list[ActionPrediction]:
        return [self.predict(ctx, qs, entity_domain=dom) for ctx, qs, dom in items]

    def predict(self, context: str, questions: Any, *, entity_domain: str = '') -> ActionPrediction:
        del entity_domain
        self.seen_contexts.append(context)
        low = context.lower()
        # Status query routing test.
        if 'status' in low or 'is the patio camera' in low:
            return ActionPrediction(response=SystemOneResponse(), is_status_query=True, status_query_confidence=0.94)
        # Cross-entity conditional test: only dim floor lamp when TV is playing.
        if 'set living room floor lamp:' in low and 'if the tv is playing' in low:
            if 'living room tv: playing' in low:
                resp = SystemOneResponse({
                    'include_brightness': NoulAnswer(1.0),
                    'brightness': ChoiceAnswer([Choice('dim', 0.96)]),
                })
                return ActionPrediction(response=resp, is_status_query=False, status_query_confidence=0.05)
            return ActionPrediction(response=SystemOneResponse(), is_status_query=False, status_query_confidence=0.05)
        # Direct power write test.
        if 'set office desk lamp:' in low and 'include_power' in questions:
            resp = SystemOneResponse({
                'include_power': NoulAnswer(1.0),
                'power': ChoiceAnswer([Choice('on', 0.98)]),
            })
            return ActionPrediction(response=resp, is_status_query=False, status_query_confidence=0.02)
        return ActionPrediction(response=SystemOneResponse(), is_status_query=False, status_query_confidence=0.05)


class _StubReadout:
    name = 'stub-readout'
    model = 'stub'
    context_mode = 'compressed'

    def predict(self, context: str, questions: Any) -> ReadoutSelectorPrediction:
        low = context.lower()
        resp = SystemOneResponse()
        # Specific future forecast -> all-False so Cascade escalates cleanly to the LLM.
        if 'snow this week' in low or 'rain jacket' in low:
            for q in questions:
                resp[q] = NoulAnswer(0.05)
            return ReadoutSelectorPrediction(response=resp)
        for q in questions:
            resp[q] = NoulAnswer(0.95 if q in ('speak_power', 'speak_temperature', 'speak_condition', 'speak_daily') else 0.05)
        return ReadoutSelectorPrediction(response=resp)


class _RecordingLLM(LLM):
    def __init__(self) -> None:
        super().__init__('stub-llm')
        self.queries: list[LLMQuery] = []

    async def query(self, query: LLMQuery) -> LLMResponse:
        self.queries.append(query)
        return LLMResponse(output='LLM forecast answer.')


def test_cascade_harness_writes_conditionals_and_weather_routing() -> None:
    async def _run() -> None:
        catalog = load_house_catalog()
        home = sample_house_episode_state(catalog, random.Random(7))
        home.initial_states['light.office_desk_lamp']['state'] = 'off'
        home.initial_states['media_player.living_room_tv']['state'] = 'playing'
        home.initial_states['light.living_room_floor_lamp']['state'] = 'on'
        home.initial_states['light.living_room_floor_lamp']['attributes']['brightness'] = 204
        sim = SimulatedHATools(home.initial_states, home.forecasts)
        entities = catalog.build_entities(sim, include_timer=True)

        ent_stub = _StubEntity({
            'desk lamp': ('light.office_desk_lamp',),
            'if the tv is playing': ('media_player.living_room_tv', 'light.living_room_floor_lamp'),
            'patio camera': ('switch.patio_camera',),
            'weather right now': ('weather.home_weather_current',),
            'snow this week': ('weather.home_weather_daily',),
            'ounces in a pound': (),
        })
        act_stub = _StubAction()
        llm = _RecordingLLM()
        harness = CascadeHarness.from_components(
            entities=entities,
            llm=llm,
            trigger_model=_StubTrigger(),
            entity_model=ent_stub,
            action_model=act_stub,
            readout_model=_StubReadout(),
            area_names=catalog.area_names,
        )
        assert ent_stub.indexed_count == len(entities)

        # Verify legacy `speak_state_model` kwarg remains backwards-compatible.
        legacy_harness = CascadeHarness.from_components(
            entities=entities,
            llm=llm,
            trigger_model=_StubTrigger(),
            entity_model=ent_stub,
            action_model=act_stub,
            speak_state_model=_StubReadout(),
            area_names=catalog.area_names,
            index_entities=False,
        )
        assert legacy_harness._speak_state_model.name == 'stub-readout'

        # 1. Direct write succeeds silently.
        r1 = await harness.run_cascade('turn on the office desk lamp')
        assert sim.states['light.office_desk_lamp']['state'] == 'on'
        assert r1.result.speech == ''
        assert any(s.op == 'set_state' for s in r1.steps)

        # 2. Cross-entity conditional true injects peer TV state into floor lamp context and dims it.
        r2 = await harness.run_cascade('if the TV is playing, dim the living room floor lamp')
        assert any('Living Room TV: playing' in c for c in act_stub.seen_contexts)
        assert sim.states['light.living_room_floor_lamp']['attributes']['brightness'] < 204
        assert r2.result.speech == ''

        # 3. Local device status routes through ReadoutSelectorModel without calling LLM.
        r3 = await harness.run_cascade('is the patio camera paused?')
        assert r3.result.speech
        assert len(llm.queries) == 0
        assert any(s.op == 'speak_state' for s in r3.steps)

        # 4. Local current weather routes through ReadoutSelectorModel without calling LLM.
        r4 = await harness.run_cascade("what's the weather right now?")
        assert r4.result.speech
        assert len(llm.queries) == 0
        assert any(s.op == 'speak_state' for s in r4.steps)

        # 5. Specific future weather query returns all-False from ReadoutSelector and escalates cleanly to LLM.
        r5 = await harness.run_cascade('should I plan for snow this week?')
        assert r5.result.speech == 'LLM forecast answer.'
        assert len(llm.queries) == 1
        assert any(s.op == 'answer' for s in r5.steps)

        # 6. Pure out-of-catalog question (`none`) escalates to LLM on turn end.
        r6 = await harness.run_cascade('how many ounces in a pound?', turn_end=True, has_acted=False)
        assert r6.result.speech == 'LLM forecast answer.'
        assert len(llm.queries) == 2

    asyncio.run(_run())


def test_cascade_data_derivation_and_speak_negatives() -> None:
    pytest.importorskip('torch')
    from nano_voice_agent.training.cascade.data import (
        augment_speak_examples_with_answer_negatives,
        derive_cascade_datasets,
    )

    catalog = load_house_catalog()
    episodes = sample_episodes(50, seed=123, catalog=catalog)
    ent_ex, act_ex, sp_neg, entity_texts, _area_names = derive_cascade_datasets(episodes)

    assert len(ent_ex) == 50
    assert len(act_ex) >= 20
    assert len(entity_texts) == 55
    assert all(STATUS_QUERY_QUESTION_NAME in a.targets for a in act_ex)

    augmented = augment_speak_examples_with_answer_negatives([], sp_neg, episodes, neg_repeat=2)
    assert any(ex.family == 'generic_weather_hourly' for ex in augmented)
    assert any(ex.family == 'generic_weather_daily' for ex in augmented)


def test_cascade_env_and_data_derivation_and_track_registration() -> None:
    catalog = load_house_catalog()

    # Verify peer G: context formatting helper and status-query question augmentation.
    ctx = format_cascade_action_context('cmd', 'Desk Lamp', 'Desk Lamp: on', peer_states=['TV: playing'])
    assert 'G:Desk Lamp: on' in ctx and 'G:TV: playing' in ctx and ctx.endswith('Set Desk Lamp:')
    qs = ensure_status_query_question({'include_power': {'type': 'noul', 'instructions': 'set power?'}})
    assert any(q['name'] == STATUS_QUERY_QUESTION_NAME for q in qs)

    # Verify CascadeEnv scores episodes identically to AgenticEnv.
    async def _run_env() -> None:
        home = sample_house_episode_state(catalog, random.Random(9))
        home.initial_states['light.office_desk_lamp']['state'] = 'off'
        scen = SimScenario(
            command='turn on the office desk lamp',
            initial_states=home.initial_states,
            expected_states={'light.office_desk_lamp': {'state': 'on'}},
            expect_silent=True,
        )
        env = CascadeEnv(
            entity_model=_StubEntity({'desk lamp': ('light.office_desk_lamp',)}),
            action_model=_StubAction(),
            readout_model=_StubReadout(),
        )
        # Legacy `speak_state_model` kwarg stays backwards-compatible too.
        legacy_env = CascadeEnv(
            entity_model=_StubEntity({'desk lamp': ('light.office_desk_lamp',)}),
            action_model=_StubAction(),
            speak_state_model=_StubReadout(),
        )
        assert legacy_env._speak_state_model.name == 'stub-readout'
        ev = await env.run_episode(scen, home.build_entities, area_names=catalog.area_names)
        assert ev.world_match is True
        assert ev.speech_match is True
        assert ev.unintended_writes == ()
        assert ev.set_state_count == 1

    asyncio.run(_run_env())

    # Verify `cascade` track is registered in default MLOps engine.
    eng = default_engine(store=StageStore(Path.cwd() / '.pytest_tmp_cascade_store'))
    try:
        track_ids = {t['track_id'] for t in eng.list_tracks()}
        assert {'agentic', 'trigger', 'cascade'}.issubset(track_ids)
        cascade_stages = [s.stage_id for s in eng.get_track('cascade').stages]
        assert cascade_stages == ['01_prepare_cascade_data', '02_train_cascade', '03_export_eval', '04_deploy']
    finally:
        import shutil

        shutil.rmtree(Path.cwd() / '.pytest_tmp_cascade_store', ignore_errors=True)


def test_demo_session_and_web_mode_switch_cascade() -> None:
    async def _run() -> None:
        sess = DemoSession(seed=42, mode='cascade', allow_mock=True)
        sess.sim.states['light.office_desk_lamp']['state'] = 'off'
        turn = await sess.run_command('turn on the office desk lamp')
        assert turn.harness_mode == 'cascade'
        assert turn.trigger_action == 'execute_now'
        assert sess.sim.states['light.office_desk_lamp']['state'] == 'on'

        app = create_web_app(sess)
        async with TestClient(TestServer(app)) as client:
            r_state = await client.get('/api/state')
            assert (await r_state.json())['harness_mode'] == 'cascade'
            r_switch = await client.post('/api/mode', json={'mode': 'agentic'})
            assert r_switch.status == 200
            assert (await r_switch.json())['harness_mode'] == 'agentic'

    asyncio.run(_run())
