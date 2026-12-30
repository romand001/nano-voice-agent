"""Closed-loop simulation environments for evaluating `AgenticHarness` and `CascadeHarness`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from nano_voice_agent.entities.entity import Entities
from nano_voice_agent.runtime.agentic.harness import AgenticHarness, AgenticLoopResult, _resolve_harness_context_mode
from nano_voice_agent.runtime.agentic.types import (
    ParamSelectorProtocol,
    ReadoutSelectorProtocol,
    StepPlannerProtocol,
    format_agentic_entity_texts,
)
from nano_voice_agent.runtime.cascade.harness import CascadeHarness, CascadeLoopResult
from nano_voice_agent.runtime.cascade.types import ActionSelectorProtocol, EntitySelectorProtocol
from nano_voice_agent.runtime.llm import LLM, LLMQuery, LLMResponse
from nano_voice_agent.runtime.trigger.types import TriggerGateProtocol, TriggerPrediction
from nano_voice_agent.sim.ha_sim import SimulatedHATools
from nano_voice_agent.speech.streaming import CompletedClause


class _NoopTriggerGate:
    """Placeholder trigger gate used when `AgenticEnv` runs `run_agent_loop()` directly."""

    name = 'sim-trigger'
    model = 'sim-trigger'

    def predict(self, state: str, *, turn_end: bool = False) -> TriggerPrediction:
        return TriggerPrediction(
            should_trigger=turn_end,
            action='execute_now' if turn_end else 'wait',
            confidence=1.0,
            gate_probs={'wait': 0.0 if turn_end else 1.0, 'execute_now': 1.0 if turn_end else 0.0},
        )


class _StubLLM(LLM):
    """Deterministic local LLM stub for offline simulation episodes."""

    name = 'sim-llm'

    def __init__(self, reply: str = 'Simulated answer.') -> None:
        super().__init__('sim-llm')
        self.reply = reply
        self.queries: list[LLMQuery] = []

    async def query(self, query: LLMQuery) -> LLMResponse:
        self.queries.append(query)
        return LLMResponse(output=self.reply)


@dataclass(frozen=True)
class SimScenario:
    """Declarative simulation episode specification and reward criteria."""

    command: str
    initial_states: Mapping[str, dict[str, Any]]
    expected_states: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    expected_spoken_substrings: tuple[str, ...] = ()
    expect_silent: bool = False
    prefer_deterministic_speak: bool = False
    max_get_states: int | None = None
    history: tuple[CompletedClause, ...] = ()
    forecasts: Mapping[tuple[str, str], list[dict[str, Any]]] = field(default_factory=dict)
    faults: Mapping[tuple[str, str], str] = field(default_factory=dict)
    valid_vacuum_areas: set[str] | None = None


@dataclass(frozen=True)
class EpisodeEval:
    """Structured rollout metrics and scalar reward from one `AgenticEnv` or `CascadeEnv` pass."""

    loop_result: AgenticLoopResult | CascadeLoopResult
    world_match: bool
    speech_match: bool
    unintended_writes: tuple[str, ...]
    get_state_count: int
    set_state_count: int
    speak_state_count: int
    llm_answer_count: int
    reward: float


def _state_matches(actual: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    """Check whether `actual` HA entity state satisfies all top-level and `attributes` assertions."""
    for key, val in expected.items():
        if key == 'attributes' and isinstance(val, Mapping):
            actual_attrs = actual.get('attributes') or {}
            for ak, av in val.items():
                if actual_attrs.get(ak) != av:
                    return False
        elif actual.get(key) != val:
            return False
    return True


def evaluate_episode(
    scenario: SimScenario,
    sim: SimulatedHATools,
    loop_result: AgenticLoopResult | CascadeLoopResult,
) -> EpisodeEval:
    """Score one completed agentic or cascade turn against `scenario`'s target world state and speech goals."""
    final_states = sim.snapshot_states()

    # 1. Verify expected final states on all target entities.
    world_match = all(
        eid in final_states and _state_matches(final_states[eid], exp)
        for eid, exp in scenario.expected_states.items()
    )

    # 2. Detect unintended mutations on any entity not listed in `expected_states`.
    expected_ids = set(scenario.expected_states)
    unintended: list[str] = []
    for eid, before in scenario.initial_states.items():
        if eid in expected_ids:
            continue
        if final_states.get(eid) != before:
            unintended.append(eid)
    if unintended:
        world_match = False

    # 3. Verify spoken output (either silence or required deterministic/LLM content).
    speech = (loop_result.result.speech or '').strip()
    if scenario.expect_silent:
        speech_match = speech == ''
    elif scenario.expected_spoken_substrings:
        speech_low = speech.lower()
        speech_match = all(sub.lower() in speech_low for sub in scenario.expected_spoken_substrings)
    else:
        speech_match = True

    # 4. Compute step counts and shaped reward for RL / benchmark evaluation.
    get_count = sum(1 for s in loop_result.steps if s.op == 'get_state')
    set_count = sum(1 for s in loop_result.steps if s.op == 'set_state')
    speak_count = sum(1 for s in loop_result.steps if s.op == 'speak_state')
    llm_count = sum(1 for s in loop_result.steps if s.op == 'answer')

    reward = 1.0 if (world_match and speech_match) else 0.0
    reward -= 0.5 * len(unintended)
    if scenario.max_get_states is not None and get_count > scenario.max_get_states:
        reward -= 0.05 * (get_count - scenario.max_get_states)
    else:
        reward -= 0.02 * get_count
    if scenario.prefer_deterministic_speak and llm_count > 0:
        reward -= 0.05 * llm_count

    return EpisodeEval(
        loop_result=loop_result,
        world_match=world_match,
        speech_match=speech_match,
        unintended_writes=tuple(unintended),
        get_state_count=get_count,
        set_state_count=set_count,
        speak_state_count=speak_count,
        llm_answer_count=llm_count,
        reward=round(reward, 4),
    )


class _SimCatalog:
    """Minimal `HACatalog`-compatible wrapper holding pre-built simulated `Entities`."""

    def __init__(self, entities: Entities, area_names: Mapping[str, str], ha_tools: SimulatedHATools) -> None:
        self.entities = entities
        self.ha_tools = ha_tools
        self.template_rows = [
            {'kind': 'area', 'area_id': aid, 'name': name}
            for aid, name in area_names.items()
        ]


class AgenticEnv:
    """Closed-loop episode runner executing real `AgenticHarness` against `SimulatedHATools`."""

    def __init__(
        self,
        *,
        planner_model: StepPlannerProtocol | None = None,
        param_model: ParamSelectorProtocol | None = None,
        readout_model: ReadoutSelectorProtocol | None = None,
        stepper: StepPlannerProtocol | None = None,
        stepper_model: StepPlannerProtocol | None = None,
        set_state_model: ParamSelectorProtocol | None = None,
        speak_state_model: ReadoutSelectorProtocol | None = None,
        trigger: TriggerGateProtocol | None = None,
        llm: LLM | None = None,
        max_steps: int = 8,
        context_mode: str | None = None,
    ) -> None:
        # Resolve preferred Scheme 1 kwargs with backwards-compatible fallback to legacy kwargs.
        resolved_planner = (
            planner_model
            if planner_model is not None
            else (stepper_model if stepper_model is not None else stepper)
        )
        resolved_param = param_model if param_model is not None else set_state_model
        resolved_readout = readout_model if readout_model is not None else speak_state_model
        if resolved_planner is None:
            raise TypeError("AgenticEnv() missing required argument: 'planner_model'")
        if resolved_param is None:
            raise TypeError("AgenticEnv() missing required argument: 'param_model'")
        if resolved_readout is None:
            raise TypeError("AgenticEnv() missing required argument: 'readout_model'")

        self._stepper = resolved_planner
        self._set_state_model = resolved_param
        self._speak_state_model = resolved_readout
        self._trigger: TriggerGateProtocol = trigger or _NoopTriggerGate()
        self._llm: LLM = llm or _StubLLM()
        self._max_steps = max_steps
        self._context_mode = _resolve_harness_context_mode(
            context_mode, resolved_planner, resolved_param, resolved_readout
        )

    async def run_episode(
        self,
        scenario: SimScenario,
        entities_factory,
        *,
        area_names: Mapping[str, str] | None = None,
    ) -> EpisodeEval:
        """Instantiate fresh simulated HA + entities, run `AgenticHarness`, and return `EpisodeEval`."""
        sim = SimulatedHATools(
            scenario.initial_states,
            scenario.forecasts,
            faults=scenario.faults,
            valid_vacuum_areas=scenario.valid_vacuum_areas,
        )
        entities: Entities = entities_factory(sim)
        area_map = dict(area_names or {})
        catalog = _SimCatalog(entities, area_map, sim)

        # Build AgenticHarness directly using the simulated catalog and injected S1/LLM components.
        harness = AgenticHarness.__new__(AgenticHarness)
        harness._hatools = sim  # type: ignore[assignment]
        harness._llm = self._llm
        harness._hacatalog = catalog  # type: ignore[assignment]
        harness._entities = entities
        from nano_voice_agent.runtime.execution import ActionExecutor
        from nano_voice_agent.timers import Timers
        import nano_voice_agent.config as config_mod

        harness.timers = entities['harness.timer']._timers if 'harness.timer' in entities else Timers()
        prompts_dir = config_mod.PACKAGE_ROOT / 'runtime' / 'prompts'
        harness._conversation_system_prompt = (
            prompts_dir / 'system_prompt_conversation.md'
        ).read_text(encoding='utf-8')
        harness._answer_system_prompt = (
            prompts_dir / 'system_prompt_answer.md'
        ).read_text(encoding='utf-8')
        harness._executor = ActionExecutor(
            harness._entities,
            harness._llm,
            harness._answer_system_prompt,
            harness._conversation_system_prompt,
        )
        harness.catalog_hash = None
        harness._max_steps = self._max_steps
        harness._trigger_model = self._trigger
        harness._stepper_model = self._stepper
        harness._set_state_model = self._set_state_model
        harness._speak_state_model = self._speak_state_model
        harness._context_mode = self._context_mode
        harness._entity_texts = format_agentic_entity_texts(
            harness._entities, area_map, context_mode=self._context_mode
        )

        try:
            loop_result = await harness.run_agent_loop(
                scenario.command,
                history=scenario.history,
                max_steps=self._max_steps,
            )
            return evaluate_episode(scenario, sim, loop_result)
        finally:
            if 'harness.timer' in entities:
                timers = entities['harness.timer']._timers
                while timers.cancel_next() is not None:
                    pass


class CascadeEnv:
    """Closed-loop episode runner executing real `CascadeHarness` against `SimulatedHATools`."""

    def __init__(
        self,
        *,
        entity_model: EntitySelectorProtocol,
        action_model: ActionSelectorProtocol,
        readout_model: ReadoutSelectorProtocol | None = None,
        speak_state_model: ReadoutSelectorProtocol | None = None,
        trigger: TriggerGateProtocol | None = None,
        llm: LLM | None = None,
    ) -> None:
        resolved_readout = readout_model if readout_model is not None else speak_state_model
        if resolved_readout is None:
            raise TypeError("CascadeEnv() missing required argument: 'readout_model'")
        self._entity_model = entity_model
        self._action_model = action_model
        self._speak_state_model = resolved_readout
        self._trigger: TriggerGateProtocol = trigger or _NoopTriggerGate()
        self._llm: LLM = llm or _StubLLM()
        self._indexed_key: tuple[tuple[str, str], ...] | None = None

    async def run_episode(
        self,
        scenario: SimScenario,
        entities_factory,
        *,
        area_names: Mapping[str, str] | None = None,
    ) -> EpisodeEval:
        """Instantiate fresh simulated HA + entities, run `CascadeHarness`, and return `EpisodeEval`."""
        sim = SimulatedHATools(
            scenario.initial_states,
            scenario.forecasts,
            faults=scenario.faults,
            valid_vacuum_areas=scenario.valid_vacuum_areas,
        )
        entities: Entities = entities_factory(sim)
        area_map = dict(area_names or {})

        # Re-index catalog only when entity IDs/names change across episodes (huge speedup on 400-ep eval).
        catalog_key = tuple((str(e.id), str(e.friendly_name)) for e in entities)
        re_index = catalog_key != self._indexed_key
        if re_index:
            self._entity_model.index_entities(list(entities), area_map)
            self._indexed_key = catalog_key

        harness = CascadeHarness.from_components(
            entities=entities,
            llm=self._llm,
            trigger_model=self._trigger,
            entity_model=self._entity_model,
            action_model=self._action_model,
            readout_model=self._speak_state_model,
            area_names=area_map,
            index_entities=False,
        )
        harness._hatools = sim  # type: ignore[assignment]

        try:
            loop_result = await harness.run_cascade(
                scenario.command,
                history=scenario.history,
                turn_end=True,
                has_acted=False,
            )
            return evaluate_episode(scenario, sim, loop_result)
        finally:
            if 'harness.timer' in entities:
                timers = entities['harness.timer']._timers
                while timers.cancel_next() is not None:
                    pass
