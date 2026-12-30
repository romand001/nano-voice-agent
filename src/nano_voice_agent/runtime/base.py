"""Base voice command harnesses (`BaseHarness`, `StreamingHarnessBase`) shared by Agentic and Cascade modes."""

from __future__ import annotations

import asyncio
from typing import Any, Literal, TypeAlias

from nano_voice_agent import config as config_mod
from nano_voice_agent.config import AppConfig
from nano_voice_agent.entities.entity import Entities, Entity, EntityData, EntityValue
from nano_voice_agent.entities.timer import TimerEntity
from nano_voice_agent.observability import data_log
from nano_voice_agent.observability.console import BOLD, GRAY, RED, YELLOW, paint
from nano_voice_agent.runtime.execution import (
    ACTION_STYLES,
    ActionExecutor,
    RunResult,
    execute_prompt_phrase,
    format_gate_probs,
    match_streaming_phrase,
    run_streaming_turn,
)
from nano_voice_agent.runtime.ha_adapter import HACatalog, HATools
from nano_voice_agent.runtime.llm import create_llm
from nano_voice_agent.settings import phrases
from nano_voice_agent.speech.streaming import (
    PhrasePromptPayload,
    PhraseScenePayload,
    StepDecision,
)
from nano_voice_agent.timers import Timers

InputType: TypeAlias = Literal['command', 'conversation', 'accidental']


def _short_model(name: str) -> str:
    """Strip any org prefix (e.g. `jhu-clsp/ettin-encoder-32m` -> `ettin-encoder-32m`) for concise logs."""
    return name.rsplit('/', 1)[-1]


def _model_label(model_obj: Any) -> str:
    """Return a loaded model's versioned `model_id` when present, else its short backbone name."""
    return getattr(model_obj, 'model_id', None) or _short_model(model_obj.model)


def _format_trigger_line(logged: dict[str, Any]) -> str:
    """Format one streaming trigger step summary from its `data_log.timed` fields."""
    tag = paint('[turn_end]', YELLOW) if logged.get('turn_end') else paint('[trigger]', GRAY)
    clause = logged.get('clause') or ''
    quoted = f'"{clause}"'
    padded = f'{quoted:<24}'
    if 'error' in logged:
        err = logged['error']
        return f'{tag} {padded} -> {paint(f"error: {err}", BOLD, RED)}'

    action = logged.get('action', 'wait')
    conf = logged.get('confidence', 0.0)
    clause_str = paint(padded, BOLD) if action != 'wait' else padded
    action_text = action if action == 'wait' else f'{action} {conf:.0%}'
    action_str = paint(action_text, *ACTION_STYLES.get(action, ()))
    probs_str = format_gate_probs(logged.get('gate_probs') or {}, action)
    return f'{tag} {clause_str} -> {action_str}  {probs_str}'


class S1Step:
    """One planned single-entity action step."""

    target: Entity
    data: EntityData | None
    values: dict[str, EntityValue]

    def __init__(self, name: str, target: Entity) -> None:
        self.name = name
        self.target = target
        self.data = None
        self.values = {}

    def __str__(self) -> str:
        return f'{self.name}: {self.target.friendly_name} ({self.values})'


class BaseHarness:
    """Shared catalog, timers, LLM, phrase snapshots, ActionExecutor, and turn logging."""

    streaming_enabled: bool = False

    def _init_common(
        self,
        cfg: AppConfig,
        *,
        ha_tools: HATools | None = None,
        hacatalog: HACatalog | None = None,
    ) -> None:
        """Initialize Home Assistant/simulator tools, LLM client, entity catalog, timers, prompts, and ActionExecutor."""
        self._hatools = ha_tools if ha_tools is not None else HATools(config=cfg)
        self._llm = create_llm(cfg)

        if hacatalog is None:
            raise ValueError('hacatalog is required; load HACatalog or SimulatedCatalog before constructing a harness')
        self._hacatalog = hacatalog
        self._entities: Entities = self._hacatalog.entities

        # Attach the in-memory timer entity.
        self.timers = Timers()
        timer = TimerEntity(self.timers)
        self._entities[timer.id] = timer

        # Resolve shared conversation and answer prompts from package resources.
        prompts_dir = config_mod.PACKAGE_ROOT / 'runtime' / 'prompts'
        self._conversation_system_prompt = (prompts_dir / 'system_prompt_conversation.md').read_text(encoding='utf-8')
        self._answer_system_prompt = (prompts_dir / 'system_prompt_answer.md').read_text(encoding='utf-8')

        # Shared execution engine for entity writes, scene phrases, LLM answers, and self-correction reverts.
        self._executor = ActionExecutor(
            self._entities,
            self._llm,
            self._answer_system_prompt,
            self._conversation_system_prompt,
        )

        self.catalog_hash = data_log.snapshot('catalogs', self.catalog_snapshot())

    @property
    def inventory(self) -> list[dict[str, Any]]:
        """Raw catalog inventory rows exposed for inspection."""
        return self._hacatalog.template_rows

    def catalog_snapshot(self) -> dict[str, Any]:
        """Serialize active entities and raw inventory rows for turn provenance logs."""
        entities: dict[str, Any] = {}
        for entity in self._entities:
            entry: dict[str, Any] = {
                'domain': entity.domain,
                'friendly_name': entity.friendly_name,
                'area_id': entity.area_id,
                'target_label': entity.target_label,
                'readable_properties': [prop.name for prop in entity.readable_properties],
                'writable_properties': [prop.name for prop in entity.writable_properties],
            }
            if hasattr(entity, 'lights'):
                entry['lights'] = [light.id for light in entity.lights]
            if hasattr(entity, 'automations'):
                entry['automations'] = list(entity.automations)
            if getattr(entity, 'volume_entity_id', None):
                entry['volume_entity_id'] = entity.volume_entity_id
            if getattr(entity, 'audio_companion_entity_id', None):
                entry['audio_companion_entity_id'] = entity.audio_companion_entity_id
            entities[entity.id] = entry
        return {'entities': entities, 'inventory': self._hacatalog.template_rows}

    def _area_names(self) -> dict[str, str]:
        """Map each area_id to its human-readable name."""
        return {
            row['area_id']: row['name']
            for row in self._hacatalog.template_rows
            if row.get('kind') == 'area' and row.get('area_id') and row.get('name')
        }

    def active_models_info(self) -> dict[str, Any]:
        """Return mapping of active NLU/LLM model identifiers loaded by this harness for traceability."""
        return {'llm': f'{self._llm.name}:{_short_model(self._llm.model)}'}

    def _note_snapshots(self) -> None:
        """Attach catalog, phrase snapshot hashes, and active model IDs to the active turn record."""
        if self.catalog_hash is not None:
            data_log.note(catalog=self.catalog_hash)
        if phrases_hash := phrases.snapshot_hash():
            data_log.note(phrases=phrases_hash)
        data_log.note_models(**self.active_models_info())

    async def aclose(self) -> None:
        """Release underlying LLM and HA client sessions."""
        if hasattr(self._llm, 'aclose'):
            await self._llm.aclose()
        if hasattr(self._hatools, 'aclose'):
            await self._hatools.aclose()


class StreamingHarnessBase(BaseHarness):
    """Shared streaming lifecycle, phrase dispatch, and Stage 1 trigger stepping for incremental harnesses."""

    streaming_enabled: bool = True

    async def _step_internal(
        self,
        state: str,
        *,
        clause_text: str = '',
        turn_end: bool = False,
        allow_phrases: bool = True,
    ) -> StepDecision:
        raise NotImplementedError

    async def execute(self, decision: StepDecision, state: str, clause_text: str) -> RunResult:
        raise NotImplementedError

    async def step(self, state: str, *, clause_text: str = '', turn_end: bool = False) -> StepDecision:
        """Evaluate one streamed word prefix or turn-end flush with phrase matching enabled."""
        return await self._step_internal(state, clause_text=clause_text, turn_end=turn_end, allow_phrases=True)

    async def _step_trigger(
        self,
        trigger_model: Any,
        event_type: str,
        state: str,
        *,
        clause_text: str = '',
        turn_end: bool = False,
        allow_phrases: bool = True,
    ) -> StepDecision:
        """Run Stage 1 `TriggerGateModel` prediction with phrase hold and turn telemetry."""
        from nano_voice_agent.speech.streaming import TriggerPayload

        phrase_input = clause_text or state
        if allow_phrases and (phrase_decision := match_streaming_phrase(self._entities, phrase_input, turn_end=turn_end)):
            return phrase_decision

        with data_log.timed(
            _format_trigger_line,
            event_type,
            provider=trigger_model.name,
            model=trigger_model.model,
            model_id=getattr(trigger_model, 'model_id', None),
            clause=phrase_input,
            state=state,
            turn_end=turn_end,
        ) as logged:
            pred = await asyncio.to_thread(trigger_model.predict, state, turn_end=turn_end)
            logged['should_trigger'] = bool(pred.should_trigger)
            logged['action'] = pred.action
            logged['confidence'] = round(pred.confidence, 4)
            logged['gate_probs'] = {k: round(v, 4) for k, v in pred.gate_probs.items()}

        return StepDecision(action=pred.action, payload=TriggerPayload(pred))

    async def _execute_phrase_payload(self, decision: StepDecision, effective_clause: str) -> RunResult | None:
        """Dispatch matched scene or prompt phrase payloads, returning None for non-phrase payloads."""
        payload = decision.payload
        if isinstance(payload, PhraseScenePayload):
            return await self._executor.activate_scene_phrase(payload.phrase, effective_clause)
        if isinstance(payload, PhrasePromptPayload):
            return await execute_prompt_phrase(
                payload.phrase,
                decision,
                lambda st, *, clause_text='', turn_end=False: self._step_internal(
                    st, clause_text=clause_text, turn_end=turn_end, allow_phrases=False
                ),
                self.execute,
            )
        return None

    async def run_result(self, input: str) -> RunResult:
        """Run one full text command through the streaming word stepper and turn-end flush."""
        self._note_snapshots()
        return await run_streaming_turn(input, self.step, self.execute)

    async def run(self, input: str) -> str:
        """Run one full text command and return its spoken reply."""
        return (await self.run_result(input)).speech
