"""Modernized 3-Stage Cascade voice harness (`TriggerGate` -> `EntitySelector` -> HA fetch -> `ActionSelector` / `ReadoutSelector`)."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
import time
from typing import Any

from nano_voice_agent.config import AppConfig, REPO_ROOT, load_config
from nano_voice_agent.entities.entity import Entities, Entity, EntityData
from nano_voice_agent.observability import data_log
from nano_voice_agent.observability.console import BOLD, BRIGHT_BLUE, CYAN, GRAY, GREEN, MAGENTA, RED, YELLOW, paint
from nano_voice_agent.runtime.agentic.types import ReadoutSelectorPrediction, ReadoutSelectorProtocol
from nano_voice_agent.runtime.base import StreamingHarnessBase, _model_label, _short_model
from nano_voice_agent.runtime.cascade.types import (
    ActionPrediction,
    ActionSelectorProtocol,
    EntitySelection,
    EntitySelectorProtocol,
    format_cascade_action_context,
    format_cascade_entity_context,
    format_cascade_speak_context,
)
from nano_voice_agent.runtime.execution import (
    ActionExecutor,
    RunResult,
    WriteOp,
    fill_missing_answers,
    print_execution_banner,
    print_report_lines,
    serialize_answers,
)
from nano_voice_agent.runtime.ha_adapter import HACatalog, HATools
from nano_voice_agent.runtime.trigger.types import TriggerGateProtocol, TriggerPrediction
from nano_voice_agent.speech.streaming import CompletedClause, StepDecision, TriggerPayload


@dataclass(frozen=True)
class CascadeStepRecord:
    """Structured record of one Cascade stage step for closed-loop evaluation and demo tracing."""

    op: str  # 'select_entity' | 'get_state' | 'set_state' | 'speak_state' | 'answer' | 'noop'
    entity_id: str | None
    trace_line: str = ''
    ok: bool = True


@dataclass(frozen=True)
class CascadeLoopResult:
    """Complete outcome of one Cascade execution pass, mirroring `AgenticLoopResult` for unified evaluation."""

    result: RunResult
    steps: tuple[CascadeStepRecord, ...] = ()


def _format_entity_line(logged: dict[str, Any]) -> str:
    """Format one Stage 2 entity selection summary from its `data_log.timed` fields."""
    tag = paint('[entity]', CYAN)
    if 'error' in logged:
        err = logged['error']
        return f'{tag} {paint(f"error: {err}", BOLD, RED)}'

    targets = logged.get('targets') or ([logged['target']] if logged.get('target') else [])
    conf = logged.get('confidence', 0.0)
    if not targets:
        return f'{tag} {paint("none", YELLOW)} ({conf:.0%})'

    names = logged.get('target_names') or []
    if len(targets) == 1:
        target = targets[0]
        label = (names[0] if names else logged.get('target_name')) or target
        return f'{tag} {paint(f"{label} ({conf:.0%})", BOLD, BRIGHT_BLUE)} {paint(f"({target})", GRAY)}'

    scores = logged.get('scores') or {}
    parts = [
        f'{paint(f"{(names[idx] if idx < len(names) and names[idx] else eid)} ({scores.get(eid, conf):.0%})", BOLD, BRIGHT_BLUE)} '
        f'{paint(f"({eid})", GRAY)}'
        for idx, eid in enumerate(targets)
    ]
    return f'{tag} {", ".join(parts)}'


def _format_action_line(logged: dict[str, Any]) -> str:
    """Format one Stage 3 action selection summary from its `data_log.timed` fields."""
    tag = paint('[action]', GREEN)
    if 'error' in logged:
        err = logged['error']
        return f'{tag} {paint(f"error: {err}", BOLD, RED)}'

    label = logged.get('target_name') or logged.get('target') or ''
    if logged.get('is_status_query'):
        sq_conf = logged.get('status_query_confidence', 0.0)
        return f'{tag} {paint(label, BOLD, BRIGHT_BLUE)} -> {paint(f"status_query ({sq_conf:.0%})", BOLD, MAGENTA)}'
    return f'{tag} {paint(label, BOLD, BRIGHT_BLUE)}'


def _format_speak_line(logged: dict[str, Any]) -> str:
    """Format one local `ReadoutSelectorModel` readout summary."""
    tag = paint('[speak_state]', MAGENTA)
    if 'error' in logged:
        err = logged['error']
        return f'{tag} {paint(f"error: {err}", BOLD, RED)}'
    label = logged.get('target_name') or logged.get('target') or ''
    return f'{tag} {paint(label, BOLD, BRIGHT_BLUE)}'


class CascadeHarness(StreamingHarnessBase):
    """Feed-forward 3-Stage Cascade: TriggerGate -> EntitySelector -> HA fetch -> ActionSelector / ReadoutSelector."""

    def __init__(
        self,
        *,
        config: AppConfig | None = None,
        ha_tools: HATools | None = None,
        hacatalog: HACatalog | None = None,
        _trigger: TriggerGateProtocol | None = None,
        _entity: EntitySelectorProtocol | None = None,
        _action: ActionSelectorProtocol | None = None,
        _readout: ReadoutSelectorProtocol | None = None,
        _speak_state: ReadoutSelectorProtocol | None = None,
    ) -> None:
        cfg = config if config is not None else load_config()
        self._init_common(cfg, ha_tools=ha_tools, hacatalog=hacatalog)

        readout = _readout if _readout is not None else _speak_state

        # Lazily instantiate OpenVINO stage models only when not injected so tests/simulators run torch-free.
        if _trigger is None:
            from nano_voice_agent.runtime.trigger.model import TriggerGateModel

            _trigger = TriggerGateModel(TriggerGateModel.resolve_model_dir(cfg.cascade_dirs.get('trigger'), REPO_ROOT))
        if _entity is None:
            from nano_voice_agent.runtime.cascade.entity import EntitySelectorModel

            _entity = EntitySelectorModel(EntitySelectorModel.resolve_model_dir(cfg.cascade_dirs.get('entity'), REPO_ROOT))
        if _action is None:
            from nano_voice_agent.runtime.cascade.action import ActionSelectorModel

            _action = ActionSelectorModel(ActionSelectorModel.resolve_model_dir(cfg.cascade_dirs.get('action'), REPO_ROOT))
        if readout is None:
            from nano_voice_agent.runtime.agentic.speak_state import ReadoutSelectorModel

            readout = ReadoutSelectorModel(
                ReadoutSelectorModel.resolve_model_dir(cfg.cascade_dirs.get('speak_state'), REPO_ROOT)
            )

        self._trigger_model: TriggerGateProtocol = _trigger
        self._entity_model: EntitySelectorProtocol = _entity
        self._action_model: ActionSelectorProtocol = _action
        self._speak_state_model: ReadoutSelectorProtocol = readout

        # Pre-index the active catalog into Stage 2's L2-normalized bi-encoder bank once at startup.
        self._entity_model.index_entities(self._entities, area_names=self._area_names())

    @classmethod
    def from_components(
        cls,
        *,
        entities: Entities,
        llm: Any,
        trigger_model: TriggerGateProtocol,
        entity_model: EntitySelectorProtocol,
        action_model: ActionSelectorProtocol,
        readout_model: ReadoutSelectorProtocol | None = None,
        speak_state_model: ReadoutSelectorProtocol | None = None,
        area_names: dict[str, str] | None = None,
        index_entities: bool = True,
    ) -> CascadeHarness:
        """Construct an offline/simulator `CascadeHarness` directly from in-memory entities and models."""
        from nano_voice_agent import config as config_mod

        resolved_readout = readout_model if readout_model is not None else speak_state_model
        if resolved_readout is None:
            raise TypeError("CascadeHarness.from_components() missing required argument: 'readout_model'")

        inst = cls.__new__(cls)
        inst._entities = entities
        inst._llm = llm
        inst._trigger_model = trigger_model
        inst._entity_model = entity_model
        inst._action_model = action_model
        inst._speak_state_model = resolved_readout
        prompts_dir = config_mod.PACKAGE_ROOT / 'runtime' / 'prompts'
        inst._conversation_system_prompt = (prompts_dir / 'system_prompt_conversation.md').read_text(encoding='utf-8')
        inst._answer_system_prompt = (prompts_dir / 'system_prompt_answer.md').read_text(encoding='utf-8')
        inst._executor = ActionExecutor(
            entities,
            llm,
            inst._answer_system_prompt,
            inst._conversation_system_prompt,
        )
        inst.catalog_hash = None
        if index_entities:
            inst._entity_model.index_entities(list(entities), area_names=area_names or {})
        return inst

    def active_models_info(self) -> dict[str, Any]:
        """Return active model identifiers for trigger, entity, action, speak_state, and LLM."""
        return {
            'harness': 'cascade',
            'trigger': _model_label(self._trigger_model),
            'entity': _model_label(self._entity_model),
            'action': _model_label(self._action_model),
            'speak_state': _model_label(self._speak_state_model),
            **super().active_models_info(),
        }

    def __str__(self) -> str:
        return (
            f'cascade: trigger={_short_model(self._trigger_model.model)} '
            f'entity={_short_model(self._entity_model.model)} '
            f'action={_short_model(self._action_model.model)} '
            f'speak_state={_short_model(self._speak_state_model.model)} '
            f'{self._llm.name}={_short_model(self._llm.model)}'
        )

    async def _step_internal(
        self,
        state: str,
        *,
        clause_text: str = '',
        turn_end: bool = False,
        allow_phrases: bool = True,
    ) -> StepDecision:
        """Run Stage 1 streaming `TriggerGateModel` on each incoming ASR word or turn-end flush."""
        return await self._step_trigger(
            self._trigger_model,
            'cascade_trigger',
            state,
            clause_text=clause_text,
            turn_end=turn_end,
            allow_phrases=allow_phrases,
        )

    async def _resolve_status_target(
        self,
        entity: Entity,
        data: EntityData,
        clause_text: str,
        history: Sequence[CompletedClause],
        *,
        allow_llm_on_empty: bool = True,
    ) -> tuple[str | None, tuple[Entity, str] | None, CascadeStepRecord]:
        """Handle a read-only or status-query entity locally via `ReadoutSelectorModel`, or escalate to LLM."""
        speak_qs = entity.speak_questions()
        if speak_qs:
            speak_ctx = format_cascade_speak_context(clause_text, entity.friendly_name, history)
            with data_log.timed(
                _format_speak_line,
                'cascade_speak_state',
                provider=self._speak_state_model.name,
                model=self._speak_state_model.model,
                model_id=getattr(self._speak_state_model, 'model_id', None),
                target=entity.id,
                target_name=entity.friendly_name,
                context=speak_ctx,
            ) as logged:
                speak_pred: ReadoutSelectorPrediction = await asyncio.to_thread(
                    self._speak_state_model.predict,
                    speak_ctx,
                    speak_qs,
                )
                logged['answers'] = serialize_answers(speak_pred.response)

            filled = fill_missing_answers(speak_qs, speak_pred.response)
            selected_props = entity.parse_speak(filled)

            # Empty selection escalates to LLM only for forecasts or multi-entity comparisons; single devices use default readout.
            if selected_props or not allow_llm_on_empty:
                sentence = entity.speak(selected_props, data).strip()
                if sentence:
                    return (
                        sentence,
                        None,
                        CascadeStepRecord(op='speak_state', entity_id=entity.id, trace_line=f'S:{sentence}', ok=True),
                    )

        # Specific future-forecast queries or non-speakable entities delegate rich descriptions to the LLM.
        return (
            None,
            (entity, entity.describe(data)),
            CascadeStepRecord(op='answer', entity_id=entity.id, trace_line=f'A:{entity.friendly_name}', ok=True),
        )

    async def run_cascade(
        self,
        clause_text: str,
        *,
        history: Sequence[CompletedClause] = (),
        action_label: str = 'execute_now',
        step_num: int = 1,
        turn_end: bool = True,
        has_acted: bool = False,
    ) -> CascadeLoopResult:
        """Run Stages 2 -> HA fetch -> Stage 3 / ReadoutSelector -> execution for one triggered clause."""
        records: list[CascadeStepRecord] = []
        entity_ctx = format_cascade_entity_context(clause_text, history)

        # Stage 2: Select 0..N target entities using bi-encoder + top-K cross-encoder reranker.
        with data_log.timed(
            _format_entity_line,
            'cascade_entity',
            provider=self._entity_model.name,
            model=self._entity_model.model,
            model_id=getattr(self._entity_model, 'model_id', None),
            clause=clause_text,
            context=entity_ctx,
        ) as logged:
            selection: EntitySelection = await asyncio.to_thread(self._entity_model.select, entity_ctx)
            selected_ids = list(dict.fromkeys(selection.entity_ids))
            logged['target'] = selection.entity_id
            logged['targets'] = selected_ids
            logged['target_name'] = (
                self._entities[selection.entity_id].friendly_name
                if selection.entity_id and selection.entity_id in self._entities
                else None
            )
            logged['target_names'] = [
                self._entities[eid].friendly_name if eid in self._entities else eid
                for eid in selected_ids
            ]
            logged['confidence'] = round(selection.confidence, 4)
            logged['scores'] = {eid: round(score, 4) for eid, score in selection.scores.items()}
            logged['top_k'] = [(eid, round(score, 4)) for eid, score in selection.top_k]

        valid_ids = [eid for eid in selected_ids if eid in self._entities]
        if not valid_ids:
            # No matching entity -> escalate pure questions/OOC turns to the LLM on turn end, else stay silent.
            if turn_end and not has_acted:
                conv_res = await self._executor.answer_conversation(clause_text)
                records.append(
                    CascadeStepRecord(
                        op='answer',
                        entity_id=None,
                        trace_line='A:conversation',
                        ok=not conv_res.hard_error,
                    )
                )
                return CascadeLoopResult(result=conv_res, steps=tuple(records))
            records.append(CascadeStepRecord(op='noop', entity_id=None, trace_line='no matching entity', ok=True))
            return CascadeLoopResult(result=RunResult(), steps=tuple(records))

        selected_entities = [self._entities[eid] for eid in valid_ids]
        for ent in selected_entities:
            score = selection.scores.get(ent.id, selection.confidence)
            records.append(
                CascadeStepRecord(
                    op='select_entity',
                    entity_id=ent.id,
                    trace_line=f'{ent.friendly_name} ({score:.0%})',
                    ok=True,
                )
            )
        print_execution_banner(
            action_label,
            clause_text,
            [(ent, selection.scores.get(ent.id, selection.confidence)) for ent in selected_entities],
        )

        # Fetch live states concurrently across all selected entities.
        fetched_data = await asyncio.gather(*(ent.fetch() for ent in selected_entities))
        compact_descs = [ent.describe_compact(data) for ent, data in zip(selected_entities, fetched_data)]
        for ent, compact in zip(selected_entities, compact_descs):
            records.append(CascadeStepRecord(op='get_state', entity_id=ent.id, trace_line=f'G:{compact}', ok=True))

        # Build Stage 3 inputs for writable entities, injecting peer G: states for cross-entity match & conditionals.
        writable_entries: list[tuple[int, Entity, EntityData, str, str, Any]] = []
        for idx, (entity, data, compact) in enumerate(zip(selected_entities, fetched_data, compact_descs)):
            if entity.writable_properties:
                qs = entity.questions(data)
                if qs:
                    peers = [c for j, c in enumerate(compact_descs) if j != idx]
                    act_ctx = format_cascade_action_context(
                        clause_text,
                        entity.friendly_name,
                        compact,
                        history,
                        peer_states=peers,
                    )
                    writable_entries.append((idx, entity, data, compact, act_ctx, qs))

        # Run batched Stage 3 inference in one call when multiple writable targets are selected.
        action_preds_by_idx: dict[int, ActionPrediction] = {}
        if len(writable_entries) > 1 and hasattr(self._action_model, 'predict_batch'):
            batch_items = [
                (act_ctx, questions, entity.domain)
                for _idx, entity, _data, _compact, act_ctx, questions in writable_entries
            ]
            batch_t0 = time.perf_counter()
            batch_error: str | None = None
            batch_preds: list[ActionPrediction] = []
            try:
                batch_preds = await asyncio.to_thread(self._action_model.predict_batch, batch_items)
            except Exception as exc:
                batch_error = str(exc)
                raise
            finally:
                batch_ms = round((time.perf_counter() - batch_t0) * 1000)
                for pos, (idx, entity, _data, compact, act_ctx, _questions) in enumerate(writable_entries):
                    logged_act: dict[str, Any] = {
                        'provider': self._action_model.name,
                        'model': self._action_model.model,
                        'model_id': getattr(self._action_model, 'model_id', None),
                        'target': entity.id,
                        'target_name': entity.friendly_name,
                        'context': act_ctx,
                        'entity_state': compact,
                    }
                    if batch_error is not None:
                        logged_act['error'] = batch_error
                    elif pos < len(batch_preds):
                        pred = batch_preds[pos]
                        action_preds_by_idx[idx] = pred
                        logged_act['is_status_query'] = bool(pred.is_status_query)
                        logged_act['status_query_confidence'] = round(pred.status_query_confidence, 4)
                        logged_act['answers'] = serialize_answers(pred.response)
                    rendered = _format_action_line(logged_act)
                    if rendered:
                        print(f'{batch_ms:5}ms  {rendered}')
                    data_log.event('cascade_action', ms=batch_ms, **logged_act)

        writable_by_idx = {idx: (act_ctx, qs) for idx, _ent, _data, _cmp, act_ctx, qs in writable_entries}
        write_ops: list[WriteOp] = []
        status_targets: list[tuple[Entity, EntityData]] = []
        next_step_num = max(1, step_num)

        for idx, (entity, data, compact) in enumerate(zip(selected_entities, fetched_data, compact_descs)):
            if idx not in writable_by_idx:
                status_targets.append((entity, data))
                continue

            act_ctx, questions = writable_by_idx[idx]
            if idx in action_preds_by_idx:
                action_pred = action_preds_by_idx[idx]
            else:
                with data_log.timed(
                    _format_action_line,
                    'cascade_action',
                    provider=self._action_model.name,
                    model=self._action_model.model,
                    model_id=getattr(self._action_model, 'model_id', None),
                    target=entity.id,
                    target_name=entity.friendly_name,
                    context=act_ctx,
                    entity_state=compact,
                ) as logged_act:
                    action_pred = await asyncio.to_thread(
                        self._action_model.predict,
                        act_ctx,
                        questions,
                        entity_domain=entity.domain,
                    )
                    logged_act['is_status_query'] = bool(action_pred.is_status_query)
                    logged_act['status_query_confidence'] = round(action_pred.status_query_confidence, 4)
                    logged_act['answers'] = serialize_answers(action_pred.response)

            # Check status-query precedence BEFORE parsing/writing so required=True entities never mutate on queries.
            if action_pred.is_status_query:
                status_targets.append((entity, data))
                continue

            filled = fill_missing_answers(questions, action_pred.response)
            values = entity.parse(filled, data)
            data_log.event('step', n=next_step_num, target=entity.id, values=values)
            next_step_num += 1
            print_report_lines(entity.report(filled, data))

            if entity.domain == 'vacuum' and values.get('command') == 'none':
                # Status queries were already routed above via `is_status_query`; `command='none'` here is a clean no-op.
                records.append(CascadeStepRecord(op='noop', entity_id=entity.id, trace_line='no-op', ok=True))
                continue
            if not values:
                # Valid conditional false / no-op (e.g., "if the TV is on, pause it" while TV is off).
                records.append(CascadeStepRecord(op='noop', entity_id=entity.id, trace_line='no-op', ok=True))
                continue

            write_ops.append((entity, values, data))
            records.append(
                CascadeStepRecord(
                    op='set_state',
                    entity_id=entity.id,
                    trace_line=f'W:{entity.friendly_name} {values}',
                    ok=True,
                )
            )

        # Resolve status & weather targets locally via ReadoutSelectorModel (falling back to LLM only when needed).
        spoken_local: list[str] = []
        llm_answer_targets: list[tuple[Entity, str]] = []
        multi_status = len(status_targets) > 1
        for entity, data in status_targets:
            allow_llm_on_empty = multi_status or entity.id.endswith(('_hourly', '_daily'))
            local_sentence, llm_pair, rec = await self._resolve_status_target(
                entity,
                data,
                clause_text,
                history,
                allow_llm_on_empty=allow_llm_on_empty,
            )
            records.append(rec)
            if local_sentence:
                spoken_local.append(local_sentence)
            if llm_pair is not None:
                llm_answer_targets.append(llm_pair)

        # Execute conflict-aware writes and any LLM-escalated answers.
        exec_res = (
            await self._executor.execute_clause(write_ops, llm_answer_targets, clause_text)
            if (write_ops or llm_answer_targets)
            else RunResult()
        )

        # Merge local deterministic speech with write/LLM speech cleanly.
        speech_parts = [*spoken_local]
        if exec_res.speech:
            speech_parts.append(exec_res.speech)
        actions = list(exec_res.actions)
        for sentence in spoken_local:
            actions.append(f'Spoke: {sentence}')

        acted = bool(exec_res.acted or spoken_local)
        return CascadeLoopResult(
            result=RunResult(
                speech=' '.join(s for s in speech_parts if s),
                actions=tuple(actions),
                acted=acted,
                hard_error=exec_res.hard_error,
            ),
            steps=tuple(records),
        )

    async def execute(self, decision: StepDecision, state: str, clause_text: str) -> RunResult:
        """Execute one triggered streaming decision through phrases, conversation, or the 3-Stage Cascade."""
        self._note_snapshots()
        if decision.action in ('wait', 'accidental') or decision.payload is None:
            return RunResult()

        effective_clause = clause_text or state
        if (phrase_res := await self._execute_phrase_payload(decision, effective_clause)) is not None:
            return phrase_res
        if not isinstance(decision.payload, TriggerPayload):
            return RunResult()

        pred: TriggerPrediction = decision.payload.prediction
        if pred.action == 'conversation':
            return await self._executor.answer_conversation(effective_clause)

        outcome = await self.run_cascade(
            effective_clause,
            history=decision.history,
            action_label=decision.action,
            step_num=decision.step_num,
            turn_end=decision.turn_end,
            has_acted=decision.has_acted,
        )
        return outcome.result
