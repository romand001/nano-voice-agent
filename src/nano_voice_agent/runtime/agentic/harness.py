"""Agentic S1 voice command harness (`TriggerGate` -> `StepPlanner` <-> `ParamSelector` / `ReadoutSelector` loop)."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from nano_voice_agent.config import AppConfig, REPO_ROOT, load_config
from nano_voice_agent.entities.entity import Entities, Entity, EntityData, EntityValue, WriteResult
from nano_voice_agent.runtime.execution import (
    RunResult,
    fill_missing_answers,
    print_report_lines,
    serialize_answers,
)
from nano_voice_agent.runtime.base import StreamingHarnessBase, _model_label, _short_model
from nano_voice_agent.runtime.ha_adapter import HACatalog, HATools
from nano_voice_agent.runtime.agentic.types import (
    DEFAULT_CONTEXT_MODE,
    DEFAULT_MAX_STEPS,
    EntityCandidate,
    ParamSelectorPrediction,
    ParamSelectorProtocol,
    ReadoutSelectorPrediction,
    ReadoutSelectorProtocol,
    StepPlannerProtocol,
    StepPrediction,
    build_agentic_candidates,
    format_agentic_context,
    format_agentic_entity_texts,
    format_trace_line,
    invalidate_entity_cache,
    normalize_context_mode,
    precompute_agentic_entity_flags,
    set_state_prompt_suffix,
    speak_state_prompt_suffix,
)
from nano_voice_agent.runtime.trigger.types import TriggerGateProtocol, TriggerPrediction
from nano_voice_agent.observability import data_log
from nano_voice_agent.observability.console import BOLD, BRIGHT_BLUE, CYAN, GRAY, GREEN, MAGENTA, RED, paint
from nano_voice_agent.speech.streaming import CompletedClause, StepDecision, TriggerPayload


@dataclass(frozen=True)
class AgenticStepRecord:
    """Structured record of one agentic loop iteration for simulation evaluation and DAgger."""

    op: str
    entity_id: str | None
    trace_line: str = ''
    ok: bool = True


@dataclass(frozen=True)
class AgenticLoopResult:
    """Complete outcome of one agentic harness loop execution."""

    result: RunResult
    steps: tuple[AgenticStepRecord, ...] = ()


def _format_stepper_line(logged: dict[str, Any]) -> str:
    """Format one `StepPlannerModel` decision summary for console output."""
    step_idx = logged.get('step', 1)
    tag = paint(f'[step {step_idx}]', CYAN)
    if 'error' in logged:
        err = logged['error']
        return f'{tag} {paint(f"error: {err}", BOLD, RED)}'
    op = logged.get('op', 'stop')
    conf = logged.get('confidence', 0.0)
    target = logged.get('target_name') or logged.get('target')
    color = GREEN if op == 'set_state' else MAGENTA if op in ('speak_state', 'answer') else GRAY
    head = paint(f'{op} ({conf:.0%})', BOLD, color)
    if target:
        return f'{tag} {head} -> {paint(target, BOLD, BRIGHT_BLUE)}'
    return f'{tag} {head}'


def _format_specialist_line(logged: dict[str, Any]) -> str:
    """Format one `ParamSelectorModel` or `ReadoutSelectorModel` sub-query summary for console output."""
    mode = logged.get('mode', 'set_state')
    tag = paint(f'[{mode}]', GREEN if mode == 'set_state' else MAGENTA)
    if 'error' in logged:
        err = logged['error']
        return f'{tag} {paint(f"error: {err}", BOLD, RED)}'
    label = logged.get('target_name') or logged.get('target') or ''
    return f'{tag} {paint(label, BOLD, BRIGHT_BLUE)}'


def _describe_delta_action(
    entity: Entity,
    values: dict[str, EntityValue],
    pre_data: EntityData | None,
    result: WriteResult,
) -> str:
    """Format a concise write summary, showing `old -> new` transitions for readable cached properties."""
    if result.speech:
        return result.speech
    if pre_data:
        old_vals = entity.read(pre_data)
        # AreaLightsEntity stores per-member dicts; compute aggregate pre-write values when cached.
        if not old_vals and hasattr(entity, '_live_state') and hasattr(entity, 'lights'):
            is_on, avg_b, avg_t, _, _ = entity._live_state(pre_data)
            old_vals = {'power': 'on' if is_on else 'off'}
            if avg_b is not None:
                old_vals['brightness'] = avg_b
            if avg_t is not None:
                old_vals['temperature'] = avg_t
        if old_vals and any(name in old_vals for name in values):
            prop_by_name = {p.name: p for p in entity.writable_properties}
            deltas: list[str] = []
            for name, new_val in values.items():
                if name == 'active_only':
                    continue
                prop = prop_by_name.get(name)
                if prop is None:
                    continue
                if name in old_vals and old_vals[name] != new_val:
                    deltas.append(f'{prop.description} {prop.format(old_vals[name])} -> {prop.format(new_val)}')
                else:
                    deltas.append(entity._describe_property(prop, new_val))
            if deltas:
                subject = getattr(entity, '_action_subject', entity.friendly_name)
                if values.get('active_only'):
                    subject = f'{subject} (currently on)'
                return f'{subject} {", ".join(deltas)}'
    return entity.describe_action(values, pre_data or entity.static_attrs, result)


def _format_answer_input(
    home_data: str,
    clause_text: str,
    history: Sequence[CompletedClause] = (),
) -> str:
    """Format combined home observations, optional prior clauses, and user question for the answer LLM."""
    parts: list[str] = [f'Home data:\n{home_data or "No home data available."}']
    if history:
        hist_lines: list[str] = []
        for past in history:
            hist_lines.append(f'User: {past.text}')
            for act in past.actions:
                if cleaned := act.strip():
                    hist_lines.append(f'Action: {cleaned}')
        if hist_lines:
            parts.append('Prior context:\n' + '\n'.join(hist_lines))
    parts.append(f'User question:\n{clause_text}')
    return '\n\n'.join(parts)


def _resolve_harness_context_mode(
    explicit: str | None,
    stepper: Any,
    set_state: Any,
    speak_state: Any,
) -> str:
    """Resolve and verify a consistent `context_mode` across stepper and specialist models."""
    if explicit is not None:
        return normalize_context_mode(explicit)
    modes = {
        normalize_context_mode(getattr(m, 'context_mode', DEFAULT_CONTEXT_MODE))
        for m in (stepper, set_state, speak_state)
        if getattr(m, 'context_mode', None) is not None
    }
    if len(modes) > 1:
        raise ValueError(f'Mismatched context_mode across agentic models: {sorted(modes)}')
    return next(iter(modes), DEFAULT_CONTEXT_MODE)


class AgenticHarness(StreamingHarnessBase):
    """Iterative agentic harness driven by `TriggerGate` -> `StepPlanner` <-> `ParamSelector` / `ReadoutSelector`."""

    def __init__(
        self,
        *,
        config: AppConfig | None = None,
        ha_tools: HATools | None = None,
        hacatalog: HACatalog | None = None,
        max_steps: int = DEFAULT_MAX_STEPS,
        context_mode: str | None = None,
        _trigger: TriggerGateProtocol | None = None,
        _planner: StepPlannerProtocol | None = None,
        _param: ParamSelectorProtocol | None = None,
        _readout: ReadoutSelectorProtocol | None = None,
        _stepper: StepPlannerProtocol | None = None,
        _set_state: ParamSelectorProtocol | None = None,
        _speak_state: ReadoutSelectorProtocol | None = None,
    ) -> None:
        cfg = config if config is not None else load_config()
        self._init_common(cfg, ha_tools=ha_tools, hacatalog=hacatalog)
        self._max_steps = max(1, int(max_steps))

        planner = _planner if _planner is not None else _stepper
        param = _param if _param is not None else _set_state
        readout = _readout if _readout is not None else _speak_state

        # Lazily load OpenVINO models only when not injected so tests and simulators run without ONNX files.
        if _trigger is None:
            from nano_voice_agent.runtime.trigger.model import TriggerGateModel

            trig_cfg = cfg.agentic_dirs.get('trigger') or cfg.agentic_dirs.get('AGENTIC_TRIGGER_MODEL_DIR')
            _trigger = TriggerGateModel(TriggerGateModel.resolve_model_dir(trig_cfg, REPO_ROOT))
        if planner is None:
            from nano_voice_agent.runtime.agentic.stepper import StepPlannerModel

            planner_cfg = (
                cfg.agentic_dirs.get('stepper')
                or cfg.agentic_dirs.get('AGENTIC_PLANNER_MODEL_DIR')
                or cfg.agentic_dirs.get('AGENTIC_STEPPER_MODEL_DIR')
            )
            planner = StepPlannerModel(StepPlannerModel.resolve_model_dir(planner_cfg, REPO_ROOT))
        if param is None:
            from nano_voice_agent.runtime.agentic.set_state import ParamSelectorModel

            param_cfg = (
                cfg.agentic_dirs.get('set_state')
                or cfg.agentic_dirs.get('AGENTIC_PARAM_MODEL_DIR')
                or cfg.agentic_dirs.get('AGENTIC_SET_STATE_MODEL_DIR')
            )
            param = ParamSelectorModel(ParamSelectorModel.resolve_model_dir(param_cfg, REPO_ROOT))
        if readout is None:
            from nano_voice_agent.runtime.agentic.speak_state import ReadoutSelectorModel

            readout_cfg = (
                cfg.agentic_dirs.get('speak_state')
                or cfg.agentic_dirs.get('AGENTIC_READOUT_MODEL_DIR')
                or cfg.agentic_dirs.get('AGENTIC_SPEAK_STATE_MODEL_DIR')
            )
            readout = ReadoutSelectorModel(ReadoutSelectorModel.resolve_model_dir(readout_cfg, REPO_ROOT))

        self._trigger_model: TriggerGateProtocol = _trigger
        self._stepper_model: StepPlannerProtocol = planner
        self._set_state_model: ParamSelectorProtocol = param
        self._speak_state_model: ReadoutSelectorProtocol = readout
        self._context_mode: str = _resolve_harness_context_mode(
            context_mode, planner, param, readout
        )

        # Pre-format disambiguated entity descriptors and static (can_set, can_speak) flags once at startup.
        area_names = self._area_names()
        self._entity_texts: dict[str, str] = format_agentic_entity_texts(
            self._entities, area_names, context_mode=self._context_mode
        )
        self._static_entity_flags: tuple[tuple[str, str, bool, bool], ...] = precompute_agentic_entity_flags(
            self._entities, self._entity_texts
        )

    @classmethod
    def from_components(
        cls,
        *,
        entities: Entities,
        llm: Any,
        trigger_model: TriggerGateProtocol,
        planner_model: StepPlannerProtocol | None = None,
        param_model: ParamSelectorProtocol | None = None,
        readout_model: ReadoutSelectorProtocol | None = None,
        stepper_model: StepPlannerProtocol | None = None,
        stepper: StepPlannerProtocol | None = None,
        set_state_model: ParamSelectorProtocol | None = None,
        speak_state_model: ReadoutSelectorProtocol | None = None,
        area_names: dict[str, str] | None = None,
        max_steps: int = DEFAULT_MAX_STEPS,
        context_mode: str | None = None,
    ) -> AgenticHarness:
        """Construct an offline/simulator `AgenticHarness` directly from in-memory entities and models."""
        from nano_voice_agent import config as config_mod
        from nano_voice_agent.runtime.execution import ActionExecutor

        # Resolve preferred Scheme 1 kwargs with backwards-compatible fallback to legacy kwargs.
        resolved_planner = (
            planner_model
            if planner_model is not None
            else (stepper_model if stepper_model is not None else stepper)
        )
        resolved_param = param_model if param_model is not None else set_state_model
        resolved_readout = readout_model if readout_model is not None else speak_state_model
        if resolved_planner is None:
            raise TypeError("AgenticHarness.from_components() missing required argument: 'planner_model'")
        if resolved_param is None:
            raise TypeError("AgenticHarness.from_components() missing required argument: 'param_model'")
        if resolved_readout is None:
            raise TypeError("AgenticHarness.from_components() missing required argument: 'readout_model'")

        inst = cls.__new__(cls)
        inst._entities = entities
        inst._llm = llm
        inst._max_steps = max(1, int(max_steps))
        inst._trigger_model = trigger_model
        inst._stepper_model = resolved_planner
        inst._set_state_model = resolved_param
        inst._speak_state_model = resolved_readout
        inst._context_mode = _resolve_harness_context_mode(
            context_mode, resolved_planner, resolved_param, resolved_readout
        )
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
        inst._entity_texts = format_agentic_entity_texts(
            entities, area_names or {}, context_mode=inst._context_mode
        )
        inst._static_entity_flags = precompute_agentic_entity_flags(entities, inst._entity_texts)
        return inst

    def active_models_info(self) -> dict[str, Any]:
        """Return active iteration IDs for trigger, stepper, set_state, speak_state, and LLM."""
        return {
            'harness': 'agentic',
            'trigger': _model_label(self._trigger_model),
            'stepper': _model_label(self._stepper_model),
            'set_state': _model_label(self._set_state_model),
            'speak_state': _model_label(self._speak_state_model),
            **super().active_models_info(),
        }

    def __str__(self) -> str:
        return (
            f'agentic ({self._context_mode}): trigger={_short_model(self._trigger_model.model)} '
            f'stepper={_short_model(self._stepper_model.model)} '
            f'set_state={_short_model(self._set_state_model.model)} '
            f'speak_state={_short_model(self._speak_state_model.model)} '
            f'{self._llm.name}={_short_model(self._llm.model)}'
        )

    def _build_candidates(self, fresh_fetched: set[str]) -> list[EntityCandidate]:
        """Build ordered `EntityCandidate` descriptors with per-op validity masks for this step."""
        static_flags = getattr(self, '_static_entity_flags', None)
        if static_flags is None or len(static_flags) != len(self._entities):
            static_flags = precompute_agentic_entity_flags(self._entities, self._entity_texts)
            self._static_entity_flags = static_flags
        return build_agentic_candidates(
            self._entities,
            self._entity_texts,
            fresh_fetched,
            static_flags=static_flags,
        )

    async def _step_internal(
        self,
        state: str,
        *,
        clause_text: str = '',
        turn_end: bool = False,
        allow_phrases: bool = True,
    ) -> StepDecision:
        """Run Stage 1 trigger gate on one streamed prefix or turn-end flush."""
        return await self._step_trigger(
            self._trigger_model,
            'agentic_trigger',
            state,
            clause_text=clause_text,
            turn_end=turn_end,
            allow_phrases=allow_phrases,
        )

    async def run_agent_loop(
        self,
        clause_text: str,
        *,
        history: Sequence[CompletedClause] = (),
        max_steps: int | None = None,
    ) -> AgenticLoopResult:
        """Run the iterative `StepPlanner <-> ParamSelector / ReadoutSelector` loop for one triggered clause."""
        step_limit = self._max_steps if max_steps is None else max(1, int(max_steps))
        trace_lines: list[str] = []
        actions: list[str] = []
        spoken: list[str] = []
        records: list[AgenticStepRecord] = []
        state_cache: dict[str, EntityData] = {}
        fresh_fetched: set[str] = set()
        acted = False
        hard_error = False

        mode = getattr(self, '_context_mode', DEFAULT_CONTEXT_MODE)

        for step_idx in range(1, step_limit + 1):
            force_terminal = step_idx == step_limit
            context = format_agentic_context(clause_text, trace_lines, history, context_mode=mode)
            candidates = self._build_candidates(fresh_fetched)

            # 1. Joint Op x Entity decision in one cross-encoder forward pass.
            with data_log.timed(
                _format_stepper_line,
                'agentic_step',
                step=step_idx,
                provider=self._stepper_model.name,
                model=self._stepper_model.model,
                model_id=getattr(self._stepper_model, 'model_id', None),
                context=context,
                force_terminal=force_terminal,
            ) as logged:
                pred: StepPrediction = await asyncio.to_thread(
                    self._stepper_model.predict,
                    context,
                    candidates,
                    force_terminal=force_terminal,
                )
                logged['op'] = pred.op
                logged['target'] = pred.entity_id
                logged['target_name'] = (
                    self._entities[pred.entity_id].friendly_name
                    if pred.entity_id and pred.entity_id in self._entities
                    else None
                )
                logged['confidence'] = round(pred.confidence, 4)
                logged['op_probs'] = {k: round(v, 4) for k, v in pred.op_probs.items()}

            # 2. Terminal ops: stop (silent) or answer (LLM synthesis over collected state, trace & history).
            if pred.op == 'stop':
                records.append(AgenticStepRecord(op='stop', entity_id=None))
                break

            if pred.op == 'answer':
                answer_targets = [
                    (self._entities[eid], self._entities[eid].describe(data))
                    for eid, data in state_cache.items()
                    if eid in self._entities
                ]
                home_sections = [desc for _, desc in answer_targets]
                # Preserve non-get trace lines (writes, errors, speaks) or all trace lines when cache is empty.
                extra_trace = (
                    [ln for ln in trace_lines if not ln.startswith(('[get] ', 'G:'))]
                    if answer_targets
                    else list(trace_lines)
                )
                if extra_trace:
                    home_sections.append('\n'.join(extra_trace))
                home_text = '\n\n'.join(section for section in home_sections if section)
                reply = await self._executor.query_llm(
                    purpose='answer',
                    system_prompt=self._answer_system_prompt,
                    input=_format_answer_input(home_text, clause_text, history),
                )
                if reply:
                    spoken.append(reply)
                    actions.append(f'Answered: {reply}')
                    acted = True
                elif answer_targets:
                    names = ', '.join(ent.friendly_name for ent, _ in answer_targets)
                    actions.append(f'Checked {names}')
                records.append(AgenticStepRecord(op='answer', entity_id=None, ok=bool(reply)))
                break

            # Resolve target entity for get_state / set_state / speak_state.
            if not pred.entity_id or pred.entity_id not in self._entities:
                err_line = format_trace_line('error', f'unknown target {pred.entity_id}', context_mode=mode)
                trace_lines.append(err_line)
                records.append(AgenticStepRecord(op=pred.op, entity_id=pred.entity_id, trace_line=err_line, ok=False))
                continue

            entity = self._entities[pred.entity_id]

            # 3. get_state: fetch live HA state, cache for this turn, and insert compact summary.
            if pred.op == 'get_state':
                try:
                    data = await entity.fetch()
                    state_cache[entity.id] = data
                    fresh_fetched.add(entity.id)
                    obs_line = format_trace_line('get', entity.describe_compact(data), context_mode=mode)
                    trace_lines.append(obs_line)
                    records.append(AgenticStepRecord(op='get_state', entity_id=entity.id, trace_line=obs_line))
                except Exception as exc:
                    err_line = format_trace_line('error', f'failed to read {entity.friendly_name}: {exc}', context_mode=mode)
                    trace_lines.append(err_line)
                    records.append(AgenticStepRecord(op='get_state', entity_id=entity.id, trace_line=err_line, ok=False))
                continue

            # 4. speak_state: ReadoutSelectorModel picks speak_* nouls -> fetch if uncached -> deterministic TTS sentence.
            if pred.op == 'speak_state':
                speak_qs = entity.speak_questions()
                if not speak_qs:
                    err_line = format_trace_line('error', f'{entity.friendly_name} has no speakable state', context_mode=mode)
                    trace_lines.append(err_line)
                    records.append(AgenticStepRecord(op='speak_state', entity_id=entity.id, trace_line=err_line, ok=False))
                    continue

                speak_context = format_agentic_context(
                    clause_text,
                    trace_lines,
                    history,
                    prompt_suffix=speak_state_prompt_suffix(entity.friendly_name, mode),
                    context_mode=mode,
                )

                # Overlap ReadoutSelectorModel inference with uncached HA entity.fetch() concurrently.
                async def _predict_speak() -> ReadoutSelectorPrediction:
                    with data_log.timed(
                        _format_specialist_line,
                        'agentic_speak_state',
                        mode='speak_state',
                        step=step_idx,
                        provider=self._speak_state_model.name,
                        model=self._speak_state_model.model,
                        model_id=getattr(self._speak_state_model, 'model_id', None),
                        target=entity.id,
                        target_name=entity.friendly_name,
                        context=speak_context,
                    ) as logged:
                        result: ReadoutSelectorPrediction = await asyncio.to_thread(
                            self._speak_state_model.predict,
                            speak_context,
                            speak_qs,
                        )
                        logged['answers'] = serialize_answers(result.response)
                        return result

                live_data = state_cache.get(entity.id)
                fetch_exc: Exception | None = None
                if live_data is None:
                    async def _safe_fetch() -> tuple[EntityData | None, Exception | None]:
                        try:
                            return await entity.fetch(), None
                        except Exception as exc:
                            return None, exc

                    speak_pred, (fetched_data, fetch_exc) = await asyncio.gather(_predict_speak(), _safe_fetch())
                    if fetch_exc is None and fetched_data is not None:
                        live_data = fetched_data
                        state_cache[entity.id] = live_data
                        fresh_fetched.add(entity.id)
                else:
                    speak_pred = await _predict_speak()

                filled = fill_missing_answers(speak_qs, speak_pred.response)
                selected_props = entity.parse_speak(filled)
                if fetch_exc is not None or live_data is None:
                    err_line = format_trace_line(
                        'error',
                        f'failed to read {entity.friendly_name}: {fetch_exc}',
                        context_mode=mode,
                    )
                    trace_lines.append(err_line)
                    records.append(AgenticStepRecord(op='speak_state', entity_id=entity.id, trace_line=err_line, ok=False))
                    continue

                sentence = entity.speak(selected_props, live_data).strip()
                if sentence:
                    spoken.append(sentence)
                    acted = True
                speak_body = sentence if sentence else f'{entity.friendly_name}: (empty)'
                speak_line = format_trace_line('speak', speak_body, context_mode=mode)
                trace_lines.append(speak_line)
                if sentence:
                    actions.append(f'Spoke: {sentence}')
                records.append(
                    AgenticStepRecord(op='speak_state', entity_id=entity.id, trace_line=speak_line, ok=bool(sentence))
                )
                continue

            # 5. set_state: NO auto-fetch! Use cached state if get_state ran, else entity.static_attrs.
            if pred.op == 'set_state':
                cached_data = state_cache.get(entity.id)
                data_for_set = cached_data if cached_data is not None else entity.static_attrs
                questions = entity.questions(data_for_set)
                if not questions:
                    err_line = format_trace_line('error', f'{entity.friendly_name} is not writable', context_mode=mode)
                    trace_lines.append(err_line)
                    records.append(AgenticStepRecord(op='set_state', entity_id=entity.id, trace_line=err_line, ok=False))
                    continue

                set_context = format_agentic_context(
                    clause_text,
                    trace_lines,
                    history,
                    prompt_suffix=set_state_prompt_suffix(entity.friendly_name, mode),
                    context_mode=mode,
                )
                with data_log.timed(
                    _format_specialist_line,
                    'agentic_set_state',
                    mode='set_state',
                    step=step_idx,
                    provider=self._set_state_model.name,
                    model=self._set_state_model.model,
                    model_id=getattr(self._set_state_model, 'model_id', None),
                    target=entity.id,
                    target_name=entity.friendly_name,
                    context=set_context,
                ) as logged:
                    set_pred: ParamSelectorPrediction = await asyncio.to_thread(
                        self._set_state_model.predict,
                        set_context,
                        questions,
                    )
                    logged['answers'] = serialize_answers(set_pred.response)

                filled = fill_missing_answers(questions, set_pred.response)
                values = entity.parse(filled, data_for_set)
                data_log.event('step', n=step_idx, target=entity.id, values=values)
                print_report_lines(entity.report(filled, data_for_set))

                if not values:
                    err_line = format_trace_line('error', f'no writable values chosen for {entity.friendly_name}', context_mode=mode)
                    trace_lines.append(err_line)
                    records.append(AgenticStepRecord(op='set_state', entity_id=entity.id, trace_line=err_line, ok=False))
                    continue

                write_res: WriteResult = await entity.write(values, cached_data, allow_fetch=False)
                data_log.event('write', target=entity.id, ok=write_res.ok, speech=write_res.speech)

                # Invalidate cached states for this entity and every overlapping group, area, or summary entity.
                invalidate_entity_cache(entity, self._entities, state_cache, fresh_fetched)

                if not write_res.ok:
                    hard_error = True
                    msg = write_res.speech or f'failed to update {entity.friendly_name}'
                    err_line = format_trace_line('error', msg, context_mode=mode)
                    trace_lines.append(err_line)
                    fail_speech = write_res.speech or "I couldn't take that action."
                    if fail_speech not in spoken:
                        spoken.append(fail_speech)
                    records.append(AgenticStepRecord(op='set_state', entity_id=entity.id, trace_line=err_line, ok=False))
                    continue

                acted = True
                action_line = _describe_delta_action(entity, values, cached_data, write_res)
                trace_line = format_trace_line('set', action_line, context_mode=mode)
                trace_lines.append(trace_line)
                if action_line:
                    print(f'        {paint("--> Action:", BOLD, GREEN)} {paint(action_line, GREEN)}')
                    actions.append(action_line)
                if write_res.speech:
                    spoken.append(write_res.speech)
                records.append(AgenticStepRecord(op='set_state', entity_id=entity.id, trace_line=trace_line, ok=True))

        run_result = RunResult(
            speech=' '.join(s for s in spoken if s),
            actions=tuple(actions),
            acted=acted,
            hard_error=hard_error,
        )
        return AgenticLoopResult(result=run_result, steps=tuple(records))

    async def execute(self, decision: StepDecision, state: str, clause_text: str) -> RunResult:
        """Execute one triggered streaming decision through phrases, conversation, or the agentic loop."""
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

        loop_outcome = await self.run_agent_loop(effective_clause, history=decision.history)
        return loop_outcome.result
