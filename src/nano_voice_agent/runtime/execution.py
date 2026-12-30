"""Shared action execution, conflict-aware write waves, and console/telemetry formatting.

Centralizes all execution scaffolding shared across ``AgenticHarness`` and ``CascadeHarness``:
- ``RunResult``, ``UndoSnapshot``, ``StreamingRunResult``
- Console/telemetry formatters (``serialize_answers``, ``serialize_intent``,
  ``format_gate_probs``, ``print_report_lines``, ``fill_missing_answers``)
- Conflict-aware write wave grouping (``group_write_waves`` via ``Entity.affected_entity_ids()``)
- ``ActionExecutor`` for HA writes, scene shortcuts, LLM answering, and self-correction reverts
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, TypeAlias

from nano_voice_agent.entities.entity import (
    Entities,
    Entity,
    EntityData,
    EntityValue,
    JsonChoices,
    PropertyIntent,
    WriteResult,
)
from nano_voice_agent.runtime.llm import LLM, LLMQuery
from nano_voice_agent.runtime.types import Choice, ChoiceAnswer, NoulAnswer, SpanAnswer, SystemOneResponse
from nano_voice_agent.observability import data_log
from nano_voice_agent.observability.console import BOLD, BRIGHT_BLUE, CYAN, GRAY, GREEN, MAGENTA, RED, YELLOW, paint
from nano_voice_agent.settings import phrases
from nano_voice_agent.settings.phrases import Phrase
from nano_voice_agent.speech.streaming import (
    ExecuteFn,
    PhrasePromptPayload,
    PhraseScenePayload,
    StepDecision,
    StepFn,
    StreamingCommandSession,
)

WriteOp: TypeAlias = tuple[Entity, dict[str, EntityValue], EntityData]

ACTION_STYLES: dict[str, tuple[str, ...]] = {
    'wait': (GRAY,),
    'execute_now': (BOLD, GREEN),
    'execute_prev': (BOLD, YELLOW),
    'conversation': (BOLD, MAGENTA),
    'accidental': (BOLD, RED),
}

_GATE_SHORT: tuple[tuple[str, str], ...] = (
    ('wait', 'wait'),
    ('execute_now', 'now'),
    ('execute_prev', 'prev'),
    ('conversation', 'conv'),
    ('accidental', 'acc'),
)

_SPEECH_SINK: contextvars.ContextVar[asyncio.Queue[str | None] | None] = contextvars.ContextVar(
    'speech_sink',
    default=None,
)
_SENTENCE_END = re.compile(
    r'(?<!\bMr\.)(?<!\bDr\.)(?<!\bSt\.)(?<!\bMs\.)(?<!\bvs\.)(?<!\bMrs\.)(?<![ap]\.m\.)(?<=[.!?])\s+',
    re.IGNORECASE,
)
_CLAUSE_PUNCT = re.compile(r'(?<=[,;:])\s+')
_CLAUSE_CONJ = re.compile(r'\s+(?=(?:and|but|or|because|so)\s+)', re.IGNORECASE)


@contextlib.contextmanager
def speech_stream_context(queue: asyncio.Queue[str | None]) -> Iterator[asyncio.Queue[str | None]]:
    """Bind a turn-scoped clause queue so streaming LLM replies forward clauses directly to TTS."""
    token = _SPEECH_SINK.set(queue)
    try:
        yield queue
    finally:
        _SPEECH_SINK.reset(token)


class ClauseBuffer:
    """Accumulate streaming LLM chunks and emit complete sentences for natural TTS prosody."""

    # Emit intact sentences for natural cadence; only split inside long run-on sentences.
    SOFT_MAX_CHARS = 180
    HARD_MAX_CHARS = 260
    MIN_LEFT_CHARS = 60

    def __init__(self) -> None:
        self._buf = ''

    def push(self, chunk: str) -> list[str]:
        """Append ``chunk`` and return any complete sentences (or long run-on clauses) ready for synthesis."""
        if not chunk:
            return []
        self._buf += chunk
        emitted: list[str] = []
        while True:
            # 1. Flush immediately on any complete sentence boundary followed by whitespace.
            sent = _SENTENCE_END.search(self._buf)
            if sent is not None:
                clause = self._buf[: sent.start()].strip()
                self._buf = self._buf[sent.end() :]
                if clause:
                    emitted.append(clause)
                continue

            # 2. For genuinely long run-on sentences, flush at natural clause punctuation (comma/semicolon/colon).
            if len(self._buf) >= self.SOFT_MAX_CHARS:
                punct = next(
                    (
                        m
                        for m in _CLAUSE_PUNCT.finditer(self._buf)
                        if len(self._buf[: m.start()].strip()) >= self.MIN_LEFT_CHARS
                    ),
                    None,
                )
                if punct is not None:
                    clause = self._buf[: punct.start()].strip()
                    self._buf = self._buf[punct.end() :]
                    if clause:
                        emitted.append(clause)
                    continue

            # 3. Safety cap for unpunctuated runs: prefer a conjunction break, else a word boundary.
            if len(self._buf) >= self.HARD_MAX_CHARS:
                conj = next(
                    (
                        m
                        for m in _CLAUSE_CONJ.finditer(self._buf)
                        if len(self._buf[: m.start()].strip()) >= self.MIN_LEFT_CHARS
                    ),
                    None,
                )
                if conj is not None:
                    clause = self._buf[: conj.start()].strip()
                    self._buf = self._buf[conj.end() :]
                    if clause:
                        emitted.append(clause)
                    continue
                space_idx = self._buf.rfind(' ', self.MIN_LEFT_CHARS, self.HARD_MAX_CHARS + 1)
                if space_idx != -1:
                    clause = self._buf[:space_idx].strip()
                    self._buf = self._buf[space_idx + 1 :]
                    if clause:
                        emitted.append(clause)
                    continue
            break
        return emitted

    def flush(self) -> list[str]:
        """Flush any trailing text remaining when the LLM response finishes."""
        tail = self._buf.strip()
        self._buf = ''
        return [tail] if tail else []


@dataclass(frozen=True)
class RunResult:
    """Outcome of executing one voice command turn or clause."""

    speech: str = ''
    actions: tuple[str, ...] = ()
    acted: bool = False
    hard_error: bool = False


@dataclass(frozen=True)
class UndoSnapshot:
    """Pre-write state captured before a write so a self-correction can best-effort revert it."""

    entity: Entity
    pre_write_data: EntityData
    written_values: dict[str, EntityValue]


@dataclass(frozen=True)
class StreamingRunResult(RunResult):
    """Streaming execution result carrying optional pre-write snapshots for self-correction rollbacks."""

    undo_snapshots: tuple[UndoSnapshot, ...] = ()


def serialize_answers(response: SystemOneResponse) -> dict[str, Any]:
    """Convert a `SystemOneResponse` into the confidence map schema used by turn logs."""
    return {
        name: (
            {choice.name: round(choice.confidence, 4) for choice in answer.choices}
            if isinstance(answer, ChoiceAnswer)
            else {'text': answer.text, 'confidence': round(answer.confidence, 4)}
            if isinstance(answer, SpanAnswer)
            else round(answer.noul, 4)
        )
        for name, answer in response
    }


def serialize_intent(intent: PropertyIntent) -> dict[str, Any]:
    """Convert a `PropertyIntent` into a compact JSON-serializable confidence map for turn logs."""
    out: dict[str, Any] = {
        f'include_{name}': round(float(score), 4)
        for name, score in intent.include_scores.items()
    }
    for name, scores in intent.option_scores.items():
        out[name] = {str(opt): round(float(prob), 4) for opt, prob in scores.items()}
    for name, value in intent.values.items():
        if name in out:
            continue
        if name in intent.confidences:
            out[name] = {str(value): round(float(intent.confidences[name]), 4)}
        else:
            out[name] = value
    return out


def format_gate_probs(gate_probs: dict[str, float], action: str) -> str:
    """Format trigger/streaming gate probabilities with color emphasis on active or rising classes."""
    parts: list[str] = []
    for key, short in _GATE_SHORT:
        if key not in gate_probs:
            continue
        prob = gate_probs[key]
        token = f'{short} {prob:.0%}'
        if key == action and action != 'wait':
            parts.append(paint(token, *ACTION_STYLES.get(key, (BOLD,))))
        elif key != 'wait' and prob >= 0.20:
            parts.append(paint(token, YELLOW))
        else:
            parts.append(paint(token, GRAY))
    sep = paint(' | ', GRAY)
    return f'{paint("(", GRAY)}{sep.join(parts)}{paint(")", GRAY)}'


def report_mark(line: str) -> str:
    """Extract the +, ?, or - status marker from an `Entity.report()` / `report_intent()` line."""
    tokens = line.split(None, 2)
    if len(tokens) > 1 and tokens[1] in ('+', '?', '-'):
        return tokens[1]
    if tokens and tokens[0][-1:] in ('+', '?', '-'):
        return tokens[0][-1]
    return ''


def print_report_lines(lines: Sequence[str]) -> None:
    """Print entity property report lines colored by written (+), unsure (?), or skipped (-)."""
    for line in lines:
        mark = report_mark(line)
        color = GREEN if mark == '+' else YELLOW if mark == '?' else GRAY
        print(f'        {paint(line, color)}')


def print_execution_banner(action: str, clause: str, targets: Sequence[tuple[Entity, float]]) -> None:
    """Print a colored execution header listing the decided action, clause, and target confidences."""
    action_style = ACTION_STYLES.get(action, (BOLD, GREEN))
    target_summary = ', '.join(
        f'{paint(ent.friendly_name, BOLD, BRIGHT_BLUE)} {paint(f"({ent.id}, {conf:.0%})", GRAY)}'
        for ent, conf in targets
    )
    print(f'        {paint(f"--> Executing [{action}]:", *action_style)} "{clause}" -> {target_summary}')


def match_streaming_phrase(
    entities: Entities,
    phrase_input: str,
    *,
    turn_end: bool,
) -> StepDecision | None:
    """Match a spoken phrase shortcut for streaming harnesses (holding mid-stream, executing at `turn_end`)."""
    matched: Phrase | None = phrases.match(phrase_input)
    if matched is None:
        return None
    if not turn_end:
        return StepDecision(action='wait')

    quoted = f'"{phrase_input}"'
    if matched.prompt is not None:
        print(
            f'       {paint("[phrase]", BOLD, CYAN)} {paint(quoted, BOLD)} '
            f'-> {paint(matched.prompt, BOLD, BRIGHT_BLUE)}'
        )
        return StepDecision(action='execute_now', payload=PhrasePromptPayload(matched))
    if matched.scene in entities:
        scene = entities[matched.scene]
        print(
            f'       {paint("[phrase]", BOLD, CYAN)} {paint(quoted, BOLD)} '
            f'-> {paint(scene.friendly_name, BOLD, BRIGHT_BLUE)}'
        )
        return StepDecision(action='execute_now', payload=PhraseScenePayload(matched))

    # Missing-scene phrase: log once and return None so the caller falls through to model evaluation.
    data_log.event('phrase', **matched.as_dict())
    return None


async def execute_prompt_phrase(
    phrase: Phrase,
    decision: StepDecision,
    step_fn: StepFn,
    execute_fn: ExecuteFn,
) -> StreamingRunResult:
    """Log a matched prompt phrase once and execute it in a non-recursive nested streaming session."""
    data_log.event('phrase', **phrase.as_dict())
    prompt_text = phrase.prompt or ''
    print(f'        {paint("--> Executing [phrase]:", BOLD, CYAN)} "{phrase.phrase}" -> "{prompt_text}"')

    # Preserve outer continuation history and step numbering inside the nested session.
    base_len = len(decision.history)
    nested = StreamingCommandSession(step_fn, execute_fn, initial_history=decision.history)
    nested.push(prompt_text)
    nested_speech = await nested.finish(prompt_text)
    new_clauses = nested.history[base_len:]
    return StreamingRunResult(
        speech=nested_speech,
        actions=tuple(act for clause in new_clauses for act in clause.actions),
        acted=bool(new_clauses),
        hard_error=nested.hard_error,
        undo_snapshots=tuple(snap for clause in new_clauses for snap in clause.undo_snapshots),
    )


async def run_streaming_turn(
    input_text: str,
    step_fn: StepFn,
    execute_fn: ExecuteFn,
) -> RunResult:
    """Run one full text command through `StreamingCommandSession` under a timed `'Turn done'` span."""
    print(f'\n{paint("Input:", BOLD)} {input_text}')
    with data_log.timed('Turn done'):
        session = StreamingCommandSession(step_fn, execute_fn)
        session.push(input_text)
        speech = await session.finish(input_text)
        actions = tuple(act for clause in session.history for act in clause.actions)
        return RunResult(
            speech=speech,
            actions=actions,
            acted=bool(session.history),
            hard_error=session.hard_error,
        )


def fill_missing_answers(questions: JsonChoices, response: SystemOneResponse) -> SystemOneResponse:
    """Pad any unpredicted dynamic entity questions with neutral zero-confidence defaults."""
    if not questions:
        return response

    # Copy existing predictions and supply neutral defaults for any unpredicted dynamic properties.
    filled = {**response.noul_answers, **response.choice_answers, **response.span_answers}
    missing = False
    for name, q in questions.items():
        if name in filled:
            continue
        missing = True
        if q.get('type') == 'noul':
            filled[name] = NoulAnswer(noul=0.0)
        elif q.get('type') == 'choice':
            choices = q.get('choices') or {}
            if choices:
                filled[name] = ChoiceAnswer([Choice(name=key, confidence=0.0) for key in choices])
        elif q.get('type') == 'span':
            filled[name] = SpanAnswer(text='', confidence=0.0)
    return SystemOneResponse(filled) if missing else response


def group_write_waves(write_ops: Sequence[WriteOp]) -> list[list[WriteOp]]:
    """Partition writes into concurrent waves whose `affected_entity_ids()` are pairwise disjoint.

    Disjoint entities execute concurrently via `asyncio.gather`, while repeated or overlapping
    targets (e.g. a `LightEntity` paired with its enclosing `AreaLightsEntity` or
    `AllLightsEntity`) are placed into sequential waves to prevent concurrent write races.
    """
    waves: list[list[WriteOp]] = []
    wave_affected: list[set[str]] = []
    for op in write_ops:
        entity = op[0]
        affected = set(entity.affected_entity_ids()) | {entity.id}
        if waves and wave_affected[-1].isdisjoint(affected):
            waves[-1].append(op)
            wave_affected[-1].update(affected)
        else:
            waves.append([op])
            wave_affected.append(affected)
    return waves


class ActionExecutor:
    """Cohesive execution engine for HA writes, scene shortcuts, LLM answers, and self-correction reverts."""

    def __init__(
        self,
        entities: Entities,
        llm: LLM,
        answer_system_prompt: str,
        conversation_system_prompt: str,
    ) -> None:
        self._entities = entities
        self._llm = llm
        self._answer_system_prompt = answer_system_prompt
        self._conversation_system_prompt = conversation_system_prompt

    async def query_llm(self, purpose: str, system_prompt: str, input: str) -> str:
        """Stream one prompt from the configured LLM, forwarding clauses to ``_SPEECH_SINK`` when set."""
        llm_query = LLMQuery(system_prompt=system_prompt, prompt=input)
        sink = _SPEECH_SINK.get()
        with data_log.timed(
            f'{self._llm.name} query',
            'llm',
            purpose=purpose,
            provider=self._llm.name,
            model=self._llm.model,
            system=system_prompt,
            input=input,
        ) as logged:
            parts: list[str] = []
            buf = ClauseBuffer() if sink is not None else None
            async for chunk in self._llm.stream_query(llm_query):
                if not chunk:
                    continue
                parts.append(chunk)
                if buf is not None and sink is not None:
                    for clause in buf.push(chunk):
                        sink.put_nowait(clause)
            if buf is not None and sink is not None:
                for clause in buf.flush():
                    sink.put_nowait(clause)
            output = logged['output'] = ''.join(parts)
            if (err := getattr(self._llm, '_last_error', None)) is not None:
                logged['error'] = err
        print(f'Answer: {output}')
        return output

    async def answer_entities(
        self,
        targets: Sequence[tuple[Entity, str]],
        question: str,
    ) -> StreamingRunResult:
        """Route one or more read-only or status-query entities to the LLM with combined live HA state."""
        home_data = '\n\n'.join(desc for _, desc in targets)
        answer = await self.query_llm(
            purpose='answer',
            system_prompt=self._answer_system_prompt,
            input=f'Home data:\n{home_data}\n\nUser question:\n{question}',
        )
        if answer:
            actions = (f'Answered: {answer}',)
        else:
            names = ', '.join(ent.friendly_name for ent, _ in targets)
            actions = (f'Checked {names}',)
        return StreamingRunResult(speech=answer, actions=actions, acted=True)

    async def answer_conversation(self, clause_text: str, *, announce: bool = True) -> StreamingRunResult:
        """Execute one conversational turn via the configured LLM."""
        if announce:
            print(f'        {paint("--> Executing [conversation]:", BOLD, MAGENTA)} "{clause_text}"')
        reply = await self.query_llm('conversation', self._conversation_system_prompt, clause_text)
        return StreamingRunResult(
            speech=reply,
            actions=(f'Answered: {reply}',) if reply else (),
            acted=True,
        )

    async def activate_scene_phrase(
        self,
        phrase: Phrase,
        clause_text: str,
        *,
        log_phrase: bool = True,
        announce: bool = True,
    ) -> StreamingRunResult:
        """Log a matched scene phrase and activate its Home Assistant scene directly."""
        if log_phrase:
            data_log.event('phrase', **phrase.as_dict())
        if phrase.scene not in self._entities:
            return StreamingRunResult()

        if announce:
            print(
                f'        {paint("--> Executing [phrase]:", BOLD, CYAN)} '
                f'"{clause_text}" -> {paint(phrase.scene, BRIGHT_BLUE)}'
            )
        scene = self._entities[phrase.scene]
        result: WriteResult = await scene.write({'activate': True})
        data_log.event('write', target=phrase.scene, ok=result.ok, speech=result.speech)
        if not result.ok:
            msg = result.speech or "I couldn't take that action."
            if announce:
                print(f'        {paint("--> Action failed:", BOLD, RED)} {msg}')
            return StreamingRunResult(speech=msg, hard_error=True)

        action = scene.describe_action({'activate': True}, {}, result)
        if action and announce:
            print(f'        {paint("--> Action:", BOLD, GREEN)} {paint(action, GREEN)}')
        return StreamingRunResult(
            speech=result.speech,
            actions=(action,) if action else (),
            acted=True,
        )

    async def revert_prior_clause(
        self,
        prior_snapshots: Sequence[UndoSnapshot],
        upcoming_writes: Sequence[WriteOp] = (),
    ) -> bool:
        """Delegate best-effort self-correction reverts cleanly to each snapshot entity's `revert()` hook."""
        # Map upcoming values by both entity ID and every affected physical entity ID for overlap awareness.
        upcoming_by_entity: dict[str, dict[str, EntityValue]] = {}
        for entity, values, _ in upcoming_writes:
            upcoming_by_entity.setdefault(entity.id, {}).update(values)
            for aid in entity.affected_entity_ids():
                if aid != entity.id:
                    upcoming_by_entity.setdefault(aid, {}).update(values)

        if not prior_snapshots:
            return False

        async def _revert_one(snap: UndoSnapshot) -> bool:
            entity = snap.entity
            upcoming_vals = upcoming_by_entity.get(entity.id, {})
            try:
                ok = await entity.revert(
                    snap.pre_write_data,
                    snap.written_values,
                    upcoming_vals,
                    upcoming_by_entity=upcoming_by_entity,
                )
                if ok:
                    data_log.event('revert', target=entity.id, values=snap.written_values, ok=True)
                    return True
            except Exception as exc:
                print(f'        {paint("--> Revert failed:", YELLOW)} {entity.id}: {exc}')
                data_log.event('revert', target=entity.id, values=snap.written_values, ok=False)
            return False

        # Revert all prior clause snapshots concurrently to cut multi-entity correction latency.
        results = await asyncio.gather(*(_revert_one(snap) for snap in prior_snapshots))
        return any(results)

    async def execute_writes(
        self,
        write_ops: Sequence[WriteOp],
        *,
        announce: bool = True,
    ) -> StreamingRunResult:
        """Execute queued writes in conflict-aware concurrent waves with fail-fast `hard_error` handling."""
        if not write_ops:
            return StreamingRunResult()

        spoken: list[str] = []
        actions: list[str] = []
        undo_snapshots: list[UndoSnapshot] = []
        acted = False
        hard_error = False

        # Run each conflict-free wave concurrently and halt remaining waves on the first hard error.
        for wave in group_write_waves(write_ops):
            results: list[WriteResult] = list(
                await asyncio.gather(*(ent.write(vals, data) for ent, vals, data in wave))
            )
            for (entity, values, data), result in zip(wave, results):
                data_log.event('write', target=entity.id, ok=result.ok, speech=result.speech)
                if not result.ok:
                    hard_error = True
                    msg = result.speech or "I couldn't take that action."
                    if announce:
                        print(f'        {paint("--> Action failed:", BOLD, RED)} {msg}')
                    if msg not in spoken:
                        spoken.append(msg)
                    continue

                acted = True
                undo_snapshots.append(
                    UndoSnapshot(entity=entity, pre_write_data=data, written_values=dict(values))
                )
                action = entity.describe_action(values, data, result)
                if action:
                    if announce:
                        print(f'        {paint("--> Action:", BOLD, GREEN)} {paint(action, GREEN)}')
                    actions.append(action)
                if result.speech:
                    spoken.append(result.speech)

            if hard_error:
                break

        return StreamingRunResult(
            speech=' '.join(s for s in spoken if s),
            actions=tuple(actions),
            acted=acted,
            hard_error=hard_error,
            undo_snapshots=tuple(undo_snapshots),
        )

    async def execute_clause(
        self,
        write_ops: Sequence[WriteOp],
        answer_targets: Sequence[tuple[Entity, str]],
        question: str,
        *,
        announce: bool = True,
    ) -> StreamingRunResult:
        """Run queued writes and follow up with one combined LLM answer for status/read-only targets."""
        write_res = await self.execute_writes(write_ops, announce=announce)
        if not answer_targets or write_res.hard_error:
            return write_res

        # Preserve spoken ordering if a write produced speech before streaming the follow-up LLM answer.
        if (sink := _SPEECH_SINK.get()) is not None and write_res.speech.strip():
            sink.put_nowait(write_res.speech.strip())

        answer_res = await self.answer_entities(answer_targets, question)
        spoken = [s for s in (write_res.speech, answer_res.speech) if s]
        return StreamingRunResult(
            speech=' '.join(spoken),
            actions=(*write_res.actions, *answer_res.actions),
            acted=write_res.acted or answer_res.acted,
            hard_error=write_res.hard_error,
            undo_snapshots=write_res.undo_snapshots,
        )
