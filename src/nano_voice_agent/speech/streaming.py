"""Per-word streaming command execution and incremental continuation state.

Runs a single-pass step callback (``step_fn``) on each newly arrived command word
from the STT server while the speaker is still talking. Supports:
- ``wait``: keep listening
- ``execute_now`` / ``conversation``: execute ``words[:i+1]`` and commit to history
- ``execute_prev``: 1-word lookahead rollback executing ``words[:i]`` while leaving
  ``words[i]`` (e.g. ``"and"`` or the next clause's verb) unconsumed for clause 2
- ``accidental``: silently drop and stop stepping the turn without invoking
  ``execute_fn`` or speaking a reply
- turn-end fallback: on ``finish()``, evaluates remaining unacted words with
  ``turn_end=True`` so held modifiable commands execute cleanly on silence.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
import math
from typing import Any, Literal, Protocol

from nano_voice_agent.contract.tokenizer import (
    extract_command_tokens as _extract_command_tokens,
    format_clause as _format_clause,
)
from nano_voice_agent.observability import data_log
from nano_voice_agent.observability.console import BOLD, YELLOW, paint

_ANCHOR_WINDOW = 3
_SHIFTS: tuple[int, ...] = (0, *(delta for step in range(1, _ANCHOR_WINDOW + 1) for delta in (-step, step)))
# Matches TriggerGateModel / EttinStreaming default turn-end actionable threshold.
_TURN_END_ACTIONABLE_THRESHOLD = 0.35

HoldMode = Literal["acted", "held", "incomplete"]


def _decision_is_incomplete(decision: StepDecision) -> bool | None:
    """Return True when gate probabilities say the prefix is still incomplete even at turn end."""
    if decision.action != "wait":
        return False
    pred = getattr(decision.payload, "prediction", None)
    probs = getattr(pred, "gate_probs", None)
    if not isinstance(probs, Mapping) or not probs:
        return None
    actionable = (
        float(probs.get("execute_now", 0.0))
        + float(probs.get("execute_prev", 0.0))
        + float(probs.get("conversation", 0.0))
    )
    raw_thr = getattr(pred, "turn_end_threshold", None)
    threshold = (
        float(raw_thr)
        if isinstance(raw_thr, (int, float)) and not isinstance(raw_thr, bool) and math.isfinite(raw_thr)
        else _TURN_END_ACTIONABLE_THRESHOLD
    )
    return actionable < threshold


class PartialRunResult(Protocol):
    """Structural contract for streaming action execution results."""

    @property
    def speech(self) -> str: ...

    @property
    def actions(self) -> tuple[str, ...]: ...

    @property
    def acted(self) -> bool: ...

    @property
    def hard_error(self) -> bool: ...


@dataclass(frozen=True)
class CompletedClause:
    """One partial command clause that already executed mid-utterance."""

    text: str
    actions: tuple[str, ...]
    undo_snapshots: tuple[Any, ...] = ()


@dataclass(frozen=True)
class StepContext:
    """Execution metadata attached to a triggered `StepDecision` by `StreamingCommandSession`."""

    turn_end: bool = False
    step_num: int = 1
    history: tuple[CompletedClause, ...] = ()
    has_acted: bool = False


@dataclass(frozen=True)
class PhraseScenePayload:
    """Typed decision payload for a matched Home Assistant scene phrase shortcut."""

    phrase: Any


@dataclass(frozen=True)
class PhrasePromptPayload:
    """Typed decision payload for a matched prompt-expansion phrase shortcut."""

    phrase: Any


@dataclass(frozen=True)
class FallbackPayload:
    """Typed decision payload for escalating an unresolved turn-end wait to batch SystemOne."""

    prediction: Any = None


@dataclass(frozen=True)
class PredictionPayload:
    """Typed decision payload carrying a unified single-pass `StreamingPrediction`."""

    prediction: Any


@dataclass(frozen=True)
class TriggerPayload:
    """Typed decision payload carrying a 3-stage `TriggerPrediction`."""

    prediction: Any


DecisionPayload = (
    PhraseScenePayload
    | PhrasePromptPayload
    | FallbackPayload
    | PredictionPayload
    | TriggerPayload
)


@dataclass(frozen=True)
class StepDecision:
    """Decision returned by a single-pass streaming step evaluation."""

    action: str  # 'wait' | 'execute_now' | 'execute_prev' | 'conversation' | 'accidental'
    payload: DecisionPayload | Any = None
    context: StepContext = field(default_factory=StepContext)

    @property
    def turn_end(self) -> bool:
        return self.context.turn_end

    @property
    def step_num(self) -> int:
        return self.context.step_num

    @property
    def history(self) -> tuple[CompletedClause, ...]:
        return self.context.history

    @property
    def has_acted(self) -> bool:
        return self.context.has_acted


class StepFn(Protocol):
    def __call__(self, state: str, *, clause_text: str = "", turn_end: bool = False) -> Awaitable[StepDecision]: ...


ExecuteFn = Callable[[StepDecision, str, str], Awaitable[PartialRunResult]]


def format_streaming_state(history: Sequence[CompletedClause], current: str) -> str:
    """Format the streaming gate / harness prompt state.

    Before any clause has acted, returns ``current`` as plain text. Once at
    least one clause has acted, emits the structured ``User says:`` /
    ``<action performed> ...`` / ``User continues the command as such:`` prompt.
    """
    if not history:
        return current

    lines: list[str] = []
    for index, clause in enumerate(history):
        lines.append("User says:" if index == 0 else "User continues the command as such:")
        lines.append(clause.text)
        lines.extend(f"<action performed> {cleaned}" for action in clause.actions if (cleaned := action.strip()))
    lines.append("User continues the command as such:")
    lines.append(current)
    return "\n".join(lines)


def _common_prefix_len(left: Sequence[str], right: Sequence[str]) -> int:
    for i, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return i
    return min(len(left), len(right))


def _rendered_tokens(surface_words: Sequence[str], trailing_punct: Sequence[str]) -> list[str]:
    """Build case-folded rendered tokens preserving ITN symbols (e.g. ``%``) and trailing ``?``/``!``."""
    return [f"{word.lower()}{punct}" for word, punct in zip(surface_words, trailing_punct)]


def _match_anchor_shift(
    norm_words: Sequence[str],
    anchor: Sequence[str],
    expected_end: int,
) -> int | None:
    """Find the closest shift matching ``anchor`` near ``expected_end`` (or further left for multi-word anchors)."""
    width = len(anchor)
    total = len(norm_words)
    # First check small shifts in either direction for minor STT insertions/deletions.
    for delta in _SHIFTS:
        end = expected_end + delta
        start = end - width
        if 0 <= start and end <= total and all(norm_words[start + i] == anchor[i] for i in range(width)):
            return delta

    # If STT collapsed a longer duplicated prefix, allow multi-word anchors to match further left.
    if width >= 2:
        max_end = min(total, expected_end - _ANCHOR_WINDOW - 1)
        for end in range(max_end, width - 1, -1):
            start = end - width
            if all(norm_words[start + i] == anchor[i] for i in range(width)):
                return end - expected_end
    return None


def _anchor_candidates(consumed_norm: Sequence[str]) -> Iterator[tuple[Sequence[str], int]]:
    """Yield ``(anchor, expected_end)`` pairs from strongest to weakest near the consumed boundary."""
    consumed_len = len(consumed_norm)
    # 1. Multi-word exact tail anchor near consumed_len.
    for width in range(min(3, consumed_len), 1, -1):
        yield consumed_norm[consumed_len - width : consumed_len], consumed_len
    # 2. Multi-word penultimate anchor (handles edits to the last consumed word itself).
    for width in range(min(3, consumed_len - 1), 1, -1):
        yield consumed_norm[consumed_len - 1 - width : consumed_len - 1], consumed_len - 1
    # 3. Single-word exact tail anchor near consumed_len.
    yield consumed_norm[consumed_len - 1 : consumed_len], consumed_len


def unconsumed_start(norm_words: Sequence[str], consumed_norm: Sequence[str]) -> int:
    """Index of the first unconsumed word in ``norm_words``.

    Uses an exact prefix match first, then a small-window anchor fallback around
    ``len(consumed_norm)`` so minor STT edits to already-consumed words neither
    re-trigger old clauses nor drop newly spoken words.
    """
    consumed_len = len(consumed_norm)
    if consumed_len == 0:
        return 0

    total = len(norm_words)
    if total >= consumed_len and all(norm_words[i] == consumed_norm[i] for i in range(consumed_len)):
        return consumed_len

    for anchor, expected_end in _anchor_candidates(consumed_norm):
        delta = _match_anchor_shift(norm_words, anchor, expected_end)
        if delta is not None:
            return max(0, min(total, consumed_len + delta))

    return min(total, consumed_len)


class StreamingCommandSession:
    """Background per-word command stepper and executor for a single voice turn."""

    def __init__(
        self,
        step_fn: StepFn,
        execute_fn: ExecuteFn,
        *,
        initial_history: Sequence[CompletedClause] = (),
    ) -> None:
        self._step_fn = step_fn
        self._execute_fn = execute_fn
        self._history: list[CompletedClause] = list(initial_history)
        self._has_acted = bool(initial_history)
        self._consumed_norm: list[str] = []
        self._checked_norm: list[str] = []
        self._checked_rendered: list[str] = []
        self._replies: list[str] = []
        self._hard_error = False
        self._latest_transcript = ""
        self._done = False
        self._cancelled = False
        self._dropped = False
        self._halted = False
        self._last_incomplete: bool | None = None
        self._last_hold_mode: HoldMode = "held"
        self._event = asyncio.Event()
        self.state_changed = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._error: Exception | None = None

    @property
    def history(self) -> tuple[CompletedClause, ...]:
        return tuple(self._history)

    @property
    def replies(self) -> tuple[str, ...]:
        return tuple(self._replies)

    @property
    def has_reply(self) -> bool:
        return bool(self._replies)

    @property
    def hard_error(self) -> bool:
        return self._hard_error

    @property
    def dropped(self) -> bool:
        return self._dropped

    @property
    def halted(self) -> bool:
        return self._halted

    @property
    def has_unconsumed_words(self) -> bool:
        """Whether the latest transcript still contains command words after the last executed clause."""
        _, norm_words, _ = _extract_command_tokens(self._latest_transcript)
        return unconsumed_start(norm_words, self._consumed_norm) < len(norm_words)

    @property
    def hold_mode(self) -> HoldMode:
        """Current semantic turn-end hold hint for ``UtteranceSegmenter``."""
        if self._dropped or self._halted:
            return "acted"
        if not self.has_unconsumed_words:
            return "acted" if self._has_acted else "held"
        if self._last_incomplete is True:
            return "incomplete"
        return "held"

    def _sync_hold_mode(self) -> None:
        """Notify ``Turn._segment`` whenever the semantic hold mode transitions."""
        mode = self.hold_mode
        if mode != self._last_hold_mode:
            self._last_hold_mode = mode
            self.state_changed.set()

    def _next_step_num(self) -> int:
        """Compute the 1-based step index across all previously executed clause actions."""
        return 1 + sum(max(1, len(clause.actions)) for clause in self._history)

    def push(self, transcript: str) -> None:
        """Record the latest STT transcript and wake the background worker."""
        if self._done or self._cancelled or self._dropped or self._halted:
            return
        self._latest_transcript = transcript
        self._sync_hold_mode()
        if self._task is None:
            # Start lazily so the worker inherits the active data_log.turn() contextvar.
            self._task = asyncio.create_task(self._worker())
        self._event.set()

    async def finish(self, final_transcript: str = "") -> str:
        """Finish processing queued words, run turn-end fallback on leftover words, and return buffered replies."""
        if not self._done and not self._cancelled and not self._dropped and not self._halted:
            if self._error is None and final_transcript:
                self.push(final_transcript)
            self._done = True
            self._event.set()

        task = self._task
        if task is not None:
            try:
                await task
            except asyncio.CancelledError:
                if not self._cancelled:
                    raise

        if self._error is not None:
            raise self._error
        return " ".join(self._replies)

    async def cancel(self) -> None:
        """Cancel and await the background worker safely (idempotent)."""
        self._done = True
        self._cancelled = True
        self._event.set()
        task = self._task
        if task is None:
            return
        if not task.done():
            task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    async def _worker(self) -> None:
        """Drain arrived words sequentially and flush leftover words once the turn ends."""
        try:
            while True:
                if self._dropped or self._halted:
                    return
                self._event.clear()
                if await self._step_once() or self._event.is_set():
                    continue
                if self._done:
                    if not self._cancelled and not self._dropped and not self._halted:
                        await self._flush_turn_end()
                    return
                await self._event.wait()
        except Exception as exc:
            self._error = exc

    def _drop_accidental(self, clause_text: str, state: str, *, turn_end: bool) -> None:
        """Silently drop an accidental/non-directed turn and stop further stepping."""
        self._dropped = True
        self._done = True
        self.state_changed.set()
        data_log.event(
            "stream_trigger",
            action="accidental",
            partial=clause_text,
            state=state,
            acted=False,
            actions=[],
            speech="",
            hard_error=False,
            dropped=True,
            turn_end=turn_end,
        )

    def _next_candidate(self) -> tuple[list[str], list[str], list[str], int, int] | None:
        """Compute the next unchecked single-word prefix beyond already-consumed words."""
        surface_words, norm_words, trailing_punct = _extract_command_tokens(self._latest_transcript)
        start = unconsumed_start(norm_words, self._consumed_norm)
        rem_surface = surface_words[start:]
        rem_norm = norm_words[start:]
        rem_trailing = trailing_punct[start:]
        rem_rendered = _rendered_tokens(rem_surface, rem_trailing)

        common = _common_prefix_len(self._checked_norm, rem_norm)
        if common >= len(rem_norm):
            # Re-score the prefix once if ITN surface punctuation (e.g. "100" -> "100%") or trailing ?/! changed.
            if rem_norm and rem_rendered != self._checked_rendered[: len(rem_norm)]:
                return rem_surface, rem_trailing, norm_words, start, len(rem_norm)
            self._checked_norm = list(rem_norm)
            self._checked_rendered = rem_rendered
            return None

        return rem_surface, rem_trailing, norm_words, start, common + 1

    async def _step_once(self) -> bool:
        """Evaluate the next single-word prefix and trigger immediately or with 1-word rollback."""
        if self._dropped or self._halted:
            return False
        nxt = self._next_candidate()
        if nxt is None:
            return False

        # Build the next candidate prefix with trailing punctuation and mark it checked before awaiting.
        rem_surface, rem_trailing, norm_words, start, next_len = nxt
        candidate = _format_clause(rem_surface[:next_len], rem_trailing[:next_len])
        candidate_norm = list(norm_words[start : start + next_len])
        state = format_streaming_state(self._history, candidate)
        self._checked_norm = candidate_norm
        self._checked_rendered = _rendered_tokens(rem_surface[:next_len], rem_trailing[:next_len])

        # Score the current prefix with the streaming step callback.
        decision = await self._step_fn(state, clause_text=candidate, turn_end=False)
        if decision.action == "wait":
            self._last_incomplete = _decision_is_incomplete(decision)
            self._sync_hold_mode()
            return True
        if decision.action == "accidental":
            self._drop_accidental(candidate, state, turn_end=False)
            return False

        # On execute_prev, execute the previous prefix and leave the lookahead word for the next clause.
        if decision.action == "execute_prev":
            if next_len < 2:
                return True
            exec_clause = _format_clause(rem_surface[: next_len - 1], rem_trailing[: next_len - 1])
            kept_word = rem_surface[next_len - 1]
            exec_state = format_streaming_state(self._history, exec_clause)
            exec_consumed = list(norm_words[: start + next_len - 1])
            print(
                f'        {paint("--> Rollback [execute_prev]:", BOLD, YELLOW)} '
                f'executing "{exec_clause}", keeping "{paint(kept_word, YELLOW)}" for next clause'
            )
            await self._trigger(
                decision,
                exec_clause,
                exec_state,
                exec_consumed,
                kept_word=kept_word,
                turn_end=False,
            )
            return not self._halted

        # On execute_now or conversation, execute and consume through the current word.
        consumed_prefix = list(norm_words[: start + next_len])
        await self._trigger(decision, candidate, state, consumed_prefix, turn_end=False)
        return not self._halted

    async def _flush_turn_end(self) -> None:
        """Re-evaluate any unacted trailing words at silence with `turn_end=True`."""
        if self._dropped or self._halted:
            return
        surface_words, norm_words, trailing_punct = _extract_command_tokens(self._latest_transcript)
        start = unconsumed_start(norm_words, self._consumed_norm)
        rem_surface = surface_words[start:]
        if not rem_surface:
            return
        rem_trailing = trailing_punct[start:]

        # Rebuild the remaining clause preserving trailing punctuation (e.g. "?") for model and LLM.
        final_clause = _format_clause(rem_surface, rem_trailing)
        final_state = format_streaming_state(self._history, final_clause)
        decision = await self._step_fn(final_state, clause_text=final_clause, turn_end=True)
        if decision.action == "accidental":
            self._drop_accidental(final_clause, final_state, turn_end=True)
            return
        if decision.action != "wait":
            await self._trigger(decision, final_clause, final_state, list(norm_words), turn_end=True)

    async def _trigger(
        self,
        decision: StepDecision,
        clause_text: str,
        state: str,
        consumed_prefix: list[str],
        *,
        kept_word: str | None = None,
        turn_end: bool = False,
    ) -> None:
        """Run the execute callback, log telemetry, and commit history/consumed boundary on action."""
        # Attach immutable StepContext metadata without breaking 3-arg execute_fn callers.
        ctx = StepContext(
            turn_end=turn_end,
            step_num=self._next_step_num(),
            history=tuple(self._history),
            has_acted=bool(self._history),
        )
        enriched = replace(decision, context=ctx)

        # Execute the decided action, fail-fast halt on hard_error, and record turn telemetry.
        result = await self._execute_fn(enriched, state, clause_text)
        speech = (result.speech or "").strip()
        actions = tuple(result.actions)
        acted = bool(result.acted)
        hard_error = bool(result.hard_error)
        if hard_error:
            self._hard_error = True
            self._halted = True
            self._done = True

        extra = {"kept_word": kept_word} if kept_word is not None else {}
        data_log.event(
            "stream_trigger",
            action=enriched.action,
            partial=clause_text,
            state=state,
            acted=acted,
            actions=list(actions),
            speech=speech,
            hard_error=hard_error,
            turn_end=turn_end,
            **extra,
        )

        # Advance the consumed word boundary only when an action ran or hit a hard error.
        if acted or hard_error:
            if acted:
                self._has_acted = True
                undo_snapshots = tuple(getattr(result, "undo_snapshots", ()) or ())
                self._history.append(
                    CompletedClause(text=clause_text, actions=actions, undo_snapshots=undo_snapshots)
                )
            if speech:
                self._replies.append(speech)
            self._consumed_norm = consumed_prefix
            self._checked_norm = []
            self._checked_rendered = []
            self._last_incomplete = None
            self._last_hold_mode = self.hold_mode
            self.state_changed.set()
        elif turn_end and speech:
            # Speak unactionable turn-end replies without recording a completed clause.
            self._replies.append(speech)
            self.state_changed.set()
