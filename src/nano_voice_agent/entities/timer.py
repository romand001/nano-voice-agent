"""In-memory voice timer entity supporting duration, clock-time, relative extend/shorten, and revert."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any

from nano_voice_agent.entities.entity import Access, Entity, EntityData, EntityValue, Enum, JsonChoices, Property, Range, WriteResult
from nano_voice_agent.timers import Timer, Timers

_MAX_TIMER_SECONDS = 23 * 3600 + 59 * 60 + 59


def _next_clock_occurrence(now: datetime, hour: int, minute: int) -> datetime:
    """Return the next future datetime strictly after `now` matching `hour:minute`."""
    cand = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return cand if cand > now else cand + timedelta(days=1)


def _to_int(value: Any, default: int | None = None) -> int | None:
    """Parse a raw int or numeric string into an `int`, returning `default` when absent or invalid."""
    if value is None:
        return default
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return default
    return default


class _ClockHour(Range):
    # an hour of the day, offered as "3 PM (15:00)" so the model can tell morning from afternoon
    def format(self, value) -> str:
        return f'{int(value) % 12 or 12} {"AM" if int(value) < 12 else "PM"} ({int(value):02d}:00)'


def _span(delta: timedelta) -> str:
    # a length of time as spoken, such as "1 hour 5 minutes" or "30 seconds"; seconds are left out past an hour
    total = max(0, round(delta.total_seconds()))
    hours, minutes, seconds = total // 3600, total // 60 % 60, total % 60
    parts = [(hours, 'hour'), (minutes, 'minute')] + ([] if hours else [(seconds, 'second')])
    spoken = [f'{count} {unit}{"" if count == 1 else "s"}' for count, unit in parts if count]
    return ' '.join(spoken) or '0 seconds'


def _clock(due: datetime, now: datetime) -> str:
    # a time of day as spoken, such as "3:05 PM", or "7:00 AM tomorrow"
    day = '' if due.date() == now.date() else ' tomorrow' if due.date() == (now + timedelta(days=1)).date() else f' on {due:%A}'
    return f'{due.hour % 12 or 12}:{due.minute:02d} {"AM" if due.hour < 12 else "PM"}{day}'


def _when(timer: Timer, now: datetime) -> str:
    return f'in {_span(timer.due - now)}, at {_clock(timer.due, now)}'


class TimerEntity(Entity):
    """
    Voice timers, kept by the harness rather than Home Assistant. A step sets a timer, or cancels or moves the next one.
    """

    domain = 'timer'
    # every question is asked every time; the action says which answers are used. Each description is its question.
    properties = [
        Property('action', 'What should the command do with the timers?', Access.WRITE, Enum({
            'set': 'Start a new timer',
            'cancel': 'Cancel the next timer',
            'modify': 'Change when the next timer goes off',
        }), required=True),
        Property('when', 'Does the command give a length of time from now, or a time of day?', Access.WRITE, Enum({
            'duration': 'A length of time from now, such as 5 minutes, 90 seconds, or 1 hour and 20 minutes',
            'clock': 'A time of day, such as 3:30 PM or 7 in the morning',
        }), required=True),
        Property('hours', 'How many whole hours long should the timer be? 0 if the length has no hours, or the command gives a time of day.',
                 Access.WRITE, Range(0, 23, unit=' hours'), required=True),
        Property('minutes', 'How many minutes long should the timer be, besides its hours? 0 if the length has no minutes.',
                 Access.WRITE, Range(0, 59, unit=' minutes'), required=True),
        Property('seconds', 'How many seconds long should the timer be, besides its hours and minutes? 0 if the length has no seconds.',
                 Access.WRITE, Range(0, 59, unit=' seconds'), required=True),
        Property('clock_hour', 'At what hour of the day should the timer go off? 0 if the command gives a length of time.',
                 Access.WRITE, _ClockHour(0, 23), required=True),
        Property('clock_minute', 'At how many minutes past the hour should the timer go off? 0 if the command names none.',
                 Access.WRITE, Range(0, 59, unit=' minutes past the hour'), required=True),
    ]

    def __init__(self, timers: Timers):
        super().__init__('harness.timer', 'Timer', None, None)
        self._timers = timers

    @property
    def target_label(self) -> str:
        return 'Timer: set, cancel, or change a timer'

    async def fetch(self) -> EntityData:
        return {'now': self._timers.now(), 'pending': self._timers.pending()}

    def describe(self, data: EntityData) -> str:
        now = data.get('now') or self._timers.now()
        pending = data.get('pending') or []
        timers = ', '.join(_when(timer, now) for timer in pending) if pending else 'none'
        return f'{self.friendly_name}:\n\tlocal time {_clock(now, now)}\n\ttimers {timers}.'

    def describe_compact(self, data: EntityData) -> str:
        """Compact one-line timer status for the agentic scratchpad."""
        now = data.get('now') or self._timers.now()
        pending = data.get('pending') or []
        timers = ', '.join(_when(timer, now) for timer in pending) if pending else 'none'
        return f'Timer (now {_clock(now, now)}): {timers}'

    def speak_questions(self) -> JsonChoices:
        """Ask whether to speak active timers or the current local time."""
        return {
            'speak_timers': {
                'type': 'noul',
                'question': 'Should the assistant speak the active timers and when they go off?',
            },
            'speak_time': {
                'type': 'noul',
                'question': 'Should the assistant speak the current local time?',
            },
        }

    def speak(self, props: Sequence[str], data: EntityData) -> str:
        """Render active timers and/or current time into a deterministic spoken sentence."""
        now = data.get('now') or self._timers.now()
        pending = data.get('pending') or []
        chosen = set(props) if props else {'timers'}
        parts: list[str] = []
        if 'time' in chosen:
            parts.append(f"It's {_clock(now, now)}.")
        if 'timers' in chosen or not parts:
            if not pending:
                parts.append('You have no active timers.')
            elif len(pending) == 1:
                parts.append(f'You have 1 timer, going off {_when(pending[0], now)}.')
            else:
                whens = [_when(timer, now) for timer in pending]
                parts.append(f'You have {len(pending)} timers: {", ".join(whens[:-1])}, and {whens[-1]}.')
        return ' '.join(parts)

    def questions(self, data: EntityData | None = None) -> JsonChoices:
        effective_data = self.static_attrs if data is None else data
        return {
            prop.name: {'type': 'choice', 'question': prop.description, 'choices': prop.options.choices(effective_data)}
            for prop in self.writable_properties
        }

    def resolve_values(self, raw_values: dict[str, Any], data: EntityData) -> dict[str, EntityValue]:
        """Resolve `extend`/`shorten` timer deltas and `clock` meridiem disambiguation against live `data`."""
        resolved = dict(raw_values)
        action = resolved.get('action')

        # Resolve extend/shorten by shifting the soonest pending timer's due timestamp.
        if action in ('extend', 'shorten'):
            hours = _to_int(resolved.get('hours'), 0) or 0
            minutes = _to_int(resolved.get('minutes'), 0) or 0
            seconds = _to_int(resolved.get('seconds'), 0) or 0
            delta = timedelta(hours=hours, minutes=minutes, seconds=seconds)

            now: datetime = data.get('now') or self._timers.now()
            pending = data.get('pending') or []
            resolved['action'] = 'modify'
            resolved['when'] = 'duration'

            if pending and delta > timedelta(0):
                base_due = pending[0].due
                new_due = base_due + delta if action == 'extend' else base_due - delta
                remaining = round((new_due - now).total_seconds())
                if remaining <= 0:
                    nh, nm, ns = 0, 0, 0
                else:
                    total = min(remaining, _MAX_TIMER_SECONDS)
                    nh, nm, ns = total // 3600, (total % 3600) // 60, total % 60
                resolved['hours'], resolved['minutes'], resolved['seconds'] = nh, nm, ns
            elif not pending:
                # Preserve non-zero delta so TimerEntity.write() speaks "There are no timers to change."
                resolved['hours'], resolved['minutes'], resolved['seconds'] = hours, minutes, seconds
            else:
                resolved['hours'], resolved['minutes'], resolved['seconds'] = 0, 0, 0

        # Disambiguate clock-time meridiem ('am', 'pm', or next upcoming 12h slot for 'unspecified').
        if resolved.get('when') == 'clock' and 'meridiem' in resolved:
            mer = resolved['meridiem']
            hr = _to_int(resolved.get('clock_hour'))
            mn = _to_int(resolved.get('clock_minute'), 0)
            if hr is not None and mn is not None:
                h12 = hr % 12
                if mer == 'am':
                    resolved_hour = h12
                elif mer == 'pm':
                    resolved_hour = h12 + 12
                elif mer == 'unspecified':
                    now = data.get('now') or self._timers.now()
                    resolved_hour = min(
                        (h12, h12 + 12),
                        key=lambda h: _next_clock_occurrence(now, h, mn) - now,
                    )
                else:
                    resolved_hour = hr
                resolved['clock_hour'] = resolved_hour
                resolved.setdefault('clock_minute', mn)

        return super().resolve_values(resolved, data)

    def _due(self, values: dict[str, EntityValue], now: datetime) -> datetime | None:
        # None when the model is unsure of any part of the time, or the length is zero
        if values.get('when') == 'duration' and all(name in values for name in ('hours', 'minutes', 'seconds')):
            length = timedelta(hours=values['hours'], minutes=values['minutes'], seconds=values['seconds'])
            return now + length if length else None
        if values.get('when') == 'clock' and all(name in values for name in ('clock_hour', 'clock_minute')):
            due = now.replace(hour=values['clock_hour'], minute=values['clock_minute'], second=0, microsecond=0)
            # a time already past today means tomorrow
            return due if due > now else due + timedelta(days=1)
        return None

    async def write(
        self,
        values: dict[str, EntityValue],
        data: EntityData | None = None,
        *,
        allow_fetch: bool = True,
    ) -> WriteResult:
        # every write says what it did
        action = values.get('action')
        now = self._timers.now()
        if action == 'cancel':
            timer = self._timers.cancel_next()
            return WriteResult(True, f'Timer cancelled. {self._summary(now)}' if timer else 'There are no timers to cancel.')

        due = self._due(values, now)
        if action not in ('set', 'modify') or due is None:
            return WriteResult(False)
        if action == 'set':
            timer = self._timers.add(due)
            return WriteResult(True, f'Timer set for {_span(timer.due - now)}, at {_clock(timer.due, now)}.')
        timer = self._timers.modify_next(due)
        if timer is None:
            return WriteResult(True, 'There are no timers to change.')
        return WriteResult(True, f'Timer changed to go off {_when(timer, now)}. {self._summary(now)}')

    async def revert(
        self,
        pre_data: EntityData,
        written_values: dict[str, EntityValue],
        upcoming_values: dict[str, EntityValue] | None = None,
        *,
        upcoming_by_entity: Mapping[str, Mapping[str, EntityValue]] | None = None,
    ) -> bool:
        """Best-effort undo a previous timer set, modify, or cancel from its pre-write snapshot."""
        upcoming = upcoming_values or {}
        written_action = written_values.get('action')
        upcoming_action = upcoming.get('action')
        pre_pending = pre_data.get('pending') or []
        now = self._timers.now()

        # Cancel any newly added timer unless the replacement already modifies or cancels it.
        if written_action == 'set':
            if upcoming_action in ('modify', 'cancel'):
                return False
            pre_ids = {t.id for t in pre_pending}
            added = [t for t in self._timers.pending() if t.id not in pre_ids]
            cancelled_any = False
            for added_timer in added:
                if self._timers.cancel(added_timer.id) is not None:
                    cancelled_any = True
            if not cancelled_any and not pre_pending and self._timers.pending():
                cancelled_any = self._timers.cancel_next() is not None
            return cancelled_any

        # Restore a modified timer's original due timestamp unless the replacement modifies it again.
        if written_action == 'modify' and pre_pending and upcoming_action != 'modify':
            orig_due = pre_pending[0].due
            if orig_due > now:
                return self._timers.modify_next(orig_due) is not None
            return False

        # Re-add a cancelled timer if the replacement targets something else and it has not elapsed.
        if written_action == 'cancel' and pre_pending and upcoming_action != 'cancel':
            orig_due = pre_pending[0].due
            if orig_due > now:
                self._timers.add(orig_due)
                return True
            return False

        return False

    def _summary(self, now: datetime) -> str:
        # how many timers are left and when each goes off
        pending = self._timers.pending()
        if not pending:
            return 'No timers left.'
        if len(pending) == 1:
            return f'1 timer left, {_when(pending[0], now)}.'
        whens = [_when(timer, now) for timer in pending]
        return f'{len(pending)} timers left: {", ".join(whens[:-1])}, and {whens[-1]}.'
