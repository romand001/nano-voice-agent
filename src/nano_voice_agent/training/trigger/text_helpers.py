"""Pure-Python text, continuation-state, and Nemotron ITN helpers shared by TriggerGate data builders."""

from __future__ import annotations

from collections.abc import Sequence
import re
from typing import Any

from nano_voice_agent.contract.tokenizer import strip_wake_prefix, tokenize_words
from nano_voice_agent.speech.streaming import CompletedClause, format_streaming_state

_SPOKEN_UNITS: dict[str, int] = {
    'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
    'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10, 'eleven': 11,
    'twelve': 12, 'thirteen': 13, 'fourteen': 14, 'fifteen': 15,
    'sixteen': 16, 'seventeen': 17, 'eighteen': 18, 'nineteen': 19,
}
_SPOKEN_TENS: dict[str, int] = {
    'twenty': 20, 'thirty': 30, 'forty': 40, 'fifty': 50,
    'sixty': 60, 'seventy': 70, 'eighty': 80, 'ninety': 90,
}
_UNIT_WORDS = frozenset({'kelvin', 'kelvins', 'hour', 'hours', 'minute', 'minutes', 'second', 'seconds', 'degree', 'degrees'})
_NEMOTRON_PROPER_CASE: dict[str, str] = {
    'tv': 'TV',
    'spotify': 'Spotify',
    'netflix': 'Netflix',
    'roomba': 'Roomba',
    'kelvin': 'Kelvin',
}
_COMPACT_KELVIN_RE = re.compile(r'^(\d{4})k$', re.IGNORECASE)


def describe_action_summary(friendly_name: str, domain: str, props: dict[str, Any]) -> str:
    """Produce concise `<action performed>` text matching `Entity.describe_action`."""
    if domain == 'weather':
        return f'Checked {friendly_name}'
    if domain == 'scene' and props.get('activate'):
        return f'{friendly_name} activated'
    if 'power' in props:
        extra = [f'{k} {v}' for k, v in props.items() if k != 'power']
        base = f'{friendly_name} turned {props["power"]}'
        return f'{base} ({", ".join(extra)})' if extra else base
    if domain == 'vacuum' and 'command' in props:
        cmd = props['command']
        rooms = props.get('rooms')
        if cmd == 'clean' and rooms:
            return f'{friendly_name} cleaning {", ".join(rooms)}'
        return f'{friendly_name} {cmd}'
    if domain == 'timer':
        act = props.get('action', 'set')
        return f'Timer {act}'
    if domain == 'automation' and 'enabled' in props:
        return f'{friendly_name} turned {props["enabled"]}'
    if props:
        detail = ', '.join(f'{k}={v}' for k, v in sorted(props.items()))
        return f'{friendly_name} updated ({detail})'
    return f'{friendly_name} updated'


def _parse_spoken_span(words: Sequence[str], start: int) -> tuple[int, int] | None:
    """Parse the longest valid English cardinal number starting at `start`, returning `(value, end_idx)`."""
    n = len(words)
    if start >= n:
        return None
    total = 0
    current = 0
    has_digit = False
    idx = start

    while idx < n:
        tok = words[idx].lower()
        if tok in _SPOKEN_UNITS:
            val = _SPOKEN_UNITS[tok]
            if has_digit and (current % 10 != 0 or (val >= 10 and current % 100 != 0)):
                break
            current += val
            has_digit = True
            idx += 1
        elif tok in _SPOKEN_TENS:
            if current % 100 >= 20 or (has_digit and current % 100 != 0):
                break
            current += _SPOKEN_TENS[tok]
            has_digit = True
            idx += 1
        elif tok == 'hundred':
            if not has_digit or current == 0 or current >= 100:
                break
            current *= 100
            idx += 1
        elif tok == 'thousand':
            if not has_digit or current == 0 or total != 0:
                break
            total += current * 1000
            current = 0
            has_digit = False
            idx += 1
        else:
            break

    return (total + current, idx) if idx > start else None


def _match_meridiem(words: Sequence[str], start: int) -> tuple[list[str], int] | None:
    """Match AM/PM token spans (`am`, `pm`, `a m`, `p m`) into canonical `['a', 'm']` / `['p', 'm']`."""
    n = len(words)
    if start >= n:
        return None
    low = words[start].lower()
    if low in ('am', 'pm'):
        return [low[0], 'm'], start + 1
    if low in ('a', 'p') and start + 1 < n and words[start + 1].lower() == 'm':
        return [low, 'm'], start + 2
    return None


def _match_clock_span(words: Sequence[str], start: int) -> tuple[list[str], int] | None:
    """Match clock expressions (`six oh nine PM`, `6 09 PM`, `3 PM`) into Nemotron+ITN tokens."""
    n = len(words)
    if start >= n:
        return None
    first = words[start].lower()
    if first.isdigit():
        hour = int(first)
    elif first in _SPOKEN_UNITS:
        hour = _SPOKEN_UNITS[first]
    else:
        return None
    if not 1 <= hour <= 12:
        return None

    if start + 2 < n and words[start + 1].lower() in ('oh', 'o', 'zero'):
        m_tok = words[start + 2].lower()
        minute = int(m_tok) if m_tok.isdigit() else _SPOKEN_UNITS.get(m_tok)
        if minute is not None and 1 <= minute <= 9:
            mer = _match_meridiem(words, start + 3)
            if mer is not None:
                return [str(hour), f'{minute:02d}', *mer[0]], mer[1]

    if start + 1 < n:
        nxt = words[start + 1]
        if nxt.isdigit() and 0 <= int(nxt) <= 59:
            mer = _match_meridiem(words, start + 2)
            if mer is not None:
                return [str(hour), f'{int(nxt):02d}', *mer[0]], mer[1]
        spoken_min = _parse_spoken_span(words, start + 1)
        if spoken_min is not None and 0 <= spoken_min[0] <= 59:
            mer = _match_meridiem(words, spoken_min[1])
            if mer is not None:
                return [str(hour), f'{spoken_min[0]:02d}', *mer[0]], mer[1]

    mer_start = start + 2 if (start + 1 < n and words[start + 1].lower() == "o'clock") else start + 1
    mer = _match_meridiem(words, mer_start)
    if mer is not None:
        return [str(hour), *mer[0]], mer[1]
    return None


def nemotron_itn_command(cmd: dict[str, Any]) -> dict[str, Any] | None:
    """Return a span-aligned Nemotron + ITN style variant of `cmd`, or None if tokens are unchanged."""
    old_words = list(cmd.get('words') or ())
    old_labels = list(cmd.get('word_labels') or ())
    if not old_words or len(old_words) != len(old_labels):
        return None
    old_mod = set(cmd.get('modifiable_indices') or ())

    new_words: list[str] = []
    new_labels: list[str] = []
    new_mod: set[int] = set()
    n = len(old_words)
    i = 0

    def _emit(start: int, end: int, replacement: list[str]) -> None:
        span_labels = old_labels[start:end]
        trigger = next((lbl for lbl in span_labels if lbl in ('execute_now', 'conversation')), None)
        base_idx = len(new_words)
        new_words.extend(replacement)
        for offset in range(len(replacement)):
            is_last = offset == len(replacement) - 1
            new_labels.append(trigger if (is_last and trigger is not None) else 'wait')
        if any(idx in old_mod for idx in range(start, end)):
            new_mod.add(base_idx + len(replacement) - 1)

    while i < n:
        clock = _match_clock_span(old_words, i)
        if clock is not None:
            _emit(i, clock[1], clock[0])
            i = clock[1]
            continue

        num_span = (int(old_words[i]), i + 1) if old_words[i].isdigit() else _parse_spoken_span(old_words, i)
        if num_span is not None and 0 <= num_span[0] <= 100:
            val, j = num_span
            if j < n and old_words[j].lower() == 'percent':
                _emit(i, j + 1, [f'{val}%'])
                i = j + 1
                continue
            if j + 1 < n and old_words[j].lower() == 'per' and old_words[j + 1].lower() == 'cent':
                _emit(i, j + 2, [f'{val}%'])
                i = j + 2
                continue

        if km := _COMPACT_KELVIN_RE.match(old_words[i]):
            _emit(i, i + 1, [km.group(1), 'Kelvin'])
            i += 1
            continue

        if num_span is not None:
            val, j = num_span
            if j < n and old_words[j].lower() in _UNIT_WORDS:
                unit = 'Kelvin' if old_words[j].lower() == 'kelvin' else old_words[j]
                _emit(i, j + 1, [str(val), unit])
                i = j + 1
                continue

        if old_words[i].lower() in ('to', 'at', 'by') and i + 1 < n:
            if _match_clock_span(old_words, i + 1) is None:
                spoken = _parse_spoken_span(old_words, i + 1)
                if spoken is not None:
                    val, j = spoken
                    next_low = old_words[j].lower() if j < n else ''
                    followed_by_unit = next_low in _UNIT_WORDS or next_low in ('percent', 'per')
                    is_one_of = old_words[i + 1].lower() == 'one' and next_low == 'of'
                    if not followed_by_unit and not is_one_of:
                        _emit(i, j, [old_words[i], str(val)])
                        i = j
                        continue

        tok = _NEMOTRON_PROPER_CASE.get(old_words[i].lower(), old_words[i])
        _emit(i, i + 1, [tok])
        i += 1

    if new_words:
        first = new_words[0]
        if len(first) > 1 and first[0].isupper() and first[1:].islower() and first not in _NEMOTRON_PROPER_CASE.values():
            new_words[0] = first.lower()

    if new_words == old_words:
        return None

    return {
        **cmd,
        'text': ' '.join(new_words),
        'words': new_words,
        'word_labels': new_labels,
        'modifiable_indices': sorted(new_mod),
    }


__all__ = [
    'CompletedClause',
    'describe_action_summary',
    'format_streaming_state',
    'nemotron_itn_command',
    'strip_wake_prefix',
    'tokenize_words',
]
