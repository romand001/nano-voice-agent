"""Lightweight spoken-number normalization (ITN) for streaming smart-home transcripts.

Nemotron emits spoken words ("fifty percent", "four thousand Kelvin", "six oh nine PM")
rather than digits. Normalizing clear numeric phrases keeps downstream intent models
and regex tokenizers (such as ``\\d+%``) accurate without external
dependencies or measurable latency.
"""

from __future__ import annotations

import re

_UNITS: dict[str, int] = {
    'zero': 0,
    'one': 1,
    'two': 2,
    'three': 3,
    'four': 4,
    'five': 5,
    'six': 6,
    'seven': 7,
    'eight': 8,
    'nine': 9,
    'ten': 10,
    'eleven': 11,
    'twelve': 12,
    'thirteen': 13,
    'fourteen': 14,
    'fifteen': 15,
    'sixteen': 16,
    'seventeen': 17,
    'eighteen': 18,
    'nineteen': 19,
}

_TENS: dict[str, int] = {
    'twenty': 20,
    'thirty': 30,
    'forty': 40,
    'fifty': 50,
    'sixty': 60,
    'seventy': 70,
    'eighty': 80,
    'ninety': 90,
}

_SCALES: dict[str, int] = {'hundred': 100, 'thousand': 1000}

_SCALE_WORD = '|'.join(_SCALES)
_NUM_WORD = '|'.join((*_UNITS, *_TENS, *_SCALES))
# Allow "a hundred" / "a thousand" only at the start of a number phrase so standalone "a" is untouched.
_NUM_LEAD = rf'(?:a[\s-]+(?:{_SCALE_WORD})|{_NUM_WORD})'
_NUM_PHRASE = rf'(?:{_NUM_LEAD}(?:[\s-]+(?:{_NUM_WORD}))*)'

_HOUR_WORD = '|'.join(
    ('one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve')
)
_MERIDIEM = r'(?:a\.?\s*m\.?|p\.?\s*m\.?)'

# Clock time: "six oh nine PM", "seven fifteen am", "three o'clock pm"
_CLOCK_RE = re.compile(
    rf'\b(?P<hour>{_HOUR_WORD})'
    rf'(?:\s+(?:(?P<oh>oh|o|zero)\s+(?P<oh_min>{_HOUR_WORD})|(?P<min>{_NUM_PHRASE})|o\'clock))?'
    rf'\s+(?P<meridiem>{_MERIDIEM})(?=\s|$|[,.;!?])',
    re.IGNORECASE,
)

# Percentages: "twenty percent", "fifty five per cent", "50 percent", "one hundred percent", "a hundred percent"
_PERCENT_RE = re.compile(
    rf'\b(?P<num>\d+|{_NUM_PHRASE})\s+per\s*cent\b',
    re.IGNORECASE,
)

# Quantities followed by smart-home units: "four thousand Kelvin", "five minutes"
_UNIT_RE = re.compile(
    rf'\b(?P<num>{_NUM_PHRASE})\s+(?P<unit>kelvins?|hours?|minutes?|seconds?|degrees?)\b',
    re.IGNORECASE,
)

# Standalone numeric targets after prepositions: "volume to ten", "humidifier to fifty"
_TARGET_RE = re.compile(
    rf'\b(?P<prep>to|at|by)\s+(?P<num>{_NUM_PHRASE})\b(?!\s+of\b)',
    re.IGNORECASE,
)


def parse_spoken_number(phrase: str) -> int | None:
    """Parse an English cardinal number phrase (0..99999), or return None if invalid."""
    tokens = re.split(r'[\s-]+', phrase.strip().lower())
    if not tokens:
        return None

    total = 0
    current = 0
    has_digit = False

    for idx, token in enumerate(tokens):
        if token == 'a':
            # Treat leading "a" as 1 only when directly followed by a scale word ("a hundred", "a thousand").
            if idx != 0 or len(tokens) < 2 or tokens[1] not in _SCALES:
                return None
            current = 1
            has_digit = True
        elif token in _UNITS:
            val = _UNITS[token]
            # Reject invalid adjacent units ("one two", "twenty five six", "twenty ten")
            if has_digit and (current % 10 != 0 or (val >= 10 and current % 100 != 0)):
                return None
            current += val
            has_digit = True
        elif token in _TENS:
            # Reject repeated tens like "twenty thirty"
            if current % 100 >= 20 or (has_digit and current % 100 != 0):
                return None
            current += _TENS[token]
            has_digit = True
        elif token == 'hundred':
            if not has_digit or current == 0 or current >= 100:
                return None
            current *= 100
        elif token == 'thousand':
            if not has_digit or current == 0 or total != 0:
                return None
            total += current * 1000
            current = 0
            has_digit = False
        else:
            return None

    return total + current


def _format_meridiem(raw: str) -> str:
    return 'a.m.' if raw.strip().lower().startswith('a') else 'p.m.'


def _replace_clock(match: re.Match[str]) -> str:
    hour = _UNITS[match.group('hour').lower()]
    meridiem = _format_meridiem(match.group('meridiem'))

    if match.group('oh_min'):
        minute = _UNITS[match.group('oh_min').lower()]
        if 1 <= minute <= 9:
            return f'{hour}:{minute:02d} {meridiem}'
        return match.group(0)

    if match.group('min'):
        minute = parse_spoken_number(match.group('min'))
        if minute is None or not 0 <= minute <= 59:
            return match.group(0)
        return f'{hour}:{minute:02d} {meridiem}'

    return f'{hour} {meridiem}'


def _replace_percent(match: re.Match[str]) -> str:
    raw = match.group('num')
    value = int(raw) if raw.isdigit() else parse_spoken_number(raw)
    if value is None or not 0 <= value <= 100:
        return match.group(0)
    return f'{value}%'


def _replace_unit(match: re.Match[str]) -> str:
    value = parse_spoken_number(match.group('num'))
    if value is None:
        return match.group(0)
    return f'{value} {match.group("unit")}'


def _replace_target(match: re.Match[str]) -> str:
    value = parse_spoken_number(match.group('num'))
    if value is None:
        return match.group(0)
    return f'{match.group("prep")} {value}'


def normalize_spoken_numbers(text: str) -> str:
    """Convert spoken smart-home numbers (times, percentages, units, targets) to digits."""
    if not text:
        return ''
    text = _CLOCK_RE.sub(_replace_clock, text)
    text = _PERCENT_RE.sub(_replace_percent, text)
    text = _UNIT_RE.sub(_replace_unit, text)
    text = _TARGET_RE.sub(_replace_target, text)
    return text
