"""Shared spoken/STT noise augmentation and disjoint hard-negative synthesis for the 3-model pipeline."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any, Sequence

from nano_voice_agent.runtime.trigger.types import MIN_ACCIDENTAL_WORDS
from nano_voice_agent.training.trigger.text_helpers import (
    CompletedClause,
    format_streaming_state,
    nemotron_itn_command,
    strip_wake_prefix,
    tokenize_words,
)

__all__ = [
    'AugmentConfig',
    'AugmentedWordSeq',
    'CompletedClause',
    'MULTI_WORD_STT_CONFUSIONS',
    'SINGLE_WORD_STT_CONFUSIONS',
    'accidental_word_labels',
    'apply_itn_word_sequence',
    'augment_utterance',
    'augment_word_sequence',
    'format_streaming_state',
    'generate_hard_negatives',
    'mine_empirical_stt_confusions',
    'nemotron_itn_command',
    'normalize_spoken_numbers',
    'strip_wake_prefix',
    'tokenize_words',
]

# ── Nemotron ITN parity with `voice-harness/services/stt/itn.py` ──────────────
_ITN_UNITS: dict[str, int] = {
    'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
    'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10, 'eleven': 11,
    'twelve': 12, 'thirteen': 13, 'fourteen': 14, 'fifteen': 15,
    'sixteen': 16, 'seventeen': 17, 'eighteen': 18, 'nineteen': 19,
}
_ITN_TENS: dict[str, int] = {
    'twenty': 20, 'thirty': 30, 'forty': 40, 'fifty': 50,
    'sixty': 60, 'seventy': 70, 'eighty': 80, 'ninety': 90,
}
_ITN_SCALES: dict[str, int] = {'hundred': 100, 'thousand': 1000}
_ITN_NUM_WORD = '|'.join((*_ITN_UNITS, *_ITN_TENS, *_ITN_SCALES))
_ITN_NUM_PHRASE = rf'(?:(?:{_ITN_NUM_WORD})(?:[\s-]+(?:{_ITN_NUM_WORD}))*)'
_ITN_HOUR_WORD = '|'.join(
    ('one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve')
)
_ITN_MERIDIEM = r'(?:a\.?\s*m\.?|p\.?\s*m\.?)'

_ITN_CLOCK_RE = re.compile(
    rf'\b(?P<hour>{_ITN_HOUR_WORD})'
    rf'(?:\s+(?:(?P<oh>oh|o|zero)\s+(?P<oh_min>{_ITN_HOUR_WORD})|(?P<min>{_ITN_NUM_PHRASE})|o\'clock))?'
    rf'\s+(?P<meridiem>{_ITN_MERIDIEM})(?=\s|$|[,.;!?])',
    re.IGNORECASE,
)
_ITN_PERCENT_RE = re.compile(rf'\b(?P<num>\d+|{_ITN_NUM_PHRASE})\s+per\s*cent\b', re.IGNORECASE)
_ITN_UNIT_RE = re.compile(
    rf'\b(?P<num>{_ITN_NUM_PHRASE})\s+(?P<unit>kelvins?|hours?|minutes?|seconds?|degrees?)\b',
    re.IGNORECASE,
)
_ITN_TARGET_RE = re.compile(rf'\b(?P<prep>to|at|by)\s+(?P<num>{_ITN_NUM_PHRASE})\b(?!\s+of\b)', re.IGNORECASE)


def _parse_spoken_number(phrase: str) -> int | None:
    """Parse an English cardinal number phrase (0..99999), matching `voice-harness/services/stt/itn.py`."""
    tokens = re.split(r'[\s-]+', phrase.strip().lower())
    if not tokens:
        return None
    total = 0
    current = 0
    has_digit = False
    for token in tokens:
        if token in _ITN_UNITS:
            val = _ITN_UNITS[token]
            if has_digit and (current % 10 != 0 or (val >= 10 and current % 100 != 0)):
                return None
            current += val
            has_digit = True
        elif token in _ITN_TENS:
            if current % 100 >= 20 or (has_digit and current % 100 != 0):
                return None
            current += _ITN_TENS[token]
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


def _itn_format_meridiem(raw: str) -> str:
    return 'a.m.' if raw.strip().lower().startswith('a') else 'p.m.'


def _itn_replace_clock(match: re.Match[str]) -> str:
    hour = _ITN_UNITS[match.group('hour').lower()]
    meridiem = _itn_format_meridiem(match.group('meridiem'))
    if match.group('oh_min'):
        minute = _ITN_UNITS[match.group('oh_min').lower()]
        return f'{hour}:{minute:02d} {meridiem}' if 1 <= minute <= 9 else match.group(0)
    if match.group('min'):
        minute = _parse_spoken_number(match.group('min'))
        if minute is None or not 0 <= minute <= 59:
            return match.group(0)
        return f'{hour}:{minute:02d} {meridiem}'
    return f'{hour} {meridiem}'


def _itn_replace_percent(match: re.Match[str]) -> str:
    raw = match.group('num')
    value = int(raw) if raw.isdigit() else _parse_spoken_number(raw)
    if value is None or not 0 <= value <= 100:
        return match.group(0)
    return f'{value}%'


def _itn_replace_unit(match: re.Match[str]) -> str:
    value = _parse_spoken_number(match.group('num'))
    return f'{value} {match.group("unit")}' if value is not None else match.group(0)


def _itn_replace_target(match: re.Match[str]) -> str:
    value = _parse_spoken_number(match.group('num'))
    return f'{match.group("prep")} {value}' if value is not None else match.group(0)


def normalize_spoken_numbers(text: str) -> str:
    """Convert spoken smart-home numbers (times, percentages, units, targets) identically to `voice-harness`."""
    if not text:
        return ''
    text = _ITN_CLOCK_RE.sub(_itn_replace_clock, text)
    text = _ITN_PERCENT_RE.sub(_itn_replace_percent, text)
    text = _ITN_UNIT_RE.sub(_itn_replace_unit, text)
    text = _ITN_TARGET_RE.sub(_itn_replace_target, text)
    return text


# Token sets used by `_smart_accidental_onset` to keep plausible command prefixes in `wait`.
_ACC_PREFIX_FILLERS: frozenset[str] = frozenset({'hey', 'hi', 'okay', 'ok', 'uh', 'um', 'please'})
_ACC_PREFIX_MODALS: frozenset[str] = frozenset({'could', 'can', 'would', 'will'})
_ACC_PREFIX_PARTICLE_VERBS: frozenset[str] = frozenset({'turn', 'switch', 'shut', 'power', 'flip', 'put'})
_ACC_PREFIX_PARTICLES: frozenset[str] = frozenset({'on', 'off', 'of', 'up', 'down', 'out', 'back'})
_ACC_PREFIX_CMD_VERBS: frozenset[str] = frozenset({
    'dim', 'brighten', 'set', 'make', 'change', 'adjust', 'raise', 'lower',
    'increase', 'decrease', 'open', 'launch', 'close', 'play', 'stop', 'pause',
    'resume', 'mute', 'unmute', 'start', 'cancel', 'clear', 'check', 'tell',
    'show', 'run', 'clean', 'dock', 'send', 'activate', 'enable', 'disable',
    'toggle', 'match', 'search',
})
_ACC_PREFIX_TARGET_WORDS: frozenset[str] = frozenset({
    'the', 'a', 'an', 'my', 'our', 'all', 'of', 'to', 'for', 'if', 'in', 'on', 'uh', 'um',
    'living', 'dining', 'kitchen', 'bedroom', 'master', 'guest', 'hallway', 'hall', 'way',
    'bathroom', 'bath', 'office', 'den', 'closet', 'shower', 'room',
    'light', 'lights', 'lamp', 'lamps', 'spotlight', 'spotlights', 'nightstand',
    'tv', 'roomba', 'vacuum', 'humidifier', 'speaker', 'timer', 'weather',
    'temperature', 'humidity', 'volume', 'brightness', 'adaptive', 'automatic',
})


def _smart_accidental_onset(words: Sequence[str]) -> int:
    """Compute the earliest word index where `words` diverges from a plausible smart-home command prefix."""
    toks = [_PUNCT_DROP_RE.sub('', w).lower() for w in words]
    n = len(toks)
    i = 0

    # 1. Consume leading polite fillers and modal request frames (`please`, `could you`, `can you`, `would you`).
    while i < n:
        if toks[i] in _ACC_PREFIX_FILLERS:
            i += 1
        elif toks[i] in _ACC_PREFIX_MODALS and i + 1 < n and toks[i + 1] == 'you':
            i += 2
        else:
            break

    # 2. Match a plausible smart-home command or status-query opener.
    matched_opener = False
    if i < n:
        tok = toks[i]
        if tok in _ACC_PREFIX_PARTICLE_VERBS:
            matched_opener = True
            i += 1
            while i < n and toks[i] in ('uh', 'um'):
                i += 1
            if i < n and toks[i] in _ACC_PREFIX_PARTICLES:
                i += 1
        elif tok in _ACC_PREFIX_CMD_VERBS:
            matched_opener = True
            i += 1
            if tok == 'tell' and i < n and toks[i] == 'me':
                i += 1
                if i < n and toks[i] in ('what', 'whats', 'how', 'if'):
                    i += 1
                    if toks[i - 1] == 'what' and i < n and toks[i] in ('is', 'are', 'will'):
                        i += 1
        elif tok == 'whats':
            matched_opener = True
            i += 1
        elif tok == 'what' and i + 1 < n and toks[i + 1] in ('is', 'are', 'will', 'was'):
            matched_opener = True
            i += 2
        elif tok in ('is', 'are') and i + 1 < n and toks[i + 1] in ('the', 'my', 'all', 'it'):
            matched_opener = True
            i += 2

    # 3. After a command/query opener, keep waiting through articles, hesitations, and room/device prefix tokens.
    if matched_opener:
        while i < n and toks[i] in _ACC_PREFIX_TARGET_WORDS:
            i += 1

    return i


def accidental_word_labels(words: Sequence[str], *, onset_index: int | None = None) -> list[str]:
    """Label an accidental/background utterance with `wait` on early/command-like prefixes and `accidental` once clear."""
    n = len(words)
    if n == 0:
        return []
    if n == 1:
        # Single-word utterances are ambiguous mid-stream; keep `wait` unless explicitly overridden.
        return ['wait']
    if n < MIN_ACCIDENTAL_WORDS:
        # 2-word clear false wakes ("never mind", "oh sorry"): wait on word 0, accidental on final word.
        return ['wait'] * (n - 1) + ['accidental']
    raw_onset = int(onset_index) if onset_index is not None else _smart_accidental_onset(words)
    start = min(max(MIN_ACCIDENTAL_WORDS - 1, raw_onset), n - 1)
    return ['wait'] * start + ['accidental'] * (n - start)


def apply_itn_word_sequence(
    words: Sequence[str],
    word_labels: Sequence[str],
    modifiable_indices: Sequence[int] = (),
) -> tuple[list[str], list[str], list[int], bool]:
    """Apply `normalize_spoken_numbers` to a word sequence while preserving exact span alignment."""
    cur_words = list(words)
    cur_labels = list(word_labels)
    cur_mod = {int(i) for i in modifiable_indices if 0 <= int(i) < len(cur_words)}
    joined = ' '.join(cur_words)
    normed = normalize_spoken_numbers(joined)
    if normed == joined:
        return cur_words, cur_labels, sorted(cur_mod), False

    # Map character spans of original words so regex substitutions remap labels cleanly onto final token.
    spans: list[tuple[int, int]] = []
    offset = 0
    for w in cur_words:
        spans.append((offset, offset + len(w)))
        offset += len(w) + 1

    # Re-apply each ITN regex on the original joined text to locate changed spans.
    # For simplicity and guaranteed alignment, run a single diff pass using token matching.
    new_words = [tok for tok in normed.split() if tok]
    if not new_words:
        return cur_words, cur_labels, sorted(cur_mod), False

    # Build aligned labels by greedy word-level diff via SequenceMatcher.
    from difflib import SequenceMatcher
    sm = SequenceMatcher(None, [w.lower() for w in cur_words], [w.lower() for w in new_words], autojunk=False)
    out_labels: list[str] = []
    out_mod: set[int] = set()
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == 'equal':
            for old_i, new_j in zip(range(i1, i2), range(j1, j2)):
                out_labels.append(cur_labels[old_i])
                if old_i in cur_mod:
                    out_mod.add(new_j)
        elif tag == 'insert':
            out_labels.extend(['wait'] * (j2 - j1))
        elif tag == 'replace':
            span_labels = cur_labels[i1:i2]
            non_wait = next((lbl for lbl in reversed(span_labels) if lbl != 'wait'), None)
            span_has_mod = any(idx in cur_mod for idx in range(i1, i2))
            rep_len = j2 - j1
            rep_labels = ['wait'] * rep_len
            if non_wait is not None and rep_len > 0:
                rep_labels[-1] = non_wait
            out_labels.extend(rep_labels)
            if span_has_mod and rep_len > 0:
                out_mod.add(j2 - 1)
        elif tag == 'delete':
            # Propagate any deleted non-wait label onto the immediately preceding emitted token.
            non_wait = next((lbl for lbl in reversed(cur_labels[i1:i2]) if lbl != 'wait'), None)
            if non_wait is not None and out_labels and out_labels[-1] == 'wait':
                out_labels[-1] = non_wait
            if any(idx in cur_mod for idx in range(i1, i2)) and out_labels:
                out_mod.add(len(out_labels) - 1)

    if len(out_labels) != len(new_words):
        return cur_words, cur_labels, sorted(cur_mod), False
    return new_words, out_labels, sorted(out_mod), True

# Multi-word ASR/STT confusion replacements (lowercased input span -> tuple of candidate token tuples).
MULTI_WORD_STT_CONFUSIONS: dict[tuple[str, ...], tuple[tuple[str, ...], ...]] = {
    ('living', 'room'): (('livin', 'room'), ('living', 'loom')),
    ('dining', 'room'): (('dinin', 'room'), ('dying', 'room')),
    ('master', 'bathroom'): (('master', 'bath', 'room'),),
    ('guest', 'bathroom'): (('guessed', 'bathroom'),),
    ('per', 'cent'): (('percent',),),
    ('night', 'stand'): (('nightstand',),),
    ('candle', 'light'): (('candlelight',),),
    ('turn', 'off'): (('turn', 'of'),),
    ('all', 'lights'): (('all', 'light'), ('awl', 'lights')),
}

# Single-word ASR/STT homophones and split-word confusions common in smart-home speech.
SINGLE_WORD_STT_CONFUSIONS: dict[str, tuple[tuple[str, ...], ...]] = {
    'roomba': (('rumba',), ('room', 'ba')),
    'humidifier': (('humidi', 'fire'), ('humid', 'a', 'fire')),
    'pause': (('paws',), ('pours',)),
    'mute': (('newt',), ('moot',)),
    'percent': (('per', 'cent'),),
    'kelvin': (('calvin',), ('kevin',)),
    'spotify': (('spot', 'a', 'fly'), ('spot', 'ify')),
    'netflix': (('net', 'flicks'), ('net', 'flex')),
    'youtube': (('you', 'tube'),),
    'nightstand': (('night', 'stand'),),
    'candlelight': (('candle', 'light'),),
    'dim': (('din',), ('them',)),
    'four': (('for',), ('fore',)),
    'for': (('four',),),
    'two': (('to',), ('too',)),
    'to': (('two',),),
    'bright': (('bride',), ('right',)),
    'lamp': (('lamb',),),
    'timer': (('tymer',), ('time', 'her')),
    'volume': (('valium',),),
    'kitchen': (('kitchin',),),
    'bedroom': (('bed', 'room'),),
    'hallway': (('hall', 'way'),),
    'weather': (('whether',),),
    'scene': (('seen',),),
    'warm': (('worm',),),
    'cool': (('coal',),),
    'ceiling': (('sealing',),),
    'spotlight': (('spot', 'light'),),
    'spotlights': (('spot', 'lights'),),
    'adaptive': (('a', 'daptive'),),
    'vacuum': (('vac', 'ume'),),
    'off': (('of',),),
}

_LEADING_FILLERS: tuple[tuple[str, ...], ...] = (
    ('hey',),
    ('uh',),
    ('um',),
    ('okay',),
    ('can', 'you'),
    ('please',),
    ('um', 'can', 'you'),
    ('okay', 'please'),
)
_MID_HESITATIONS: tuple[str, ...] = ('uh', 'um')
_TRAILING_FILLERS: tuple[tuple[str, ...], ...] = (
    ('please',),
    ('thanks',),
    ('thank', 'you'),
)
_CORRECTION_BRIDGES: tuple[tuple[str, ...], ...] = (
    ('no', 'wait'),
    ('actually',),
    ('wait', 'no'),
    ('sorry', 'i', 'mean'),
    ('uh', 'actually'),
)

# Colloquial spoken contractions applied in plain-text utterance augmentation.
_COLLOQUIAL_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r'\bwant to\b', re.IGNORECASE), 'wanna'),
    (re.compile(r'\bgoing to\b', re.IGNORECASE), 'gonna'),
    (re.compile(r'\bwhat is\b', re.IGNORECASE), "what's"),
    (re.compile(r'\bit is\b', re.IGNORECASE), "it's"),
    (re.compile(r'\bdo not\b', re.IGNORECASE), "don't"),
    (re.compile(r'\bis not\b', re.IGNORECASE), "isn't"),
    (re.compile(r'\bcannot\b', re.IGNORECASE), "can't"),
    (re.compile(r'\bturn off the\b', re.IGNORECASE), 'turn off'),
)

_PUNCT_DROP_RE = re.compile(r"[,.;:!?'\"’]")
_SPACE_RE = re.compile(r'\s+')

# Fallback vocabulary when a catalog is empty or missing a specific domain.
_FALLBACK_VOCAB: dict[str, tuple[str, ...]] = {
    'room': ('living room', 'kitchen', 'bedroom', 'office', 'hallway', 'dining room'),
    'light': ('living room lamp', 'kitchen ceiling light', 'bedroom nightstand lamp', 'desk light'),
    'media': ('living room TV', 'bedroom speaker', 'media player', 'TV'),
    'humidifier': ('bedroom humidifier', 'living room humidifier', 'humidifier'),
    'vacuum': ('Roomba', 'robot vacuum', 'vacuum'),
    'entity': ('living room lamp', 'kitchen lights', 'bedroom humidifier', 'Roomba', 'living room TV'),
    'app': ('Netflix', 'YouTube', 'Spotify'),
}

# Strictly disjoint hard-negative template pools per split: (input_type, template).
_HARD_NEGATIVE_TEMPLATES: dict[str, tuple[tuple[str, str], ...]] = {
    'train': (
        ('accidental', 'i forgot to turn off the {entity} before leaving yesterday'),
        ('accidental', 'someone left the {room} lights on all night again'),
        ('accidental', 'remember when the {vacuum} got stuck under the {room} couch'),
        ('accidental', 'he said turn up the volume in that movie scene'),
        ('accidental', 'she told me to set a timer earlier but i already cooked it'),
        ('accidental', 'we should probably replace the {light} bulb next weekend'),
        ('accidental', 'the {humidifier} was making a weird buzzing noise this morning'),
        ('accidental', 'i was watching {app} on the {media} until midnight'),
        ('accidental', 'did you hear them say dim the lights on that show'),
        ('accidental', 'my sister bought a new {entity} for her apartment'),
        ('accidental', 'do not worry about the {room} right now we can clean later'),
        ('accidental', 'last week the {room} felt way too warm after dinner'),
        ('accidental', 'the weather app said it might rain all weekend'),
        ('accidental', 'i paused my audiobook to walk through the {room}'),
        ('accidental', 'they kept shouting mute the {media} during the commercial'),
        ('conversation', 'why do smart bulbs in a {light} flicker when you dim them'),
        ('conversation', 'how many watts does a typical {entity} use per hour'),
        ('conversation', 'what is the ideal humidity level for a {room} in winter'),
        ('conversation', 'how does a {vacuum} map out the {room} automatically'),
        ('conversation', 'what color temperature in kelvin is best for reading in the {room}'),
        ('conversation', 'when was {app} originally founded'),
    ),
    'val': (
        ('accidental', 'yesterday afternoon the {entity} tripped the breaker in the {room}'),
        ('accidental', 'honestly the {light} looks nicer when it is warm instead of cool'),
        ('accidental', 'on the podcast they joked about yelling pause at the {media}'),
        ('accidental', 'after lunch i might wipe down the {room} counter myself'),
        ('accidental', 'the landlord finally fixed the switch near the {room} door'),
        ('accidental', 'our neighbor runs their {vacuum} right at seven every saturday'),
        ('accidental', 'that ad kept saying turn on the brightness to max'),
        ('conversation', 'does running a {humidifier} overnight help with a dry throat'),
        ('conversation', 'can smart home setups control a {light} if the internet goes down'),
        ('conversation', 'which bedroom humidity percentage is healthiest for sleeping'),
    ),
    'test': (
        ('accidental', 'earlier today i tripped over the power cord by the {entity}'),
        ('accidental', 'they were debating whether to mute the {media} during halftime'),
        ('accidental', 'before guests arrive next month we ought to paint the {room}'),
        ('accidental', 'funny thing is the {light} still flickers whenever a storm rolls in'),
        ('accidental', 'my coworker complained their {vacuum} skipped the whole {room}'),
        ('accidental', 'in the novel the character whispered turn off the lamp and ran'),
        ('accidental', 'the baking guide mentioned setting a fifteen minute timer on the oven'),
        ('conversation', 'how long do led bulbs inside a {light} usually last'),
        ('conversation', 'what causes condensation on windows while a {humidifier} runs'),
        ('conversation', 'is streaming {app} in dark mode actually easier on your eyes'),
    ),
}


@dataclass(frozen=True)
class AugmentConfig:
    """Probabilities controlling spoken/STT noise and self-correction augmentation."""

    itn_prob: float = 0.35
    stt_error_prob: float = 0.20
    filler_prob: float = 0.20
    trailing_filler_prob: float = 0.15
    lowercase_prob: float = 0.50
    drop_punct_prob: float = 0.60
    self_correction_prob: float = 0.10


@dataclass(frozen=True)
class AugmentedWordSeq:
    """Span-aligned result of word-sequence augmentation for streaming trigger training."""

    words: list[str]
    word_labels: list[str]
    modifiable_indices: list[int]
    text: str
    applied: tuple[str, ...]


def _replace_word_span(
    words: list[str],
    labels: list[str],
    mod_set: set[int],
    start: int,
    end: int,
    replacement: Sequence[str],
) -> tuple[list[str], list[str], set[int]]:
    """Replace `words[start:end]` with `replacement`, placing any non-wait label/mod marker on the final token."""
    rep = list(replacement)
    span_labels = labels[start:end]
    non_wait = next((lbl for lbl in reversed(span_labels) if lbl != 'wait'), None)
    span_has_mod = any(idx in mod_set for idx in range(start, end))

    # Build replacement label sequence with only the final token inheriting a trigger label.
    rep_labels = ['wait'] * len(rep)
    if non_wait is not None and rep_labels:
        rep_labels[-1] = non_wait

    delta = len(rep) - (end - start)
    new_words = words[:start] + rep + words[end:]
    new_labels = labels[:start] + rep_labels + labels[end:]

    # Shift modifiable indices after the replaced span and attach span marker to final token.
    new_mod: set[int] = set()
    for idx in mod_set:
        if idx < start:
            new_mod.add(idx)
        elif idx >= end:
            new_mod.add(idx + delta)
    if span_has_mod and rep:
        new_mod.add(start + len(rep) - 1)
    return new_words, new_labels, new_mod


def _find_stt_candidates(
    words: Sequence[str],
    labels: Sequence[str] | None = None,
    mod_set: set[int] | None = None,
    *,
    extra_single_confusions: dict[str, tuple[tuple[str, ...], ...]] | None = None,
    extra_multi_confusions: dict[tuple[str, ...], tuple[tuple[str, ...], ...]] | None = None,
) -> list[tuple[int, int, tuple[str, ...]]]:
    """Find valid `(start, end, replacement)` ASR confusion candidates without crossing trigger spans."""
    n = len(words)
    lows = [w.lower() for w in words]
    candidates: list[tuple[int, int, tuple[str, ...]]] = []

    # Merge static and optional train-mined multi-word confusion maps.
    multi_maps: list[dict[tuple[str, ...], tuple[tuple[str, ...], ...]]] = [MULTI_WORD_STT_CONFUSIONS]
    if extra_multi_confusions:
        multi_maps.append(extra_multi_confusions)

    # Check multi-word confusion spans first (skip spans with internal trigger or modifiable boundaries).
    for mmap in multi_maps:
        for span_key, reps in mmap.items():
            k = len(span_key)
            for i in range(n - k + 1):
                if tuple(lows[i:i + k]) != span_key:
                    continue
                if labels is not None and any(labels[j] != 'wait' for j in range(i, i + k - 1)):
                    continue
                if mod_set is not None and any(j in mod_set for j in range(i, i + k - 1)):
                    continue
                for rep in reps:
                    candidates.append((i, i + k, rep))

    # Check single-word homophones, train-mined empirical confusions, and dropped-apostrophe tokens.
    for i, tok in enumerate(lows):
        if tok in SINGLE_WORD_STT_CONFUSIONS:
            for rep in SINGLE_WORD_STT_CONFUSIONS[tok]:
                candidates.append((i, i + 1, rep))
        if extra_single_confusions and tok in extra_single_confusions:
            for rep in extra_single_confusions[tok]:
                candidates.append((i, i + 1, rep))
        if "'" in words[i]:
            stripped = words[i].replace("'", '')
            if stripped:
                candidates.append((i, i + 1, (stripped,)))
    return candidates


# Generic function/command words excluded from empirical STT confusion targets so labels never flip.
_STT_MINE_STOPWORDS: frozenset[str] = frozenset({
    'the', 'a', 'an', 'to', 'of', 'in', 'on', 'off', 'at', 'by', 'for', 'and', 'or', 'is', 'are',
    'was', 'were', 'be', 'it', 'my', 'me', 'you', 'your', 'all', 'not', 'no', 'yes', 'this', 'that',
    'set', 'turn', 'make', 'put', 'get', 'open', 'close', 'play', 'stop', 'pause', 'room', 'rooms',
    'light', 'lights', 'lamp', 'lamps', 'home', 'house', 'forecast', 'current', 'hourly', 'daily',
    'up', 'down', 'out', 'with', 'from', 'into', 'now', 'today', 'tomorrow', 'tonight',
})
_STT_TOKEN_RE = re.compile(r"[a-z0-9']+")


def mine_empirical_stt_confusions(
    records: Sequence[dict[str, Any]],
    *,
    split_map: dict[str, Any] | None = None,
    catalog_entity_names: dict[str, str] | None = None,
    raw_turns_by_id: dict[str, dict[str, Any]] | None = None,
    max_single: int = 64,
    max_multi: int = 32,
) -> tuple[dict[str, tuple[tuple[str, ...], ...]], dict[tuple[str, ...], tuple[tuple[str, ...], ...]]]:
    """Mine real ASR/STT substitution pairs strictly from `train`-split turns without val/test leakage."""
    from collections import Counter
    from difflib import SequenceMatcher

    turn_splits: dict[str, str] = {}
    cluster_splits: dict[str, str] = {}
    if isinstance(split_map, dict):
        if isinstance(split_map.get('turn_splits'), dict) or isinstance(split_map.get('cluster_splits'), dict):
            turn_splits = {str(k): str(v).strip().lower() for k, v in (split_map.get('turn_splits') or {}).items()}
            cluster_splits = {str(k): str(v).strip().lower() for k, v in (split_map.get('cluster_splits') or {}).items()}
        else:
            turn_splits = {str(k): str(v).strip().lower() for k, v in split_map.items()}

    ent_names = {str(k): str(v).strip() for k, v in (catalog_entity_names or {}).items() if str(v).strip()}

    # Collect canonical domain/room words so we never map one real room/device into another distinct room/device.
    canonical_ent_words: set[str] = set()
    for fn in ent_names.values():
        for tok in _STT_TOKEN_RE.findall(fn.lower()):
            if len(tok) >= 3:
                canonical_ent_words.add(tok)

    single_counts: Counter[tuple[str, str]] = Counter()
    multi_counts: Counter[tuple[tuple[str, ...], tuple[str, ...]]] = Counter()

    def _is_train_record(rec: dict[str, Any]) -> bool:
        tid = str(rec.get('turn_id') or rec.get('id') or '').strip()
        if tid and tid in turn_splits:
            return turn_splits[tid] == 'train'
        ck = str(rec.get('cluster_key') or '').strip()
        if ck and ck in cluster_splits:
            return cluster_splits[ck] == 'train'
        sp = str(rec.get('split') or '').strip().lower()
        return sp in ('', 'train')

    def _safe_word_pair(src: str, dst: str, *, min_ratio: float = 0.68) -> bool:
        if not src or not dst or src == dst:
            return False
        if len(src) < 4 or len(dst) < 3 or src.isdigit() or dst.isdigit():
            return False
        if src in _STT_MINE_STOPWORDS or dst in _STT_MINE_STOPWORDS:
            return False
        # Never confuse one distinct house room/entity word into another canonical room/entity word.
        if dst in canonical_ent_words and src.rstrip('s') != dst.rstrip('s'):
            return False
        # Avoid bare mid-word prefix truncations (e.g. `kitchen` -> `kitch`) from streaming partials.
        if src.startswith(dst) and len(src) - len(dst) >= 2 and dst != 'bath':
            return False
        return SequenceMatcher(None, src, dst).ratio() >= min_ratio

    for rec in records:
        if not isinstance(rec, dict) or not _is_train_record(rec):
            continue
        tid = str(rec.get('turn_id') or rec.get('id') or '').strip()
        cmd = str(rec.get('command') or '').strip()
        if not cmd:
            continue
        cmd_toks = _STT_TOKEN_RE.findall(cmd.lower())
        if not cmd_toks:
            continue
        cmd_set = set(cmd_toks)
        cmd_lower = ' '.join(cmd_toks)

        # 1. Entity-grounded mining: match missing target friendly-name tokens/bigrams to close spoken tokens.
        for st in (rec.get('oracle_steps') or ()):
            if not isinstance(st, dict):
                continue
            eid = str(st.get('entity_id') or '').strip()
            fn = ent_names.get(eid, '')
            if not fn:
                continue
            fn_toks = _STT_TOKEN_RE.findall(fn.lower())
            for fw in fn_toks:
                if fw in cmd_set or fw in _STT_MINE_STOPWORDS or len(fw) < 4:
                    continue
                for cw in cmd_toks:
                    if _safe_word_pair(fw, cw, min_ratio=0.72):
                        single_counts[(fw, cw)] += 1
            if len(fn_toks) >= 2:
                for k in range(len(fn_toks) - 1):
                    bg_tup = (fn_toks[k], fn_toks[k + 1])
                    bg_str = f'{bg_tup[0]} {bg_tup[1]}'
                    if bg_str in cmd_lower or all(w in _STT_MINE_STOPWORDS for w in bg_tup):
                        continue
                    for j in range(max(0, len(cmd_toks) - 1)):
                        obs_tup = (cmd_toks[j], cmd_toks[j + 1])
                        if obs_tup == bg_tup:
                            continue
                        if obs_tup[0] in _STT_MINE_STOPWORDS or obs_tup[1] in _STT_MINE_STOPWORDS:
                            continue
                        obs_str = f'{obs_tup[0]} {obs_tup[1]}'
                        if SequenceMatcher(None, bg_str, obs_str).ratio() >= 0.78:
                            # Require at least one token to share phonetic similarity rather than swapping rooms.
                            if any(
                                a != b and not (b in canonical_ent_words and a.rstrip('s') != b.rstrip('s'))
                                for a, b in zip(bg_tup, obs_tup)
                            ):
                                multi_counts[(bg_tup, obs_tup)] += 1

        # 2. Raw-transcript and non-final streaming partial comparison (strictly train turns only).
        raw_rec = (raw_turns_by_id or {}).get(tid) if tid else None
        if isinstance(raw_rec, dict):
            raw_tr = strip_wake_prefix(str(raw_rec.get('transcript') or raw_rec.get('final_transcript') or '')).strip()
            raw_toks = _STT_TOKEN_RE.findall(raw_tr.lower())
            if raw_toks and raw_toks != cmd_toks and abs(len(raw_toks) - len(cmd_toks)) <= 2:
                sm = SequenceMatcher(None, cmd_toks, raw_toks, autojunk=False)
                for tag, i1, i2, j1, j2 in sm.get_opcodes():
                    if tag == 'replace' and (i2 - i1) == 1 and (j2 - j1) == 1:
                        src_w, dst_w = cmd_toks[i1], raw_toks[j1]
                        if _safe_word_pair(src_w, dst_w, min_ratio=0.68):
                            single_counts[(src_w, dst_w)] += 1

            # Inspect completed non-final tokens of streaming partials to catch transient ASR homophones.
            for ev in (raw_rec.get('events_summary') or ()):
                if not isinstance(ev, dict):
                    continue
                part = str(ev.get('partial') or '').strip().lower()
                if not part:
                    continue
                ptoks = _STT_TOKEN_RE.findall(part)
                if len(ptoks) < 3:
                    continue
                # Exclude the trailing token of a live partial since it is frequently mid-word truncated.
                stable_ptoks = ptoks[:-1]
                prefix_cmd = cmd_toks[:len(stable_ptoks)]
                if len(prefix_cmd) != len(stable_ptoks):
                    continue
                for src_w, dst_w in zip(prefix_cmd, stable_ptoks):
                    if _safe_word_pair(src_w, dst_w, min_ratio=0.72):
                        single_counts[(src_w, dst_w)] += 1

    # Convert sorted top mined pairs into immutable confusion lookup dicts without duplicating static entries.
    extra_single: dict[str, list[tuple[str, ...]]] = {}
    for (src, dst), _cnt in single_counts.most_common(max_single * 2):
        static_reps = SINGLE_WORD_STT_CONFUSIONS.get(src, ())
        rep_t = (dst,)
        if rep_t in static_reps:
            continue
        bucket = extra_single.setdefault(src, [])
        if rep_t not in bucket and len(bucket) < 3:
            bucket.append(rep_t)
        if len(extra_single) >= max_single:
            break

    extra_multi: dict[tuple[str, ...], list[tuple[str, ...]]] = {}
    for (src_t, dst_t), _cnt in multi_counts.most_common(max_multi * 2):
        static_reps = MULTI_WORD_STT_CONFUSIONS.get(src_t, ())
        if dst_t in static_reps:
            continue
        bucket = extra_multi.setdefault(src_t, [])
        if dst_t not in bucket and len(bucket) < 3:
            bucket.append(dst_t)
        if len(extra_multi) >= max_multi:
            break

    return (
        {k: tuple(v) for k, v in sorted(extra_single.items())},
        {k: tuple(v) for k, v in sorted(extra_multi.items())},
    )


def augment_word_sequence(
    words: Sequence[str],
    word_labels: Sequence[str],
    modifiable_indices: Sequence[int] = (),
    *,
    rng: random.Random,
    config: AugmentConfig | None = None,
    correction_prefix: Sequence[str] | None = None,
    extra_single_confusions: dict[str, tuple[tuple[str, ...], ...]] | None = None,
    extra_multi_confusions: dict[tuple[str, ...], tuple[tuple[str, ...], ...]] | None = None,
) -> AugmentedWordSeq:
    """Apply realistic spoken/STT noise to a word sequence while strictly preserving span alignment."""
    if len(words) != len(word_labels):
        raise ValueError(f'words length ({len(words)}) != word_labels length ({len(word_labels)})')
    if not words:
        return AugmentedWordSeq(words=[], word_labels=[], modifiable_indices=[], text='', applied=())

    cfg = config or AugmentConfig()
    cur_words = list(words)
    cur_labels = list(word_labels)
    cur_mod = {int(i) for i in modifiable_indices if 0 <= int(i) < len(cur_words)}
    is_accidental = 'accidental' in cur_labels
    applied: list[str] = []

    # 1. Optional Nemotron ITN normalization (exact parity with voice-harness/services/stt/itn.py + nemotron_itn_command).
    if rng.random() < cfg.itn_prob:
        itn_w, itn_l, itn_m, itn_changed = apply_itn_word_sequence(cur_words, cur_labels, sorted(cur_mod))
        if itn_changed:
            cur_words, cur_labels, cur_mod = itn_w, itn_l, set(itn_m)
            applied.append('itn')
        elif 'execute_prev' not in cur_labels and not is_accidental:
            nem = nemotron_itn_command({
                'words': cur_words,
                'word_labels': cur_labels,
                'modifiable_indices': sorted(cur_mod),
            })
            if nem is not None:
                cur_words = list(nem['words'])
                cur_labels = list(nem['word_labels'])
                cur_mod = set(nem['modifiable_indices'])
                applied.append('itn')

    # 2. Optional abandoned self-correction prefix (skip for accidental speech).
    if not is_accidental and correction_prefix and rng.random() < cfg.self_correction_prob:
        bridge = rng.choice(_CORRECTION_BRIDGES)
        prefix = [str(w) for w in correction_prefix if str(w).strip()] + list(bridge)
        if prefix:
            shift = len(prefix)
            cur_words = prefix + cur_words
            cur_labels = ['wait'] * shift + cur_labels
            cur_mod = {i + shift for i in cur_mod}
            applied.append('self_correction')

    # 3. Optional leading conversational filler (skip for accidental speech so assistant cues don't corrupt labels).
    if not is_accidental and rng.random() < cfg.filler_prob:
        filler = list(rng.choice(_LEADING_FILLERS))
        if cur_words[0].lower() != filler[0]:
            shift = len(filler)
            cur_words = filler + cur_words
            cur_labels = ['wait'] * shift + cur_labels
            cur_mod = {i + shift for i in cur_mod}
            applied.append('leading_filler')

    # 4. Optional mid-utterance hesitation (`uh`/`um`) inserted before a non-trigger word.
    if len(cur_words) >= 3 and rng.random() < (cfg.filler_prob * 0.5):
        valid_positions = [
            pos for pos in range(1, len(cur_words))
            if cur_labels[pos] == 'wait' and cur_labels[pos - 1] == 'wait' and (pos - 1) not in cur_mod
        ]
        if valid_positions:
            pos = rng.choice(valid_positions)
            hes = rng.choice(_MID_HESITATIONS)
            cur_words.insert(pos, hes)
            cur_labels.insert(pos, 'wait')
            cur_mod = {i + 1 if i >= pos else i for i in cur_mod}
            applied.append('mid_hesitation')

    # 5. Optional span-aligned STT homophone/confusion substitution.
    if rng.random() < cfg.stt_error_prob:
        candidates = _find_stt_candidates(
            cur_words,
            cur_labels,
            cur_mod,
            extra_single_confusions=extra_single_confusions,
            extra_multi_confusions=extra_multi_confusions,
        )
        if candidates:
            start, end, rep = rng.choice(candidates)
            cur_words, cur_labels, cur_mod = _replace_word_span(cur_words, cur_labels, cur_mod, start, end, rep)
            applied.append('stt_error')

    # 6. Optional trailing polite filler for complete actionable utterances, keeping the terminal gate on the final word.
    prev_gate = cur_labels[-1]
    if (
        not is_accidental
        and prev_gate in ('execute_now', 'conversation')
        and rng.random() < cfg.trailing_filler_prob
        and cur_words[-1].lower() not in ('please', 'thanks')
    ):
        orig_end = len(cur_words) - 1
        trailing = list(rng.choice(_TRAILING_FILLERS))
        cur_labels[orig_end] = 'wait'
        if prev_gate == 'execute_now':
            cur_mod.add(orig_end)
        cur_words.extend(trailing)
        cur_labels.extend(['wait'] * (len(trailing) - 1) + [prev_gate])
        applied.append('trailing_filler')

    # 7. Optional lowercase and apostrophe/punctuation noise.
    if rng.random() < cfg.lowercase_prob:
        lowered = [w.lower() for w in cur_words]
        if lowered != cur_words:
            cur_words = lowered
            applied.append('lowercase')

    if rng.random() < cfg.drop_punct_prob:
        cleaned = [(_PUNCT_DROP_RE.sub('', w) or w) for w in cur_words]
        if cleaned != cur_words:
            cur_words = cleaned
            applied.append('drop_punct')

    # Re-canonicalize accidental labels after length-changing transforms (ITN/hesitation/STT split)
    # so len>=2 accidental trajectories always end in `accidental` and never fire mid-stream before MIN_ACCIDENTAL_WORDS.
    if is_accidental:
        cur_labels = accidental_word_labels(cur_words)

    final_mod = sorted(i for i in cur_mod if 0 <= i < len(cur_words))
    return AugmentedWordSeq(
        words=cur_words,
        word_labels=cur_labels,
        modifiable_indices=final_mod,
        text=' '.join(cur_words),
        applied=tuple(applied),
    )


def augment_utterance(
    text: str,
    *,
    rng: random.Random,
    config: AugmentConfig | None = None,
    abandoned_prefix: str | None = None,
    extra_single_confusions: dict[str, tuple[tuple[str, ...], ...]] | None = None,
    extra_multi_confusions: dict[tuple[str, ...], tuple[tuple[str, ...], ...]] | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Apply realistic spoken/STT noise to a plain utterance for Models 2 & 3."""
    base = (text or '').strip()
    if not base:
        return '', ()

    cfg = config or AugmentConfig()
    cur = base
    applied: list[str] = []
    trailing_q = cur.endswith('?')

    # 1. Optional colloquial contractions.
    if rng.random() < cfg.filler_prob:
        for pat, repl in _COLLOQUIAL_SUBS:
            updated = pat.sub(repl, cur, count=1)
            if updated != cur:
                cur = updated
                applied.append('contraction')
                break

    # 2. Optional Nemotron ITN normalization (voice-harness parity first, fallback to nemotron_itn_command).
    if rng.random() < cfg.itn_prob:
        normed = normalize_spoken_numbers(cur)
        if normed != cur:
            cur = normed
            applied.append('itn')
        else:
            toks = tokenize_words(cur)
            if toks:
                nem = nemotron_itn_command({
                    'words': toks,
                    'word_labels': ['wait'] * len(toks),
                    'modifiable_indices': [],
                })
                if nem is not None:
                    cur = ' '.join(nem['words']) + ('?' if trailing_q else '')
                    applied.append('itn')

    # 3. Optional mid-utterance self-correction prefix.
    if abandoned_prefix and abandoned_prefix.strip() and rng.random() < cfg.self_correction_prob:
        bridge = ' '.join(rng.choice(_CORRECTION_BRIDGES))
        cur = f'{abandoned_prefix.strip()} {bridge} {cur}'
        applied.append('self_correction')

    # 4. Optional leading conversational filler.
    if rng.random() < cfg.filler_prob:
        filler = ' '.join(rng.choice(_LEADING_FILLERS))
        if not cur.lower().startswith(filler + ' '):
            cur = f'{filler} {cur}'
            applied.append('leading_filler')

    # 5. Optional mid-utterance hesitation (`uh`/`um`).
    parts = cur.split()
    if len(parts) >= 3 and rng.random() < (cfg.filler_prob * 0.5):
        pos = rng.randint(1, len(parts) - 1)
        parts.insert(pos, rng.choice(_MID_HESITATIONS))
        cur = ' '.join(parts)
        applied.append('mid_hesitation')

    # 6. Optional STT homophone/confusion substitution.
    if rng.random() < cfg.stt_error_prob:
        toks = cur.split()
        raw_words = [t.strip(".,!?;:\"'") for t in toks]
        candidates = _find_stt_candidates(
            raw_words,
            extra_single_confusions=extra_single_confusions,
            extra_multi_confusions=extra_multi_confusions,
        )
        if candidates:
            start, end, rep = rng.choice(candidates)
            suffix_punct = '?' if (end == len(toks) and toks[-1].endswith('?')) else ''
            rep_list = list(rep)
            if suffix_punct and rep_list:
                rep_list[-1] = rep_list[-1] + suffix_punct
            toks = toks[:start] + rep_list + toks[end:]
            cur = ' '.join(toks)
            applied.append('stt_error')

    # 7. Optional trailing polite filler.
    if rng.random() < cfg.trailing_filler_prob:
        low_no_q = cur.rstrip('?').strip().lower()
        if not low_no_q.endswith(('please', 'thanks', 'thank you')):
            trailing = ' '.join(rng.choice(_TRAILING_FILLERS))
            if cur.endswith('?'):
                cur = f'{cur[:-1].rstrip()} {trailing}?'
            else:
                cur = f'{cur} {trailing}'
            applied.append('trailing_filler')

    # 8. Optional punctuation drop and lowercase noise.
    if rng.random() < cfg.drop_punct_prob:
        stripped = _SPACE_RE.sub(' ', _PUNCT_DROP_RE.sub('', cur)).strip()
        if stripped and stripped != cur:
            cur = stripped
            applied.append('drop_punct')

    if rng.random() < cfg.lowercase_prob:
        lowered = cur.lower()
        if lowered != cur:
            cur = lowered
            applied.append('lowercase')

    return _SPACE_RE.sub(' ', cur).strip(), tuple(applied)


def _extract_catalog_vocab(catalog: Any) -> tuple[str, dict[str, list[str]]]:
    """Duck-type a `CatalogSpec` object or dict into `(catalog_id, slot_vocab)` with safe fallbacks."""
    if catalog is None:
        return 'default_catalog', {k: list(v) for k, v in _FALLBACK_VOCAB.items()}

    if isinstance(catalog, dict):
        catalog_id = str(catalog.get('catalog_id') or 'default_catalog')
        raw_areas = catalog.get('areas') or {}
        raw_entities = catalog.get('entities') or ()
    else:
        catalog_id = str(getattr(catalog, 'catalog_id', None) or 'default_catalog')
        raw_areas = getattr(catalog, 'areas', None) or {}
        raw_entities = getattr(catalog, 'entities', None) or ()

    rooms: list[str] = []
    if isinstance(raw_areas, dict):
        rooms.extend(str(v).strip() for v in raw_areas.values() if str(v).strip())
    elif isinstance(raw_areas, (list, tuple, set)):
        rooms.extend(str(v).strip() for v in raw_areas if str(v).strip())

    by_slot: dict[str, list[str]] = {
        'room': list(dict.fromkeys(rooms)),
        'light': [],
        'media': [],
        'humidifier': [],
        'vacuum': [],
        'entity': [],
        'app': list(_FALLBACK_VOCAB['app']),
    }

    # Collect natural spoken names from catalog entities grouped by domain.
    domain_slot = {
        'light': 'light',
        'media_player': 'media',
        'humidifier': 'humidifier',
        'vacuum': 'vacuum',
    }
    for ent in raw_entities:
        if isinstance(ent, dict):
            domain = str(ent.get('domain') or '')
            area_name = str(ent.get('area_name') or '').strip()
            spoken = ent.get('spoken_forms') or ()
            label = str(ent.get('friendly_name') or ent.get('target_label') or '').strip()
        else:
            domain = str(getattr(ent, 'domain', '') or '')
            area_name = str(getattr(ent, 'area_name', '') or '').strip()
            spoken = getattr(ent, 'spoken_forms', ()) or ()
            label = str(getattr(ent, 'friendly_name', '') or getattr(ent, 'target_label', '') or '').strip()

        if area_name and area_name not in by_slot['room']:
            by_slot['room'].append(area_name)

        names = [str(s).strip() for s in spoken if str(s).strip()]
        if label and label not in names:
            names.insert(0, label)
        if not names:
            continue

        by_slot['entity'].extend(names)
        if domain in domain_slot:
            by_slot[domain_slot[domain]].extend(names)

    # Deduplicate and backfill any empty domain slot from fallback vocabulary.
    for slot, fallback in _FALLBACK_VOCAB.items():
        deduped = list(dict.fromkeys(by_slot.get(slot, ())))
        by_slot[slot] = deduped if deduped else list(fallback)
    return catalog_id, by_slot


def generate_hard_negatives(
    catalog: Any,
    *,
    n: int = 200,
    rng: random.Random,
    split: str = 'train',
) -> list[dict[str, Any]]:
    """Generate split-disjoint ambient/TV/conversational hard negatives containing catalog entity names."""
    if split not in _HARD_NEGATIVE_TEMPLATES:
        raise ValueError(f"Unsupported split {split!r}; expected one of {tuple(_HARD_NEGATIVE_TEMPLATES)}")
    if n <= 0:
        return []

    catalog_id, vocab = _extract_catalog_vocab(catalog)
    pool = _HARD_NEGATIVE_TEMPLATES[split]
    records: list[dict[str, Any]] = []
    seen_texts: set[str] = set()
    max_attempts = max(n * 8, 50)

    # Sample diverse template + catalog slot combinations while avoiding duplicate texts within the batch.
    for attempt in range(max_attempts):
        if len(records) >= n:
            break
        t_idx = attempt % len(pool) if attempt < len(pool) else rng.randrange(len(pool))
        input_type, tmpl = pool[t_idx]
        template_id = f'hneg_{split}_{t_idx:02d}'

        filled = tmpl.format(
            room=rng.choice(vocab['room']),
            light=rng.choice(vocab['light']),
            media=rng.choice(vocab['media']),
            humidifier=rng.choice(vocab['humidifier']),
            vacuum=rng.choice(vocab['vacuum']),
            entity=rng.choice(vocab['entity']),
            app=rng.choice(vocab['app']),
        )
        words = tokenize_words(filled)
        if not words:
            continue
        norm = ' '.join(w.lower() for w in words)
        if norm in seen_texts and attempt < max_attempts - (n - len(records)):
            continue
        seen_texts.add(norm)

        word_labels = (
            accidental_word_labels(words)
            if input_type == 'accidental'
            else ['wait'] * (len(words) - 1) + ['conversation']
        )
        records.append({
            'id': f'hneg_{split}_{catalog_id}_{len(records):05d}',
            'text': filled,
            'words': words,
            'input_type': input_type,
            'word_labels': word_labels,
            'modifiable_indices': [],
            'catalog_id': catalog_id,
            'split': split,
            'template_id': template_id,
            'synthetic': True,
            'provider': 'synthetic',
        })
    return records
