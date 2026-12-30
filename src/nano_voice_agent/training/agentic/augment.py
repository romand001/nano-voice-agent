"""Linguistic augmentation, house aliases, and prior-turn history synthesis for agentic voice data."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import random
import re

from nano_voice_agent.speech.streaming import CompletedClause

# ---------------------------------------------------------------------------
# Natural house area & entity alias dictionaries
# ---------------------------------------------------------------------------

AREA_ALIASES: dict[str, tuple[str, ...]] = {
    'living_room': ('living room', 'front room', 'lounge', 'main room'),
    'bedroom': ('bedroom', 'primary bedroom', 'main bedroom'),
    'kitchen': ('kitchen', 'kitchen area'),
    'office': ('office', 'study', 'home office', 'den'),
    'hallway': ('hallway', 'hall', 'corridor'),
    'dining_room': ('dining room', 'dining area'),
    'bathroom': ('bathroom', 'bath', 'main bathroom'),
    'patio': ('patio', 'back patio', 'porch', 'deck'),
}

# Generic demo-house entity aliases reflecting how residents naturally address devices.
ENTITY_ID_ALIASES: dict[str, tuple[str, ...]] = {
    'light.kitchen_spotlights': ('kitchen spotlights', 'spotlights', 'kitchen spots'),
    'light.bedroom_nightstands': ('nightstand lamps', 'nightstands', 'bedside lamps'),
    'light.living_room_tv_backlight': ('TV backlight', 'TV light', 'living room TV light'),
    'light.living_room_floor_lamp': ('living room floor lamp', 'floor lamp', 'living room lamp'),
    'light.bathroom_shower_light': ('bathroom shower light', 'shower light', 'bath shower'),
    'light.bedroom_left_nightstand': ('left nightstand lamp', 'left bedside lamp', 'left nightstand'),
    'light.bedroom_right_nightstand': ('right nightstand lamp', 'right bedside lamp', 'right nightstand'),
    'light.office_desk_lamp': ('office desk lamp', 'desk lamp', 'study lamp'),
    'light.patio_string_lights': ('patio string lights', 'string lights', 'patio lights'),
    'humidifier.living_room_humidifier': ('humidifier', 'living room humidifier', 'front room humidifier'),
    'switch.patio_camera': ('Patio Camera', 'patio camera', 'camera', 'security camera', 'outdoor camera'),
    'switch.coffee_maker': ('coffee maker', 'coffee machine', 'kitchen coffee maker'),
    'switch.night_mode': ('Night Mode', 'night mode'),
    'media_player.living_room_tv': ('TV', 'living room TV', 'television'),
    'media_player.living_room_speaker': ('living room speaker', 'front room speaker', 'main speaker'),
    'media_player.kitchen_speaker': ('kitchen speaker',),
    'vacuum.robot_vacuum': ('robot vacuum', 'vacuum', 'vac', 'robo vac'),
    'scene.movie_night': ('Movie Night', 'movie night', 'movie mode'),
    'scene.bright_morning': ('Bright Morning', 'bright morning', 'morning scene'),
    'scene.cozy_evening': ('Cozy Evening', 'cozy evening', 'evening scene'),
    'auto_lights.hallway_lights': ('hallway automatic lights', 'hallway motion lights', 'hallway auto lights'),
    'auto_lights.bathroom_lights': ('bathroom automatic lights', 'bathroom motion lights', 'bathroom auto lights'),
    'auto_lights.patio_string_lights': ('patio automatic lights', 'patio motion lights', 'patio auto lights'),
    'auto_lights.all': ('all automatic lights', 'all motion lights', 'all auto lights'),
}

# Patterns matched case-insensitively against friendly names or entity IDs to yield natural resident aliases.
_ENTITY_PHRASE_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ('kitchen spotlights', ('kitchen spotlights', 'spotlights', 'kitchen spots', 'ceiling spots')),
    ('living room humidifier', ('living room humidifier', 'humidifier', 'front room humidifier')),
    ('nightstands', ('nightstands', 'bedside lamps', 'bedroom nightstands')),
    ('robot vacuum', ('robot vacuum', 'vacuum', 'vac')),
    ('movie night', ('movie night', 'movie mode', 'cinema scene')),
    ('patio camera', ('patio camera', 'camera', 'security camera')),
)

_NUMBER_WORDS: dict[int, str] = {
    1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five',
    6: 'six', 7: 'seven', 8: 'eight', 9: 'nine', 10: 'ten',
    12: 'twelve', 15: 'fifteen', 20: 'twenty', 25: 'twenty five',
    30: 'thirty', 35: 'thirty five', 40: 'forty', 45: 'forty five',
    50: 'fifty', 55: 'fifty five', 60: 'sixty', 65: 'sixty five',
    70: 'seventy', 75: 'seventy five', 80: 'eighty', 90: 'ninety',
    100: 'one hundred',
}

# Light, harmless STT-like typos on common command words (never applied to entity names).
_COMMON_TYPOS: dict[str, tuple[str, ...]] = {
    'please': ('pleae', 'plz'),
    'brighter': ('brigher', 'brightr'),
    'dimmer': ('dimer', 'dimmr'),
    'humidity': ('humidty', 'humdity'),
    'temperature': ('temprature', 'temp'),
    'brightness': ('brightnes', 'brighness'),
    'vacuum': ('vacum', 'vaccum'),
    'minutes': ('mins', 'min', 'mintues'),
    'seconds': ('secs', 'sec'),
    'percent': ('%', 'prcent'),
    'weather': ('wether', 'wheather'),
    'lights': ('lites', 'ligths'),
    'tomorrow': ('tomorow', 'tmrw'),
    'adaptive': ('adpative', 'auto'),
    'automatic': ('auto', 'automtic'),
}

_POLITE_PREFIXES: tuple[str, ...] = (
    'please ',
    'can you ',
    'could you ',
    'hey ',
    'yo ',
    'go ahead and ',
    'would you ',
    'hey please ',
)

_POLITE_SUFFIXES: tuple[str, ...] = (
    ' please',
    ' real quick',
    ' for me',
    ' thanks',
    ' now',
)

_FILLER_PREFIXES: tuple[str, ...] = (
    'uh ',
    'um ',
    'actually ',
    'so ',
    'wait ',
)

# ---------------------------------------------------------------------------
# Lexical synonym pools shared by episode builders
# ---------------------------------------------------------------------------

ON_VERBS: tuple[str, ...] = ('turn on', 'switch on', 'put on', 'flip on', 'power on')
OFF_VERBS: tuple[str, ...] = ('turn off', 'shut off', 'switch off', 'kill', 'power off', 'cut off')
TOGGLE_VERBS: tuple[str, ...] = ('toggle', 'flip', 'switch')
CHECK_PREFIXES: tuple[str, ...] = ('check if', 'tell me if', 'see if', 'let me know if')
COMPOUND_JOINERS: tuple[str, ...] = (' and ', ' and also ', ', then ', ' then ', ', and ', ' also ')

BRIGHTNESS_PHRASES: dict[str, tuple[str, ...]] = {
    'sleep': (
        'to night light', 'to sleep', 'to 5 percent', 'to 5%', 'to 10%', 'to 10 percent',
        'to five percent', 'to ten percent', 'really dim', 'lowest brightness', 'the dimmest',
    ),
    'dim': (
        'dim', 'to dim', 'to 20%', 'to 20 percent', 'to 25 percent', 'to 25%', 'to 30%',
        'down to dim', 'low', 'to a quarter',
    ),
    'medium': (
        'to 50 percent', 'to 50%', 'to 40%', 'to 60%', 'to fifty percent',
        'to medium', 'halfway', 'to half brightness', 'mid brightness',
    ),
    'bright': (
        'bright', 'to 75 percent', 'to 75%', 'to 70%', 'to 80%',
        'up to bright', 'pretty bright', 'three quarters',
    ),
    'brightest': (
        'to full brightness', 'to 100 percent', 'to 100%', 'to 90%',
        'to a hundred percent', 'to one hundred percent', 'max', 'all the way up', 'full bright', 'brightest',
    ),
}

# Whisper/STT past-tense and phonetic perturbations observed directly in real production voice logs.
_PAST_TENSE_SWAPS: tuple[tuple[str, str], ...] = (
    (r'\bturn on\b', 'turned on'),
    (r'\bturn off\b', 'turned off'),
    (r'\bmake\b', 'made'),
    (r'\bopen\b', 'opened'),
    (r'\bdim\b', 'dimmed'),
    (r'\bbrighten\b', 'brightened'),
    (r'\bincrease\b', 'increased'),
)

_ENTITY_PHONETIC_SWAPS: tuple[tuple[str, str], ...] = (
    (r'\bpatio\b', 'paddy oh'),
    (r'\bdining room\b', 'dinin room'),
    (r'\bkitchen spotlights\b', 'kitchens for lights'),
)

_WAKE_BLEED_PREFIXES: tuple[str, ...] = ('Assistant ', 'assistant ', 'Computer ', 'computer ')

# Explicit interrogative or status words that disambiguate a question even without trailing `?`.
_INTERROGATIVE_OR_STATUS_WORD_RE = re.compile(
    r'\b(what|whats|how|is|are|was|were|do|does|did|can|could|will|would|should|'
    r'check|tell|status|any|which|where|when|who)\b',
    re.IGNORECASE,
)

TEMP_PHRASES: dict[str, tuple[str, ...]] = {
    'candlelight': ('candlelight', 'super warm', 'warmest', '2000k', 'orange glow'),
    'warm': ('warm white', 'warm', 'soft white', '2700k'),
    'neutral': ('white', 'pure white', 'neutral white', 'neutral', '4000k', 'normal white'),
    'cool': ('cool white', 'cool', '5000k', 'crisp white'),
    'daylight': ('daylight', 'coolest', '6500k', 'bright white'),
}


def strip_possessive_apostrophe(text: str) -> str:
    """Drop possessive apostrophes as STT frequently emits (`kids's` -> `kidss`)."""
    return re.sub(r"([A-Za-z])'s\b", r'\1s', text)


def format_number(rng: random.Random, value: int) -> str:
    """Format an integer as digits or occasional spoken words."""
    if value in _NUMBER_WORDS and rng.random() < 0.25:
        return _NUMBER_WORDS[value]
    return str(value)


def format_percent(rng: random.Random, value: int) -> str:
    """Format a percentage with digits, `%`, or spoken words."""
    num = format_number(rng, value)
    style = rng.random()
    if style < 0.45:
        return f'{num} percent'
    if style < 0.85:
        return f'{value}%'
    return num


def pick_area_name(rng: random.Random, area_id: str, canonical_name: str) -> str:
    """Return either the canonical area name or a realistic house alias."""
    aliases = AREA_ALIASES.get(area_id)
    if aliases and rng.random() < 0.45:
        return rng.choice(aliases)
    return canonical_name


def pick_entity_name(
    rng: random.Random,
    entity_id: str,
    friendly_name: str,
    *,
    area_id: str | None = None,
    area_name: str | None = None,
    allow_alias: bool = True,
) -> str:
    """Return a natural spoken reference for an entity, preserving disambiguation."""
    name = friendly_name
    low = name.lower()

    # Exact entity-ID or phrase aliases when enabled.
    if allow_alias and entity_id in ENTITY_ID_ALIASES and rng.random() < 0.55:
        name = rng.choice(ENTITY_ID_ALIASES[entity_id])
    elif allow_alias and rng.random() < 0.35:
        if entity_id == 'media_player.tv' or low == 'tv':
            name = rng.choice(('TV', 'living room TV', 'television'))
        elif entity_id.startswith('vacuum.'):
            name = rng.choice((friendly_name, 'roomba', 'vacuum', 'robot vacuum', 'vac'))
        else:
            for needle, opts in _ENTITY_PHRASE_ALIASES:
                if needle in low:
                    name = rng.choice(opts)
                    break

    # Occasionally substitute a room alias inside a room-prefixed entity name (e.g. Office -> Den).
    if allow_alias and area_id and area_name and rng.random() < 0.25:
        aliases = AREA_ALIASES.get(area_id)
        if aliases and area_name.lower() in name.lower():
            alt_area = rng.choice(aliases)
            name = re.sub(re.escape(area_name), alt_area, name, count=1, flags=re.IGNORECASE)

    # STT often drops possessive apostrophes.
    if "'" in name and rng.random() < 0.40:
        name = strip_possessive_apostrophe(name)

    return name


def maybe_article(rng: random.Random, name: str) -> str:
    """Prepend `the ` unless `name` already starts with a determiner or possessive."""
    low = name.lower().strip()
    if low.startswith(('the ', 'my ', 'all ', 'our ')):
        return name
    if rng.random() < 0.65:
        return f'the {name}'
    return name


def _apply_grammar_noise(rng: random.Random, text: str) -> str:
    """Inject realistic imperfect spoken grammar (dropped articles, awkward order, SV mismatch)."""
    out = text

    # 1. Drop articles ("the ", "a ", "an ") to mimic rushed speech.
    if rng.random() < 0.50:
        out = re.sub(r'\b(the|a|an)\s+', '', out, count=rng.randint(1, 2), flags=re.IGNORECASE)

    # 2. Subject-verb mismatch on questions ("is the lights" / "are the lamp").
    if re.search(r'\bare\b', out, flags=re.IGNORECASE) and rng.random() < 0.35:
        out = re.sub(r'\bare\b', 'is', out, count=1, flags=re.IGNORECASE)
    elif re.search(r'\bis\b', out, flags=re.IGNORECASE) and rng.random() < 0.20:
        out = re.sub(r'\bis\b', 'are', out, count=1, flags=re.IGNORECASE)

    # 3. Transposed particle ("turn off lamp" -> "turn the off lamp" or topic-fronting).
    m = re.match(r'^(turn|switch|shut)\s+(on|off)\s+(.+)$', out, flags=re.IGNORECASE)
    if m and rng.random() < 0.35:
        verb, part, target = m.group(1), m.group(2), m.group(3)
        choice = rng.random()
        if choice < 0.45:
            out = f'{target} {part}'
        elif choice < 0.75:
            out = f'{target} {verb} {part}'
        else:
            out = f'{verb} the {part} {target}'

    # 4. Topic-fronting on "make X Y" -> "X make Y".
    m2 = re.match(r'^make\s+(.+?)\s+(brighter|dimmer|warmer|cooler|dim|bright)$', out, flags=re.IGNORECASE)
    if m2 and rng.random() < 0.40:
        out = f'{m2.group(1)} make {m2.group(2)}'

    return re.sub(r'\s+', ' ', out).strip()


def _apply_stt_typos(rng: random.Random, text: str) -> str:
    """Apply at most one harmless STT/typo perturbation on common non-entity words."""
    words = text.split()
    candidates = [i for i, w in enumerate(words) if w.lower().rstrip('?.!,') in _COMMON_TYPOS]
    if not candidates:
        return text
    idx = rng.choice(candidates)
    raw = words[idx]
    punct = raw[-1] if raw[-1] in '?.!,' else ''
    core = raw[:-1] if punct else raw
    rep = rng.choice(_COMMON_TYPOS[core.lower()])
    words[idx] = rep + punct
    return ' '.join(words)


def apply_empirical_stt_confusion(
    rng: random.Random,
    text: str,
    confusions: Mapping[str, Sequence[str]] | None,
) -> str:
    """Apply at most one train-mined empirical STT phrase/word substitution when matched in `text`."""
    if not confusions or not text:
        return text
    low = text.lower()
    matches: list[tuple[str, str]] = []
    for src, reps in confusions.items():
        if not src or not reps:
            continue
        if src.lower() in low and re.search(rf'\b{re.escape(src)}\b', text, flags=re.IGNORECASE):
            for rep in reps:
                if rep and rep.lower() != src.lower():
                    matches.append((src, str(rep)))
    if not matches:
        return text
    src, rep = rng.choice(matches)
    return re.sub(rf'\b{re.escape(src)}\b', rep, text, count=1, flags=re.IGNORECASE)


def augment_utterance(
    rng: random.Random,
    text: str,
    *,
    is_question: bool = False,
    allow_grammar_noise: bool = True,
    allow_wrappers: bool = True,
    extra_stt_confusions: Mapping[str, Sequence[str]] | None = None,
) -> str:
    """Apply realistic voice/STT, grammatical, and colloquial augmentation to one utterance."""
    out = re.sub(r'\s+', ' ', text).strip()
    has_interrogative = bool(_INTERROGATIVE_OR_STATUS_WORD_RE.search(out))

    # Keep ~22% of utterances completely clean (modulo light casing) so canonical English stays strong.
    clean_roll = rng.random()
    if clean_roll < 0.22:
        if rng.random() < 0.35:
            out = out.lower()
        return out

    # Occasional imperfect grammar / spoken reordering (~18%).
    if allow_grammar_noise and rng.random() < 0.18:
        out = _apply_grammar_noise(rng, out)

    # Strip contractions / apostrophes as common in STT ("what's" -> "whats", "it's" -> "its").
    if "'" in out and rng.random() < 0.35:
        out = out.replace("'", '')

    # Polite/colloquial prefixes or suffixes (~24%), avoiding double-prefixing conditionals/questions.
    if allow_wrappers:
        low = out.lower()
        if rng.random() < 0.22 and not low.startswith(
            ('if ', 'when ', 'is ', 'are ', 'what', 'how', 'should', 'will ', 'can ', 'could ', 'please ', 'hey ', 'and ', 'also ')
        ):
            prefix = rng.choice(_POLITE_PREFIXES)
            out = prefix + (out[0].lower() + out[1:] if len(out) > 1 and not out[:2].isupper() else out)
        elif rng.random() < 0.10 and not low.startswith(('and ', 'also ')):
            out = rng.choice(_FILLER_PREFIXES) + out

        if rng.random() < 0.12 and not out.endswith('?'):
            out = out.rstrip('.') + rng.choice(_POLITE_SUFFIXES)

    # Occasional past-tense Whisper verb hallucination (~8%, e.g. "turned on", "opened", "made").
    if rng.random() < 0.08:
        pat, rep = rng.choice(_PAST_TENSE_SWAPS)
        out = re.sub(pat, rep, out, count=1, flags=re.IGNORECASE)

    # Occasional mid-utterance disfluency ("uh"/"um") or leading word stutter ("dim dim") (~6%).
    if rng.random() < 0.06:
        if ' the ' in out and rng.random() < 0.70:
            filler = rng.choice(('uh', 'um'))
            out = out.replace(' the ', f' {filler} the ', 1)
        else:
            words = out.split()
            if len(words) >= 3 and words[0].isalpha():
                out = f'{words[0]} {out}'

    # Occasional wake-word bleed prefix (~3%) or mild entity phonetic corruption (~3%).
    if allow_wrappers and rng.random() < 0.03:
        out = rng.choice(_WAKE_BLEED_PREFIXES) + out
    if rng.random() < 0.03:
        pat, rep = rng.choice(_ENTITY_PHONETIC_SWAPS)
        out = re.sub(pat, rep, out, count=1, flags=re.IGNORECASE)

    # Occasional minor STT typo on a common word (~5%) or train-mined empirical STT confusion (~12%).
    if rng.random() < 0.05:
        out = _apply_stt_typos(rng, out)
    if extra_stt_confusions and rng.random() < 0.12:
        out = apply_empirical_stt_confusion(rng, out, extra_stt_confusions)

    # Casing and punctuation jitter (including trailing periods observed in 10.5% of real logs).
    # Preserve trailing `?` on terse status queries lacking an explicit interrogative/status word.
    if rng.random() < 0.55:
        out = out.lower()
    if out.endswith('?'):
        if has_interrogative and rng.random() < 0.45:
            out = out[:-1]
    elif is_question and not out.endswith('?') and rng.random() < 0.30:
        out = out + '?'
    elif not is_question and not out.endswith(('.', '?', '!')) and rng.random() < 0.12:
        out = out + '.'

    return re.sub(r'\s+', ' ', out).strip()


# ---------------------------------------------------------------------------
# Randomized previous-action (`CompletedClause`) history synthesis
# ---------------------------------------------------------------------------


def choose_history_bucket(rng: random.Random) -> str:
    """Pick a prior-history complexity bucket for non-continuation episodes.

    When combined with ~10% active pronoun/anaphora continuation episodes across the
    full dataset, weights (0.50 / 0.28 / 0.22) yield overall ~45% empty, ~25% simple,
    ~20% medium/complex, and ~10% active continuations.
    """
    r = rng.random()
    if r < 0.50:
        return 'none'
    if r < 0.78:
        return 'simple'
    return 'complex'


def _simple_prior_clause(
    rng: random.Random,
    safe_lights: Sequence[tuple[str, str]],
    safe_areas: Sequence[tuple[str, str]],
    safe_scenes: Sequence[tuple[str, str]],
    allow_timer: bool,
    allow_humidifier: bool,
    humidifier_name: str | None,
    allow_tv: bool,
    tv_name: str | None,
    allow_vacuum: bool,
    vacuum_name: str | None,
) -> CompletedClause | None:
    """Synthesize one simple single-action `CompletedClause` matching runtime formatting."""
    options: list[str] = []
    if safe_lights:
        options.append('light')
    if safe_areas:
        options.append('area')
    if safe_scenes:
        options.append('scene')
    if allow_timer:
        options.append('timer')
    if allow_humidifier and humidifier_name:
        options.append('humidifier')
    if allow_tv and tv_name:
        options.append('tv')
    if allow_vacuum and vacuum_name:
        options.append('vacuum')

    if not options:
        return None

    kind = rng.choice(options)
    if kind == 'light':
        _, lname = rng.choice(safe_lights)
        pwr = rng.choice(('on', 'off'))
        cmd = augment_utterance(rng, f'turn {pwr} the {lname}', allow_wrappers=False)
        return CompletedClause(text=cmd, actions=(f'{lname} turned {pwr}',))
    if kind == 'area':
        _, aname = rng.choice(safe_areas)
        pwr = rng.choice(('on', 'off'))
        cmd = augment_utterance(rng, f'{aname} lights {pwr}', allow_wrappers=False)
        return CompletedClause(text=cmd, actions=(f'{aname} lights turned {pwr}',))
    if kind == 'scene':
        _, sname = rng.choice(safe_scenes)
        suffix = 'activated' if sname.lower().endswith('scene') else 'scene activated'
        cmd = augment_utterance(rng, f'activate {sname}', allow_wrappers=False)
        return CompletedClause(text=cmd, actions=(f'{sname} {suffix}',))
    if kind == 'timer':
        mins = rng.choice((5, 10, 15, 20))
        cmd = augment_utterance(rng, f'set a timer for {mins} minutes', allow_wrappers=False)
        return CompletedClause(text=cmd, actions=(f'Timer set for {mins} minutes, at 3:15 PM.',))
    if kind == 'humidifier' and humidifier_name:
        mode = rng.choice(('auto', 'sleep'))
        cmd = augment_utterance(rng, f'put the {humidifier_name} in {mode} mode', allow_wrappers=False)
        return CompletedClause(text=cmd, actions=(f'{humidifier_name} mode set to {mode}',))
    if kind == 'tv' and tv_name:
        act = rng.choice((('pause the TV', f'{tv_name} paused'), ('mute the TV', f'{tv_name} muted')))
        return CompletedClause(text=augment_utterance(rng, act[0], allow_wrappers=False), actions=(act[1],))
    if kind == 'vacuum' and vacuum_name:
        cmd = augment_utterance(rng, f'send {vacuum_name} back to dock', allow_wrappers=False)
        return CompletedClause(text=cmd, actions=(f'{vacuum_name} returning to dock',))
    return None


def _complex_prior_clause(
    rng: random.Random,
    safe_lights: Sequence[tuple[str, str]],
    safe_areas: Sequence[tuple[str, str]],
    allow_humidifier: bool,
    humidifier_name: str | None,
    allow_vacuum: bool,
    vacuum_name: str | None,
    allow_weather: bool,
    allow_tv: bool,
    tv_name: str | None,
) -> CompletedClause | None:
    """Synthesize one medium/complex `CompletedClause` (delta, spoken status, or multi-action)."""
    options: list[str] = []
    if safe_lights:
        options.append('delta_light')
    if len(safe_lights) >= 2:
        options.append('multi_light')
    if allow_humidifier and humidifier_name:
        options.append('speak_hum')
    if allow_vacuum and vacuum_name:
        options.append('speak_vac')
    if allow_weather:
        options.append('speak_weather')
    if allow_tv and tv_name:
        options.append('tv_vol')
    if safe_areas:
        options.append('area_bright')

    if not options:
        return None

    kind = rng.choice(options)
    if kind == 'delta_light':
        _, lname = rng.choice(safe_lights)
        old_p, new_p, word = rng.choice(((50, 75, 'brighter'), (75, 50, 'dimmer'), (25, 50, 'brighter')))
        cmd = augment_utterance(rng, f'make the {lname} {word}', allow_wrappers=False)
        return CompletedClause(text=cmd, actions=(f'{lname} brightness {old_p}% -> {new_p}%',))
    if kind == 'multi_light':
        (_, n1), (_, n2) = rng.sample(list(safe_lights), 2)
        p1, p2 = rng.choice(('on', 'off')), rng.choice(('on', 'off'))
        cmd = augment_utterance(rng, f'turn {p1} the {n1} and turn {p2} the {n2}', allow_wrappers=False)
        return CompletedClause(text=cmd, actions=(f'{n1} turned {p1}', f'{n2} turned {p2}'))
    if kind == 'speak_hum' and humidifier_name:
        rh = rng.randint(35, 60)
        cmd = augment_utterance(rng, 'whats the humidity in the living room', is_question=True, allow_wrappers=False)
        return CompletedClause(
            text=cmd,
            actions=(f'Spoke: The room humidity at {humidifier_name} is {rh} percent.',),
        )
    if kind == 'speak_vac' and vacuum_name:
        bat = rng.randint(40, 100)
        cmd = augment_utterance(rng, f'whats {vacuum_name} battery', is_question=True, allow_wrappers=False)
        return CompletedClause(
            text=cmd,
            actions=(f'Spoke: {vacuum_name} battery is at {bat} percent.',),
        )
    if kind == 'speak_weather':
        temp = rng.randint(45, 82)
        cond = rng.choice(('sunny', 'cloudy', 'partly cloudy'))
        cmd = augment_utterance(rng, 'whats the weather outside', is_question=True, allow_wrappers=False)
        return CompletedClause(
            text=cmd,
            actions=(f"Spoke: It's currently {temp} degrees and {cond}.",),
        )
    if kind == 'tv_vol' and tv_name:
        old_v, new_v = rng.choice(((30, 45), (50, 35), (20, 40)))
        cmd = augment_utterance(rng, f'set {tv_name} volume to {new_v} percent', allow_wrappers=False)
        return CompletedClause(text=cmd, actions=(f'{tv_name} volume {old_v}% -> {new_v}%',))
    if kind == 'area_bright':
        _, aname = rng.choice(safe_areas)
        cmd = augment_utterance(rng, f'dim the {aname} lights', allow_wrappers=False)
        return CompletedClause(text=cmd, actions=(f'{aname} lights brightness set to 25%',))
    return None


def sample_prior_history(
    rng: random.Random,
    *,
    light_specs: Sequence[tuple[str, str, str | None]],
    area_names: Mapping[str, str],
    scene_specs: Sequence[tuple[str, str]],
    humidifier_specs: Sequence[tuple[str, str, str | None]],
    media_specs: Sequence[tuple[str, str, str | None]],
    vacuum_spec: tuple[str, str] | None,
    exclude_entity_ids: Iterable[str] = (),
    exclude_area_ids: Iterable[str] = (),
    bucket: str | None = None,
) -> tuple[CompletedClause, ...]:
    """Generate non-colliding randomized prior `CompletedClause` history for an episode."""
    chosen_bucket = bucket or choose_history_bucket(rng)
    if chosen_bucket == 'none':
        return ()

    bad_ids = set(exclude_entity_ids)
    bad_areas = set(exclude_area_ids)
    # If all_lights is involved, exclude all individual lights and areas from prior history.
    block_all_lights = 'all_lights' in bad_ids

    safe_lights = [
        (eid, name)
        for eid, name, aid in light_specs
        if not block_all_lights and eid not in bad_ids and (aid not in bad_areas)
    ]
    safe_areas = [
        (aid, aname)
        for aid, aname in area_names.items()
        if not block_all_lights and aid not in bad_ids and aid not in bad_areas
    ]
    safe_scenes = [(sid, sname) for sid, sname in scene_specs if sid not in bad_ids]

    allow_timer = 'harness.timer' not in bad_ids
    allow_weather = not any(eid.startswith('weather.') for eid in bad_ids)

    safe_hums = [
        (eid, name) for eid, name, aid in humidifier_specs
        if eid not in bad_ids and aid not in bad_areas and 'domain.humidifier' not in bad_ids
    ]
    allow_hum = bool(safe_hums)
    hum_name = safe_hums[0][1] if safe_hums else None

    safe_tvs = [
        (eid, name) for eid, name, aid in media_specs
        if eid not in bad_ids and aid not in bad_areas and 'domain.media_player' not in bad_ids
    ]
    allow_tv = bool(safe_tvs)
    tv_name = safe_tvs[0][1] if safe_tvs else None

    allow_vac = (
        vacuum_spec is not None
        and vacuum_spec[0] not in bad_ids
        and 'domain.vacuum' not in bad_ids
    )
    vac_name = vacuum_spec[1] if allow_vac and vacuum_spec is not None else None

    if chosen_bucket == 'simple':
        c1 = _simple_prior_clause(
            rng, safe_lights, safe_areas, safe_scenes,
            allow_timer, allow_hum, hum_name, allow_tv, tv_name, allow_vac, vac_name,
        )
        return (c1,) if c1 is not None else ()

    # Complex bucket: 1 complex clause (~60%) or 2 mixed clauses (~40%).
    clauses: list[CompletedClause] = []
    if rng.random() < 0.40:
        c0 = _simple_prior_clause(
            rng, safe_lights, safe_areas, safe_scenes,
            allow_timer, allow_hum, hum_name, allow_tv, tv_name, allow_vac, vac_name,
        )
        if c0 is not None:
            clauses.append(c0)
    c_main = _complex_prior_clause(
        rng, safe_lights, safe_areas,
        allow_hum, hum_name, allow_vac, vac_name, allow_weather, allow_tv, tv_name,
    )
    if c_main is not None:
        clauses.append(c_main)
    return tuple(clauses)
