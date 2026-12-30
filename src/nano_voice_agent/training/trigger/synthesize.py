"""Leak-free synthetic + verified dataset synthesis for the 3-stage voice command pipeline."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Mapping, Sequence

from nano_voice_agent.training.common.dataset import read_jsonl, write_jsonl
from nano_voice_agent.training.common.prompts import variable_part
from nano_voice_agent.config import CATALOG_PATH, DATA_DIR, SEED, VERIFIED_LABELLED_PATH
from nano_voice_agent.runtime.trigger.types import (
    ACTION_DATA_DIR,
    ENTITY_DATA_DIR,
    GATE_TO_ID,
    GOLDEN_REAL_DATA_DIR,
    NONE_ENTITY_ID,
    PIPELINE_DATA_DIR,
    PIPELINE_SHARED_DIR,
    STATUS_QUERY_QUESTION_NAME,
    TRIGGER_DATA_DIR,
)
from nano_voice_agent.training.trigger.augment import (
    AugmentConfig,
    AugmentedWordSeq,
    CompletedClause,
    accidental_word_labels,
    augment_utterance,
    augment_word_sequence,
    format_streaming_state,
    normalize_spoken_numbers,
    strip_wake_prefix,
    tokenize_words,
)
from nano_voice_agent.training.trigger.catalog import (
    SPLIT_VOCABULARIES,
    CatalogSpec,
    EntitySpec,
    generate_synthetic_homes,
    load_real_catalog,
)
from nano_voice_agent.training.trigger.roundtrip import roundtrip_verify_action_row
from nano_voice_agent.training.trigger.splits import (
    DOMAINS,
    PATTERNS,
    VALID_SPLITS,
    assign_group_splits,
    categorize_episode,
    categorize_record,
    cluster_owner_split,
    enforce_clean_provenance,
    fuzzy_canonical_command,
    normalize_text,
)
from nano_voice_agent.training.trigger.state_sim import (
    BRIGHTNESS_LEVELS,
    BRIGHTNESS_ORDER,
    LIGHT_COLORS,
    MEDIA_APPS,
    MEDIA_PLAYBACK_CHOICES,
    MEDIA_REPEAT_CHOICES,
    MEDIA_SEEKS,
    SimulatedState,
    TEMPERATURE_LEVELS,
    TEMPERATURE_ORDER,
    append_status_query_question,
    compute_relative_target,
    simulate_entity_state,
)
from nano_voice_agent.training.trigger.templates import (
    ACCIDENTAL_TEMPLATES_BY_SPLIT,
    CONVERSATION_TEMPLATES_BY_SPLIT,
    COREF_FOLLOWUPS_BY_SPLIT,
    CORRECTION_BRIDGES_BY_SPLIT,
    NOOP_NEGATIVES_BY_SPLIT,
    OOC_DEVICES_BY_SPLIT,
    OOC_ROOMS_BY_SPLIT,
    OOC_TEMPLATES_BY_SPLIT,
    POWER_VERBS_BY_SPLIT,
    RELATIVE_TEMPLATES_BY_SPLIT,
    STATUS_TEMPLATES_BY_SPLIT,
)
from nano_voice_agent.training.trigger.validate import ValidationReport, validate_dataset
from nano_voice_agent.training.trigger.text_helpers import describe_action_summary

RAW_LOGS_DIR = DATA_DIR / 'raw_logs'
COMMANDS_LABELLED_PATH = DATA_DIR / 'datasets' / 'trigger' / 'commands_labelled.jsonl'

_SCOPE_TRAP_PREFIX_RE = re.compile(
    r'\b(?:clean|vacuum|set a timer for \d+)$',
    re.IGNORECASE,
)

_GENERIC_COLLISION_FORMS: frozenset[str] = frozenset({
    'humidifier', 'vacuum', 'robot vacuum', 'vacuum cleaner',
    'all lights', 'all the lights', 'every light', 'house lights',
    'automatic lights', 'all automatic lights', 'all auto lights', 'motion sensors',
    'timer', 'timers', 'alarm timer', 'weather', 'the weather', 'weather forecast',
})


# ── Shared helpers ────────────────────────────────────────────────────────────
def _spoken_name(entity: EntitySpec, rng: random.Random, *, avoid_generic: bool = True) -> str:
    """Pick a natural spoken form for `entity`, preferring split-disjoint names over generic words."""
    forms = [f for f in entity.spoken_forms if f.strip()]
    if avoid_generic and entity.entity_class not in ('AllLightsEntity', 'TimerEntity', 'WeatherEntity'):
        specific = [f for f in forms if f.lower() not in _GENERIC_COLLISION_FORMS]
        if specific:
            forms = specific
    if entity.entity_class == 'LightEntity' and len(forms) > 1:
        rich = [f for f in forms if len(f.split()) >= 2]
        if rich:
            return rng.choice(rich)
    if forms:
        return rng.choice(forms)
    return entity.friendly_name


def _domain_status_key(entity: EntitySpec) -> str:
    """Map an `EntitySpec` to its key in `STATUS_TEMPLATES_BY_SPLIT`."""
    if entity.entity_class == 'AreaLightsEntity':
        return 'area_lights'
    if entity.entity_class == 'AllLightsEntity':
        return 'all_lights'
    return entity.domain


def _typed_expected_values(entity: EntitySpec, raw_props: dict[str, Any]) -> dict[str, Any]:
    """Convert raw choice keys (`'dim'`, `'50'`, `'on'`) into exact `voice-harness` `Entity.parse()` types."""
    out: dict[str, Any] = {}
    for k, v in raw_props.items():
        if k == STATUS_QUERY_QUESTION_NAME:
            continue
        if entity.domain == 'light':
            if k == 'brightness':
                out[k] = BRIGHTNESS_LEVELS[str(v)][0] if str(v) in BRIGHTNESS_LEVELS else int(v)
            elif k == 'temperature':
                out[k] = TEMPERATURE_LEVELS[str(v)][0] if str(v) in TEMPERATURE_LEVELS else int(v)
            elif k == 'adaptive':
                out[k] = True
            else:
                out[k] = str(v)
        elif entity.domain == 'media_player':
            if k == 'volume':
                out[k] = int(v)
            elif k in ('mute', 'shuffle'):
                out[k] = (str(v).lower() in ('on', 'true', '1', 'yes')) if not isinstance(v, bool) else v
            else:
                out[k] = str(v)
        elif entity.domain == 'humidifier':
            out[k] = int(v) if k == 'humidity' else str(v)
        elif entity.domain == 'vacuum':
            out[k] = list(v) if k == 'rooms' else str(v)
        elif entity.domain == 'scene':
            out[k] = True
        elif entity.domain == 'automation':
            out[k] = str(v)
        elif entity.domain == 'timer':
            if k in ('hours', 'minutes', 'seconds', 'clock_hour', 'clock_minute'):
                out[k] = int(v)
            else:
                out[k] = str(v)
        else:
            out[k] = v
    return out


def build_action_answers(
    entity: EntitySpec,
    sim: SimulatedState,
    target_props: dict[str, Any],
    *,
    is_status_query: bool = False,
    is_noop_negative: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build supervised Stage-3 `answers` dict and `expected_values` dict for any entity state."""
    questions = sim.questions
    answers: dict[str, Any] = {STATUS_QUERY_QUESTION_NAME: bool(is_status_query)}

    # Default every optional `include_*` and multi-select noul to False.
    for q_name, q_spec in questions.items():
        if q_spec.get('type') == 'noul':
            answers[q_name] = False

    if is_status_query or is_noop_negative:
        if entity.domain == 'vacuum':
            answers['command'] = 'none'
            return answers, {'command': 'none'}
        return answers, {}

    # Normalize light conflicts cleanly before building answers.
    props = dict(target_props)
    if entity.domain == 'light':
        if props.get('power') == 'off':
            props = {'power': 'off'}
        elif 'temperature' in props and 'color' in props:
            props.pop('color', None)
    if entity.domain == 'media_player' and 'volume' in props and 'volume_step' in props:
        props.pop('volume_step', None)

    # Fill required and optional answers strictly matching `sim.questions`.
    clean_props: dict[str, Any] = {}
    for prop_name, raw_val in props.items():
        if prop_name == STATUS_QUERY_QUESTION_NAME:
            continue
        inc_key = f'include_{prop_name}'

        # 1. Choice properties FIRST (optional or required) so e.g. `volume` is never confused with `volume_step`.
        if prop_name in questions and questions[prop_name].get('type') == 'choice':
            choices = questions[prop_name].get('choices') or {}
            key = ('on' if raw_val else 'off') if isinstance(raw_val, bool) else str(raw_val)
            if key not in choices:
                continue
            if inc_key in questions:
                answers[inc_key] = True
            answers[prop_name] = key
            clean_props[prop_name] = key
            continue

        # 2. Multi-select properties (`vacuum.rooms`: preserve exact `questions` / `areas` key order).
        if inc_key in questions and any(
            qn.startswith(f'{prop_name}_') and questions[qn].get('type') == 'noul'
            for qn in questions
        ):
            selected_set = {str(x) for x in (raw_val if isinstance(raw_val, (list, tuple, set)) else [raw_val])}
            prefix = f'{prop_name}_'
            valid_selected = [
                qn[len(prefix):]
                for qn, qspec in questions.items()
                if qn.startswith(prefix) and qspec.get('type') == 'noul' and qn[len(prefix):] in selected_set
            ]
            if valid_selected:
                answers[inc_key] = True
                for item in valid_selected:
                    answers[f'{prop_name}_{item}'] = True
                clean_props[prop_name] = valid_selected
            continue

        # 3. Trigger properties (`include_adaptive`, `include_activate`).
        if inc_key in questions:
            if bool(raw_val):
                answers[inc_key] = True
                clean_props[prop_name] = True
            continue

    # Fill required Timer fields with valid defaults when partially specified.
    if entity.domain == 'timer':
        action = str(clean_props.get('action') or 'set')
        when = str(clean_props.get('when') or 'duration')
        defaults = {
            'action': action,
            'when': when,
            'hours': str(clean_props.get('hours', '0')),
            'minutes': str(clean_props.get('minutes', '0')),
            'seconds': str(clean_props.get('seconds', '0')),
            'clock_hour': str(clean_props.get('clock_hour', '0')),
            'clock_minute': str(clean_props.get('clock_minute', '0')),
        }
        if action == 'cancel':
            defaults.update({'when': 'duration', 'hours': '0', 'minutes': '0', 'seconds': '0', 'clock_hour': '0', 'clock_minute': '0'})
        elif when == 'duration':
            defaults.update({'clock_hour': '0', 'clock_minute': '0'})
        else:
            defaults.update({'hours': '0', 'minutes': '0', 'seconds': '0'})
        for k, v in defaults.items():
            answers[k] = v
            clean_props[k] = v

    expected = _typed_expected_values(entity, clean_props)
    return answers, expected


def _find_hard_negatives(
    catalog: CatalogSpec,
    target_ids: Sequence[str],
    rng: random.Random,
    *,
    max_negs: int = 5,
) -> list[str]:
    """Identify hard distractor entity IDs (same room, same domain, light vs area_lights vs auto_lights)."""
    target_set = set(target_ids)
    by_id = catalog.by_id()
    targets = [by_id[eid] for eid in target_ids if eid in by_id]
    target_areas = {t.area_id for t in targets if t.area_id}
    target_domains = {t.domain for t in targets}

    scored: list[tuple[int, str]] = []
    for ent in catalog.entities:
        if ent.entity_id in target_set:
            continue
        score = 0
        # Highest priority: individual light <-> area_lights <-> auto_lights in same room/fixture.
        if ent.area_id and ent.area_id in target_areas:
            score += 4
            if ent.domain in target_domains:
                score += 2
        if ent.entity_class == 'AutoLightsEntity' and any(
            t.domain == 'light' and (t.entity_id.removeprefix('light.') in ent.entity_id or t.entity_id == 'all_lights')
            for t in targets
        ):
            score += 6
        if any(
            t.entity_class == 'AutoLightsEntity' and (
                ent.domain == 'light' and (ent.entity_id.removeprefix('light.') in t.entity_id or ent.entity_id == 'all_lights')
            )
            for t in targets
        ):
            score += 6
        if ent.entity_id == 'all_lights' and 'light' in target_domains:
            score += 3
        if ent.domain in target_domains:
            score += 2
        if score > 0:
            scored.append((score, ent.entity_id))

    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    top = [eid for _, eid in scored[:max_negs]]
    if len(top) < max_negs:
        others = [e.entity_id for e in catalog.entities if e.entity_id not in target_set and e.entity_id not in top]
        rng.shuffle(others)
        top.extend(others[:max_negs - len(top)])
    return top[:max_negs]


def _make_trigger_rows_from_words(
    *,
    trajectory_id: str,
    turn: str,
    group_id: str,
    split: str,
    words: Sequence[str],
    word_labels: Sequence[str],
    modifiable_indices: Sequence[int] = (),
    boundary_neg_indices: Sequence[int] = (),
    history: Sequence[CompletedClause] = (),
    category: str,
    template_id: str,
    synthetic: bool,
    provider: str,
    domain: str = '',
    pattern: str = '',
    trigger_category: str | None = None,
) -> list[dict[str, Any]]:
    """Expand a single word-labelled clause into streaming prefix rows for Stage 1."""
    rows: list[dict[str, Any]] = []
    n = len(words)
    mod_set = set(int(i) for i in modifiable_indices)
    bneg_set = set(int(i) for i in boundary_neg_indices)
    has_history = bool(history)
    has_dp = bool(domain and pattern)
    eff_category = f'{domain}:{pattern}' if has_dp else category
    eff_trig_cat = (trigger_category or category) if (has_dp or trigger_category) else None

    for idx in range(n):
        prefix_text = ' '.join(words[:idx + 1])
        state = format_streaming_state(history, prefix_text)
        gate = str(word_labels[idx])
        is_turn_end = idx == n - 1
        is_bneg = (idx in bneg_set) or (
            gate == 'wait' and bool(_SCOPE_TRAP_PREFIX_RE.search(prefix_text))
        )
        row: dict[str, Any] = {
            'trajectory_id': trajectory_id,
            'turn': turn,
            'group_id': group_id,
            'split': split,
            'word_index': idx,
            'n_words': n,
            'is_turn_end': is_turn_end,
            'state': state,
            'gate': gate,
            'gate_id': GATE_TO_ID[gate],
            'is_boundary_neg': bool(is_bneg),
            'is_turn_end_valid': bool(idx in mod_set and gate == 'wait'),
            'has_history': has_history,
            'category': eff_category,
            'template_id': template_id,
            'synthetic': synthetic,
            'provider': provider,
        }
        if has_dp:
            row['domain'] = domain
            row['pattern'] = pattern
        if eff_trig_cat is not None:
            row['trigger_category'] = eff_trig_cat
        rows.append(row)
    return rows


_SPLIT_AUG_SEED_OFFSETS: dict[str, int] = {
    'train': 10_003,
    'val': 20_003,
    'test': 30_003,
}
_CONT_MARKER = 'User continues the command as such:'


def _extract_active_utterance(state: str) -> str:
    """Return the active (latest unacted) clause from a streaming state string."""
    text = str(state or '')
    if _CONT_MARKER in text:
        return text.rsplit(_CONT_MARKER, 1)[-1].strip()
    return text.strip()


def _normalize_split_label(raw: Any) -> str:
    """Normalize split labels, mapping legacy `golden_real` to `test`."""
    sp = str(raw or '').strip().lower()
    if sp == 'golden_real':
        return 'test'
    return sp if sp in VALID_SPLITS else ''


def _resolve_fail_parent_turn_id(rec: Mapping[str, Any]) -> str | None:
    """Resolve the parent real `turn_id` (`YYYY-MM-DD/HHMMSS-xxxx`) for a `fail_*` sibling record."""
    explicit = str(rec.get('parent_turn_id') or '').strip()
    if explicit:
        return explicit
    reason = str(rec.get('reason') or '').strip()
    if reason.startswith('failure_sibling:'):
        cand = reason.split(':', 1)[1].strip()
        if cand:
            return cand
    tid = str(rec.get('turn_id') or '').strip()
    if tid.startswith('fail_'):
        body = re.sub(r'_\d{3,}$', '', tid[len('fail_'):])
        if '_' in body:
            return body.replace('_', '/', 1)
    return None


def _remap_boundary_neg_indices(
    orig_words: Sequence[str],
    aug_words: Sequence[str],
    bneg_indices: Sequence[int],
) -> list[int]:
    """Remap `boundary_neg_indices` from `orig_words` onto `aug_words` using SequenceMatcher."""
    if not bneg_indices or len(aug_words) < 2:
        return []
    bset = {int(i) for i in bneg_indices if 0 <= int(i) < len(orig_words)}
    if not bset:
        return []
    sm = SequenceMatcher(
        None,
        [w.lower() for w in orig_words],
        [w.lower() for w in aug_words],
        autojunk=False,
    )
    mapped: set[int] = set()
    max_bneg = len(aug_words) - 2
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == 'equal':
            for old_i, new_j in zip(range(i1, i2), range(j1, j2)):
                if old_i in bset and 0 <= new_j <= max_bneg:
                    mapped.add(new_j)
        elif tag == 'replace':
            if any(old_i in bset for old_i in range(i1, i2)) and j2 > j1:
                new_j = j2 - 1
                if 0 <= new_j <= max_bneg:
                    mapped.add(new_j)
    return sorted(mapped)


def _augment_trigger_trajectory(
    words: Sequence[str],
    word_labels: Sequence[str],
    modifiable_indices: Sequence[int] = (),
    boundary_neg_indices: Sequence[int] = (),
    *,
    gate: str,
    rng: random.Random,
    config: AugmentConfig,
    correction_prefix: Sequence[str] | None = None,
    extra_single_confusions: dict[str, tuple[tuple[str, ...], ...]] | None = None,
    extra_multi_confusions: dict[tuple[str, ...], tuple[tuple[str, ...], ...]] | None = None,
) -> tuple[AugmentedWordSeq, list[int]] | None:
    """Augment a streaming word trajectory while remapping `boundary_neg_indices` and preserving accidental labels."""
    if not words or len(words) != len(word_labels):
        return None
    if gate == 'accidental' and len(words) < 3:
        return None
    aug_kwargs: dict[str, Any] = {'rng': rng, 'config': config}
    if correction_prefix:
        aug_kwargs['correction_prefix'] = correction_prefix
    if extra_single_confusions:
        aug_kwargs['extra_single_confusions'] = extra_single_confusions
    if extra_multi_confusions:
        aug_kwargs['extra_multi_confusions'] = extra_multi_confusions
    aug = augment_word_sequence(
        words,
        word_labels,
        modifiable_indices,
        **aug_kwargs,
    )
    if not aug.words:
        return None
    if gate == 'accidental':
        if len(aug.words) < 3:
            return None
        aug = AugmentedWordSeq(
            words=aug.words,
            word_labels=accidental_word_labels(aug.words),
            modifiable_indices=aug.modifiable_indices,
            text=aug.text,
            applied=aug.applied,
        )
    remapped_bneg = _remap_boundary_neg_indices(words, aug.words, boundary_neg_indices)
    return aug, remapped_bneg


# Train-only abandoned prefixes used for realistic self-corrections on real/LLM execute_now turns.
_SELF_CORRECTION_PREFIXES: tuple[tuple[str, ...], ...] = (
    ('turn', 'on', 'the', 'kitchen'),
    ('turn', 'off', 'the', 'bedroom'),
    ('dim', 'the', 'hallway'),
    ('set', 'the', 'living', 'room'),
    ('turn', 'on', 'the', 'dining', 'room'),
    ('make', 'the', 'office'),
    ('set', 'a', 'timer', 'for', 'five'),
    ('turn', 'off', 'the', 'bathroom'),
    ('switch', 'on', 'the', 'lamp'),
    ('pause', 'the', 'speaker'),
)

# Train-only quoted / third-person frames wrapping real house commands as non-directed `accidental` speech.
_QUOTED_ACCIDENTAL_FRAMES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (('he', 'told', 'me', 'to'), ('earlier',)),
    (('she', 'asked', 'if', 'i', 'could'), ('later',)),
    (('on', 'the', 'show', 'they', 'said'), ()),
    (('in', 'that', 'video', 'someone', 'yelled'), ()),
    (('i', 'forgot', 'to'), ('before', 'leaving')),
    (('my', 'friend', 'kept', 'saying'), ('all', 'night')),
    (('did', 'you', 'hear', 'them', 'say'), ('on', 'tv')),
    (('remember', 'when', 'we', 'had', 'to'), ('every', 'morning')),
    (('they', 'were', 'joking', 'about', 'trying', 'to'), ()),
    (('i', 'thought', 'you', 'already', 'tried', 'to'), ('yesterday',)),
)

# Train-only general-knowledge contrast questions referencing house device keywords (`conversation`, never live status).
_TRAIN_DEVICE_CONVERSATION_CONTRASTS: tuple[str, ...] = (
    'how does a smart humidifier prevent mold buildup inside the tank',
    'why do led spotlights sometimes buzz when placed on dimmer switches',
    'what color temperature in kelvin is closest to natural afternoon sunlight',
    'how do robot vacuums navigate dark rooms without bumping into walls',
    'does watching television in a pitch dark bedroom actually strain your eyes',
    'why does youtube compress audio streams more than lossless music apps',
    'how does adaptive circadian lighting affect human sleep quality',
    'what indoor humidity percentage range do doctors recommend in winter',
    'why do smart light bulbs sometimes lose wifi after a power outage',
    'how many lumens of brightness are recommended for a home kitchen',
    'what is the difference between soft white and daylight led bulbs',
    'can spotify stream lossless audio over standard bluetooth speakers',
    'how often should you replace the side brush on a roomba vacuum',
    'why do ultrasonic humidifiers leave white mineral dust on furniture',
    'what does kelvin measure when people talk about warm lamp light',
    'how much electricity does an oled tv use compared to an lcd screen',
    'why do motion sensor lights trigger more easily in cold hallways',
    'how does netflix adjust video bitrate automatically when wifi slows down',
    'what makes warm candlelight tones feel more relaxing in a living room',
    'how do smart speakers separate a wake word from background tv chatter',
    'why do bedside lamps with warm bulbs help people wind down before bed',
    'what kind of water is safest to pour into a bedroom humidifier',
    'how do ceiling spotlights differ from floodlights in beam angle',
    'why does a robot vacuum dock need clear floor space on both sides',
    'can automated lighting schedules really reduce household energy bills',
    'how do smart home scenes group multiple devices into one preset',
    'what causes smart bulbs to flicker at very low brightness percentages',
    'why do people prefer cooler white light in a home office or den',
    'how does a home security camera detect motion in low light at night',
    'what is the typical lifespan of a rechargeable roomba battery pack',
    'why do some podcasts sound louder on youtube than on spotify',
    'how much louder is a ten decibel increase in speaker volume',
    'what is the best way to clean dust off a nightstand lamp shade',
    'why do timers feel longer when you are waiting for water to boil',
    'how do infrared remotes communicate with a living room television',
    'what is the difference between evaporative and ultrasonic humidifiers',
    'why do bathroom exhaust fans and shower lights often share a circuit',
    'how does surround sound processing work on a single smart speaker',
    'what makes rgb smart lights able to mix millions of colors',
    'why do streaming apps like netflix preload the next episode automatically',
)


def _make_self_correction_prefix(words: Sequence[str], rng: random.Random) -> tuple[str, ...]:
    """Pick an abandoned self-correction prefix that differs from the opening words of `words`."""
    head = tuple(w.lower() for w in words[:3])
    choices = [p for p in _SELF_CORRECTION_PREFIXES if tuple(p[: len(head)]) != head]
    return rng.choice(choices or _SELF_CORRECTION_PREFIXES)


def _sample_split_history_clause(sp: str, rng: random.Random) -> CompletedClause:
    """Sample a benign prior-history clause strictly from split-disjoint vocabulary and verbs."""
    vocab = SPLIT_VOCABULARIES.get(sp, SPLIT_VOCABULARIES['train'])
    verbs = POWER_VERBS_BY_SPLIT.get(sp, POWER_VERBS_BY_SPLIT['train'])
    room = rng.choice(vocab['rooms'])
    fixture = rng.choice(vocab['fixtures'])
    name = f'{room[1]} {fixture}'
    verb_key = rng.choice(('on', 'off'))
    clause_text = rng.choice(verbs[verb_key]).format(name=name.lower())
    return CompletedClause(text=clause_text, actions=(f'{name} turned {verb_key}',))


# ── Step A: Golden Real Eval Set Quarantine ───────────────────────────────────
def extract_golden_real(
    real_catalog: CatalogSpec,
    *,
    labelled_path: Path = VERIFIED_LABELLED_PATH,
    commands_labelled_path: Path = COMMANDS_LABELLED_PATH,
    raw_logs_dir: Path = RAW_LOGS_DIR,
    seed: int = SEED,
) -> dict[str, Any]:
    """Quarantine ALL real user turns into a strictly held-out golden eval bundle."""
    rng = random.Random(seed + 101)
    by_id = real_catalog.by_id()
    quarantined_turns: set[str] = set()
    quarantined_texts: set[str] = set()
    real_turns_meta: list[dict[str, Any]] = []

    # 1. Collect all real turns from `labelled_verified.jsonl`.
    if labelled_path.exists():
        raw_rows, _ = enforce_clean_provenance(read_jsonl(labelled_path))
        by_turn: dict[str, list[dict[str, Any]]] = {}
        for row in raw_rows:
            if row.get('synthetic'):
                continue
            turn_id = str(row.get('turn') or '').strip()
            if not turn_id:
                continue
            by_turn.setdefault(turn_id, []).append(row)
            quarantined_turns.add(turn_id)

        for turn_id, trows in sorted(by_turn.items()):
            plan_row = next((r for r in trows if r.get('purpose') == 'plan'), None)
            if plan_row is not None:
                try:
                    raw_cmd = strip_wake_prefix(variable_part(plan_row['state']).strip()).strip()
                except ValueError:
                    raw_cmd = ''
                if raw_cmd:
                    norm = normalize_text(raw_cmd)
                    if len(norm.split()) >= 3:
                        quarantined_texts.add(norm)
                    ck = fuzzy_canonical_command(raw_cmd)
                    if len(ck.split()) >= 2:
                        quarantined_texts.add(ck)
                    real_turns_meta.append({
                        'turn': turn_id,
                        'text': raw_cmd,
                        'norm_text': norm,
                        'source': 'labelled_verified',
                    })

    # 2. Scan raw_logs/*.jsonl so any real turns not yet in labelled_verified are also quarantined.
    if raw_logs_dir.exists():
        for log_file in sorted(raw_logs_dir.glob('*.jsonl')):
            for row in read_jsonl(log_file):
                turn_id = f'{log_file.stem}/{row.get("id", "")}'.strip('/')
                if turn_id:
                    quarantined_turns.add(turn_id)
                for ev in (row.get('events') or []):
                    if ev.get('purpose') == 'plan' and ev.get('state'):
                        try:
                            raw_cmd = strip_wake_prefix(variable_part(ev['state']).strip()).strip()
                        except ValueError:
                            raw_cmd = ''
                        if raw_cmd:
                            norm = normalize_text(raw_cmd)
                            if len(norm.split()) >= 3:
                                quarantined_texts.add(norm)
                            ck = fuzzy_canonical_command(raw_cmd)
                            if len(ck.split()) >= 2:
                                quarantined_texts.add(ck)
                            if not any(m['turn'] == turn_id for m in real_turns_meta):
                                real_turns_meta.append({
                                    'turn': turn_id,
                                    'text': raw_cmd,
                                    'norm_text': norm,
                                    'source': f'raw_logs/{log_file.name}',
                                })
                        break

    # 3. Build golden_real trigger, entity, and action eval rows from real rows in `commands_labelled.jsonl`.
    golden_trigger: list[dict[str, Any]] = []
    golden_entity: list[dict[str, Any]] = []
    golden_action: list[dict[str, Any]] = []

    if commands_labelled_path.exists():
        cmd_rows = read_jsonl(commands_labelled_path)
        for cmd in cmd_rows:
            if cmd.get('synthetic'):
                continue
            turn_id = str(cmd.get('turn') or '').strip()
            text = str(cmd.get('text') or '').strip()
            words = list(cmd.get('words') or tokenize_words(text))
            if not words:
                continue
            quarantined_turns.add(turn_id)
            norm = normalize_text(text)
            if len(norm.split()) >= 3:
                quarantined_texts.add(norm)
            ck = fuzzy_canonical_command(text)
            if len(ck.split()) >= 2:
                quarantined_texts.add(ck)

            input_type = str(cmd.get('input_type') or 'accidental')
            raw_labels = list(cmd.get('word_labels') or ['wait'] * len(words))
            if input_type == 'accidental':
                word_labels = accidental_word_labels(words)
            else:
                word_labels = raw_labels
            if len(word_labels) != len(words):
                continue

            # Trigger rows (split='test' for eval convenience, saved strictly under golden_real/).
            golden_trigger.extend(_make_trigger_rows_from_words(
                trajectory_id=f'golden_{turn_id}',
                turn=turn_id,
                group_id=f'golden_{turn_id}',
                split='test',
                words=words,
                word_labels=word_labels,
                modifiable_indices=cmd.get('modifiable_indices') or (),
                category=input_type,
                template_id=f'golden_real_{turn_id}',
                synthetic=False,
                provider='teacher',
            ))

            # Entity rows against real_home.
            steps = [s for s in (cmd.get('steps') or []) if s.get('target_id') in by_id]
            target_ids = list(dict.fromkeys(str(s['target_id']) for s in steps)) if input_type == 'command' else []
            golden_entity.append({
                'id': f'golden_ent_{turn_id}',
                'turn': turn_id,
                'group_id': f'golden_{turn_id}',
                'split': 'test',
                'catalog_id': real_catalog.catalog_id,
                'state': text,
                'utterance': text,
                'target_entity_ids': target_ids,
                'target_entity_id': target_ids[0] if target_ids else NONE_ENTITY_ID,
                'is_multi_entity': len(target_ids) > 1,
                'is_none': len(target_ids) == 0,
                'has_history': False,
                'hard_negative_ids': _find_hard_negatives(real_catalog, target_ids, rng),
                'domain': ('none' if not target_ids else ('multi' if len(target_ids) > 1 else by_id[target_ids[0]].domain)),
                'category': 'none_ooc' if not target_ids else ('multi_compound' if len(target_ids) > 1 else 'single'),
                'template_id': f'golden_real_{turn_id}',
                'synthetic': False,
                'provider': 'teacher',
            })

            # Action rows for each command step (round-trip verified against real voice-harness Entity).
            for s_idx, step in enumerate(steps):
                ent = by_id[str(step['target_id'])]
                props = dict(step.get('props') or {})
                sim = simulate_entity_state(ent, rng)
                is_sq = (ent.domain == 'weather') or (not props) or (ent.domain == 'vacuum' and props.get('command') == 'none')
                answers, expected = build_action_answers(ent, sim, props, is_status_query=is_sq)
                row = {
                    'id': f'golden_act_{turn_id}_s{s_idx}',
                    'turn': turn_id,
                    'group_id': f'golden_{turn_id}',
                    'split': 'test',
                    'catalog_id': real_catalog.catalog_id,
                    'state': text,
                    'utterance': text,
                    'entity_id': ent.entity_id,
                    'domain': ent.domain,
                    'entity_class': ent.entity_class,
                    'entity_description': sim.description,
                    'entity_data': sim.data,
                    'questions': append_status_query_question(sim.questions),
                    'answers': answers,
                    'expected_values': expected,
                    'is_status_query': is_sq,
                    'state_dependent': False,
                    'is_noop_negative': False,
                    'has_history': False,
                    'category': 'golden_real',
                    'template_id': f'golden_real_{turn_id}',
                    'synthetic': False,
                    'provider': 'teacher',
                }
                if not roundtrip_verify_action_row(row, ent, real_catalog):
                    golden_action.append(row)

    return {
        'turns': real_turns_meta,
        'trigger': golden_trigger,
        'entity': golden_entity,
        'action': golden_action,
        'quarantined_turns': quarantined_turns,
        'quarantined_texts': quarantined_texts,
    }


def _has_quarantined_prefix(words: Sequence[str], quarantined_texts: set[str]) -> bool:
    """Return True if any >=3-word prefix of `words` matches a quarantined golden-real utterance."""
    if not quarantined_texts or len(words) < 3:
        return False
    for end in range(3, len(words) + 1):
        sub = ' '.join(words[:end])
        if normalize_text(sub) in quarantined_texts or fuzzy_canonical_command(sub) in quarantined_texts:
            return True
    return False


def _teacher_scenario_family(words: Sequence[str], input_type: str) -> str:
    """Group Teacher commands sharing the same opening 3-word prefix into one leak-free split family."""
    lows = [normalize_text(w) for w in words]
    lows = [w for w in lows if w]
    stem = '_'.join(lows[:3]) if len(lows) >= 3 else '_'.join(lows)
    return f'mfam_{input_type}_{stem}'


# ── Step B: Harvest & Split Teacher-verified synthetic commands FIRST ─────────
def _load_split_teacher_commands(
    real_catalog: CatalogSpec,
    quarantined_turns: set[str],
    quarantined_texts: set[str],
    *,
    commands_labelled_path: Path = COMMANDS_LABELLED_PATH,
    seed: int = SEED,
) -> dict[str, list[dict[str, Any]]]:
    """Load synthetic Teacher/Synthetic commands, filter golden_real, and split FIRST by fuzzy canonical key."""
    if not commands_labelled_path.exists():
        return {s: [] for s in VALID_SPLITS}

    by_id = real_catalog.by_id()
    raw = read_jsonl(commands_labelled_path)
    clean_cmds: list[dict[str, Any]] = []
    seen_norms: set[str] = set()

    for cmd in raw:
        # Never allow any real user turn into synthetic train/val/test.
        if not cmd.get('synthetic'):
            continue
        turn_id = str(cmd.get('turn') or '').strip()
        text = str(cmd.get('text') or '').strip()
        if not turn_id or not text or turn_id in quarantined_turns:
            continue
        norm = normalize_text(text)
        ck = fuzzy_canonical_command(text)
        if not norm or norm in quarantined_texts or (ck and ck in quarantined_texts) or norm in seen_norms:
            continue
        words = list(cmd.get('words') or tokenize_words(text))
        word_labels = list(cmd.get('word_labels') or [])
        if not words or len(words) != len(word_labels):
            continue
        if _has_quarantined_prefix(words, quarantined_texts):
            continue
        # Keep only steps whose target exists in active real_home catalog.
        steps = [s for s in (cmd.get('steps') or []) if str(s.get('target_id')) in by_id]
        input_type = str(cmd.get('input_type') or 'accidental')
        if input_type == 'command' and not steps:
            continue
        # Scrub legacy mislabeled smart-home/weather queries out of the `conversation` class.
        if input_type == 'conversation' and _LEGACY_SMARTHOME_CONV_RE.search(text):
            continue

        seen_norms.add(norm)
        family_key = ck or _teacher_scenario_family(words, input_type)
        clean_cmds.append({
            'command_id': str(cmd.get('command_id') or f'cmd_{turn_id}'),
            'turn': turn_id,
            'group_id': family_key,
            'text': text,
            'words': words,
            'input_type': input_type,
            'word_labels': accidental_word_labels(words) if input_type == 'accidental' else word_labels,
            'modifiable_indices': [int(i) for i in (cmd.get('modifiable_indices') or ())],
            'steps': steps,
            'synthetic': True,
            'provider': 'teacher',
        })

    return assign_group_splits(
        clean_cmds,
        group_key='group_id',
        stratify_key='input_type',
        val_frac=0.10,
        test_frac=0.10,
        seed=seed,
        preassigned_key=None,
    )


# ── Step C: Stage 1 Trigger Gate Dataset (5 classes) ──────────────────────────
def build_trigger_dataset(
    real_catalog: CatalogSpec,
    synth_catalogs: dict[str, list[CatalogSpec]],
    teacher_by_split: dict[str, list[dict[str, Any]]],
    *,
    quarantined_texts: set[str] | None = None,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Build complete 5-class leak-free streaming trigger dataset across train/val/test."""
    rng = random.Random(seed + 201)
    q_texts = quarantined_texts or set()
    aug_cfg = AugmentConfig(
        itn_prob=0.45,
        stt_error_prob=0.22,
        filler_prob=0.25,
        trailing_filler_prob=0.15,
        lowercase_prob=0.55,
        drop_punct_prob=0.65,
        self_correction_prob=0.0,
    )
    all_rows: list[dict[str, Any]] = []
    per_split_rngs = {
        sp: random.Random(seed + _SPLIT_AUG_SEED_OFFSETS[sp] + 20_000)
        for sp in VALID_SPLITS
    }
    base_fuzzy_by_split: dict[str, set[str]] = {sp: set() for sp in VALID_SPLITS}
    for sp in VALID_SPLITS:
        for cmd in teacher_by_split[sp]:
            ck = fuzzy_canonical_command(str(cmd.get('text') or ''))
            if ck:
                base_fuzzy_by_split[sp].add(ck)

    # 1. Expand pre-split Teacher/Synthetic commands (clean + split-isolated augmented + execute_prev continuations).
    for split in VALID_SPLITS:
        split_rng = per_split_rngs[split]
        for cmd in teacher_by_split[split]:
            turn_id = cmd['turn']
            gid = cmd['group_id']
            tid = f'teacher_{split}_{turn_id}'
            words = cmd['words']
            labels = cmd['word_labels']
            mod = cmd['modifiable_indices']
            inp_type = cmd['input_type']
            cat = inp_type if inp_type != 'command' else ('multi_clause' if labels.count('execute_now') > 1 else 'command')

            # Split multi-clause Teacher commands into Clause 1 + committed-history Clause 2 + execute_prev boundary!
            exec_positions = [i for i, lbl in enumerate(labels) if lbl == 'execute_now']
            if len(exec_positions) >= 2 and cmd['steps']:
                first_end = exec_positions[0]
                c1_words = words[:first_end + 1]
                c1_labels = labels[:first_end + 1]
                c1_mod = [i for i in mod if i <= first_end]
                all_rows.extend(_make_trigger_rows_from_words(
                    trajectory_id=f'm_{split}_{turn_id}_c1',
                    turn=turn_id,
                    group_id=gid,
                    split=split,
                    words=c1_words,
                    word_labels=c1_labels,
                    modifiable_indices=c1_mod,
                    category='multi_clause',
                    template_id=tid,
                    synthetic=True,
                    provider='teacher',
                ))

                # Continuation trajectory with `<action performed>` history for clause 2.
                c2_words = words[first_end + 1:]
                c2_labels = labels[first_end + 1:]
                if c2_words:
                    s0 = cmd['steps'][0]
                    act_sum = str(s0.get('action_summary') or describe_action_summary(
                        str(s0.get('friendly_name', '')), str(s0.get('domain', '')), dict(s0.get('props') or {})
                    ))
                    hist = (CompletedClause(text=' '.join(c1_words), actions=(act_sum,)),)
                    all_rows.extend(_make_trigger_rows_from_words(
                        trajectory_id=f'm_{split}_{turn_id}_c2',
                        turn=turn_id,
                        group_id=gid,
                        split=split,
                        words=c2_words,
                        word_labels=c2_labels,
                        modifiable_indices=[i - (first_end + 1) for i in mod if i > first_end],
                        history=hist,
                        category='multi_clause',
                        template_id=tid,
                        synthetic=True,
                        provider='teacher',
                    ))

                # Also emit an `execute_prev` trajectory: wait through clause 1, fire `execute_prev` on first word of clause 2!
                if c2_words:
                    ep_words = c1_words + [c2_words[0]]
                    ep_labels = ['wait'] * len(c1_words) + ['execute_prev']
                    all_rows.extend(_make_trigger_rows_from_words(
                        trajectory_id=f'm_{split}_{turn_id}_ep',
                        turn=turn_id,
                        group_id=gid,
                        split=split,
                        words=ep_words,
                        word_labels=ep_labels,
                        modifiable_indices=[len(c1_words) - 1],
                        category='multi_clause',
                        template_id=tid,
                        synthetic=True,
                        provider='teacher',
                    ))
            else:
                all_rows.extend(_make_trigger_rows_from_words(
                    trajectory_id=f'm_{split}_{turn_id}_raw',
                    turn=turn_id,
                    group_id=gid,
                    split=split,
                    words=words,
                    word_labels=labels,
                    modifiable_indices=mod,
                    category=cat,
                    template_id=tid,
                    synthetic=True,
                    provider='teacher',
                ))

                # Augmented ITN/ASR copy symmetrically across splits (skip 1-2 word accidental utterances).
                if (inp_type != 'accidental' or len(words) >= 3) and split_rng.random() < 0.65:
                    aug = augment_word_sequence(words, labels, mod, rng=split_rng, config=aug_cfg)
                    post_ck = fuzzy_canonical_command(' '.join(aug.words)) if aug.words else ''
                    collides = bool(post_ck and any(post_ck in base_fuzzy_by_split[other] for other in VALID_SPLITS if other != split))
                    if aug.words and aug.words != words and not collides and not _has_quarantined_prefix(aug.words, q_texts):
                        if post_ck:
                            base_fuzzy_by_split[split].add(post_ck)
                        all_rows.extend(_make_trigger_rows_from_words(
                            trajectory_id=f'm_{split}_{turn_id}_aug',
                            turn=turn_id,
                            group_id=gid,
                            split=split,
                            words=aug.words,
                            word_labels=aug.word_labels,
                            modifiable_indices=aug.modifiable_indices,
                            category=cat,
                            template_id=tid,
                            synthetic=True,
                            provider='teacher',
                        ))

    # 2. Synthesize rich, targeted streaming trajectories across split-disjoint synthetic catalogs.
    per_catalog_scale = {'train': 1.0, 'val': 0.5, 'test': 0.5}
    seq_counter = 0

    for split in VALID_SPLITS:
        scale = per_catalog_scale[split]
        catalogs = synth_catalogs[split]
        power_verbs = POWER_VERBS_BY_SPLIT[split]
        bridges = CORRECTION_BRIDGES_BY_SPLIT[split]
        status_tmpls = STATUS_TEMPLATES_BY_SPLIT[split]
        acc_tmpls = ACCIDENTAL_TEMPLATES_BY_SPLIT[split]
        conv_tmpls = CONVERSATION_TEMPLATES_BY_SPLIT[split]

        for catalog in catalogs:
            cid = catalog.catalog_id
            lights = [e for e in catalog.entities if e.entity_class == 'LightEntity']
            area_lights = [e for e in catalog.entities if e.entity_class == 'AreaLightsEntity']
            medias = [e for e in catalog.entities if e.entity_class == 'MediaPlayerEntity']
            hums = [e for e in catalog.entities if e.entity_class == 'HumidifierEntity']
            vacs = [e for e in catalog.entities if e.entity_class == 'VacuumEntity']
            autos = [e for e in catalog.entities if e.entity_class == 'AutoLightsEntity']
            rooms = list(catalog.areas.values())
            all_spoken = [_spoken_name(e, rng) for e in catalog.entities]

            def _emit_synth(
                words: list[str],
                labels: list[str],
                *,
                mod: Sequence[int] = (),
                bneg: Sequence[int] = (),
                history: Sequence[CompletedClause] = (),
                cat: str,
                tmpl_tag: str,
                allow_aug: bool = True,
            ) -> None:
                nonlocal seq_counter
                if _has_quarantined_prefix(words, q_texts):
                    return
                base_ck = fuzzy_canonical_command(' '.join(words))
                if base_ck and any(base_ck in base_fuzzy_by_split[other] for other in VALID_SPLITS if other != split):
                    return
                if base_ck:
                    base_fuzzy_by_split[split].add(base_ck)
                seq_counter += 1
                gid = f'st_{split}_{cid}_{seq_counter:06d}'
                turn = gid
                tmpl_id = f'trig_{split}_{tmpl_tag}'
                all_rows.extend(_make_trigger_rows_from_words(
                    trajectory_id=gid,
                    turn=turn,
                    group_id=gid,
                    split=split,
                    words=words,
                    word_labels=labels,
                    modifiable_indices=mod,
                    boundary_neg_indices=bneg,
                    history=history,
                    category=cat,
                    template_id=tmpl_id,
                    synthetic=True,
                    provider='synthetic',
                ))
                synth_rng = per_split_rngs[split]
                if allow_aug and synth_rng.random() < 0.45:
                    aug = augment_word_sequence(words, labels, mod, rng=synth_rng, config=aug_cfg)
                    post_ck = fuzzy_canonical_command(' '.join(aug.words)) if aug.words else ''
                    collides = bool(post_ck and any(post_ck in base_fuzzy_by_split[other] for other in VALID_SPLITS if other != split))
                    if aug.words and aug.words != words and not collides and not _has_quarantined_prefix(aug.words, q_texts):
                        if post_ck:
                            base_fuzzy_by_split[split].add(post_ck)
                        remapped_bneg = _remap_boundary_neg_indices(words, aug.words, bneg)
                        all_rows.extend(_make_trigger_rows_from_words(
                            trajectory_id=f'{gid}_aug',
                            turn=turn,
                            group_id=gid,
                            split=split,
                            words=aug.words,
                            word_labels=aug.word_labels,
                            modifiable_indices=aug.modifiable_indices,
                            boundary_neg_indices=remapped_bneg,
                            history=history,
                            category=cat,
                            template_id=tmpl_id,
                            synthetic=True,
                            provider='synthetic',
                        ))

            # 2a. Trailing modifiers (wait through modifiers -> execute_now at end, + execute_prev variant).
            n_trailing = max(6, round(18 * scale))
            trailing_mods = (
                ('to', 'fifty', 'percent', 'warm', 'white'),
                ('to', '25%', 'candlelight'),
                ('to', 'seventy', 'five', 'percent', 'cool', 'white'),
                ('to', 'dim', 'and', 'warm'),
                ('to', '4000', 'kelvin'),
                ('to', 'bright', 'daylight'),
            )
            for i in range(n_trailing):
                ent = rng.choice(lights + area_lights)
                name = _spoken_name(ent, rng)
                base_str = rng.choice(power_verbs['on']).format(name=name)
                base_words = tokenize_words(base_str)
                mod_words = list(rng.choice(trailing_mods))
                full_words = base_words + mod_words
                labels = ['wait'] * (len(full_words) - 1) + ['execute_now']
                # Base endpoint is valid if turn ends early, and acts as boundary neg when modifiers follow.
                _emit_synth(
                    full_words,
                    labels,
                    mod=[len(base_words) - 1],
                    bneg=[len(base_words) - 1],
                    cat='trailing_modifier',
                    tmpl_tag=f'trailing_{i % 6}',
                )

            # 2b. Compound shared-noun multi-device ("turn off the kitchen and hallway lights" -> wait until "lights").
            n_compound = max(6, round(18 * scale))
            if len(area_lights) >= 2:
                for i in range(n_compound):
                    k_rooms = 3 if (len(area_lights) >= 3 and i % 3 == 0) else 2
                    chosen = rng.sample(area_lights, k=k_rooms)
                    r_names = [e.area_name or e.friendly_name for e in chosen]
                    verb_on = rng.choice(('on', 'off'))
                    if split == 'train':
                        prefix = rng.choice((f'turn {verb_on} the', f'switch {verb_on} the'))
                    elif split == 'val':
                        prefix = rng.choice((f'power {verb_on} the', f'shut {verb_on} the'))
                    else:
                        prefix = rng.choice((f'flip {verb_on} the', f'set the'))
                    if k_rooms == 2:
                        body = f'{prefix} {r_names[0]} and {r_names[1]} lights'
                    else:
                        body = f'{prefix} {r_names[0]} {r_names[1]} and {r_names[2]} lights'
                    if i % 3 == 1:
                        body = f'{body} to {rng.choice(("25%", "50%", "warm white"))}'
                    words = tokenize_words(body)
                    # Mark every intermediate room word before `lights` as boundary_neg!
                    lights_idx = next((idx for idx, w in enumerate(words) if w.lower() == 'lights'), len(words) - 1)
                    bneg = [idx for idx in range(max(1, len(tokenize_words(prefix))), lights_idx)]
                    labels = ['wait'] * (len(words) - 1) + ['execute_now']
                    mod = [lights_idx] if lights_idx < len(words) - 1 else []
                    _emit_synth(words, labels, mod=mod, bneg=bneg, cat='compound_multi_entity', tmpl_tag=f'compound_{i % 4}')

            # 2c. Separate-clause multi-device ("Turn off the lamp and the TV" -> fire on lamp, then continue on TV).
            n_multi_clause = max(6, round(16 * scale))
            for i in range(n_multi_clause):
                l_ent = rng.choice(lights)
                other_pool = medias + hums + [e for e in lights if e.entity_id != l_ent.entity_id]
                o_ent = rng.choice(other_pool)
                v1 = rng.choice(('on', 'off'))
                c1_text = rng.choice(power_verbs[v1]).format(name=_spoken_name(l_ent, rng))
                c1_words = tokenize_words(c1_text)
                if i % 2 == 0:
                    c2_text = f'and the {_spoken_name(o_ent, rng)}'
                else:
                    v2 = 'off' if v1 == 'on' else 'on'
                    c2_text = f'and {rng.choice(power_verbs[v2]).format(name=_spoken_name(o_ent, rng))}'
                c2_words = tokenize_words(c2_text)

                # Clause 1 triggers immediately on completion.
                _emit_synth(
                    c1_words,
                    ['wait'] * (len(c1_words) - 1) + ['execute_now'],
                    cat='multi_clause',
                    tmpl_tag=f'mclause_c1_{i % 4}',
                )
                # Continuation clause 2 with `<action performed>` history.
                hist = (CompletedClause(text=c1_text, actions=(f'{l_ent.friendly_name} turned {v1}',)),)
                _emit_synth(
                    c2_words,
                    ['wait'] * (len(c2_words) - 1) + ['execute_now'],
                    history=hist,
                    cat='multi_clause',
                    tmpl_tag=f'mclause_c2_{i % 4}',
                )
                # Explicit `execute_prev` trajectory: complete clause 1 + first word of next clause (`and`/`then`/`also`).
                ep_words = c1_words + [c2_words[0]]
                ep_labels = ['wait'] * len(c1_words) + ['execute_prev']
                _emit_synth(
                    ep_words,
                    ep_labels,
                    mod=[len(c1_words) - 1],
                    cat='multi_clause',
                    tmpl_tag=f'mclause_ep_{i % 4}',
                )

            # 2d. Self-corrections ("turn on the kitchen no wait living room light").
            n_self_corr = max(6, round(16 * scale))
            for i in range(n_self_corr):
                l1, l2 = rng.sample(lights, k=2) if len(lights) >= 2 else (lights[0], lights[0])
                bridge = rng.choice(bridges)
                verb = rng.choice(('on', 'off'))
                abandoned = rng.choice(power_verbs[verb]).format(name=_spoken_name(l1, rng))
                # Half the time abandon mid-target (just room), half full target.
                if i % 2 == 0 and l1.area_name:
                    abandoned = rng.choice(power_verbs[verb]).format(name=l1.area_name.lower())
                ab_words = tokenize_words(abandoned)
                br_words = tokenize_words(bridge)
                corr_words = tokenize_words(_spoken_name(l2, rng))
                full_words = ab_words + br_words + corr_words
                labels = ['wait'] * (len(full_words) - 1) + ['execute_now']
                _emit_synth(
                    full_words,
                    labels,
                    bneg=[len(ab_words) - 1],
                    cat='self_correction',
                    tmpl_tag=f'selfcorr_{i % 4}',
                )

            # 2e. Status queries across all domains -> MUST be `execute_now`, NEVER `conversation`!
            n_status = max(8, round(20 * scale))
            for i in range(n_status):
                ent = rng.choice(catalog.entities)
                skey = _domain_status_key(ent)
                pool = status_tmpls.get(skey) or status_tmpls['light']
                tmpl = rng.choice(pool)
                text = tmpl.format(name=_spoken_name(ent, rng))
                words = tokenize_words(text)
                if not words:
                    continue
                _emit_synth(
                    words,
                    ['wait'] * (len(words) - 1) + ['execute_now'],
                    cat='status_query',
                    tmpl_tag=f'status_{skey}_{i % 4}',
                )

            # 2f. Accidental / TV / podcast / background chatter -> `accidental` (>=3 words or 2-word clear false wake).
            n_acc = max(10, round(26 * scale))
            for i in range(n_acc):
                tmpl = acc_tmpls[i % len(acc_tmpls)]
                filled = tmpl.format(
                    room=rng.choice(rooms) if rooms else 'room',
                    light=_spoken_name(rng.choice(lights), rng) if lights else 'lamp',
                    media=_spoken_name(rng.choice(medias), rng) if medias else 'tv',
                    humidifier=_spoken_name(rng.choice(hums), rng) if hums else 'humidifier',
                    vacuum=_spoken_name(rng.choice(vacs), rng) if vacs else 'vacuum',
                    entity=rng.choice(all_spoken) if all_spoken else 'light',
                    app=rng.choice(tuple(MEDIA_APPS.values())),
                )
                words = tokenize_words(filled)
                if not words:
                    continue
                labels = accidental_word_labels(words)
                _emit_synth(
                    words,
                    labels,
                    cat='accidental',
                    tmpl_tag=f'acc_{i % len(acc_tmpls)}',
                    allow_aug=(len(words) >= 4),
                )

            # 2g. General knowledge / conversational chat -> `conversation`.
            n_conv = max(6, round(14 * scale))
            for i in range(n_conv):
                tmpl = conv_tmpls[i % len(conv_tmpls)]
                filled = tmpl.format(
                    room=rng.choice(rooms) if rooms else 'room',
                    light=_spoken_name(rng.choice(lights), rng) if lights else 'lamp',
                    media=_spoken_name(rng.choice(medias), rng) if medias else 'tv',
                    humidifier=_spoken_name(rng.choice(hums), rng) if hums else 'humidifier',
                    vacuum=_spoken_name(rng.choice(vacs), rng) if vacs else 'vacuum',
                    entity=rng.choice(all_spoken) if all_spoken else 'light',
                    app=rng.choice(tuple(MEDIA_APPS.values())),
                )
                words = tokenize_words(filled)
                if not words:
                    continue
                _emit_synth(
                    words,
                    ['wait'] * (len(words) - 1) + ['conversation'],
                    cat='conversation',
                    tmpl_tag=f'conv_{i % len(conv_tmpls)}',
                )

    return all_rows


# ── Step D: Stage 2 Entity Selector Dataset (multi-entity + hard distractors) ─
def build_entity_dataset(
    real_catalog: CatalogSpec,
    synth_catalogs: dict[str, list[CatalogSpec]],
    teacher_by_split: dict[str, list[dict[str, Any]]],
    *,
    quarantined_texts: set[str] | None = None,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Build Stage 2 multi-entity + hard-distractor dataset across real + unseen synthetic catalogs."""
    rng = random.Random(seed + 301)
    q_texts = quarantined_texts or set()
    aug_cfg = AugmentConfig(
        itn_prob=0.40,
        stt_error_prob=0.18,
        filler_prob=0.20,
        trailing_filler_prob=0.12,
        lowercase_prob=0.50,
        drop_punct_prob=0.60,
        self_correction_prob=0.0,
    )
    rows: list[dict[str, Any]] = []
    real_by_id = real_catalog.by_id()

    # 1. Harvest pre-split Teacher synthetic commands on `real_home`.
    for split in VALID_SPLITS:
        for cmd in teacher_by_split[split]:
            turn_id = cmd['turn']
            gid = cmd['group_id']
            tid = f'teacher_ent_{split}_{turn_id}'
            text = cmd['text']
            input_type = cmd['input_type']
            steps = cmd['steps']

            if input_type != 'command':
                rows.append({
                    'id': f'ent_m_{split}_{turn_id}',
                    'turn': turn_id,
                    'group_id': gid,
                    'split': split,
                    'catalog_id': real_catalog.catalog_id,
                    'state': text,
                    'utterance': text,
                    'target_entity_ids': [],
                    'target_entity_id': NONE_ENTITY_ID,
                    'is_multi_entity': False,
                    'is_none': True,
                    'has_history': False,
                    'hard_negative_ids': _find_hard_negatives(real_catalog, [], rng),
                    'domain': NONE_ENTITY_ID,
                    'category': 'none_ooc',
                    'template_id': tid,
                    'synthetic': True,
                    'provider': 'teacher',
                })
                continue

            target_ids = list(dict.fromkeys(str(s['target_id']) for s in steps if str(s['target_id']) in real_by_id))
            if not target_ids:
                continue
            dom = 'multi' if len(target_ids) > 1 else real_by_id[target_ids[0]].domain
            rows.append({
                'id': f'ent_m_{split}_{turn_id}',
                'turn': turn_id,
                'group_id': gid,
                'split': split,
                'catalog_id': real_catalog.catalog_id,
                'state': text,
                'utterance': text,
                'target_entity_ids': target_ids,
                'target_entity_id': target_ids[0],
                'is_multi_entity': len(target_ids) > 1,
                'is_none': False,
                'has_history': False,
                'hard_negative_ids': _find_hard_negatives(real_catalog, target_ids, rng),
                'domain': dom,
                'category': 'multi_compound' if len(target_ids) > 1 else 'single',
                'template_id': tid,
                'synthetic': True,
                'provider': 'teacher',
            })

    # 2. Generate rich synthetic catalog queries (unseen rooms/devices/catalogs in val & test).
    per_catalog_scale = {'train': 1.0, 'val': 0.85, 'test': 0.85}
    row_seq = 0

    for split in VALID_SPLITS:
        scale = per_catalog_scale[split]
        power_verbs = POWER_VERBS_BY_SPLIT[split]
        status_tmpls = STATUS_TEMPLATES_BY_SPLIT[split]
        rel_tmpls = RELATIVE_TEMPLATES_BY_SPLIT[split]
        coref_tmpls = COREF_FOLLOWUPS_BY_SPLIT[split]
        ooc_devs = OOC_DEVICES_BY_SPLIT[split]
        ooc_rooms = OOC_ROOMS_BY_SPLIT[split]
        ooc_tmpls = OOC_TEMPLATES_BY_SPLIT[split]

        for catalog in synth_catalogs[split]:
            cid = catalog.catalog_id
            by_id = catalog.by_id()
            lights = [e for e in catalog.entities if e.entity_class == 'LightEntity']
            area_lights = [e for e in catalog.entities if e.entity_class == 'AreaLightsEntity']
            all_lights = [e for e in catalog.entities if e.entity_class == 'AllLightsEntity']
            autos = [e for e in catalog.entities if e.entity_class == 'AutoLightsEntity']
            medias = [e for e in catalog.entities if e.entity_class == 'MediaPlayerEntity']
            hums = [e for e in catalog.entities if e.entity_class == 'HumidifierEntity']
            vacs = [e for e in catalog.entities if e.entity_class == 'VacuumEntity']
            scenes = [e for e in catalog.entities if e.entity_class == 'SceneEntity']
            timers = [e for e in catalog.entities if e.entity_class == 'TimerEntity']
            weathers = [e for e in catalog.entities if e.entity_class == 'WeatherEntity']

            def _add_ent_row(
                utterance: str,
                target_ids: list[str],
                *,
                history: Sequence[CompletedClause] = (),
                category: str,
                tmpl_tag: str,
                hard_negs: list[str] | None = None,
                allow_aug: bool = True,
            ) -> None:
                nonlocal row_seq
                row_seq += 1
                utt = utterance.strip()
                if allow_aug and rng.random() < 0.45:
                    utt, _ = augment_utterance(utt, rng=rng, config=aug_cfg)
                if split == 'train' and normalize_text(utt) in q_texts:
                    return
                state = format_streaming_state(history, utt)
                dedup_targets = list(dict.fromkeys(target_ids))
                if not dedup_targets:
                    dom = NONE_ENTITY_ID
                elif len(dedup_targets) == 1:
                    dom = by_id[dedup_targets[0]].domain
                else:
                    doms = {by_id[t].domain for t in dedup_targets}
                    dom = next(iter(doms)) if len(doms) == 1 else 'multi'

                gid = f'se_{split}_{cid}_{row_seq:06d}'
                rows.append({
                    'id': gid,
                    'turn': gid,
                    'group_id': gid,
                    'split': split,
                    'catalog_id': cid,
                    'state': state,
                    'utterance': utt,
                    'target_entity_ids': dedup_targets,
                    'target_entity_id': dedup_targets[0] if dedup_targets else NONE_ENTITY_ID,
                    'is_multi_entity': len(dedup_targets) > 1,
                    'is_none': len(dedup_targets) == 0,
                    'has_history': bool(history),
                    'hard_negative_ids': hard_negs if hard_negs is not None else _find_hard_negatives(catalog, dedup_targets, rng),
                    'domain': dom,
                    'category': category,
                    'template_id': f'ent_{split}_{tmpl_tag}',
                    'synthetic': True,
                    'provider': 'synthetic',
                })

            # 2a. Every entity in the catalog gets single-entity command + status query coverage.
            for ent in catalog.entities:
                n_per_ent = max(3, round(5 * scale))
                skey = _domain_status_key(ent)
                for i in range(n_per_ent):
                    name = _spoken_name(ent, rng)
                    if ent.domain == 'weather' or i == 0:
                        pool = status_tmpls.get(skey) or status_tmpls['light']
                        utt = rng.choice(pool).format(name=name)
                        cat = 'status_query'
                    elif ent.domain == 'light':
                        if i % 3 == 1:
                            utt = rng.choice(power_verbs[rng.choice(('on', 'off'))]).format(name=name)
                        elif i % 3 == 2:
                            intent = rng.choice(('brighter', 'dimmer', 'warmer', 'cooler', 'toggle'))
                            utt = rng.choice(rel_tmpls[intent]).format(name=name)
                        else:
                            utt = f'set the {name} to {rng.choice(("25%", "50%", "warm white", "blue"))}'
                        cat = 'hard_distractor' if ent.entity_class in ('AreaLightsEntity', 'LightEntity') else 'single'
                    elif ent.domain == 'automation':
                        verb = rng.choice(('pause', 'disable', 'turn off')) if i % 2 == 0 else rng.choice(('resume', 'enable', 'turn on'))
                        utt = f'{verb} the {name}'
                        cat = 'hard_distractor'
                    elif ent.domain == 'media_player':
                        utt = rng.choice((
                            rng.choice(power_verbs[rng.choice(('on', 'off'))]).format(name=name),
                            rng.choice(rel_tmpls[rng.choice(('volume_up', 'volume_down'))]).format(name=name),
                            f'open {rng.choice(tuple(MEDIA_APPS.values()))} on the {name}',
                        ))
                        cat = 'hard_distractor'
                    elif ent.domain == 'humidifier':
                        utt = rng.choice((
                            rng.choice(power_verbs[rng.choice(('on', 'off'))]).format(name=name),
                            f'set the {name} to {rng.choice((40, 45, 50, 55, 60))}%',
                            rng.choice(rel_tmpls[rng.choice(('humidity_up', 'humidity_down'))]).format(name=name),
                        ))
                        cat = 'hard_distractor'
                    elif ent.domain == 'vacuum':
                        room_name = rng.choice(list(catalog.areas.values()))
                        utt = rng.choice((
                            f'tell the {name} to clean the {room_name}',
                            f'send the {name} back to its dock',
                            f'stop the {name}',
                        ))
                        cat = 'single'
                    elif ent.domain == 'scene':
                        utt = f'activate the {name} scene' if 'scene' not in name.lower() else f'activate {name}'
                        cat = 'single'
                    elif ent.domain == 'timer':
                        utt = rng.choice((
                            f'set a timer for {rng.choice((5, 10, 15, 20))} minutes',
                            'cancel my timer',
                            rng.choice(rel_tmpls['timer_extend']).format(mins=rng.choice((5, 10))),
                        ))
                        cat = 'single'
                    else:
                        utt = f'check the {name}'
                        cat = 'single'
                    _add_ent_row(utt, [ent.entity_id], category=cat, tmpl_tag=f'single_{ent.entity_class}_{i}')

            # 2b. Dedicated high-ambiguity contrast pairs (light vs area_lights vs auto_lights vs person light).
            for auto_ent in autos:
                if auto_ent.entity_id == 'auto_lights.all':
                    if all_lights:
                        _add_ent_row('turn off all house lights', [all_lights[0].entity_id], category='hard_distractor', tmpl_tag='contrast_all_vs_auto', hard_negs=[auto_ent.entity_id])
                        _add_ent_row('pause all automatic motion lights', [auto_ent.entity_id], category='hard_distractor', tmpl_tag='contrast_auto_vs_all', hard_negs=[all_lights[0].entity_id])
                    continue
                slug = auto_ent.entity_id.removeprefix('auto_lights.')
                paired_light_id = f'light.{slug}'
                if paired_light_id in by_id:
                    pl = by_id[paired_light_id]
                    area_id = pl.area_id
                    negs = [paired_light_id] + ([area_id] if area_id and area_id in by_id else [])
                    _add_ent_row(
                        f'pause the automatic motion sensor for the {_spoken_name(pl, rng)}',
                        [auto_ent.entity_id],
                        category='hard_distractor',
                        tmpl_tag='contrast_auto_specific',
                        hard_negs=negs,
                    )
                    _add_ent_row(
                        rng.choice(power_verbs['off']).format(name=_spoken_name(pl, rng)),
                        [paired_light_id],
                        category='hard_distractor',
                        tmpl_tag='contrast_light_not_auto',
                        hard_negs=[auto_ent.entity_id] + ([area_id] if area_id and area_id in by_id else []),
                    )
                    if area_id and area_id in by_id:
                        al = by_id[area_id]
                        _add_ent_row(
                            rng.choice(power_verbs['off']).format(name=_spoken_name(al, rng)),
                            [area_id],
                            category='hard_distractor',
                            tmpl_tag='contrast_area_not_single',
                            hard_negs=[paired_light_id, auto_ent.entity_id],
                        )

            # 2c. Multi-entity compound targets (2..4 targets in one clause).
            n_multi = max(24, round(45 * scale))
            for i in range(n_multi):
                mode = i % 5
                if mode in (0, 1) and len(area_lights) >= 2:
                    # Compound area lights ("turn off the foyer and parlor lights").
                    k = 3 if (mode == 1 and len(area_lights) >= 3) else 2
                    chosen = rng.sample(area_lights, k=k)
                    names = [e.area_name or e.friendly_name for e in chosen]
                    verb = rng.choice(('on', 'off'))
                    v_word = 'turn' if split == 'train' else ('power' if split == 'val' else 'flip')
                    if k == 2:
                        utt = f'{v_word} {verb} the {names[0]} and {names[1]} lights'
                    else:
                        utt = f'{v_word} {verb} the {names[0]}, {names[1]}, and {names[2]} lights'
                    _add_ent_row(utt, [e.entity_id for e in chosen], category='multi_compound', tmpl_tag=f'multi_area_{k}')
                elif mode == 2 and len(lights) >= 2:
                    # Compound individual lights (prefer same-room pair half the time!).
                    same_room_pairs = [
                        [l1, l2] for l1 in lights for l2 in lights
                        if l1.entity_id < l2.entity_id and l1.area_id == l2.area_id
                    ]
                    chosen = rng.choice(same_room_pairs) if (same_room_pairs and rng.random() < 0.6) else rng.sample(lights, k=2)
                    utt = f'dim the {_spoken_name(chosen[0], rng)} and the {_spoken_name(chosen[1], rng)} to {rng.choice(("25%", "50%"))}'
                    _add_ent_row(utt, [e.entity_id for e in chosen], category='multi_compound', tmpl_tag='multi_lights')
                elif mode == 3 and lights and (medias or hums):
                    # Cross-domain compound clause ("turn off the lamp and the projector").
                    l1 = rng.choice(lights)
                    other = rng.choice(medias + hums)
                    verb = rng.choice(('on', 'off'))
                    utt = f'{rng.choice(power_verbs[verb]).format(name=_spoken_name(l1, rng))} and the {_spoken_name(other, rng)}'
                    _add_ent_row(utt, [l1.entity_id, other.entity_id], category='multi_compound', tmpl_tag='multi_cross_domain')
                elif len(autos) >= 2:
                    # Compound auto-lights.
                    chosen = rng.sample([a for a in autos if a.entity_id != 'auto_lights.all'] or autos, k=min(2, len(autos)))
                    if len(chosen) >= 2:
                        utt = f'pause the {_spoken_name(chosen[0], rng)} and {_spoken_name(chosen[1], rng)}'
                        _add_ent_row(utt, [e.entity_id for e in chosen], category='multi_compound', tmpl_tag='multi_auto')

            # 2d. Coreference continuations (single-entity, multi-entity, and target-switch continuations).
            n_coref = max(18, round(35 * scale))
            for i in range(n_coref):
                kind = i % 4
                if kind == 0 and lights:
                    ent = rng.choice(lights)
                    c1 = rng.choice(power_verbs['on']).format(name=_spoken_name(ent, rng))
                    hist = (CompletedClause(text=c1, actions=(f'{ent.friendly_name} turned on',)),)
                    followup_utt, _ = rng.choice(coref_tmpls['light'])
                    _add_ent_row(followup_utt, [ent.entity_id], history=hist, category='coreference', tmpl_tag='coref_light')
                elif kind == 1 and len(area_lights) >= 2:
                    c_pair = rng.sample(area_lights, k=2)
                    c1 = f'turn on the {c_pair[0].area_name} and {c_pair[1].area_name} lights'
                    hist = (CompletedClause(text=c1, actions=(
                        f'{c_pair[0].friendly_name} lights turned on',
                        f'{c_pair[1].friendly_name} lights turned on',
                    )),)
                    followup_utt, _ = rng.choice(coref_tmpls['light_plural'])
                    _add_ent_row(followup_utt, [c_pair[0].entity_id, c_pair[1].entity_id], history=hist, category='coreference', tmpl_tag='coref_multi_light')
                elif kind == 2 and (medias or hums):
                    ent = rng.choice(medias + hums)
                    c1 = rng.choice(power_verbs['on']).format(name=_spoken_name(ent, rng))
                    hist = (CompletedClause(text=c1, actions=(f'{ent.friendly_name} turned on',)),)
                    followup_utt, _ = rng.choice(coref_tmpls[ent.domain])
                    _add_ent_row(followup_utt, [ent.entity_id], history=hist, category='coreference', tmpl_tag=f'coref_{ent.domain}')
                elif lights and (medias or hums):
                    # Switch-target continuation ("User says: turn off the lamp / <action performed> ... / User continues: and the TV").
                    l1 = rng.choice(lights)
                    other = rng.choice(medias + hums)
                    c1 = rng.choice(power_verbs['off']).format(name=_spoken_name(l1, rng))
                    hist = (CompletedClause(text=c1, actions=(f'{l1.friendly_name} turned off',)),)
                    _add_ent_row(f'and the {_spoken_name(other, rng)}', [other.entity_id], history=hist, category='coreference', tmpl_tag='coref_switch', hard_negs=[l1.entity_id])

            # 2e. Out-of-catalog `none` queries (`target_entity_ids = []`, `target_entity_id = 'none'`).
            n_ooc = max(18, round(32 * scale))
            for i in range(n_ooc):
                tmpl = ooc_tmpls[i % len(ooc_tmpls)]
                utt = tmpl.format(
                    device=rng.choice(ooc_devs),
                    ooc_room=rng.choice(ooc_rooms),
                )
                _add_ent_row(utt, [], category='none_ooc', tmpl_tag=f'ooc_{i % len(ooc_tmpls)}')

    return rows


# ── Step E: Stage 3 Action Selector Dataset (state-aware + round-trip verified)
def build_action_dataset(
    real_catalog: CatalogSpec,
    synth_catalogs: dict[str, list[CatalogSpec]],
    teacher_by_split: dict[str, list[dict[str, Any]]],
    *,
    quarantined_texts: set[str] | None = None,
    seed: int = SEED,
) -> tuple[list[dict[str, Any]], int]:
    """Build state-aware Stage 3 action dataset with 100% deterministic voice-harness round-trip verification."""
    rng = random.Random(seed + 401)
    q_texts = quarantined_texts or set()
    aug_cfg = AugmentConfig(
        itn_prob=0.45,
        stt_error_prob=0.15,
        filler_prob=0.18,
        trailing_filler_prob=0.10,
        lowercase_prob=0.45,
        drop_punct_prob=0.55,
        self_correction_prob=0.0,
    )
    rows: list[dict[str, Any]] = []
    roundtrip_failures = 0
    row_seq = 0

    def _emit_verified_action(
        *,
        catalog: CatalogSpec,
        entity: EntitySpec,
        sim: SimulatedState,
        utterance: str,
        target_props: dict[str, Any],
        split: str,
        turn: str,
        group_id: str,
        template_id: str,
        category: str,
        provider: str = 'synthetic',
        history: Sequence[CompletedClause] = (),
        is_status_query: bool = False,
        state_dependent: bool = False,
        is_noop_negative: bool = False,
        allow_aug: bool = True,
    ) -> bool:
        nonlocal row_seq, roundtrip_failures
        row_seq += 1
        utt = utterance.strip()
        if allow_aug and rng.random() < 0.40:
            utt, _ = augment_utterance(utt, rng=rng, config=aug_cfg)
        if split == 'train' and normalize_text(utt) in q_texts:
            return True
        state_str = format_streaming_state(history, utt)
        answers, expected = build_action_answers(
            entity,
            sim,
            target_props,
            is_status_query=is_status_query,
            is_noop_negative=is_noop_negative,
        )
        row = {
            'id': f'act_{split}_{catalog.catalog_id}_{row_seq:06d}',
            'turn': turn,
            'group_id': group_id,
            'split': split,
            'catalog_id': catalog.catalog_id,
            'state': state_str,
            'utterance': utt,
            'entity_id': entity.entity_id,
            'domain': entity.domain,
            'entity_class': entity.entity_class,
            'entity_description': sim.description,
            'entity_data': sim.data,
            'questions': append_status_query_question(sim.questions),
            'answers': answers,
            'expected_values': expected,
            'is_status_query': bool(is_status_query),
            'state_dependent': bool(state_dependent),
            'is_noop_negative': bool(is_noop_negative),
            'has_history': bool(history),
            'category': category,
            'template_id': template_id,
            'synthetic': True,
            'provider': provider,
        }
        errs = roundtrip_verify_action_row(row, entity, catalog)
        if errs:
            roundtrip_failures += 1
            return False
        rows.append(row)
        return True

    # 1. Harvest pre-split Teacher synthetic commands on `real_home` (with simulated matching live states).
    real_by_id = real_catalog.by_id()
    for split in VALID_SPLITS:
        for cmd in teacher_by_split[split]:
            if cmd['input_type'] != 'command':
                continue
            for s_idx, step in enumerate(cmd['steps']):
                eid = str(step['target_id'])
                if eid not in real_by_id:
                    continue
                ent = real_by_id[eid]
                # Skip AreaLightsEntity with 0 active lights (e.g. Den in real_home).
                if ent.entity_class in ('AreaLightsEntity', 'AllLightsEntity') and not ent.sample_attrs.get('lights'):
                    continue
                props = dict(step.get('props') or {})
                # Skip malformed Teacher timer set/modify rows with zero total duration.
                if ent.domain == 'timer' and props.get('action') in ('set', 'modify') and props.get('when') == 'duration':
                    h, m, s = int(props.get('hours', 0)), int(props.get('minutes', 0)), int(props.get('seconds', 0))
                    if h == 0 and m == 0 and s == 0:
                        continue
                sim = simulate_entity_state(ent, rng)
                is_sq = (ent.domain == 'weather') or (not props) or (ent.domain == 'vacuum' and props.get('command') == 'none')
                _emit_verified_action(
                    catalog=real_catalog,
                    entity=ent,
                    sim=sim,
                    utterance=cmd['text'],
                    target_props=props,
                    split=split,
                    turn=cmd['turn'],
                    group_id=cmd['group_id'],
                    template_id=f'teacher_act_{split}_{cmd["turn"]}',
                    category='teacher_verified',
                    provider='teacher',
                    is_status_query=is_sq,
                    allow_aug=False,
                )

    # 2. Generate comprehensive state-aware, direct, multi-entity, coreference, status, and no-op examples.
    per_catalog_scale = {'train': 1.0, 'val': 0.85, 'test': 0.85}

    for split in VALID_SPLITS:
        scale = per_catalog_scale[split]
        power_verbs = POWER_VERBS_BY_SPLIT[split]
        rel_tmpls = RELATIVE_TEMPLATES_BY_SPLIT[split]
        status_tmpls = STATUS_TEMPLATES_BY_SPLIT[split]
        coref_tmpls = COREF_FOLLOWUPS_BY_SPLIT[split]
        noop_utts = NOOP_NEGATIVES_BY_SPLIT[split]

        for catalog in synth_catalogs[split]:
            cid = catalog.catalog_id
            lights = [e for e in catalog.entities if e.entity_class == 'LightEntity']
            area_lights = [e for e in catalog.entities if e.entity_class == 'AreaLightsEntity']
            all_lights = [e for e in catalog.entities if e.entity_class == 'AllLightsEntity']
            medias = [e for e in catalog.entities if e.entity_class == 'MediaPlayerEntity']
            hums = [e for e in catalog.entities if e.entity_class == 'HumidifierEntity']
            vacs = [e for e in catalog.entities if e.entity_class == 'VacuumEntity']
            scenes = [e for e in catalog.entities if e.entity_class == 'SceneEntity']
            autos = [e for e in catalog.entities if e.entity_class == 'AutoLightsEntity']
            timers = [e for e in catalog.entities if e.entity_class == 'TimerEntity']
            weathers = [e for e in catalog.entities if e.entity_class == 'WeatherEntity']

            # 2a. State-dependent relative commands swept across ALL boundary states!
            # Lights: brighter/dimmer across (off, sleep, dim, medium, bright, brightest), warmer/cooler across all 5 temps, toggle (on/off).
            light_pool = rng.sample(lights, k=min(4, len(lights))) + rng.sample(area_lights, k=min(2, len(area_lights))) + all_lights
            for ent in light_pool:
                name = _spoken_name(ent, rng)
                for b_state in ('off', *BRIGHTNESS_ORDER):
                    for intent in ('brighter', 'dimmer'):
                        if split != 'train' and b_state in ('dim', 'bright'):
                            continue
                        ov = {'power': 'off'} if b_state == 'off' else {'power': 'on', 'brightness_level': b_state}
                        sim = simulate_entity_state(ent, rng, overrides=ov, max_group_lights=4)
                        target = compute_relative_target(ent, sim, intent)
                        utt = rng.choice(rel_tmpls[intent]).format(name=name)
                        gid = f'sa_rel_{split}_{cid}_{ent.entity_id}_{intent}_{b_state}_{row_seq}'
                        _emit_verified_action(
                            catalog=catalog, entity=ent, sim=sim, utterance=utt, target_props=target,
                            split=split, turn=gid, group_id=gid, template_id=f'act_{split}_rel_{intent}',
                            category='state_dependent', state_dependent=True,
                        )
                for t_state in TEMPERATURE_ORDER:
                    for intent in ('warmer', 'cooler'):
                        if split != 'train' and t_state in ('warm', 'cool'):
                            continue
                        sim = simulate_entity_state(ent, rng, overrides={'power': 'on', 'temp_level': t_state}, max_group_lights=4)
                        target = compute_relative_target(ent, sim, intent)
                        utt = rng.choice(rel_tmpls[intent]).format(name=name)
                        gid = f'sa_rel_{split}_{cid}_{ent.entity_id}_{intent}_{t_state}_{row_seq}'
                        _emit_verified_action(
                            catalog=catalog, entity=ent, sim=sim, utterance=utt, target_props=target,
                            split=split, turn=gid, group_id=gid, template_id=f'act_{split}_rel_{intent}',
                            category='state_dependent', state_dependent=True,
                        )
                for p_state in ('on', 'off'):
                    sim = simulate_entity_state(ent, rng, overrides={'power': p_state}, max_group_lights=4)
                    target = compute_relative_target(ent, sim, 'toggle')
                    utt = rng.choice(rel_tmpls['toggle']).format(name=name)
                    gid = f'sa_rel_{split}_{cid}_{ent.entity_id}_toggle_{p_state}_{row_seq}'
                    _emit_verified_action(
                        catalog=catalog, entity=ent, sim=sim, utterance=utt, target_props=target,
                        split=split, turn=gid, group_id=gid, template_id=f'act_{split}_rel_toggle',
                        category='state_dependent', state_dependent=True,
                    )

            # MediaPlayer relative commands across boundary states (volume 0, 5, 50, 95, 100, off/no-vol; mute; playback; power toggle).
            for ent in medias:
                name = _spoken_name(ent, rng)
                for vol in (0, 10, 50, 90, 100):
                    for intent in ('volume_up', 'volume_down'):
                        sim = simulate_entity_state(ent, rng, overrides={'status': 'playing', 'volume_pct': vol})
                        target = compute_relative_target(ent, sim, intent)
                        utt = rng.choice(rel_tmpls[intent]).format(name=name)
                        gid = f'sa_rel_{split}_{cid}_{ent.entity_id}_{intent}_{vol}_{row_seq}'
                        _emit_verified_action(
                            catalog=catalog, entity=ent, sim=sim, utterance=utt, target_props=target,
                            split=split, turn=gid, group_id=gid, template_id=f'act_{split}_rel_{intent}',
                            category='state_dependent', state_dependent=True,
                        )
                # Volume step when player has no current volume_level (off/standby).
                for intent in ('volume_up', 'volume_down'):
                    sim = simulate_entity_state(ent, rng, overrides={'status': 'standby'})
                    target = compute_relative_target(ent, sim, intent)
                    utt = rng.choice(rel_tmpls[intent]).format(name=name)
                    gid = f'sa_rel_{split}_{cid}_{ent.entity_id}_{intent}_step_{row_seq}'
                    _emit_verified_action(
                        catalog=catalog, entity=ent, sim=sim, utterance=utt, target_props=target,
                        split=split, turn=gid, group_id=gid, template_id=f'act_{split}_rel_{intent}_step',
                        category='state_dependent', state_dependent=True,
                    )
                for muted in (True, False):
                    sim = simulate_entity_state(ent, rng, overrides={'status': 'playing', 'muted': muted})
                    target = compute_relative_target(ent, sim, 'mute_toggle')
                    utt = rng.choice(rel_tmpls['mute_toggle']).format(name=name)
                    gid = f'sa_rel_{split}_{cid}_{ent.entity_id}_mute_{muted}_{row_seq}'
                    _emit_verified_action(
                        catalog=catalog, entity=ent, sim=sim, utterance=utt, target_props=target,
                        split=split, turn=gid, group_id=gid, template_id=f'act_{split}_rel_mute',
                        category='state_dependent', state_dependent=True,
                    )
                for st in ('playing', 'paused'):
                    sim = simulate_entity_state(ent, rng, overrides={'status': st})
                    target = compute_relative_target(ent, sim, 'playback_toggle')
                    utt = rng.choice(rel_tmpls['playback_toggle']).format(name=name)
                    gid = f'sa_rel_{split}_{cid}_{ent.entity_id}_play_{st}_{row_seq}'
                    _emit_verified_action(
                        catalog=catalog, entity=ent, sim=sim, utterance=utt, target_props=target,
                        split=split, turn=gid, group_id=gid, template_id=f'act_{split}_rel_playback',
                        category='state_dependent', state_dependent=True,
                    )

            # Humidifier relative commands across boundary states (min, mid, max).
            for ent in hums:
                name = _spoken_name(ent, rng)
                min_h = int(ent.sample_attrs.get('min_humidity', 30))
                max_h = int(ent.sample_attrs.get('max_humidity', 80))
                mid_h = ((min_h + max_h) // 10) * 5
                for cur_h in (min_h, mid_h, max_h):
                    for intent in ('humidity_up', 'humidity_down'):
                        sim = simulate_entity_state(ent, rng, overrides={'power': 'on', 'humidity': cur_h})
                        target = compute_relative_target(ent, sim, intent)
                        utt = rng.choice(rel_tmpls[intent]).format(name=name)
                        gid = f'sa_rel_{split}_{cid}_{ent.entity_id}_{intent}_{cur_h}_{row_seq}'
                        _emit_verified_action(
                            catalog=catalog, entity=ent, sim=sim, utterance=utt, target_props=target,
                            split=split, turn=gid, group_id=gid, template_id=f'act_{split}_rel_{intent}',
                            category='state_dependent', state_dependent=True,
                        )

            # AutoLights relative toggle across on/off.
            for ent in autos[:3]:
                name = _spoken_name(ent, rng)
                for st in ('on', 'off'):
                    sim = simulate_entity_state(ent, rng, overrides={'state': st})
                    target = compute_relative_target(ent, sim, 'toggle')
                    utt = rng.choice(rel_tmpls['toggle']).format(name=name)
                    gid = f'sa_rel_{split}_{cid}_{ent.entity_id}_toggle_{st}_{row_seq}'
                    _emit_verified_action(
                        catalog=catalog, entity=ent, sim=sim, utterance=utt, target_props=target,
                        split=split, turn=gid, group_id=gid, template_id=f'act_{split}_rel_auto_toggle',
                        category='state_dependent', state_dependent=True,
                    )

            # Timer relative extend/shorten across boundary pending timer counts (0, 1, 2).
            for ent in timers:
                for pending_cfg in ([], [120], [300], [900, 1800], [3600]):
                    for intent in ('timer_extend', 'timer_shorten'):
                        if intent == 'timer_shorten' and not pending_cfg:
                            continue
                        mins = rng.choice((2, 5, 10, 15))
                        sim = simulate_entity_state(ent, rng, overrides={'pending_timers': pending_cfg})
                        target = compute_relative_target(ent, sim, intent, step=mins)
                        utt = rng.choice(rel_tmpls[intent]).format(mins=mins)
                        gid = f'sa_rel_{split}_{cid}_timer_{intent}_{len(pending_cfg)}_{mins}_{row_seq}'
                        _emit_verified_action(
                            catalog=catalog, entity=ent, sim=sim, utterance=utt, target_props=target,
                            split=split, turn=gid, group_id=gid, template_id=f'act_{split}_rel_{intent}',
                            category='state_dependent', state_dependent=True,
                        )

            # 2b. Direct & multi-property commands across all writable domains.
            # Lights direct & multi-prop
            for ent in light_pool:
                name = _spoken_name(ent, rng)
                n_direct = max(4, round(8 * scale))
                for i in range(n_direct):
                    sim = simulate_entity_state(ent, rng, max_group_lights=4)
                    kind = i % 6
                    if kind == 0:
                        b_key = rng.choice(BRIGHTNESS_ORDER)
                        t_key = rng.choice(TEMPERATURE_ORDER)
                        utt = f'turn on the {name} to {BRIGHTNESS_LEVELS[b_key][0]}% and {t_key} white'
                        props = {'power': 'on', 'brightness': b_key, 'temperature': t_key}
                    elif kind == 1:
                        col = rng.choice(LIGHT_COLORS)
                        b_key = rng.choice(BRIGHTNESS_ORDER)
                        utt = f'set the {name} to {col} at {BRIGHTNESS_LEVELS[b_key][0]}%'
                        props = {'color': col, 'brightness': b_key}
                    elif kind == 2:
                        utt = rng.choice(power_verbs['off']).format(name=name)
                        props = {'power': 'off'}
                    elif kind == 3:
                        utt = f'put the {name} back on adaptive lighting'
                        props = {'adaptive': True}
                    elif kind == 4:
                        t_key = rng.choice(TEMPERATURE_ORDER)
                        utt = f'change the {name} to {TEMPERATURE_LEVELS[t_key][0]} kelvin'
                        props = {'temperature': t_key}
                    else:
                        b_key = rng.choice(BRIGHTNESS_ORDER)
                        utt = f'set the {name} brightness to {b_key}'
                        props = {'brightness': b_key}
                    gid = f'sa_dir_{split}_{cid}_{ent.entity_id}_{i}_{row_seq}'
                    _emit_verified_action(
                        catalog=catalog, entity=ent, sim=sim, utterance=utt, target_props=props,
                        split=split, turn=gid, group_id=gid, template_id=f'act_{split}_dir_light_{kind}',
                        category='direct',
                    )

            # MediaPlayer direct (source, app, volume, mute, sound_mode, shuffle, repeat, playback, seek)
            for ent in medias:
                name = _spoken_name(ent, rng)
                sim = simulate_entity_state(ent, rng, overrides={'status': 'playing'})
                sources = list(sim.data['attributes'].get('source_list') or [])
                smodes = list(sim.data['attributes'].get('sound_mode_list') or [])
                direct_cases: list[tuple[str, dict[str, Any], str]] = [
                    (rng.choice(power_verbs['on']).format(name=name), {'power': 'on'}, 'mp_on'),
                    (rng.choice(power_verbs['off']).format(name=name), {'power': 'off'}, 'mp_off'),
                    (f'set the {name} volume to {rng.choice((15, 25, 40, 60, 75))}%', {}, 'mp_vol'),
                    (f'mute the {name}', {'mute': 'on'}, 'mp_mute'),
                    (f'unmute the {name}', {'mute': 'off'}, 'mp_unmute'),
                    (f'turn shuffle on for the {name}', {'shuffle': 'on'}, 'mp_shuf'),
                    (f'set repeat to one on the {name}', {'repeat': 'one'}, 'mp_rep'),
                    (f'skip to the next track on the {name}', {'playback': 'media_next_track'}, 'mp_next'),
                    (f'pause the {name}', {'playback': 'media_pause'}, 'mp_pause'),
                    (f'skip forward 30 seconds on the {name}', {'seek': '30'}, 'mp_seek_fwd'),
                    (f'rewind 1 minute on the {name}', {'seek': '-60'}, 'mp_seek_back'),
                ]
                # Fix dynamic volume case cleanly.
                vol_val = rng.choice((15, 25, 40, 60, 75))
                direct_cases[2] = (f'set the {name} volume to {vol_val}%', {'volume': str(vol_val)}, 'mp_vol')
                for app_url, app_name in MEDIA_APPS.items():
                    direct_cases.append((f'open {app_name} on the {name}', {'app': app_url}, f'mp_app_{app_name.lower()}'))
                if sources:
                    src = rng.choice(sources)
                    direct_cases.append((f'switch the {name} input to {src}', {'source': src}, 'mp_src'))
                if smodes:
                    sm = rng.choice(smodes)
                    direct_cases.append((f'change the {name} sound mode to {sm}', {'sound_mode': sm}, 'mp_sm'))
                for utt, props, tag in direct_cases:
                    sim_case = simulate_entity_state(ent, rng)
                    gid = f'sa_dir_{split}_{cid}_{ent.entity_id}_{tag}_{row_seq}'
                    _emit_verified_action(
                        catalog=catalog, entity=ent, sim=sim_case, utterance=utt, target_props=props,
                        split=split, turn=gid, group_id=gid, template_id=f'act_{split}_dir_{tag}',
                        category='direct',
                    )

            # Humidifier direct
            for ent in hums:
                name = _spoken_name(ent, rng)
                modes = list(ent.sample_attrs.get('available_modes') or ['auto'])
                min_h = int(ent.sample_attrs.get('min_humidity', 30))
                max_h = int(ent.sample_attrs.get('max_humidity', 80))
                valid_h = [v for v in range(35, 75, 5) if min_h <= v <= max_h] or [min_h]
                for mode in modes[:3]:
                    h_val = rng.choice(valid_h)
                    sim = simulate_entity_state(ent, rng)
                    gid = f'sa_dir_{split}_{cid}_{ent.entity_id}_{mode}_{row_seq}'
                    _emit_verified_action(
                        catalog=catalog, entity=ent, sim=sim,
                        utterance=f'set the {name} to {mode} mode and {h_val}% humidity',
                        target_props={'mode': mode, 'humidity': str(h_val)},
                        split=split, turn=gid, group_id=gid, template_id=f'act_{split}_dir_hum_combo',
                        category='direct',
                    )
                for p in ('on', 'off'):
                    sim = simulate_entity_state(ent, rng)
                    gid = f'sa_dir_{split}_{cid}_{ent.entity_id}_p_{p}_{row_seq}'
                    _emit_verified_action(
                        catalog=catalog, entity=ent, sim=sim,
                        utterance=rng.choice(power_verbs[p]).format(name=name),
                        target_props={'power': p},
                        split=split, turn=gid, group_id=gid, template_id=f'act_{split}_dir_hum_{p}',
                        category='direct',
                    )

            # Vacuum direct (whole home, 1..3 rooms, stop, return_to_base)
            for ent in vacs:
                name = _spoken_name(ent, rng)
                area_items = list(catalog.areas.items())
                vac_cases: list[tuple[str, dict[str, Any], str]] = [
                    (f'start the {name} to clean the whole house', {'command': 'clean'}, 'vac_whole'),
                    (f'stop the {name} right now', {'command': 'stop'}, 'vac_stop'),
                    (f'send the {name} back to its dock', {'command': 'return_to_base'}, 'vac_dock'),
                ]
                for k_rooms in (1, 2, 3):
                    if len(area_items) >= k_rooms:
                        chosen = rng.sample(area_items, k=k_rooms)
                        r_ids = [aid for aid, _ in chosen]
                        r_names = [aname for _, aname in chosen]
                        joined = r_names[0] if k_rooms == 1 else (f'{r_names[0]} and {r_names[1]}' if k_rooms == 2 else f'{r_names[0]}, {r_names[1]}, and {r_names[2]}')
                        vac_cases.append((f'tell the {name} to clean the {joined}', {'command': 'clean', 'rooms': r_ids}, f'vac_rooms_{k_rooms}'))
                for utt, props, tag in vac_cases:
                    sim = simulate_entity_state(ent, rng)
                    gid = f'sa_dir_{split}_{cid}_{ent.entity_id}_{tag}_{row_seq}'
                    _emit_verified_action(
                        catalog=catalog, entity=ent, sim=sim, utterance=utt, target_props=props,
                        split=split, turn=gid, group_id=gid, template_id=f'act_{split}_dir_{tag}',
                        category='direct',
                    )

            # Scene direct
            for ent in scenes:
                name = _spoken_name(ent, rng)
                sim = simulate_entity_state(ent, rng)
                gid = f'sa_dir_{split}_{cid}_{ent.entity_id}_{row_seq}'
                _emit_verified_action(
                    catalog=catalog, entity=ent, sim=sim,
                    utterance=f'activate the {name} scene' if 'scene' not in name.lower() else f'activate {name}',
                    target_props={'activate': True},
                    split=split, turn=gid, group_id=gid, template_id=f'act_{split}_dir_scene',
                    category='direct',
                )

            # AutoLights direct
            for ent in autos:
                name = _spoken_name(ent, rng)
                for en_val, verb in (('off', 'pause'), ('on', 'resume')):
                    sim = simulate_entity_state(ent, rng)
                    gid = f'sa_dir_{split}_{cid}_{ent.entity_id}_{en_val}_{row_seq}'
                    _emit_verified_action(
                        catalog=catalog, entity=ent, sim=sim,
                        utterance=f'{verb} the {name}',
                        target_props={'enabled': en_val},
                        split=split, turn=gid, group_id=gid, template_id=f'act_{split}_dir_auto_{en_val}',
                        category='direct',
                    )

            # Timer direct (split-disjoint durations, clock times, modify, and cancel phrasings)
            for ent in timers:
                if split == 'train':
                    timer_cases = [
                        ('set a timer for 10 minutes', {'action': 'set', 'when': 'duration', 'hours': '0', 'minutes': '10', 'seconds': '0'}, 'tmr_dur_m'),
                        ('start a 45 second timer', {'action': 'set', 'when': 'duration', 'hours': '0', 'minutes': '0', 'seconds': '45'}, 'tmr_dur_s'),
                        ('set a timer for 1 hour and 20 minutes', {'action': 'set', 'when': 'duration', 'hours': '1', 'minutes': '20', 'seconds': '0'}, 'tmr_dur_hm'),
                        ('set a timer for 7:30 a.m.', {'action': 'set', 'when': 'clock', 'clock_hour': '7', 'clock_minute': '30'}, 'tmr_clk_am'),
                        ('set a timer for 6:15 p.m.', {'action': 'set', 'when': 'clock', 'clock_hour': '18', 'clock_minute': '15'}, 'tmr_clk_pm'),
                        ('change my next timer to 25 minutes', {'action': 'modify', 'when': 'duration', 'hours': '0', 'minutes': '25', 'seconds': '0'}, 'tmr_mod'),
                        ('cancel my timer', {'action': 'cancel'}, 'tmr_cancel'),
                    ]
                elif split == 'val':
                    timer_cases = [
                        ('create a 12 minute countdown timer', {'action': 'set', 'when': 'duration', 'hours': '0', 'minutes': '12', 'seconds': '0'}, 'tmr_dur_m'),
                        ('run a 30 second timer please', {'action': 'set', 'when': 'duration', 'hours': '0', 'minutes': '0', 'seconds': '30'}, 'tmr_dur_s'),
                        ('make a timer lasting 2 hours and 10 minutes', {'action': 'set', 'when': 'duration', 'hours': '2', 'minutes': '10', 'seconds': '0'}, 'tmr_dur_hm'),
                        ('schedule a timer for 8:45 a.m.', {'action': 'set', 'when': 'clock', 'clock_hour': '8', 'clock_minute': '45'}, 'tmr_clk_am'),
                        ('schedule a timer for 5:20 p.m.', {'action': 'set', 'when': 'clock', 'clock_hour': '17', 'clock_minute': '20'}, 'tmr_clk_pm'),
                        ('update the active timer to 18 minutes', {'action': 'modify', 'when': 'duration', 'hours': '0', 'minutes': '18', 'seconds': '0'}, 'tmr_mod'),
                        ('clear the upcoming timer', {'action': 'cancel'}, 'tmr_cancel'),
                    ]
                else:
                    timer_cases = [
                        ('begin an 8 minute kitchen timer', {'action': 'set', 'when': 'duration', 'hours': '0', 'minutes': '8', 'seconds': '0'}, 'tmr_dur_m'),
                        ('count down 50 seconds for me', {'action': 'set', 'when': 'duration', 'hours': '0', 'minutes': '0', 'seconds': '50'}, 'tmr_dur_s'),
                        ('put a timer on for 1 hour and 35 minutes', {'action': 'set', 'when': 'duration', 'hours': '1', 'minutes': '35', 'seconds': '0'}, 'tmr_dur_hm'),
                        ('ring a timer at 9:10 a.m.', {'action': 'set', 'when': 'clock', 'clock_hour': '9', 'clock_minute': '10'}, 'tmr_clk_am'),
                        ('ring a timer at 4:40 p.m.', {'action': 'set', 'when': 'clock', 'clock_hour': '16', 'clock_minute': '40'}, 'tmr_clk_pm'),
                        ('reschedule my running timer to 22 minutes', {'action': 'modify', 'when': 'duration', 'hours': '0', 'minutes': '22', 'seconds': '0'}, 'tmr_mod'),
                        ('abort the next timer', {'action': 'cancel'}, 'tmr_cancel'),
                    ]
                for utt, props, tag in timer_cases:
                    sim = simulate_entity_state(ent, rng, overrides={'pending_timers': [600]} if props.get('action') in ('modify', 'cancel') else {})
                    gid = f'sa_dir_{split}_{cid}_timer_{tag}_{row_seq}'
                    _emit_verified_action(
                        catalog=catalog, entity=ent, sim=sim, utterance=utt, target_props=props,
                        split=split, turn=gid, group_id=gid, template_id=f'act_{split}_dir_{tag}',
                        category='direct',
                    )

            # 2c. Multi-entity clauses evaluated per target entity (including divergent per-entity relative states!).
            if len(area_lights) >= 2:
                for i in range(max(4, round(8 * scale))):
                    e1, e2 = rng.sample(area_lights, k=2)
                    n1, n2 = e1.area_name or e1.friendly_name, e2.area_name or e2.friendly_name
                    if i % 2 == 0:
                        verb = rng.choice(('on', 'off'))
                        utt = f'turn {verb} the {n1} and {n2} lights'
                        gid = f'sa_me_{split}_{cid}_{i}_{row_seq}'
                        for target_ent in (e1, e2):
                            sim = simulate_entity_state(target_ent, rng, max_group_lights=3)
                            _emit_verified_action(
                                catalog=catalog, entity=target_ent, sim=sim, utterance=utt,
                                target_props={'power': verb},
                                split=split, turn=gid, group_id=gid, template_id=f'act_{split}_multi_entity_power',
                                category='multi_entity_clause',
                            )
                    else:
                        # Relative command on two rooms with DIFFERENT current states!
                        intent = rng.choice(('brighter', 'dimmer'))
                        utt = f'make the {n1} and {n2} lights {intent}'
                        gid = f'sa_me_rel_{split}_{cid}_{i}_{row_seq}'
                        for target_ent, b_lvl in ((e1, 'dim'), (e2, 'bright')):
                            sim = simulate_entity_state(target_ent, rng, overrides={'power': 'on', 'brightness_level': b_lvl}, max_group_lights=3)
                            target = compute_relative_target(target_ent, sim, intent)
                            _emit_verified_action(
                                catalog=catalog, entity=target_ent, sim=sim, utterance=utt,
                                target_props=target,
                                split=split, turn=gid, group_id=gid, template_id=f'act_{split}_multi_entity_rel',
                                category='multi_entity_clause', state_dependent=True,
                            )

            # 2d. Coreference continuations (`has_history=True`).
            for i in range(max(14, round(24 * scale))):
                ent = rng.choice(lights + medias + hums)
                c1 = rng.choice(power_verbs['on']).format(name=_spoken_name(ent, rng))
                hist = (CompletedClause(text=c1, actions=(f'{ent.friendly_name} turned on',)),)
                followup_utt, raw_target = rng.choice(coref_tmpls[ent.domain])
                sim = simulate_entity_state(ent, rng, overrides={'power': 'on'})
                is_rel = '_relative' in raw_target
                target = compute_relative_target(ent, sim, str(raw_target['_relative'])) if is_rel else dict(raw_target)
                gid = f'sa_coref_{split}_{cid}_{i}_{row_seq}'
                _emit_verified_action(
                    catalog=catalog, entity=ent, sim=sim, utterance=followup_utt, target_props=target,
                    split=split, turn=gid, group_id=gid, template_id=f'act_{split}_coref_{ent.domain}',
                    category='coreference', history=hist, state_dependent=is_rel,
                )

            # 2e. Status queries on EVERY writable domain + weather (`is_status_query=True`, zero mutation).
            status_entities = (
                rng.sample(lights, k=min(4, len(lights)))
                + rng.sample(area_lights, k=min(3, len(area_lights)))
                + all_lights + medias + hums + vacs + scenes[:2] + autos + timers + weathers
            )
            for ent in status_entities:
                skey = _domain_status_key(ent)
                pool = status_tmpls.get(skey) or status_tmpls['light']
                for j, tmpl in enumerate(rng.sample(list(pool), k=min(3, len(pool)))):
                    sim = simulate_entity_state(ent, rng, max_group_lights=3)
                    utt = tmpl.format(name=_spoken_name(ent, rng))
                    gid = f'sa_sq_{split}_{cid}_{ent.entity_id}_{j}_{row_seq}'
                    _emit_verified_action(
                        catalog=catalog, entity=ent, sim=sim, utterance=utt, target_props={},
                        split=split, turn=gid, group_id=gid, template_id=f'act_{split}_sq_{skey}',
                        category='status_query', is_status_query=True,
                    )

            # 2f. Noisy / early-trigger / wrong-domain no-op negatives (`is_noop_negative=True`, zero mutation).
            noop_entities = rng.sample(lights, k=min(5, len(lights))) + area_lights[:2] + medias + hums + vacs + scenes[:2]
            for idx_n, ent in enumerate(noop_entities):
                for j_n in range(2):
                    sim = simulate_entity_state(ent, rng, max_group_lights=3)
                    utt = noop_utts[(idx_n * 2 + j_n) % len(noop_utts)]
                    gid = f'sa_noop_{split}_{cid}_{ent.entity_id}_{j_n}_{row_seq}'
                    _emit_verified_action(
                        catalog=catalog, entity=ent, sim=sim, utterance=utt, target_props={},
                        split=split, turn=gid, group_id=gid, template_id=f'act_{split}_noop_{(idx_n * 2 + j_n) % len(noop_utts)}',
                        category='noop_negative', is_noop_negative=True, allow_aug=False,
                    )

    return rows, roundtrip_failures


# ── Top-level Orchestrator ────────────────────────────────────────────────────
_LEGACY_WEATHER_CONV_RE = re.compile(
    r'\b(weather|forecast|temperature|rain|raining|snow|snowing|cloudy|cloudiness|feels like|humid|humidity|wind speed)\b',
    re.IGNORECASE,
)
_LEGACY_SMARTHOME_CONV_RE = re.compile(
    r'\b('
    r'weather|forecast|temperature|rain|raining|snow|snowing|cloudy|cloudiness|feels like|humid|humidity|wind speed'
    r'|lights?|lamps?|spotlights?|spot\s+lights?|bulbs?|leds?|nightstands?'
    r'|roomba|rumba|room\s+ba|vacuums?|vac\s+ume'
    r'|humidifiers?|humidi\s+fire|humid\s+a\s+fire'
    r'|tv|television|tv\s+mode|speakers?|cameras?'
    r'|timers?|tymers?|time\s+her|alarms?'
    r'|scenes?|adaptive|automatic\s+lights?|auto\s+lights?|home\s+automation|smart\s+home|household\s+automation'
    r')\b',
    re.IGNORECASE,
)


def _find_premature_word_index(words: Sequence[str], premature_prefix: str) -> int | None:
    """Return the 0-based word index where `premature_prefix` ends inside `words`, or None."""
    p_words = tokenize_words(premature_prefix)
    if not p_words or len(p_words) >= len(words):
        return None
    norm_full = [normalize_text(w) for w in words]
    norm_pref = [normalize_text(w) for w in p_words]
    if norm_full[: len(norm_pref)] == norm_pref:
        return len(norm_pref) - 1
    return None


def _parse_completed_history(raw_history: Any) -> tuple[CompletedClause, ...]:
    """Convert serialized JSON history entries into `CompletedClause` tuples for trigger formatting."""
    if not isinstance(raw_history, list):
        return ()
    out: list[CompletedClause] = []
    for item in raw_history:
        if isinstance(item, dict):
            txt = str(item.get('text') or item.get('command') or '').strip()
            acts = item.get('actions') or ()
            if isinstance(acts, str):
                acts = (acts,) if acts.strip() else ()
            else:
                acts = tuple(str(a) for a in acts if str(a).strip())
            if txt:
                out.append(CompletedClause(text=txt, actions=acts))
        elif isinstance(item, str) and item.strip():
            out.append(CompletedClause(text=item.strip(), actions=()))
    return tuple(out)


def _targeted_trigger_rows(
    *,
    cluster_owner: dict[str, str] | None = None,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    seed: int = SEED,
    aug_copies: int = 2,
) -> tuple[list[dict[str, Any]], int]:
    """Generate cluster-routed streaming trigger rows for relative clauses, media, and weather forecasts."""
    owners = cluster_owner if cluster_owner is not None else {}
    rows: list[dict[str, Any]] = []
    dropped_aug = 0

    # 1. Relative-clause light commands with explicit boundary negatives on `"on"`/`"off"`.
    rel_clauses: list[tuple[str, str | None, str]] = [
        ('set all of the lights that are currently on to 100%', 'set all of the lights that are currently on', 'relative_clause'),
        ('set all the lights that are on to 50%', 'set all the lights that are on', 'relative_clause'),
        ('make the lights that are currently on brighter', 'make the lights that are currently on', 'relative_clause'),
        ('dim the lights that are currently on to 25%', 'dim the lights that are currently on', 'relative_clause'),
        ('set the kitchen lights that are currently on to warm white', 'set the kitchen lights that are currently on', 'relative_clause'),
        ('change the living room lights that are on to blue', 'change the living room lights that are on', 'relative_clause'),
        ('set the lights currently on to daylight', 'set the lights currently on', 'relative_clause'),
        ('make all lights that are on 80 percent', 'make all lights that are on', 'relative_clause'),
        ('turn the lights that are currently on to adaptive lighting', 'turn the lights that are currently on', 'relative_clause'),
        ('set bedroom lights that are on to dim', 'set bedroom lights that are on', 'relative_clause'),
    ]

    # 2. Standalone app launches and compound `"open <app> and play <query>"` commands.
    media_cmds: list[tuple[str, str | None, str]] = [
        ('open youtube', None, 'media_core'),
        ('open spotify', None, 'media_core'),
        ('open netflix', None, 'media_core'),
        ('launch youtube', None, 'media_core'),
        ('launch spotify', None, 'media_core'),
        ('open spotify and play inner bloom', 'open spotify', 'media_core'),
        ('open youtube and play all in podcast', 'open youtube', 'media_core'),
        ('play NTO on spotify', None, 'media_core'),
        ('play NTO on youtube', None, 'media_core'),
        ('play the all in podcast on youtube', None, 'media_core'),
        ('search lofi beats on youtube', None, 'media_core'),
        ('open spotify and play daft punk', 'open spotify', 'media_core'),
    ]

    # 3. Weather current & forecast matrix (`execute_now`, never `conversation` or `wait`).
    weather_cmds: list[tuple[str, str | None, str]] = [
        ('what will be the temperature in 1 hour', None, 'weather_forecast'),
        ('what will the temperature be in 2 hours', None, 'weather_forecast'),
        ('what is the temperature tomorrow', None, 'weather_forecast'),
        ('what is the low temperature today', None, 'weather_forecast'),
        ('what is the high temperature tomorrow', None, 'weather_forecast'),
        ('what is the weather right now', None, 'weather_forecast'),
        ('what is the feels like temperature outside', None, 'weather_forecast'),
        ('how cloudy is it outside', None, 'weather_forecast'),
        ('is it going to rain today', None, 'weather_forecast'),
        ('is it gonna rain tonight', None, 'weather_forecast'),
        ('what will the weather be like at 6 pm', None, 'weather_forecast'),
        ('how cloudy will it be tomorrow', None, 'weather_forecast'),
        ('what is the weather forecast for friday', None, 'weather_forecast'),
        ('what does it feel like in 3 hours', None, 'weather_forecast'),
    ]

    aug_cfg = AugmentConfig(itn_prob=0.35, stt_error_prob=0.10, filler_prob=0.15, lowercase_prob=0.7, drop_punct_prob=0.8, self_correction_prob=0.0)
    split_rngs = {
        sp: random.Random(seed + _SPLIT_AUG_SEED_OFFSETS[sp] + 90_000)
        for sp in VALID_SPLITS
    }

    all_targeted = [*rel_clauses, *media_cmds, *weather_cmds]
    targeted_aug_candidates: list[tuple[int, str, list[str], list[str], list[int], str, str, str, str]] = []

    # Pass 1: register all primary targeted clusters before generating any augmentation copies.
    for idx, (full_cmd, prem_pref, trig_cat) in enumerate(all_targeted):
        words = tokenize_words(full_cmd)
        if not words:
            continue
        ck = fuzzy_canonical_command(full_cmd)
        if not ck:
            continue
        sp = owners.get(ck) or cluster_owner_split(
            ck,
            val_frac=val_frac,
            test_frac=test_frac,
            seed=seed,
            known_splits=owners,
        )
        owners.setdefault(ck, sp)

        dom, pat = categorize_episode(
            full_cmd,
            expected_gate='execute_now',
            premature_prefix=prem_pref or '',
        )
        b_idx = _find_premature_word_index(words, prem_pref) if prem_pref else None
        bneg = [b_idx] if b_idx is not None else []
        labels = ['wait'] * (len(words) - 1) + ['execute_now']
        cmd_digest = hashlib.sha256(f'{sp}:{trig_cat}:{full_cmd}'.encode('utf-8')).hexdigest()[:12]

        rows.extend(_make_trigger_rows_from_words(
            trajectory_id=f'{trig_cat}_{idx:02d}_{cmd_digest}',
            turn=f'{trig_cat}_{idx:02d}_{cmd_digest}',
            group_id=f'{trig_cat}_grp_{idx:02d}_{cmd_digest}',
            split=sp,
            words=words,
            word_labels=labels,
            boundary_neg_indices=bneg,
            category=f'{dom}:{pat}',
            template_id=f'{trig_cat}_{idx:02d}',
            synthetic=True,
            provider='unified_core',
            domain=dom,
            pattern=pat,
            trigger_category=trig_cat,
        ))
        targeted_aug_candidates.append((idx, full_cmd, words, labels, bneg, dom, pat, trig_cat, sp))

    # Pass 2: symmetrically augment across ALL 3 splits (`train`, `val`, `test`), checking against complete `owners`.
    for idx, full_cmd, words, labels, bneg, dom, pat, trig_cat, sp in targeted_aug_candidates:
        split_rng = split_rngs[sp]
        for copy_i in range(max(0, int(aug_copies))):
            aug_res = _augment_trigger_trajectory(
                words,
                labels,
                (),
                bneg,
                gate='execute_now',
                rng=split_rng,
                config=aug_cfg,
            )
            if aug_res is None:
                continue
            aug, remapped_bneg = aug_res
            post_ck = fuzzy_canonical_command(' '.join(aug.words))
            if not post_ck or (post_ck in owners and owners[post_ck] != sp):
                dropped_aug += 1
                continue
            owners.setdefault(post_ck, sp)
            aug_digest = hashlib.sha256(f'{sp}:{trig_cat}:{full_cmd}:{copy_i}'.encode('utf-8')).hexdigest()[:12]
            rows.extend(_make_trigger_rows_from_words(
                trajectory_id=f'{trig_cat}_aug_{sp}_{aug_digest}',
                turn=f'{trig_cat}_aug_{sp}_{aug_digest}',
                group_id=f'{trig_cat}_aug_grp_{sp}_{aug_digest}',
                split=sp,
                words=aug.words,
                word_labels=aug.word_labels,
                modifiable_indices=aug.modifiable_indices,
                boundary_neg_indices=remapped_bneg,
                category=f'{dom}:{pat}',
                template_id=f'{trig_cat}_aug',
                synthetic=True,
                provider='unified_core',
                domain=dom,
                pattern=pat,
                trigger_category=trig_cat,
            ))

    return rows, dropped_aug


def _targeted_regression_trigger_rows(seed: int = SEED) -> list[dict[str, Any]]:
    """Backward-compatible wrapper returning cluster-routed targeted trigger rows."""
    rows, _ = _targeted_trigger_rows(seed=seed)
    return rows


def build_unified_trigger_splits(
    *,
    out_dir: Path,
    accepted_real: Sequence[dict[str, Any]] = (),
    rejected_real: Sequence[dict[str, Any]] = (),
    harness_gaps: Sequence[dict[str, Any]] = (),
    augmented_episodes: Sequence[dict[str, Any]] = (),
    split_map: Mapping[str, Any] | None = None,
    base_trigger_dir: Path | None = None,
    val_pct: float = 10.0,
    test_pct: float = 10.0,
    real_aug_copies: int = 2,
    llm_aug_copies: int = 1,
    extra_single_confusions: dict[str, tuple[tuple[str, ...], ...]] | None = None,
    extra_multi_confusions: dict[tuple[str, ...], tuple[tuple[str, ...], ...]] | None = None,
    fail_on_leakage: bool = True,
    seed: int = SEED,
) -> dict[str, Any]:
    """Build leak-free 5-class Trigger Gate splits merging curated real logs, LLM augmentation, and scrubbed base data."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'regression.jsonl').unlink(missing_ok=True)

    val_frac = max(0.0, min(0.45, float(val_pct) / 100.0))
    test_frac = max(0.0, min(0.45, float(test_pct) / 100.0))

    # 1. Parse flat `{tid_or_ck: split}` or structured `{'turn_splits': ..., 'cluster_splits': ...}` split_map.
    raw_map = dict(split_map or {})
    turn_split_map: dict[str, str] = {}
    cluster_split_map: dict[str, str] = {}
    if isinstance(raw_map.get('turn_splits'), Mapping) or isinstance(raw_map.get('cluster_splits'), Mapping):
        for k, v in (raw_map.get('turn_splits') or {}).items():
            norm_sp = _normalize_split_label(v)
            if norm_sp:
                turn_split_map[str(k)] = norm_sp
        for k, v in (raw_map.get('cluster_splits') or {}).items():
            norm_sp = _normalize_split_label(v)
            if norm_sp:
                cluster_split_map[str(k)] = norm_sp
    else:
        for k, v in raw_map.items():
            norm_sp = _normalize_split_label(v)
            if norm_sp:
                turn_split_map[str(k)] = norm_sp
                cluster_split_map[str(k)] = norm_sp

    cluster_owner: dict[str, str] = dict(cluster_split_map)
    real_turn_splits: dict[str, str] = {}
    real_id_splits: dict[str, set[str]] = {}
    real_fuzzy_splits: dict[str, set[str]] = {}
    aug_lineage: list[tuple[str, str, str]] = []
    dropped_aug_collisions = 0
    dropped_llm_collisions = 0

    def _resolve_real_split(rec: Mapping[str, Any], tid: str, ck: str) -> str:
        if tid in turn_split_map:
            return turn_split_map[tid]
        if ck in cluster_split_map:
            return cluster_split_map[ck]
        rec_sp = _normalize_split_label(rec.get('split'))
        if rec_sp:
            return rec_sp
        return cluster_owner_split(
            ck,
            val_frac=val_frac,
            test_frac=test_frac,
            seed=seed,
            known_splits=cluster_owner,
        )

    def _resolve_rec_domain_pattern(rec: Mapping[str, Any]) -> tuple[str, str]:
        raw_dom = str(rec.get('domain') or '').strip()
        raw_pat = str(rec.get('pattern') or '').strip()
        if raw_dom in DOMAINS and raw_pat in PATTERNS:
            return raw_dom, raw_pat
        return categorize_record(rec)

    def _derive_gate(rec: Mapping[str, Any], default_gate: str = 'accidental') -> str:
        gate = str(rec.get('expected_gate') or '').strip()
        if gate in ('execute_now', 'conversation', 'accidental', 'wait'):
            return gate
        if rec.get('verdict') == 'accept':
            steps = rec.get('oracle_steps') or []
            return 'conversation' if (len(steps) == 1 and steps[0].get('op') == 'answer') else 'execute_now'
        if rec.get('verdict') == 'harness_gap':
            return 'execute_now'
        if rec.get('error_type') == 'truncated_utterance':
            return 'wait'
        return default_gate

    def _labels_for_gate(words: Sequence[str], gate: str) -> list[str]:
        if gate == 'accidental':
            return accidental_word_labels(words)
        if gate == 'wait':
            return ['wait'] * len(words)
        return ['wait'] * (len(words) - 1) + [gate]

    # 2. Convert curated real turns (`accepted_real`, `rejected_real`, `harness_gaps`) + train-only real_aug.
    curated_rows: list[dict[str, Any]] = []
    real_aug_cfg = AugmentConfig(
        itn_prob=0.45,
        stt_error_prob=0.22,
        filler_prob=0.25,
        trailing_filler_prob=0.15,
        lowercase_prob=0.55,
        drop_punct_prob=0.65,
        self_correction_prob=0.12,
    )
    real_split_rngs = {
        sp: random.Random(seed + _SPLIT_AUG_SEED_OFFSETS[sp] + 33_000)
        for sp in VALID_SPLITS
    }
    real_sources = (
        ('real_accept', accepted_real),
        ('real_reject', rejected_real),
        ('real_harness_gap', harness_gaps),
    )
    real_aug_candidates: list[
        tuple[str, str, list[str], list[str], list[int], tuple[CompletedClause, ...], str, str, str, str, str]
    ] = []
    # Pass 1a: register ALL primary real turns (`accepted_real`, `rejected_real`, `harness_gaps`) before any augmentation.
    for src_kind, recs in real_sources:
        for idx, rec in enumerate(recs):
            tid = str(rec.get('turn_id') or rec.get('id') or f'{src_kind}_{idx}')
            cmd = str(rec.get('command') or '').strip()
            words = tokenize_words(cmd)
            if not words:
                continue
            cmd_ck = fuzzy_canonical_command(' '.join(words))
            ck = str(rec.get('cluster_key') or '').strip() or cmd_ck or tid
            sp = _resolve_real_split(rec, tid, ck)

            real_turn_splits.setdefault(tid, sp)
            real_id_splits.setdefault(tid, set()).add(sp)
            if ck:
                real_fuzzy_splits.setdefault(ck, set()).add(sp)
                cluster_owner.setdefault(ck, sp)
            if cmd_ck:
                cluster_owner.setdefault(cmd_ck, sp)

            gate = _derive_gate(rec, default_gate='accidental')
            word_labels = _labels_for_gate(words, gate)
            prem = str(rec.get('premature_prefix') or '').strip()
            b_idx = _find_premature_word_index(words, prem) if prem else None
            bneg = [b_idx] if b_idx is not None else []
            hist = _parse_completed_history(rec.get('history'))
            dom, pat = _resolve_rec_domain_pattern(rec)
            trig_cat = 'accidental' if gate == 'accidental' else ('conversation' if gate == 'conversation' else src_kind)

            curated_rows.extend(_make_trigger_rows_from_words(
                trajectory_id=f'real_{tid}',
                turn=tid,
                group_id=f'real_{tid}',
                split=sp,
                words=words,
                word_labels=word_labels,
                boundary_neg_indices=bneg,
                history=hist,
                category=f'{dom}:{pat}',
                template_id=f'real_{src_kind}',
                synthetic=False,
                provider='curated_real',
                domain=dom,
                pattern=pat,
                trigger_category=trig_cat,
            ))
            real_aug_candidates.append((tid, sp, words, word_labels, bneg, hist, dom, pat, src_kind, trig_cat, gate))

    # 3. Pass 1b: register ALL primary LLM-augmented episodes (`fail_*` parent-bound + `cap_*` clustered) before any aug.
    aug_rows: list[dict[str, Any]] = []
    llm_split_rngs = {
        sp: random.Random(seed + _SPLIT_AUG_SEED_OFFSETS[sp] + 66_000)
        for sp in VALID_SPLITS
    }
    llm_aug_candidates: list[
        tuple[int, str, str, list[str], list[str], list[int], tuple[CompletedClause, ...], str, str, str, str, str, str]
    ] = []
    for idx, rec in enumerate(augmented_episodes):
        if rec.get('verdict', 'accept') != 'accept':
            continue
        cmd = str(rec.get('command') or '').strip()
        words = tokenize_words(cmd)
        if not words:
            continue
        tid = str(rec.get('turn_id') or rec.get('id') or f'aug_{idx}')
        cmd_ck = fuzzy_canonical_command(' '.join(words))
        ck = str(rec.get('cluster_key') or '').strip() or cmd_ck
        if not ck:
            continue

        skind = str(rec.get('source_kind') or '')
        is_fail = (skind == 'llm_failure_sibling') or tid.startswith('fail_')
        parent_tid = _resolve_fail_parent_turn_id(rec) if is_fail else None

        if is_fail and parent_tid and parent_tid in real_turn_splits:
            target_sp = real_turn_splits[parent_tid]
        elif is_fail:
            target_sp = (
                _normalize_split_label(rec.get('split'))
                or cluster_owner.get(ck)
                or cluster_owner_split(ck, val_frac=val_frac, test_frac=test_frac, seed=seed, known_splits=cluster_owner)
            )
        else:
            target_sp = (
                cluster_owner.get(ck)
                or _normalize_split_label(rec.get('split'))
                or cluster_owner_split(ck, val_frac=val_frac, test_frac=test_frac, seed=seed, known_splits=cluster_owner)
            )

        owner = cluster_owner.get(ck)
        cmd_owner = cluster_owner.get(cmd_ck) if cmd_ck else None
        if (owner is not None and owner != target_sp) or (cmd_owner is not None and cmd_owner != target_sp):
            dropped_llm_collisions += 1
            continue
        cluster_owner.setdefault(ck, target_sp)
        if cmd_ck:
            cluster_owner.setdefault(cmd_ck, target_sp)
        if parent_tid:
            aug_lineage.append((tid, parent_tid, target_sp))

        gate = str(rec.get('expected_gate') or 'execute_now').strip()
        if gate not in ('execute_now', 'conversation', 'accidental', 'wait'):
            gate = 'execute_now'
        word_labels = _labels_for_gate(words, gate)
        prem = str(rec.get('premature_prefix') or '').strip()
        b_idx = _find_premature_word_index(words, prem) if prem else None
        bneg = [b_idx] if b_idx is not None else []
        hist = _parse_completed_history(rec.get('history'))
        dom, pat = _resolve_rec_domain_pattern(rec)
        cat_tag = str(rec.get('capability_tag') or rec.get('family') or 'llm_augmented')
        trig_cat = 'accidental' if gate == 'accidental' else ('conversation' if gate == 'conversation' else cat_tag)
        provider = skind or 'llm_augmented'

        aug_rows.extend(_make_trigger_rows_from_words(
            trajectory_id=f'aug_{tid}',
            turn=tid,
            group_id=f'aug_{target_sp}_{cat_tag}_{idx}',
            split=target_sp,
            words=words,
            word_labels=word_labels,
            boundary_neg_indices=bneg,
            history=hist,
            category=f'{dom}:{pat}',
            template_id=f'aug_{cat_tag}',
            synthetic=True,
            provider=provider,
            domain=dom,
            pattern=pat,
            trigger_category=trig_cat,
        ))
        llm_aug_candidates.append((idx, tid, target_sp, words, word_labels, bneg, hist, dom, pat, cat_tag, trig_cat, provider, gate))

    # 3b. Pass 2: train-only real_aug & llm_aug checked against the COMPLETE primary `cluster_owner` (val/test stay unaugmented).
    corr_rng = random.Random(seed + 44_001)
    for tid, sp, words, word_labels, bneg, hist, dom, pat, src_kind, trig_cat, gate in real_aug_candidates:
        if sp != 'train':
            continue
        split_rng = real_split_rngs[sp]
        for copy_i in range(max(0, int(real_aug_copies))):
            corr_pref = (
                _make_self_correction_prefix(words, corr_rng)
                if (gate == 'execute_now' and not hist and len(words) >= 2)
                else None
            )
            aug_res = _augment_trigger_trajectory(
                words,
                word_labels,
                (),
                bneg,
                gate=gate,
                rng=split_rng,
                config=real_aug_cfg,
                correction_prefix=corr_pref,
                extra_single_confusions=extra_single_confusions,
                extra_multi_confusions=extra_multi_confusions,
            )
            if aug_res is None:
                continue
            aug, remapped_bneg = aug_res
            post_ck = fuzzy_canonical_command(' '.join(aug.words))
            if not post_ck or (post_ck in cluster_owner and cluster_owner[post_ck] != sp):
                dropped_aug_collisions += 1
                continue
            cluster_owner.setdefault(post_ck, sp)
            aug_hist = hist
            aug_pat = pat
            if copy_i == 1 and not hist and gate == 'execute_now' and 'self_correction' not in aug.applied:
                aug_hist = (_sample_split_history_clause(sp, split_rng),)
                aug_pat = 'continuation'
            curated_rows.extend(_make_trigger_rows_from_words(
                trajectory_id=f'real_aug_{sp}_{tid}_c{copy_i}',
                turn=f'{tid}_aug_{copy_i}',
                group_id=f'real_aug_{sp}_{tid}_c{copy_i}',
                split=sp,
                words=aug.words,
                word_labels=aug.word_labels,
                modifiable_indices=aug.modifiable_indices,
                boundary_neg_indices=remapped_bneg,
                history=aug_hist,
                category=f'{dom}:{aug_pat}',
                template_id=f'real_{src_kind}_aug',
                synthetic=True,
                provider='curated_real_aug',
                domain=dom,
                pattern=aug_pat,
                trigger_category=trig_cat,
            ))

    for idx, tid, target_sp, words, word_labels, bneg, hist, dom, pat, cat_tag, trig_cat, provider, gate in llm_aug_candidates:
        if target_sp != 'train':
            continue
        split_rng = llm_split_rngs[target_sp]
        for copy_i in range(max(0, int(llm_aug_copies))):
            corr_pref = (
                _make_self_correction_prefix(words, corr_rng)
                if (gate == 'execute_now' and not hist and len(words) >= 2)
                else None
            )
            aug_res = _augment_trigger_trajectory(
                words,
                word_labels,
                (),
                bneg,
                gate=gate,
                rng=split_rng,
                config=real_aug_cfg,
                correction_prefix=corr_pref,
                extra_single_confusions=extra_single_confusions,
                extra_multi_confusions=extra_multi_confusions,
            )
            if aug_res is None:
                continue
            aug, remapped_bneg = aug_res
            post_ck = fuzzy_canonical_command(' '.join(aug.words))
            if not post_ck or (post_ck in cluster_owner and cluster_owner[post_ck] != target_sp):
                dropped_aug_collisions += 1
                continue
            cluster_owner.setdefault(post_ck, target_sp)
            aug_rows.extend(_make_trigger_rows_from_words(
                trajectory_id=f'aug_{target_sp}_{tid}_c{copy_i}',
                turn=f'{tid}_aug_{copy_i}',
                group_id=f'aug_{target_sp}_{cat_tag}_{idx}_c{copy_i}',
                split=target_sp,
                words=aug.words,
                word_labels=aug.word_labels,
                modifiable_indices=aug.modifiable_indices,
                boundary_neg_indices=remapped_bneg,
                history=hist,
                category=f'{dom}:{pat}',
                template_id=f'aug_{cat_tag}_aug',
                synthetic=True,
                provider=provider,
                domain=dom,
                pattern=pat,
                trigger_category=trig_cat,
            ))

    # 3c. Pass 2b: Train-only TriggerGate hardening (quoted accidental, execute_prev stitching, device conversations).
    hardening_rng = random.Random(seed + 88_003)
    hardening_acc_rows: list[dict[str, Any]] = []
    hardening_ep_rows: list[dict[str, Any]] = []
    hardening_conv_rows: list[dict[str, Any]] = []

    train_exec_pool = [
        (tid, words, dom, pat)
        for tid, sp, words, _wl, _bn, hist, dom, pat, _sk, _tc, gate in real_aug_candidates
        if sp == 'train' and gate == 'execute_now' and not hist and 2 <= len(words) <= 12
    ]

    # Quoted / third-person accidental wrapping of real train commands so TriggerGate rejects non-directed mentions.
    if train_exec_pool:
        acc_sample = list(train_exec_pool)
        hardening_rng.shuffle(acc_sample)
        for w_idx, (tid, words, _dom, _pat) in enumerate(acc_sample[:220]):
            pre_toks, post_toks = _QUOTED_ACCIDENTAL_FRAMES[w_idx % len(_QUOTED_ACCIDENTAL_FRAMES)]
            wrapped = [*pre_toks, *[w.lower() for w in words], *post_toks]
            post_ck = fuzzy_canonical_command(' '.join(wrapped))
            if not post_ck or (post_ck in cluster_owner and cluster_owner[post_ck] != 'train'):
                dropped_aug_collisions += 1
                continue
            cluster_owner.setdefault(post_ck, 'train')
            w_labels = accidental_word_labels(wrapped)
            hardening_acc_rows.extend(_make_trigger_rows_from_words(
                trajectory_id=f'harden_acc_{w_idx:04d}_{tid}',
                turn=f'harden_acc_{w_idx:04d}_{tid}',
                group_id=f'harden_acc_{w_idx:04d}',
                split='train',
                words=wrapped,
                word_labels=w_labels,
                category='conversation:direct',
                template_id=f'harden_acc_{w_idx % len(_QUOTED_ACCIDENTAL_FRAMES):02d}',
                synthetic=True,
                provider='train_hardening_acc',
                domain='conversation',
                pattern='direct',
                trigger_category='accidental',
            ))

    # Multi-clause `execute_prev` stitching + paired continuation clauses from real train commands.
    ep_pool = list(train_exec_pool)
    if len(ep_pool) < 2:
        ep_pool.extend(
            (tid, words, dom, pat)
            for _idx, tid, target_sp, words, _wl, _bn, hist, dom, pat, _ct, _tc, _pr, gate in llm_aug_candidates
            if target_sp == 'train' and gate == 'execute_now' and not hist and 2 <= len(words) <= 10
        )
    if len(ep_pool) >= 2:
        hardening_rng.shuffle(ep_pool)
        n_pairs = min(220, len(ep_pool))
        joiners = ('and', 'then', 'also')
        for p_idx in range(n_pairs):
            tid1, w1, dom1, _pat1 = ep_pool[p_idx]
            tid2, w2, dom2, _pat2 = ep_pool[(p_idx + 1) % len(ep_pool)]
            if w1 == w2:
                continue
            # Alternate explicit clause joiners (`and`/`then`/`also`) and direct verb-onset (`c1 + c2[0]`).
            joiner = joiners[p_idx % len(joiners)] if (p_idx % 4 != 3) else w2[0].lower()
            ep_words = [*w1, joiner]
            ep_ck = fuzzy_canonical_command(' '.join(ep_words))
            if not ep_ck or (ep_ck in cluster_owner and cluster_owner[ep_ck] != 'train'):
                dropped_aug_collisions += 1
                continue
            cluster_owner.setdefault(ep_ck, 'train')
            ep_labels = ['wait'] * len(w1) + ['execute_prev']
            ep_dom = dom1 if dom1 == dom2 else 'multi_domain'
            hardening_ep_rows.extend(_make_trigger_rows_from_words(
                trajectory_id=f'harden_ep_{p_idx:04d}_{tid1}',
                turn=f'harden_ep_{p_idx:04d}',
                group_id=f'harden_ep_{p_idx:04d}',
                split='train',
                words=ep_words,
                word_labels=ep_labels,
                modifiable_indices=[len(w1) - 1],
                category=f'{ep_dom}:compound',
                template_id='harden_execute_prev',
                synthetic=True,
                provider='train_hardening_ep',
                domain=ep_dom,
                pattern='compound',
                trigger_category='multi_clause',
            ))

            # Emit paired Clause 2 continuation (`history=c1`) every other pair to teach post-execute_prev follow-ups.
            if p_idx % 2 == 0:
                c2_words = [joiner, *w2] if joiner in joiners else list(w2)
                c2_ck = fuzzy_canonical_command(' '.join(c2_words))
                if c2_ck and (c2_ck not in cluster_owner or cluster_owner[c2_ck] == 'train'):
                    cluster_owner.setdefault(c2_ck, 'train')
                    c1_hist = (CompletedClause(text=' '.join(w1), actions=('Completed prior smart-home command',)),)
                    hardening_ep_rows.extend(_make_trigger_rows_from_words(
                        trajectory_id=f'harden_ep_c2_{p_idx:04d}_{tid2}',
                        turn=f'harden_ep_{p_idx:04d}',
                        group_id=f'harden_ep_{p_idx:04d}',
                        split='train',
                        words=c2_words,
                        word_labels=['wait'] * (len(c2_words) - 1) + ['execute_now'],
                        history=c1_hist,
                        category=f'{dom2}:continuation',
                        template_id='harden_execute_prev_c2',
                        synthetic=True,
                        provider='train_hardening_ep',
                        domain=dom2,
                        pattern='continuation',
                        trigger_category='multi_clause',
                    ))

    # Train-only device-keyword general-knowledge contrast questions (`conversation`) + 1 noisy copy each.
    for c_idx, q_text in enumerate(_TRAIN_DEVICE_CONVERSATION_CONTRASTS):
        q_words = tokenize_words(q_text)
        if not q_words:
            continue
        q_ck = fuzzy_canonical_command(' '.join(q_words))
        if not q_ck or (q_ck in cluster_owner and cluster_owner[q_ck] != 'train'):
            dropped_aug_collisions += 1
            continue
        cluster_owner.setdefault(q_ck, 'train')
        q_labels = ['wait'] * (len(q_words) - 1) + ['conversation']
        hardening_conv_rows.extend(_make_trigger_rows_from_words(
            trajectory_id=f'harden_conv_{c_idx:03d}',
            turn=f'harden_conv_{c_idx:03d}',
            group_id=f'harden_conv_{c_idx:03d}',
            split='train',
            words=q_words,
            word_labels=q_labels,
            category='conversation:direct',
            template_id=f'harden_conv_{c_idx:03d}',
            synthetic=True,
            provider='train_hardening_conv',
            domain='conversation',
            pattern='direct',
            trigger_category='conversation',
        ))
        aug_conv = _augment_trigger_trajectory(
            q_words,
            q_labels,
            (),
            (),
            gate='conversation',
            rng=hardening_rng,
            config=real_aug_cfg,
            extra_single_confusions=extra_single_confusions,
            extra_multi_confusions=extra_multi_confusions,
        )
        if aug_conv is not None:
            ac_seq, _ = aug_conv
            ac_ck = fuzzy_canonical_command(' '.join(ac_seq.words))
            if ac_seq.words != q_words and ac_ck and (ac_ck not in cluster_owner or cluster_owner[ac_ck] == 'train'):
                cluster_owner.setdefault(ac_ck, 'train')
                hardening_conv_rows.extend(_make_trigger_rows_from_words(
                    trajectory_id=f'harden_conv_aug_{c_idx:03d}',
                    turn=f'harden_conv_aug_{c_idx:03d}',
                    group_id=f'harden_conv_aug_{c_idx:03d}',
                    split='train',
                    words=ac_seq.words,
                    word_labels=ac_seq.word_labels,
                    modifiable_indices=ac_seq.modifiable_indices,
                    category='conversation:direct',
                    template_id=f'harden_conv_aug_{c_idx:03d}',
                    synthetic=True,
                    provider='train_hardening_conv',
                    domain='conversation',
                    pattern='direct',
                    trigger_category='conversation',
                ))

    # 4. Generate cluster-routed targeted core trigger rows across train/val/test.
    core_rows, core_dropped_aug = _targeted_trigger_rows(
        cluster_owner=cluster_owner,
        val_frac=val_frac,
        test_frac=test_frac,
        seed=seed,
        aug_copies=real_aug_copies,
    )
    dropped_aug_collisions += core_dropped_aug

    # 5. Load & scrub legacy base trigger splits trajectory-atomically (`test` > `val` > `train`), read-only on disk.
    base_rows: list[dict[str, Any]] = []
    scrubbed_weather = 0
    scrubbed_smarthome = 0
    scrubbed_legacy_collisions = 0
    scrubbed_turns: set[str] = set()
    kept_legacy_trajs: list[tuple[str, str, list[dict[str, Any]]]] = []

    if base_trigger_dir is not None and base_trigger_dir.is_dir():
        for sp in ('test', 'val', 'train'):
            sp_path = base_trigger_dir / f'{sp}.jsonl'
            if not sp_path.is_file():
                continue
            by_traj: dict[str, list[dict[str, Any]]] = {}
            for row_idx, row in enumerate(read_jsonl(sp_path)):
                traj_id = str(row.get('trajectory_id') or '').strip() or f'legacy_{sp}_row_{row_idx}'
                by_traj.setdefault(traj_id, []).append(row)

            for traj_id, traj_rows in by_traj.items():
                traj_rows.sort(key=lambda r: int(r.get('word_index', 0)))
                turn_val = str(traj_rows[-1].get('turn') or '').strip()
                conv_texts = [
                    str(r.get('utterance') or r.get('state') or '')
                    for r in traj_rows
                    if r.get('gate') == 'conversation'
                ]
                if any(_LEGACY_SMARTHOME_CONV_RE.search(txt) for txt in conv_texts):
                    if any(_LEGACY_WEATHER_CONV_RE.search(txt) for txt in conv_texts):
                        scrubbed_weather += 1
                    scrubbed_smarthome += 1
                    if turn_val:
                        scrubbed_turns.add(turn_val)
                    continue

                last_row = traj_rows[-1]
                active_utt = _extract_active_utterance(str(last_row.get('state') or last_row.get('utterance') or ''))
                ck = fuzzy_canonical_command(active_utt)
                if not ck or (ck in cluster_owner and cluster_owner[ck] != sp):
                    scrubbed_legacy_collisions += 1
                    if turn_val:
                        scrubbed_turns.add(turn_val)
                    continue
                if turn_val and turn_val in scrubbed_turns:
                    scrubbed_legacy_collisions += 1
                    continue

                cluster_owner.setdefault(ck, sp)
                kept_legacy_trajs.append((sp, traj_id, traj_rows))

        # Second pass: drop any continuation trajectory whose sibling clause share-turn was scrubbed later.
        for sp, traj_id, traj_rows in kept_legacy_trajs:
            last_row = traj_rows[-1]
            turn_val = str(last_row.get('turn') or '').strip()
            if turn_val and turn_val in scrubbed_turns:
                scrubbed_legacy_collisions += 1
                continue

            active_utt = _extract_active_utterance(str(last_row.get('state') or last_row.get('utterance') or ''))
            legacy_cat = str(last_row.get('category') or '')
            raw_dom = str(last_row.get('domain') or '').strip()
            raw_pat = str(last_row.get('pattern') or '').strip()
            if raw_dom in DOMAINS and raw_pat in PATTERNS:
                dom, pat = raw_dom, raw_pat
            else:
                has_hist = bool(last_row.get('has_history')) or (_CONT_MARKER in str(last_row.get('state') or ''))
                dom, pat = categorize_episode(
                    active_utt,
                    history=(('prev',) if has_hist else ()),
                    expected_gate=str(last_row.get('gate') or ''),
                    family=legacy_cat,
                )
            eff_cat = f'{dom}:{pat}'
            trig_cat = str(last_row.get('trigger_category') or legacy_cat or '')
            for r in traj_rows:
                stamped = dict(r)
                stamped['trajectory_id'] = str(r.get('trajectory_id') or '').strip() or traj_id
                stamped['split'] = sp
                stamped['domain'] = dom
                stamped['pattern'] = pat
                stamped['category'] = eff_cat
                if trig_cat:
                    stamped['trigger_category'] = trig_cat
                base_rows.append(stamped)

    # 6. Merge all streams and verify zero cross-split fuzzy, ID, or lineage leakage.
    all_rows = [
        *base_rows,
        *core_rows,
        *curated_rows,
        *aug_rows,
        *hardening_acc_rows,
        *hardening_ep_rows,
        *hardening_conv_rows,
    ]

    trajs_by_split: dict[str, dict[str, list[dict[str, Any]]]] = {sp: {} for sp in VALID_SPLITS}
    for row in all_rows:
        sp = str(row.get('split') or 'train')
        if sp not in trajs_by_split:
            continue
        tid = str(row.get('trajectory_id') or '')
        trajs_by_split[sp].setdefault(tid, []).append(row)

    fuzzy_sets: dict[str, set[str]] = {sp: set() for sp in VALID_SPLITS}
    traj_id_sets: dict[str, set[str]] = {sp: set() for sp in VALID_SPLITS}
    group_id_sets: dict[str, set[str]] = {sp: set() for sp in VALID_SPLITS}
    turn_sets: dict[str, set[str]] = {sp: set() for sp in VALID_SPLITS}
    traj_counts: dict[str, int] = {sp: 0 for sp in VALID_SPLITS}
    by_gate: dict[str, dict[str, int]] = {sp: {} for sp in VALID_SPLITS}
    by_domain_pattern: dict[str, dict[str, int]] = {sp: {} for sp in VALID_SPLITS}
    by_domain: dict[str, dict[str, int]] = {sp: {} for sp in VALID_SPLITS}
    by_pattern: dict[str, dict[str, int]] = {sp: {} for sp in VALID_SPLITS}

    for sp in VALID_SPLITS:
        gate_c: Counter[str] = Counter()
        dp_c: Counter[str] = Counter()
        dom_c: Counter[str] = Counter()
        pat_c: Counter[str] = Counter()
        for tid, trows in trajs_by_split[sp].items():
            trows.sort(key=lambda r: int(r.get('word_index', 0)))
            traj_counts[sp] += 1
            if tid:
                traj_id_sets[sp].add(tid)
            last_r = trows[-1]
            gid = str(last_r.get('group_id') or '').strip()
            if gid:
                group_id_sets[sp].add(gid)
            turn_v = str(last_r.get('turn') or '').strip()
            if turn_v:
                turn_sets[sp].add(turn_v)
            active_utt = _extract_active_utterance(str(last_r.get('state') or last_r.get('utterance') or ''))
            ck = fuzzy_canonical_command(active_utt)
            if ck:
                fuzzy_sets[sp].add(ck)

            dom = str(last_r.get('domain') or 'conversation')
            pat = str(last_r.get('pattern') or 'direct')
            dp_c[f'{dom}:{pat}'] += 1
            dom_c[dom] += 1
            pat_c[pat] += 1
            for r in trows:
                gate_c[str(r.get('gate') or '')] += 1

        by_gate[sp] = dict(sorted(gate_c.items()))
        by_domain_pattern[sp] = dict(sorted(dp_c.items()))
        by_domain[sp] = dict(sorted(dom_c.items()))
        by_pattern[sp] = dict(sorted(pat_c.items()))

    leak_details: list[dict[str, Any]] = []
    post_build_fuzzy_collisions = 0
    id_collisions = 0
    lineage_collisions = 0

    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        f_ov = sorted(fuzzy_sets[a] & fuzzy_sets[b])
        if f_ov:
            post_build_fuzzy_collisions += len(f_ov)
            leak_details.append({'type': 'fuzzy', 'pair': f'{a}-{b}', 'count': len(f_ov), 'samples': f_ov[:10]})
        for id_name, id_sets in (('trajectory_id', traj_id_sets), ('group_id', group_id_sets), ('turn', turn_sets)):
            id_ov = sorted(id_sets[a] & id_sets[b])
            if id_ov:
                id_collisions += len(id_ov)
                leak_details.append({'type': id_name, 'pair': f'{a}-{b}', 'count': len(id_ov), 'samples': id_ov[:10]})

    for tid, sps in real_id_splits.items():
        if len(sps) > 1:
            lineage_collisions += 1
            leak_details.append({'type': 'turn_id', 'turn_id': tid, 'splits': sorted(sps)})
    for child_tid, parent_tid, child_sp in aug_lineage:
        parent_sp = real_turn_splits.get(parent_tid)
        if parent_sp and parent_sp != child_sp:
            lineage_collisions += 1
            leak_details.append({
                'type': 'lineage',
                'turn_id': child_tid,
                'parent_turn_id': parent_tid,
                'child_split': child_sp,
                'parent_split': parent_sp,
            })

    leakage_ok = (post_build_fuzzy_collisions == 0) and (id_collisions == 0) and (lineage_collisions == 0)
    leakage_check: dict[str, Any] = {
        'passed': leakage_ok,
        'fuzzy_collisions': post_build_fuzzy_collisions,
        'id_collisions': id_collisions,
        'lineage_collisions': lineage_collisions,
        'details': leak_details[:50],
    }

    counts = _write_split_files(out_dir, all_rows)
    report: dict[str, Any] = {
        'base_rows': len(base_rows),
        'scrubbed_legacy_weather_conv': scrubbed_weather,
        'scrubbed_legacy_smarthome_conv': scrubbed_smarthome,
        'scrubbed_legacy_collisions': scrubbed_legacy_collisions,
        'dropped_aug_collisions': dropped_aug_collisions,
        'dropped_llm_collisions': dropped_llm_collisions,
        'core_targeted_rows': len(core_rows),
        'curated_real_rows': len(curated_rows),
        'augmented_rows': len(aug_rows),
        'train_hardening_accidental_rows': len(hardening_acc_rows),
        'train_hardening_execute_prev_rows': len(hardening_ep_rows),
        'train_hardening_conversation_rows': len(hardening_conv_rows),
        'mined_stt_confusions_count': len(extra_single_confusions or {}) + len(extra_multi_confusions or {}),
        'train_rows': counts.get('train', 0),
        'val_rows': counts.get('val', 0),
        'test_rows': counts.get('test', 0),
        'total_rows': len(all_rows),
        'trajectories': traj_counts,
        'by_gate': by_gate,
        'by_domain_pattern': by_domain_pattern,
        'by_domain': by_domain,
        'by_pattern': by_pattern,
        'post_build_fuzzy_collisions': post_build_fuzzy_collisions,
        'leakage_ok': leakage_ok,
        'leakage_check': leakage_check,
    }
    (out_dir / 'trigger_dataset_report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    if fail_on_leakage and not leakage_ok:
        raise ValueError(f'Trigger Gate cross-split leakage detected: {leakage_check}')
    return report


def _write_split_files(out_dir: Path, rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Write combined `dataset.jsonl` plus per-split `{train,val,test}.jsonl` files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / 'dataset.jsonl', rows)
    counts: dict[str, int] = {}
    for split in VALID_SPLITS:
        split_rows = [r for r in rows if r.get('split') == split]
        write_jsonl(out_dir / f'{split}.jsonl', split_rows)
        counts[split] = len(split_rows)
    return counts


def build_all_pipeline_datasets(
    *,
    output_dir: Path = PIPELINE_DATA_DIR,
    n_train_homes: int = 16,
    n_val_homes: int = 4,
    n_test_homes: int = 4,
    seed: int = SEED,
) -> dict[str, Any]:
    """Generate, round-trip verify, validate, and write all 3-stage pipeline datasets + golden_real."""
    shared_dir = output_dir / 'shared'
    trigger_dir = output_dir / 'trigger'
    entity_dir = output_dir / 'entity'
    action_dir = output_dir / 'action'
    golden_dir = output_dir / 'golden_real'

    # 1. Load real catalog and build split-disjoint synthetic catalogs.
    real_catalog = load_real_catalog()
    synth_catalogs = generate_synthetic_homes(
        n_train=n_train_homes,
        n_val=n_val_homes,
        n_test=n_test_homes,
        seed=seed,
    )
    flat_catalogs: dict[str, dict[str, Any]] = {real_catalog.catalog_id: real_catalog.to_dict()}
    for split in VALID_SPLITS:
        for cat in synth_catalogs[split]:
            flat_catalogs[cat.catalog_id] = cat.to_dict()

    shared_dir.mkdir(parents=True, exist_ok=True)
    (shared_dir / 'catalogs.json').write_text(json.dumps(flat_catalogs, indent=2), encoding='utf-8')

    # 2. Extract and strictly quarantine golden_real eval set.
    golden = extract_golden_real(real_catalog, seed=seed)
    golden_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(golden_dir / 'turns.jsonl', golden['turns'])
    write_jsonl(golden_dir / 'trigger.jsonl', golden['trigger'])
    write_jsonl(golden_dir / 'entity.jsonl', golden['entity'])
    write_jsonl(golden_dir / 'action.jsonl', golden['action'])

    # 3. Load and leak-free split Teacher synthetic commands BEFORE expansion/augmentation.
    teacher_by_split = _load_split_teacher_commands(
        real_catalog,
        golden['quarantined_turns'],
        golden['quarantined_texts'],
        seed=seed,
    )

    # 4. Build all 3 stage datasets.
    trigger_rows = build_trigger_dataset(
        real_catalog,
        synth_catalogs,
        teacher_by_split,
        quarantined_texts=golden['quarantined_texts'],
        seed=seed,
    )
    entity_rows = build_entity_dataset(
        real_catalog,
        synth_catalogs,
        teacher_by_split,
        quarantined_texts=golden['quarantined_texts'],
        seed=seed,
    )
    action_rows, build_rt_failures = build_action_dataset(
        real_catalog,
        synth_catalogs,
        teacher_by_split,
        quarantined_texts=golden['quarantined_texts'],
        seed=seed,
    )

    # 5. Write split JSONL files.
    trig_counts = _write_split_files(trigger_dir, trigger_rows)
    ent_counts = _write_split_files(entity_dir, entity_rows)
    act_counts = _write_split_files(action_dir, action_rows)

    # 6. Validate all 3 datasets (including 100% Stage 3 round-trip check & golden_real zero-leakage check).
    trig_report: ValidationReport = validate_dataset(
        trigger_rows,
        task='trigger',
        check_catalog_isolation=False,
        max_text_overlap_rate=0.05,
        golden_real_turns=golden['quarantined_turns'],
        golden_real_texts=golden['quarantined_texts'],
    )
    ent_report: ValidationReport = validate_dataset(
        entity_rows,
        task='entity',
        check_catalog_isolation=True,
        max_text_overlap_rate=0.05,
        catalogs=flat_catalogs,
        golden_real_turns=golden['quarantined_turns'],
        golden_real_texts=golden['quarantined_texts'],
    )
    act_report: ValidationReport = validate_dataset(
        action_rows,
        task='action',
        check_catalog_isolation=True,
        max_text_overlap_rate=0.05,
        catalogs=flat_catalogs,
        roundtrip_verify=True,
        golden_real_turns=golden['quarantined_turns'],
        golden_real_texts=golden['quarantined_texts'],
    )

    summary = {
        'ok': bool(trig_report.ok and ent_report.ok and act_report.ok and build_rt_failures == 0),
        'catalogs': {
            'total': len(flat_catalogs),
            'real': 1,
            'synth_train': len(synth_catalogs['train']),
            'synth_val': len(synth_catalogs['val']),
            'synth_test': len(synth_catalogs['test']),
        },
        'golden_real': {
            'quarantined_turns': len(golden['quarantined_turns']),
            'quarantined_texts': len(golden['quarantined_texts']),
            'trigger_rows': len(golden['trigger']),
            'entity_rows': len(golden['entity']),
            'action_rows': len(golden['action']),
        },
        'counts': {
            'trigger': trig_counts,
            'entity': ent_counts,
            'action': act_counts,
        },
        'action_build_roundtrip_dropped': build_rt_failures,
        'reports': {
            'trigger': trig_report.to_dict(),
            'entity': ent_report.to_dict(),
            'action': act_report.to_dict(),
        },
    }
    (output_dir / 'validation_report.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


__all__ = [
    'build_action_answers',
    'build_action_dataset',
    'build_all_pipeline_datasets',
    'build_entity_dataset',
    'build_trigger_dataset',
    'extract_golden_real',
]
