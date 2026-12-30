"""Authoritative fuzzy command canonicalizer, 2-axis episode categorizer, and cluster split helpers.

Pure Python stdlib only so `ettin_contract` remains deployable on standalone runtimes
without numpy, torch, openvino, or `ettin` installed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import re
from typing import Any

VALID_SPLITS: tuple[str, ...] = ('train', 'val', 'test')

DOMAINS: tuple[str, ...] = (
    'light',
    'media',
    'weather',
    'timer',
    'vacuum',
    'humidifier',
    'scene',
    'auto_lights',
    'camera',
    'multi_domain',
    'conversation',
)

PATTERNS: tuple[str, ...] = (
    'direct',
    'relative',
    'conditional',
    'compound',
    'status',
    'continuation',
    'active_only',
    'media_query',
    'forecast',
)

_CONTRACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bwhat['’]s\b", re.IGNORECASE), 'what is'),
    (re.compile(r"\bwhats\b", re.IGNORECASE), 'what is'),
    (re.compile(r"\bwhere['’]s\b", re.IGNORECASE), 'where is'),
    (re.compile(r"\bwho['’]s\b", re.IGNORECASE), 'who is'),
    (re.compile(r"\bhow['’]s\b", re.IGNORECASE), 'how is'),
    (re.compile(r"\bit['’]s\b", re.IGNORECASE), 'it is'),
    (re.compile(r"\bthat['’]s\b", re.IGNORECASE), 'that is'),
    (re.compile(r"\bthere['’]s\b", re.IGNORECASE), 'there is'),
    (re.compile(r"\bi['’]m\b", re.IGNORECASE), 'i am'),
    (re.compile(r"\byou['’]re\b", re.IGNORECASE), 'you are'),
    (re.compile(r"\bwe['’]re\b", re.IGNORECASE), 'we are'),
    (re.compile(r"\bthey['’]re\b", re.IGNORECASE), 'they are'),
    (re.compile(r"\bwhat['’]ll\b", re.IGNORECASE), 'what will'),
    (re.compile(r"\bit['’]ll\b", re.IGNORECASE), 'it will'),
    (re.compile(r"\bthat['’]ll\b", re.IGNORECASE), 'that will'),
    (re.compile(r"\bdon['’]t\b", re.IGNORECASE), 'do not'),
    (re.compile(r"\bdoesn['’]t\b", re.IGNORECASE), 'does not'),
    (re.compile(r"\bdidn['’]t\b", re.IGNORECASE), 'did not'),
    (re.compile(r"\bcan['’]t\b", re.IGNORECASE), 'cannot'),
    (re.compile(r"\bwon['’]t\b", re.IGNORECASE), 'will not'),
    (re.compile(r"\bisn['’]t\b", re.IGNORECASE), 'is not'),
    (re.compile(r"\baren['’]t\b", re.IGNORECASE), 'are not'),
    (re.compile(r"\bwasn['’]t\b", re.IGNORECASE), 'was not'),
    (re.compile(r"\bweren['’]t\b", re.IGNORECASE), 'were not'),
    (re.compile(r"\blet['’]s\b", re.IGNORECASE), 'let us'),
)

_HUNDRED_PCT_RE = re.compile(r'\b(?:a|one)\s+hundred\s*(?:%(?!\w)|percent\b)', re.IGNORECASE)
_NUM_PERCENT_RE = re.compile(r'\b(\d+)\s*(?:%(?!\w)|percent\b)', re.IGNORECASE)
_APOSTROPHE_RE = re.compile(r"['’]")
_NON_ALNUM_RE = re.compile(r'[^\w\s]')
_SPACE_RE = re.compile(r'\s+')
_DIGIT_RUN_RE = re.compile(r'\d+')

_LEADING_WRAPPERS: tuple[str, ...] = (
    'hey assistant',
    'ok assistant',
    'okay assistant',
    'hi assistant',
    'hello assistant',
    'hey computer',
    'ok computer',
    'okay computer',
    'could you please',
    'can you please',
    'would you please',
    'will you please',
    'could you',
    'can you',
    'would you',
    'will you',
    'go ahead and',
    'assistant',
    'computer',
    'hey',
    'hi',
    'hello',
    'ok',
    'okay',
    'uh',
    'um',
    'actually',
    'so',
    'wait',
    'please',
    'just',
)

_TRAILING_WRAPPERS: tuple[str, ...] = (
    'thank you very much',
    'thank you',
    'thanks',
    'real quick',
    'for me',
    'please',
    'assistant',
    'computer',
)

_DROP_TOKENS: frozenset[str] = frozenset({
    'the', 'a', 'an',
    'uh', 'um',
    'assistant', 'computer',
})

_DOMAIN_FROM_PREFIX: tuple[tuple[str, str], ...] = (
    ('light.', 'light'),
    ('area_lights.', 'light'),
    ('all_lights', 'light'),
    ('media_player.', 'media'),
    ('weather.', 'weather'),
    ('harness.timer', 'timer'),
    ('timer.', 'timer'),
    ('vacuum.', 'vacuum'),
    ('humidifier.', 'humidifier'),
    ('scene.', 'scene'),
    ('auto_lights.', 'auto_lights'),
    ('automation.', 'auto_lights'),
    ('domain.automation', 'auto_lights'),
    ('camera.', 'camera'),
)

_FAMILY_DOMAIN_MAP: dict[str, str] = {
    'direct_light': 'light',
    'area_filter_action': 'light',
    'direct_media': 'media',
    'media_query': 'media',
    'weather_answer': 'weather',
    'direct_timer': 'timer',
    'direct_vacuum': 'vacuum',
    'direct_humidifier': 'humidifier',
    'direct_scene': 'scene',
    'direct_auto_lights': 'auto_lights',
    'direct_camera': 'camera',
    'camera_status': 'camera',
    'camera_compound': 'multi_domain',
    'multi_entity_compound': 'multi_domain',
    'mixed_speak_set': 'multi_domain',
}

_ACTIVE_ONLY_RE = re.compile(
    r'\b(currently on|that are on|that is on|active lights|lights that are on|already on|ones that are on)\b',
    re.IGNORECASE,
)
_FORECAST_RE = re.compile(
    r'\b(forecast|tomorrow|tonight|this weekend|next week|next few days|in \d+ hours?|in an? hour|'
    r'later today|high|low|will it|going to rain|going to snow|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b',
    re.IGNORECASE,
)
_MEDIA_QUERY_RE = re.compile(
    r'\b(play|watch|listen|search|look up|pull up|put on|youtube|spotify)\b',
    re.IGNORECASE,
)
_CONDITIONAL_RE = re.compile(
    r'\b(if|unless|except|but not|only if|when the|same color as|same as|mirrors)\b',
    re.IGNORECASE,
)
_COMPOUND_RE = re.compile(
    r'\b(and then|and also|,\s*and\s+(?:turn|set|make|dim|open|play|clean|pause|mute|start|stop|check))\b',
    re.IGNORECASE,
)
_RELATIVE_RE = re.compile(
    r'\b(brighter|dimmer|warmer|cooler|louder|quieter|softer|higher|lower|more|less|'
    r'turn up|turn down|bump up|bump down|extend|shorten|add \d+)\b',
    re.IGNORECASE,
)
_STATUS_PREFIX_RE = re.compile(
    r'^\s*(?:what|whats|what is|what are|is|are|how|check|tell me|status)\b',
    re.IGNORECASE,
)

_TV_LIGHT_RE = re.compile(r'\btv\s+(?:light|lights|lamp|bias|strip)\b', re.IGNORECASE)
_LIGHT_KW_RE = re.compile(
    r'\b(light|lights|lamp|lamps|bulb|bulbs|brightness|dim|brighter|dimmer|color|kelvin|warm|cool|'
    r'daylight|candlelight|spotlight|spotlights|chandelier|sconce|sconces|closet|ceiling|ring)\b',
    re.IGNORECASE,
)
_MEDIA_KW_RE = re.compile(
    r'\b(tv|television|spotify|youtube|netflix|music|song|songs|track|playlist|podcast|video|'
    r'volume|mute|unmute|pause|resume|play|watch|listen|speaker|soundbar|roku|apple tv|hdmi)\b',
    re.IGNORECASE,
)
_WEATHER_KW_RE = re.compile(
    r'\b(weather|temperature|temp|forecast|rain|raining|snow|snowing|wind|uv|cloudy|sunny|degrees|'
    r'umbrella|hot outside|cold outside|outside temperature)\b',
    re.IGNORECASE,
)
_TIMER_KW_RE = re.compile(r'\b(timer|timers|countdown|alarm)\b', re.IGNORECASE)
_VACUUM_KW_RE = re.compile(r'\b(vacuum|roomba|sweep|mop|dock|return to base)\b', re.IGNORECASE)
_HUMIDIFIER_KW_RE = re.compile(r'\b(humidifier|mist|target humidity|humidity level)\b', re.IGNORECASE)
_SCENE_KW_RE = re.compile(
    r"\b(scene|i['’]?m home|im home|i am home|goodnight|good night|good morning|movie time|movie mode|bedtime|leaving)\b",
    re.IGNORECASE,
)
_AUTO_LIGHTS_KW_RE = re.compile(
    r'\b(auto lights|automatic lights|auto light|motion lights|motion sensor|automation)\b',
    re.IGNORECASE,
)
_CAMERA_KW_RE = re.compile(
    r'\b(camera|security camera|privacy mode|lens mask)\b',
    re.IGNORECASE,
)
_CAMERA_PAUSE_RE = re.compile(
    r'\b(?:'
    r'(?:pause|resume|unpause)\s+(?:[\w\'’-]+\s+){0,4}camera'
    r'|camera\s+(?:is\s+)?(?:pause|paused|resume|resumed|unpause|unpaused)'
    r'|privacy\s+mode'
    r')\b',
    re.IGNORECASE,
)
_CAMERA_ACTION_VERB_RE = re.compile(
    r'\b(?:pause|paused|resume|resumed|unpause|unpaused)\b',
    re.IGNORECASE,
)


def fuzzy_canonical_command(text: str) -> str:
    """Canonicalize a voice command for cross-split fuzzy clustering and leakage detection.

    Expands common contractions, normalizes percentage forms, strips punctuation,
    iteratively removes leading/trailing wake & polite wrappers, and drops articles
    (`the`, `a`, `an`), wake tokens, and filler words (`uh`, `um`).
    """
    raw = (text or '').strip()
    if not raw:
        return ''

    cleaned = raw.lower()
    for pat, repl in _CONTRACTION_PATTERNS:
        cleaned = pat.sub(repl, cleaned)
    cleaned = _HUNDRED_PCT_RE.sub('100', cleaned)
    cleaned = _NUM_PERCENT_RE.sub(r'\1', cleaned)
    cleaned = _APOSTROPHE_RE.sub('', cleaned)
    cleaned = _NON_ALNUM_RE.sub(' ', cleaned)
    base = _SPACE_RE.sub(' ', cleaned).strip()
    if not base:
        return ''

    cur = base
    changed = True
    while changed and cur:
        changed = False
        for prefix in _LEADING_WRAPPERS:
            if cur == prefix:
                cur = ''
                changed = True
                break
            if cur.startswith(prefix + ' '):
                cur = cur[len(prefix) + 1:].strip()
                changed = True
                break
        if not cur:
            break
        for suffix in _TRAILING_WRAPPERS:
            if cur == suffix:
                cur = ''
                changed = True
                break
            if cur.endswith(' ' + suffix):
                cur = cur[:-len(suffix) - 1].strip()
                changed = True
                break

    tokens = [tok for tok in cur.split() if tok not in _DROP_TOKENS]
    return ' '.join(tokens) if tokens else base


def skeleton_cluster_key(text: str) -> str:
    """Group numeric variants and repeated-word glitches into one coarse split cluster key.

    Extends `fuzzy_canonical_command` by collapsing consecutive duplicate words
    (e.g. `"warmer warmer warmer"` -> `"warmer"`) and replacing digit runs with `<num>`.
    """
    canon = fuzzy_canonical_command(text)
    if not canon:
        return ''
    dedup: list[str] = []
    for tok in canon.split():
        if not dedup or dedup[-1] != tok:
            dedup.append(tok)
    return _DIGIT_RUN_RE.sub('<num>', ' '.join(dedup))


def _entity_to_domain(entity_id: str) -> str | None:
    eid = (entity_id or '').strip().lower()
    if not eid:
        return None
    for prefix, dom in _DOMAIN_FROM_PREFIX:
        if eid.startswith(prefix):
            return dom
    # Bare area_id entities (AreaLightsEntity) contain no '.' separator.
    if '.' not in eid and eid not in ('none', '__none__'):
        return 'light'
    return None


def _infer_domain(
    command: str,
    *,
    oracle_steps: Sequence[Mapping[str, Any]] = (),
    expected_states: Mapping[str, Any] | None = None,
    family: str = '',
    expected_gate: str = '',
    capability_tag: str = '',
) -> str:
    # 1. Exact entity-ID provenance from oracle_steps and expected_states.
    domains: set[str] = set()
    ops: list[str] = []
    for st in oracle_steps or ():
        if isinstance(st, Mapping):
            op = str(st.get('op') or '').strip()
            eid = str(st.get('entity_id') or '').strip()
        else:
            op = str(getattr(st, 'op', '') or '').strip()
            eid = str(getattr(st, 'entity_id', '') or '').strip()
        if op:
            ops.append(op)
        if eid:
            dom = _entity_to_domain(eid)
            if dom:
                domains.add(dom)

    if isinstance(expected_states, Mapping):
        for eid in expected_states:
            dom = _entity_to_domain(str(eid))
            if dom:
                domains.add(dom)

    if len(domains) > 1:
        return 'multi_domain'
    if len(domains) == 1:
        return next(iter(domains))

    # 2. Pure conversational turns (`ops == ['answer']` or `expected_gate == 'conversation'`).
    if ops == ['answer'] or (expected_gate == 'conversation' and not domains):
        return 'conversation'

    # 3. Family / capability_tag hints when no entity IDs are present (e.g., rejected/gap turns).
    fam_low = (family or '').strip().lower()
    cap_low = (capability_tag or '').strip().lower()
    if fam_low in _FAMILY_DOMAIN_MAP:
        mapped = _FAMILY_DOMAIN_MAP[fam_low]
        if mapped != 'multi_domain':
            return mapped
    else:
        for hint in (cap_low, fam_low):
            if hint.startswith('light') or 'arealight' in hint or 'alllight' in hint:
                return 'light'
            if hint.startswith('media'):
                return 'media'
            if hint.startswith('weather'):
                return 'weather'
            if hint.startswith('timer'):
                return 'timer'
            if hint.startswith('vacuum'):
                return 'vacuum'
            if hint.startswith('humidifier'):
                return 'humidifier'
            if hint.startswith('scene'):
                return 'scene'
            if hint.startswith('auto_lights') or hint.startswith('automation'):
                return 'auto_lights'
            if hint.startswith('camera'):
                return 'camera'

    # 4. Keyword fallback over utterance text.
    cmd = (command or '').strip()
    if not cmd:
        return 'conversation'

    text_domains: set[str] = set()
    cmd_no_tv_light = _TV_LIGHT_RE.sub(' ', cmd)
    cmd_for_media = _CAMERA_PAUSE_RE.sub(' ', cmd_no_tv_light)
    if _CAMERA_KW_RE.search(cmd):
        cmd_for_media = _CAMERA_ACTION_VERB_RE.sub(' ', cmd_for_media)
    if _SCENE_KW_RE.search(cmd):
        text_domains.add('scene')
    if _LIGHT_KW_RE.search(cmd):
        text_domains.add('light')
    if _MEDIA_KW_RE.search(cmd_for_media):
        text_domains.add('media')
    if _WEATHER_KW_RE.search(cmd):
        text_domains.add('weather')
    if _TIMER_KW_RE.search(cmd):
        text_domains.add('timer')
    if _VACUUM_KW_RE.search(cmd):
        text_domains.add('vacuum')
    if _HUMIDIFIER_KW_RE.search(cmd):
        text_domains.add('humidifier')
    if _AUTO_LIGHTS_KW_RE.search(cmd):
        text_domains.add('auto_lights')
    if _CAMERA_KW_RE.search(cmd):
        text_domains.add('camera')

    if len(text_domains) > 1:
        # "I'm home" / "goodnight" scenes shouldn't become multi_domain unless non-scene action is also present.
        if text_domains == {'scene', 'light'} and re.search(r"\b(i['’]?m home|im home|i am home)\b", cmd, re.IGNORECASE):
            return 'scene'
        return 'multi_domain'
    if len(text_domains) == 1:
        return next(iter(text_domains))

    if fam_low in ('multi_entity_compound', 'mixed_speak_set', 'camera_compound'):
        return 'multi_domain'
    return 'conversation'


def categorize_episode(
    command: str,
    *,
    history: Sequence[Any] = (),
    oracle_steps: Sequence[Mapping[str, Any] | Any] = (),
    expected_states: Mapping[str, Any] | None = None,
    family: str = '',
    expected_gate: str = '',
    error_type: str = '',
    capability_tag: str = '',
    premature_prefix: str = '',
) -> tuple[str, str]:
    """Deterministically tag an episode with `(domain, pattern)` across 11 domains x 9 patterns."""
    del error_type, premature_prefix  # Accepted for record compatibility; pattern uses command/history/oracle.
    domain = _infer_domain(
        command,
        oracle_steps=oracle_steps,
        expected_states=expected_states,
        family=family,
        expected_gate=expected_gate,
        capability_tag=capability_tag,
    )

    # Extract normalized step metadata.
    ops: list[str] = []
    get_entities: set[str] = set()
    set_entities: set[str] = set()
    action_entities: set[str] = set()
    has_active_only_pt = False
    has_media_query_pt = False
    has_relative_step_pt = False
    has_hourly_or_daily = False

    for st in oracle_steps or ():
        if isinstance(st, Mapping):
            op = str(st.get('op') or '').strip()
            eid = str(st.get('entity_id') or '').strip()
            pt = st.get('property_targets') if isinstance(st.get('property_targets'), Mapping) else {}
        else:
            op = str(getattr(st, 'op', '') or '').strip()
            eid = str(getattr(st, 'entity_id', '') or '').strip()
            raw_pt = getattr(st, 'property_targets', None)
            pt = raw_pt if isinstance(raw_pt, Mapping) else {}

        if op:
            ops.append(op)
        if op == 'get_state' and eid:
            get_entities.add(eid)
        if op == 'set_state' and eid:
            set_entities.add(eid)
        if op in ('set_state', 'speak_state') and eid:
            action_entities.add(eid)
        if eid.startswith('weather.') and (eid.endswith('_hourly') or eid.endswith('_daily')):
            has_hourly_or_daily = True

        if pt.get('include_active_only'):
            has_active_only_pt = True
        if pt.get('include_media_query') or 'media_query' in pt or 'media_action' in pt:
            has_media_query_pt = True
        if any(
            k.endswith('_step') and pt.get(k)
            for k in pt
        ) or pt.get('action') in ('extend', 'shorten'):
            has_relative_step_pt = True

    cmd = (command or '').strip()
    fam_low = (family or '').strip().lower()

    # 1. Continuation
    if history or fam_low == 'continuation':
        return domain, 'continuation'

    # 2. Active-only filter
    if has_active_only_pt or _ACTIVE_ONLY_RE.search(cmd):
        return domain, 'active_only'

    # 3. Weather forecast
    if domain == 'weather' and (
        has_hourly_or_daily
        or _FORECAST_RE.search(cmd)
        or ('get_state' in ops and 'answer' in ops)
    ):
        return domain, 'forecast'

    # 4. Media query
    if domain in ('media', 'multi_domain') and (
        has_media_query_pt
        or fam_low == 'media_query'
        or _MEDIA_QUERY_RE.search(cmd)
    ):
        return domain, 'media_query'

    # 5. Conditional
    if (
        fam_low in ('conditional_true', 'conditional_false', 'cross_entity_match')
        or _CONDITIONAL_RE.search(cmd)
        or (get_entities and set_entities and bool(get_entities - set_entities))
    ):
        return domain, 'conditional'

    # 6. Compound
    if (
        fam_low in ('multi_entity_compound', 'mixed_speak_set', 'camera_compound')
        or ops.count('set_state') >= 2
        or ('set_state' in ops and 'speak_state' in ops)
        or len(action_entities) >= 2
        or _COMPOUND_RE.search(cmd)
    ):
        return domain, 'compound'

    # 7. Relative adjustment
    if (
        fam_low == 'relative_get_then_set'
        or has_relative_step_pt
        or (get_entities and set_entities and bool(get_entities & set_entities))
        or _RELATIVE_RE.search(cmd)
    ):
        return domain, 'relative'

    # 8. Status query (skip for conversation so trivia stays 'direct')
    if domain != 'conversation' and (
        'speak_state' in ops
        or ('get_state' in ops and 'answer' in ops)
        or fam_low in ('speak_state', 'weather_answer')
        or _STATUS_PREFIX_RE.search(cmd)
        or cmd.endswith('?')
    ):
        return domain, 'status'

    # 9. Direct fallback
    return domain, 'direct'


def categorize_record(rec: Mapping[str, Any]) -> tuple[str, str]:
    """Convenience wrapper extracting fields from a JSONL verdict/curated record."""
    return categorize_episode(
        str(rec.get('command') or rec.get('transcript') or ''),
        history=rec.get('history') or (),
        oracle_steps=rec.get('oracle_steps') or (),
        expected_states=rec.get('expected_states') if isinstance(rec.get('expected_states'), Mapping) else None,
        family=str(rec.get('family') or ''),
        expected_gate=str(rec.get('expected_gate') or ''),
        error_type=str(rec.get('error_type') or ''),
        capability_tag=str(rec.get('capability_tag') or ''),
        premature_prefix=str(rec.get('premature_prefix') or ''),
    )


def cluster_owner_split(
    cluster_key: str,
    *,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    seed: int = 42,
    known_splits: Mapping[str, str] | None = None,
) -> str:
    """Return the split owning `cluster_key`, consulting `known_splits` first else deterministic hash bucketing."""
    if known_splits and cluster_key in known_splits:
        sp = str(known_splits[cluster_key]).strip().lower()
        return 'test' if sp == 'golden_real' else sp

    digest = hashlib.sha256(f'{seed}:{cluster_key}'.encode('utf-8')).digest()
    u = int.from_bytes(digest[:8], 'big') / float(1 << 64)
    tf = max(0.0, float(test_frac))
    vf = max(0.0, float(val_frac))
    if u < tf:
        return 'test'
    if u < tf + vf:
        return 'val'
    return 'train'


__all__ = [
    'DOMAINS',
    'PATTERNS',
    'VALID_SPLITS',
    'categorize_episode',
    'categorize_record',
    'cluster_owner_split',
    'fuzzy_canonical_command',
    'skeleton_cluster_key',
]
