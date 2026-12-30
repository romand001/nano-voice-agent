"""Shared types, protocols, context formatting/pinning, cache invalidation, and model-dir resolution."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from nano_voice_agent.entities.entity import Entity, EntityData, JsonChoices
from nano_voice_agent.runtime.trigger.action_packing import normalize_action_questions
from nano_voice_agent.runtime.trigger.types import infer_entity_kind, resolve_stage_model_dir
from nano_voice_agent.runtime.registry import resolve_active_model_dir
from nano_voice_agent.runtime.types import SystemOneResponse

AGENTIC_OPS: tuple[str, ...] = ('stop', 'answer', 'get_state', 'set_state', 'speak_state')
AGENTIC_MAX_TOKENS = 2048
DEFAULT_MAX_STEPS = 8

CONTEXT_MODES: tuple[str, ...] = ('standard', 'compressed')
DEFAULT_CONTEXT_MODE = 'standard'

STEPPER_SPECIAL_TOKENS: tuple[str, ...] = ('<<STOP>>', '<<ANSWER>>', '<<ENT>>')
SET_STATE_SPECIAL_TOKENS: tuple[str, ...] = ('<<Q>>', '<<OPT>>', '<<NOUL>>')
SPEAK_STATE_SPECIAL_TOKENS: tuple[str, ...] = ('<<NOUL>>',)

_COMPRESSED_CHOICE_LABELS: dict[str, str] = {
    'action': 'timer action:',
    'when': 'duration or clock:',
    'hours': 'hours:',
    'minutes': 'minutes:',
    'seconds': 'seconds:',
    'clock_hour': 'clock hour:',
    'clock_minute': 'minutes past the hour:',
    'enabled': 'auto lights:',
    'command': 'vacuum command:',
}

_COMPRESSED_DOMAIN_NAMES: dict[str, str] = {
    'media_player': 'media',
    'automation': 'auto',
    'humidifier': 'humidifier',
    'vacuum': 'vacuum',
    'scene': 'scene',
    'timer': 'timer',
    'camera': 'camera',
}


def normalize_context_mode(mode: str | None) -> str:
    """Validate and normalize an agentic context mode (`'standard'` or `'compressed'`)."""
    raw = (mode or DEFAULT_CONTEXT_MODE).strip().lower()
    if raw not in CONTEXT_MODES:
        raise ValueError(f'Unknown agentic context_mode {mode!r}; expected one of {CONTEXT_MODES}')
    return raw


@dataclass(frozen=True)
class EntityCandidate:
    """One catalog target scored by `StepPlannerModel` with per-op validity masks."""

    entity_id: str
    text: str
    can_get: bool = True
    can_set: bool = True
    can_speak: bool = True


@dataclass(frozen=True)
class StepPrediction:
    """Decoded joint Op x Entity decision from one `StepPlannerModel` forward pass."""

    op: str
    entity_id: str | None = None
    confidence: float = 0.0
    op_probs: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ParamSelectorPrediction:
    """Decoded listwise choice + noul + span answers from `ParamSelectorModel`."""

    response: SystemOneResponse


@dataclass(frozen=True)
class ReadoutSelectorPrediction:
    """Decoded noul-only `speak_*` answers from `ReadoutSelectorModel`."""

    response: SystemOneResponse


class StepPlannerProtocol(Protocol):
    """Runtime interface for the single cross-encoder joint Op x Entity `StepPlanner`."""

    name: str
    model: str

    def predict(
        self,
        context: str,
        candidates: Sequence[EntityCandidate],
        *,
        force_terminal: bool = False,
    ) -> StepPrediction: ...


class ParamSelectorProtocol(Protocol):
    """Runtime interface for the dedicated `set_state` choice + noul + span `ParamSelector` model."""

    name: str
    model: str

    def predict(
        self,
        context: str,
        questions: JsonChoices,
    ) -> ParamSelectorPrediction: ...


class ReadoutSelectorProtocol(Protocol):
    """Runtime interface for the dedicated `speak_state` noul-only `ReadoutSelector` model."""

    name: str
    model: str

    def predict(
        self,
        context: str,
        questions: JsonChoices,
    ) -> ReadoutSelectorPrediction: ...


# Backwards-compatible aliases for pre-Scheme-1 callers.
SetStatePrediction = ParamSelectorPrediction
SpeakStatePrediction = ReadoutSelectorPrediction
JointStepperProtocol = StepPlannerProtocol
SetStateModelProtocol = ParamSelectorProtocol
SpeakStateModelProtocol = ReadoutSelectorProtocol


def stepper_prompt_suffix(context_mode: str = DEFAULT_CONTEXT_MODE) -> str:
    """Return the stepper prompt suffix for `context_mode`."""
    mode = normalize_context_mode(context_mode)
    return 'Act:' if mode == 'compressed' else 'Take your action:'


def set_state_prompt_suffix(entity_name: str, context_mode: str = DEFAULT_CONTEXT_MODE) -> str:
    """Return the `set_state` specialist prompt suffix for `entity_name`."""
    mode = normalize_context_mode(context_mode)
    return f'Set {entity_name}:' if mode == 'compressed' else f'Choose settings to change on {entity_name}:'


def speak_state_prompt_suffix(entity_name: str, context_mode: str = DEFAULT_CONTEXT_MODE) -> str:
    """Return the `speak_state` specialist prompt suffix for `entity_name`."""
    mode = normalize_context_mode(context_mode)
    return f'Speak {entity_name}:' if mode == 'compressed' else f'Choose properties to speak for {entity_name}:'


def format_trace_line(kind: str, body: str, *, context_mode: str = DEFAULT_CONTEXT_MODE) -> str:
    """Format one intra-loop observation, speech, write, or error scratchpad trace line."""
    mode = normalize_context_mode(context_mode)
    cleaned = body.strip()
    if mode == 'compressed':
        prefixes = {'get': 'G:', 'speak': 'S:', 'error': 'E:', 'set': 'W:'}
        prefix = prefixes.get(kind, '')
        return f'{prefix}{cleaned}' if cleaned else prefix.rstrip(':')
    if kind == 'get':
        return f'[get] {cleaned}'
    if kind == 'speak':
        return f'[speak] {cleaned}'
    if kind == 'error':
        return f'[error] {cleaned}'
    return cleaned


def format_agentic_context(
    clause_text: str,
    trace_lines: Sequence[str] = (),
    history: Sequence[Any] = (),
    *,
    prompt_suffix: str | None = None,
    context_mode: str = DEFAULT_CONTEXT_MODE,
) -> str:
    """Build the unified multi-clause + intra-loop prompt context for stepper and specialist queries.

    Standard mode:
        "Make the bedroom lights a little brighter"
        Bedroom lights brightness 50% -> 75%
        "and turn off the kitchen spotlights"
        Take your action:

    Compressed mode:
        H:Make the bedroom lights a little brighter -> Bedroom lights brightness 50% -> 75%
        Q:and turn off the kitchen spotlights
        Act:
    """
    mode = normalize_context_mode(context_mode)
    suffix = stepper_prompt_suffix(mode) if prompt_suffix is None else prompt_suffix
    lines: list[str] = []

    if mode == 'compressed':
        for past in history:
            acts = [a.strip() for a in getattr(past, 'actions', ()) if a and a.strip()]
            text = getattr(past, 'text', '').strip()
            lines.append(f'H:{text} -> {"; ".join(acts)}' if acts else f'H:{text}')
        lines.append(f'Q:{clause_text}')
    else:
        for past in history:
            lines.append(f'"{past.text}"')
            for act in past.actions:
                cleaned = act.strip()
                if cleaned:
                    lines.append(cleaned)
        lines.append(f'"{clause_text}"')

    for entry in trace_lines:
        cleaned = entry.strip()
        if cleaned:
            lines.append(cleaned)
    if suffix:
        lines.append(suffix)
    return '\n'.join(lines)


def split_context_sections(context: str) -> tuple[str, str, str, str]:
    """Split an agentic context into `(history, active_command, trace, prompt_tail)` for priority pinning.

    Locates the active command line (last `Q:` line in compressed mode, or last quoted `"` line in
    standard mode) so prior history is never confused with the active command during truncation.
    """
    stripped = context.strip()
    lines = stripped.splitlines()
    if len(lines) <= 1:
        return '', stripped, '', ''

    tail_line = lines[-1]
    body = lines[:-1]

    # Identify the active command boundary (prefer compressed `Q:` marker, else standard `"` marker).
    cmd_idx = -1
    for idx in range(len(body) - 1, -1, -1):
        if body[idx].startswith('Q:'):
            cmd_idx = idx
            break
    if cmd_idx < 0:
        for idx in range(len(body) - 1, -1, -1):
            if body[idx].startswith('"'):
                cmd_idx = idx
                break
    if cmd_idx < 0:
        cmd_idx = 0

    hist_str = ('\n'.join(body[:cmd_idx]) + '\n') if cmd_idx > 0 else ''
    cmd_str = body[cmd_idx] + '\n'
    trace_lines = body[cmd_idx + 1 :]
    trace_str = '\n'.join(trace_lines)
    tail_str = ('\n' if trace_str else '') + tail_line
    return hist_str, cmd_str, trace_str, tail_str


def fit_pinned_context_sections(
    hist_ids: Sequence[int],
    cmd_ids: Sequence[int],
    trace_ids: Sequence[int],
    tail_ids: Sequence[int],
    budget: int,
) -> list[int]:
    """Fit `[history, active_cmd, trace, tail]` into `budget` tokens, preserving active command and tail.

    Trimming priority (dropped first -> kept last):
      1. Oldest history tokens (left-trimmed)
      2. Oldest intra-loop trace tokens (left-trimmed so recent observations survive)
      3. Extreme fallback: fit active command + tail into budget
    """
    if budget <= 0:
        return []
    hist = list(hist_ids)
    cmd = list(cmd_ids)
    trace = list(trace_ids)
    tail = list(tail_ids)

    if len(hist) + len(cmd) + len(trace) + len(tail) <= budget:
        return hist + cmd + trace + tail

    # 1. Trim oldest history first while preserving the active command, trace, and prompt suffix.
    rem_for_hist = budget - len(cmd) - len(trace) - len(tail)
    if rem_for_hist >= 0:
        kept_hist = hist[-rem_for_hist:] if rem_for_hist > 0 else []
        return kept_hist + cmd + trace + tail

    # 2. Drop history and left-trim oldest trace tokens so recent observations + command survive.
    rem_for_trace = budget - len(cmd) - len(tail)
    if rem_for_trace >= 0:
        kept_trace = trace[-rem_for_trace:] if rem_for_trace > 0 else []
        return cmd + kept_trace + tail

    # 3. Extreme fallback: preserve active command + prompt suffix within budget.
    tail_cap = min(len(tail), max(0, budget // 3))
    cmd_cap = max(0, budget - tail_cap)
    return cmd[:cmd_cap] + (tail[-tail_cap:] if tail_cap > 0 else [])


def format_agentic_entity_text(
    entity: Any,
    area_names: Mapping[str, str] | None = None,
    *,
    context_mode: str = DEFAULT_CONTEXT_MODE,
) -> str:
    """Format an entity descriptor for cross-encoder packing (`'standard'` or `'compressed'`)."""
    mode = normalize_context_mode(context_mode)
    eid = str(getattr(entity, 'id', '') or '').strip()
    domain = str(getattr(entity, 'domain', '') or '').strip()
    kind = infer_entity_kind(eid, domain)
    name = str(getattr(entity, 'friendly_name', '') or eid).strip()
    area_id = getattr(entity, 'area_id', None) or ''
    area = (area_names or {}).get(area_id, '').strip() if area_id else ''

    if mode == 'compressed':
        if kind == 'all_lights':
            return 'all lights'
        if kind == 'area_lights':
            return f'area:{name}'
        if kind == 'auto_lights':
            short = name.removeprefix('Automatic lights for the ').removeprefix('Automatic lights for ').strip()
            return f'auto:{short}'
        if kind.startswith('domain_'):
            short_dom = _COMPRESSED_DOMAIN_NAMES.get(domain, domain)
            return f'all:{short_dom}'
        if kind == 'weather_current':
            short = name.removesuffix(' Current').strip()
            return f'weather now:{short}'
        if kind == 'weather_hourly':
            short = name.removesuffix(' Hourly').strip()
            return f'weather hourly:{short}'
        if kind == 'weather_daily':
            short = name.removesuffix(' Daily').strip()
            return f'weather daily:{short}'
        if kind == 'light':
            return f'{name}|{area}' if (area and area.lower() not in name.lower()) else name
        short_kind = _COMPRESSED_DOMAIN_NAMES.get(kind, kind)
        if area and area.lower() not in name.lower():
            return f'{short_kind}:{name}|{area}'
        return f'{short_kind}:{name}'

    if kind == 'area_lights':
        return f'All lights in {name} (area_lights)'
    if kind == 'all_lights':
        return 'All lights (all_lights)'
    if kind in ('weather_current', 'weather_hourly', 'weather_daily'):
        return f'{name} ({kind})'
    if kind.startswith('domain_'):
        return f'{name} ({kind})'
    if area and area.lower() not in name.lower():
        return f'{name} ({kind}, {area})'
    return f'{name} ({kind})'


def format_agentic_entity_texts(
    entities: Iterable[Any],
    area_names: Mapping[str, str] | None = None,
    *,
    context_mode: str = DEFAULT_CONTEXT_MODE,
) -> dict[str, str]:
    """Format all catalog entities with deterministic disambiguation for colliding friendly names."""
    mode = normalize_context_mode(context_mode)
    raw: dict[str, str] = {
        ent.id: format_agentic_entity_text(ent, area_names, context_mode=mode)
        for ent in entities
    }
    counts = Counter(raw.values())
    colliding = {text for text, cnt in counts.items() if cnt > 1}
    if not colliding:
        return raw

    # Disambiguate colliding groups using only the differing suffix of their entity_id slugs.
    out = dict(raw)
    for text in colliding:
        eids = [eid for eid, val in raw.items() if val == text]
        slugs = [eid.split('.', 1)[-1] for eid in eids]
        prefix_len = 0
        for chars in zip(*slugs):
            if len(set(chars)) == 1:
                prefix_len += 1
            else:
                break
        for eid, slug in zip(eids, slugs):
            diff = slug[prefix_len:].lstrip('_')
            if diff:
                out[eid] = f'{text} [{diff}]'
    return out


def compress_questions(
    questions: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    *,
    context_mode: str = DEFAULT_CONTEXT_MODE,
) -> list[dict[str, Any]]:
    """Normalize questions and compact verbose instruction boilerplate when `context_mode == 'compressed'`."""
    mode = normalize_context_mode(context_mode)
    norm_qs = normalize_action_questions(questions)
    if mode != 'compressed':
        return norm_qs

    compacted: list[dict[str, Any]] = []
    for q in norm_qs:
        name = q['name']
        q_type = q['type']
        instr = q['instructions']

        # Speak nouls (`speak_<prop>`): entity name is already in `Speak <Entity>:`.
        if name.startswith('speak_'):
            label = name.removeprefix('speak_').replace('_', ' ')
            compacted.append({**q, 'instructions': label})
        # Set-state include nouls (`include_<prop>`): concise boolean prompt.
        elif q_type == 'noul' and name.startswith('include_'):
            prop = name.removeprefix('include_').replace('_', ' ')
            compacted.append({**q, 'instructions': f'set {prop}?'})
        # Multi-option nouls (e.g. vacuum `rooms_<area>`).
        elif q_type == 'noul' and ' include ' in instr:
            tail = instr.rsplit(' include ', 1)[1].rstrip('?').strip()
            compacted.append({**q, 'instructions': f'include {tail}?'})
        # Choice questions: preserve unit keywords so `compact_choice_labels` still triggers.
        elif q_type == 'choice':
            label = _COMPRESSED_CHOICE_LABELS.get(name, f'{name.replace("_", " ")}:')
            compacted.append({**q, 'instructions': label})
        # Span questions: compact label mirroring choice questions.
        elif q_type == 'span':
            label = _COMPRESSED_CHOICE_LABELS.get(name, f'{name.replace("_", " ")}:')
            compacted.append({**q, 'instructions': label})
        else:
            compacted.append(q)
    return compacted


def precompute_agentic_entity_flags(
    entities: Iterable[Entity],
    entity_texts: Mapping[str, str],
) -> tuple[tuple[str, str, bool, bool], ...]:
    """Precompute static `(entity_id, text, can_set, can_speak)` tuples once per catalog."""
    flags: list[tuple[str, str, bool, bool]] = []
    for ent in entities:
        # Empty AreaLightsEntity (e.g. an area with no lights) cannot succeed on set_state writes.
        has_members = not hasattr(ent, 'lights') or bool(getattr(ent, 'lights'))
        flags.append((
            ent.id,
            entity_texts.get(ent.id, ent.friendly_name),
            bool(ent.writable_properties) and has_members,
            bool(ent.speak_questions()),
        ))
    return tuple(flags)


def build_agentic_candidates(
    entities: Iterable[Entity],
    entity_texts: Mapping[str, str],
    fresh_fetched: set[str],
    *,
    static_flags: Sequence[tuple[str, str, bool, bool]] | None = None,
) -> list[EntityCandidate]:
    """Build ordered `EntityCandidate` descriptors with identical per-op validity masks across train & serve."""
    entries = (
        static_flags
        if static_flags is not None
        else precompute_agentic_entity_flags(entities, entity_texts)
    )
    return [
        EntityCandidate(
            entity_id=eid,
            text=text,
            can_get=eid not in fresh_fetched,
            can_set=can_set,
            can_speak=can_speak,
        )
        for eid, text, can_set, can_speak in entries
    ]


def invalidate_entity_cache(
    entity: Entity,
    entities: Iterable[Entity],
    state_cache: dict[str, EntityData],
    fresh_fetched: set[str],
) -> None:
    """Invalidate `entity` and every catalog entity whose `affected_entity_ids()` overlaps it."""
    written_affected = set(entity.affected_entity_ids()) | {entity.id}
    for aid in written_affected:
        state_cache.pop(aid, None)
        fresh_fetched.discard(aid)

    # Reverse-invalidate enclosing groups, areas, all_lights, auto_lights.all, and domain summaries.
    for other in entities:
        other_affected = set(other.affected_entity_ids()) | {other.id}
        if not other_affected.isdisjoint(written_affected):
            state_cache.pop(other.id, None)
            fresh_fetched.discard(other.id)


# Ordered on-disk directory/filename variants (preferred Scheme 1 name first, legacy fallback second).
_AGENTIC_STAGE_VARIANTS: dict[str, tuple[str, ...]] = {
    'trigger': ('trigger',),
    'planner': ('planner', 'stepper'),
    'stepper': ('planner', 'stepper'),
    'param': ('param', 'set_state'),
    'set_state': ('param', 'set_state'),
    'readout': ('readout', 'speak_state'),
    'speak_state': ('readout', 'speak_state'),
}
_CANONICAL_AGENTIC_SLOT: dict[str, str] = {
    'trigger': 'trigger',
    'planner': 'stepper',
    'stepper': 'stepper',
    'param': 'set_state',
    'set_state': 'set_state',
    'readout': 'speak_state',
    'speak_state': 'speak_state',
}


def _has_agentic_bundle_files(
    folder: Path,
    stems: Sequence[str],
    required_files: Sequence[str] | None,
) -> bool:
    """Return True if `folder` holds `required_files` or any matching Scheme 1 / legacy bundle stem."""
    if required_files is not None and all((folder / name).is_file() for name in required_files):
        return True
    if not (folder / 'meta.json').is_file():
        return False
    return any(
        (folder / f'{stem}.onnx').is_file() and (folder / f'{stem}-tokenizer.json').is_file()
        for stem in stems
    )


def resolve_agentic_model_dir(
    stage: str,
    configured: str | None,
    root: Path,
    env_name: str,
    required_files: Sequence[str] | None = None,
    *,
    fallback_configured: str | None = None,
) -> Path:
    """Resolve an explicit, registry-active, or default export directory for an agentic model bundle."""
    stems = _AGENTIC_STAGE_VARIANTS.get(stage, (stage,))
    canonical_slot = _CANONICAL_AGENTIC_SLOT.get(stage, stage)
    files = tuple(required_files) if required_files is not None else (
        'meta.json',
        f'{canonical_slot}.onnx',
        f'{canonical_slot}-tokenizer.json',
    )

    # Trigger gate checks agentic active slot first, then explicit overrides, then pipeline trigger defaults.
    if canonical_slot == 'trigger':
        raw = configured.strip() if isinstance(configured, str) else ''
        if raw:
            return resolve_stage_model_dir('trigger', raw, root, env_name, required_files=files)
        active_trigger = resolve_active_model_dir('agentic', 'trigger', root, required_files=files)
        if active_trigger is not None:
            return active_trigger
        candidates = (
            root / 'data' / 'exported' / 'agentic' / 'trigger',
            root / 'models_cache' / 'agentic' / 'trigger',
        )
        for candidate in candidates:
            if all((candidate / name).is_file() for name in files):
                return candidate
        return resolve_stage_model_dir(
            'trigger', fallback_configured, root, 'TRIGGER_MODEL_DIR', required_files=files, harness_mode=None
        )

    # Check explicit primary env override, falling back to optional legacy env override.
    raw = configured.strip() if isinstance(configured, str) else ''
    if not raw and isinstance(fallback_configured, str):
        raw = fallback_configured.strip()
    if raw:
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = root / path
        if not _has_agentic_bundle_files(path, stems, required_files):
            missing = [name for name in files if not (path / name).is_file()]
            raise ValueError(f'{env_name} ({path}) is missing required file(s): {", ".join(missing)}')
        return path

    # Check per-model-type active slot first, then preferred/legacy default export paths.
    active_slot_dir = resolve_active_model_dir('agentic', canonical_slot, root, required_files=None)
    if active_slot_dir is not None and _has_agentic_bundle_files(active_slot_dir, stems, required_files):
        return active_slot_dir

    candidates: list[Path] = []
    for stem in stems:
        candidates.append(root / 'data' / 'exported' / 'agentic' / stem)
        candidates.append(root / 'models_cache' / 'agentic' / stem)
    for candidate in candidates:
        if _has_agentic_bundle_files(candidate, stems, required_files):
            return candidate

    default_dir = root / 'data' / 'exported' / 'agentic' / canonical_slot
    raise ValueError(
        f'Agentic {stage} model files not found. Set {env_name} or copy '
        f'{", ".join(files)} (and {canonical_slot}.onnx.data if external weights are used) into {default_dir}.'
    )
