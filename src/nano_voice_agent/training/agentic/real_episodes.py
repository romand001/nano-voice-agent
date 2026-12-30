"""Real-turn curated episode conversion, simulator verification, and train/val/golden dataset bundling.

Bridges Stage 2 curated real voice logs (`accepted_real.jsonl`) into exact-house
`OracleEpisode` instances verified through real `SimulatedHATools` and `AgenticEnv`,
then merges them with synthetic exact-house episodes into a single `.pt` dataset bundle
compatible with `training/agentic/train.py --dataset-bundle`.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
import contextlib
from copy import deepcopy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import time
from typing import Any

# Ensure repository root is importable when invoked as a script or via subprocess.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from nano_voice_agent.config import atomic_write
from nano_voice_agent.contract.splits import (
    DOMAINS,
    PATTERNS,
    VALID_SPLITS,
    categorize_episode,
    cluster_owner_split,
    fuzzy_canonical_command,
    skeleton_cluster_key,
)
from nano_voice_agent.runtime.execution import fill_missing_answers
from nano_voice_agent.runtime.agentic.types import DEFAULT_CONTEXT_MODE, invalidate_entity_cache, normalize_context_mode
from nano_voice_agent.runtime.types import Choice, ChoiceAnswer, NoulAnswer, SpanAnswer, SystemOneResponse
from nano_voice_agent.sim.env import SimScenario
from nano_voice_agent.sim.ha_sim import SimulatedHATools
from nano_voice_agent.speech.streaming import CompletedClause
from nano_voice_agent.training.agentic.data_gen import (
    OracleEpisode,
    OracleStep,
    _zero_sim_sleep,
    augment_oracle_episode,
    materialize_dataset,
    sample_episodes,
    verify_oracle_episodes,
)
from nano_voice_agent.sim.catalog import (
    HouseCatalog,
    HouseCatalogHome,
    load_house_catalog,
    sample_house_episode_state,
)

VALID_OPS: frozenset[str] = frozenset({'get_state', 'set_state', 'speak_state', 'answer', 'stop'})
_TIMER_NUMERIC_FIELDS: tuple[str, ...] = ('hours', 'minutes', 'seconds', 'clock_hour', 'clock_minute')


def _atomic_torch_save(path: Path, payload: Any) -> None:
    """Atomically serialize a PyTorch bundle to `path`."""
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}.', suffix='.tmp')
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


_VALID_FAMILY_RE = re.compile(r'^[A-Za-z0-9_ -]{1,32}$')
_EXPLICIT_POWER_ON_RE = re.compile(
    r'\b(turn\s+on|turned\s+on|switch\s+on|put\s+on|flip\s+on|power\s+on|power\s+up|wake\s+up)\b',
    re.IGNORECASE,
)
_EXPLICIT_GROUP_OR_HA_RE = re.compile(r'\b(group|ha)\b', re.IGNORECASE)
_CONDITIONAL_IF_UNLESS_RE = re.compile(r'\b(if|unless)\b', re.IGNORECASE)
_RAW_TOOL_CALL_LINE_RE = re.compile(r'^\s*(?:speak_state|set_state|get_state)\s*\(.*\)\s*$', re.IGNORECASE | re.DOTALL)
_RAW_TOOL_CALL_INLINE_RE = re.compile(r'\b(?:speak_state|set_state|get_state)\s*\([^)]*\)', re.IGNORECASE)
_DUPLICATE_ROOM_GROUP_ENTITY_MAP: dict[str, str] = {
    'light.hallway_lights': 'hallway',
    'light.bathroom_lights': 'bathroom',
}


def _validate_record_trajectory(record: Mapping[str, Any]) -> str | None:
    """Validate that a curated real or augmented record represents an actionable non-noop trajectory.

    Returns an error reason string when invalid, or `None` when valid.
    """
    if not isinstance(record, Mapping):
        return 'record must be a JSON object'
    gate = str(record.get('expected_gate') or '').strip().lower()
    if gate in ('wait', 'accidental'):
        return f'expected_gate={gate!r} is non-actionable'
    raw_steps = record.get('oracle_steps')
    if not isinstance(raw_steps, Sequence) or isinstance(raw_steps, (str, bytes)) or not raw_steps:
        return 'oracle_steps is missing or empty'
    ops: list[str] = []
    for st in raw_steps:
        if not isinstance(st, Mapping):
            return 'oracle_steps contains non-object entry'
        ops.append(str(st.get('op') or '').strip())
    op_tuple = tuple(ops)
    if op_tuple == ('stop',):
        return 'bare (stop,) trajectory is a no-op'
    if op_tuple == ('speak_state', 'answer'):
        return 'invalid (speak_state, answer) double-speech trajectory'
    command = str(record.get('command') or '').strip()
    has_overrides = bool(record.get('initial_state_overrides'))
    if op_tuple == ('get_state', 'stop') and not has_overrides and not _CONDITIONAL_IF_UNLESS_RE.search(command):
        return 'unconditional (get_state, stop) trajectory without if/unless or initial_state_overrides'
    return None


def _canonicalize_room_group_entity_id(
    command: str,
    entity_id: str | None,
    entities: Any,
) -> tuple[str | None, bool]:
    """Map duplicate room-group `light.*_lights[_ha]` IDs to canonical `AreaLightsEntity` unless `group`/`ha` is spoken."""
    if not entity_id or entity_id not in _DUPLICATE_ROOM_GROUP_ENTITY_MAP:
        return entity_id, False
    if _EXPLICIT_GROUP_OR_HA_RE.search(command or ''):
        return entity_id, False
    canonical = _DUPLICATE_ROOM_GROUP_ENTITY_MAP[entity_id]
    if canonical in entities:
        return canonical, True
    return entity_id, False


def _canonicalize_set_state_power(command: str, targets: dict[str, Any]) -> dict[str, Any]:
    """Strip redundant `include_power=True, power='on'` when another property is set without explicit power-on wording."""
    if not (targets.get('include_power') is True and str(targets.get('power') or '').lower() == 'on'):
        return targets
    has_other_prop = any(
        k.startswith('include_') and k not in ('include_power', 'include_active_only') and bool(v)
        for k, v in targets.items()
    )
    if not has_other_prop or _EXPLICIT_POWER_ON_RE.search(command or ''):
        return targets
    out = dict(targets)
    out.pop('include_power', None)
    out.pop('power', None)
    return out


def _normalize_command_text(text: str) -> str:
    """Normalize command text via the authoritative fuzzy canonicalizer for leakage checks."""
    return fuzzy_canonical_command(text)


def _deterministic_record_seed(seed: int, record: Mapping[str, Any]) -> int:
    """Derive a stable 64-bit RNG seed from `seed` and the record's turn ID or command."""
    key = f"{seed}:{record.get('turn_id') or record.get('id') or ''}:{record.get('command') or ''}"
    digest = hashlib.sha256(key.encode('utf-8')).digest()
    return int.from_bytes(digest[:8], 'big')


def _parse_history(raw_history: Any, *, command: str = '') -> tuple[CompletedClause, ...]:
    """Convert and sanitize JSON-serialized prior clauses into immutable `CompletedClause` tuples.

    Drops self-echo entries matching `command`, drops entries referencing `user_utterance`,
    and strips raw tool-call action strings (`speak_state(...)`, `set_state(...)`, `get_state(...)`).
    """
    if not raw_history:
        return ()
    norm_cmd = fuzzy_canonical_command(command) if command else ''
    clauses: list[CompletedClause] = []
    for item in raw_history:
        if isinstance(item, CompletedClause):
            text = str(item.text or '').strip()
            raw_actions_list = [str(a) for a in (item.actions or ()) if str(a).strip()]
        elif isinstance(item, Mapping):
            text = str(item.get('text') or item.get('command') or '').strip()
            raw_actions = item.get('actions') or ()
            if isinstance(raw_actions, str):
                raw_actions_list = [raw_actions] if raw_actions.strip() else []
            else:
                raw_actions_list = [str(a) for a in raw_actions if str(a).strip()]
        elif isinstance(item, str) and item.strip():
            text = item.strip()
            raw_actions_list = []
        else:
            continue

        if not text:
            continue
        # Drop self-echo entries whose normalized text duplicates the active command.
        if norm_cmd and fuzzy_canonical_command(text) == norm_cmd:
            continue
        # Drop corrupted history items containing raw `user_utterance` markers.
        if 'user_utterance' in text.lower() or any('user_utterance' in a.lower() for a in raw_actions_list):
            continue

        # Clean raw tool-call strings from action summaries.
        clean_actions: list[str] = []
        for act in raw_actions_list:
            if _RAW_TOOL_CALL_LINE_RE.match(act):
                continue
            cleaned = re.sub(r'\s+', ' ', _RAW_TOOL_CALL_INLINE_RE.sub('', act)).strip(' ;,-')
            if cleaned:
                clean_actions.append(cleaned)
        clauses.append(CompletedClause(text=text, actions=tuple(clean_actions)))
    return tuple(clauses)


def _apply_initial_state_overrides(
    states: dict[str, dict[str, Any]],
    overrides: Mapping[str, Any] | None,
) -> None:
    """Deep-merge `overrides` onto sampled `HouseCatalogHome.initial_states` in place."""
    if not overrides:
        return
    for eid, patch in overrides.items():
        if not isinstance(patch, Mapping):
            continue
        if eid not in states:
            entry = deepcopy(dict(patch))
            entry.setdefault('attributes', {})
            states[eid] = entry
            continue
        target = states[eid]
        for key, val in patch.items():
            if key == 'attributes' and isinstance(val, Mapping):
                attrs = target.setdefault('attributes', {})
                # Clear mutually exclusive light color attributes when an override switches RGB <-> color_temp.
                ov_mode = str(val.get('color_mode') or '').lower()
                if ('rgb_color' in val or ov_mode in ('rgb', 'xy', 'hs', 'rgbw', 'rgbww')) and 'color_temp_kelvin' not in val:
                    attrs.pop('color_temp_kelvin', None)
                if ('color_temp_kelvin' in val or ov_mode == 'color_temp') and 'rgb_color' not in val:
                    attrs.pop('rgb_color', None)
                for ak, av in val.items():
                    attrs[ak] = deepcopy(av)
            else:
                target[key] = deepcopy(val)


def _parse_faults(raw_faults: Any) -> dict[tuple[str, str], str]:
    """Parse JSON-encoded fault specs (`'entity_id:service' -> msg` or list of `[eid, svc, msg]`)."""
    if not raw_faults:
        return {}
    out: dict[tuple[str, str], str] = {}
    if isinstance(raw_faults, Mapping):
        for key, msg in raw_faults.items():
            if isinstance(key, tuple) and len(key) == 2:
                out[(str(key[0]), str(key[1]))] = str(msg)
            elif isinstance(key, str) and ':' in key:
                eid, svc = key.split(':', 1)
                out[(eid, svc)] = str(msg)
    elif isinstance(raw_faults, Sequence) and not isinstance(raw_faults, (str, bytes)):
        for item in raw_faults:
            if isinstance(item, Sequence) and len(item) == 3:
                out[(str(item[0]), str(item[1]))] = str(item[2])
    return out


_CALL_DATA_TO_ATTR: dict[str, str] = {
    'brightness_pct': 'brightness',
    'color_temp_kelvin': 'color_temp_kelvin',
    'rgb_color': 'rgb_color',
    'humidity': 'humidity',
    'mode': 'mode',
    'volume_level': 'volume_level',
    'is_volume_muted': 'is_volume_muted',
    'source': 'source',
    'shuffle': 'shuffle',
    'repeat': 'repeat',
}
_SERVICE_TO_ATTR: dict[str, str] = {
    'play_media': 'app_name',
    'select_source': 'source',
    'shuffle_set': 'shuffle',
    'repeat_set': 'repeat',
    'clean_area': 'cleaning_areas',
    'media_seek': 'media_position',
}


def _normalize_property_targets(
    op: str,
    entity_id: str | None,
    raw_targets: Mapping[str, Any],
    entities: Any,
) -> dict[str, Any]:
    """Expand and strictly validate curated property targets against `Entity.questions()` / `speak_questions()`."""
    if not entity_id or entity_id not in entities:
        return dict(raw_targets)

    entity = entities[entity_id]
    norm: dict[str, Any] = {}

    if op == 'set_state':
        qs = entity.questions(entity.static_attrs)
        if not qs:
            raise ValueError(f'set_state target {entity_id!r} is read-only (no writable questions)')
        if not raw_targets:
            raise ValueError(f'set_state on {entity_id!r} requires non-empty property_targets')

        # Normalize each target key and verify choices/nouls strictly against the entity schema.
        for key, val in raw_targets.items():
            if key in qs:
                if qs[key]['type'] == 'noul':
                    norm[key] = bool(val)
                else:
                    sval = str(val)
                    choices = qs[key].get('choices') or {}
                    if choices and sval not in choices:
                        raise ValueError(
                            f'set_state on {entity_id!r}: invalid choice {sval!r} for {key!r} '
                            f'(allowed: {sorted(choices)})'
                        )
                    norm[key] = sval
                inc_key = f'include_{key}'
                if inc_key in qs and inc_key not in raw_targets:
                    norm[inc_key] = True
            elif f'include_{key}' in qs:
                inc_key = f'include_{key}'
                if isinstance(val, (list, tuple, set)):
                    norm[inc_key] = bool(val)
                    for item in val:
                        multi_key = f'{key}_{item}'
                        if multi_key not in qs:
                            raise ValueError(f'set_state on {entity_id!r}: unknown {key} item {item!r}')
                        norm[multi_key] = True
                else:
                    norm[inc_key] = bool(val)
            else:
                raise ValueError(
                    f'set_state on {entity_id!r}: unknown property_targets key {key!r} '
                    f'(allowed: {sorted(qs)})'
                )

        # Enable `include_rooms` automatically if any `rooms_<area>` noul was explicitly selected.
        if 'include_rooms' in qs and 'include_rooms' not in norm:
            if any(k.startswith('rooms_') and bool(v) for k, v in norm.items()):
                norm['include_rooms'] = True

        # Ensure every enabled `include_<prop>` flag is paired with its required value or sub-flag.
        for key, val in norm.items():
            if not (key.startswith('include_') and bool(val)):
                continue
            prop = key[len('include_'):]
            if prop in qs and prop not in norm:
                raise ValueError(f'set_state on {entity_id!r}: {key}=True requires {prop!r}')
            if prop == 'rooms' and not any(rk.startswith('rooms_') and bool(rv) for rk, rv in norm.items()):
                raise ValueError(f'set_state on {entity_id!r}: include_rooms=True requires at least one rooms_<area>=True')

        # Default omitted required timer numeric choice fields to '0' so compact curated timer targets work cleanly.
        if entity_id == 'harness.timer':
            for field in _TIMER_NUMERIC_FIELDS:
                if field in qs and field not in norm and '0' in (qs[field].get('choices') or {}):
                    norm[field] = '0'

        # Reject no-op set_state targets where no noul is enabled and no direct choice was provided.
        has_active_noul = any(qs[k]['type'] == 'noul' and bool(v) for k, v in norm.items() if k in qs)
        has_direct_choice = any(qs[k]['type'] != 'noul' for k in norm if k in qs)
        if not (has_active_noul or has_direct_choice):
            raise ValueError(f'set_state on {entity_id!r} selects no active property targets')
        return norm

    if op == 'speak_state':
        sqs = entity.speak_questions()
        if not sqs:
            raise ValueError(f'speak_state target {entity_id!r} has no speakable questions')
        if not raw_targets:
            raise ValueError(f'speak_state on {entity_id!r} requires non-empty property_targets')

        for key, val in raw_targets.items():
            if key in sqs:
                norm[key] = bool(val)
            elif f'speak_{key}' in sqs:
                norm[f'speak_{key}'] = bool(val)
            else:
                raise ValueError(
                    f'speak_state on {entity_id!r}: unknown speak_questions key {key!r} '
                    f'(allowed: {sorted(sqs)})'
                )
        if not any(norm.values()):
            raise ValueError(f'speak_state on {entity_id!r} must enable at least one speak_* flag')
        return norm

    return dict(raw_targets)


def _build_oracle_s1_response(questions: Mapping[str, Any], targets: Mapping[str, Any]) -> SystemOneResponse:
    """Convert normalized oracle `property_targets` into a deterministic `SystemOneResponse`."""
    qa: dict[str, Any] = {}
    for qname, qspec in questions.items():
        if qspec['type'] == 'noul':
            qa[qname] = NoulAnswer(1.0 if targets.get(qname) else 0.0)
        elif qspec['type'] == 'span':
            span_val = str(targets.get(qname, '') or '')
            qa[qname] = SpanAnswer(text=span_val, confidence=1.0 if span_val else 0.0)
        else:
            chosen = str(targets.get(qname, ''))
            qa[qname] = ChoiceAnswer([
                Choice(name=opt, confidence=1.0 if opt == chosen else 0.0)
                for opt in qspec['choices']
            ])
    return SystemOneResponse(qa)


def _derive_expected_states_from_oracle(
    home: HouseCatalogHome,
    oracle_steps: Sequence[OracleStep],
    *,
    faults: Mapping[tuple[str, str], str] = (),
    valid_vacuum_areas: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Replay validated oracle steps in `SimulatedHATools` and return exact ground-truth `expected_states`."""
    if not any(st.op == 'set_state' for st in oracle_steps):
        return {}

    uses_timer = any(st.entity_id == 'harness.timer' for st in oracle_steps)

    async def _replay() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, Any]]]:
        with contextlib.redirect_stdout(io.StringIO()), _zero_sim_sleep():
            sim = SimulatedHATools(
                home.initial_states,
                home.forecasts,
                faults=dict(faults) if faults else None,
                valid_vacuum_areas=valid_vacuum_areas,
            )
            entities = (
                home.build_entities(sim)
                if uses_timer
                else home.catalog.build_entities(sim, pending_timer_minutes=())
            )
            before_states = sim.snapshot_states()
            state_cache: dict[str, Any] = {}
            fresh_fetched: set[str] = set()

            try:
                for step in oracle_steps:
                    if step.op == 'get_state' and step.entity_id:
                        state_cache[step.entity_id] = await entities[step.entity_id].fetch()
                        fresh_fetched.add(step.entity_id)
                    elif step.op == 'set_state' and step.entity_id:
                        entity = entities[step.entity_id]
                        cached_data = state_cache.get(entity.id)
                        data_for_set = cached_data if cached_data is not None else entity.static_attrs
                        qs = entity.questions(data_for_set)
                        resp = _build_oracle_s1_response(qs, step.property_targets)
                        filled = fill_missing_answers(qs, resp)
                        values = entity.parse(filled, data_for_set)
                        if not values:
                            raise ValueError(
                                f'set_state on {entity.id!r} produced no writable values from {step.property_targets!r}'
                            )
                        write_res = await entity.write(values, cached_data, allow_fetch=False)
                        invalidate_entity_cache(entity, entities, state_cache, fresh_fetched)
                        if not write_res.ok and not faults:
                            raise ValueError(
                                f'set_state on {entity.id!r} failed during oracle replay: {write_res.speech}'
                            )
                return before_states, sim.snapshot_states(), list(sim.calls)
            finally:
                if 'harness.timer' in entities:
                    timers = entities['harness.timer']._timers
                    while timers.cancel_next() is not None:
                        pass

    before_states, after_states, calls = asyncio.run(_replay())

    # Collect every entity written via HA service calls or mutated relative to initial_states.
    calls_by_eid: dict[str, list[dict[str, Any]]] = {}
    touched_ids: set[str] = set()
    for call in calls:
        for raw_eid in str(call.get('entity_id') or '').split(','):
            eid = raw_eid.strip()
            if eid and eid in after_states:
                touched_ids.add(eid)
                calls_by_eid.setdefault(eid, []).append(call)

    for eid, before in before_states.items():
        if after_states.get(eid) != before:
            touched_ids.add(eid)

    # Convert touched entities into exact, seed-faithful `SimScenario.expected_states` assertions.
    expected: dict[str, dict[str, Any]] = {}
    for eid in sorted(touched_ids):
        eid_calls = calls_by_eid.get(eid, [])
        if eid.startswith('scene.'):
            # Scene state is a live UTC timestamp; assert write permission without brittle timestamp equality.
            expected[eid] = {}
            continue
        if eid.startswith('switch.') and any(c.get('domain') in ('adaptive_lighting', 'circadian') for c in eid_calls):
            expected[eid] = {}
            continue

        before = before_states.get(eid) or {}
        after = after_states.get(eid) or {}
        before_attrs = before.get('attributes') or {}
        after_attrs = after.get('attributes') or {}

        entry: dict[str, Any] = {}
        if 'state' in after:
            entry['state'] = deepcopy(after['state'])

        # Assert every changed attribute plus any attribute directly written by an explicit service call.
        asserted_attrs: dict[str, Any] = {
            ak: deepcopy(av)
            for ak, av in after_attrs.items()
            if before_attrs.get(ak) != av
        }
        for call in eid_calls:
            data = call.get('data') or {}
            for dkey, akey in _CALL_DATA_TO_ATTR.items():
                if dkey in data and akey in after_attrs:
                    asserted_attrs[akey] = deepcopy(after_attrs[akey])
            svc_attr = _SERVICE_TO_ATTR.get(str(call.get('service') or ''))
            if svc_attr and svc_attr in after_attrs:
                asserted_attrs[svc_attr] = deepcopy(after_attrs[svc_attr])

        if asserted_attrs:
            entry['attributes'] = asserted_attrs
        expected[eid] = entry

    return expected


def accepted_record_to_episode(
    record: dict[str, Any],
    catalog: HouseCatalog,
    *,
    seed: int = 0,
    derive_expected_states: bool = True,
    source: str = 'real',
    split: str = '',
    cluster_key: str | None = None,
    domain: str | None = None,
    pattern: str | None = None,
) -> OracleEpisode:
    """Convert one Stage 2 curated real-turn JSON record into an exact-house `OracleEpisode`."""
    if not isinstance(record, Mapping):
        raise ValueError('record must be a JSON object')

    command = str(record.get('command') or '').strip()
    if not command:
        raise ValueError('record is missing a non-empty command')

    raw_steps = record.get('oracle_steps')
    if not isinstance(raw_steps, Sequence) or isinstance(raw_steps, (str, bytes)) or not raw_steps:
        raise ValueError('record is missing non-empty oracle_steps')

    # Sample dynamic runtime house state deterministically and apply optional state overrides.
    rng = random.Random(_deterministic_record_seed(seed, record))
    home: HouseCatalogHome = sample_house_episode_state(catalog, rng)
    _apply_initial_state_overrides(home.initial_states, record.get('initial_state_overrides'))

    if 'pending_timer_minutes' in record and record['pending_timer_minutes'] is not None:
        home.pending_timer_minutes = [int(m) for m in record['pending_timer_minutes']]

    # Ensure cancel/modify timer episodes start with a pending timer if none was sampled.
    for raw_step in raw_steps:
        if (
            isinstance(raw_step, Mapping)
            and raw_step.get('op') == 'set_state'
            and raw_step.get('entity_id') == 'harness.timer'
        ):
            action = str((raw_step.get('property_targets') or {}).get('action') or '')
            if action in ('cancel', 'modify') and not home.pending_timer_minutes:
                home.pending_timer_minutes.append(10)

    # Instantiate validation-only entities with pending_timer_minutes=() so sync conversion needs no asyncio loop.
    sim = SimulatedHATools(home.initial_states, home.forecasts)
    entities = catalog.build_entities(sim, pending_timer_minutes=())
    oracle_steps: list[OracleStep] = []
    for idx, raw_step in enumerate(raw_steps):
        if not isinstance(raw_step, Mapping):
            raise ValueError(f'oracle_steps[{idx}] must be an object')
        op = str(raw_step.get('op') or '').strip()
        if op not in VALID_OPS:
            raise ValueError(f'oracle_steps[{idx}] has invalid op {op!r}')

        entity_id_raw = raw_step.get('entity_id')
        entity_id = str(entity_id_raw).strip() if entity_id_raw is not None and str(entity_id_raw).strip() else None
        remapped_to_area = False
        if op in ('get_state', 'set_state', 'speak_state'):
            if not entity_id:
                raise ValueError(f'oracle_steps[{idx}] op={op!r} requires entity_id')
            entity_id, remapped_to_area = _canonicalize_room_group_entity_id(command, entity_id, entities)
            if entity_id not in entities:
                raise ValueError(f'oracle_steps[{idx}] references unknown entity_id {entity_id!r}')
        else:
            entity_id = None

        raw_targets = raw_step.get('property_targets') or {}
        if not isinstance(raw_targets, Mapping):
            raise ValueError(f'oracle_steps[{idx}].property_targets must be an object')
        if op == 'speak_state' and remapped_to_area:
            # Map light-group speak keys (`speak_power`, `speak_rgb_color`) to `AreaLightsEntity`'s `speak_summary`.
            remapped_targets: dict[str, Any] = {}
            for k, v in raw_targets.items():
                if k in ('speak_power', 'power'):
                    remapped_targets['speak_summary'] = bool(v)
                elif k in ('speak_rgb_color', 'rgb_color'):
                    if bool(v):
                        remapped_targets.setdefault('speak_summary', True)
                else:
                    remapped_targets[k] = v
            raw_targets = remapped_targets
        targets = _normalize_property_targets(op, entity_id, raw_targets, entities)
        if op == 'set_state':
            targets = _canonicalize_set_state_power(command, targets)
        oracle_steps.append(OracleStep(op=op, entity_id=entity_id, property_targets=targets))

    # Parse optional faults/vacuum overrides before deriving ground-truth `expected_states`.
    faults = _parse_faults(record.get('faults'))
    raw_valid_areas = record.get('valid_vacuum_areas')
    valid_vacuum_areas = {str(a) for a in raw_valid_areas} if raw_valid_areas is not None else None

    if derive_expected_states:
        expected_states = _derive_expected_states_from_oracle(
            home,
            oracle_steps,
            faults=faults,
            valid_vacuum_areas=valid_vacuum_areas,
        )
    else:
        expected_states = deepcopy(dict(record.get('expected_states') or {}))

    raw_spoken = record.get('expected_spoken_substrings') or ()
    expected_spoken = tuple(str(s) for s in raw_spoken if str(s))

    if 'expect_silent' in record and record['expect_silent'] is not None:
        expect_silent = bool(record['expect_silent'])
    else:
        speaks_naturally = bool(expected_spoken) or any(
            st.op in ('speak_state', 'answer')
            or st.entity_id == 'harness.timer'
            or (st.entity_id or '').endswith('_camera')
            or (st.entity_id or '').startswith('auto_lights.')
            for st in oracle_steps
        )
        expect_silent = not speaks_naturally

    max_get_raw = record.get('max_get_states')
    max_get_states = int(max_get_raw) if max_get_raw is not None else None

    scenario = SimScenario(
        command=command,
        initial_states=home.initial_states,
        expected_states=expected_states,
        expected_spoken_substrings=expected_spoken,
        expect_silent=expect_silent,
        prefer_deterministic_speak=bool(record.get('prefer_deterministic_speak', False)),
        max_get_states=max_get_states,
        history=_parse_history(record.get('history'), command=command),
        forecasts=home.forecasts,
        faults=faults,
        valid_vacuum_areas=valid_vacuum_areas,
    )
    raw_family = str(record.get('family') or 'real_log').strip()
    family = raw_family if _VALID_FAMILY_RE.match(raw_family) else 'real_log'
    eff_domain, eff_pattern = (
        (str(domain), str(pattern))
        if (domain and pattern)
        else categorize_episode(
            command,
            history=scenario.history,
            oracle_steps=oracle_steps,
            expected_states=expected_states,
            family=family,
            expected_gate=str(record.get('expected_gate') or ''),
            capability_tag=str(record.get('capability_tag') or ''),
        )
    )
    eff_cluster = str(cluster_key or record.get('cluster_key') or '').strip() or fuzzy_canonical_command(command)
    eff_split = str(split or record.get('split') or '').strip().lower()
    if eff_split == 'golden_real':
        eff_split = 'test'
    return OracleEpisode(
        family=family,
        home=home,
        scenario=scenario,
        oracle_steps=tuple(oracle_steps),
        domain=eff_domain,
        pattern=eff_pattern,
        source=str(source or 'real'),
        split=eff_split,
        cluster_key=eff_cluster,
    )


def verify_accepted_real_records(
    records: Sequence[dict[str, Any]],
    *,
    context_mode: str = DEFAULT_CONTEXT_MODE,
    catalog: HouseCatalog | None = None,
    seed: int = 0,
    derive_expected_states: bool = True,
) -> dict[str, Any]:
    """Convert curated real records to `OracleEpisode`s and verify them in `AgenticEnv`."""
    mode = normalize_context_mode(context_mode)
    cat = catalog or load_house_catalog()
    total = len(records)

    # Convert every record first, capturing schema/entity conversion failures cleanly.
    converted: list[tuple[dict[str, Any], OracleEpisode]] = []
    failures: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        turn_id = rec.get('turn_id') or rec.get('id') if isinstance(rec, Mapping) else None
        cmd = rec.get('command') if isinstance(rec, Mapping) else None
        # Reject non-actionable / no-op trajectories before simulator replay so empty expected_states cannot pass.
        traj_err = _validate_record_trajectory(rec)
        if traj_err is not None:
            failures.append({
                'index': idx,
                'turn_id': turn_id,
                'command': cmd,
                'stage': 'validate',
                'error': traj_err,
            })
            continue
        try:
            ep = accepted_record_to_episode(
                rec,
                cat,
                seed=seed + idx,
                derive_expected_states=derive_expected_states,
            )
            enriched = (
                {**rec, 'expected_states': deepcopy(dict(ep.scenario.expected_states))}
                if derive_expected_states
                else rec
            )
            converted.append((enriched, ep))
        except Exception as exc:
            failures.append({
                'index': idx,
                'turn_id': turn_id,
                'command': cmd,
                'stage': 'convert',
                'error': str(exc),
            })

    valid_records: list[dict[str, Any]] = []
    if converted:
        episodes = [ep for _, ep in converted]
        batch_report = verify_oracle_episodes(episodes, context_mode=mode)
        if batch_report['passed'] == len(episodes):
            valid_records = [rec for rec, _ in converted]
        else:
            # Pinpoint exact passing vs failing records when any episode in the batch failed.
            for rec, ep in converted:
                one = verify_oracle_episodes([ep], context_mode=mode)
                if one['passed'] == 1:
                    valid_records.append(rec)
                else:
                    detail = one['failures'][0] if one['failures'] else {}
                    failures.append({
                        'turn_id': rec.get('turn_id') or rec.get('id'),
                        'command': ep.scenario.command,
                        'stage': 'simulate',
                        **detail,
                    })

    passed = len(valid_records)
    failed = len(failures)
    return {
        'total': total,
        'passed': passed,
        'failed': failed,
        'pass_rate': passed / max(1, total) if total else 1.0,
        'valid_records': valid_records,
        'failures': failures,
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


_FUTURE_WEATHER_RE = re.compile(
    r'\b(tomorrow|tonight|later|this weekend|next week|next few days|in \d+ hours?|in an? hour|'
    r'high|low|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b',
    re.IGNORECASE,
)


def _canonical_oracle_signature(steps: Any) -> str:
    """Return a canonical JSON signature of `oracle_steps` for cross-turn consistency comparison."""
    if not isinstance(steps, list):
        return '[]'
    norm: list[dict[str, Any]] = []
    for st in steps:
        if not isinstance(st, Mapping):
            continue
        item: dict[str, Any] = {'op': str(st.get('op') or '').strip()}
        if st.get('entity_id'):
            item['entity_id'] = str(st['entity_id']).strip()
        if isinstance(st.get('property_targets'), Mapping) and st['property_targets']:
            item['property_targets'] = dict(sorted((str(k), v) for k, v in st['property_targets'].items()))
        norm.append(item)
    return json.dumps(norm, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def check_episode_consistency(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Check accepted records for contradictory oracle trajectories and weather-forecast semantic errors."""
    groups: dict[tuple[str, str], list[tuple[str, str, list[dict[str, Any]]]]] = {}
    semantic_violations: list[dict[str, Any]] = []
    flagged_ids: set[str] = set()

    for idx, rec in enumerate(records):
        if rec.get('verdict', 'accept') != 'accept':
            continue
        tid = str(rec.get('turn_id') or rec.get('id') or f'rec_{idx}')
        cmd = str(rec.get('command') or '').strip()
        norm_cmd = _normalize_command_text(cmd)
        hist = rec.get('history') or []
        hist_key = json.dumps(hist, sort_keys=True, ensure_ascii=False, separators=(',', ':')) if hist else ''
        steps = list(rec.get('oracle_steps') or [])
        sig = _canonical_oracle_signature(steps)

        if norm_cmd:
            groups.setdefault((norm_cmd, hist_key), []).append((tid, sig, steps))

        # Flag future-time or high/low weather questions mistakenly targeting `*_current`.
        targets_current_weather = any(
            isinstance(st, Mapping) and str(st.get('entity_id') or '').startswith('weather.') and str(st.get('entity_id') or '').endswith('_current')
            for st in steps
        )
        if targets_current_weather and _FUTURE_WEATHER_RE.search(cmd):
            semantic_violations.append({
                'turn_id': tid,
                'command': cmd,
                'rule': 'future_weather_targets_current',
                'reason': 'Future-time or daily high/low weather query must target *_hourly or *_daily, not *_current',
            })
            flagged_ids.add(tid)

    conflicts: list[dict[str, Any]] = []
    for (norm_cmd, hist_key), items in groups.items():
        sigs = {sig for _, sig, _ in items}
        if len(sigs) > 1:
            # Keep majority signature if one exists, flagging minority turn IDs for review/repair.
            counts: dict[str, int] = {}
            for _, sig, _ in items:
                counts[sig] = counts.get(sig, 0) + 1
            max_c = max(counts.values())
            majority_sigs = {s for s, c in counts.items() if c == max_c}
            tids = [tid for tid, _, _ in items]
            minority_tids = [tid for tid, sig, _ in items if sig not in majority_sigs] if len(majority_sigs) == 1 else tids
            for tid in minority_tids:
                flagged_ids.add(tid)
            conflicts.append({
                'normalized_command': norm_cmd,
                'has_history': bool(hist_key),
                'turn_ids': tids,
                'minority_turn_ids': minority_tids,
                'distinct_trajectories': len(sigs),
            })

    return {
        'ok': not conflicts and not semantic_violations,
        'conflict_count': len(conflicts),
        'semantic_violation_count': len(semantic_violations),
        'conflicts': conflicts,
        'semantic_violations': semantic_violations,
        'flagged_turn_ids': sorted(flagged_ids),
    }


_SPLIT_AUG_SEED_OFFSETS: dict[str, int] = {
    'train': 77_003,
    'val': 177_003,
    'test': 277_003,
}
_SIM_SEED_OFFSETS: dict[str, int] = {
    'train': 0,
    'val': 10_000,
    'test': 20_000,
}


def _normalize_split_label(raw: Any) -> str:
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


def _augment_real_split_episodes(
    episodes: Sequence[OracleEpisode],
    *,
    split: str,
    copies: int = 2,
    seed: int = 42,
    extra_stt_confusions: Mapping[str, Sequence[str]] | None = None,
) -> list[OracleEpisode]:
    """Create label-preserving STT + benign prior-history (`H:`) augmented views for a single split."""
    if copies <= 0 or not episodes:
        return []
    offset = _SPLIT_AUG_SEED_OFFSETS.get(split, 77_003)
    rng = random.Random(seed + offset)
    augmented: list[OracleEpisode] = []
    for ep in episodes:
        for copy_i in range(copies):
            aug_ep = augment_oracle_episode(
                rng,
                ep,
                source='real_aug',
                split=split,
                family='real_log_aug',
                allow_grammar_noise=False,
                allow_wrappers=(copy_i % 2 == 0),
                attach_history=True,
                extra_stt_confusions=extra_stt_confusions if split == 'train' else None,
            )
            augmented.append(aug_ep)
    return augmented


def _augment_real_train_episodes(
    episodes: Sequence[OracleEpisode],
    *,
    copies: int = 2,
    seed: int = 42,
) -> list[OracleEpisode]:
    """Backward-compatible wrapper for train real augmentation."""
    return _augment_real_split_episodes(episodes, split='train', copies=copies, seed=seed)


_VAL_TEST_CLUSTER_CAP = 4


def _cap_group_episodes(
    episodes: Sequence[OracleEpisode],
    *,
    split: str,
    max_take: int,
    max_eval_cluster_copies: int,
) -> list[OracleEpisode]:
    """Select up to `max_take` episodes from one skeleton group, enforcing per-cluster caps in `val`/`test`."""
    if max_take <= 0:
        return []
    if split == 'train':
        return list(episodes[:max_take])
    cap = min(max_eval_cluster_copies, max_take)
    ck_counts: dict[str, int] = {}
    chosen: list[OracleEpisode] = []
    for ep in episodes:
        ck = ep.cluster_key or fuzzy_canonical_command(ep.scenario.command)
        if ck_counts.get(ck, 0) >= max_eval_cluster_copies:
            continue
        ck_counts[ck] = ck_counts.get(ck, 0) + 1
        chosen.append(ep)
        if len(chosen) >= cap:
            break
    return chosen


def _sample_stratified_sim_episodes(
    targets: Mapping[str, int],
    *,
    seed: int,
    catalog: HouseCatalog,
    cluster_owner: dict[str, str],
    skeleton_owner: dict[str, str],
    max_eval_cluster_copies: int = _VAL_TEST_CLUSTER_CAP,
    train_stt_confusions: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, list[OracleEpisode]]:
    """Sample one pooled sim set and assign skeleton-grouped clusters via size-aware greedy stratification."""
    target_counts = {sp: max(0, int(targets.get(sp, 0))) for sp in VALID_SPLITS}
    active_splits = [sp for sp in VALID_SPLITS if target_counts[sp] > 0]
    result: dict[str, list[OracleEpisode]] = {sp: [] for sp in VALID_SPLITS}
    if not active_splits:
        return result

    total_target = sum(target_counts[sp] for sp in active_splits)
    oversample = 1.6 if total_target >= 200 else 2.2
    rng = random.Random(seed + 91_003)

    # 1. Sample an oversampled unaugmented pool once per active split so media_query pools stay split-disjoint.
    raw_pool: list[tuple[OracleEpisode, str | None]] = []
    for sp in active_splits:
        draw_n = max(64, int(math.ceil(target_counts[sp] * oversample)) + 32)
        drawn = sample_episodes(
            draw_n,
            seed=seed + _SIM_SEED_OFFSETS.get(sp, 0),
            catalog=catalog,
            media_split=sp,
            augment=False,
        )
        for ep in drawn:
            locked = sp if ep.family == 'media_query' else None
            raw_pool.append((ep, locked))

    # 2. Group all candidates globally by skeleton_cluster_key while honoring existing real/media split ownership.
    by_skeleton: dict[str, list[tuple[OracleEpisode, str | None]]] = defaultdict(list)
    for ep, locked in raw_pool:
        ck = ep.cluster_key or fuzzy_canonical_command(ep.scenario.command)
        sk = skeleton_cluster_key(ep.scenario.command) or ck
        if not sk:
            continue
        by_skeleton[sk].append((ep, locked))

    pinned_groups: list[tuple[str, tuple[str, str], str, list[OracleEpisode]]] = []
    unassigned_groups: list[tuple[str, tuple[str, str], list[OracleEpisode]]] = []
    stratum_pool_counts: Counter[tuple[str, str]] = Counter()
    stratum_group_counts: Counter[tuple[str, str]] = Counter()

    for sk, items in by_skeleton.items():
        owners: set[str] = set()
        sk_own = skeleton_owner.get(sk)
        if sk_own is not None:
            owners.add(sk_own)
        for ep, locked in items:
            ck = ep.cluster_key or fuzzy_canonical_command(ep.scenario.command)
            ck_own = cluster_owner.get(ck) if ck else None
            if ck_own is not None:
                owners.add(ck_own)
            if locked is not None:
                owners.add(locked)
        # Skip any group with conflicting pre-existing ownership across splits.
        if '__blocked__' in owners or len(owners) > 1:
            continue
        pinned_sp = next(iter(owners)) if len(owners) == 1 else None
        if pinned_sp is not None and pinned_sp not in active_splits:
            continue

        eps = [ep for ep, _ in items]
        rng.shuffle(eps)
        primary_dp = Counter((ep.domain or 'conversation', ep.pattern or 'direct') for ep in eps).most_common(1)[0][0]
        for ep in eps:
            stratum_pool_counts[(ep.domain or 'conversation', ep.pattern or 'direct')] += 1
        stratum_group_counts[primary_dp] += 1
        if pinned_sp is not None:
            pinned_groups.append((sk, primary_dp, pinned_sp, eps))
        else:
            unassigned_groups.append((sk, primary_dp, eps))

    grand_pool_total = max(1, sum(stratum_pool_counts.values()))
    stratum_target: dict[tuple[str, str], dict[str, float]] = {
        dp: {sp: (cnt / grand_pool_total) * target_counts[sp] for sp in active_splits}
        for dp, cnt in stratum_pool_counts.items()
    }

    assigned_split_total: dict[str, int] = {sp: 0 for sp in active_splits}
    assigned_dp: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: {sp: 0 for sp in active_splits})
    planned: dict[str, list[tuple[str, list[OracleEpisode]]]] = {sp: [] for sp in active_splits}

    def _commit_group(sk: str, chosen: list[OracleEpisode], sp: str) -> None:
        if not chosen:
            return
        planned[sp].append((sk, chosen))
        assigned_split_total[sp] += len(chosen)
        skeleton_owner.setdefault(sk, sp)
        for ep in chosen:
            dp = (ep.domain or 'conversation', ep.pattern or 'direct')
            assigned_dp[dp][sp] += 1
            ck = ep.cluster_key or fuzzy_canonical_command(ep.scenario.command)
            if ck:
                cluster_owner.setdefault(ck, sp)

    def _dp_quota(dp: tuple[str, str], sp: str) -> int:
        want = stratum_target[dp][sp]
        if want >= 0.4:
            return max(1, int(round(want)))
        return 1 if sp == 'train' else 0

    # 3. Place pinned groups (media_query & real-owned skeletons) up to their stratum quotas.
    rng.shuffle(pinned_groups)
    leftover_pinned: list[tuple[str, tuple[str, str], str, list[OracleEpisode]]] = []
    for sk, dp, pinned_sp, eps in pinned_groups:
        rem_split = target_counts[pinned_sp] - assigned_split_total[pinned_sp]
        rem_dp = _dp_quota(dp, pinned_sp) - assigned_dp[dp][pinned_sp]
        if rem_split <= 0 or rem_dp <= 0:
            leftover_pinned.append((sk, dp, pinned_sp, eps))
            continue
        chosen = _cap_group_episodes(
            eps,
            split=pinned_sp,
            max_take=min(rem_split, rem_dp),
            max_eval_cluster_copies=max_eval_cluster_copies,
        )
        _commit_group(sk, chosen, pinned_sp)

    # 4. Size-aware greedy stratified placement of unassigned groups (rarest strata first, largest groups first).
    unassigned_groups.sort(key=lambda item: (stratum_group_counts[item[1]], -len(item[2]), rng.random()))
    leftover_unassigned: list[tuple[str, tuple[str, str], list[OracleEpisode]]] = []
    for sk, dp, eps in unassigned_groups:
        best_sp: str | None = None
        best_score = float('-inf')
        best_chosen: list[OracleEpisode] = []
        for sp in active_splits:
            rem_split = target_counts[sp] - assigned_split_total[sp]
            rem_dp = _dp_quota(dp, sp) - assigned_dp[dp][sp]
            if rem_split <= 0 or rem_dp <= 0:
                continue
            cand = _cap_group_episodes(
                eps,
                split=sp,
                max_take=min(rem_split, rem_dp),
                max_eval_cluster_copies=max_eval_cluster_copies,
            )
            if not cand:
                continue
            want_dp = max(1.0, stratum_target[dp][sp])
            cur_dp = assigned_dp[dp][sp]
            cov_bonus = 2.0 if cur_dp == 0 else 0.0
            rel_need = (stratum_target[dp][sp] - cur_dp) / want_dp
            split_need = rem_split / max(1.0, float(target_counts[sp]))
            waste = (len(eps) - len(cand)) / max(1, len(eps))
            waste_pen = (0.10 if cur_dp == 0 else 0.35) * waste
            score = cov_bonus + rel_need + 0.25 * split_need - waste_pen
            if score > best_score:
                best_score = score
                best_sp = sp
                best_chosen = cand
        if best_sp is None:
            leftover_unassigned.append((sk, dp, eps))
        else:
            _commit_group(sk, best_chosen, best_sp)

    # 5. Top-up pass for any split still below its target count using remaining unassigned/pinned groups.
    for sp in active_splits:
        if assigned_split_total[sp] >= target_counts[sp]:
            continue
        # Prioritize strata with lowest current fill relative to target.
        topup_candidates: list[tuple[bool, int, str, tuple[str, str], list[OracleEpisode]]] = []
        for idx, (sk, dp, eps) in enumerate(leftover_unassigned):
            topup_candidates.append((False, idx, sk, dp, eps))
        for idx, (sk, dp, pinned_sp, eps) in enumerate(leftover_pinned):
            if pinned_sp == sp:
                topup_candidates.append((True, idx, sk, dp, eps))
        used_unassigned: set[int] = set()
        topup_candidates.sort(
            key=lambda item: (
                assigned_dp[item[3]][sp] / max(0.5, stratum_target[item[3]][sp]),
                -len(item[4]),
                rng.random(),
            )
        )
        for is_pin, idx, sk, dp, eps in topup_candidates:
            rem_split = target_counts[sp] - assigned_split_total[sp]
            if rem_split <= 0:
                break
            if sk in skeleton_owner and skeleton_owner[sk] != sp:
                continue
            chosen = _cap_group_episodes(
                eps,
                split=sp,
                max_take=rem_split,
                max_eval_cluster_copies=max_eval_cluster_copies,
            )
            if chosen:
                _commit_group(sk, chosen, sp)
                if not is_pin:
                    used_unassigned.add(idx)
        if used_unassigned:
            leftover_unassigned = [g for i, g in enumerate(leftover_unassigned) if i not in used_unassigned]

    # 6. Augment each split's assigned episodes while guarding post-aug cluster & skeleton keys against cross-split drift.
    for sp in active_splits:
        aug_rng = random.Random(seed + _SIM_SEED_OFFSETS.get(sp, 0) + 555_001)
        for sk, eps_chosen in planned[sp]:
            for base_ep in eps_chosen:
                aug_ep = augment_oracle_episode(
                    aug_rng,
                    base_ep,
                    source='sim',
                    split=sp,
                    allow_grammar_noise=True,
                    allow_wrappers=True,
                    attach_history=True,
                    extra_stt_confusions=train_stt_confusions if sp == 'train' else None,
                )
                post_ck = fuzzy_canonical_command(aug_ep.scenario.command)
                post_sk = skeleton_cluster_key(aug_ep.scenario.command)
                ck_conflict = bool(post_ck and cluster_owner.get(post_ck, sp) != sp)
                sk_conflict = bool(post_sk and skeleton_owner.get(post_sk, sp) != sp)
                if ck_conflict or sk_conflict:
                    # Retry without grammar/wrapper mutations so the episode stays inside its own base cluster.
                    aug_ep = augment_oracle_episode(
                        aug_rng,
                        base_ep,
                        source='sim',
                        split=sp,
                        allow_grammar_noise=False,
                        allow_wrappers=False,
                        attach_history=True,
                    )
                    post_ck = fuzzy_canonical_command(aug_ep.scenario.command)
                    post_sk = skeleton_cluster_key(aug_ep.scenario.command)
                    if (post_ck and cluster_owner.get(post_ck, sp) != sp) or (
                        post_sk and skeleton_owner.get(post_sk, sp) != sp
                    ):
                        continue
                if post_ck:
                    cluster_owner.setdefault(post_ck, sp)
                if post_sk:
                    skeleton_owner.setdefault(post_sk, sp)
                result[sp].append(aug_ep)

    return result


def build_agentic_dataset_bundle(
    *,
    out_path: Path,
    n_sim_train: int = 1600,
    n_sim_val: int = 200,
    n_sim_test: int = 0,
    val_pct: float = 10.0,
    test_pct: float = 10.0,
    accepted_real_path: Path | None = None,
    rejected_real_path: Path | None = None,
    harness_gaps_path: Path | None = None,
    augmented_path: Path | None = None,
    split_map: Mapping[str, Any] | None = None,
    stt_confusions: Mapping[str, Sequence[str]] | None = None,
    seed: int = 42,
    context_mode: str = DEFAULT_CONTEXT_MODE,
    catalog: HouseCatalog | None = None,
    report_path: Path | None = None,
    cache_dir: Path | None = None,
    real_aug_copies: int | None = None,
    real_train_aug_copies: int = 2,
    fail_on_leakage: bool = True,
) -> dict[str, Any]:
    """Build symmetrical, leak-free train/val/test streams into one `.pt` bundle with hard leakage checks."""
    del cache_dir  # Sim episodes are routed by cluster ownership and augmented per split.
    t0 = time.perf_counter()
    mode = normalize_context_mode(context_mode)
    cat = catalog or load_house_catalog()
    out_file = Path(out_path)
    report_file = Path(report_path) if report_path is not None else (out_file.parent / 'dataset_report.json')
    eff_aug_copies = int(real_train_aug_copies if real_aug_copies is None else real_aug_copies)

    val_frac = max(0.0, min(0.45, float(val_pct) / 100.0))
    test_frac = max(0.0, min(0.45, float(test_pct) / 100.0))

    # Parse flat or structured split_map (`{turn_id_or_cluster: split}` or `{"turn_splits": ..., "cluster_splits": ...}`).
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

    # 1. Load ALL real records (`accepted_real`, `rejected_real`, `harness_gaps`) and assign splits.
    accepted_records = _read_jsonl(Path(accepted_real_path)) if (accepted_real_path and Path(accepted_real_path).is_file()) else []
    rejected_records = _read_jsonl(Path(rejected_real_path)) if (rejected_real_path and Path(rejected_real_path).is_file()) else []
    gap_records = _read_jsonl(Path(harness_gaps_path)) if (harness_gaps_path and Path(harness_gaps_path).is_file()) else []

    real_eps_by_split: dict[str, list[OracleEpisode]] = {s: [] for s in VALID_SPLITS}
    real_turn_splits: dict[str, str] = {}
    real_fuzzy_splits: dict[str, set[str]] = {}
    real_skeleton_splits: dict[str, set[str]] = {}
    real_id_splits: dict[str, set[str]] = {}
    cluster_owner: dict[str, str] = dict(cluster_split_map)
    skeleton_owner: dict[str, str] = {}
    for ck_key, sp_val in cluster_split_map.items():
        sk_key = skeleton_cluster_key(ck_key)
        if sk_key:
            prev = skeleton_owner.get(sk_key)
            if prev is None:
                skeleton_owner[sk_key] = sp_val
            elif prev != sp_val:
                skeleton_owner[sk_key] = '__blocked__'

    def _resolve_real_split(rec: Mapping[str, Any], tid: str, ck: str, sk: str) -> str:
        if tid in turn_split_map:
            return turn_split_map[tid]
        if ck in cluster_split_map:
            return cluster_split_map[ck]
        rec_sp = _normalize_split_label(rec.get('split'))
        if rec_sp:
            return rec_sp
        if sk and sk in skeleton_owner and skeleton_owner[sk] in VALID_SPLITS:
            return skeleton_owner[sk]
        route_key = sk or ck
        return cluster_owner_split(route_key, val_frac=val_frac, test_frac=test_frac, seed=seed, known_splits=cluster_owner)

    def _record_skeleton_owner(sk: str, sp: str) -> None:
        if not sk:
            return
        real_skeleton_splits.setdefault(sk, set()).add(sp)
        prev = skeleton_owner.get(sk)
        if prev is None:
            skeleton_owner[sk] = sp
        elif prev != sp:
            skeleton_owner[sk] = '__blocked__'

    skipped_real_malformed = 0
    for idx, rec in enumerate(accepted_records):
        if _validate_record_trajectory(rec) is not None:
            skipped_real_malformed += 1
            continue
        tid = str(rec.get('turn_id') or rec.get('id') or f'real_{idx}')
        cmd = str(rec.get('command') or '').strip()
        ck = str(rec.get('cluster_key') or '').strip() or fuzzy_canonical_command(cmd) or tid
        sk = skeleton_cluster_key(cmd) or ck
        sp = _resolve_real_split(rec, tid, ck, sk)
        ep = accepted_record_to_episode(
            rec,
            cat,
            seed=seed + idx,
            source='real',
            split=sp,
            cluster_key=ck,
        )
        real_eps_by_split[sp].append(ep)
        real_turn_splits[tid] = sp
        real_id_splits.setdefault(tid, set()).add(sp)
        real_fuzzy_splits.setdefault(ck, set()).add(sp)
        cluster_owner.setdefault(ck, sp)
        _record_skeleton_owner(sk, sp)

    for kind_prefix, extra_list in (('rej', rejected_records), ('gap', gap_records)):
        for idx, rec in enumerate(extra_list):
            tid = str(rec.get('turn_id') or rec.get('id') or f'{kind_prefix}_{idx}')
            cmd = str(rec.get('command') or '').strip()
            ck = str(rec.get('cluster_key') or '').strip() or fuzzy_canonical_command(cmd) or tid
            sk = skeleton_cluster_key(cmd) or ck
            sp = _resolve_real_split(rec, tid, ck, sk)
            real_turn_splits.setdefault(tid, sp)
            real_id_splits.setdefault(tid, set()).add(sp)
            if ck:
                real_fuzzy_splits.setdefault(ck, set()).add(sp)
                cluster_owner.setdefault(ck, sp)
            _record_skeleton_owner(sk, sp)

    # 2. Train-only real STT + history augmentation (`real_aug`), leaving val/test uninflated.
    train_stt_map: dict[str, list[str]] = {
        str(k): [str(v) for v in reps if str(v).strip()]
        for k, reps in (stt_confusions or {}).items()
        if str(k).strip() and reps
    }
    real_aug_by_split: dict[str, list[OracleEpisode]] = {s: [] for s in VALID_SPLITS}
    dropped_collisions: list[dict[str, Any]] = []
    raw_train_aug = _augment_real_split_episodes(
        real_eps_by_split['train'],
        split='train',
        copies=eff_aug_copies,
        seed=seed,
        extra_stt_confusions=train_stt_map or None,
    )
    for ep in raw_train_aug:
        post_ck = fuzzy_canonical_command(ep.scenario.command)
        post_sk = skeleton_cluster_key(ep.scenario.command)
        owner = cluster_owner.get(post_ck)
        sk_own = skeleton_owner.get(post_sk)
        if (owner is not None and owner != 'train') or (sk_own is not None and sk_own != 'train'):
            dropped_collisions.append({
                'source': 'real_aug',
                'split': 'train',
                'collided_split': owner if (owner is not None and owner != 'train') else (sk_own or ''),
                'cluster_key': post_ck,
                'command': ep.scenario.command,
            })
            continue
        if post_ck:
            cluster_owner.setdefault(post_ck, 'train')
        if post_sk:
            skeleton_owner.setdefault(post_sk, 'train')
        real_aug_by_split['train'].append(ep)

    # 3. Route LLM-augmented episodes (`fail_*` bound to parent turn_id split, `cap_*` clustered) & drop malformed/collisions.
    aug_records = _read_jsonl(Path(augmented_path)) if (augmented_path and Path(augmented_path).is_file()) else []
    llm_aug_by_split: dict[str, list[OracleEpisode]] = {s: [] for s in VALID_SPLITS}
    aug_lineage: list[tuple[str, str, str]] = []  # (turn_id, parent_turn_id, split)
    skipped_aug_malformed = 0

    for idx, rec in enumerate(aug_records):
        if rec.get('verdict', 'accept') != 'accept':
            continue
        cmd = str(rec.get('command') or '').strip()
        if not cmd:
            skipped_aug_malformed += 1
            continue
        if _validate_record_trajectory(rec) is not None:
            skipped_aug_malformed += 1
            continue
        tid = str(rec.get('turn_id') or rec.get('id') or f'aug_{idx}')
        ck = str(rec.get('cluster_key') or '').strip() or fuzzy_canonical_command(cmd)
        sk = skeleton_cluster_key(cmd) or ck
        if not ck:
            continue
        skind = str(rec.get('source_kind') or '')
        is_fail = (skind == 'llm_failure_sibling') or tid.startswith('fail_')
        parent_tid = _resolve_fail_parent_turn_id(rec) if is_fail else None

        sk_existing = skeleton_owner.get(sk)
        sk_valid_existing = sk_existing if sk_existing in VALID_SPLITS else None

        if is_fail and parent_tid and parent_tid in real_turn_splits:
            target_sp = real_turn_splits[parent_tid]
        elif is_fail:
            target_sp = _normalize_split_label(rec.get('split')) or cluster_owner.get(ck) or sk_valid_existing or 'train'
        else:
            target_sp = (
                cluster_owner.get(ck)
                or sk_valid_existing
                or _normalize_split_label(rec.get('split'))
                or cluster_owner_split(sk, val_frac=val_frac, test_frac=test_frac, seed=seed, known_splits=cluster_owner)
            )

        owner = cluster_owner.get(ck)
        if (owner is not None and owner != target_sp) or (sk_existing is not None and sk_existing != target_sp):
            dropped_collisions.append({
                'source': 'llm_aug',
                'turn_id': tid,
                'parent_turn_id': parent_tid or '',
                'split': target_sp,
                'collided_split': owner if (owner is not None and owner != target_sp) else (sk_existing or ''),
                'cluster_key': ck,
                'command': cmd,
            })
            continue

        cluster_owner.setdefault(ck, target_sp)
        skeleton_owner.setdefault(sk, target_sp)
        tagged_rec = dict(rec)
        if rec.get('capability_tag'):
            tagged_rec['family'] = str(rec['capability_tag'])
        ep = accepted_record_to_episode(
            tagged_rec,
            cat,
            seed=seed + 50_000 + idx,
            source='llm_aug',
            split=target_sp,
            cluster_key=ck,
        )
        llm_aug_by_split[target_sp].append(ep)
        if parent_tid:
            aug_lineage.append((tid, parent_tid, target_sp))

    # 4. Size-aware stratified cluster-routed procedural sim episodes across train, val, and test.
    sim_by_split: dict[str, list[OracleEpisode]] = _sample_stratified_sim_episodes(
        {'train': int(n_sim_train), 'val': int(n_sim_val), 'test': int(n_sim_test)},
        seed=seed,
        catalog=cat,
        cluster_owner=cluster_owner,
        skeleton_owner=skeleton_owner,
        train_stt_confusions=train_stt_map or None,
    )

    # 5. Assemble final per-split episode lists & drop any remaining post-aug generated cross-split collisions.
    raw_split_eps: dict[str, list[OracleEpisode]] = {
        sp: [
            *real_eps_by_split[sp],
            *real_aug_by_split[sp],
            *llm_aug_by_split[sp],
            *sim_by_split[sp],
        ]
        for sp in VALID_SPLITS
    }

    # Build authoritative real fuzzy & skeleton sets per split, then scrub colliding generated episodes.
    final_eps: dict[str, list[OracleEpisode]] = {sp: [] for sp in VALID_SPLITS}
    seen_fuzzy_by_split: dict[str, set[str]] = {sp: set() for sp in VALID_SPLITS}
    seen_skeleton_by_split: dict[str, set[str]] = {sp: set() for sp in VALID_SPLITS}
    for ck, sps in real_fuzzy_splits.items():
        for sp in sps:
            seen_fuzzy_by_split[sp].add(ck)
    for sk, sps in real_skeleton_splits.items():
        for sp in sps:
            seen_skeleton_by_split[sp].add(sk)

    # First keep all real episodes (real collisions will be caught by leakage_check below),
    # then filter generated episodes (`real_aug`, `llm_aug`, `sim`) against other splits.
    for sp in VALID_SPLITS:
        for ep in raw_split_eps[sp]:
            ck = fuzzy_canonical_command(ep.scenario.command)
            sk = skeleton_cluster_key(ep.scenario.command)
            if ep.source == 'real':
                final_eps[sp].append(ep)
                if ck:
                    seen_fuzzy_by_split[sp].add(ck)
                if sk:
                    seen_skeleton_by_split[sp].add(sk)
                continue
            collided_with = [
                other for other in VALID_SPLITS
                if other != sp and (
                    (ck and ck in seen_fuzzy_by_split[other])
                    or (sk and sk in seen_skeleton_by_split[other])
                )
            ]
            if collided_with:
                dropped_collisions.append({
                    'source': ep.source,
                    'split': sp,
                    'collided_split': collided_with[0],
                    'cluster_key': ck,
                    'command': ep.scenario.command,
                })
                continue
            final_eps[sp].append(ep)
            if ck:
                seen_fuzzy_by_split[sp].add(ck)
            if sk:
                seen_skeleton_by_split[sp].add(sk)

    # 6. Hard-fail cross-split leakage check across all pairs: (train, val), (train, test), (val, test).
    fuzzy_sets: dict[str, set[str]] = {sp: set(seen_fuzzy_by_split[sp]) for sp in VALID_SPLITS}
    skeleton_sets: dict[str, set[str]] = {sp: set(seen_skeleton_by_split[sp]) for sp in VALID_SPLITS}
    cluster_sets: dict[str, set[str]] = {
        sp: {ep.cluster_key for ep in final_eps[sp] if ep.cluster_key}
        for sp in VALID_SPLITS
    }
    leak_details: list[dict[str, Any]] = []
    leaked_commands_set: set[str] = set()
    leaked_ids_set: set[str] = set()
    fuzzy_collision_count = 0
    cluster_collision_count = 0
    skeleton_collision_count = 0
    lineage_collision_count = 0

    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        f_overlap = sorted(fuzzy_sets[a] & fuzzy_sets[b])
        if f_overlap:
            fuzzy_collision_count += len(f_overlap)
            leaked_commands_set.update(f_overlap)
            leak_details.append({'type': 'fuzzy', 'pair': f'{a}-{b}', 'count': len(f_overlap), 'samples': f_overlap[:10]})
        c_overlap = sorted(cluster_sets[a] & cluster_sets[b])
        if c_overlap:
            cluster_collision_count += len(c_overlap)
            leak_details.append({'type': 'cluster', 'pair': f'{a}-{b}', 'count': len(c_overlap), 'samples': c_overlap[:10]})
        s_overlap = sorted(skeleton_sets[a] & skeleton_sets[b])
        if s_overlap:
            skeleton_collision_count += len(s_overlap)
            leak_details.append({'type': 'skeleton', 'pair': f'{a}-{b}', 'count': len(s_overlap), 'samples': s_overlap[:10]})

    for tid, sps in real_id_splits.items():
        if len(sps) > 1:
            lineage_collision_count += 1
            leaked_ids_set.add(tid)
            leak_details.append({'type': 'turn_id', 'turn_id': tid, 'splits': sorted(sps)})

    for child_tid, parent_tid, child_sp in aug_lineage:
        parent_sp = real_turn_splits.get(parent_tid)
        if parent_sp and parent_sp != child_sp:
            lineage_collision_count += 1
            leaked_ids_set.add(child_tid)
            leak_details.append({
                'type': 'lineage',
                'turn_id': child_tid,
                'parent_turn_id': parent_tid,
                'child_split': child_sp,
                'parent_split': parent_sp,
            })

    leakage_passed = (fuzzy_collision_count == 0) and (cluster_collision_count == 0) and (lineage_collision_count == 0)
    leakage_check: dict[str, Any] = {
        'passed': leakage_passed,
        'fuzzy_collisions': fuzzy_collision_count,
        'cluster_collisions': cluster_collision_count,
        'skeleton_collisions': skeleton_collision_count,
        'lineage_collisions': lineage_collision_count,
        'details': leak_details[:50],
    }

    # 7. Materialize train/val specialist examples & compute exact per-split / per-source / per-category counts.
    train_eps = final_eps['train']
    val_eps = final_eps['val']
    test_eps = final_eps['test']

    train_s, train_set, train_speak = materialize_dataset(train_eps, context_mode=mode) if train_eps else ([], [], [])
    val_s, val_set, val_speak = materialize_dataset(val_eps, context_mode=mode) if val_eps else ([], [], [])

    heldout_fuzzy_keys = sorted(fuzzy_sets['val'] | fuzzy_sets['test'])

    splits_summary: dict[str, Any] = {}
    by_domain_pattern: dict[str, dict[str, int]] = {}
    by_domain: dict[str, dict[str, int]] = {}
    by_pattern: dict[str, dict[str, int]] = {}
    for sp in VALID_SPLITS:
        eps = final_eps[sp]
        src_counts = {
            'real': sum(1 for ep in eps if ep.source == 'real'),
            'real_aug': sum(1 for ep in eps if ep.source == 'real_aug'),
            'llm_aug': sum(1 for ep in eps if ep.source == 'llm_aug'),
            'sim': sum(1 for ep in eps if ep.source == 'sim'),
        }
        splits_summary[sp] = {'total': len(eps), 'by_source': src_counts}
        cat_counts: dict[str, int] = {}
        dom_counts: dict[str, int] = {}
        pat_counts: dict[str, int] = {}
        for ep in eps:
            dom = ep.domain or 'conversation'
            pat = ep.pattern or 'direct'
            cat_key = f'{dom}:{pat}'
            cat_counts[cat_key] = cat_counts.get(cat_key, 0) + 1
            dom_counts[dom] = dom_counts.get(dom, 0) + 1
            pat_counts[pat] = pat_counts.get(pat, 0) + 1
        by_domain_pattern[sp] = dict(sorted(cat_counts.items()))
        by_domain[sp] = dict(sorted(dom_counts.items()))
        by_pattern[sp] = dict(sorted(pat_counts.items()))

    elapsed_sec = round(time.perf_counter() - t0, 2)
    report: dict[str, Any] = {
        'context_mode': mode,
        'seed': int(seed),
        'val_pct': float(val_pct),
        'test_pct': float(test_pct),
        'n_sim_train': int(n_sim_train),
        'n_sim_val': int(n_sim_val),
        'n_sim_test': int(n_sim_test),
        'mined_stt_confusions': len(train_stt_map),
        'build_seconds': elapsed_sec,
        'leakage_ok': leakage_passed,
        'leakage_check': leakage_check,
        'leaked_commands': sorted(leaked_commands_set)[:25],
        'leaked_ids': sorted(leaked_ids_set)[:25],
        'splits': splits_summary,
        'by_domain_pattern': by_domain_pattern,
        'category_counts': by_domain_pattern,
        'by_domain': by_domain,
        'by_pattern': by_pattern,
        'dropped_collisions': {
            'total': len(dropped_collisions),
            'real_aug': sum(1 for d in dropped_collisions if d.get('source') == 'real_aug'),
            'llm_aug': sum(1 for d in dropped_collisions if d.get('source') == 'llm_aug'),
            'sim': sum(1 for d in dropped_collisions if d.get('source') == 'sim'),
            'samples': dropped_collisions[:25],
        },
        'real_counts': {
            'total': len(accepted_records),
            'accepted': len(accepted_records),
            'skipped_malformed': skipped_real_malformed,
            'rejected': len(rejected_records),
            'harness_gaps': len(gap_records),
            'train': splits_summary['train']['by_source']['real'],
            'val': splits_summary['val']['by_source']['real'],
            'test': splits_summary['test']['by_source']['real'],
        },
        'augmented_counts': {
            'total': len(aug_records),
            'train': splits_summary['train']['by_source']['llm_aug'],
            'val': splits_summary['val']['by_source']['llm_aug'],
            'test': splits_summary['test']['by_source']['llm_aug'],
            'skipped_malformed': skipped_aug_malformed,
            'skipped_leakage': sum(1 for d in dropped_collisions if d.get('source') == 'llm_aug'),
            'dropped_collisions': len(dropped_collisions),
        },
        'sim_counts': {
            'train_episodes': splits_summary['train']['by_source']['sim'],
            'val_episodes': splits_summary['val']['by_source']['sim'],
            'test_episodes': splits_summary['test']['by_source']['sim'],
        },
        'total_counts': {
            'train_episodes': len(train_eps),
            'val_episodes': len(val_eps),
            'test_episodes': len(test_eps),
            'train_stepper': len(train_s),
            'train_set_state': len(train_set),
            'train_speak_state': len(train_speak),
            'val_stepper': len(val_s),
            'val_set_state': len(val_set),
            'val_speak_state': len(val_speak),
            'heldout_fuzzy_keys': len(heldout_fuzzy_keys),
        },
        'bundle_path': str(out_file),
    }

    atomic_write(report_file, json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    if fail_on_leakage and not leakage_passed:
        raise ValueError(
            f"Dataset cross-split leakage detected: fuzzy={fuzzy_collision_count}, "
            f"cluster={cluster_collision_count}, lineage={lineage_collision_count}"
        )

    bundle: dict[str, Any] = {
        'context_mode': mode,
        'n_train': int(n_sim_train),
        'n_val': int(n_sim_val),
        'n_test': int(n_sim_test),
        'seed': int(seed),
        'train_eps': train_eps,
        'val_eps': val_eps,
        'test_eps': test_eps,
        'heldout_fuzzy_keys': heldout_fuzzy_keys,
        'train_s': train_s,
        'train_set': train_set,
        'train_speak': train_speak,
        'val_s': val_s,
        'val_set': val_set,
        'val_speak': val_speak,
        'stt_confusions': train_stt_map,
        'meta': report,
    }
    _atomic_torch_save(out_file, bundle)
    return report


def _cli_build_bundle(args: argparse.Namespace) -> int:
    split_map: dict[str, Any] | None = None
    if args.split_map is not None and args.split_map.is_file():
        loaded = json.loads(args.split_map.read_text(encoding='utf-8'))
        if isinstance(loaded, dict):
            split_map = loaded

    stt_confusions: dict[str, Any] | None = None
    if args.stt_confusions is not None and args.stt_confusions.is_file():
        loaded_stt = json.loads(args.stt_confusions.read_text(encoding='utf-8'))
        if isinstance(loaded_stt, dict):
            stt_confusions = loaded_stt

    report = build_agentic_dataset_bundle(
        out_path=args.out,
        n_sim_train=args.n_sim_train,
        n_sim_val=args.n_sim_val,
        n_sim_test=args.n_sim_test,
        val_pct=args.val_pct,
        test_pct=args.test_pct,
        accepted_real_path=args.accepted_real,
        rejected_real_path=args.rejected_real,
        harness_gaps_path=args.harness_gaps,
        augmented_path=args.augmented,
        split_map=split_map,
        stt_confusions=stt_confusions,
        seed=args.seed,
        context_mode=args.context_mode,
        report_path=args.report_out,
        real_aug_copies=args.real_aug_copies,
        fail_on_leakage=args.fail_on_leakage,
    )
    print(json.dumps(report, indent=2), flush=True)
    return 0


def _cli_verify_real(args: argparse.Namespace) -> int:
    records = _read_jsonl(args.input_path) if args.input_path.is_file() else []
    report = verify_accepted_real_records(records, context_mode=args.context_mode, seed=args.seed)

    if args.out_valid is not None:
        args.out_valid.parent.mkdir(parents=True, exist_ok=True)
        with args.out_valid.open('w', encoding='utf-8') as fh:
            for rec in report['valid_records']:
                fh.write(json.dumps(rec, ensure_ascii=False) + '\n')

    summary = {k: v for k, v in report.items() if k != 'valid_records'}
    if args.report_out is not None:
        atomic_write(args.report_out, json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if report['failed'] == 0 or args.allow_failures else 1


def _cli_check_consistency(args: argparse.Namespace) -> int:
    records: list[dict[str, Any]] = []
    for p in args.inputs:
        if p.is_file():
            records.extend(_read_jsonl(p))
    report = check_episode_consistency(records)
    if args.report_out is not None:
        atomic_write(args.report_out, json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report['ok'] or args.allow_conflicts else 1


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint supporting `build-bundle`, `verify-real`, and `check-consistency` subcommands."""
    parser = argparse.ArgumentParser(description='Agentic real-episode conversion, verification, and dataset bundling.')
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_build = sub.add_parser('build-bundle', help='Build a combined sim + curated real + augmented .pt dataset bundle.')
    p_build.add_argument('--out', type=Path, required=True, help='Output .pt bundle path')
    p_build.add_argument('--n-sim-train', type=int, default=1600)
    p_build.add_argument('--n-sim-val', type=int, default=200)
    p_build.add_argument('--n-sim-test', type=int, default=0)
    p_build.add_argument('--val-pct', type=float, default=10.0)
    p_build.add_argument('--test-pct', type=float, default=10.0)
    p_build.add_argument('--real-aug-copies', type=int, default=2)
    p_build.add_argument('--accepted-real', type=Path, default=None, help='Optional curated real JSONL path')
    p_build.add_argument('--rejected-real', type=Path, default=None, help='Optional rejected real JSONL path')
    p_build.add_argument('--harness-gaps', type=Path, default=None, help='Optional harness gaps JSONL path')
    p_build.add_argument('--augmented', type=Path, default=None, help='Optional verified LLM-augmented episodes JSONL path')
    p_build.add_argument('--split-map', type=Path, default=None, help='Optional JSON split map (turn_id/cluster_key -> split)')
    p_build.add_argument('--stt-confusions', type=Path, default=None, help='Optional train-only mined STT confusion JSON map')
    p_build.add_argument('--seed', type=int, default=42)
    p_build.add_argument('--context-mode', default=DEFAULT_CONTEXT_MODE)
    p_build.add_argument('--report-out', type=Path, default=None, help='Optional dataset_report.json path')
    p_build.add_argument('--no-fail-on-leakage', action='store_false', dest='fail_on_leakage', default=True)
    p_build.set_defaults(func=_cli_build_bundle)

    p_verify = sub.add_parser('verify-real', help='Verify curated real records through SimulatedHATools / AgenticEnv.')
    p_verify.add_argument('--in', dest='input_path', type=Path, required=True, help='Input curated real JSONL path')
    p_verify.add_argument('--context-mode', default=DEFAULT_CONTEXT_MODE)
    p_verify.add_argument('--seed', type=int, default=0)
    p_verify.add_argument('--out-valid', type=Path, default=None, help='Optional JSONL path for passing records')
    p_verify.add_argument('--report-out', type=Path, default=None, help='Optional JSON report path')
    p_verify.add_argument('--allow-failures', action='store_true', help='Exit 0 even if some records fail verification')
    p_verify.set_defaults(func=_cli_verify_real)

    p_cons = sub.add_parser('check-consistency', help='Check cross-turn oracle consistency and semantic weather rules.')
    p_cons.add_argument('--in', dest='inputs', type=Path, action='append', required=True, help='Input JSONL path(s)')
    p_cons.add_argument('--report-out', type=Path, default=None, help='Optional JSON report path')
    p_cons.add_argument('--allow-conflicts', action='store_true', help='Exit 0 even if conflicts are found')
    p_cons.set_defaults(func=_cli_check_consistency)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == '__main__':
    raise SystemExit(main())
