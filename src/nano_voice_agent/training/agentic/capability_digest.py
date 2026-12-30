"""Auto-generated Harness Capability Digest (single source of truth for curation, augmentation, and staleness)."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any

# Ensure voice-harness root is importable when invoked as a script.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from nano_voice_agent.config import atomic_write
from nano_voice_agent.entities.entity import Entity
from nano_voice_agent.entities.light import AllLightsEntity, AreaLightsEntity, LightEntity
from nano_voice_agent.sim.ha_sim import SimulatedHATools
from nano_voice_agent.sim.catalog import (
    DEFAULT_CATALOG_PATH,
    HouseCatalog,
    load_house_catalog,
    sample_house_episode_state,
)

DIGEST_SCHEMA_VERSION = 1


def _canonical_sha256(obj: Any) -> str:
    """Return deterministic SHA-256 hex digest of a JSON-serializable object."""
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def _summarize_questions(qmap: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize Entity.questions() into compact schema entries (type + choice keys)."""
    out: dict[str, Any] = {}
    for qname, spec in qmap.items():
        if not isinstance(spec, Mapping):
            continue
        qtype = str(spec.get('type') or '')
        entry: dict[str, Any] = {'type': qtype}
        if qtype == 'choice' and isinstance(spec.get('choices'), Mapping):
            choices = list(spec['choices'].keys())
            # Keep large numeric ranges concise while preserving exact bounds and step.
            if len(choices) > 15 and all(c.lstrip('-').isdigit() for c in choices):
                entry['range'] = [choices[0], choices[-1]]
                entry['count'] = len(choices)
            else:
                entry['choices'] = choices
        out[qname] = entry
    return out


def _light_hardware_cap(static_attrs: Mapping[str, Any]) -> str:
    """Classify a light's hardware capability from `supported_color_modes`."""
    modes = {str(m).lower() for m in (static_attrs.get('supported_color_modes') or [])}
    has_rgb = bool(modes & {'rgb', 'xy', 'hs', 'rgbw', 'rgbww'})
    has_ct = 'color_temp' in modes
    if has_rgb and has_ct:
        return 'color+temp'
    if has_ct:
        return 'temp_only'
    if has_rgb:
        return 'rgb_only'
    return 'brightness_only'


def _domain_group_key(ent: Entity) -> str:
    """Map an entity instance to a stable capability group key for per-domain diffing."""
    cls_name = type(ent).__name__
    if cls_name in ('WeatherCurrentEntity', 'WeatherHourlyEntity', 'WeatherDailyEntity'):
        return f'weather:{cls_name}'
    if cls_name in ('LightEntity', 'AreaLightsEntity', 'AllLightsEntity'):
        return f'light:{cls_name}'
    return f'{ent.domain}:{cls_name}'


def build_capability_digest(
    catalog: HouseCatalog | None = None,
    *,
    catalog_path: Path | None = None,
) -> dict[str, Any]:
    """Introspect live entity classes against `house_catalog.json` into a deterministic capability digest."""
    cat = catalog or load_house_catalog(catalog_path or DEFAULT_CATALOG_PATH)
    home = sample_house_episode_state(cat, random.Random(0))
    sim_tools = SimulatedHATools(home.initial_states, home.forecasts)
    entities = home.build_entities(sim_tools)

    # Index catalog static metadata for hardware capability reporting.
    base_by_id = {b.entity_id: b for b in cat.entities}

    # 1. Areas summary.
    areas = [{'area_id': a.area_id, 'name': a.name} for a in cat.areas]

    # 2. Per-entity records & per-class schemas/rules.
    entity_rows: list[dict[str, Any]] = []
    schemas_by_class: dict[str, dict[str, Any]] = {}
    grouped_entities: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for ent in entities:
        eid = ent.id
        cls = type(ent)
        cls_name = cls.__name__
        gkey = _domain_group_key(ent)
        base_spec = base_by_id.get(eid)
        static_attrs = dict(base_spec.static_attrs) if base_spec else {}

        # Probe entity's exact question & speak_question schemas using live simulated state.
        ent_state = home.initial_states.get(eid) or ent.static_attrs
        if isinstance(ent, (AreaLightsEntity, AllLightsEntity)):
            ent_state = {lid: home.initial_states.get(lid, {}) for lid in ent.affected_entity_ids()}
        q_schema = _summarize_questions(ent.questions(ent_state))
        speak_qs = list(ent.speak_questions().keys())

        if cls_name not in schemas_by_class:
            routing_rules = list(getattr(cls, 'ROUTING_RULES', ()))
            output_policy = str(getattr(cls, 'OUTPUT_POLICY', '') or '').strip()
            schemas_by_class[cls_name] = {
                'class': cls_name,
                'domain': ent.domain,
                'group_key': gkey,
                'readable_properties': [p.name for p in ent.readable_properties],
                'writable_properties': [p.name for p in ent.writable_properties],
                'set_state_schema': q_schema,
                'speak_state_questions': speak_qs,
                'routing_rules': routing_rules,
                'output_policy': output_policy,
            }
        else:
            # Merge union of any entity-specific questions (e.g. lights with color vs brightness-only).
            existing_set = schemas_by_class[cls_name]['set_state_schema']
            for qk, qv in q_schema.items():
                existing_set.setdefault(qk, qv)
            for sq in speak_qs:
                if sq not in schemas_by_class[cls_name]['speak_state_questions']:
                    schemas_by_class[cls_name]['speak_state_questions'].append(sq)

        row: dict[str, Any] = {
            'entity_id': eid,
            'friendly_name': ent.friendly_name,
            'class': cls_name,
            'domain': ent.domain,
            'area_id': ent.area_id,
            'can_write': bool(ent.writable_properties),
            'can_speak': bool(speak_qs),
        }
        if isinstance(ent, LightEntity):
            row['hardware_cap'] = _light_hardware_cap(static_attrs)
            if ent.member_ids:
                row['group_members'] = len(ent.member_ids)
        elif isinstance(ent, (AreaLightsEntity, AllLightsEntity)):
            row['member_lights'] = len(ent.lights)
        if getattr(ent, 'ma_entity_id', None):
            row['ma_entity_id'] = ent.ma_entity_id
        if getattr(ent, 'volume_entity_id', None):
            row['volume_entity_id'] = ent.volume_entity_id
        if 'available_modes' in static_attrs:
            row['available_modes'] = list(static_attrs['available_modes'])
        if 'min_humidity' in static_attrs and 'max_humidity' in static_attrs:
            row['humidity_bounds'] = [static_attrs['min_humidity'], static_attrs['max_humidity']]

        entity_rows.append(row)
        grouped_entities[gkey].append(row)

    # 3. Compute per-capability-group hashes so Capability-Diff Expansion is strictly incremental.
    capability_hashes: dict[str, str] = {}
    for cls_name, schema in sorted(schemas_by_class.items()):
        gkey = schema['group_key']
        payload = {
            'schema': schema,
            'entities': grouped_entities.get(gkey, []),
        }
        capability_hashes[gkey] = _canonical_sha256(payload)[:16]

    core = {
        'schema_version': DIGEST_SCHEMA_VERSION,
        'areas': areas,
        'schemas_by_class': dict(sorted(schemas_by_class.items())),
        'entities': entity_rows,
        'capability_hashes': capability_hashes,
    }
    digest_hash = _canonical_sha256(core)[:16]
    return {
        'digest_hash': digest_hash,
        **core,
    }


def diff_capability_digests(
    old_digest: Mapping[str, Any] | None,
    new_digest: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute added/changed/removed capability groups, entities, and properties between two digests."""
    new_hashes = dict(new_digest.get('capability_hashes') or {})
    new_schemas = dict(new_digest.get('schemas_by_class') or {})
    new_entities = {str(e['entity_id']): e for e in (new_digest.get('entities') or [])}

    if not old_digest:
        return {
            'changed': True,
            'is_initial': True,
            'old_digest_hash': None,
            'new_digest_hash': new_digest.get('digest_hash'),
            'added_groups': sorted(new_hashes.keys()),
            'changed_groups': [],
            'removed_groups': [],
            'added_entities': sorted(new_entities.keys()),
            'removed_entities': [],
            'group_details': {
                gkey: {'status': 'added', 'hash': hval}
                for gkey, hval in sorted(new_hashes.items())
            },
        }

    old_hashes = dict(old_digest.get('capability_hashes') or {})
    old_schemas = dict(old_digest.get('schemas_by_class') or {})
    old_entities = {str(e['entity_id']): e for e in (old_digest.get('entities') or [])}

    added_groups = sorted(set(new_hashes) - set(old_hashes))
    removed_groups = sorted(set(old_hashes) - set(new_hashes))
    changed_groups = sorted(
        g for g in (set(new_hashes) & set(old_hashes))
        if new_hashes[g] != old_hashes[g]
    )

    added_entities = sorted(set(new_entities) - set(old_entities))
    removed_entities = sorted(set(old_entities) - set(new_entities))

    # Build per-group human-readable diff details for LLM Capability-Diff Expansion prompts.
    old_by_gkey = {s.get('group_key'): s for s in old_schemas.values() if isinstance(s, Mapping)}
    new_by_gkey = {s.get('group_key'): s for s in new_schemas.values() if isinstance(s, Mapping)}

    group_details: dict[str, Any] = {}
    for gkey in added_groups:
        ns = new_by_gkey.get(gkey, {})
        group_details[gkey] = {
            'status': 'added',
            'hash': new_hashes[gkey],
            'writable_properties': ns.get('writable_properties', []),
            'readable_properties': ns.get('readable_properties', []),
            'routing_rules': ns.get('routing_rules', []),
        }
    for gkey in changed_groups:
        os_ = old_by_gkey.get(gkey, {})
        ns = new_by_gkey.get(gkey, {})
        added_write = sorted(set(ns.get('writable_properties', [])) - set(os_.get('writable_properties', [])))
        added_read = sorted(set(ns.get('readable_properties', [])) - set(os_.get('readable_properties', [])))
        added_speak = sorted(set(ns.get('speak_state_questions', [])) - set(os_.get('speak_state_questions', [])))
        rules_changed = ns.get('routing_rules', []) != os_.get('routing_rules', [])
        group_details[gkey] = {
            'status': 'changed',
            'old_hash': old_hashes[gkey],
            'new_hash': new_hashes[gkey],
            'added_writable_properties': added_write,
            'added_readable_properties': added_read,
            'added_speak_questions': added_speak,
            'routing_rules_changed': rules_changed,
            'routing_rules': ns.get('routing_rules', []),
            'output_policy': ns.get('output_policy', ''),
        }

    changed = bool(added_groups or changed_groups or removed_groups or added_entities or removed_entities)
    return {
        'changed': changed,
        'is_initial': False,
        'old_digest_hash': old_digest.get('digest_hash'),
        'new_digest_hash': new_digest.get('digest_hash'),
        'added_groups': added_groups,
        'changed_groups': changed_groups,
        'removed_groups': removed_groups,
        'added_entities': added_entities,
        'removed_entities': removed_entities,
        'group_details': group_details,
    }


def render_digest_prompt(
    digest: Mapping[str, Any],
    *,
    diff: Mapping[str, Any] | None = None,
) -> str:
    """Render a compact, token-efficient Markdown capability reference for LLM curation/augmentation prompts."""
    lines: list[str] = [f"## Live Harness Capability Digest (`{digest.get('digest_hash', '')}`)"]

    # Areas
    areas = digest.get('areas') or []
    if areas:
        lines.append('### Areas')
        lines.append(', '.join(f"`{a['area_id']}` ({a['name']})" for a in areas))

    # Entities grouped cleanly by domain with hardware capability limits.
    entities = digest.get('entities') or []
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ent in entities:
        by_domain[str(ent.get('domain') or 'other')].append(ent)

    lines.append('### Exact Entities & Hardware Capabilities')
    for dom in sorted(by_domain):
        lines.append(f'- **{dom}**:')
        for ent in by_domain[dom]:
            extras: list[str] = []
            if ent.get('area_id'):
                extras.append(f"area={ent['area_id']}")
            if ent.get('hardware_cap'):
                extras.append(str(ent['hardware_cap']))
            if ent.get('group_members'):
                extras.append(f"group({ent['group_members']})")
            if ent.get('member_lights'):
                extras.append(f"members={ent['member_lights']}")
            if ent.get('ma_entity_id'):
                extras.append(f"ma={ent['ma_entity_id']}")
            if ent.get('available_modes'):
                extras.append('modes=' + '/'.join(ent['available_modes']))
            if ent.get('humidity_bounds'):
                lo, hi = ent['humidity_bounds']
                extras.append(f'hum={lo}..{hi}%')
            if not ent.get('can_write'):
                extras.append('read-only')
            ex = f" [{', '.join(extras)}]" if extras else ''
            lines.append(f"  - `{ent['entity_id']}`: \"{ent['friendly_name']}\" ({ent['class']}){ex}")

    # Per-class exact property_targets schema & co-located routing rules.
    lines.append('### Exact `property_targets` Schemas & Routing Rules')
    for cls_name, schema in sorted((digest.get('schemas_by_class') or {}).items()):
        set_schema = schema.get('set_state_schema') or {}
        speak_qs = schema.get('speak_state_questions') or []
        rules = schema.get('routing_rules') or []
        policy = str(schema.get('output_policy') or '').strip()
        lines.append(f'- **{cls_name}** (`domain={schema.get("domain")}`):')
        if set_schema:
            qparts: list[str] = []
            for qk, qv in set_schema.items():
                if 'choices' in qv:
                    qparts.append(f"`{qk}`={'|'.join(qv['choices'])}")
                elif 'range' in qv:
                    qparts.append(f"`{qk}`={qv['range'][0]}..{qv['range'][1]}")
                else:
                    qparts.append(f"`{qk}`({qv.get('type')})")
            lines.append('  - `set_state`: ' + ', '.join(qparts))
        if speak_qs:
            lines.append('  - `speak_state`: ' + ', '.join(f'`{s}`' for s in speak_qs))
        for rule in rules:
            lines.append(f'  - Rule: {rule}')
        if policy:
            lines.append(f'  - Output policy: {policy}')

    if diff and diff.get('changed') and not diff.get('is_initial'):
        lines.append('### Recently Changed Capabilities (Focus Areas)')
        for gkey, detail in sorted((diff.get('group_details') or {}).items()):
            lines.append(f'- `{gkey}`: {json.dumps(detail, ensure_ascii=False)}')

    return '\n'.join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint to generate or diff `harness_digest.json`."""
    parser = argparse.ArgumentParser(description='Generate or diff the auto-introspected Harness Capability Digest.')
    parser.add_argument('--catalog', type=Path, default=DEFAULT_CATALOG_PATH)
    parser.add_argument('--out', type=Path, default=None, help='Write harness_digest.json to this path')
    parser.add_argument('--diff-against', type=Path, default=None, help='Optional prior harness_digest.json to diff against')
    parser.add_argument('--diff-out', type=Path, default=None, help='Write digest_diff.json to this path')
    parser.add_argument('--render-markdown', action='store_true', help='Print Markdown prompt digest instead of JSON')
    args = parser.parse_args(argv)

    digest = build_capability_digest(catalog_path=args.catalog)
    if args.out is not None:
        atomic_write(args.out, json.dumps(digest, indent=2, ensure_ascii=False) + '\n')

    diff = None
    if args.diff_against is not None and args.diff_against.is_file():
        old = json.loads(args.diff_against.read_text(encoding='utf-8'))
        diff = diff_capability_digests(old, digest)
    elif args.diff_out is not None:
        diff = diff_capability_digests(None, digest)

    if args.diff_out is not None and diff is not None:
        atomic_write(args.diff_out, json.dumps(diff, indent=2, ensure_ascii=False) + '\n')

    if args.render_markdown:
        print(render_digest_prompt(digest, diff=diff))
    else:
        print(json.dumps({'digest_hash': digest['digest_hash'], 'capability_hashes': digest['capability_hashes'], 'diff': diff}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
