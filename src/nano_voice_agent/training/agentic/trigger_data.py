"""Generate and merge hardened Stage 1 Trigger Gate data for camera, disambiguation, and mixed continuations."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any

from nano_voice_agent.contract.splits import cluster_owner_split, fuzzy_canonical_command
from nano_voice_agent.speech.streaming import CompletedClause, format_streaming_state
from nano_voice_agent.sim.catalog import HouseCatalog

GATE_TO_ID: dict[str, int] = {
    'wait': 0,
    'execute_now': 1,
    'execute_prev': 2,
    'conversation': 3,
    'accidental': 4,
}

DEFAULT_BASE_TRIGGER_DIR = Path(__file__).resolve().parents[3] / 'data' / 'datasets' / 'trigger'
DEFAULT_OUT_DIR = Path(__file__).resolve().parents[3] / 'data' / 'datasets' / 'trigger_augmented'

_CONT_MARKER = 'User continues the command as such:'
_CAMERA_TARGETS: tuple[str, ...] = (
    'camera',
    'the camera',
    'living room camera',
    'the living room camera',
    'security camera',
    'the security camera',
    'tapo camera',
    'the tapo camera',
    'privacy switch',
    'the privacy switch',
)
_CAMERA_WRITE_VERBS: tuple[str, ...] = (
    'pause',
    'unpause',
    'resume',
    'turn off',
    'turn on',
    'shut off',
    'disable',
    'enable',
    'stop',
    'mute',
)
_NON_CAMERA_ROOMS: tuple[str, ...] = (
    'kitchen',
    'bedroom',
    'hallway',
    'dining room',
    'office',
    'bathroom',
    'living room',
)
_LIGHT_CLAUSES: tuple[tuple[str, str], ...] = (
    ('turn on the living room lamp', 'Living Room Lamp turned on'),
    ('turn off the living room lamp', 'Living Room Lamp turned off'),
    ('turn on the kitchen lights', 'Kitchen Lights turned on'),
    ('turn off the kitchen lights', 'Kitchen Lights turned off'),
    ('dim the living room lamp', 'Living Room Lamp dimmed'),
    ('set the living room lamp to 50 percent', 'Living Room Lamp brightness set to 50%'),
    ('turn on the bedroom lamp', 'Bedroom Lamp turned on'),
    ('turn off the bedroom lamp', 'Bedroom Lamp turned off'),
    ('turn on the tv', 'TV turned on'),
    ('pause the tv', 'TV paused'),
    ('turn on the humidifier', 'Humidifier turned on'),
    ('set a timer for 5 minutes', 'Timer set for 5 minutes'),
)
_CAMERA_WRITE_CLAUSES: tuple[tuple[str, str], ...] = (
    ('pause the living room camera', 'Living Room Camera paused (privacy mode on)'),
    ('pause the security camera', 'Living Room Camera paused (privacy mode on)'),
    ('pause the camera', 'Living Room Camera paused (privacy mode on)'),
    ('turn off the living room camera', 'Living Room Camera turned off (privacy mode on)'),
    ('turn on the living room camera', 'Living Room Camera resumed (privacy mode off)'),
    ('resume the living room camera', 'Living Room Camera resumed (privacy mode off)'),
    ('turn privacy mode on', 'Living Room Camera privacy mode turned on'),
    ('turn privacy mode off', 'Living Room Camera privacy mode turned off'),
)
_CAMERA_STATUS_CLAUSES: tuple[tuple[str, str], ...] = (
    ('is the living room camera on?', 'Spoke: The living room camera is on.'),
    ('is the living room camera on', 'Spoke: The living room camera is on.'),
    ('is the camera on?', 'Spoke: The living room camera is on.'),
    ('is the camera on', 'Spoke: The living room camera is on.'),
    ('is the living room camera paused?', 'Spoke: The living room camera is not paused.'),
    ('is the camera paused?', 'Spoke: The living room camera is not paused.'),
    ('is the living room camera active?', 'Spoke: The living room camera is active.'),
    ('is the living room camera off?', 'Spoke: The living room camera is off.'),
    ('is privacy mode on?', 'Spoke: Privacy mode on the living room camera is off.'),
    ('is privacy mode active on the camera?', 'Spoke: Privacy mode on the living room camera is off.'),
    ('is the security camera on?', 'Spoke: The living room camera is on.'),
    ('is the security camera active?', 'Spoke: The living room camera is active.'),
    ('is the tapo camera on?', 'Spoke: The living room camera is on.'),
    ('check the living room camera', 'Spoke: The living room camera is on.'),
    ('check the security camera', 'Spoke: The living room camera is on.'),
    ('check the privacy switch', 'Spoke: Privacy mode on the living room camera is off.'),
    ('check if the living room camera is on', 'Spoke: The living room camera is on.'),
    ('check if the camera is paused', 'Spoke: The living room camera is not paused.'),
    ('tell me if the living room camera is on', 'Spoke: The living room camera is on.'),
    ("what's the living room camera status?", 'Spoke: The living room camera is on.'),
)
_JOINERS: tuple[str, ...] = ('and', 'and also', 'then')
_PREFIX_WRAPPERS: tuple[str, ...] = ('', 'please', 'could you', 'can you', 'hey assistant', 'assistant')


@dataclass(frozen=True)
class TrajectorySpec:
    """Declarative specification for one streaming trigger trajectory."""

    turn: str
    cluster_text: str
    domain: str
    pattern: str
    trigger_category: str
    clause1: str
    clause2: str | None = None
    clause1_action: str | None = None
    joiner: str | None = None
    boundary_neg_prefixes: tuple[str, ...] = ()
    final_gate: str = 'execute_now'


def _strip_punct_lower(text: str) -> str:
    return ' '.join(''.join(ch for ch in tok if ch.isalnum() or ch in ("'", '-')) for tok in text.lower().split()).strip()


def _make_row(
    *,
    trajectory_id: str,
    turn: str,
    group_id: str,
    split: str,
    word_index: int,
    n_words: int,
    is_turn_end: bool,
    state: str,
    gate: str,
    is_boundary_neg: bool,
    is_turn_end_valid: bool,
    has_history: bool,
    domain: str,
    pattern: str,
    trigger_category: str,
    template_id: str,
) -> dict[str, Any]:
    return {
        'trajectory_id': trajectory_id,
        'turn': turn,
        'group_id': group_id,
        'split': split,
        'word_index': word_index,
        'n_words': n_words,
        'is_turn_end': is_turn_end,
        'state': state,
        'gate': gate,
        'gate_id': GATE_TO_ID[gate],
        'is_boundary_neg': is_boundary_neg,
        'is_turn_end_valid': is_turn_end_valid,
        'has_history': has_history,
        'category': f'{domain}:{pattern}',
        'template_id': template_id,
        'synthetic': True,
        'provider': 'm5_t5_camera_hardening',
        'domain': domain,
        'pattern': pattern,
        'trigger_category': trigger_category,
    }


def _emit_single_rows(
    *,
    trajectory_id: str,
    turn: str,
    group_id: str,
    split: str,
    history: Sequence[CompletedClause],
    clause_text: str,
    final_gate: str,
    boundary_neg_prefixes: Sequence[str],
    domain: str,
    pattern: str,
    trigger_category: str,
    template_id: str,
) -> list[dict[str, Any]]:
    words = clause_text.split()
    n = len(words)
    neg_norm = {_strip_punct_lower(p) for p in boundary_neg_prefixes if p.strip()}
    rows: list[dict[str, Any]] = []
    for idx in range(n):
        prefix = ' '.join(words[: idx + 1])
        is_end = idx == n - 1
        gate = final_gate if is_end else 'wait'
        is_bneg = (not is_end) and (_strip_punct_lower(prefix) in neg_norm)
        rows.append(
            _make_row(
                trajectory_id=trajectory_id,
                turn=turn,
                group_id=group_id,
                split=split,
                word_index=idx,
                n_words=n,
                is_turn_end=is_end,
                state=format_streaming_state(history, prefix),
                gate=gate,
                is_boundary_neg=is_bneg,
                is_turn_end_valid=False,
                has_history=bool(history),
                domain=domain,
                pattern=pattern,
                trigger_category=trigger_category,
                template_id=template_id,
            )
        )
    return rows


def _emit_compound_ep_rows(
    *,
    trajectory_id: str,
    turn: str,
    group_id: str,
    split: str,
    clause1: str,
    joiner: str,
    boundary_neg_prefixes: Sequence[str],
    domain: str,
    pattern: str,
    trigger_category: str,
    template_id: str,
) -> list[dict[str, Any]]:
    """Emit Clause 1 + lookahead joiner (`execute_prev` at joiner, `is_turn_end_valid=True` at clause1 end)."""
    c1_words = clause1.split()
    join_words = joiner.split()
    first_joiner = join_words[0]
    words = [*c1_words, first_joiner]
    n = len(words)
    c1_end_idx = len(c1_words) - 1
    neg_norm = {_strip_punct_lower(p) for p in boundary_neg_prefixes if p.strip()}
    rows: list[dict[str, Any]] = []
    for idx in range(n):
        prefix = ' '.join(words[: idx + 1])
        is_end = idx == n - 1
        gate = 'execute_prev' if is_end else 'wait'
        is_bneg = (not is_end) and (_strip_punct_lower(prefix) in neg_norm)
        rows.append(
            _make_row(
                trajectory_id=trajectory_id,
                turn=turn,
                group_id=group_id,
                split=split,
                word_index=idx,
                n_words=n,
                is_turn_end=is_end,
                state=format_streaming_state((), prefix),
                gate=gate,
                is_boundary_neg=is_bneg,
                is_turn_end_valid=(idx == c1_end_idx),
                has_history=False,
                domain=domain,
                pattern=pattern,
                trigger_category=trigger_category,
                template_id=template_id,
            )
        )
    return rows


def _build_camera_specs() -> list[TrajectorySpec]:
    specs: list[TrajectorySpec] = []
    idx = 0

    def _add(spec: TrajectorySpec) -> None:
        specs.append(spec)

    # 1. Direct camera write commands (with premature room/verb boundary negatives).
    for verb in _CAMERA_WRITE_VERBS:
        for target in _CAMERA_TARGETS:
            base = f'{verb} {target}'
            # Boundary trap right before "camera"/"switch" so "pause the living room" never fires early.
            stem = base.rsplit(' ', 1)[0]
            bneg = (stem, verb) if target.startswith('the ') or ' ' in target else (verb,)
            for wrap in ('', 'please', 'could you', 'hey assistant'):
                utt = f'{wrap} {base}'.strip()
                wrapped_bneg = tuple(f'{wrap} {p}'.strip() for p in bneg) + bneg
                idx += 1
                _add(
                    TrajectorySpec(
                        turn=f'm5t5/cam_direct/{idx:04d}',
                        cluster_text=base,
                        domain='camera',
                        pattern='direct',
                        trigger_category='command',
                        clause1=utt,
                        boundary_neg_prefixes=wrapped_bneg,
                    )
                )

    # Privacy mode direct commands.
    privacy_phrases = (
        ('turn privacy mode on', ('turn privacy', 'turn privacy mode')),
        ('turn privacy mode off', ('turn privacy', 'turn privacy mode')),
        ('turn on privacy mode', ('turn on', 'turn on privacy')),
        ('turn off privacy mode', ('turn off', 'turn off privacy')),
        ('enable privacy mode', ('enable', 'enable privacy')),
        ('disable privacy mode', ('disable', 'disable privacy')),
        ('put the camera in privacy mode', ('put the', 'put the camera', 'put the camera in')),
        ('take the camera out of privacy mode', ('take the', 'take the camera', 'take the camera out of')),
        ('turn on privacy mode on the living room camera', ('turn on privacy', 'turn on the living room')),
    )
    for phrase, bneg in privacy_phrases:
        for wrap in ('', 'please', 'can you'):
            utt = f'{wrap} {phrase}'.strip()
            idx += 1
            _add(
                TrajectorySpec(
                    turn=f'm5t5/cam_privacy/{idx:04d}',
                    cluster_text=phrase,
                    domain='camera',
                    pattern='direct',
                    trigger_category='command',
                    clause1=utt,
                    boundary_neg_prefixes=tuple(f'{wrap} {p}'.strip() for p in bneg),
                )
            )

    # 2. Direct camera status queries (with and without "?").
    for status_utt, _ in _CAMERA_STATUS_CLAUSES:
        bneg_list = []
        words = status_utt.split()
        if len(words) >= 4:
            bneg_list.extend([' '.join(words[:k]) for k in range(2, len(words))])
        for wrap in ('', 'hey assistant', 'please'):
            utt = f'{wrap} {status_utt}'.strip()
            idx += 1
            _add(
                TrajectorySpec(
                    turn=f'm5t5/cam_status/{idx:04d}',
                    cluster_text=status_utt,
                    domain='camera',
                    pattern='status',
                    trigger_category='command',
                    clause1=utt,
                    boundary_neg_prefixes=tuple(f'{wrap} {p}'.strip() for p in bneg_list),
                )
            )

    # 3. Camera disambiguation in non-camera rooms (NEVER split at "<verb> the <room>", execute_now at turn end -> answer).
    disambig_verbs = ('pause', 'unpause', 'resume', 'turn off', 'turn on', 'shut off', 'disable', 'enable', 'mute')
    for room in _NON_CAMERA_ROOMS:
        for verb in disambig_verbs:
            for art in ('the ', ''):
                for cam_noun in ('camera', 'security camera'):
                    if cam_noun == 'security camera' and verb not in ('pause', 'resume', 'turn off', 'turn on'):
                        continue
                    room_prefix = f'{verb} {art}{room}'.strip()
                    utt = f'{room_prefix} {cam_noun}'
                    bneg = (verb, room_prefix, f'{room_prefix} security')
                    for wrap in ('', 'please', 'could you'):
                        full_utt = f'{wrap} {utt}'.strip()
                        idx += 1
                        _add(
                            TrajectorySpec(
                                turn=f'm5t5/cam_disambig/{idx:04d}',
                                cluster_text=utt,
                                domain='camera',
                                pattern='direct',
                                trigger_category='command',
                                clause1=full_utt,
                                boundary_neg_prefixes=tuple(f'{wrap} {p}'.strip() for p in bneg) + bneg,
                            )
                        )
        # Disambiguation status queries for non-camera rooms.
        for tmpl in (
            f'is the {room} camera on?',
            f'is the {room} camera on',
            f'is the {room} camera paused?',
            f'check the {room} camera',
            f'is privacy mode on in the {room}?',
        ):
            words = tmpl.split()
            bneg = tuple(' '.join(words[:k]) for k in range(2, len(words)))
            idx += 1
            _add(
                TrajectorySpec(
                    turn=f'm5t5/cam_disambig_status/{idx:04d}',
                    cluster_text=tmpl,
                    domain='camera',
                    pattern='status',
                    trigger_category='command',
                    clause1=tmpl,
                    boundary_neg_prefixes=bneg,
                )
            )

    # 4. Multi-clause continuations: set_state -> camera speak_state (key gap for T5-06!).
    for c1_text, c1_act in _LIGHT_CLAUSES:
        for c2_text, _ in _CAMERA_STATUS_CLAUSES:
            for joiner in _JOINERS:
                c2_words = c2_text.split()
                c2_bneg = [joiner]
                for k in range(1, len(c2_words)):
                    c2_bneg.append(f'{joiner} ' + ' '.join(c2_words[:k]))
                # Include wrap on clause 1 occasionally for diversity.
                c1_stem = c1_text.rsplit(' ', 1)[0]
                idx += 1
                _add(
                    TrajectorySpec(
                        turn=f'm5t5/set_to_cam_speak/{idx:04d}',
                        cluster_text=f'{c1_text} {joiner} {c2_text}',
                        domain='multi_domain',
                        pattern='continuation',
                        trigger_category='multi_clause',
                        clause1=c1_text,
                        clause2=c2_text,
                        clause1_action=c1_act,
                        joiner=joiner,
                        boundary_neg_prefixes=tuple([c1_stem, *c2_bneg]),
                    )
                )

    # 5. Multi-clause continuations: camera speak_state -> set_state (reverse order!).
    for c1_text, c1_act in _CAMERA_STATUS_CLAUSES:
        for c2_text, _ in _LIGHT_CLAUSES[:8]:
            for joiner in ('and', 'and also'):
                c2_words = c2_text.split()
                c2_bneg = [joiner, *[f'{joiner} ' + ' '.join(c2_words[:k]) for k in range(1, len(c2_words))]]
                idx += 1
                _add(
                    TrajectorySpec(
                        turn=f'm5t5/cam_speak_to_set/{idx:04d}',
                        cluster_text=f'{c1_text} {joiner} {c2_text}',
                        domain='multi_domain',
                        pattern='continuation',
                        trigger_category='multi_clause',
                        clause1=c1_text,
                        clause2=c2_text,
                        clause1_action=c1_act,
                        joiner=joiner,
                        boundary_neg_prefixes=tuple(c2_bneg),
                    )
                )

    # 6. Multi-clause continuations: light set_state <-> camera set_state.
    for c1_text, c1_act in _LIGHT_CLAUSES[:8]:
        for c2_text, _ in _CAMERA_WRITE_CLAUSES:
            for joiner in ('and', 'then'):
                c2_words = c2_text.split()
                c2_bneg = [joiner, *[f'{joiner} ' + ' '.join(c2_words[:k]) for k in range(1, len(c2_words))]]
                idx += 1
                _add(
                    TrajectorySpec(
                        turn=f'm5t5/set_to_cam_set/{idx:04d}',
                        cluster_text=f'{c1_text} {joiner} {c2_text}',
                        domain='multi_domain',
                        pattern='continuation',
                        trigger_category='multi_clause',
                        clause1=c1_text,
                        clause2=c2_text,
                        clause1_action=c1_act,
                        joiner=joiner,
                        boundary_neg_prefixes=tuple(c2_bneg),
                    )
                )

    for c1_text, c1_act in _CAMERA_WRITE_CLAUSES[:6]:
        for c2_text, _ in _LIGHT_CLAUSES[:6]:
            for joiner in ('and', 'then'):
                c2_words = c2_text.split()
                c2_bneg = [joiner, *[f'{joiner} ' + ' '.join(c2_words[:k]) for k in range(1, len(c2_words))]]
                idx += 1
                _add(
                    TrajectorySpec(
                        turn=f'm5t5/cam_set_to_set/{idx:04d}',
                        cluster_text=f'{c1_text} {joiner} {c2_text}',
                        domain='multi_domain',
                        pattern='continuation',
                        trigger_category='multi_clause',
                        clause1=c1_text,
                        clause2=c2_text,
                        clause1_action=c1_act,
                        joiner=joiner,
                        boundary_neg_prefixes=tuple(c2_bneg),
                    )
                )

    # 7. Multi-clause with camera disambiguation in Clause 2 (e.g., "turn on the living room lamp and pause the kitchen camera").
    for c1_text, c1_act in _LIGHT_CLAUSES[:4]:
        for room in ('kitchen', 'bedroom', 'hallway', 'den', 'office'):
            for c2_text in (f'pause the {room} camera', f'is the {room} camera on?'):
                c2_words = c2_text.split()
                c2_bneg = ['and', *[f'and ' + ' '.join(c2_words[:k]) for k in range(1, len(c2_words))]]
                idx += 1
                _add(
                    TrajectorySpec(
                        turn=f'm5t5/set_to_cam_disambig/{idx:04d}',
                        cluster_text=f'{c1_text} and {c2_text}',
                        domain='multi_domain',
                        pattern='continuation',
                        trigger_category='multi_clause',
                        clause1=c1_text,
                        clause2=c2_text,
                        clause1_action=c1_act,
                        joiner='and',
                        boundary_neg_prefixes=tuple(c2_bneg),
                    )
                )

    return specs


def _state_cluster_key(state: str) -> str:
    """Extract canonical fuzzy key for the active clause of a trigger `state` string."""
    active = state.rsplit(_CONT_MARKER, 1)[-1].strip() if _CONT_MARKER in state else state.strip()
    return fuzzy_canonical_command(active)


def _load_base_splits(base_dir: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    splits: dict[str, list[dict[str, Any]]] = {}
    cluster_owner: dict[str, str] = {}

    for split_name in ('train', 'val', 'test'):
        rows: list[dict[str, Any]] = []
        path = base_dir / f'{split_name}.jsonl'
        with path.open(encoding='utf-8') as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                rows.append(row)
                gid = str(row.get('group_id') or '').strip()
                if gid:
                    cluster_owner.setdefault(f'gid:{gid}', split_name)
                if row.get('is_turn_end'):
                    ck = _state_cluster_key(str(row.get('state') or ''))
                    if ck:
                        cluster_owner.setdefault(f'cmd:{ck}', split_name)
        splits[split_name] = rows

    return splits, cluster_owner


def build_hardened_trigger_dataset(
    *,
    base_dir: Path = DEFAULT_BASE_TRIGGER_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    catalog: HouseCatalog | None = None,
    train_repeat: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """Merge clean base trigger splits with leak-free camera & continuation trajectories and write JSONLs."""
    _ = catalog  # Kept for explicit parity with M5 catalog workflows.
    splits, cluster_owner = _load_base_splits(Path(base_dir))
    base_counts = {k: len(v) for k, v in splits.items()}

    specs = _build_camera_specs()
    rng = random.Random(seed)
    rng.shuffle(specs)

    added_trajs: dict[str, int] = Counter()
    added_rows: dict[str, int] = Counter()
    domain_counts: dict[str, dict[str, int]] = {'train': Counter(), 'val': Counter(), 'test': Counter()}
    seen_c1: set[str] = set()
    seen_ep: set[tuple[str, str]] = set()
    seen_c2: set[tuple[str, str, str]] = set()

    def _assign_split(cluster_str: str) -> str:
        owner_key = f'cmd:{cluster_str}'
        if owner_key in cluster_owner:
            return cluster_owner[owner_key]
        assigned = cluster_owner_split(
            cluster_str,
            val_frac=0.10,
            test_frac=0.10,
            seed=seed,
        )
        cluster_owner[owner_key] = assigned
        return assigned

    for spec in specs:
        c1_canon = fuzzy_canonical_command(spec.clause1) or spec.clause1.lower().strip()

        # 1. Single-clause trajectory (`clause2 is None` only — base & Groups A/B cover standalone clauses).
        if spec.clause2 is None:
            if c1_canon in seen_c1:
                continue
            seen_c1.add(c1_canon)
            split_name = _assign_split(c1_canon)
            group_id = f'm5t5_{c1_canon.replace(" ", "_")[:64]}'
            repeats = max(1, int(train_repeat)) if split_name == 'train' else 1
            for rep in range(repeats):
                rep_suffix = f'_r{rep}' if rep > 0 else ''
                c1_rows = _emit_single_rows(
                    trajectory_id=f'{spec.turn}_c1{rep_suffix}',
                    turn=f'{spec.turn}{rep_suffix}',
                    group_id=group_id,
                    split=split_name,
                    history=(),
                    clause_text=spec.clause1,
                    final_gate=spec.final_gate,
                    boundary_neg_prefixes=spec.boundary_neg_prefixes,
                    domain='camera' if 'camera' in spec.clause1 or 'privacy' in spec.clause1 else spec.domain,
                    pattern='status' if spec.clause1.endswith('?') or spec.clause1.startswith(('is ', 'check ', "what's ")) else spec.pattern,
                    trigger_category='command',
                    template_id=spec.turn,
                )
                splits[split_name].extend(c1_rows)
                added_trajs[split_name] += 1
                added_rows[split_name] += len(c1_rows)
                domain_counts[split_name][c1_rows[-1]['domain']] += 1
            continue

        # 2. Multi-clause `_ep`: Clause 1 + lookahead joiner (`execute_prev`), deduplicated per `(c1, first_joiner)`.
        if spec.joiner is not None:
            first_joiner = spec.joiner.split()[0].lower()
            ep_dedup_key = (c1_canon, first_joiner)
            if ep_dedup_key not in seen_ep:
                seen_ep.add(ep_dedup_key)
                ep_cluster = f'{c1_canon} {first_joiner}'
                ep_split = _assign_split(ep_cluster)
                ep_group_id = f'm5t5_ep_{c1_canon.replace(" ", "_")[:56]}'
                ep_repeats = max(1, int(train_repeat)) if ep_split == 'train' else 1
                for rep in range(ep_repeats):
                    rep_suffix = f'_r{rep}' if rep > 0 else ''
                    ep_rows = _emit_compound_ep_rows(
                        trajectory_id=f'{spec.turn}_ep{rep_suffix}',
                        turn=f'{spec.turn}{rep_suffix}',
                        group_id=ep_group_id,
                        split=ep_split,
                        clause1=spec.clause1,
                        joiner=spec.joiner,
                        boundary_neg_prefixes=spec.boundary_neg_prefixes,
                        domain=spec.domain,
                        pattern='compound',
                        trigger_category='multi_clause',
                        template_id=spec.turn,
                    )
                    splits[ep_split].extend(ep_rows)
                    added_trajs[ep_split] += 1
                    added_rows[ep_split] += len(ep_rows)
                    domain_counts[ep_split][ep_rows[-1]['domain']] += 1

            # 3. Multi-clause `_c2`: Clause 2 with <action performed> history (`execute_now`), routed by `clause2` canonical key.
            c2_canon = fuzzy_canonical_command(spec.clause2) or spec.clause2.lower().strip()
            c2_dedup_key = (c1_canon, spec.joiner.lower(), c2_canon)
            if c2_dedup_key not in seen_c2:
                seen_c2.add(c2_dedup_key)
                c2_split = _assign_split(c2_canon)
                c2_group_id = f'm5t5_c2_{c2_canon.replace(" ", "_")[:56]}'
                c2_repeats = max(1, int(train_repeat)) if c2_split == 'train' else 1
                hist = (CompletedClause(text=spec.clause1, actions=(spec.clause1_action or 'Done.',)),)
                c2_full = f'{spec.joiner} {spec.clause2}'.strip()
                c2_dom = 'camera' if 'camera' in spec.clause2 or 'privacy' in spec.clause2 else spec.domain
                for rep in range(c2_repeats):
                    rep_suffix = f'_r{rep}' if rep > 0 else ''
                    c2_rows = _emit_single_rows(
                        trajectory_id=f'{spec.turn}_c2{rep_suffix}',
                        turn=f'{spec.turn}{rep_suffix}',
                        group_id=c2_group_id,
                        split=c2_split,
                        history=hist,
                        clause_text=c2_full,
                        final_gate='execute_now',
                        boundary_neg_prefixes=spec.boundary_neg_prefixes,
                        domain=c2_dom,
                        pattern='continuation',
                        trigger_category='multi_clause',
                        template_id=spec.turn,
                    )
                    splits[c2_split].extend(c2_rows)
                    added_trajs[c2_split] += 1
                    added_rows[c2_split] += len(c2_rows)
                    domain_counts[c2_split][c2_rows[-1]['domain']] += 1

    # Verify zero fuzzy cross-split collisions (both full state and active clause) among newly generated rows.
    synth_split_keys: dict[str, set[str]] = {'train': set(), 'val': set(), 'test': set()}
    for split_name, rows in splits.items():
        for row in rows:
            if row.get('provider') == 'm5_t5_camera_hardening' and row.get('is_turn_end'):
                full_k = fuzzy_canonical_command(str(row.get('state') or ''))
                active_k = _state_cluster_key(str(row.get('state') or ''))
                if full_k:
                    synth_split_keys[split_name].add(full_k)
                if active_k:
                    synth_split_keys[split_name].add(active_k)

    tv_overlap = len(synth_split_keys['train'] & synth_split_keys['val'])
    tt_overlap = len(synth_split_keys['train'] & synth_split_keys['test'])
    vt_overlap = len(synth_split_keys['val'] & synth_split_keys['test'])

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    for split_name in ('train', 'val', 'test'):
        target = out_path / f'{split_name}.jsonl'
        with target.open('w', encoding='utf-8', newline='\n') as fh:
            for row in splits[split_name]:
                fh.write(json.dumps(row, ensure_ascii=False) + '\n')

    report = {
        'base_dir': str(base_dir),
        'out_dir': str(out_path),
        'base_rows': base_counts,
        'added_trajectories': dict(added_trajs),
        'added_rows': dict(added_rows),
        'total_rows': {k: len(v) for k, v in splits.items()},
        'added_domain_turn_ends': {k: dict(v) for k, v in domain_counts.items()},
        'synthetic_cross_split_collisions': {
            'train_val': tv_overlap,
            'train_test': tt_overlap,
            'val_test': vt_overlap,
        },
        'leakage_ok': (tv_overlap + tt_overlap + vt_overlap) == 0,
    }
    (out_path / 'trigger_dataset_report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description='Build hardened Stage 1 Trigger Gate JSONL dataset.')
    parser.add_argument('--base-dir', type=Path, default=DEFAULT_BASE_TRIGGER_DIR)
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument('--train-repeat', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    report = build_hardened_trigger_dataset(
        base_dir=args.base_dir,
        out_dir=args.out_dir,
        train_repeat=args.train_repeat,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
