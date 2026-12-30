"""Build clean, zero-leakage synthetic datasets for the demo smart home catalog.

Generates aligned datasets derived exclusively from ``configs/demo_house_catalog.json``:
1. Shared exact-house bundles (``demo_agentic_compressed.pt``, ``demo_agentic_standard.pt``,
   and ``demo_agentic_rl_small.pt``) consumed by BOTH Agentic Loop and 3-Stage Cascade.
2. TriggerGate 5-class streaming prefix dataset (``demo_trigger.jsonl``).
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import random
import time
from typing import Any

import torch

from nano_voice_agent.config import DATA_DIR, DEMO_CATALOG_PATH
from nano_voice_agent.contract.contract import GATE_TO_ID, NONE_ENTITY_ID
from nano_voice_agent.contract.splits import fuzzy_canonical_command
from nano_voice_agent.contract.tokenizer import tokenize_words
from nano_voice_agent.sim.catalog import load_house_catalog
from nano_voice_agent.speech.streaming import CompletedClause
from nano_voice_agent.training.agentic.data_gen import (
    OracleEpisode,
    materialize_dataset,
    sample_episodes,
    verify_oracle_episodes,
)
from nano_voice_agent.training.common.dataset import write_jsonl
from nano_voice_agent.training.trigger.text_helpers import describe_action_summary, format_streaming_state


def _load_catalog_entities(catalog_path: Path) -> list[dict[str, str]]:
    """Load catalog entity dicts from `demo_house_catalog.json` for TriggerGate synthesis."""
    cat = load_house_catalog(catalog_path)
    out: list[dict[str, str]] = []
    for spec in cat.entities:
        area_name = cat.area_names.get(spec.area_id or '', '')
        out.append({
            'entity_id': spec.entity_id,
            'friendly_name': spec.friendly_name,
            'domain': spec.domain,
            'area': area_name,
            'text': f'{spec.friendly_name} | domain: {spec.domain}' + (f' | area: {area_name}' if area_name else ''),
        })
    return out


def _expand_trigger_trajectory(
    traj: dict[str, Any],
    *,
    extra_history: list[CompletedClause] | None = None,
    prefix_connector: str = '',
    trajectory_id_override: str | None = None,
) -> list[dict[str, Any]]:
    """Expand one command/conversation/accidental trajectory into per-word TriggerGate rows."""
    words = list(traj['words'])
    labels = list(traj['word_labels'])
    hist = list(extra_history or traj.get('history') or ())
    if prefix_connector:
        c_words = tokenize_words(prefix_connector)
        words = [*c_words, *words]
        labels = ['wait'] * len(c_words) + labels
    n = len(words)
    tid = trajectory_id_override or traj['trajectory_id']
    trailing = str(traj.get('trailing_punct') or '')
    rows: list[dict[str, Any]] = []
    for j in range(n):
        is_last = (j == n - 1)
        gate = labels[j]
        partial = ' '.join(words[: j + 1]) + (trailing if is_last else '')
        state = format_streaming_state(hist, partial) if hist else partial
        rows.append({
            'trajectory_id': tid,
            'turn': traj['group_id'],
            'group_id': traj['group_id'],
            'split': traj['split'],
            'word_index': j,
            'n_words': n,
            'is_turn_end': is_last,
            'state': state,
            'gate': gate,
            'gate_id': GATE_TO_ID[gate],
            'is_boundary_neg': (not is_last) and (j == n - 2),
            'is_turn_end_valid': False,
            'has_history': bool(hist),
            'category': traj.get('category', ''),
            'trigger_category': traj.get('trigger_category', 'command'),
            'input_type': traj.get('input_type', 'command'),
        })
    return rows


# ---------------------------------------------------------------------------
# 1. Agentic Cluster-Disjoint Episode Splits & Bundle Builder
# ---------------------------------------------------------------------------


def _sample_disjoint_episodes(
    target_n: int,
    *,
    seed: int,
    media_split: str,
    catalog,
    blocked_keys: set[str],
    split_label: str,
) -> list[OracleEpisode]:
    """Sample `target_n` oracle episodes whose fuzzy cluster keys are disjoint from `blocked_keys`."""
    collected: list[OracleEpisode] = []
    attempt = 0
    while len(collected) < target_n and attempt < 40:
        remaining = target_n - len(collected)
        batch_n = remaining if attempt == 0 else max(remaining * 2, 64)
        batch = sample_episodes(
            batch_n,
            seed=seed + attempt * 997,
            catalog=catalog,
            media_split=media_split,
            augment=True,
        )
        for ep in batch:
            fk = ep.cluster_key or fuzzy_canonical_command(ep.scenario.command)
            if fk and fk in blocked_keys:
                continue
            collected.append(replace(ep, split=split_label, cluster_key=fk))
            if len(collected) >= target_n:
                break
        attempt += 1
    if len(collected) < target_n:
        raise RuntimeError(f'Only collected {len(collected)}/{target_n} disjoint {split_label} episodes')
    return collected


def build_agentic_bundles(
    out_dir: Path,
    *,
    train_n: int = 4000,
    val_n: int = 350,
    test_n: int = 400,
    rl_small_n: int = 400,
    seed: int = 2026,
    verify_n: int = 150,
) -> dict[str, Any]:
    """Build identical-split compressed, standard, and RL-small Agentic `.pt` bundles."""
    t0 = time.perf_counter()
    catalog = load_house_catalog(DEMO_CATALOG_PATH)

    # Sample test first, then val (disjoint from test), then train (disjoint from val+test).
    test_eps = _sample_disjoint_episodes(
        test_n,
        seed=seed + 30_000,
        media_split='test',
        catalog=catalog,
        blocked_keys=set(),
        split_label='test',
    )
    test_keys = {ep.cluster_key for ep in test_eps if ep.cluster_key}

    val_eps = _sample_disjoint_episodes(
        val_n,
        seed=seed + 20_000,
        media_split='val',
        catalog=catalog,
        blocked_keys=test_keys,
        split_label='val',
    )
    val_keys = {ep.cluster_key for ep in val_eps if ep.cluster_key}
    heldout_keys = test_keys | val_keys

    train_eps = _sample_disjoint_episodes(
        train_n,
        seed=seed + 10_000,
        media_split='train',
        catalog=catalog,
        blocked_keys=heldout_keys,
        split_label='train',
    )
    train_keys = {ep.cluster_key for ep in train_eps if ep.cluster_key}

    # Strictly assert zero fuzzy-cluster leakage across all three splits.
    assert not (train_keys & val_keys), 'Train/val fuzzy-cluster overlap detected'
    assert not (train_keys & test_keys), 'Train/test fuzzy-cluster overlap detected'
    assert not (val_keys & test_keys), 'Val/test fuzzy-cluster overlap detected'

    # Sanity-check oracle pass rate on the synthetic demo house before materializing.
    verify_sample = test_eps[: min(verify_n, len(test_eps))]
    oracle_check = verify_oracle_episodes(verify_sample, context_mode='compressed')
    print(
        f'[agentic] oracle verification: {oracle_check["passed"]}/{oracle_check["total"]} '
        f'({oracle_check["pass_rate"] * 100:.1f}%)',
        flush=True,
    )
    if oracle_check['pass_rate'] < 0.98:
        raise RuntimeError(f'Oracle pass rate too low: {oracle_check}')

    summary: dict[str, Any] = {
        'train_episodes': len(train_eps),
        'val_episodes': len(val_eps),
        'test_episodes': len(test_eps),
        'unique_train_clusters': len(train_keys),
        'unique_val_clusters': len(val_keys),
        'unique_test_clusters': len(test_keys),
        'cross_split_cluster_overlap': 0,
        'oracle_verify_pass_rate': round(float(oracle_check['pass_rate']), 4),
        'train_domains': dict(Counter(ep.domain for ep in train_eps)),
        'train_patterns': dict(Counter(ep.pattern for ep in train_eps)),
        'test_domains': dict(Counter(ep.domain for ep in test_eps)),
        'test_patterns': dict(Counter(ep.pattern for ep in test_eps)),
        'modes': {},
    }

    # Materialize both compressed and standard bundles from the exact same episode splits.
    for mode in ('compressed', 'standard'):
        m_t0 = time.perf_counter()
        train_s, train_set, train_speak = materialize_dataset(train_eps, context_mode=mode)
        val_s, val_set, val_speak = materialize_dataset(val_eps, context_mode=mode)
        test_s, test_set, test_speak = materialize_dataset(test_eps, context_mode=mode)
        bundle = {
            'context_mode': mode,
            'catalog_path': str(DEMO_CATALOG_PATH.name),
            'seed': seed,
            'train_eps': train_eps,
            'val_eps': val_eps,
            'test_eps': test_eps,
            'heldout_fuzzy_keys': sorted(heldout_keys),
            'train_s': train_s,
            'train_set': train_set,
            'train_speak': train_speak,
            'val_s': val_s,
            'val_set': val_set,
            'val_speak': val_speak,
            'test_s': test_s,
            'test_set': test_set,
            'test_speak': test_speak,
        }
        out_path = out_dir / f'demo_agentic_{mode}.pt'
        torch.save(bundle, out_path)
        summary['modes'][mode] = {
            'path': str(out_path.name),
            'train_stepper': len(train_s),
            'train_set_state': len(train_set),
            'train_speak_state': len(train_speak),
            'val_stepper': len(val_s),
            'val_set_state': len(val_set),
            'val_speak_state': len(val_speak),
            'test_stepper': len(test_s),
            'test_set_state': len(test_set),
            'test_speak_state': len(test_speak),
            'build_sec': round(time.perf_counter() - m_t0, 2),
        }
        print(
            f'[agentic:{mode}] saved {out_path.name} in {time.perf_counter() - m_t0:.1f}s: '
            f'train(s={len(train_s)}, set={len(train_set)}, spk={len(train_speak)}) '
            f'val(s={len(val_s)}, set={len(val_set)}, spk={len(val_speak)})',
            flush=True,
        )

        # Save constrained small-train bundle (compressed) for RL Experiment A.
        if mode == 'compressed':
            small_eps = train_eps[:rl_small_n]
            sm_s, sm_set, sm_spk = materialize_dataset(small_eps, context_mode='compressed')
            small_bundle = {
                'context_mode': 'compressed',
                'catalog_path': str(DEMO_CATALOG_PATH.name),
                'seed': seed,
                'train_eps': small_eps,
                'val_eps': val_eps,
                'test_eps': test_eps,
                'heldout_fuzzy_keys': sorted(heldout_keys),
                'train_s': sm_s,
                'train_set': sm_set,
                'train_speak': sm_spk,
                'val_s': val_s,
                'val_set': val_set,
                'val_speak': val_speak,
                'test_s': test_s,
                'test_set': test_set,
                'test_speak': test_speak,
            }
            small_path = out_dir / 'demo_agentic_rl_small.pt'
            torch.save(small_bundle, small_path)
            summary['rl_small'] = {
                'path': str(small_path.name),
                'train_episodes': len(small_eps),
                'train_stepper': len(sm_s),
            }

    summary['total_build_sec'] = round(time.perf_counter() - t0, 2)
    return summary


# ---------------------------------------------------------------------------
# 2. Streaming v4 & TriggerGate Trajectory Generator (Demo House Catalog)
# ---------------------------------------------------------------------------

_CONVERSATION_TEMPLATES: tuple[tuple[str, str], ...] = (
    ('what is the capital of {}', 'geo'),
    ('how tall is {}', 'fact'),
    ('who wrote {}', 'fact'),
    ('explain how {} works in simple terms', 'explain'),
    ('give me a quick summary of {}', 'explain'),
    ('tell me a fun fact about {}', 'trivia'),
    ('what time is it in {} right now', 'time'),
    ('how many calories are in {}', 'food'),
    ('what is a good recipe for {}', 'food'),
    ('can you translate {} into Spanish', 'lang'),
    ('why is {} important for software engineering', 'explain'),
    ('recommend a good book about {}', 'rec'),
    ('what year did {} happen', 'fact'),
    ('how far is {} from earth', 'space'),
    ('what is the difference between {} and {}', 'compare'),
)

_CONV_TOPICS: tuple[str, ...] = (
    'Japan', 'Norway', 'Portugal', 'Canada', 'Brazil', 'Iceland', 'New Zealand', 'Morocco',
    'Mount Everest', 'the Eiffel Tower', 'the Golden Gate Bridge', 'the Burj Khalifa',
    'Dune', 'Neuromancer', 'The Hobbit', 'Project Hail Mary', 'Pride and Prejudice',
    'solar panels', 'quantum encryption', 'lithium batteries', 'turbochargers', 'neural networks',
    'heat pumps', 'fiber optics', 'induction cooking', 'noise cancellation', 'satellite GPS',
    'Jupiter', 'Mars', 'Saturn', 'the Pacific Ocean', 'honeybees', 'octopuses', 'glaciers',
    'Tokyo', 'London', 'Sydney', 'Berlin', 'Seoul', 'Toronto', 'Zurich',
    'an avocado', 'a banana', 'oatmeal', 'sourdough bread', 'grilled salmon', 'espresso',
    'mushroom risotto', 'shakshuka', 'thai green curry', 'banana pancakes', 'lentil soup',
    'good morning', 'thank you very much', 'where is the train station', 'happy birthday',
    'distributed consensus', 'memory safety', 'test driven development', 'observability',
    'astronomy', 'architecture', 'marine biology', 'behavioral economics', 'ancient history',
    'the moon landing', 'the printing press', 'the discovery of penicillin',
    'Mars', 'the Moon', 'Alpha Centauri', 'the Sun',
)

_CONV_PAIRS: tuple[tuple[str, str], ...] = (
    ('TCP', 'UDP'), ('REST', 'gRPC'), ('RAM', 'ROM'), ('sourdough', 'yeast bread'),
    ('espresso', 'drip coffee'), ('alligators', 'crocodiles'), ('weather', 'climate'),
    ('compilers', 'interpreters'), ('SQL', 'NoSQL'), ('AC', 'DC power'),
    ('latitude', 'longitude'), ('hurricanes', 'typhoons'), ('butter', 'ghee'),
    ('threads', 'processes'), ('containers', 'virtual machines'), ('LED', 'OLED'),
)

_ACCIDENTAL_UTTERANCES: tuple[str, ...] = (
    'did you see that goal in the third period last night',
    'I think we left the groceries in the back seat of the car',
    'yeah I will call him back right after lunch tomorrow',
    'honestly that movie was way longer than I expected',
    'can you hand me the scissors from the top drawer',
    'wait did the delivery truck already drive past our street',
    'she said the meeting got moved to Thursday afternoon instead',
    'I cannot find my other running shoe anywhere near the door',
    'looks like traffic on the highway is backed up again today',
    'we should probably pick up more coffee beans before the weekend',
    'no way that actually worked on the very first try',
    'let me grab my jacket and keys before we head out',
    'they opened a new bakery two blocks down from the station',
    'hold on someone is knocking at the front door right now',
    'do you remember which shelf we put the spare batteries on',
    'I swear it was raining just five minutes ago outside',
    'my phone battery is already down to twelve percent somehow',
    'we still need to reply to that email from last Friday',
    'that dog across the street always barks at the mail carrier',
    'let us split the check and head back before it gets late',
    'I thought the game started at seven thirty not seven',
    'maybe we should try the Italian place around the corner tonight',
    'the package tracker says it arrived at the depot this morning',
    'seriously who left the empty milk carton back in the fridge',
    'I have to wake up super early for my flight on Monday',
    'just leave the umbrella by the radiator so it dries faster',
    'did you hear what happened during the team standup earlier',
    'we definitely need to water the plants on the balcony soon',
    'he mentioned the renovation might take another couple of weeks',
    'watch out that pan handle is still really hot right now',
    'I am going to stretch for ten minutes after this episode',
    'the train was delayed because of a signal issue downtown',
    'tell me if this soup needs a little bit more salt',
    'our neighbor painted their fence a totally different color yesterday',
    'I completely forgot to pack a charger for the tablet',
    'it takes about twenty minutes to walk there from the park',
    'let me finish folding this laundry before we start dinner',
    'she brought homemade cookies for everyone in the office today',
    'the concert tickets sold out in less than two minutes flat',
    'I need to renew my library card sometime next week',
    'why does this zipper always get stuck right at the top',
    'we saw a huge flock of geese flying south this morning',
    'hang on let me double check the address on my phone',
    'that playlist has been stuck in my head all afternoon',
    'I guess we can reschedule the dentist appointment for Tuesday',
    'do not forget to lock the side gate before going upstairs',
    'the new update finally fixed that annoying calendar sync bug',
    'grab a towel the floor by the sink is soaking wet',
    'everyone seemed really happy with how the presentation went',
    'let us take the scenic route back since there is no rush',
)

_ACCIDENTAL_PREFIXES: tuple[str, ...] = (
    '', 'uh ', 'so ', 'wait ', 'yeah ', 'hey ', 'actually ', 'well ', 'honestly ', 'oh ',
)

_POLITE_PREFIXES: tuple[str, ...] = (
    '', '', '', 'please ', 'can you ', 'could you ', 'hey ',
)

_LIGHT_COLORS: tuple[str, ...] = ('red', 'green', 'blue', 'yellow', 'purple', 'orange', 'pink')
_LIGHT_BRIGHTNESS: tuple[tuple[str, str], ...] = (
    ('sleep', 'sleep'),
    ('dim', 'dim'),
    ('20 percent', 'dim'),
    ('medium', 'medium'),
    ('50 percent', 'medium'),
    ('bright', 'bright'),
    ('80 percent', 'bright'),
    ('brightest', 'brightest'),
    ('full brightness', 'brightest'),
)
_LIGHT_TEMPS: tuple[tuple[str, str], ...] = (
    ('candlelight', 'candlelight'),
    ('warm', 'warm'),
    ('neutral', 'neutral'),
    ('cool', 'cool'),
    ('daylight', 'daylight'),
)
_VACUUM_ROOMS: tuple[str, ...] = (
    'living room', 'kitchen', 'dining room', 'bedroom', 'office', 'hallway', 'bathroom',
)
_HUMIDIFIER_MODES: tuple[str, ...] = ('auto', 'normal', 'sleep')
_TV_SOURCES: tuple[str, ...] = ('Netflix', 'YouTube', 'Spotify', 'HDMI 1')
_SPEAKER_SOUND_MODES: tuple[str, ...] = ('Balanced', 'Warm', 'Bass Boost', 'Voice Clarity')


def _make_action_traj(
    tid: str,
    text: str,
    *,
    target_ids: list[str],
    domains: list[str],
    props: dict[str, Any],
    friendly_name: str,
    dynamic_options: list[dict[str, Any]] | None = None,
    is_status_query: bool = False,
    is_correction: bool = False,
    category: str = 'direct',
    gap_tag: str = 'base_clean',
    modifiable_tail_offset: int | None = None,
    modifiable_base_action: dict[str, Any] | None = None,
    history: list[dict[str, Any]] | None = None,
    trailing_punct: str = '',
) -> dict[str, Any]:
    """Construct a Streaming v4 trajectory dict ready for `expand_v4_trajectory`."""
    words = tokenize_words(text)
    if not words:
        raise ValueError(f'Empty trajectory text for {tid}')
    n = len(words)
    word_labels = ['wait'] * (n - 1) + ['execute_now']
    primary_dom = domains[0] if domains else ''
    props_by_dom = {primary_dom: dict(props)} if (primary_dom and props) else {}
    summary = describe_action_summary(friendly_name, primary_dom, props) if not is_status_query else f'Checked {friendly_name}'
    trig: dict[str, Any] = {
        'word_index': n - 1,
        'target_ids': list(target_ids),
        'domains': list(domains),
        'props': dict(props),
        'props_by_domain': props_by_dom,
        'dynamic_options': list(dynamic_options or []),
        'is_status_query': bool(is_status_query),
        'is_correction': bool(is_correction),
        'action_summary': summary,
    }
    mod_indices: list[int] = []
    if modifiable_tail_offset is not None and 0 < modifiable_tail_offset < n:
        mod_indices = [n - 1 - modifiable_tail_offset]
    return {
        'trajectory_id': tid,
        'text': text + trailing_punct,
        'words': words,
        'word_labels': word_labels,
        'modifiable_indices': mod_indices,
        'modifiable_base_action': modifiable_base_action,
        'triggers': [trig],
        'history': list(history or []),
        'category': category,
        'gap_tag': gap_tag,
        'trailing_punct': trailing_punct,
        'synthetic': True,
    }


def _generate_streaming_trajectories(catalog_entities: list[dict[str, str]], seed: int = 2026) -> list[dict[str, Any]]:
    """Synthesize diverse single-clause, multi-entity, scope-trap, status, correction, conv, and accidental trajectories."""
    rng = random.Random(seed)
    by_domain: dict[str, list[dict[str, str]]] = {}
    for ent in catalog_entities:
        by_domain.setdefault(ent['domain'], []).append(ent)

    lights = by_domain.get('light', [])
    media_players = by_domain.get('media_player', [])
    humidifiers = by_domain.get('humidifier', [])
    vacuums = by_domain.get('vacuum', [])
    scenes = by_domain.get('scene', [])
    weathers = by_domain.get('weather', [])

    trajs: list[dict[str, Any]] = []
    idx = 0

    def _next_id(prefix: str) -> str:
        nonlocal idx
        idx += 1
        return f'{prefix}_{idx:05d}'

    # 1. Light commands: power, brightness, color, temperature, relative steps, adaptive, multi-entity, status.
    for lt in lights:
        fname = lt['friendly_name']
        eid = lt['entity_id']
        lname = fname.lower()
        for power, verb in (('on', 'turn on'), ('off', 'turn off'), ('on', 'switch on'), ('off', 'switch off'), ('toggle', 'toggle')):
            pfx = rng.choice(_POLITE_PREFIXES)
            txt = f'{pfx}{verb} the {lname}'.strip()
            trajs.append(_make_action_traj(
                _next_id('light_pwr'), txt,
                target_ids=[eid], domains=['light'], props={'power': power}, friendly_name=fname,
                category='light:direct',
            ))
        for b_phrase, b_lvl in _LIGHT_BRIGHTNESS:
            pfx = rng.choice(_POLITE_PREFIXES)
            for tmpl in (
                f'{pfx}set the {lname} to {b_phrase}',
                f'{pfx}turn on the {lname} at {b_phrase}',
            ):
                props = {'brightness': b_lvl} if 'set ' in tmpl else {'power': 'on', 'brightness': b_lvl}
                mod_base = {
                    'target_ids': [eid], 'domains': ['light'], 'props': {'power': 'on'},
                    'props_by_domain': {'light': {'power': 'on'}}, 'dynamic_options': [],
                    'is_status_query': False, 'is_correction': False,
                    'action_summary': describe_action_summary(fname, 'light', {'power': 'on'}),
                } if 'turn on ' in tmpl else None
                tail_off = len(tokenize_words(f'at {b_phrase}')) if mod_base is not None else None
                trajs.append(_make_action_traj(
                    _next_id('light_bri'), tmpl.strip(),
                    target_ids=[eid], domains=['light'], props=props, friendly_name=fname,
                    category='light:direct',
                    modifiable_tail_offset=tail_off,
                    modifiable_base_action=mod_base,
                ))
        for color in rng.sample(_LIGHT_COLORS, k=4):
            txt = f'change the {lname} to {color}'
            trajs.append(_make_action_traj(
                _next_id('light_col'), txt,
                target_ids=[eid], domains=['light'], props={'color': color}, friendly_name=fname,
                category='light:direct',
            ))
        for t_phrase, t_lvl in rng.sample(_LIGHT_TEMPS, k=3):
            txt = f'set the {lname} to {t_phrase}'
            trajs.append(_make_action_traj(
                _next_id('light_tmp'), txt,
                target_ids=[eid], domains=['light'], props={'temperature': t_lvl}, friendly_name=fname,
                category='light:direct',
            ))
        for step_phrase, prop_k, prop_v in (
            (f'brighten the {lname}', 'brightness_step', 'up'),
            (f'dim the {lname} a bit', 'brightness_step', 'down'),
            (f'make the {lname} warmer', 'temperature_step', 'warmer'),
            (f'make the {lname} cooler', 'temperature_step', 'cooler'),
        ):
            trajs.append(_make_action_traj(
                _next_id('light_rel'), step_phrase,
                target_ids=[eid], domains=['light'], props={prop_k: prop_v}, friendly_name=fname,
                category='light:relative',
            ))
        trajs.append(_make_action_traj(
            _next_id('light_adapt'), f'set the {lname} to adaptive lighting',
            target_ids=[eid], domains=['light'], props={'adaptive': True}, friendly_name=fname,
            category='light:direct',
        ))
        trajs.append(_make_action_traj(
            _next_id('light_stat'), f'is the {lname} on',
            target_ids=[eid], domains=['light'], props={}, friendly_name=fname,
            is_status_query=True, category='light:status', trailing_punct='?',
        ))

    # Multi-entity light pairs (120 distinct combinations).
    for _ in range(120):
        a, b = rng.sample(lights, k=2)
        power, verb = rng.choice((('on', 'turn on'), ('off', 'turn off'), ('off', 'shut off')))
        txt = f'{verb} the {a["friendly_name"].lower()} and the {b["friendly_name"].lower()}'
        trajs.append(_make_action_traj(
            _next_id('light_multi'), txt,
            target_ids=[a['entity_id'], b['entity_id']], domains=['light'], props={'power': power},
            friendly_name=f'{a["friendly_name"]} and {b["friendly_name"]}',
            category='light:compound',
        ))

    # 2. Media players: power, volume, volume_step, mute, playback, seek, apps, dynamic source & sound_mode, status.
    for mp in media_players:
        fname = mp['friendly_name']
        eid = mp['entity_id']
        lname = fname.lower()
        is_tv = 'tv' in eid
        for power, verb in (('on', 'turn on'), ('off', 'turn off'), ('toggle', 'toggle')):
            trajs.append(_make_action_traj(
                _next_id('mp_pwr'), f'{verb} the {lname}',
                target_ids=[eid], domains=['media_player'], props={'power': power}, friendly_name=fname,
                category='media:direct',
            ))
        for vol in (10, 20, 30, 40, 50, 60, 75, 80):
            trajs.append(_make_action_traj(
                _next_id('mp_vol'), f'set the {lname} volume to {vol} percent',
                target_ids=[eid], domains=['media_player'], props={'volume': str(vol)}, friendly_name=fname,
                category='media:direct',
            ))
        for phrase, p_k, p_v in (
            (f'turn up the {lname} volume', 'volume_step', 'volume_up'),
            (f'turn down the {lname} volume', 'volume_step', 'volume_down'),
            (f'mute the {lname}', 'mute', 'on'),
            (f'unmute the {lname}', 'mute', 'off'),
            (f'pause the {lname}', 'playback', 'media_pause'),
            (f'resume playback on the {lname}', 'playback', 'media_play'),
            (f'skip to the next track on the {lname}', 'playback', 'media_next_track'),
            (f'go back to the previous song on the {lname}', 'playback', 'media_previous_track'),
            (f'skip forward 30 seconds on the {lname}', 'seek', '30'),
            (f'rewind 10 seconds on the {lname}', 'seek', '-10'),
            (f'turn shuffle on for the {lname}', 'shuffle', 'on'),
        ):
            trajs.append(_make_action_traj(
                _next_id('mp_ctrl'), phrase,
                target_ids=[eid], domains=['media_player'], props={p_k: p_v}, friendly_name=fname,
                category='media:direct',
            ))
        if is_tv:
            for app_name, app_url in (
                ('Netflix', 'https://www.netflix.com/title'),
                ('YouTube', 'https://www.youtube.com'),
                ('Spotify', 'spotify://'),
            ):
                for tmpl in (f'open {app_name} on the {lname}', f'launch {app_name} on the {lname}'):
                    trajs.append(_make_action_traj(
                        _next_id('mp_app'), tmpl,
                        target_ids=[eid], domains=['media_player'], props={'app': app_url}, friendly_name=fname,
                        category='media:direct',
                    ))
            for src in _TV_SOURCES:
                for tmpl in (f'switch the {lname} to {src}', f'set the {lname} input to {src}'):
                    trajs.append(_make_action_traj(
                        _next_id('mp_src'), tmpl,
                        target_ids=[eid], domains=['media_player'], props={}, friendly_name=fname,
                        dynamic_options=[{
                            'domain': 'media_player',
                            'prop': 'source',
                            'candidates': list(_TV_SOURCES),
                            'targets': [src],
                        }],
                        category='media:direct',
                    ))
        else:
            for sm in _SPEAKER_SOUND_MODES:
                for tmpl in (f'set the {lname} sound mode to {sm}', f'switch {lname} EQ to {sm}'):
                    trajs.append(_make_action_traj(
                        _next_id('mp_eq'), tmpl,
                        target_ids=[eid], domains=['media_player'], props={}, friendly_name=fname,
                        dynamic_options=[{
                            'domain': 'media_player',
                            'prop': 'sound_mode',
                            'candidates': list(_SPEAKER_SOUND_MODES),
                            'targets': [sm],
                        }],
                        category='media:direct',
                    ))
        trajs.append(_make_action_traj(
            _next_id('mp_stat'), f'what is playing on the {lname}',
            target_ids=[eid], domains=['media_player'], props={}, friendly_name=fname,
            is_status_query=True, category='media:status', trailing_punct='?',
        ))

    # 3. Humidifier commands: power, target humidity, step, dynamic mode, status.
    for hum in humidifiers:
        fname = hum['friendly_name']
        eid = hum['entity_id']
        lname = fname.lower()
        for power, verb in (('on', 'turn on'), ('off', 'turn off'), ('toggle', 'toggle')):
            for room_pfx in ('', 'living room '):
                trajs.append(_make_action_traj(
                    _next_id('hum_pwr'), f'{verb} the {room_pfx}{lname}',
                    target_ids=[eid], domains=['humidifier'], props={'power': power}, friendly_name=fname,
                    category='humidifier:direct',
                ))
        for pct in (35, 40, 45, 50, 55, 60, 65, 70):
            for tmpl in (f'set the {lname} to {pct} percent', f'set target humidity to {pct} percent'):
                trajs.append(_make_action_traj(
                    _next_id('hum_pct'), tmpl,
                    target_ids=[eid], domains=['humidifier'], props={'humidity': str(pct)}, friendly_name=fname,
                    category='humidifier:direct',
                ))
        for mode in _HUMIDIFIER_MODES:
            for tmpl in (f'set the {lname} to {mode} mode', f'put the {lname} in {mode} mode'):
                trajs.append(_make_action_traj(
                    _next_id('hum_mode'), tmpl,
                    target_ids=[eid], domains=['humidifier'], props={}, friendly_name=fname,
                    dynamic_options=[{
                        'domain': 'humidifier',
                        'prop': 'mode',
                        'candidates': list(_HUMIDIFIER_MODES),
                        'targets': [mode],
                    }],
                    category='humidifier:direct',
                ))
        trajs.append(_make_action_traj(
            _next_id('hum_up'), f'turn up the {lname}',
            target_ids=[eid], domains=['humidifier'], props={'humidity_step': 'up'}, friendly_name=fname,
            category='humidifier:relative',
        ))
        trajs.append(_make_action_traj(
            _next_id('hum_dn'), f'turn down the {lname}',
            target_ids=[eid], domains=['humidifier'], props={'humidity_step': 'down'}, friendly_name=fname,
            category='humidifier:relative',
        ))
        trajs.append(_make_action_traj(
            _next_id('hum_stat'), f'what is the {lname} set to',
            target_ids=[eid], domains=['humidifier'], props={}, friendly_name=fname,
            is_status_query=True, category='humidifier:status', trailing_punct='?',
        ))

    # 4. Vacuum commands: whole house, room cleaning (with modifiable scope trap!), stop, dock, status.
    for vac in vacuums:
        fname = vac['friendly_name']
        eid = vac['entity_id']
        for cmd, phrases in (
            ('stop', ('stop the robot vacuum', 'pause the vacuum', 'stop vacuuming')),
            ('return_to_base', ('send the vacuum back to the dock', 'dock the robot vacuum', 'send the vacuum home')),
            ('clean', ('start the robot vacuum', 'vacuum the whole house', 'run the robot vacuum')),
        ):
            for phrase in phrases:
                trajs.append(_make_action_traj(
                    _next_id('vac_cmd'), phrase,
                    target_ids=[eid], domains=['vacuum'], props={'command': cmd}, friendly_name=fname,
                    category='vacuum:direct',
                ))
        vac_clean_base = {
            'target_ids': [eid], 'domains': ['vacuum'], 'props': {'command': 'clean'},
            'props_by_domain': {'vacuum': {'command': 'clean'}}, 'dynamic_options': [],
            'is_status_query': False, 'is_correction': False,
            'action_summary': describe_action_summary(fname, 'vacuum', {'command': 'clean'}),
        }
        for room in _VACUUM_ROOMS:
            for verb_pfx in ('send the vacuum to clean', 'tell the robot vacuum to clean'):
                txt = f'{verb_pfx} the {room}'
                tail_off = len(tokenize_words(f'the {room}'))
                trajs.append(_make_action_traj(
                    _next_id('vac_room'), txt,
                    target_ids=[eid], domains=['vacuum'], props={'command': 'clean'}, friendly_name=fname,
                    dynamic_options=[{
                        'domain': 'vacuum',
                        'prop': 'rooms',
                        'candidates': list(_VACUUM_ROOMS),
                        'targets': [room],
                    }],
                    category='vacuum:direct',
                    modifiable_tail_offset=tail_off,
                    modifiable_base_action=vac_clean_base,
                ))
        for r1, r2 in (('kitchen', 'living room'), ('bedroom', 'hallway'), ('office', 'dining room'), ('kitchen', 'dining room')):
            txt = f'send the vacuum to clean the {r1} and {r2}'
            trajs.append(_make_action_traj(
                _next_id('vac_rooms'), txt,
                target_ids=[eid], domains=['vacuum'], props={'command': 'clean'}, friendly_name=fname,
                dynamic_options=[{
                    'domain': 'vacuum',
                    'prop': 'rooms',
                    'candidates': list(_VACUUM_ROOMS),
                    'targets': [r1, r2],
                }],
                category='vacuum:compound',
            ))
        trajs.append(_make_action_traj(
            _next_id('vac_stat'), 'where is the robot vacuum right now',
            target_ids=[eid], domains=['vacuum'], props={}, friendly_name=fname,
            is_status_query=True, category='vacuum:status', trailing_punct='?',
        ))

    # 5. Scenes.
    for sc in scenes:
        fname = sc['friendly_name']
        eid = sc['entity_id']
        lname = fname.lower()
        for tmpl in (
            f'activate {lname}',
            f'turn on the {lname} scene',
            f'start {lname} mode',
            f'set the house to {lname}',
            f'enable {lname} scene',
        ):
            trajs.append(_make_action_traj(
                _next_id('scene'), tmpl,
                target_ids=[eid], domains=['scene'], props={'activate': True}, friendly_name=fname,
                category='scene:direct',
            ))

    # 6. Timers (duration, clock, cancel, extend).
    timer_eid = 'harness.timer'
    for mins in (1, 2, 3, 5, 10, 15, 20, 30, 45):
        unit = 'minute' if mins == 1 else 'minutes'
        for tmpl in (f'set a timer for {mins} {unit}', f'start a {mins} {unit} timer'):
            trajs.append(_make_action_traj(
                _next_id('timer_m'), tmpl,
                target_ids=[timer_eid], domains=['timer'],
                props={'action': 'set', 'when': 'duration', 'hours': '0', 'minutes': str(mins), 'seconds': '0'},
                friendly_name='Timer', category='timer:direct',
            ))
    for secs in (15, 30, 45):
        trajs.append(_make_action_traj(
            _next_id('timer_s'), f'set a timer for {secs} seconds',
            target_ids=[timer_eid], domains=['timer'],
            props={'action': 'set', 'when': 'duration', 'hours': '0', 'minutes': '0', 'seconds': str(secs)},
            friendly_name='Timer', category='timer:direct',
        ))
    for hrs in (1, 2, 3):
        unit = 'hour' if hrs == 1 else 'hours'
        trajs.append(_make_action_traj(
            _next_id('timer_h'), f'set a timer for {hrs} {unit}',
            target_ids=[timer_eid], domains=['timer'],
            props={'action': 'set', 'when': 'duration', 'hours': str(hrs), 'minutes': '0', 'seconds': '0'},
            friendly_name='Timer', category='timer:direct',
        ))
    for hr, mn, mer in ((7, 0, 'am'), (8, 30, 'am'), (6, 15, 'pm'), (9, 45, 'pm')):
        t_str = f'{hr} {mer}' if mn == 0 else f'{hr}:{mn:02d} {mer}'
        trajs.append(_make_action_traj(
            _next_id('timer_clk'), f'set an alarm for {t_str}',
            target_ids=[timer_eid], domains=['timer'],
            props={'action': 'set', 'when': 'clock', 'clock_hour': str(hr), 'clock_minute': str(mn), 'meridiem': mer},
            friendly_name='Timer', category='timer:direct',
        ))
    for phrase in ('cancel the timer', 'stop the timer', 'clear my active timer', 'cancel all timers'):
        trajs.append(_make_action_traj(
            _next_id('timer_cxl'), phrase,
            target_ids=[timer_eid], domains=['timer'], props={'action': 'cancel'},
            friendly_name='Timer', category='timer:direct',
        ))
    for add_m in (5, 10, 15):
        trajs.append(_make_action_traj(
            _next_id('timer_ext'), f'add {add_m} minutes to the timer',
            target_ids=[timer_eid], domains=['timer'],
            props={'action': 'extend', 'when': 'duration', 'hours': '0', 'minutes': str(add_m), 'seconds': '0'},
            friendly_name='Timer', category='timer:relative',
        ))

    # 7. Weather status queries.
    weather_eid = weathers[0]['entity_id'] if weathers else 'weather.home_weather'
    weather_name = weathers[0]['friendly_name'] if weathers else 'Home Weather'
    for phrase in (
        'what is the weather outside',
        'how warm is it outside right now',
        'is it going to rain today',
        'check the weather forecast for tomorrow',
        'what is the temperature outside',
        'will it snow this evening',
        'how windy is it outside',
        'give me the current weather report',
        'what does the forecast look like this weekend',
        'do I need an umbrella today',
    ):
        trajs.append(_make_action_traj(
            _next_id('weather'), phrase,
            target_ids=[weather_eid], domains=['weather'], props={}, friendly_name=weather_name,
            is_status_query=True, category='weather:forecast', trailing_punct='?',
        ))

    # 8. In-turn corrections with prior `<action performed>` history (`is_correction=True`).
    for lt in lights[:10]:
        fname = lt['friendly_name']
        eid = lt['entity_id']
        lname = fname.lower()
        hist_on = [{'text': f'turn on the {lname}', 'actions': [f'{fname} turned on']}]
        for corr_txt, props in (
            ('actually make it dim', {'brightness': 'dim'}),
            ('no set it to warm', {'temperature': 'warm'}),
            ('wait turn it off instead', {'power': 'off'}),
            ('sorry make it blue instead', {'color': 'blue'}),
        ):
            trajs.append(_make_action_traj(
                _next_id('corr_lt'), corr_txt,
                target_ids=[eid], domains=['light'], props=props, friendly_name=fname,
                is_correction=True, history=hist_on, category='light:continuation', gap_tag='correction',
            ))

    # 9. Conversational questions (`gate='conversation'`, `target_ids=[NONE_ENTITY_ID]`).
    conv_seen: set[str] = set()
    for tmpl, subcat in _CONVERSATION_TEMPLATES:
        if '{}' in tmpl and tmpl.count('{}') == 2:
            for a, b in _CONV_PAIRS:
                txt = tmpl.format(a, b)
                if txt.lower() in conv_seen:
                    continue
                conv_seen.add(txt.lower())
                words = tokenize_words(txt)
                trajs.append({
                    'trajectory_id': _next_id('conv'),
                    'text': txt + '?',
                    'words': words,
                    'word_labels': ['wait'] * (len(words) - 1) + ['conversation'],
                    'modifiable_indices': [],
                    'modifiable_base_action': None,
                    'triggers': [],
                    'history': [],
                    'category': f'conversation:{subcat}',
                    'input_type': 'conversation',
                    'gap_tag': 'conversation',
                    'trailing_punct': '?',
                    'synthetic': True,
                })
        else:
            for topic in rng.sample(_CONV_TOPICS, k=min(14, len(_CONV_TOPICS))):
                txt = tmpl.format(topic)
                if txt.lower() in conv_seen:
                    continue
                conv_seen.add(txt.lower())
                words = tokenize_words(txt)
                trajs.append({
                    'trajectory_id': _next_id('conv'),
                    'text': txt + '?',
                    'words': words,
                    'word_labels': ['wait'] * (len(words) - 1) + ['conversation'],
                    'modifiable_indices': [],
                    'modifiable_base_action': None,
                    'triggers': [],
                    'history': [],
                    'category': f'conversation:{subcat}',
                    'input_type': 'conversation',
                    'gap_tag': 'conversation',
                    'trailing_punct': '?',
                    'synthetic': True,
                })

    # 10. Accidental / ambient background speech (`wait` for words 0..2, `accidental` from word 3 onward).
    for base_utt in _ACCIDENTAL_UTTERANCES:
        for pfx in rng.sample(_ACCIDENTAL_PREFIXES, k=3):
            txt = (pfx + base_utt).strip()
            words = tokenize_words(txt)
            if len(words) < 5:
                continue
            # Label `wait` until word index 3 (4th spoken word), then `accidental` for early-drop detection.
            labels = ['wait' if i < 3 else 'accidental' for i in range(len(words))]
            trajs.append({
                'trajectory_id': _next_id('acc'),
                'text': txt,
                'words': words,
                'word_labels': labels,
                'modifiable_indices': [],
                'modifiable_base_action': None,
                'triggers': [],
                'history': [],
                'category': 'accidental',
                'trigger_category': 'accidental',
                'input_type': 'accidental',
                'gap_tag': 'accidental',
                'trailing_punct': '',
                'synthetic': True,
            })

    return trajs


def _assign_cluster_splits(
    trajs: list[dict[str, Any]],
    *,
    val_frac: float = 0.12,
    test_frac: float = 0.14,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Assign zero-leakage `train`/`val`/`test` splits grouped strictly by fuzzy canonical cluster key."""
    clusters: dict[str, list[dict[str, Any]]] = {}
    for t in trajs:
        ck = fuzzy_canonical_command(t['text']) or t['trajectory_id']
        t['group_id'] = ck
        clusters.setdefault(ck, []).append(t)

    # Stratify clusters by coarse family (`category` prefix) so every split contains all 5 gates & domains.
    by_cat: dict[str, list[str]] = {}
    for ck, items in clusters.items():
        coarse = str(items[0].get('category') or 'other').split(':')[0]
        by_cat.setdefault(coarse, []).append(ck)

    rng = random.Random(seed)
    cluster_split: dict[str, str] = {}
    for coarse, cks in sorted(by_cat.items()):
        cks_shuf = list(cks)
        rng.shuffle(cks_shuf)
        n = len(cks_shuf)
        n_test = max(1, round(n * test_frac)) if n >= 5 else 0
        n_val = max(1, round(n * val_frac)) if n >= 4 else 0
        for i, ck in enumerate(cks_shuf):
            if i < n_test:
                cluster_split[ck] = 'test'
            elif i < n_test + n_val:
                cluster_split[ck] = 'val'
            else:
                cluster_split[ck] = 'train'

    out: list[dict[str, Any]] = []
    for ck, items in clusters.items():
        sp = cluster_split[ck]
        for t in items:
            out.append({**t, 'split': sp, 'group_id': ck})
    return out


def build_trigger_dataset(
    out_dir: Path,
    *,
    seed: int = 2026,
) -> dict[str, Any]:
    """Generate zero-leakage TriggerGate 5-class streaming prefix JSONL on `demo_house_catalog.json`."""
    t0 = time.perf_counter()
    catalog_entities = _load_catalog_entities(DEMO_CATALOG_PATH)
    if not any(e['entity_id'] == 'harness.timer' for e in catalog_entities):
        catalog_entities.append({
            'entity_id': 'harness.timer',
            'friendly_name': 'Timer',
            'domain': 'timer',
            'area': '',
            'text': 'Timer | domain: timer',
        })

    raw_trajs = _generate_streaming_trajectories(catalog_entities, seed=seed)
    split_trajs = _assign_cluster_splits(raw_trajs, val_frac=0.12, test_frac=0.14, seed=seed)

    # Verify strict zero cross-split fuzzy-cluster overlap.
    split_clusters: dict[str, set[str]] = {'train': set(), 'val': set(), 'test': set()}
    for t in split_trajs:
        split_clusters[t['split']].add(t['group_id'])
    assert not (split_clusters['train'] & split_clusters['val'])
    assert not (split_clusters['train'] & split_clusters['test'])
    assert not (split_clusters['val'] & split_clusters['test'])

    trig_rows: list[dict[str, Any]] = []
    connectors = ('and', 'then', 'also')
    fillers = ('please', 'thank you', 'thanks')
    for s_idx, split_name in enumerate(('train', 'val', 'test')):
        rng = random.Random(seed + s_idx * 101)
        s_trajs = [t for t in split_trajs if t['split'] == split_name]
        for t in s_trajs:
            trig_rows.extend(_expand_trigger_trajectory(t))

        stitch_pool = [
            t for t in s_trajs
            if not t.get('history')
            and len(t.get('triggers') or ()) == 1
            and t['word_labels'][-1] == 'execute_now'
            and not t['triggers'][0].get('is_status_query')
            and not t['triggers'][0].get('is_correction')
        ]
        n_stitch = round(len(stitch_pool) * 0.25) if len(stitch_pool) >= 2 else 0
        for i in range(n_stitch):
            t_a = stitch_pool[i % len(stitch_pool)]
            t_b = rng.choice(stitch_pool)
            if t_b['trajectory_id'] == t_a['trajectory_id']:
                t_b = stitch_pool[(i + 1) % len(stitch_pool)]
            hist = [CompletedClause(text=t_a['text'], actions=(t_a['triggers'][0]['action_summary'],))]
            conn = connectors[i % len(connectors)] if (i % 4 != 3) else ''
            trig_rows.extend(
                _expand_trigger_trajectory(
                    t_b,
                    extra_history=hist,
                    prefix_connector=conn,
                    trajectory_id_override=f'stitch_{split_name}_{i:05d}',
                )
            )

        n_fill = round(len(stitch_pool) * 0.08)
        for i in range(n_fill):
            t_a = stitch_pool[i % len(stitch_pool)]
            hist = [CompletedClause(text=t_a['text'], actions=(t_a['triggers'][0]['action_summary'],))]
            f_words = tokenize_words(fillers[i % len(fillers)])
            for j in range(len(f_words)):
                trig_rows.append({
                    'trajectory_id': f'filler_{split_name}_{i:05d}',
                    'turn': t_a['group_id'],
                    'group_id': t_a['group_id'],
                    'split': split_name,
                    'word_index': j,
                    'n_words': len(f_words),
                    'is_turn_end': (j == len(f_words) - 1),
                    'state': format_streaming_state(hist, ' '.join(f_words[: j + 1])),
                    'gate': 'wait',
                    'gate_id': GATE_TO_ID['wait'],
                    'is_boundary_neg': True,
                    'is_turn_end_valid': False,
                    'has_history': True,
                    'category': 'post_action_filler',
                    'trigger_category': 'post_action_filler',
                    'input_type': 'command',
                })

    trig_path = out_dir / 'demo_trigger.jsonl'
    write_jsonl(trig_path, trig_rows)
    elapsed = round(time.perf_counter() - t0, 2)
    stats = {
        'trigger_path': trig_path.name,
        'n_catalog_entities': len(catalog_entities),
        'n_base_trajectories': len(split_trajs),
        'total_rows': len(trig_rows),
        'splits': dict(Counter(r['split'] for r in trig_rows)),
        'gates': dict(Counter(r['gate'] for r in trig_rows)),
        'cross_split_cluster_overlap': 0,
        'build_sec': elapsed,
    }
    print(f'[trigger] saved {len(trig_rows)} rows in {elapsed:.1f}s', flush=True)
    return stats


def _build_trigger_rows_from_agentic_bundle(bundle_path: Path) -> list[dict[str, Any]]:
    """Project Agentic episodes (conditionals, status, camera, weather, compound) into TriggerGate prefix rows."""
    bundle = torch.load(bundle_path, map_location='cpu', weights_only=False)
    rows: list[dict[str, Any]] = []
    for split_name, key in (('train', 'train_eps'), ('val', 'val_eps'), ('test', 'test_eps')):
        for i, ep in enumerate(bundle.get(key) or ()):
            cmd = str(ep.scenario.command or '').strip()
            words = tokenize_words(cmd)
            if not words:
                continue
            ops = [st.op for st in ep.oracle_steps]
            # Every `sample_episodes()` episode is a smart-home agentic turn (including camera disambiguation and weather).
            final_gate = 'execute_now'
            is_question_cmd = cmd.endswith('?') or ep.pattern in ('status', 'forecast') or ('speak_state' in ops) or ('answer' in ops)
            add_qmark = is_question_cmd and (i % 2 == 0)
            hist = list(ep.scenario.history or ())
            tid = f'ag_{split_name}_{i:05d}'
            ck = ep.cluster_key or fuzzy_canonical_command(cmd) or tid
            n = len(words)
            for w_idx in range(n):
                is_last = (w_idx == n - 1)
                gate = final_gate if is_last else 'wait'
                partial = ' '.join(words[: w_idx + 1])
                if is_last and add_qmark:
                    partial = partial + '?'
                state = format_streaming_state(hist, partial) if hist else partial
                rows.append({
                    'trajectory_id': tid,
                    'turn': ck,
                    'group_id': ck,
                    'split': split_name,
                    'word_index': w_idx,
                    'n_words': n,
                    'is_turn_end': is_last,
                    'state': state,
                    'gate': gate,
                    'gate_id': GATE_TO_ID[gate],
                    'is_boundary_neg': (not is_last) and (w_idx == n - 2),
                    'is_turn_end_valid': False,
                    'has_history': bool(hist),
                    'category': f'{ep.domain}:{ep.pattern}',
                    'trigger_category': 'command',
                    'input_type': 'command',
                })
    return rows


def _balance_trigger_qmarks(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip `?` from half of Streaming v4 conversation rows so `?` is never a class-specific shortcut."""
    out: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        if r.get('gate') == 'conversation' and str(r.get('state', '')).endswith('?') and (idx % 2 == 0):
            r = {**r, 'state': str(r['state'])[:-1]}
        out.append(r)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description='Generate zero-leakage synthetic datasets for the demo smart home.')
    parser.add_argument('--out-dir', type=Path, default=DATA_DIR / 'datasets')
    parser.add_argument('--train-episodes', type=int, default=4000)
    parser.add_argument('--val-episodes', type=int, default=350)
    parser.add_argument('--test-episodes', type=int, default=400)
    parser.add_argument('--rl-small-episodes', type=int, default=400)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--trigger-only', action='store_true', help='Only rebuild demo_trigger.jsonl using existing bundles')
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.trigger_only:
        trigger_summary = build_trigger_dataset(args.out_dir, seed=args.seed)
        from nano_voice_agent.training.common.dataset import read_jsonl

        trig_rows = _balance_trigger_qmarks(read_jsonl(args.out_dir / 'demo_trigger.jsonl'))
        ag_rows = _build_trigger_rows_from_agentic_bundle(args.out_dir / 'demo_agentic_compressed.pt')
        eval_keys = {r['group_id'] for r in (*trig_rows, *ag_rows) if r['split'] in ('val', 'test')}
        merged = [r for r in (*trig_rows, *ag_rows) if not (r['split'] == 'train' and r['group_id'] in eval_keys)]
        write_jsonl(args.out_dir / 'demo_trigger.jsonl', merged)
        print(f'[trigger-only] wrote {len(merged)} rows ({trigger_summary["splits"]})', flush=True)
        return

    agentic_summary = build_agentic_bundles(
        args.out_dir,
        train_n=args.train_episodes,
        val_n=args.val_episodes,
        test_n=args.test_episodes,
        rl_small_n=args.rl_small_episodes,
        seed=args.seed,
    )
    trigger_summary = build_trigger_dataset(args.out_dir, seed=args.seed)
    from nano_voice_agent.training.common.dataset import read_jsonl

    trig_path = args.out_dir / 'demo_trigger.jsonl'
    base_trig = _balance_trigger_qmarks(read_jsonl(trig_path))
    ag_trig = _build_trigger_rows_from_agentic_bundle(args.out_dir / 'demo_agentic_compressed.pt')
    eval_keys = {r['group_id'] for r in (*base_trig, *ag_trig) if r['split'] in ('val', 'test')}
    merged_trig = [r for r in (*base_trig, *ag_trig) if not (r['split'] == 'train' and r['group_id'] in eval_keys)]
    write_jsonl(trig_path, merged_trig)
    trigger_summary['trigger_enriched_rows'] = len(merged_trig)

    manifest = {
        'catalog': DEMO_CATALOG_PATH.name,
        'seed': args.seed,
        'agentic': agentic_summary,
        'trigger': trigger_summary,
    }
    manifest_path = args.out_dir / 'dataset_manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(f'[done] wrote manifest -> {manifest_path}', flush=True)


if __name__ == '__main__':
    main()
