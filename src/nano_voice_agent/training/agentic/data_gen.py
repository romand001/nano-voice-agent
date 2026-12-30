"""Exact-house 10,000-command augmented dataset generator and oracle trajectory synthesizer.

Replaces synthetic domain randomization with faithful simulation of the user's exact
64-entity Home Assistant catalog (`HouseCatalog`), pairing randomized dynamic runtime
states, rich linguistic/STT augmentation, and non-colliding prior-turn conversation
history (`CompletedClause`) with shortest exact oracle trajectories partitioned cleanly
by specialist model type (`StepperExample`, `SetStateExample`, `SpeakStateExample`).
"""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
import contextlib
import contextvars
from copy import deepcopy
from dataclasses import dataclass, field, replace
import hashlib
import io
import json
from pathlib import Path
import pickle
import random
import time
from typing import Any

from nano_voice_agent.contract.splits import categorize_episode, fuzzy_canonical_command

from nano_voice_agent.entities.entity import Entity, EntityData, WriteResult
from nano_voice_agent.entities.light import (
    BRIGHTNESS,
    COLORS,
    TEMPERATURE,
    AllLightsEntity,
    _BRIGHTNESS_LEVELS,
    _COLOR_RGB,
    _TEMP_LEVELS,
    _color_to_rgb,
    _step_ordered_level,
    status_ring_entity_id,
)
from nano_voice_agent.entities.media_player import APPS, SPOTIFY_APP_URL, YOUTUBE_APP_URL
from nano_voice_agent.runtime.agentic.harness import _describe_delta_action, format_agentic_context
from nano_voice_agent.runtime.agentic.types import (
    DEFAULT_CONTEXT_MODE,
    EntityCandidate,
    build_agentic_candidates,
    format_agentic_entity_texts,
    format_trace_line,
    invalidate_entity_cache,
    normalize_context_mode,
    set_state_prompt_suffix,
    speak_state_prompt_suffix,
)
from nano_voice_agent.sim.env import AgenticEnv, EpisodeEval, SimScenario
from nano_voice_agent.sim.ha_sim import SimulatedHATools
from nano_voice_agent.speech.streaming import CompletedClause
from nano_voice_agent.training.agentic.augment import (
    BRIGHTNESS_PHRASES,
    CHECK_PREFIXES,
    COMPOUND_JOINERS,
    OFF_VERBS,
    ON_VERBS,
    TEMP_PHRASES,
    TOGGLE_VERBS,
    augment_utterance,
    format_number,
    format_percent,
    maybe_article,
    pick_area_name,
    pick_entity_name,
    sample_prior_history,
)
from nano_voice_agent.sim.catalog import (
    BaseEntitySpec,
    HouseCatalog,
    HouseCatalogHome,
    load_house_catalog,
    sample_house_episode_state,
)

# Default directory for cached materialized datasets (relative to repository root).
DEFAULT_DATASET_DIR = Path(__file__).resolve().parents[4] / 'data' / 'datasets'

_APP_URLS: list[tuple[str, str]] = list(APPS.items())
_BRIGHTNESS_NAME_TO_PCT: dict[str, int] = {name: pct for name, (pct, _) in BRIGHTNESS.levels.items()}
_TEMP_NAME_TO_K: dict[str, int] = {name: k for name, (k, _) in TEMPERATURE.levels.items()}

# Group lights whose friendly name is unambiguous vs room area names.
_PRIMARY_GROUP_IDS: frozenset[str] = frozenset({
    'light.kitchen_spotlights',
    'light.bedroom_nightstands',
})
_EXPLICIT_GROUP_PHRASES: dict[str, tuple[str, ...]] = {
    'light.hallway_lights': ('hallway light group', 'hallway lights group'),
    'light.bathroom_lights': ('bathroom light group', 'bathroom lights group'),
}

# Primary vs secondary weather bases (dynamically falls back to first catalog weather entity).
_PRIMARY_WEATHER_BASE = 'weather.home_weather'
_SECONDARY_WEATHER_BASE = 'weather.secondary_weather'


# ---------------------------------------------------------------------------
# Public Dataclasses (Specialist Model Contracts)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OracleStep:
    """One ground-truth step in an oracle agentic trajectory."""

    op: str                                      # 'get_state' | 'set_state' | 'speak_state' | 'answer' | 'stop'
    entity_id: str | None = None
    property_targets: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OracleEpisode:
    """Complete episode pairing a `HouseCatalogHome`, `SimScenario`, and exact oracle trajectory."""

    family: str
    home: HouseCatalogHome
    scenario: SimScenario
    oracle_steps: tuple[OracleStep, ...]
    domain: str = ''
    pattern: str = ''
    source: str = 'sim'
    split: str = ''
    cluster_key: str = ''

    @property
    def category(self) -> str:
        """Combined `domain:pattern` tag (empty string if uncategorized)."""
        if self.domain and self.pattern:
            return f'{self.domain}:{self.pattern}'
        return ''


@dataclass(frozen=True)
class StepperExample:
    """One supervised example for `StepPlannerStudent`."""

    context: str
    candidates: tuple[EntityCandidate, ...]
    target_op: str
    target_entity_id: str | None
    family: str
    source: str = 'sim'


@dataclass(frozen=True)
class SetStateExample:
    """One supervised example for `ParamSelectorStudent`."""

    context: str
    questions: dict[str, Any]
    targets: dict[str, Any]
    family: str
    source: str = 'sim'


@dataclass(frozen=True)
class SpeakStateExample:
    """One supervised example for `ReadoutSelectorStudent`."""

    context: str
    questions: dict[str, Any]
    targets: dict[str, Any]
    family: str
    source: str = 'sim'


# Scheme 1 aliases preserving concrete dataclass names for `.pt` pickle compatibility.
StepPlannerExample = StepperExample
ParamSelectorExample = SetStateExample
ReadoutSelectorExample = SpeakStateExample


# ---------------------------------------------------------------------------
# Fast Offline Simulation Helper (Zero Hardware Sleep)
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _zero_sim_sleep():
    """Skip short hardware settle delays (`<= 2s`) during offline rollouts without expiring active timers."""
    orig_sleep = asyncio.sleep

    async def _fast_sleep(delay: float, result: Any = None) -> Any:
        if delay <= 2.0:
            return result
        return await orig_sleep(delay, result)

    asyncio.sleep = _fast_sleep  # type: ignore[assignment]
    try:
        yield
    finally:
        asyncio.sleep = orig_sleep


# ---------------------------------------------------------------------------
# Catalog Capability & Expected-State Helpers
# ---------------------------------------------------------------------------


def _clamp_kelvin(spec: BaseEntitySpec, kelvin: int) -> int:
    """Clamp target Kelvin to one light's exact hardware min/max bounds."""
    low = int(spec.static_attrs.get('min_color_temp_kelvin', 2000))
    high = int(spec.static_attrs.get('max_color_temp_kelvin', 6500))
    return max(low, min(high, kelvin))


def _area_member_light_specs(catalog: HouseCatalog, area_id: str) -> list[BaseEntitySpec]:
    """Return exact `BaseEntitySpec`s belonging to `AreaLightsEntity(area_id)`."""
    ring_id = status_ring_entity_id()
    return [e for e in catalog.lights if e.area_id == area_id and e.entity_id != ring_id]


def _all_lights_member_specs(catalog: HouseCatalog) -> list[BaseEntitySpec]:
    """Return exact `BaseEntitySpec`s belonging to `AllLightsEntity`."""
    ring_id = status_ring_entity_id()
    return [e for e in catalog.lights if e.entity_id != ring_id]


def _expected_adaptive_switches(
    home: HouseCatalogHome,
    target_light_ids: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Compute exact Adaptive Lighting switch IDs mutated by `_resume_adaptive()`."""
    states = home.initial_states

    def _members(eid: str) -> list[str]:
        attrs = (states.get(eid) or {}).get('attributes') or {}
        return list(attrs.get('entity_id') or attrs.get('group_entities') or ())

    mine: set[str] = set()
    for lid in target_light_ids:
        mine.add(lid)
        mine.update(_members(lid))

    affected_switches: dict[str, dict[str, Any]] = {}
    for eid, st in states.items():
        if not eid.startswith('switch.'):
            continue
        manual = (st.get('attributes') or {}).get('manual_control')
        if not isinstance(manual, list):
            continue
        for mid in manual:
            if mine & ({mid} | set(_members(mid))):
                affected_switches[eid] = {}
                break
    return affected_switches


_SIM_AUGMENT_ENABLED: contextvars.ContextVar[bool] = contextvars.ContextVar('_SIM_AUGMENT_ENABLED', default=True)


def _maybe_augment_utterance(rng: random.Random, cmd: str, **kwargs: Any) -> str:
    """Apply `augment_utterance` unless unaugmented base sampling (`augment=False`) is active."""
    if not _SIM_AUGMENT_ENABLED.get():
        return cmd
    return augment_utterance(rng, cmd, **kwargs)


def _attach_random_history(
    rng: random.Random,
    home: HouseCatalogHome,
    *,
    exclude_entity_ids: Iterable[str] = (),
    exclude_area_ids: Iterable[str] = (),
) -> tuple[CompletedClause, ...]:
    """Sample non-colliding prior-turn `CompletedClause` history for a non-continuation episode."""
    if not _SIM_AUGMENT_ENABLED.get():
        return ()
    return sample_prior_history(
        rng,
        light_specs=home.light_specs,
        area_names=home.area_names,
        scene_specs=home.scene_specs,
        humidifier_specs=home.humidifier_specs,
        media_specs=home.media_specs,
        vacuum_spec=home.vacuum_spec,
        exclude_entity_ids=exclude_entity_ids,
        exclude_area_ids=exclude_area_ids,
    )


def _supports_temp(spec: BaseEntitySpec) -> bool:
    return 'color_temp' in (spec.static_attrs.get('supported_color_modes') or ())


def _supports_color(spec: BaseEntitySpec) -> bool:
    modes = set(spec.static_attrs.get('supported_color_modes') or ())
    return bool(modes & {'rgb', 'xy', 'hs', 'rgbw', 'rgbww'})


def _light_ref(rng: random.Random, spec: BaseEntitySpec, catalog: HouseCatalog) -> str:
    """Format a natural spoken reference for a single or group light."""
    if spec.entity_id in _EXPLICIT_GROUP_PHRASES:
        return rng.choice(_EXPLICIT_GROUP_PHRASES[spec.entity_id])
    area_name = catalog.area_names.get(spec.area_id or '')
    return pick_entity_name(
        rng,
        spec.entity_id,
        spec.friendly_name,
        area_id=spec.area_id,
        area_name=area_name,
    )


def _primary_weather_base(catalog: HouseCatalog) -> str:
    """Return the primary weather entity ID from `catalog` (provider-agnostic)."""
    ids = [w.entity_id for w in catalog.weather_bases]
    if _PRIMARY_WEATHER_BASE in ids:
        return _PRIMARY_WEATHER_BASE
    return ids[0]


def _weather_base(catalog: HouseCatalog, rng: random.Random) -> tuple[str, bool]:
    """Pick primary weather base (85%) or explicit secondary base (15%) if present."""
    ids = [w.entity_id for w in catalog.weather_bases]
    if _SECONDARY_WEATHER_BASE in ids and len(ids) > 1 and rng.random() < 0.15:
        return _SECONDARY_WEATHER_BASE, True
    return _primary_weather_base(catalog), False


def _color_areas(catalog: HouseCatalog) -> list[str]:
    """Return non-empty area IDs where at least one member light supports RGB/XY color."""
    out: list[str] = []
    for aid in catalog.non_empty_area_ids:
        members = _area_member_light_specs(catalog, aid)
        if members and any(_supports_color(m) for m in members):
            out.append(aid)
    return out


# ---------------------------------------------------------------------------
# 13 Exact-House Oracle Episode Builders
# ---------------------------------------------------------------------------


def _ep_direct_light(rng: random.Random, home: HouseCatalogHome) -> OracleEpisode:
    """Direct light writes covering single lights, shower lights, status ring, groups, areas, and all lights."""
    cat = home.catalog
    ring_id = status_ring_entity_id()
    roll = rng.random()

    target_specs: list[BaseEntitySpec]
    exclude_ids: set[str] = set()
    exclude_areas: set[str] = set()

    if roll < 0.10:
        eid = AllLightsEntity.id
        spoken_target = rng.choice(('all lights', 'all the lights', 'every light', 'whole house lights'))
        target_specs = _all_lights_member_specs(cat)
        exclude_ids.add(AllLightsEntity.id)
        can_temp, can_color, can_adaptive = True, False, True
    elif roll < 0.38:
        aid = rng.choice(cat.non_empty_area_ids)
        aname = pick_area_name(rng, aid, cat.area_names[aid])
        eid = aid
        spoken_target = rng.choice((f'{aname} lights', f'all {aname} lights', f'lights in the {aname}'))
        target_specs = _area_member_light_specs(cat, aid)
        exclude_ids.add(aid)
        exclude_areas.add(aid)
        can_temp = any(_supports_temp(m) for m in target_specs)
        can_color = any(_supports_color(m) for m in target_specs)
        can_adaptive = True
    elif roll < 0.52:
        # Unambiguous group lights (Kitchen Spotlights, Nightstand Lamps) + rare explicit group names.
        group_pool = [g for g in cat.group_lights if g.entity_id in _PRIMARY_GROUP_IDS]
        if rng.random() < 0.15:
            extra = [g for g in cat.group_lights if g.entity_id in _EXPLICIT_GROUP_PHRASES]
            if extra:
                group_pool = extra
        spec = rng.choice(group_pool)
        eid = spec.entity_id
        spoken_target = _light_ref(rng, spec, cat)
        target_specs = [spec]
        exclude_ids.update((eid, *spec.members))
        if spec.area_id:
            exclude_areas.add(spec.area_id)
        can_temp = _supports_temp(spec)
        can_color = _supports_color(spec)
        can_adaptive = True
    elif roll < 0.56 and cat.entity_spec(ring_id) is not None:
        # Explicitly cover RGB-only speaker status ring (power, brightness, color only).
        spec = cat.entity_spec(ring_id)
        assert spec is not None
        eid = spec.entity_id
        spoken_target = _light_ref(rng, spec, cat)
        target_specs = [spec]
        exclude_ids.add(eid)
        can_temp, can_color, can_adaptive = False, True, False
    else:
        spec = rng.choice(cat.single_lights)
        eid = spec.entity_id
        spoken_target = _light_ref(rng, spec, cat)
        target_specs = [spec]
        exclude_ids.add(eid)
        if spec.area_id:
            exclude_areas.add(spec.area_id)
        can_temp = _supports_temp(spec)
        can_color = _supports_color(spec)
        can_adaptive = True

    variants = ['off', 'on', 'brightness']
    if can_temp:
        variants.extend(['temp', 'on_bright_temp'])
    if can_color:
        variants.extend(['color', 'on_bright_color'])
    if can_adaptive:
        variants.append('adaptive')
    variant = rng.choice(variants)

    art_target = maybe_article(rng, spoken_target)
    expected_states: dict[str, Any] = {}

    if variant == 'off':
        cmd = rng.choice((
            f'{rng.choice(OFF_VERBS)} {art_target}',
            f'{spoken_target} off',
            f'turn {art_target} off',
        ))
        targets: dict[str, Any] = {'include_power': True, 'power': 'off'}
        for sp in target_specs:
            expected_states[sp.entity_id] = {'state': 'off'}
    elif variant == 'on':
        cmd = rng.choice((
            f'{rng.choice(ON_VERBS)} {art_target}',
            f'{spoken_target} on',
            f'turn {art_target} on',
        ))
        targets = {'include_power': True, 'power': 'on'}
        for sp in target_specs:
            expected_states[sp.entity_id] = {'state': 'on'}
    elif variant == 'brightness':
        lvl_name, pct = rng.choice(_BRIGHTNESS_LEVELS)
        phr = rng.choice(BRIGHTNESS_PHRASES[lvl_name])
        cmd = rng.choice((
            f'set {art_target} {phr}',
            f'{spoken_target} {phr}',
            f'put {art_target} {phr}',
        ))
        targets = {'include_brightness': True, 'brightness': lvl_name}
        b_val = round(pct * 255 / 100)
        for sp in target_specs:
            expected_states[sp.entity_id] = {'state': 'on', 'attributes': {'brightness': b_val}}
    elif variant == 'temp':
        t_name, kelvin = rng.choice(_TEMP_LEVELS)
        phr = rng.choice(TEMP_PHRASES[t_name])
        cmd = rng.choice((
            f'set {art_target} to {phr}',
            f'make {art_target} {phr}',
            f'{spoken_target} {phr}',
        ))
        targets = {'include_temperature': True, 'temperature': t_name}
        for sp in target_specs:
            expected_states[sp.entity_id] = {'state': 'on', 'attributes': {'color_temp_kelvin': _clamp_kelvin(sp, kelvin)}}
    elif variant == 'color':
        col = rng.choice(COLORS)
        cmd = rng.choice((
            f'turn {art_target} {col}',
            f'set {art_target} color to {col}',
            f'{spoken_target} {col}',
            f'make {art_target} {col}',
        ))
        targets = {'include_color': True, 'color': col}
        for sp in target_specs:
            expected_states[sp.entity_id] = {'state': 'on'}
    elif variant == 'on_bright_temp':
        lvl_name, pct = rng.choice(_BRIGHTNESS_LEVELS)
        t_name, kelvin = rng.choice(_TEMP_LEVELS)
        cmd = rng.choice((
            f'turn on {art_target} to {lvl_name} and {rng.choice(TEMP_PHRASES[t_name])}',
            f'{spoken_target} on {lvl_name} {t_name}',
        ))
        targets = {
            'include_power': True, 'power': 'on',
            'include_brightness': True, 'brightness': lvl_name,
            'include_temperature': True, 'temperature': t_name,
        }
        b_val = round(pct * 255 / 100)
        for sp in target_specs:
            expected_states[sp.entity_id] = {
                'state': 'on',
                'attributes': {'brightness': b_val, 'color_temp_kelvin': _clamp_kelvin(sp, kelvin)},
            }
    elif variant == 'on_bright_color':
        lvl_name, pct = rng.choice(_BRIGHTNESS_LEVELS)
        col = rng.choice(COLORS)
        cmd = rng.choice((
            f'turn on {art_target} {col} at {lvl_name}',
            f'set {art_target} to {col} and {lvl_name} brightness',
        ))
        targets = {
            'include_power': True, 'power': 'on',
            'include_brightness': True, 'brightness': lvl_name,
            'include_color': True, 'color': col,
        }
        b_val = round(pct * 255 / 100)
        for sp in target_specs:
            expected_states[sp.entity_id] = {'state': 'on', 'attributes': {'brightness': b_val}}
    else:
        cmd = rng.choice((
            f'put {art_target} back on adaptive lighting',
            f'resume adaptive lighting on {art_target}',
            f'{spoken_target} adaptive lighting',
        ))
        targets = {'include_adaptive': True}
        expected_states = _expected_adaptive_switches(home, [sp.entity_id for sp in target_specs])

    history = _attach_random_history(rng, home, exclude_entity_ids=exclude_ids, exclude_area_ids=exclude_areas)
    scenario = SimScenario(
        command=_maybe_augment_utterance(rng, cmd),
        initial_states=home.initial_states,
        expected_states=expected_states,
        expect_silent=True,
        max_get_states=0,
        history=history,
        forecasts=home.forecasts,
    )
    return OracleEpisode(
        family='direct_light',
        home=home,
        scenario=scenario,
        oracle_steps=(OracleStep('set_state', eid, targets), OracleStep('stop')),
    )


def _ep_direct_other_device(rng: random.Random, home: HouseCatalogHome) -> OracleEpisode:
    """Direct writes across humidifier, TV + 2 speakers, Roomba, both scenes, timers, and all auto-lights."""
    cat = home.catalog
    # Cardinality-aware domain weights: prioritize high-slot/high-option domains (timer, media, vacuum, humidifier).
    kind = rng.choices(
        ['humidifier', 'media_player', 'vacuum', 'scene', 'timer', 'auto_lights'],
        weights=[0.16, 0.26, 0.20, 0.04, 0.24, 0.10],
        k=1,
    )[0]

    if kind == 'humidifier':
        spec = rng.choice(cat.humidifiers)
        eid = spec.entity_id
        name = pick_entity_name(rng, eid, spec.friendly_name, area_id=spec.area_id, area_name=cat.area_names.get(spec.area_id or ''))
        art = maybe_article(rng, name)
        sub = rng.choices(['on', 'off', 'humidity', 'mode', 'on_humidity'], weights=[0.12, 0.16, 0.36, 0.22, 0.14], k=1)[0]
        if sub == 'off':
            cmd = rng.choice((f'{rng.choice(OFF_VERBS)} {art}', f'{name} off'))
            targets = {'include_power': True, 'power': 'off'}
            exp = {eid: {'state': 'off'}}
        elif sub == 'on':
            cmd = rng.choice((f'{rng.choice(ON_VERBS)} {art}', f'{name} on'))
            targets = {'include_power': True, 'power': 'on'}
            exp = {eid: {'state': 'on'}}
        elif sub == 'humidity':
            val = rng.choice([30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80])
            pct = format_percent(rng, val)
            cmd = rng.choice((f'set {art} to {pct}', f'{name} {pct}', f'put {art} at {pct}', f'set {art} humidity to {pct}'))
            targets = {'include_humidity': True, 'humidity': str(val)}
            exp = {eid: {'attributes': {'humidity': val}}}
        elif sub == 'mode':
            mode = rng.choice(['auto', 'sleep', 'normal'])
            cmd = rng.choice((f'put {art} in {mode} mode', f'set {art} mode to {mode}', f'{name} {mode} mode'))
            targets = {'include_mode': True, 'mode': mode}
            exp = {eid: {'attributes': {'mode': mode}}}
        else:
            val = rng.choice([30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80])
            pct = format_percent(rng, val)
            cmd = f'turn on {art} and set it to {pct}'
            targets = {'include_power': True, 'power': 'on', 'include_humidity': True, 'humidity': str(val)}
            exp = {eid: {'state': 'on', 'attributes': {'humidity': val}}}

        history = _attach_random_history(rng, home, exclude_entity_ids=(eid,))
        return OracleEpisode(
            family='direct_humidifier',
            home=home,
            scenario=SimScenario(
                command=_maybe_augment_utterance(rng, cmd),
                initial_states=home.initial_states,
                expected_states=exp,
                expect_silent=True,
                max_get_states=0,
                history=history,
                forecasts=home.forecasts,
            ),
            oracle_steps=(OracleStep('set_state', eid, targets), OracleStep('stop')),
        )

    if kind == 'media_player':
        # Weight TV ~55%, two speakers ~45% combined so all 3 media players get heavy coverage.
        mp_weights = [0.55 if m.entity_id == 'media_player.tv' else 0.225 for m in cat.media_players]
        spec = rng.choices(cat.media_players, weights=mp_weights, k=1)[0]
        eid = spec.entity_id
        is_tv = spec.device_class == 'tv'
        name = pick_entity_name(rng, eid, spec.friendly_name, area_id=spec.area_id, area_name=cat.area_names.get(spec.area_id or ''))
        art = maybe_article(rng, name)
        vol_target_id = spec.volume_entity_id or eid

        sub_choices = ['power', 'playback', 'volume', 'volume_step', 'mute', 'shuffle', 'repeat']
        sub_weights = [0.10, 0.16, 0.22, 0.12, 0.14, 0.08, 0.08]
        if is_tv:
            sub_choices.append('app')
            sub_weights.append(0.18)
        sub = rng.choices(sub_choices, weights=sub_weights, k=1)[0]

        if sub == 'power':
            val = rng.choice(['on', 'off'])
            verb = rng.choice(ON_VERBS if val == 'on' else OFF_VERBS)
            cmd = rng.choice((f'{verb} {art}', f'{name} {val}'))
            targets = {'include_power': True, 'power': val}
            exp = {eid: {'state': 'off'}} if val == 'off' else {eid: {}}
        elif sub == 'app':
            url, app_name = rng.choice(_APP_URLS)
            cmd = rng.choice((
                f'open {app_name} on {art}',
                f'launch {app_name} on {art}',
                f'{name} {app_name}',
                f'put {app_name} on {art}',
                f'open {app_name}',
                f'launch {app_name}',
            ))
            targets = {'include_app': True, 'app': url}
            exp = {eid: {'state': 'playing', 'attributes': {'app_name': app_name}}}
        elif sub == 'playback':
            act, phrases = rng.choice((
                ('media_pause', (f'pause {art}', f'{name} pause')),
                ('media_play', (f'resume {art}', f'play {art}', f'unpause {art}')),
                ('media_stop', (f'stop playback on {art}', f'stop {art}')),
                ('media_next_track', (f'next track on {art}', f'skip on {art}', f'next song on {art}')),
                ('media_previous_track', (f'previous track on {art}', f'go back a song on {art}')),
            ))
            cmd = rng.choice(phrases)
            targets = {'include_playback': True, 'playback': act}
            if act == 'media_pause':
                exp = {eid: {'state': 'paused'}}
            elif act == 'media_play':
                exp = {eid: {'state': 'playing'}}
            elif act == 'media_stop':
                exp = {eid: {'state': 'idle'}}
            else:
                exp = {eid: {}}
        elif sub == 'volume':
            vol = rng.choice(list(range(0, 101, 5)))
            pct = format_percent(rng, vol)
            cmd = rng.choice((f'set {art} volume to {pct}', f'{name} volume {pct}', f'put {art} at {pct} volume'))
            targets = {'include_volume': True, 'volume': str(vol)}
            exp = {vol_target_id: {'attributes': {'volume_level': vol / 100}}}
        elif sub == 'volume_step':
            step = rng.choice(['volume_up', 'volume_down'])
            word = 'up' if step == 'volume_up' else 'down'
            cmd = rng.choice((f'turn {word} {art} volume', f'{name} volume {word}', f'turn {art} {word}', f'make {art} {"louder" if step == "volume_up" else "quieter"}'))
            targets = {'include_volume_step': True, 'volume_step': step}
            exp = {eid: {}}
        elif sub == 'mute':
            mute_on = rng.choice([True, False])
            cmd = rng.choice((
                f'{"mute" if mute_on else "unmute"} {art}',
                f'{name} {"mute" if mute_on else "unmute"}',
            ))
            targets = {'include_mute': True, 'mute': 'on' if mute_on else 'off'}
            exp = {eid: {'attributes': {'is_volume_muted': mute_on}}}
        elif sub == 'shuffle':
            shuf_on = rng.choice([True, False])
            cmd = f'turn {"on" if shuf_on else "off"} shuffle on {art}'
            targets = {'include_shuffle': True, 'shuffle': 'on' if shuf_on else 'off'}
            exp = {eid: {'attributes': {'shuffle': shuf_on}}}
        else:
            rep = rng.choice(['off', 'all', 'one'])
            phr = {'off': 'turn off repeat', 'all': 'repeat all', 'one': 'repeat this track'}[rep]
            cmd = f'{phr} on {art}'
            targets = {'include_repeat': True, 'repeat': rep}
            exp = {eid: {'attributes': {'repeat': rep}}}

        history = _attach_random_history(rng, home, exclude_entity_ids=(eid, vol_target_id))
        return OracleEpisode(
            family='direct_media',
            home=home,
            scenario=SimScenario(
                command=_maybe_augment_utterance(rng, cmd),
                initial_states=home.initial_states,
                expected_states=exp,
                expect_silent=True,
                max_get_states=0,
                history=history,
                forecasts=home.forecasts,
            ),
            oracle_steps=(OracleStep('set_state', eid, targets), OracleStep('stop')),
        )

    if kind == 'vacuum':
        vac_id, vac_friendly = home.vacuum_spec
        vname = pick_entity_name(rng, vac_id, vac_friendly)
        all_areas = list(cat.area_names.items())
        sub = rng.choices(['clean_room', 'clean_2_rooms', 'clean_all', 'dock', 'stop'], weights=[0.35, 0.22, 0.13, 0.15, 0.15], k=1)[0]
        if sub == 'clean_room':
            aid, aname = rng.choice(all_areas)
            rname = pick_area_name(rng, aid, aname)
            cmd = rng.choice((
                f'have {vname} vacuum the {rname}',
                f'{vname} clean the {rname}',
                f'{vname} {rname}',
                f'vacuum the {rname}',
                f'clean the {rname}',
            ))
            targets = {'command': 'clean', 'include_rooms': True, f'rooms_{aid}': True}
            exp = {vac_id: {'state': 'cleaning', 'attributes': {'cleaning_areas': [aid]}}}
        elif sub == 'clean_2_rooms':
            (a1, n1), (a2, n2) = rng.sample(all_areas, 2)
            r1 = pick_area_name(rng, a1, n1)
            r2 = pick_area_name(rng, a2, n2)
            # Preserve catalog area order because Multi.parse iterates catalog areas in order.
            ordered = [aid for aid in cat.area_names if aid in (a1, a2)]
            cmd = rng.choice((
                f'have {vname} clean the {r1} and the {r2}',
                f'{vname} vacuum {r1} and {r2}',
                f'clean the {r1} and {r2}',
            ))
            targets = {'command': 'clean', 'include_rooms': True, f'rooms_{a1}': True, f'rooms_{a2}': True}
            exp = {vac_id: {'state': 'cleaning', 'attributes': {'cleaning_areas': ordered}}}
        elif sub == 'clean_all':
            cmd = rng.choice((
                f'start {vname} to clean the whole house',
                f'vacuum the house',
                f'start {vname}',
            ))
            targets = {'command': 'clean', 'include_rooms': False}
            exp = {vac_id: {'state': 'cleaning'}}
        elif sub == 'dock':
            cmd = rng.choice((f'send {vname} back to the dock', f'dock {vname}', f'{vname} go home', 'send vacuum to dock'))
            targets = {'command': 'return_to_base', 'include_rooms': False}
            exp = {vac_id: {'state': 'returning'}}
        else:
            cmd = rng.choice((f'stop {vname}', f'{vname} stop', 'stop cleaning', 'stop vacuuming', f'pause {vname}'))
            targets = {'command': 'stop', 'include_rooms': False}
            exp = {vac_id: {'state': 'idle'}}

        history = _attach_random_history(rng, home, exclude_entity_ids=(vac_id,))
        return OracleEpisode(
            family='direct_vacuum',
            home=home,
            scenario=SimScenario(
                command=_maybe_augment_utterance(rng, cmd),
                initial_states=home.initial_states,
                expected_states=exp,
                expect_silent=True,
                max_get_states=0,
                history=history,
                forecasts=home.forecasts,
            ),
            oracle_steps=(OracleStep('set_state', vac_id, targets), OracleStep('stop')),
        )

    if kind == 'scene':
        sid, sfriendly = rng.choice(home.scene_specs)
        sname = pick_entity_name(rng, sid, sfriendly)
        cmd = rng.choice((f'activate {sname}', f'turn on the {sname} scene', f'{sname}', f'start {sname}'))
        history = _attach_random_history(rng, home, exclude_entity_ids=(sid,))
        return OracleEpisode(
            family='direct_scene',
            home=home,
            scenario=SimScenario(
                command=_maybe_augment_utterance(rng, cmd),
                initial_states=home.initial_states,
                expected_states={sid: {}},
                expect_silent=True,
                max_get_states=0,
                history=history,
                forecasts=home.forecasts,
            ),
            oracle_steps=(OracleStep('set_state', sid, {'include_activate': True}), OracleStep('stop')),
        )

    if kind == 'timer':
        # Cover full 0..59 / 0..23 numeric ranges (50% common round values, 50% full uniform) plus clock & modify.
        sub = rng.choices(['set_min', 'set_hr_min', 'set_sec', 'set_clock', 'cancel', 'modify'], weights=[0.28, 0.15, 0.13, 0.24, 0.10, 0.10], k=1)[0]
        if sub == 'set_min':
            mins = rng.choice([1, 2, 3, 5, 7, 10, 12, 15, 20, 25, 30, 45]) if rng.random() < 0.50 else rng.randint(1, 59)
            unit = 'minute' if mins == 1 else rng.choice(('minutes', 'mins', 'min'))
            cmd = rng.choice((f'set a timer for {format_number(rng, mins)} {unit}', f'timer {mins} {unit}', f'{mins} {unit} timer'))
            targets = {'action': 'set', 'when': 'duration', 'hours': '0', 'minutes': str(mins), 'seconds': '0', 'clock_hour': '0', 'clock_minute': '0'}
            spoken = (f'{mins} minute',)
        elif sub == 'set_hr_min':
            hrs = rng.choice([1, 2, 3]) if rng.random() < 0.55 else rng.randint(1, 23)
            mins = rng.choice([0, 15, 30, 45]) if rng.random() < 0.55 else rng.randint(0, 59)
            h_word = 'hour' if hrs == 1 else 'hours'
            m_word = 'minute' if mins == 1 else 'minutes'
            if mins == 0:
                cmd = rng.choice((f'set a timer for {hrs} {h_word}', f'timer {hrs} {h_word}', f'{hrs} {h_word} timer'))
                spoken = (f'{hrs} {h_word}',)
            else:
                cmd = f'set a timer for {hrs} {h_word} and {mins} {m_word}'
                spoken = (f'{hrs} {h_word} {mins} {m_word}',)
            targets = {'action': 'set', 'when': 'duration', 'hours': str(hrs), 'minutes': str(mins), 'seconds': '0', 'clock_hour': '0', 'clock_minute': '0'}
        elif sub == 'set_sec':
            secs = rng.choice([10, 15, 20, 30, 45]) if rng.random() < 0.50 else rng.randint(1, 59)
            s_word = 'second' if secs == 1 else 'seconds'
            cmd = rng.choice((f'set a timer for {secs} {s_word}', f'{secs} {s_word} timer', f'timer {secs} {s_word}'))
            targets = {'action': 'set', 'when': 'duration', 'hours': '0', 'minutes': '0', 'seconds': str(secs), 'clock_hour': '0', 'clock_minute': '0'}
            spoken = (f'{secs} {s_word}',)
        elif sub == 'set_clock':
            hr24 = rng.randint(0, 23)
            mn = rng.choice([0, 15, 30, 45]) if rng.random() < 0.55 else rng.randint(0, 59)
            h12 = hr24 % 12 or 12
            ampm = 'AM' if hr24 < 12 else 'PM'
            time_str = f'{h12}:{mn:02d} {ampm}' if mn else rng.choice((f'{h12} {ampm}', f'{h12}:00 {ampm}'))
            cmd = rng.choice((f'set a timer for {time_str}', f'timer for {time_str}', f'set an alarm for {time_str}'))
            targets = {'action': 'set', 'when': 'clock', 'hours': '0', 'minutes': '0', 'seconds': '0', 'clock_hour': str(hr24), 'clock_minute': str(mn)}
            spoken = (f'{h12}:{mn:02d} {ampm}'.lower(),)
        elif sub == 'cancel':
            if not home.pending_timer_minutes:
                home.pending_timer_minutes.append(rng.choice([5, 10, 15]))
            cmd = rng.choice(('cancel my timer', 'cancel the timer', 'stop timer', 'delete timer'))
            targets = {'action': 'cancel', 'when': 'duration', 'hours': '0', 'minutes': '0', 'seconds': '0', 'clock_hour': '0', 'clock_minute': '0'}
            spoken = ('cancelled',)
        else:
            if not home.pending_timer_minutes:
                home.pending_timer_minutes.append(rng.choice([5, 10, 15]))
            new_m = rng.choice([8, 12, 20, 25, 30]) if rng.random() < 0.50 else rng.randint(1, 59)
            m_word = 'minute' if new_m == 1 else 'minutes'
            cmd = rng.choice((f'change my timer to {new_m} {m_word}', f'move the timer to {new_m} {m_word}'))
            targets = {'action': 'modify', 'when': 'duration', 'hours': '0', 'minutes': str(new_m), 'seconds': '0', 'clock_hour': '0', 'clock_minute': '0'}
            spoken = ('timer changed',)

        history = _attach_random_history(rng, home, exclude_entity_ids=('harness.timer',))
        return OracleEpisode(
            family='direct_timer',
            home=home,
            scenario=SimScenario(
                command=_maybe_augment_utterance(rng, cmd),
                initial_states=home.initial_states,
                expected_states={},
                expected_spoken_substrings=spoken,
                max_get_states=0,
                history=history,
                forecasts=home.forecasts,
            ),
            oracle_steps=(OracleStep('set_state', 'harness.timer', targets), OracleStep('stop')),
        )

    # All 5 auto-light links + auto_lights.all
    al_pool = list(cat.auto_lights) + ([cat.auto_lights_all] if cat.auto_lights_all else [])
    al = rng.choice(al_pool)
    enable = rng.choice(['on', 'off'])
    name = pick_entity_name(rng, al.entity_id, al.friendly_name)
    if enable == 'on':
        verb = rng.choice(('resume', 'enable', 'turn on', 'unpause'))
        cmd = rng.choice((f'{verb} {maybe_article(rng, name)}', f'{name} on', f'{name} enabled'))
    else:
        verb = rng.choice(('pause', 'disable', 'turn off', 'stop'))
        cmd = rng.choice((f'{verb} {maybe_article(rng, name)}', f'{name} paused', f'{name} off', f'{name} disabled'))
    exp = {aid: {'state': enable} for aid in al.automations}
    history = _attach_random_history(rng, home, exclude_entity_ids=(al.entity_id, 'domain.automation'))
    return OracleEpisode(
        family='direct_auto_lights',
        home=home,
        scenario=SimScenario(
            command=_maybe_augment_utterance(rng, cmd),
            initial_states=home.initial_states,
            expected_states=exp,
            expected_spoken_substrings=('on' if enable == 'on' else 'paused',),
            max_get_states=0,
            history=history,
            forecasts=home.forecasts,
        ),
        oracle_steps=(OracleStep('set_state', al.entity_id, {'enabled': enable}), OracleStep('stop')),
    )


def _camera_write_phrase(
    rng: random.Random,
    spec: BaseEntitySpec,
    cat: HouseCatalog,
    target: str,
) -> tuple[str, dict[str, Any], dict[str, Any], tuple[str, ...]]:
    """Build a natural camera pause/resume command, oracle targets, expected state, and spoken check."""
    eid = spec.entity_id
    name = pick_entity_name(rng, eid, spec.friendly_name, area_id=spec.area_id, area_name=cat.area_names.get(spec.area_id or ''))
    art = maybe_article(rng, name)
    if target == 'off':
        cmd = rng.choice((
            f'pause {art}',
            f'turn off {art}',
            f'shut off {art}',
            f'put {art} in privacy mode',
            f'enable privacy mode on {art}',
            f'turn on privacy mode for {art}',
            'turn privacy mode on',
            'turn on privacy mode',
            'enable privacy mode',
            f'{name} off',
            f'{name} pause',
            f'stop recording on {art}',
        ))
        targets = {'include_power': True, 'power': 'off'}
        exp = {eid: {'state': 'off'}}
        spoken = ('paused.',)
    else:
        cmd = rng.choice((
            f'resume {art}',
            f'unpause {art}',
            f'turn on {art}',
            f'turn off privacy mode on {art}',
            f'disable privacy mode for {art}',
            f'take {art} out of privacy mode',
            'turn off privacy mode',
            'turn privacy mode off',
            'disable privacy mode',
            f'{name} on',
            f'{name} resume',
        ))
        targets = {'include_power': True, 'power': 'on'}
        exp = {eid: {'state': 'on'}}
        spoken = ('resumed.',)
    return cmd, targets, exp, spoken


def _ep_direct_camera(rng: random.Random, home: HouseCatalogHome) -> OracleEpisode:
    """Direct Living Room Camera pause/resume/privacy-mode commands."""
    cat = home.catalog
    spec = cat.cameras[0]
    eid = spec.entity_id
    target = rng.choice(['off', 'on'])
    cmd, targets, exp, spoken = _camera_write_phrase(rng, spec, cat, target)
    history = _attach_random_history(rng, home, exclude_entity_ids=(eid,))
    return OracleEpisode(
        family='direct_camera',
        home=home,
        scenario=SimScenario(
            command=_maybe_augment_utterance(rng, cmd),
            initial_states=home.initial_states,
            expected_states=exp,
            expected_spoken_substrings=spoken,
            expect_silent=False,
            max_get_states=0,
            history=history,
            forecasts=home.forecasts,
        ),
        oracle_steps=(OracleStep('set_state', eid, targets), OracleStep('stop')),
    )


def _ep_camera_status(rng: random.Random, home: HouseCatalogHome) -> OracleEpisode:
    """Direct deterministic camera status queries (`speak_state -> stop`)."""
    cat = home.catalog
    spec = cat.cameras[0]
    eid = spec.entity_id
    name = pick_entity_name(rng, eid, spec.friendly_name, area_id=spec.area_id, area_name=cat.area_names.get(spec.area_id or ''))
    art = maybe_article(rng, name)
    state = home.initial_states[eid]['state']
    cmd = rng.choice((
        f'is {art} on?',
        f'is {art} active?',
        f'is {art} paused?',
        f'is {art} in privacy mode?',
        f'check {art} status',
        f'what is the status of {art}?',
        f'is privacy mode on for {art}?',
    ))
    sub = ('active',) if state == 'on' else ('paused',)
    history = _attach_random_history(rng, home, exclude_entity_ids=(eid,))
    return OracleEpisode(
        family='camera_status',
        home=home,
        scenario=SimScenario(
            command=_maybe_augment_utterance(rng, cmd, is_question=True),
            initial_states=home.initial_states,
            expected_states={},
            expected_spoken_substrings=sub,
            expect_silent=False,
            prefer_deterministic_speak=True,
            max_get_states=0,
            history=history,
            forecasts=home.forecasts,
        ),
        oracle_steps=(OracleStep('speak_state', eid, {'speak_power': True}), OracleStep('stop')),
    )


def _ep_camera_disambiguation(rng: random.Random, home: HouseCatalogHome) -> OracleEpisode:
    """Negative room-qualified non-existent camera commands (`answer` with zero writes)."""
    cat = home.catalog
    cam_areas = {c.area_id for c in cat.cameras if c.area_id}
    non_cam_areas = [aid for aid in cat.area_names if aid not in cam_areas]
    aid = rng.choice(non_cam_areas)
    aname = pick_area_name(rng, aid, cat.area_names[aid])
    cam_noun = rng.choice(('camera', 'security camera', 'tapo camera'))

    if rng.random() < 0.65:
        cmd = rng.choice((
            f'pause the {aname} {cam_noun}',
            f'resume the {aname} {cam_noun}',
            f'unpause the {aname} {cam_noun}',
            f'turn off the {aname} {cam_noun}',
            f'turn on the {aname} {cam_noun}',
            f'shut off the {aname} {cam_noun}',
            f'enable privacy mode on the {aname} {cam_noun}',
            f'disable privacy mode on the {aname} {cam_noun}',
            f'put the {aname} {cam_noun} in privacy mode',
            f'pause the {cam_noun} in the {aname}',
            f'turn off the {cam_noun} in the {aname}',
            f'turn on the {cam_noun} in the {aname}',
        ))
        is_q = False
    else:
        cmd = rng.choice((
            f'is the {aname} {cam_noun} on?',
            f'is the {aname} {cam_noun} paused?',
            f'is the {aname} {cam_noun} active?',
            f'is the {aname} {cam_noun} in privacy mode?',
            f'check the {aname} {cam_noun} status',
            f'is the {cam_noun} in the {aname} on?',
            f'is privacy mode on for the {aname} {cam_noun}?',
        ))
        is_q = True

    history = _attach_random_history(rng, home, exclude_area_ids=(aid,))
    return OracleEpisode(
        family='camera_disambiguation',
        home=home,
        scenario=SimScenario(
            command=_maybe_augment_utterance(rng, cmd, is_question=is_q),
            initial_states=home.initial_states,
            expected_states={},
            expected_spoken_substrings=(),
            expect_silent=False,
            max_get_states=0,
            history=history,
            forecasts=home.forecasts,
        ),
        oracle_steps=(OracleStep('answer'),),
    )


def _ep_camera_compound(rng: random.Random, home: HouseCatalogHome) -> OracleEpisode:
    """Compound multi-entity commands pairing Living Room Camera with lights, TV, or humidifier."""
    cat = home.catalog
    cam = cat.cameras[0]
    cam_id = cam.entity_id
    cam_target = rng.choice(['off', 'on'])
    cam_cmd, cam_targets, cam_exp, cam_spoken = _camera_write_phrase(rng, cam, cat, cam_target)
    joiner = rng.choice(COMPOUND_JOINERS)
    exclude_ids: set[str] = {cam_id}
    exclude_areas: set[str] = set()

    variant = rng.choices(['light_camera', 'area_camera', 'tv_camera', 'hum_camera'], weights=[0.40, 0.25, 0.20, 0.15], k=1)[0]
    if variant == 'light_camera':
        l1 = rng.choice(cat.single_lights)
        p1 = rng.choice(['on', 'off'])
        n1 = _light_ref(rng, l1, cat)
        other_cmd = f'turn {p1} {maybe_article(rng, n1)}'
        other_step = OracleStep('set_state', l1.entity_id, {'include_power': True, 'power': p1})
        other_exp = {l1.entity_id: {'state': p1}}
        exclude_ids.add(l1.entity_id)
        if l1.area_id:
            exclude_areas.add(l1.area_id)
    elif variant == 'area_camera':
        aid = rng.choice(cat.non_empty_area_ids)
        aname = pick_area_name(rng, aid, cat.area_names[aid])
        p1 = rng.choice(['on', 'off'])
        other_cmd = f'turn {p1} the {aname} lights'
        other_step = OracleStep('set_state', aid, {'include_power': True, 'power': p1})
        other_exp = {sp.entity_id: {'state': p1} for sp in _area_member_light_specs(cat, aid)}
        exclude_ids.add(aid)
        exclude_areas.add(aid)
    elif variant == 'tv_camera':
        tv = cat.entity_spec('media_player.tv') or cat.media_players[0]
        tv_n = pick_entity_name(rng, tv.entity_id, tv.friendly_name)
        tv_act = rng.choice(('pause', 'off'))
        if tv_act == 'pause':
            other_cmd = f'pause {maybe_article(rng, tv_n)}'
            other_step = OracleStep('set_state', tv.entity_id, {'include_playback': True, 'playback': 'media_pause'})
            other_exp = {tv.entity_id: {'state': 'paused'}}
        else:
            other_cmd = f'turn off {maybe_article(rng, tv_n)}'
            other_step = OracleStep('set_state', tv.entity_id, {'include_power': True, 'power': 'off'})
            other_exp = {tv.entity_id: {'state': 'off'}}
        exclude_ids.add(tv.entity_id)
    else:
        hum = cat.humidifiers[0]
        hn = pick_entity_name(rng, hum.entity_id, hum.friendly_name)
        h_mode = rng.choice(['sleep', 'auto'])
        other_cmd = f'put {maybe_article(rng, hn)} in {h_mode} mode'
        other_step = OracleStep('set_state', hum.entity_id, {'include_mode': True, 'mode': h_mode})
        other_exp = {hum.entity_id: {'attributes': {'mode': h_mode}}}
        exclude_ids.add(hum.entity_id)

    cam_step = OracleStep('set_state', cam_id, cam_targets)
    if rng.random() < 0.50:
        cmd = f'{other_cmd}{joiner}{cam_cmd}'
        steps = (other_step, cam_step, OracleStep('stop'))
    else:
        cmd = f'{cam_cmd}{joiner}{other_cmd}'
        steps = (cam_step, other_step, OracleStep('stop'))

    exp = {**other_exp, **cam_exp}
    history = _attach_random_history(rng, home, exclude_entity_ids=exclude_ids, exclude_area_ids=exclude_areas)
    return OracleEpisode(
        family='camera_compound',
        home=home,
        scenario=SimScenario(
            command=_maybe_augment_utterance(rng, cmd),
            initial_states=home.initial_states,
            expected_states=exp,
            expected_spoken_substrings=cam_spoken,
            expect_silent=False,
            max_get_states=0,
            history=history,
            forecasts=home.forecasts,
        ),
        oracle_steps=steps,
    )


def _ep_relative_get_then_set(rng: random.Random, home: HouseCatalogHome) -> OracleEpisode:
    """Relative adjustment requiring `get_state` first -> `set_state` -> `stop`."""
    cat = home.catalog
    mode = rng.choices(['light', 'humidifier', 'media_vol', 'media_seek', 'camera_toggle'], weights=[0.52, 0.15, 0.13, 0.13, 0.07], k=1)[0]

    if mode == 'camera_toggle':
        spec = cat.cameras[0]
        eid = spec.entity_id
        cur = home.initial_states[eid]['state']
        nxt = 'off' if cur == 'on' else 'on'
        name = pick_entity_name(rng, eid, spec.friendly_name, area_id=spec.area_id, area_name=cat.area_names.get(spec.area_id or ''))
        art = maybe_article(rng, name)
        cmd = rng.choice((f'toggle {art}', f'flip {art}', f'switch {art}'))
        history = _attach_random_history(rng, home, exclude_entity_ids=(eid,))
        return OracleEpisode(
            family='relative_get_set',
            home=home,
            scenario=SimScenario(
                command=_maybe_augment_utterance(rng, cmd),
                initial_states=home.initial_states,
                expected_states={eid: {'state': nxt}},
                expected_spoken_substrings=('paused.' if nxt == 'off' else 'resumed.',),
                expect_silent=False,
                max_get_states=1,
                history=history,
                forecasts=home.forecasts,
            ),
            oracle_steps=(
                OracleStep('get_state', eid),
                OracleStep('set_state', eid, {'include_power': True, 'power': nxt}),
                OracleStep('stop'),
            ),
        )

    if mode == 'humidifier':
        spec = rng.choice(cat.humidifiers)
        eid = spec.entity_id
        st = home.initial_states[eid]
        cur_h = rng.choice([40, 45, 50, 55, 60, 65])
        st['attributes']['humidity'] = cur_h
        delta = rng.choice([5, -5])
        new_h = cur_h + delta
        word = rng.choice(('up', 'higher') if delta > 0 else ('down', 'lower'))
        name = pick_entity_name(rng, eid, spec.friendly_name)
        cmd = rng.choice((
            f'turn {maybe_article(rng, name)} {word}',
            f'make {maybe_article(rng, name)} {word} by 5 percent',
            f'{name} {word}',
        ))
        exp_attrs: dict[str, Any] = {'humidity': new_h}
        if st['attributes'].get('mode') == 'normal':
            exp_attrs['mode'] = 'auto'
        exp: dict[str, Any] = {eid: {'state': 'on', 'attributes': exp_attrs}} if st['state'] == 'off' else {eid: {'attributes': exp_attrs}}
        history = _attach_random_history(rng, home, exclude_entity_ids=(eid,))
        return OracleEpisode(
            family='relative_get_set',
            home=home,
            scenario=SimScenario(
                command=_maybe_augment_utterance(rng, cmd),
                initial_states=home.initial_states,
                expected_states=exp,
                expect_silent=True,
                max_get_states=1,
                history=history,
                forecasts=home.forecasts,
            ),
            oracle_steps=(
                OracleStep('get_state', eid),
                OracleStep('set_state', eid, {'include_humidity': True, 'humidity': str(new_h)}),
                OracleStep('stop'),
            ),
        )

    if mode == 'media_vol':
        spec = rng.choice(cat.media_players)
        eid = spec.entity_id
        vol_target_id = spec.volume_entity_id or eid
        cur_v = rng.choice([20, 30, 40, 50, 60])
        home.initial_states[eid]['attributes']['volume_level'] = cur_v / 100
        if vol_target_id in home.initial_states:
            home.initial_states[vol_target_id]['attributes']['volume_level'] = cur_v / 100
        delta = rng.choice([10, -10, 15, -15])
        new_v = max(5, min(95, cur_v + delta))
        name = pick_entity_name(rng, eid, spec.friendly_name)
        if delta > 0:
            cmd = f'turn {maybe_article(rng, name)} up by {delta} percent'
        else:
            cmd = f'lower {maybe_article(rng, name)} volume by {abs(delta)} percent'
        history = _attach_random_history(rng, home, exclude_entity_ids=(eid, vol_target_id))
        return OracleEpisode(
            family='relative_get_set',
            home=home,
            scenario=SimScenario(
                command=_maybe_augment_utterance(rng, cmd),
                initial_states=home.initial_states,
                expected_states={vol_target_id: {'attributes': {'volume_level': new_v / 100}}},
                expect_silent=True,
                max_get_states=1,
                history=history,
                forecasts=home.forecasts,
            ),
            oracle_steps=(
                OracleStep('get_state', eid),
                OracleStep('set_state', eid, {'include_volume': True, 'volume': str(new_v)}),
                OracleStep('stop'),
            ),
        )

    if mode == 'media_seek':
        spec = cat.entity_spec('media_player.tv') or cat.media_players[0]
        eid = spec.entity_id
        home.initial_states[eid]['state'] = 'playing'
        home.initial_states[eid]['attributes']['media_position'] = 900
        home.initial_states[eid]['attributes']['media_duration'] = 3600
        offset = rng.choice(['-600', '-300', '-60', '-30', '-10', '10', '30', '60', '300', '600'])
        phr = {
            '-600': 'rewind 10 minutes',
            '-300': 'go back 5 minutes',
            '-60': 'rewind 1 minute',
            '-30': 'go back 30 seconds',
            '-10': 'rewind 10 seconds',
            '10': 'skip forward 10 seconds',
            '30': 'skip forward 30 seconds',
            '60': 'fast forward 1 minute',
            '300': 'skip ahead 5 minutes',
            '600': 'fast forward 10 minutes',
        }[offset]
        name = pick_entity_name(rng, eid, spec.friendly_name)
        cmd = f'{phr} on {maybe_article(rng, name)}'
        history = _attach_random_history(rng, home, exclude_entity_ids=(eid,))
        return OracleEpisode(
            family='relative_get_set',
            home=home,
            scenario=SimScenario(
                command=_maybe_augment_utterance(rng, cmd),
                initial_states=home.initial_states,
                expected_states={eid: {'attributes': {'media_position': float(900 + int(offset))}}},
                expect_silent=True,
                max_get_states=1,
                history=history,
                forecasts=home.forecasts,
            ),
            oracle_steps=(
                OracleStep('get_state', eid),
                OracleStep('set_state', eid, {'include_seek': True, 'seek': offset}),
                OracleStep('stop'),
            ),
        )

    # Light relative adjustment (single lights + primary groups).
    light_pool = list(cat.single_lights) + [g for g in cat.group_lights if g.entity_id in _PRIMARY_GROUP_IDS]
    spec = rng.choice(light_pool)
    eid = spec.entity_id
    name = _light_ref(rng, spec, cat)
    art = maybe_article(rng, name)
    st = home.initial_states[eid]

    subs = ['brighter', 'dimmer', 'toggle']
    if _supports_temp(spec):
        subs.extend(['warmer', 'cooler'])
    sub = rng.choice(subs)

    if sub == 'toggle':
        cur_on = st['state'] == 'on'
        new_pwr = 'off' if cur_on else 'on'
        cmd = rng.choice((f'{rng.choice(TOGGLE_VERBS)} {art}', f'{name} toggle'))
        targets = {'include_power': True, 'power': new_pwr}
        exp = {eid: {'state': new_pwr}}
    elif sub in ('brighter', 'dimmer'):
        st['state'] = 'on'
        cur_lvl = rng.choice(_BRIGHTNESS_LEVELS[1:-1])
        st['attributes']['brightness'] = round(cur_lvl[1] * 255 / 100)
        direction = 'up' if sub == 'brighter' else 'down'
        nxt = _step_ordered_level(_BRIGHTNESS_LEVELS, cur_lvl[1], direction, tolerance=3)
        cmd = rng.choice((
            f'make {art} a little {sub}',
            f'turn {art} {"up" if sub == "brighter" else "down"} a bit',
            f'{name} {sub}',
        ))
        targets = {'include_brightness': True, 'brightness': nxt}
        exp = {eid: {'state': 'on', 'attributes': {'brightness': round(_BRIGHTNESS_NAME_TO_PCT[nxt] * 255 / 100)}}}
    else:
        st['state'] = 'on'
        low_k = int(spec.static_attrs.get('min_color_temp_kelvin', 2000))
        high_k = int(spec.static_attrs.get('max_color_temp_kelvin', 6500))
        avail = [(nm, k) for nm, k in _TEMP_LEVELS if low_k <= k <= high_k]
        # Pick an interior level so warmer/cooler produces a strict change.
        cur_lvl = rng.choice(avail[1:-1]) if len(avail) >= 3 else avail[0]
        st['attributes']['color_temp_kelvin'] = cur_lvl[1]
        st['attributes']['color_mode'] = 'color_temp'
        st['attributes'].pop('rgb_color', None)
        direction = 'down' if sub == 'warmer' else 'up'
        nxt = _step_ordered_level(avail, cur_lvl[1], direction, tolerance=150)
        cmd = rng.choice((f'make {art} {sub}', f'make {art} a bit {sub}', f'{name} {sub}'))
        targets = {'include_temperature': True, 'temperature': nxt}
        exp = {eid: {'state': 'on', 'attributes': {'color_temp_kelvin': _clamp_kelvin(spec, _TEMP_NAME_TO_K[nxt])}}}

    exclude_areas = (spec.area_id,) if spec.area_id else ()
    history = _attach_random_history(rng, home, exclude_entity_ids=(eid, *spec.members), exclude_area_ids=exclude_areas)
    return OracleEpisode(
        family='relative_get_set',
        home=home,
        scenario=SimScenario(
            command=_maybe_augment_utterance(rng, cmd),
            initial_states=home.initial_states,
            expected_states=exp,
            expect_silent=True,
            max_get_states=1,
            history=history,
            forecasts=home.forecasts,
        ),
        oracle_steps=(
            OracleStep('get_state', eid),
            OracleStep('set_state', eid, targets),
            OracleStep('stop'),
        ),
    )


def _ep_speak_state_deterministic(rng: random.Random, home: HouseCatalogHome) -> OracleEpisode:
    """Direct deterministic status query answered via `speak_state -> stop` (zero `get_state`, zero LLM)."""
    cat = home.catalog
    kind = rng.choices(
        [
            'light_power', 'light_brightness', 'light_temp', 'light_color',
            'area_lights', 'all_lights',
            'hum_room', 'hum_target', 'hum_mode', 'hum_power',
            'media_vol', 'media_status', 'media_mute', 'media_app', 'media_artist', 'media_power',
            'vac_bat', 'vac_status', 'vac_fan',
            'weather_now', 'weather_hourly', 'weather_daily',
            'timer', 'time', 'auto_lights', 'domain_summary',
        ],
        weights=[
            0.08, 0.05, 0.04, 0.03,
            0.07, 0.04,
            0.07, 0.05, 0.03, 0.03,
            0.05, 0.04, 0.03, 0.02, 0.02, 0.02,
            0.05, 0.04, 0.02,
            0.07, 0.03, 0.03,
            0.04, 0.02, 0.03, 0.03,
        ],
        k=1,
    )[0]

    exclude_ids: set[str] = set()
    exclude_areas: set[str] = set()

    if kind == 'light_power':
        spec = rng.choice(cat.single_lights)
        eid = spec.entity_id
        name = _light_ref(rng, spec, cat)
        cmd = rng.choice((f'is {maybe_article(rng, name)} on?', f'{rng.choice(CHECK_PREFIXES)} {maybe_article(rng, name)} is on', f'{name} on?'))
        targets = {'speak_power': True}
        sub = (home.initial_states[eid]['state'],)
        exclude_ids.add(eid)
    elif kind == 'light_brightness':
        spec = rng.choice(cat.single_lights)
        eid = spec.entity_id
        home.initial_states[eid]['state'] = 'on'
        pct = rng.choice([25, 50, 75, 100])
        home.initial_states[eid]['attributes']['brightness'] = round(pct * 255 / 100)
        name = _light_ref(rng, spec, cat)
        cmd = rng.choice((f'how bright is {maybe_article(rng, name)}?', f'whats {name} brightness?'))
        targets = {'speak_brightness': True}
        sub = (f'{pct}%',)
        exclude_ids.add(eid)
    elif kind == 'light_temp':
        spec = rng.choice(cat.lights_supporting_temp)
        eid = spec.entity_id
        home.initial_states[eid]['state'] = 'on'
        home.initial_states[eid]['attributes']['brightness'] = 191
        home.initial_states[eid]['attributes']['color_temp_kelvin'] = 2700
        home.initial_states[eid]['attributes']['color_mode'] = 'color_temp'
        home.initial_states[eid]['attributes'].pop('rgb_color', None)
        name = _light_ref(rng, spec, cat)
        cmd = rng.choice((f'what color temperature is {maybe_article(rng, name)}?', f'how warm is {maybe_article(rng, name)}?'))
        targets = {'speak_temperature': True}
        sub = ('2700k',)
        exclude_ids.add(eid)
    elif kind == 'light_color':
        pool = [s for s in cat.single_lights if _supports_color(s)]
        spec = rng.choice(pool)
        eid = spec.entity_id
        col = rng.choice(COLORS)
        home.initial_states[eid]['state'] = 'on'
        home.initial_states[eid]['attributes']['brightness'] = 191
        home.initial_states[eid]['attributes']['rgb_color'] = list(_COLOR_RGB[col])
        home.initial_states[eid]['attributes']['color_mode'] = 'rgb'
        home.initial_states[eid]['attributes'].pop('color_temp_kelvin', None)
        name = _light_ref(rng, spec, cat)
        cmd = rng.choice((f'what color is {maybe_article(rng, name)}?', f'check the color of {maybe_article(rng, name)}'))
        targets = {'speak_rgb_color': True}
        sub = ('rgb',)
        exclude_ids.add(eid)
    elif kind == 'area_lights':
        aid = rng.choice(cat.non_empty_area_ids)
        eid = aid
        aname = pick_area_name(rng, aid, cat.area_names[aid])
        cmd = rng.choice((f'which lights are on in the {aname}?', f'are any {aname} lights on?', f'{aname} lights status?'))
        targets = {'speak_summary': True}
        sub = ('light',)
        exclude_ids.add(aid)
        exclude_areas.add(aid)
    elif kind == 'all_lights':
        eid = AllLightsEntity.id
        cmd = rng.choice(('which lights are on in the house?', 'are any lights on?', 'lights status?'))
        targets = {'speak_summary': True}
        sub = ('light',)
        exclude_ids.add(AllLightsEntity.id)
    elif kind == 'hum_room':
        spec = cat.humidifiers[0]
        eid = spec.entity_id
        rh = home.initial_states[eid]['attributes']['current_humidity']
        cmd = rng.choice((
            "what's the humidity in the living room?",
            'what is the living room humidity?',
            'humidity?',
            'check the room humidity',
        ))
        targets = {'speak_room_humidity': True}
        sub = (f'{rh} percent',)
        exclude_ids.add(eid)
    elif kind == 'hum_target':
        spec = cat.humidifiers[0]
        eid = spec.entity_id
        th = home.initial_states[eid]['attributes']['humidity']
        name = pick_entity_name(rng, eid, spec.friendly_name)
        cmd = rng.choice((f'what is {maybe_article(rng, name)} set to?', f'{name} target humidity?'))
        targets = {'speak_humidity': True}
        sub = (f'{th} percent',)
        exclude_ids.add(eid)
    elif kind == 'hum_mode':
        spec = cat.humidifiers[0]
        eid = spec.entity_id
        mode = home.initial_states[eid]['attributes']['mode']
        name = pick_entity_name(rng, eid, spec.friendly_name)
        cmd = rng.choice((f'what mode is {maybe_article(rng, name)} in?', f'{name} mode?'))
        targets = {'speak_mode': True}
        sub = (mode,)
        exclude_ids.add(eid)
    elif kind == 'hum_power':
        spec = cat.humidifiers[0]
        eid = spec.entity_id
        name = pick_entity_name(rng, eid, spec.friendly_name)
        cmd = rng.choice((f'is {maybe_article(rng, name)} on?', f'is {maybe_article(rng, name)} running?'))
        targets = {'speak_power': True}
        sub = (home.initial_states[eid]['state'],)
        exclude_ids.add(eid)
    elif kind == 'media_vol':
        spec = rng.choice(cat.media_players)
        eid = spec.entity_id
        vol = round(home.initial_states[eid]['attributes']['volume_level'] * 100)
        name = pick_entity_name(rng, eid, spec.friendly_name)
        cmd = rng.choice((f"what's {maybe_article(rng, name)} volume?", f'{name} volume?'))
        targets = {'speak_volume': True}
        sub = (f'{vol} percent',)
        exclude_ids.add(eid)
    elif kind == 'media_status':
        spec = rng.choice(cat.media_players)
        eid = spec.entity_id
        home.initial_states[eid]['state'] = 'playing'
        home.initial_states[eid]['attributes']['media_title'] = 'Dune'
        home.initial_states[eid]['attributes']['media_artist'] = 'Hans Zimmer'
        name = pick_entity_name(rng, eid, spec.friendly_name)
        cmd = rng.choice((f"what's playing on {maybe_article(rng, name)}?", f'whats on {maybe_article(rng, name)}?'))
        targets = {'speak_title': True}
        sub = ('dune',)
        exclude_ids.add(eid)
    elif kind == 'media_mute':
        spec = rng.choice(cat.media_players)
        eid = spec.entity_id
        muted = home.initial_states[eid]['attributes']['is_volume_muted']
        name = pick_entity_name(rng, eid, spec.friendly_name)
        cmd = f'is {maybe_article(rng, name)} muted?'
        targets = {'speak_mute': True}
        sub = ('muted' if muted else 'unmuted',)
        exclude_ids.add(eid)
    elif kind == 'media_app':
        spec = cat.entity_spec('media_player.tv') or cat.media_players[0]
        eid = spec.entity_id
        home.initial_states[eid]['state'] = 'playing'
        home.initial_states[eid]['attributes']['app_name'] = 'Netflix'
        name = pick_entity_name(rng, eid, spec.friendly_name)
        cmd = rng.choice((f'what app is open on {maybe_article(rng, name)}?', f'which app is {maybe_article(rng, name)} using?'))
        targets = {'speak_app': True}
        sub = ('netflix',)
        exclude_ids.add(eid)
    elif kind == 'media_artist':
        spec = rng.choice(cat.media_players)
        eid = spec.entity_id
        home.initial_states[eid]['state'] = 'playing'
        home.initial_states[eid]['attributes']['media_artist'] = 'Hans Zimmer'
        name = pick_entity_name(rng, eid, spec.friendly_name)
        cmd = rng.choice((f'who is playing on {maybe_article(rng, name)}?', f'what artist is on {maybe_article(rng, name)}?'))
        targets = {'speak_artist': True}
        sub = ('hans zimmer',)
        exclude_ids.add(eid)
    elif kind == 'media_power':
        spec = rng.choice(cat.media_players)
        eid = spec.entity_id
        name = pick_entity_name(rng, eid, spec.friendly_name)
        cmd = rng.choice((f'is {maybe_article(rng, name)} on?', f'is {maybe_article(rng, name)} turned off?'))
        targets = {'speak_power': True}
        sub = (spec.friendly_name.lower(),)
        exclude_ids.add(eid)
    elif kind == 'vac_fan':
        eid, vfriendly = home.vacuum_spec
        fs = home.initial_states[eid]['attributes'].get('fan_speed') or 'normal'
        vname = pick_entity_name(rng, eid, vfriendly)
        cmd = rng.choice((f"what's {vname}'s fan speed?", f'what suction mode is {vname} on?'))
        targets = {'speak_fan_speed': True}
        sub = (str(fs).lower(),)
        exclude_ids.add(eid)
    elif kind == 'vac_bat':
        eid, vfriendly = home.vacuum_spec
        bat = home.initial_states[eid]['attributes']['battery_level']
        vname = pick_entity_name(rng, eid, vfriendly)
        cmd = rng.choice((f"what's {vname}'s battery level?", f'{vname} battery?'))
        targets = {'speak_battery': True}
        sub = (f'{bat} percent',)
        exclude_ids.add(eid)
    elif kind == 'vac_status':
        eid, vfriendly = home.vacuum_spec
        st = home.initial_states[eid]['state']
        vname = pick_entity_name(rng, eid, vfriendly)
        cmd = rng.choice((f'what is {vname} doing?', f'is {vname} docked?', f'{vname} status?'))
        targets = {'speak_status': True}
        sub = (st,)
        exclude_ids.add(eid)
    elif kind == 'weather_now':
        wbase, is_sec = _weather_base(cat, rng)
        eid = f'{wbase}_current'
        w_attrs = home.initial_states[wbase]['attributes']
        temp = int(round(w_attrs['temperature']))
        if is_sec:
            cmd = rng.choice(('check weather forecast current temperature', 'what does weather forecast say outside?'))
            targets = {'speak_temperature': True, 'speak_feels_like': True, 'speak_rain': True, 'speak_cloudiness': True}
            sub = (str(temp),)
        else:
            wsub = rng.choice(['full_weather', 'temp', 'feels_like', 'cloudiness', 'rain', 'wind', 'humidity'])
            if wsub == 'full_weather':
                cmd = rng.choice(("what's the weather right now?", 'weather?', 'how is the weather outside?'))
                targets = {'speak_temperature': True, 'speak_feels_like': True, 'speak_rain': True, 'speak_cloudiness': True}
                sub = (str(temp),)
            elif wsub == 'temp':
                cmd = rng.choice(("what's the temperature outside?", 'how cold is it outside?', 'outside temp?'))
                targets = {'speak_temperature': True}
                sub = (str(temp),)
            elif wsub == 'feels_like':
                cmd = rng.choice(("what's the feels like temperature?", 'what does it feel like outside?'))
                targets = {'speak_feels_like': True}
                sub = ('feels like',)
            elif wsub == 'cloudiness':
                cmd = rng.choice(('how cloudy is it outside?', "what's the cloud cover right now?"))
                targets = {'speak_cloudiness': True}
                sub = ('cloud',)
            elif wsub == 'rain':
                cmd = rng.choice(('is it raining right now?', 'is there rain outside right now?'))
                targets = {'speak_rain': True}
                sub = ('rain',)
            elif wsub == 'wind':
                wind = w_attrs['wind_speed']
                cmd = rng.choice(('how windy is it outside?', "what's the wind speed?"))
                targets = {'speak_wind_speed': True}
                sub = (str(wind),)
            else:
                hum = w_attrs['humidity']
                cmd = rng.choice(("what's the outside humidity?", 'how humid is it outside?'))
                targets = {'speak_humidity': True}
                sub = (f'{hum} percent',)
        exclude_ids.add(eid)
    elif kind == 'weather_hourly':
        wbase, is_sec = _weather_base(cat, rng)
        eid = f'{wbase}_hourly'
        cmd = 'read the weather forecast hourly forecast' if is_sec else rng.choice(("what's the hourly forecast?", 'hourly weather?'))
        targets = {'speak_hourly': True}
        sub = ('hours',)
        exclude_ids.add(eid)
    elif kind == 'weather_daily':
        wbase, is_sec = _weather_base(cat, rng)
        eid = f'{wbase}_daily'
        cmd = 'read the weather forecast daily forecast' if is_sec else rng.choice(("what's the daily forecast?", 'forecast for today and tomorrow?'))
        targets = {'speak_daily': True}
        sub = ('today',)
        exclude_ids.add(eid)
    elif kind == 'timer':
        eid = 'harness.timer'
        cmd = rng.choice(('how much time is left on my timer?', 'do I have any timers running?', 'timers?'))
        targets = {'speak_timers': True}
        sub = ('timer',)
        exclude_ids.add(eid)
    elif kind == 'time':
        eid = 'harness.timer'
        cmd = rng.choice(('what time is it?', 'current time?', 'tell me the time'))
        targets = {'speak_time': True}
        sub = (':',)
        exclude_ids.add(eid)
    elif kind == 'auto_lights':
        al_pool = list(cat.auto_lights) + ([cat.auto_lights_all] if cat.auto_lights_all else [])
        al = rng.choice(al_pool)
        eid = al.entity_id
        name = pick_entity_name(rng, eid, al.friendly_name)
        cmd = rng.choice((f'are {name} enabled?', f'check {name} status'))
        targets = {'speak_enabled': True}
        sub = (al.friendly_name.lower(),)
        exclude_ids.add(eid)
    else:
        dom_id, phrases, expected_word = rng.choice((
            ('domain.humidifier', ('status of all humidifiers', 'check all humidifiers'), 'humidifier'),
            ('domain.media_player', ('status of all media players', 'what are all the speakers and TV doing?'), 'tv'),
            ('domain.vacuum', ('status of all vacuums', 'check all vacuums'), 'roomba'),
            ('domain.automation', ('status of all automatic light links', 'which motion light automations are on?'), 'automatic lights'),
        ))
        eid = dom_id
        cmd = rng.choice(phrases)
        targets = {'speak_summary': True}
        sub = (expected_word,)
        exclude_ids.add(eid)

    history = _attach_random_history(rng, home, exclude_entity_ids=exclude_ids, exclude_area_ids=exclude_areas)
    return OracleEpisode(
        family='speak_state',
        home=home,
        scenario=SimScenario(
            command=_maybe_augment_utterance(rng, cmd, is_question=True),
            initial_states=home.initial_states,
            expected_states={},
            expected_spoken_substrings=sub,
            prefer_deterministic_speak=True,
            max_get_states=0,
            history=history,
            forecasts=home.forecasts,
        ),
        oracle_steps=(OracleStep('speak_state', eid, targets), OracleStep('stop')),
    )


def _ep_conditional(rng: random.Random, home: HouseCatalogHome, *, truth: bool) -> OracleEpisode:
    """Conditional command across lights, humidifier, TV, vacuum, auto-lights, and camera."""
    cat = home.catalog
    variant = rng.choices(
        ['light_light', 'hum_self', 'tv_light', 'vac_self', 'auto_self', 'camera_self'],
        weights=[0.41, 0.14, 0.14, 0.13, 0.09, 0.09],
        k=1,
    )[0]
    exclude_ids: set[str] = set()
    exclude_areas: set[str] = set()
    expect_silent = True
    spoken: tuple[str, ...] = ()

    if variant == 'camera_self':
        cam = cat.cameras[0]
        eid_a = cam.entity_id
        name_a = pick_entity_name(rng, eid_a, cam.friendly_name, area_id=cam.area_id, area_name=cat.area_names.get(cam.area_id or ''))
        art_a = maybe_article(rng, name_a)
        if rng.random() < 0.50:
            home.initial_states[eid_a]['state'] = 'on' if truth else 'off'
            cmd = f'if {art_a} is on, pause it'
            action_step = OracleStep('set_state', eid_a, {'include_power': True, 'power': 'off'})
            exp = {eid_a: {'state': 'off'}} if truth else {}
            spoken = ('paused.',) if truth else ()
        else:
            home.initial_states[eid_a]['state'] = 'off' if truth else 'on'
            cmd = f'if {art_a} is paused, resume it'
            action_step = OracleStep('set_state', eid_a, {'include_power': True, 'power': 'on'})
            exp = {eid_a: {'state': 'on'}} if truth else {}
            spoken = ('resumed.',) if truth else ()
        expect_silent = not truth
        exclude_ids.add(eid_a)
    elif variant == 'light_light':
        l_a, l_b = rng.sample(list(cat.single_lights), 2)
        eid_a, eid_b = l_a.entity_id, l_b.entity_id
        name_a, name_b = _light_ref(rng, l_a, cat), _light_ref(rng, l_b, cat)
        home.initial_states[eid_a]['state'] = 'on' if truth else 'off'
        act_pwr = rng.choice(['on', 'off'])
        home.initial_states[eid_b]['state'] = 'off' if act_pwr == 'on' else 'on'
        cmd = f'if {maybe_article(rng, name_a)} is on, turn {act_pwr} {maybe_article(rng, name_b)}'
        action_step = OracleStep('set_state', eid_b, {'include_power': True, 'power': act_pwr})
        exp = {eid_b: {'state': act_pwr}} if truth else {}
        exclude_ids.update((eid_a, eid_b))
        for aid in (l_a.area_id, l_b.area_id):
            if aid:
                exclude_areas.add(aid)
    elif variant == 'hum_self':
        spec = cat.humidifiers[0]
        eid_a = spec.entity_id
        name_a = pick_entity_name(rng, eid_a, spec.friendly_name)
        home.initial_states[eid_a]['state'] = 'on' if truth else 'off'
        home.initial_states[eid_a]['attributes']['mode'] = 'auto'
        cmd = f'if {maybe_article(rng, name_a)} is on, put it in sleep mode'
        action_step = OracleStep('set_state', eid_a, {'include_mode': True, 'mode': 'sleep'})
        exp = {eid_a: {'attributes': {'mode': 'sleep'}}} if truth else {}
        exclude_ids.add(eid_a)
    elif variant == 'tv_light':
        tv = cat.entity_spec('media_player.tv') or cat.media_players[0]
        lamp = cat.entity_spec('light.living_room_lamp') or cat.single_lights[0]
        eid_a, eid_b = tv.entity_id, lamp.entity_id
        home.initial_states[eid_a]['state'] = 'playing' if truth else 'off'
        home.initial_states[eid_b]['state'] = 'on'
        home.initial_states[eid_b]['attributes']['brightness'] = 191
        tv_name = pick_entity_name(rng, eid_a, tv.friendly_name)
        lamp_name = _light_ref(rng, lamp, cat)
        cmd = f'if {maybe_article(rng, tv_name)} is playing, dim {maybe_article(rng, lamp_name)}'
        action_step = OracleStep('set_state', eid_b, {'include_brightness': True, 'brightness': 'dim'})
        exp = {eid_b: {'state': 'on', 'attributes': {'brightness': round(25 * 255 / 100)}}} if truth else {}
        exclude_ids.update((eid_a, eid_b))
    elif variant == 'vac_self':
        eid_a, vfriendly = home.vacuum_spec
        vname = pick_entity_name(rng, eid_a, vfriendly)
        home.initial_states[eid_a]['attributes']['battery_level'] = rng.randint(65, 98) if truth else rng.randint(15, 35)
        home.initial_states[eid_a]['state'] = 'docked'
        aid = rng.choice(cat.non_empty_area_ids)
        rname = pick_area_name(rng, aid, cat.area_names[aid])
        cmd = f'if {vname} battery is above 50 percent, vacuum the {rname}'
        action_step = OracleStep('set_state', eid_a, {'command': 'clean', 'include_rooms': True, f'rooms_{aid}': True})
        exp = {eid_a: {'state': 'cleaning', 'attributes': {'cleaning_areas': [aid]}}} if truth else {}
        exclude_ids.add(eid_a)
    else:
        al = rng.choice(cat.auto_lights)
        eid_a = al.entity_id
        for aut in al.automations:
            home.initial_states[aut]['state'] = 'off' if truth else 'on'
        name_a = pick_entity_name(rng, eid_a, al.friendly_name)
        cmd = f'if {name_a} are paused, resume them'
        action_step = OracleStep('set_state', eid_a, {'enabled': 'on'})
        exp = {aut: {'state': 'on'} for aut in al.automations} if truth else {}
        expect_silent = not truth
        spoken = ('on',) if truth else ()
        exclude_ids.add(eid_a)

    steps = (OracleStep('get_state', eid_a), action_step, OracleStep('stop')) if truth else (OracleStep('get_state', eid_a), OracleStep('stop'))
    history = _attach_random_history(rng, home, exclude_entity_ids=exclude_ids, exclude_area_ids=exclude_areas)
    return OracleEpisode(
        family='conditional_true' if truth else 'conditional_false',
        home=home,
        scenario=SimScenario(
            command=_maybe_augment_utterance(rng, cmd),
            initial_states=home.initial_states,
            expected_states=exp,
            expected_spoken_substrings=spoken,
            expect_silent=expect_silent,
            max_get_states=1,
            history=history,
            forecasts=home.forecasts,
        ),
        oracle_steps=steps,
    )


def _ep_cross_entity_match(rng: random.Random, home: HouseCatalogHome) -> OracleEpisode:
    """Copy brightness, color temperature, RGB color, or power from light A to light B (`get_state(A) -> set_state(B) -> stop`)."""
    cat = home.catalog
    attr = rng.choices(['brightness', 'temp', 'color', 'power'], weights=[0.40, 0.30, 0.20, 0.10], k=1)[0]

    if attr == 'temp':
        pool = [s for s in cat.single_lights if _supports_temp(s)]
        l_src, l_dst = rng.sample(pool, 2)
    elif attr == 'color':
        pool = [s for s in cat.single_lights if _supports_color(s)]
        l_src, l_dst = rng.sample(pool, 2)
    else:
        l_src, l_dst = rng.sample(list(cat.single_lights), 2)

    src_id, dst_id = l_src.entity_id, l_dst.entity_id
    src_name, dst_name = _light_ref(rng, l_src, cat), _light_ref(rng, l_dst, cat)

    if attr == 'brightness':
        home.initial_states[src_id]['state'] = 'on'
        home.initial_states[dst_id]['state'] = 'on'
        lvl_name, pct = rng.choice(_BRIGHTNESS_LEVELS)
        home.initial_states[src_id]['attributes']['brightness'] = round(pct * 255 / 100)
        cmd = rng.choice((
            f'match {maybe_article(rng, dst_name)} brightness to {maybe_article(rng, src_name)}',
            f'set {maybe_article(rng, dst_name)} to the same brightness as {maybe_article(rng, src_name)}',
        ))
        targets = {'include_brightness': True, 'brightness': lvl_name}
        exp = {dst_id: {'state': 'on', 'attributes': {'brightness': round(pct * 255 / 100)}}}
    elif attr == 'temp':
        home.initial_states[src_id]['state'] = 'on'
        home.initial_states[dst_id]['state'] = 'on'
        t_name, kelvin = rng.choice(_TEMP_LEVELS[1:])  # 2700K..6500K supported by all temp lights
        home.initial_states[src_id]['attributes']['color_temp_kelvin'] = kelvin
        home.initial_states[src_id]['attributes']['color_mode'] = 'color_temp'
        home.initial_states[src_id]['attributes'].pop('rgb_color', None)
        cmd = rng.choice((
            f'match {maybe_article(rng, dst_name)} color temperature to {maybe_article(rng, src_name)}',
            f'make {maybe_article(rng, dst_name)} the same color temp as {maybe_article(rng, src_name)}',
        ))
        targets = {'include_temperature': True, 'temperature': t_name}
        exp = {dst_id: {'state': 'on', 'attributes': {'color_temp_kelvin': _clamp_kelvin(l_dst, kelvin)}}}
    elif attr == 'color':
        home.initial_states[src_id]['state'] = 'on'
        home.initial_states[dst_id]['state'] = 'on'
        col = rng.choice(COLORS)
        home.initial_states[src_id]['attributes']['rgb_color'] = list(_COLOR_RGB[col])
        home.initial_states[src_id]['attributes']['color_mode'] = 'rgb'
        home.initial_states[src_id]['attributes'].pop('color_temp_kelvin', None)
        cmd = rng.choice((
            f'make {maybe_article(rng, dst_name)} the same color as {maybe_article(rng, src_name)}',
            f'match {maybe_article(rng, dst_name)} color to {maybe_article(rng, src_name)}',
            f'set {maybe_article(rng, dst_name)} to the same color as {maybe_article(rng, src_name)}',
        ))
        targets = {'include_color': True, 'color': col}
        exp = {dst_id: {'state': 'on'}}
    else:
        src_pwr = home.initial_states[src_id]['state']
        home.initial_states[dst_id]['state'] = 'off' if src_pwr == 'on' else 'on'
        cmd = f'match {maybe_article(rng, dst_name)} power to {maybe_article(rng, src_name)}'
        targets = {'include_power': True, 'power': src_pwr}
        exp = {dst_id: {'state': src_pwr}}

    exclude_areas = [a for a in (l_src.area_id, l_dst.area_id) if a]
    history = _attach_random_history(rng, home, exclude_entity_ids=(src_id, dst_id), exclude_area_ids=exclude_areas)
    return OracleEpisode(
        family='cross_entity_match',
        home=home,
        scenario=SimScenario(
            command=_maybe_augment_utterance(rng, cmd),
            initial_states=home.initial_states,
            expected_states=exp,
            expect_silent=True,
            max_get_states=1,
            history=history,
            forecasts=home.forecasts,
        ),
        oracle_steps=(
            OracleStep('get_state', src_id),
            OracleStep('set_state', dst_id, targets),
            OracleStep('stop'),
        ),
    )


def _ep_multi_entity_compound(rng: random.Random, home: HouseCatalogHome) -> OracleEpisode:
    """Compound 2-3 step sequential writes across lights, TV, humidifier, and timers."""
    cat = home.catalog
    pattern = rng.choices(
        [
            'two_lights',
            'two_areas_opp',
            'light_tv',
            'light_hum',
            'light_timer',
            'shared_attr_list',
            'split_attr_compound',
            'multi_override_4_5_step',
            'multi_3_4_step',
        ],
        weights=[0.13, 0.10, 0.09, 0.07, 0.07, 0.22, 0.10, 0.10, 0.12],
        k=1,
    )[0]
    joiner = rng.choice(COMPOUND_JOINERS)
    exclude_ids: set[str] = set()
    exclude_areas: set[str] = set()
    expect_silent = True
    spoken: tuple[str, ...] = ()

    if pattern == 'two_lights':
        l1, l2 = rng.sample(list(cat.single_lights), 2)
        # Bias toward opposite-polarity clauses ("turn off X and turn on Y") to prevent polarity bleed.
        if rng.random() < 0.70:
            p1 = rng.choice(['on', 'off'])
            p2 = 'off' if p1 == 'on' else 'on'
        else:
            p1, p2 = rng.choice(['on', 'off']), rng.choice(['on', 'off'])
        n1, n2 = _light_ref(rng, l1, cat), _light_ref(rng, l2, cat)
        cmd = f'turn {p1} {maybe_article(rng, n1)}{joiner}turn {p2} {maybe_article(rng, n2)}'
        steps = (
            OracleStep('set_state', l1.entity_id, {'include_power': True, 'power': p1}),
            OracleStep('set_state', l2.entity_id, {'include_power': True, 'power': p2}),
            OracleStep('stop'),
        )
        exp: dict[str, Any] = {l1.entity_id: {'state': p1}, l2.entity_id: {'state': p2}}
        exclude_ids.update((l1.entity_id, l2.entity_id))
        exclude_areas.update(a for a in (l1.area_id, l2.area_id) if a)
    elif pattern == 'two_areas_opp':
        # Opposite-polarity area compounds (e.g., "turn off all lights and turn on bedroom lights" or 2 areas).
        if rng.random() < 0.35:
            aid = rng.choice(cat.non_empty_area_ids)
            aname = pick_area_name(rng, aid, cat.area_names[aid])
            cmd = f'turn off all the lights{joiner}turn on the {aname} lights'
            steps = (
                OracleStep('set_state', AllLightsEntity.id, {'include_power': True, 'power': 'off'}),
                OracleStep('set_state', aid, {'include_power': True, 'power': 'on'}),
                OracleStep('stop'),
            )
            member_ids = {sp.entity_id for sp in _area_member_light_specs(cat, aid)}
            exp = {sp.entity_id: {'state': 'on' if sp.entity_id in member_ids else 'off'} for sp in _all_lights_member_specs(cat)}
            exclude_ids.update((AllLightsEntity.id, aid))
            exclude_areas.add(aid)
        else:
            a1, a2 = rng.sample(list(cat.non_empty_area_ids), 2)
            n1 = pick_area_name(rng, a1, cat.area_names[a1])
            n2 = pick_area_name(rng, a2, cat.area_names[a2])
            p1 = rng.choice(['on', 'off'])
            p2 = 'off' if p1 == 'on' else 'on'
            cmd = f'turn {p1} the {n1} lights{joiner}turn {p2} the {n2} lights'
            steps = (
                OracleStep('set_state', a1, {'include_power': True, 'power': p1}),
                OracleStep('set_state', a2, {'include_power': True, 'power': p2}),
                OracleStep('stop'),
            )
            exp = {sp.entity_id: {'state': p1} for sp in _area_member_light_specs(cat, a1)}
            exp.update({sp.entity_id: {'state': p2} for sp in _area_member_light_specs(cat, a2)})
            exclude_ids.update((a1, a2))
            exclude_areas.update((a1, a2))
    elif pattern == 'light_tv':
        l1 = rng.choice(cat.single_lights)
        tv = cat.entity_spec('media_player.tv') or cat.media_players[0]
        p1 = rng.choice(['on', 'off'])
        tv_act = rng.choice(('pause', 'mute', 'off'))
        n1 = _light_ref(rng, l1, cat)
        tv_n = pick_entity_name(rng, tv.entity_id, tv.friendly_name)
        if tv_act == 'pause':
            t2_cmd = f'pause {maybe_article(rng, tv_n)}'
            t2_tgt = {'include_playback': True, 'playback': 'media_pause'}
            t2_exp: dict[str, Any] = {'state': 'paused'}
        elif tv_act == 'mute':
            t2_cmd = f'mute {maybe_article(rng, tv_n)}'
            t2_tgt = {'include_mute': True, 'mute': 'on'}
            t2_exp = {'attributes': {'is_volume_muted': True}}
        else:
            t2_cmd = f'turn off {maybe_article(rng, tv_n)}'
            t2_tgt = {'include_power': True, 'power': 'off'}
            t2_exp = {'state': 'off'}
        cmd = f'turn {p1} {maybe_article(rng, n1)}{joiner}{t2_cmd}'
        steps = (
            OracleStep('set_state', l1.entity_id, {'include_power': True, 'power': p1}),
            OracleStep('set_state', tv.entity_id, t2_tgt),
            OracleStep('stop'),
        )
        exp = {l1.entity_id: {'state': p1}, tv.entity_id: t2_exp}
        exclude_ids.update((l1.entity_id, tv.entity_id))
    elif pattern == 'light_hum':
        l1 = rng.choice(cat.single_lights)
        hum = cat.humidifiers[0]
        p1 = rng.choice(['on', 'off'])
        h_mode = rng.choice(['sleep', 'auto'])
        n1 = _light_ref(rng, l1, cat)
        hn = pick_entity_name(rng, hum.entity_id, hum.friendly_name)
        cmd = f'turn {p1} {maybe_article(rng, n1)}{joiner}put {maybe_article(rng, hn)} in {h_mode} mode'
        steps = (
            OracleStep('set_state', l1.entity_id, {'include_power': True, 'power': p1}),
            OracleStep('set_state', hum.entity_id, {'include_mode': True, 'mode': h_mode}),
            OracleStep('stop'),
        )
        exp = {l1.entity_id: {'state': p1}, hum.entity_id: {'attributes': {'mode': h_mode}}}
        exclude_ids.update((l1.entity_id, hum.entity_id))
    elif pattern == 'light_timer':
        l1 = rng.choice(cat.single_lights)
        mins = rng.choice([5, 10, 15, 20])
        n1 = _light_ref(rng, l1, cat)
        cmd = f'dim {maybe_article(rng, n1)}{joiner}set a timer for {mins} minutes'
        steps = (
            OracleStep('set_state', l1.entity_id, {'include_brightness': True, 'brightness': 'dim'}),
            OracleStep('set_state', 'harness.timer', {'action': 'set', 'when': 'duration', 'hours': '0', 'minutes': str(mins), 'seconds': '0', 'clock_hour': '0', 'clock_minute': '0'}),
            OracleStep('stop'),
        )
        exp = {l1.entity_id: {'state': 'on', 'attributes': {'brightness': round(25 * 255 / 100)}}}
        expect_silent = False
        spoken = (f'{mins} minutes',)
        exclude_ids.update((l1.entity_id, 'harness.timer'))
    elif pattern == 'shared_attr_list':
        # Shared-verb / shared-attribute 2-to-3 entity lists across single lights, groups, and color-capable areas.
        color_lights = [sp for sp in cat.single_lights if _supports_color(sp)]
        color_groups = [g for g in cat.group_lights if g.entity_id in _PRIMARY_GROUP_IDS and _supports_color(g)]
        c_areas = _color_areas(cat)
        sub_roll = rng.random()
        if sub_roll < 0.34 and len(color_lights) >= 3:
            k_ent = rng.choices([2, 3], weights=[0.45, 0.55], k=1)[0]
            picked = rng.sample(color_lights, k_ent)
            col = rng.choice(COLORS)
            refs = [maybe_article(rng, _light_ref(rng, sp, cat)) for sp in picked]
            if k_ent == 2:
                # Include compact shared-noun phrasing when both names end in "lamp" (e.g. "living room and dining room lamps").
                if (
                    picked[0].friendly_name.lower().endswith(' lamp')
                    and picked[1].friendly_name.lower().endswith(' lamp')
                    and rng.random() < 0.50
                ):
                    p0 = picked[0].friendly_name[:-5].strip()
                    p1 = picked[1].friendly_name[:-5].strip()
                    cmd = rng.choice((
                        f'make the {p0} and {p1} lamps {col}',
                        f'turn the {p0} and {p1} lamps {col}',
                    ))
                else:
                    cmd = rng.choice((
                        f'make {refs[0]} and {refs[1]} {col}',
                        f'turn {refs[0]} and {refs[1]} {col}',
                        f'set {refs[0]} and {refs[1]} to {col}',
                    ))
            else:
                joined_refs = f'{refs[0]}, {refs[1]}, and {refs[2]}'
                cmd = rng.choice((
                    f'turn the following lights {col}: {joined_refs}',
                    f'make {joined_refs} {col}',
                    f'turn {joined_refs} {col}',
                    f'set {joined_refs} to {col}',
                ))
            steps = tuple(
                [OracleStep('set_state', sp.entity_id, {'include_color': True, 'color': col}) for sp in picked]
                + [OracleStep('stop')]
            )
            exp = {
                sp.entity_id: {'state': 'on', 'attributes': {'rgb_color': _color_to_rgb(col, home.initial_states[sp.entity_id])}}
                for sp in picked
            }
            for sp in picked:
                exclude_ids.add(sp.entity_id)
                if sp.area_id:
                    exclude_areas.add(sp.area_id)
        elif sub_roll < 0.60 and c_areas and (color_groups or color_lights):
            # Mixed (primary group or single light) + disjoint color-capable area sharing one color/brightness.
            aid = rng.choice(c_areas)
            cand_lights = [sp for sp in (*color_groups, *color_lights) if sp.area_id != aid]
            if not cand_lights:
                cand_lights = list(color_lights)
                aid = rng.choice([a for a in c_areas if a != cand_lights[0].area_id] or c_areas)
            l1 = rng.choice(cand_lights)
            col = rng.choice(COLORS)
            r1 = maybe_article(rng, _light_ref(rng, l1, cat))
            r2 = f'the {pick_area_name(rng, aid, cat.area_names[aid])} lights'
            cmd = rng.choice((
                f'make {r1} and {r2} {col}',
                f'turn {r1} and {r2} {col}',
                f'set {r1} and {r2} to {col}',
            ))
            steps = (
                OracleStep('set_state', l1.entity_id, {'include_color': True, 'color': col}),
                OracleStep('set_state', aid, {'include_color': True, 'color': col}),
                OracleStep('stop'),
            )
            exp = {
                l1.entity_id: {'state': 'on', 'attributes': {'rgb_color': _color_to_rgb(col, home.initial_states[l1.entity_id])}}
            }
            for sp in _area_member_light_specs(cat, aid):
                exp[sp.entity_id] = {'state': 'on', 'attributes': {'rgb_color': _color_to_rgb(col, home.initial_states[sp.entity_id])}}
            exclude_ids.update((l1.entity_id, *l1.members, aid))
            exclude_areas.add(aid)
            if l1.area_id:
                exclude_areas.add(l1.area_id)
        elif sub_roll < 0.80 and len(c_areas) >= 2:
            # Two disjoint color-capable areas sharing one color (e.g. "make the living room and dining room lights orange").
            a1, a2 = rng.sample(c_areas, 2)
            n1 = pick_area_name(rng, a1, cat.area_names[a1])
            n2 = pick_area_name(rng, a2, cat.area_names[a2])
            col = rng.choice(COLORS)
            cmd = rng.choice((
                f'make the {n1} and {n2} lights {col}',
                f'make the {n1} lights and the {n2} lights {col}',
                f'turn the {n1} lights and {n2} lights {col}',
            ))
            steps = (
                OracleStep('set_state', a1, {'include_color': True, 'color': col}),
                OracleStep('set_state', a2, {'include_color': True, 'color': col}),
                OracleStep('stop'),
            )
            exp = {}
            for aid in (a1, a2):
                for sp in _area_member_light_specs(cat, aid):
                    exp[sp.entity_id] = {'state': 'on', 'attributes': {'rgb_color': _color_to_rgb(col, home.initial_states[sp.entity_id])}}
            exclude_ids.update((a1, a2))
            exclude_areas.update((a1, a2))
        else:
            k_areas = rng.choices([2, 3], weights=[0.35, 0.65], k=1)[0]
            chosen_areas = rng.sample(list(cat.non_empty_area_ids), min(k_areas, len(cat.non_empty_area_ids)))
            pwr = rng.choice(['on', 'off'])
            verb = rng.choice(ON_VERBS if pwr == 'on' else OFF_VERBS)
            arefs = [f'the {pick_area_name(rng, aid, cat.area_names[aid])} lights' for aid in chosen_areas]
            if len(arefs) == 2:
                cmd = f'{verb} {arefs[0]} and {arefs[1]}'
            else:
                cmd = rng.choice((
                    f'{verb} {arefs[0]}, {arefs[1]}, and {arefs[2]}',
                    f'{verb} {arefs[0]} {arefs[1]} and {arefs[2]}',
                ))
            steps = tuple(
                [OracleStep('set_state', aid, {'include_power': True, 'power': pwr}) for aid in chosen_areas]
                + [OracleStep('stop')]
            )
            exp = {}
            for aid in chosen_areas:
                for sp in _area_member_light_specs(cat, aid):
                    exp[sp.entity_id] = {'state': pwr}
                exclude_ids.add(aid)
                exclude_areas.add(aid)
    elif pattern == 'split_attr_compound':
        # Turn on 2 entities/areas while applying color or brightness to ONLY one of them (prevents attribute bleed).
        c_areas = _color_areas(cat)
        if c_areas and len(cat.non_empty_area_ids) >= 2 and rng.random() < 0.60:
            a1 = rng.choice(c_areas)
            other_areas = [aid for aid in cat.non_empty_area_ids if aid != a1]
            a2 = rng.choice(other_areas)
            n1 = pick_area_name(rng, a1, cat.area_names[a1])
            n2 = pick_area_name(rng, a2, cat.area_names[a2])
            col = rng.choice(COLORS)
            cmd = rng.choice((
                f'turn on the {n1} lights, turn on the {n2} lights, and make the {n1} lights {col}',
                f'turn on the {n2} lights{joiner}make the {n1} lights {col}',
            ))
            steps = (
                OracleStep('set_state', a1, {'include_power': True, 'power': 'on', 'include_color': True, 'color': col}),
                OracleStep('set_state', a2, {'include_power': True, 'power': 'on'}),
                OracleStep('stop'),
            )
            exp = {
                sp.entity_id: {'state': 'on', 'attributes': {'rgb_color': _color_to_rgb(col, home.initial_states[sp.entity_id])}}
                for sp in _area_member_light_specs(cat, a1)
            }
            exp.update({sp.entity_id: {'state': 'on'} for sp in _area_member_light_specs(cat, a2)})
            exclude_ids.update((a1, a2))
            exclude_areas.update((a1, a2))
        else:
            color_lights = [sp for sp in cat.single_lights if _supports_color(sp)]
            l1 = rng.choice(color_lights)
            l2 = rng.choice([sp for sp in cat.single_lights if sp.entity_id != l1.entity_id])
            n1, n2 = _light_ref(rng, l1, cat), _light_ref(rng, l2, cat)
            col = rng.choice(COLORS)
            cmd = rng.choice((
                f'turn on {maybe_article(rng, n1)}, turn on {maybe_article(rng, n2)}, and make {maybe_article(rng, n1)} {col}',
                f'turn on {maybe_article(rng, n2)}{joiner}make {maybe_article(rng, n1)} {col}',
            ))
            steps = (
                OracleStep('set_state', l1.entity_id, {'include_power': True, 'power': 'on', 'include_color': True, 'color': col}),
                OracleStep('set_state', l2.entity_id, {'include_power': True, 'power': 'on'}),
                OracleStep('stop'),
            )
            exp = {
                l1.entity_id: {'state': 'on', 'attributes': {'rgb_color': _color_to_rgb(col, home.initial_states[l1.entity_id])}},
                l2.entity_id: {'state': 'on'},
            }
            exclude_ids.update((l1.entity_id, l2.entity_id))
            exclude_areas.update(a for a in (l1.area_id, l2.area_id) if a)
    elif pattern == 'multi_override_4_5_step':
        # 4-to-5 step sequential override chains revisiting 1-2 entities with opposite polarity later in the turn.
        areas = rng.sample(list(cat.non_empty_area_ids), min(3, len(cat.non_empty_area_ids)))
        a1, a2 = areas[0], areas[1]
        a3 = areas[2] if len(areas) >= 3 else None
        # Choose a light or primary group strictly disjoint from a1, a2, a3 (or fall back to a3).
        used_areas = {a1, a2} | ({a3} if a3 else set())
        disjoint_lights = [
            sp for sp in (*[g for g in cat.group_lights if g.entity_id in _PRIMARY_GROUP_IDS], *cat.single_lights)
            if sp.area_id not in used_areas
        ]
        if disjoint_lights:
            e1_spec = rng.choice(disjoint_lights)
            e1_id = e1_spec.entity_id
            e1_ref = maybe_article(rng, _light_ref(rng, e1_spec, cat))
            e1_members = [e1_spec]
            exclude_ids.update((e1_id, *e1_spec.members))
            if e1_spec.area_id:
                exclude_areas.add(e1_spec.area_id)
        else:
            e1_id = a1
            e1_ref = f'the {pick_area_name(rng, a1, cat.area_names[a1])} lights'
            e1_members = _area_member_light_specs(cat, a1)
            a1 = a2
            a2 = a3 or areas[0]
            a3 = None
            exclude_ids.add(e1_id)
            exclude_areas.add(e1_id)

        e2_id = a1
        e2_ref = f'the {pick_area_name(rng, e2_id, cat.area_names[e2_id])} lights'
        e2_members = _area_member_light_specs(cat, e2_id)
        exclude_ids.add(e2_id)
        exclude_areas.add(e2_id)

        e3_id = a2
        e3_ref = f'the {pick_area_name(rng, e3_id, cat.area_names[e3_id])} lights'
        e3_members = _area_member_light_specs(cat, e3_id)
        exclude_ids.add(e3_id)
        exclude_areas.add(e3_id)

        p1 = rng.choice(['on', 'off'])
        p1_rev = 'off' if p1 == 'on' else 'on'
        p2 = rng.choice(['on', 'off'])
        p2_rev = 'off' if p2 == 'on' else 'on'
        mid_dim = rng.random() < 0.50

        seq_join = rng.choice((' and then ', ' and '))
        clauses_ov: list[str] = [
            f'turn {p1} {e1_ref}',
            f'turn {p2} {e2_ref}',
        ]
        steps_ov: list[OracleStep] = [
            OracleStep('set_state', e1_id, {'include_power': True, 'power': p1}),
            OracleStep('set_state', e2_id, {'include_power': True, 'power': p2}),
        ]
        exp = {}
        for sp in e1_members:
            exp[sp.entity_id] = {'state': p1}
        for sp in e2_members:
            exp[sp.entity_id] = {'state': p2}

        if rng.random() < 0.50:
            # Pattern A: override e1 -> act on e3 -> override e2 (5 writes total).
            clauses_ov.append(f'turn {p1_rev} {e1_ref}')
            steps_ov.append(OracleStep('set_state', e1_id, {'include_power': True, 'power': p1_rev}))
            for sp in e1_members:
                exp[sp.entity_id] = {'state': p1_rev}

            if mid_dim:
                b_phrase = rng.choice(('20%', '25%', 'dim'))
                clauses_ov.append(f'dim {e3_ref} {b_phrase}' if '%' in b_phrase else f'dim {e3_ref}')
                steps_ov.append(OracleStep('set_state', e3_id, {'include_brightness': True, 'brightness': 'dim'}))
                for sp in e3_members:
                    exp[sp.entity_id] = {'state': 'on', 'attributes': {'brightness': round(25 * 255 / 100)}}
            else:
                p3 = rng.choice(['on', 'off'])
                clauses_ov.append(f'turn {p3} {e3_ref}')
                steps_ov.append(OracleStep('set_state', e3_id, {'include_power': True, 'power': p3}))
                for sp in e3_members:
                    exp[sp.entity_id] = {'state': p3}

            clauses_ov.append(f'turn {p2_rev} {e2_ref}')
            steps_ov.append(OracleStep('set_state', e2_id, {'include_power': True, 'power': p2_rev}))
            for sp in e2_members:
                exp[sp.entity_id] = {'state': p2_rev}
        else:
            # Pattern B: act on e3 -> override e1 -> override e2 (5 writes total).
            p3 = rng.choice(['on', 'off'])
            clauses_ov.append(f'turn {p3} {e3_ref}')
            steps_ov.append(OracleStep('set_state', e3_id, {'include_power': True, 'power': p3}))
            for sp in e3_members:
                exp[sp.entity_id] = {'state': p3}

            clauses_ov.append(f'turn {p1_rev} {e1_ref}')
            steps_ov.append(OracleStep('set_state', e1_id, {'include_power': True, 'power': p1_rev}))
            for sp in e1_members:
                exp[sp.entity_id] = {'state': p1_rev}

            clauses_ov.append(f'turn {p2_rev} {e2_ref}')
            steps_ov.append(OracleStep('set_state', e2_id, {'include_power': True, 'power': p2_rev}))
            for sp in e2_members:
                exp[sp.entity_id] = {'state': p2_rev}

        cmd = seq_join.join(clauses_ov)
        steps = tuple([*steps_ov, OracleStep('stop')])
    else:
        # Generalized 3- to 4-step compound chains across random lights, areas, TV, and humidifier.
        n_steps = rng.choices([3, 4], weights=[0.65, 0.35], k=1)[0]
        if rng.random() < 0.45 and len(cat.non_empty_area_ids) >= n_steps:
            chosen_areas = rng.sample(list(cat.non_empty_area_ids), n_steps)
            clauses: list[str] = []
            step_list: list[OracleStep] = []
            exp = {}
            for aid in chosen_areas:
                aname = pick_area_name(rng, aid, cat.area_names[aid])
                pwr = rng.choice(['on', 'off'])
                clauses.append(f'turn {pwr} the {aname} lights')
                step_list.append(OracleStep('set_state', aid, {'include_power': True, 'power': pwr}))
                for sp in _area_member_light_specs(cat, aid):
                    exp[sp.entity_id] = {'state': pwr}
                exclude_ids.add(aid)
                exclude_areas.add(aid)
            cmd = ', '.join(clauses[:-1]) + ', and ' + clauses[-1]
            steps = tuple([*step_list, OracleStep('stop')])
        else:
            picked_lights = rng.sample(list(cat.single_lights), min(n_steps, len(cat.single_lights)))
            clauses = []
            step_list = []
            exp = {}
            for i_l, lsp in enumerate(picked_lights):
                ln = _light_ref(rng, lsp, cat)
                if i_l == len(picked_lights) - 1 and rng.random() < 0.40:
                    tv = cat.entity_spec('media_player.tv') or cat.media_players[0]
                    tv_n = pick_entity_name(rng, tv.entity_id, tv.friendly_name)
                    tv_act = rng.choice(('mute', 'pause', 'off'))
                    if tv_act == 'mute':
                        clauses.append(f'mute {maybe_article(rng, tv_n)}')
                        step_list.append(OracleStep('set_state', tv.entity_id, {'include_mute': True, 'mute': 'on'}))
                        exp[tv.entity_id] = {'attributes': {'is_volume_muted': True}}
                    elif tv_act == 'pause':
                        clauses.append(f'pause {maybe_article(rng, tv_n)}')
                        step_list.append(OracleStep('set_state', tv.entity_id, {'include_playback': True, 'playback': 'media_pause'}))
                        exp[tv.entity_id] = {'state': 'paused'}
                    else:
                        clauses.append(f'turn off {maybe_article(rng, tv_n)}')
                        step_list.append(OracleStep('set_state', tv.entity_id, {'include_power': True, 'power': 'off'}))
                        exp[tv.entity_id] = {'state': 'off'}
                    exclude_ids.add(tv.entity_id)
                elif i_l == 1 and rng.random() < 0.35:
                    lvl_name, pct = rng.choice((('dim', 25), ('medium', 50), ('bright', 75)))
                    clauses.append(f'set {maybe_article(rng, ln)} to {lvl_name}')
                    step_list.append(OracleStep('set_state', lsp.entity_id, {'include_brightness': True, 'brightness': lvl_name}))
                    exp[lsp.entity_id] = {'state': 'on', 'attributes': {'brightness': round(pct * 255 / 100)}}
                    exclude_ids.add(lsp.entity_id)
                    if lsp.area_id:
                        exclude_areas.add(lsp.area_id)
                else:
                    pwr = rng.choice(['on', 'off'])
                    clauses.append(f'turn {pwr} {maybe_article(rng, ln)}')
                    step_list.append(OracleStep('set_state', lsp.entity_id, {'include_power': True, 'power': pwr}))
                    exp[lsp.entity_id] = {'state': pwr}
                    exclude_ids.add(lsp.entity_id)
                    if lsp.area_id:
                        exclude_areas.add(lsp.area_id)
            cmd = ', '.join(clauses[:-1]) + ', and ' + clauses[-1]
            steps = tuple([*step_list, OracleStep('stop')])

    history = _attach_random_history(rng, home, exclude_entity_ids=exclude_ids, exclude_area_ids=exclude_areas)
    return OracleEpisode(
        family='multi_entity_compound',
        home=home,
        scenario=SimScenario(
            command=_maybe_augment_utterance(rng, cmd),
            initial_states=home.initial_states,
            expected_states=exp,
            expected_spoken_substrings=spoken,
            expect_silent=expect_silent,
            max_get_states=0,
            history=history,
            forecasts=home.forecasts,
        ),
        oracle_steps=steps,
    )


def _ep_mixed_speak_and_set(rng: random.Random, home: HouseCatalogHome) -> OracleEpisode:
    """Mixed deterministic `speak_state` + `set_state` -> `stop` (in either order) across diverse domains."""
    cat = home.catalog
    l1 = rng.choice(cat.single_lights)
    lid = l1.entity_id
    lname = _light_ref(rng, l1, cat)
    power = rng.choice(['on', 'off'])
    home.initial_states[lid]['state'] = 'off' if power == 'on' else 'on'
    joiner = rng.choice((' and ', ' and also ', ', and '))
    if rng.random() < 0.70:
        set_verb = f'turn {power}'
    else:
        set_verb = rng.choice(ON_VERBS if power == 'on' else OFF_VERBS)
    set_cmd = f'{set_verb} {maybe_article(rng, lname)}'
    set_step = OracleStep('set_state', lid, {'include_power': True, 'power': power})

    pair = rng.choices(['hum', 'vac', 'weather', 'timer', 'camera'], weights=[0.18, 0.18, 0.18, 0.18, 0.28], k=1)[0]
    if pair == 'camera':
        cam = cat.cameras[0]
        cname = pick_entity_name(rng, cam.entity_id, cam.friendly_name, area_id=cam.area_id, area_name=cat.area_names.get(cam.area_id or ''))
        cstate = home.initial_states[cam.entity_id]['state']
        cart = maybe_article(rng, cname)
        speak_cmd = rng.choice((
            f'is {cart} paused',
            f'is {cart} on',
            f'is {cart} active',
            f'is {cart} in privacy mode',
            f'check {cart} status',
        ))
        speak_step = OracleStep('speak_state', cam.entity_id, {'speak_power': True})
        spoken = ('active' if cstate == 'on' else 'paused',)
        exclude_ids = (cam.entity_id, lid)
    elif pair == 'hum':
        hum = cat.humidifiers[0]
        rh = home.initial_states[hum.entity_id]['attributes']['current_humidity']
        speak_cmd = rng.choice(("what's the living room humidity", "check the living room humidity"))
        speak_step = OracleStep('speak_state', hum.entity_id, {'speak_room_humidity': True})
        spoken = (f'{rh} percent',)
        exclude_ids = (hum.entity_id, lid)
    elif pair == 'vac':
        vac_id, vfriendly = home.vacuum_spec
        bat = home.initial_states[vac_id]['attributes']['battery_level']
        vname = pick_entity_name(rng, vac_id, vfriendly)
        speak_cmd = rng.choice((f"what's {vname}'s battery", f"check {vname}'s battery"))
        speak_step = OracleStep('speak_state', vac_id, {'speak_battery': True})
        spoken = (f'{bat} percent',)
        exclude_ids = (vac_id, lid)
    elif pair == 'weather':
        wbase = _primary_weather_base(cat)
        temp = int(round(home.initial_states[wbase]['attributes']['temperature']))
        speak_cmd = rng.choice(("what's the temperature outside", "what is the outside temperature"))
        speak_step = OracleStep('speak_state', f'{wbase}_current', {'speak_temperature': True})
        spoken = (str(temp),)
        exclude_ids = (f'{wbase}_current', lid)
    else:
        speak_cmd = 'check my timers'
        speak_step = OracleStep('speak_state', 'harness.timer', {'speak_timers': True})
        spoken = ('timer',)
        exclude_ids = ('harness.timer', lid)

    reverse_order = rng.random() < 0.50
    if reverse_order:
        cmd = f'{set_cmd}{joiner}{speak_cmd}'
        oracle_steps = (set_step, speak_step, OracleStep('stop'))
    else:
        cmd = f'{speak_cmd}{joiner}{set_cmd}'
        oracle_steps = (speak_step, set_step, OracleStep('stop'))

    history = _attach_random_history(rng, home, exclude_entity_ids=exclude_ids, exclude_area_ids=(l1.area_id,) if l1.area_id else ())
    return OracleEpisode(
        family='mixed_speak_set',
        home=home,
        scenario=SimScenario(
            command=_maybe_augment_utterance(rng, cmd, is_question=reverse_order),
            initial_states=home.initial_states,
            expected_states={lid: {'state': power}},
            expected_spoken_substrings=spoken,
            prefer_deterministic_speak=True,
            max_get_states=0,
            history=history,
            forecasts=home.forecasts,
        ),
        oracle_steps=oracle_steps,
    )


def _ep_area_filter_action(rng: random.Random, home: HouseCatalogHome) -> OracleEpisode:
    """Inspect area lights via `get_state(area)` to find the single light that is on, then act on it."""
    cat = home.catalog
    # Areas with >= 2 individual non-group lights.
    eligible: list[tuple[str, list[BaseEntitySpec]]] = []
    for aid in cat.non_empty_area_ids:
        singles = [m for m in _area_member_light_specs(cat, aid) if not m.members]
        if len(singles) >= 2:
            eligible.append((aid, singles))
    aid, singles = rng.choice(eligible)
    aname = pick_area_name(rng, aid, cat.area_names[aid])
    target = rng.choice(singles)

    # Turn OFF every member of `AreaLightsEntity(aid)` (including groups) except our single chosen light.
    for member in _area_member_light_specs(cat, aid):
        if member.entity_id == target.entity_id:
            home.initial_states[member.entity_id]['state'] = 'on'
            home.initial_states[member.entity_id]['attributes']['brightness'] = 191
        else:
            home.initial_states[member.entity_id]['state'] = 'off'
            home.initial_states[member.entity_id]['attributes'].pop('brightness', None)

    act = rng.choice(['off', 'dim'])
    if act == 'off':
        cmd = rng.choice((
            f'turn off whichever light is on in the {aname}',
            f'shut off the light that is on in the {aname}',
        ))
        targets = {'include_power': True, 'power': 'off'}
        exp = {target.entity_id: {'state': 'off'}}
    else:
        cmd = f'dim whichever light is on in the {aname}'
        targets = {'include_brightness': True, 'brightness': 'dim'}
        exp = {target.entity_id: {'state': 'on', 'attributes': {'brightness': round(25 * 255 / 100)}}}

    history = _attach_random_history(rng, home, exclude_entity_ids=(aid, target.entity_id), exclude_area_ids=(aid,))
    return OracleEpisode(
        family='area_filter_action',
        home=home,
        scenario=SimScenario(
            command=_maybe_augment_utterance(rng, cmd),
            initial_states=home.initial_states,
            expected_states=exp,
            expect_silent=True,
            max_get_states=1,
            history=history,
            forecasts=home.forecasts,
        ),
        oracle_steps=(
            OracleStep('get_state', aid),
            OracleStep('set_state', target.entity_id, targets),
            OracleStep('stop'),
        ),
    )


def _ep_weather_synthesis_answer(rng: random.Random, home: HouseCatalogHome) -> OracleEpisode:
    """Open-ended weather synthesis (`get_state -> answer`) or standalone conversational Q&A (`answer`)."""
    cat = home.catalog
    sub = rng.choices(['hourly', 'daily', 'multi_synth', 'standalone_qa'], weights=[0.34, 0.34, 0.14, 0.18], k=1)[0]
    wbase = _primary_weather_base(cat)

    if sub == 'hourly':
        eid = f'{wbase}_hourly'
        cmd = rng.choice((
            'should I bring an umbrella this afternoon?',
            'is it going to rain later today?',
            'when will the temperature drop tonight?',
            'do I need a rain jacket later?',
        ))
        steps = (OracleStep('get_state', eid), OracleStep('answer'))
        exclude_ids: tuple[str, ...] = (eid,)
    elif sub == 'daily':
        eid = f'{wbase}_daily'
        cmd = rng.choice((
            'will it rain this weekend?',
            'which day this week will be the warmest?',
            'how does the weather look over the next few days?',
            'should I plan for snow this week?',
        ))
        steps = (OracleStep('get_state', eid), OracleStep('answer'))
        exclude_ids = (eid,)
    elif sub == 'standalone_qa':
        cmd = rng.choice((
            'how many tablespoons are in a cup?',
            'what is the capital of Japan?',
            'how long should I boil a soft boiled egg?',
            'tell me a quick fun fact',
            'what temperature should chicken be cooked to?',
            'how many ounces are in a pound?',
            'convert 200 celsius to fahrenheit',
            'what does a blinking yellow traffic light mean?',
        ))
        steps = (OracleStep('answer'),)
        exclude_ids = ()
    else:
        # Multi-entity synthesis: compare outdoor weather + indoor humidifier.
        hum = cat.humidifiers[0]
        w_cur = f'{wbase}_current'
        cmd = rng.choice((
            'is it more humid outside or in the living room?',
            'compare the outside humidity to the living room humidifier',
        ))
        steps = (OracleStep('get_state', w_cur), OracleStep('get_state', hum.entity_id), OracleStep('answer'))
        exclude_ids = (w_cur, hum.entity_id)

    history = _attach_random_history(rng, home, exclude_entity_ids=exclude_ids)
    return OracleEpisode(
        family='weather_answer',
        home=home,
        scenario=SimScenario(
            command=_maybe_augment_utterance(rng, cmd, is_question=True),
            initial_states=home.initial_states,
            expected_states={},
            expected_spoken_substrings=(),
            history=history,
            forecasts=home.forecasts,
        ),
        oracle_steps=steps,
    )


def _ep_multi_clause_continuation(rng: random.Random, home: HouseCatalogHome) -> OracleEpisode:
    """Active pronoun/anaphora and multi-clause continuations genuinely depending on prior history (~10% of dataset)."""
    cat = home.catalog
    variant = rng.choices(
        ['light_pronoun_direct', 'light_pronoun_rel', 'area_too', 'hum_pronoun', 'tv_pronoun', 'vac_pronoun', 'camera_pronoun', 'second_target'],
        weights=[0.22, 0.18, 0.15, 0.09, 0.09, 0.09, 0.09, 0.09],
        k=1,
    )[0]
    expect_silent = True
    spoken: tuple[str, ...] = ()

    if variant == 'camera_pronoun':
        cam = cat.cameras[0]
        eid = cam.entity_id
        if rng.random() < 0.50:
            history = (CompletedClause(text='Pause the living room camera', actions=('Living Room Camera paused.',)),)
            cmd = rng.choice(('actually resume it', 'resume it', 'turn it back on'))
            steps = (OracleStep('set_state', eid, {'include_power': True, 'power': 'on'}), OracleStep('stop'))
            exp = {eid: {'state': 'on'}}
            spoken = ('resumed.',)
        else:
            history = (CompletedClause(text='Resume the living room camera', actions=('Living Room Camera resumed.',)),)
            cmd = rng.choice(('actually pause it', 'pause it', 'put it back in privacy mode'))
            steps = (OracleStep('set_state', eid, {'include_power': True, 'power': 'off'}), OracleStep('stop'))
            exp = {eid: {'state': 'off'}}
            spoken = ('paused.',)
        expect_silent = False
        max_gets = 0
    elif variant == 'light_pronoun_direct':
        spec = rng.choice(cat.single_lights)
        eid = spec.entity_id
        name = spec.friendly_name
        history = (CompletedClause(text=f'Turn on the {name}', actions=(f'{name} turned on',)),)
        act = rng.choice(['dim', 'bright', 'off'])
        if act == 'off':
            cmd = rng.choice(('actually turn it off', 'turn it off', 'shut it off'))
            steps = (OracleStep('set_state', eid, {'include_power': True, 'power': 'off'}), OracleStep('stop'))
            exp = {eid: {'state': 'off'}}
        else:
            pct = 25 if act == 'dim' else 75
            cmd = rng.choice((f'and make it {act}', f'set it to {act}', f'make it {act}'))
            steps = (OracleStep('set_state', eid, {'include_brightness': True, 'brightness': act}), OracleStep('stop'))
            exp = {eid: {'state': 'on', 'attributes': {'brightness': round(pct * 255 / 100)}}}
        max_gets = 0
    elif variant == 'light_pronoun_rel':
        spec = rng.choice(cat.single_lights)
        eid = spec.entity_id
        name = spec.friendly_name
        home.initial_states[eid]['state'] = 'on'
        cur_lvl = rng.choice(_BRIGHTNESS_LEVELS[1:-1])
        home.initial_states[eid]['attributes']['brightness'] = round(cur_lvl[1] * 255 / 100)
        sub = rng.choice(['brighter', 'dimmer'])
        nxt = _step_ordered_level(_BRIGHTNESS_LEVELS, cur_lvl[1], 'up' if sub == 'brighter' else 'down', tolerance=3)
        history = (CompletedClause(text=f'Turn on the {name}', actions=(f'{name} turned on',)),)
        cmd = rng.choice((f'make it {sub}', f'a little {sub}', f'make it a bit {sub}'))
        steps = (
            OracleStep('get_state', eid),
            OracleStep('set_state', eid, {'include_brightness': True, 'brightness': nxt}),
            OracleStep('stop'),
        )
        exp = {eid: {'state': 'on', 'attributes': {'brightness': round(_BRIGHTNESS_NAME_TO_PCT[nxt] * 255 / 100)}}}
        max_gets = 1
    elif variant == 'area_too':
        a1, a2 = rng.sample(list(cat.non_empty_area_ids), 2)
        n1, n2 = cat.area_names[a1], pick_area_name(rng, a2, cat.area_names[a2])
        pwr = rng.choice(['on', 'off'])
        history = (CompletedClause(text=f'Turn {pwr} the {n1} lights', actions=(f'{n1} lights turned {pwr}',)),)
        cmd = rng.choice((f'and the {n2} too', f'do the {n2} as well', f'and {n2} lights too'))
        steps = (OracleStep('set_state', a2, {'include_power': True, 'power': pwr}), OracleStep('stop'))
        exp = {sp.entity_id: {'state': pwr} for sp in _area_member_light_specs(cat, a2)}
        max_gets = 0
    elif variant == 'hum_pronoun':
        hum = cat.humidifiers[0]
        eid = hum.entity_id
        history = (CompletedClause(text='Turn on the humidifier', actions=(f'{hum.friendly_name} turned on',)),)
        if rng.random() < 0.5:
            val = rng.choice([45, 50, 55])
            cmd = f'set it to {val} percent'
            steps = (OracleStep('set_state', eid, {'include_humidity': True, 'humidity': str(val)}), OracleStep('stop'))
            exp = {eid: {'attributes': {'humidity': val}}}
        else:
            mode = rng.choice(['sleep', 'auto'])
            cmd = f'put it in {mode} mode'
            steps = (OracleStep('set_state', eid, {'include_mode': True, 'mode': mode}), OracleStep('stop'))
            exp = {eid: {'attributes': {'mode': mode}}}
        max_gets = 0
    elif variant == 'tv_pronoun':
        tv = cat.entity_spec('media_player.tv') or cat.media_players[0]
        eid = tv.entity_id
        history = (CompletedClause(text='Turn on the TV', actions=(f'{tv.friendly_name} turned on',)),)
        act = rng.choice(['mute', 'pause', 'netflix'])
        if act == 'mute':
            cmd = 'mute it'
            steps = (OracleStep('set_state', eid, {'include_mute': True, 'mute': 'on'}), OracleStep('stop'))
            exp = {eid: {'attributes': {'is_volume_muted': True}}}
        elif act == 'pause':
            cmd = 'pause it'
            steps = (OracleStep('set_state', eid, {'include_playback': True, 'playback': 'media_pause'}), OracleStep('stop'))
            exp = {eid: {'state': 'paused'}}
        else:
            cmd = 'open Netflix on it'
            steps = (OracleStep('set_state', eid, {'include_app': True, 'app': 'https://www.netflix.com/title'}), OracleStep('stop'))
            exp = {eid: {'state': 'playing', 'attributes': {'app_name': 'Netflix'}}}
        max_gets = 0
    elif variant == 'vac_pronoun':
        vac_id, vfriendly = home.vacuum_spec
        bat = home.initial_states[vac_id]['attributes']['battery_level']
        history = (CompletedClause(text='Check Roomba battery', actions=(f'Spoke: {vfriendly} battery is at {bat} percent.',)),)
        if rng.random() < 0.6:
            aid = rng.choice(cat.non_empty_area_ids)
            rname = pick_area_name(rng, aid, cat.area_names[aid])
            cmd = f'send it to clean the {rname}'
            steps = (OracleStep('set_state', vac_id, {'command': 'clean', 'include_rooms': True, f'rooms_{aid}': True}), OracleStep('stop'))
            exp = {vac_id: {'state': 'cleaning', 'attributes': {'cleaning_areas': [aid]}}}
        else:
            cmd = 'send it back to the dock'
            steps = (OracleStep('set_state', vac_id, {'command': 'return_to_base', 'include_rooms': False}), OracleStep('stop'))
            exp = {vac_id: {'state': 'returning'}}
        max_gets = 0
    else:
        l1, l2 = rng.sample(list(cat.single_lights), 2)
        pwr = rng.choice(['on', 'off'])
        n2 = _light_ref(rng, l2, cat)
        history = (CompletedClause(text=f'Make the {l1.friendly_name} brighter', actions=(f'{l1.friendly_name} brightness 50% -> 75%',)),)
        cmd = f'and turn {pwr} {maybe_article(rng, n2)}'
        steps = (OracleStep('set_state', l2.entity_id, {'include_power': True, 'power': pwr}), OracleStep('stop'))
        exp = {l2.entity_id: {'state': pwr}}
        max_gets = 0

    return OracleEpisode(
        family='continuation',
        home=home,
        scenario=SimScenario(
            command=_maybe_augment_utterance(rng, cmd, allow_wrappers=False),
            initial_states=home.initial_states,
            expected_states=exp,
            expected_spoken_substrings=spoken,
            expect_silent=expect_silent,
            max_get_states=max_gets,
            history=history,
            forecasts=home.forecasts,
        ),
        oracle_steps=steps,
    )


def _ep_error_recovery(rng: random.Random, home: HouseCatalogHome) -> OracleEpisode:
    """Simulated hardware/service fault recovery (low-water humidifier, unmapped vacuum room, or light write error)."""
    cat = home.catalog
    fault_kind = rng.choices(['low_water', 'unmapped_room', 'light_fault'], weights=[0.50, 0.30, 0.20], k=1)[0]

    if fault_kind == 'low_water':
        hum = cat.humidifiers[0]
        val = rng.choice([50, 55, 60])
        name = pick_entity_name(rng, hum.entity_id, hum.friendly_name)
        cmd = f'set {maybe_article(rng, name)} to {val} percent'
        history = _attach_random_history(rng, home, exclude_entity_ids=(hum.entity_id,))
        return OracleEpisode(
            family='error_recovery',
            home=home,
            scenario=SimScenario(
                command=_maybe_augment_utterance(rng, cmd),
                initial_states=home.initial_states,
                expected_states={},
                expected_spoken_substrings=('low on water',),
                faults={(hum.entity_id, 'set_humidity'): 'Water lock error - Humidifier water lacks'},
                history=history,
                forecasts=home.forecasts,
            ),
            oracle_steps=(
                OracleStep('set_state', hum.entity_id, {'include_humidity': True, 'humidity': str(val)}),
                OracleStep('stop'),
            ),
        )

    if fault_kind == 'unmapped_room':
        vac_id, vfriendly = home.vacuum_spec
        vname = pick_entity_name(rng, vac_id, vfriendly)
        valid_areas = {'living_room', 'kitchen', 'dining_room', 'hallway'}
        unmapped_candidates = [aid for aid in cat.area_names if aid not in valid_areas] or list(cat.area_names)
        unmapped_aid = rng.choice(unmapped_candidates)
        rname = pick_area_name(rng, unmapped_aid, cat.area_names[unmapped_aid])
        cmd = f'have {vname} vacuum the {rname}'
        history = _attach_random_history(rng, home, exclude_entity_ids=(vac_id,))
        return OracleEpisode(
            family='error_recovery',
            home=home,
            scenario=SimScenario(
                command=_maybe_augment_utterance(rng, cmd),
                initial_states=home.initial_states,
                expected_states={},
                expect_silent=False,
                expected_spoken_substrings=(),
                valid_vacuum_areas=valid_areas,
                history=history,
                forecasts=home.forecasts,
            ),
            oracle_steps=(
                OracleStep('set_state', vac_id, {'command': 'clean', 'include_rooms': True, f'rooms_{unmapped_aid}': True}),
                OracleStep('stop'),
            ),
        )

    spec = rng.choice(cat.single_lights)
    name = _light_ref(rng, spec, cat)
    cmd = f'turn on {maybe_article(rng, name)}'
    history = _attach_random_history(rng, home, exclude_entity_ids=(spec.entity_id,))
    return OracleEpisode(
        family='error_recovery',
        home=home,
        scenario=SimScenario(
            command=_maybe_augment_utterance(rng, cmd),
            initial_states=home.initial_states,
            expected_states={},
            expect_silent=False,
            expected_spoken_substrings=(),
            faults={(spec.entity_id, 'turn_on'): 'Device unavailable'},
            history=history,
            forecasts=home.forecasts,
        ),
        oracle_steps=(
            OracleStep('set_state', spec.entity_id, {'include_power': True, 'power': 'on'}),
            OracleStep('stop'),
        ),
    )


# ---------------------------------------------------------------------------
# Disjoint Train / Validation / Test Media Query Pools (Zero Leakage on Proper Nouns)
# ---------------------------------------------------------------------------

_TRAIN_MUSIC_ARTISTS: tuple[str, ...] = (
    'Taylor Swift', 'Daft Punk', 'The Weeknd', 'Kendrick Lamar', 'Coldplay',
    'Radiohead', 'Billie Eilish', 'Tame Impala', 'Fleetwood Mac', 'Frank Ocean',
    'Arctic Monkeys', 'Bruno Mars', 'SZA', 'Hans Zimmer', 'Khruangbin',
    'Fred again', 'Twenty One Pilots', 'Pink Floyd', 'Miles Davis', 'Adele',
    'Drake', 'Post Malone', 'Olivia Rodrigo', 'Sabrina Carpenter', 'Charli XCX',
    'Bad Bunny', 'Linkin Park', 'Nirvana', 'Beyonce', 'Rihanna',
    'Eminem', 'Ed Sheeran', 'John Mayer', 'Norah Jones', 'Bon Iver',
    'Lana Del Rey', 'Gorillaz', 'Muse', 'Imagine Dragons', 'Maroon 5',
    'Denzel Curry', 'Mac Miller', 'Tyler the Creator', 'Kaytranada', 'Disclosure',
    'ODESZA', 'Rufus Du Sol', 'Jamie xx', 'Parcels', 'Jungle',
    'Glass Animals', 'Vampire Weekend', 'The Strokes', 'Phoebe Bridgers', 'Mitski',
    'Lorde', 'Hozier', 'Noah Kahan', 'Zach Bryan', 'Chris Stapleton',
    'John Coltrane', 'Nina Simone', 'Stevie Wonder', 'Marvin Gaye', 'Prince',
    'David Bowie', 'Queen', 'The Beatles', 'Metallica', 'AC DC',
)

_VAL_MUSIC_ARTISTS: tuple[str, ...] = (
    'Dua Lipa', 'Chappell Roan', 'Anderson Paak', 'Childish Gambino', 'Massive Attack',
    'Portishead', 'Thundercat', 'Four Tet', 'Caribou', 'Floating Points',
    'Bicep', 'Justice', 'Phoenix', 'Foals', 'Arcade Fire',
    'Beach House', 'Cigarettes After Sex', 'Dominic Fike', 'Steve Lacy', 'Clairo',
    'Faye Webster', 'Gracie Abrams', 'Benson Boone', 'Teddy Swims', 'Sturgill Simpson',
    'Bill Evans', 'Herbie Hancock', 'Aretha Franklin', 'Led Zeppelin', 'Depeche Mode',
)

_TEST_MUSIC_ARTISTS: tuple[str, ...] = (
    'Kanye West', 'Sufjan Stevens', 'Thom Yorke', 'James Blake', 'Jamie Cullum',
    'Carly Rae Jepsen', 'Haim', 'Vince Staples', 'Earth Wind and Fire', 'Talking Heads',
    'The Cure', 'The Smiths', 'New Order', 'Deftones', 'System of a Down',
    'Foo Fighters', 'Pearl Jam', 'Soundgarden', 'Alice in Chains', 'Rage Against the Machine',
    'Nas', 'Wu Tang Clan', 'A Tribe Called Quest', 'OutKast', 'Erykah Badu',
    'D Angelo', 'Alicia Keys', 'Amy Winehouse', 'Sampha', 'Solange',
)

_TRAIN_MUSIC_TRACKS: tuple[str, ...] = (
    'Bohemian Rhapsody', 'Blinding Lights', 'Midnight City', 'Dreams', 'Hotel California',
    'Stairway to Heaven', 'Smells Like Teen Spirit', 'Get Lucky', 'Redbone', 'Kill Bill',
    'Flowers', 'Anti-Hero', 'Lose Yourself', 'In the End', 'Take on Me',
    'Mr Brightside', 'Back in Black', 'Come Together', 'Enter Sandman', 'Clair de Lune',
    'Fly Me to the Moon', 'September', 'Superstition', 'Purple Rain', 'Space Oddity',
    'Karma Police', 'Let It Happen', 'Pink and White', '505', 'Running Up That Hill',
    'Smalltown Boy', 'Every Breath You Take', 'Sweet Child o Mine', 'Nothing Else Matters',
    'Around the World', 'Harder Better Faster Stronger', 'Good Days', 'Money Trees',
)

_VAL_MUSIC_TRACKS: tuple[str, ...] = (
    'Levitating', 'Houdini', 'Physical', 'Good Luck Babe', 'Pink Pony Club',
    'Teardrop', 'Safe and Sound', 'Electric Feel', 'Pumped Up Kicks', 'Take Five',
    'So What', 'Watermelon Man', 'Chameleon', 'Kashmir', 'Black Dog',
    'Enjoy the Silence', 'Personal Jesus', 'Bad Habit', 'Dark Red', 'Space Song',
    'Apocalypse', 'Sunday Morning', 'One More Time', 'Feel Good Inc',
)

_TEST_MUSIC_TRACKS: tuple[str, ...] = (
    'Nights', 'Dreams Tonite', 'Myth', 'Everything In Its Right Place', 'Paranoid Android',
    'Virtual Insanity', 'Golden Hour', 'Nude', 'Reckoner', 'Motion Picture Soundtrack',
    'Pyramids', 'Thinkin Bout You', 'Chanel', 'Hyperballad', 'Army of Me',
    'Bachelorette', 'Glory Box', 'Sour Times', 'Roads', 'Faint',
    'Digital Bath', 'Breathe Me', 'Hide and Seek', 'Skinny Love',
)

_TRAIN_PLAYLIST_MOODS: tuple[str, ...] = (
    'chill', 'lofi', 'workout', 'morning', 'late night', 'focus', 'acoustic',
    'indie', 'jazz', 'classical', 'synthwave', 'ambient', 'deep house',
    '90s', '80s', 'dinner', 'cooking', 'road trip', 'coffee shop', 'instrumental',
)
_VAL_PLAYLIST_MOODS: tuple[str, ...] = (
    'rainy day', 'study', 'gym', 'sunset', 'downtempo', 'bossa nova',
    'soul', 'funk', 'sunday', 'meditation',
)
_TEST_PLAYLIST_MOODS: tuple[str, ...] = (
    'acoustic chill', 'deep focus', 'night drive', 'retro', 'vaporwave',
    'jazz hop', 'morning coffee', 'chillstep', 'shoegaze', 'post rock',
)
_PLAYLIST_NOUNS: tuple[str, ...] = (
    'beats', 'music', 'playlist', 'mix', 'vibes', 'radio', 'hits', 'songs', 'jazz', 'essentials',
)

_TRAIN_YOUTUBE_QUERIES: tuple[str, ...] = (
    'Huberman Lab', 'Lex Fridman podcast', 'Joe Rogan Experience', 'Acquired podcast',
    'Hard Fork podcast', 'Darknet Diaries', '99 Percent Invisible', 'Radiolab',
    'Freakonomics Radio', 'This American Life', 'The Daily', 'Diary of a CEO',
    'SmartLess', 'Stuff You Should Know', 'MKBHD', 'Veritasium', '3Blue1Brown',
    'Fireship', 'Linus Tech Tips', 'Kurzgesagt', 'Babish Culinary Universe',
    'Ethan Chlebowski', 'Smarter Every Day', 'Mark Rober', 'Wendover Productions',
    'Real Engineering', 'Technology Connections', 'Dave2D', 'Mrwhosetheboss',
    'Computerphile', 'Numberphile', 'Two Minute Papers', 'Andrej Karpathy',
    'how to make sourdough bread', 'homemade ramen recipe', 'best espresso machine 2026',
    'home assistant dashboard tutorial', 'python asyncio explained', 'transformer architecture explained',
    'formula 1 highlights', 'nba highlights', 'champions league highlights',
    'piano jazz for working', '4k nature documentary', 'tokyo walking tour 4k',
    'swiss alps drone footage', 'stand up comedy', 'how to sharpen kitchen knives',
    'cast iron seasoning guide', 'stretching routine 15 minutes', 'full body kettlebell workout',
    'guitar lesson for beginners', 'sourdough starter troubleshooting', 'espresso dialing in guide',
    'indoor plant care tips', 'modernbert explained', 'linux systemd tutorial',
    'docker compose networking', 'pasta carbonara recipe', 'best headphones 2026',
)

_VAL_YOUTUBE_QUERIES: tuple[str, ...] = (
    'all in podcast', 'All-In Podcast', 'BG2 podcast', 'Dwarkesh Podcast',
    'My First Million', 'Waveform podcast', 'Decoder podcast', 'Pivot podcast',
    'Search Engine podcast', 'Planet Money', 'No Such Thing as a Fish',
    'Practical Engineering', 'Branch Education', 'Asianometry', 'Adam Ragusea',
    'Brian Lagerstrom', 'James Hoffmann', 'Lance Hedrick',
    'how to poach an egg', 'neapolitan pizza dough recipe', 'macbook pro review',
    'rocm pytorch setup', 'premier league highlights', 'nfl highlights',
    'kyoto rain ambience', 'ambient study music', 'morning mobility routine',
    'pour over coffee technique', 'home studio lighting guide', 'french omelette tutorial',
)

_TEST_YOUTUBE_QUERIES: tuple[str, ...] = (
    'Hardcore History', 'Sean Carroll Mindscape', 'The Ezra Klein Show', 'Plain English podcast',
    'The Vergecast', 'TechLinked', 'ElectroBOOM', 'Simone Giertz', 'NileRed', 'Steve Mould',
    'Tom Scott', 'Scott Manley', 'Applied Science', 'Ben Eater', 'Sebastian Lague',
    'Welch Labs', 'Jeff Geerling', 'ServeTheHome', 'Craft Computing', 'how to make croissants',
    'woodworking joinery basics', 'astrophotography for beginners', 'mechanical watch movement explained',
    'japanese knife sharpening guide', 'espresso latte art tutorial', 'guitar fingerpicking lesson',
    'home server rack build', '3d printing calibration guide', 'solar inverter setup guide',
    'calisthenics beginner routine',
)

_TRAIN_YT_TOPICS: tuple[str, ...] = (
    'espresso', 'sourdough', 'home assistant', 'python', 'rust', 'kubernetes',
    'Formula 1', 'tennis', 'golf', 'chess', 'baking', 'woodworking',
    'OLED TV', 'mechanical keyboard', 'cycling', 'running', 'photography', 'astronomy',
)
_VAL_YT_TOPICS: tuple[str, ...] = (
    'matcha', 'ramen', 'zigbee', 'typescript', 'basketball', 'skiing',
    'projector', 'speaker', 'camping', 'sailing',
)
_TEST_YT_TOPICS: tuple[str, ...] = (
    'woodturning', 'fpv drone', 'homelab', 'synth', 'ceramics',
    'origami', 'calligraphy', 'bouldering', 'pickleball', 'badminton',
)
_YT_SUFFIXES: tuple[str, ...] = (
    'review', 'tutorial', 'highlights', 'podcast', 'interview',
    'documentary', 'guide', 'explained', 'tips', 'live',
)


_MEDIA_POOLS: dict[str, dict[str, tuple[str, ...]]] = {
    'train': {
        'artists': _TRAIN_MUSIC_ARTISTS,
        'tracks': _TRAIN_MUSIC_TRACKS,
        'moods': _TRAIN_PLAYLIST_MOODS,
        'yt_queries': _TRAIN_YOUTUBE_QUERIES,
        'yt_topics': _TRAIN_YT_TOPICS,
    },
    'val': {
        'artists': _VAL_MUSIC_ARTISTS,
        'tracks': _VAL_MUSIC_TRACKS,
        'moods': _VAL_PLAYLIST_MOODS,
        'yt_queries': _VAL_YOUTUBE_QUERIES,
        'yt_topics': _VAL_YT_TOPICS,
    },
    'test': {
        'artists': _TEST_MUSIC_ARTISTS,
        'tracks': _TEST_MUSIC_TRACKS,
        'moods': _TEST_PLAYLIST_MOODS,
        'yt_queries': _TEST_YOUTUBE_QUERIES,
        'yt_topics': _TEST_YT_TOPICS,
    },
}


def _sample_media_query(rng: random.Random, *, kind: str, media_split: str = 'train') -> str:
    """Sample a diverse music or YouTube query string from strictly disjoint train/val/test pools."""
    if media_split not in _MEDIA_POOLS:
        raise ValueError(f"media_split must be one of {tuple(_MEDIA_POOLS)}, got {media_split!r}")
    pool = _MEDIA_POOLS[media_split]
    artists = pool['artists']
    if kind == 'music':
        tracks = pool['tracks']
        moods = pool['moods']
        roll = rng.random()
        if roll < 0.44:
            q = rng.choice(artists)
        elif roll < 0.70:
            q = rng.choice(tracks)
        elif roll < 0.84:
            q = f'{rng.choice(tracks)} by {rng.choice(artists)}'
        elif roll < 0.95:
            q = f'{rng.choice(moods)} {rng.choice(_PLAYLIST_NOUNS)}'
        else:
            q = f'{rng.choice(artists)} {rng.choice(("essentials", "top songs", "radio", "live", "remix"))}'
    else:
        queries = pool['yt_queries']
        topics = pool['yt_topics']
        roll = rng.random()
        if roll < 0.68:
            q = rng.choice(queries)
        elif roll < 0.88:
            q = f'{rng.choice(topics)} {rng.choice(_YT_SUFFIXES)}'
        else:
            q = f'{rng.choice(artists)} {rng.choice(("live", "concert", "music video", "interview", "tiny desk"))}'

    # Mix natural casing (STT often emits all-lowercase for proper nouns and podcast names).
    if rng.random() < 0.35:
        q = q.lower()
    return q


def _augment_preserving_span(
    rng: random.Random,
    cmd: str,
    raw_query: str,
    *,
    allow_wrappers: bool = True,
    respect_context: bool = True,
) -> tuple[str, str]:
    """Apply realistic voice/STT augmentation while keeping `raw_query` intact as an exact substring."""
    if respect_context and not _SIM_AUGMENT_ENABLED.get():
        return cmd, raw_query
    aug = augment_utterance(rng, cmd, allow_grammar_noise=False, allow_wrappers=allow_wrappers)
    low_aug = aug.lower()
    low_q = raw_query.lower()
    idx = low_aug.find(low_q)
    if idx >= 0:
        return aug, aug[idx : idx + len(raw_query)]
    return cmd, raw_query


def _ep_media_query(
    rng: random.Random,
    home: HouseCatalogHome,
    *,
    media_split: str = 'train',
) -> OracleEpisode:
    """Family 14: Open-ended media play & search commands with extractive `media_query` spans."""
    cat = home.catalog
    spec = cat.entity_spec('media_player.tv') or cat.media_players[0]
    eid = spec.entity_id
    ma_target_id = spec.ma_entity_id or eid
    vol_target_id = spec.volume_entity_id or eid
    name = pick_entity_name(rng, eid, spec.friendly_name, area_id=spec.area_id, area_name=cat.area_names.get(spec.area_id or ''))
    art = maybe_article(rng, name)

    # Balance across Spotify play, YouTube search, app-less play, YouTube play, Spotify search, and compound chains.
    mode = rng.choices(
        ['spotify_play', 'youtube_search', 'default_play', 'youtube_play', 'spotify_search', 'default_search', 'compound_media'],
        weights=[0.30, 0.26, 0.14, 0.10, 0.07, 0.03, 0.10],
        k=1,
    )[0]

    if mode == 'compound_media':
        sub = rng.choice(['light_and_spotify', 'light_and_youtube', 'tv_on_and_spotify', 'spotify_and_vol'])
        if sub == 'light_and_spotify':
            lsp = rng.choice(cat.single_lights)
            ln = _light_ref(rng, lsp, cat)
            l_val = rng.choice(['on', 'off'])
            l_verb = rng.choice(ON_VERBS if l_val == 'on' else OFF_VERBS)
            q = _sample_media_query(rng, kind='music', media_split=media_split)
            joiner = rng.choice(COMPOUND_JOINERS)
            raw_cmd = f'{l_verb} {maybe_article(rng, ln)} {joiner} play {q} on Spotify'
            aug_cmd, exact_q = _augment_preserving_span(rng, raw_cmd, q)
            history = _attach_random_history(rng, home, exclude_entity_ids=(lsp.entity_id, eid, ma_target_id))
            return OracleEpisode(
                family='media_query',
                home=home,
                scenario=SimScenario(
                    command=aug_cmd,
                    initial_states=home.initial_states,
                    expected_states={
                        lsp.entity_id: {'state': l_val},
                        ma_target_id: {'state': 'playing', 'attributes': {'media_content_id': exact_q}},
                    },
                    expect_silent=True,
                    max_get_states=0,
                    history=history,
                    forecasts=home.forecasts,
                ),
                oracle_steps=(
                    OracleStep('set_state', lsp.entity_id, {'include_power': True, 'power': l_val}),
                    OracleStep('set_state', eid, {
                        'include_app': True, 'app': SPOTIFY_APP_URL,
                        'include_media_action': True, 'media_action': 'play',
                        'include_media_query': True, 'media_query': exact_q,
                    }),
                    OracleStep('stop'),
                ),
            )
        if sub == 'light_and_youtube':
            lsp = rng.choice(cat.single_lights)
            ln = _light_ref(rng, lsp, cat)
            q = _sample_media_query(rng, kind='youtube', media_split=media_split)
            joiner = rng.choice(COMPOUND_JOINERS)
            raw_cmd = f'turn off {maybe_article(rng, ln)} {joiner} search {q} on YouTube'
            aug_cmd, exact_q = _augment_preserving_span(rng, raw_cmd, q)
            history = _attach_random_history(rng, home, exclude_entity_ids=(lsp.entity_id, eid))
            return OracleEpisode(
                family='media_query',
                home=home,
                scenario=SimScenario(
                    command=aug_cmd,
                    initial_states=home.initial_states,
                    expected_states={
                        lsp.entity_id: {'state': 'off'},
                        eid: {'state': 'playing', 'attributes': {'app_name': 'YouTube', 'media_search_query': exact_q}},
                    },
                    expect_silent=True,
                    max_get_states=0,
                    history=history,
                    forecasts=home.forecasts,
                ),
                oracle_steps=(
                    OracleStep('set_state', lsp.entity_id, {'include_power': True, 'power': 'off'}),
                    OracleStep('set_state', eid, {
                        'include_app': True, 'app': YOUTUBE_APP_URL,
                        'include_media_action': True, 'media_action': 'search',
                        'include_media_query': True, 'media_query': exact_q,
                    }),
                    OracleStep('stop'),
                ),
            )
        if sub == 'tv_on_and_spotify':
            home.initial_states[eid]['state'] = 'off'
            q = _sample_media_query(rng, kind='music', media_split=media_split)
            raw_cmd = f'turn on {art} and play {q} on Spotify'
            aug_cmd, exact_q = _augment_preserving_span(rng, raw_cmd, q)
            history = _attach_random_history(rng, home, exclude_entity_ids=(eid, ma_target_id))
            return OracleEpisode(
                family='media_query',
                home=home,
                scenario=SimScenario(
                    command=aug_cmd,
                    initial_states=home.initial_states,
                    expected_states={
                        eid: {'state': 'idle'},
                        ma_target_id: {'state': 'playing', 'attributes': {'media_content_id': exact_q}},
                    },
                    expect_silent=True,
                    max_get_states=0,
                    history=history,
                    forecasts=home.forecasts,
                ),
                oracle_steps=(
                    OracleStep('set_state', eid, {
                        'include_power': True, 'power': 'on',
                        'include_app': True, 'app': SPOTIFY_APP_URL,
                        'include_media_action': True, 'media_action': 'play',
                        'include_media_query': True, 'media_query': exact_q,
                    }),
                    OracleStep('stop'),
                ),
            )
        # spotify_and_vol: play on Spotify and set explicit TV volume in one set_state step.
        vol = rng.choice([20, 30, 40, 50, 60])
        pct = format_percent(rng, vol)
        q = _sample_media_query(rng, kind='music', media_split=media_split)
        raw_cmd = f'play {q} on Spotify and set {art} volume to {pct}'
        aug_cmd, exact_q = _augment_preserving_span(rng, raw_cmd, q)
        history = _attach_random_history(rng, home, exclude_entity_ids=(eid, ma_target_id, vol_target_id))
        return OracleEpisode(
            family='media_query',
            home=home,
            scenario=SimScenario(
                command=aug_cmd,
                initial_states=home.initial_states,
                expected_states={
                    ma_target_id: {'state': 'playing', 'attributes': {'media_content_id': exact_q}},
                    vol_target_id: {'attributes': {'volume_level': vol / 100}},
                },
                expect_silent=True,
                max_get_states=0,
                history=history,
                forecasts=home.forecasts,
            ),
            oracle_steps=(
                OracleStep('set_state', eid, {
                    'include_app': True, 'app': SPOTIFY_APP_URL,
                    'include_media_action': True, 'media_action': 'play',
                    'include_media_query': True, 'media_query': exact_q,
                    'include_volume': True, 'volume': str(vol),
                }),
                OracleStep('stop'),
            ),
        )

    if mode == 'spotify_play':
        q = _sample_media_query(rng, kind='music', media_split=media_split)
        raw_cmd = rng.choice((
            f'play {q} on Spotify',
            f'play {q} on Spotify on {art}',
            f'put on {q} on Spotify',
            f'put {q} on Spotify',
            f'listen to {q} on Spotify',
            f'play some {q} on Spotify',
            f'Spotify play {q}',
            f'on Spotify play {q}',
            f'play {q} on {art} on Spotify',
            f'play {q} with Spotify',
        ))
        aug_cmd, exact_q = _augment_preserving_span(rng, raw_cmd, q)
        targets = {
            'include_app': True, 'app': SPOTIFY_APP_URL,
            'include_media_action': True, 'media_action': 'play',
            'include_media_query': True, 'media_query': exact_q,
        }
        exp = {ma_target_id: {'state': 'playing', 'attributes': {'media_content_id': exact_q}}}
        excl = (eid, ma_target_id)
    elif mode == 'default_play':
        q = _sample_media_query(rng, kind='music', media_split=media_split)
        raw_cmd = rng.choice((
            f'play {q}',
            f'play {q} on {art}',
            f'put on {q}',
            f'put on {q} on {art}',
            f'play some {q}',
            f'listen to {q}',
        ))
        aug_cmd, exact_q = _augment_preserving_span(rng, raw_cmd, q)
        targets = {
            'include_media_action': True, 'media_action': 'play',
            'include_media_query': True, 'media_query': exact_q,
        }
        exp = {ma_target_id: {'state': 'playing', 'attributes': {'media_content_id': exact_q}}}
        excl = (eid, ma_target_id)
    elif mode == 'youtube_search':
        q = _sample_media_query(rng, kind='youtube', media_split=media_split)
        raw_cmd = rng.choice((
            f'search {q} on YouTube',
            f'search for {q} on YouTube',
            f'look up {q} on YouTube',
            f'find {q} on YouTube',
            f'YouTube search {q}',
            f'YouTube search for {q}',
            f'on YouTube search {q}',
            f'on YouTube search for {q}',
            f'search {q} on YouTube on {art}',
            f'search for {q} on YouTube on {art}',
            f'pull up {q} on YouTube',
            f'show me {q} on YouTube',
        ))
        aug_cmd, exact_q = _augment_preserving_span(rng, raw_cmd, q)
        targets = {
            'include_app': True, 'app': YOUTUBE_APP_URL,
            'include_media_action': True, 'media_action': 'search',
            'include_media_query': True, 'media_query': exact_q,
        }
        exp = {eid: {'state': 'playing', 'attributes': {'app_name': 'YouTube', 'media_search_query': exact_q}}}
        excl = (eid,)
    elif mode == 'youtube_play':
        q = _sample_media_query(rng, kind='youtube', media_split=media_split)
        raw_cmd = rng.choice((
            f'play {q} on YouTube',
            f'watch {q} on YouTube',
            f'put on {q} on YouTube',
            f'play {q} on YouTube on {art}',
            f'on YouTube play {q}',
        ))
        aug_cmd, exact_q = _augment_preserving_span(rng, raw_cmd, q)
        targets = {
            'include_app': True, 'app': YOUTUBE_APP_URL,
            'include_media_action': True, 'media_action': 'play',
            'include_media_query': True, 'media_query': exact_q,
        }
        exp = {eid: {'state': 'playing', 'attributes': {'app_name': 'YouTube', 'media_search_query': exact_q}}}
        excl = (eid,)
    elif mode == 'spotify_search':
        q = _sample_media_query(rng, kind='music', media_split=media_split)
        raw_cmd = rng.choice((
            f'search {q} on Spotify',
            f'search for {q} on Spotify',
            f'look up {q} on Spotify',
            f'find {q} on Spotify',
            f'Spotify search {q}',
            f'search {q} on Spotify on {art}',
        ))
        aug_cmd, exact_q = _augment_preserving_span(rng, raw_cmd, q)
        targets = {
            'include_app': True, 'app': SPOTIFY_APP_URL,
            'include_media_action': True, 'media_action': 'search',
            'include_media_query': True, 'media_query': exact_q,
        }
        exp = {eid: {'state': 'playing', 'attributes': {'app_name': 'Spotify', 'media_search_query': exact_q}}}
        excl = (eid,)
    else:
        # default_search: app omitted -> YouTube search on TV.
        q = _sample_media_query(rng, kind='youtube', media_split=media_split)
        raw_cmd = rng.choice((
            f'search {q} on {art}',
            f'search for {q} on {art}',
            f'look up {q} on {art}',
        ))
        aug_cmd, exact_q = _augment_preserving_span(rng, raw_cmd, q)
        targets = {
            'include_media_action': True, 'media_action': 'search',
            'include_media_query': True, 'media_query': exact_q,
        }
        exp = {eid: {'state': 'playing', 'attributes': {'app_name': 'YouTube', 'media_search_query': exact_q}}}
        excl = (eid,)

    history = _attach_random_history(rng, home, exclude_entity_ids=excl)
    return OracleEpisode(
        family='media_query',
        home=home,
        scenario=SimScenario(
            command=aug_cmd,
            initial_states=home.initial_states,
            expected_states=exp,
            expect_silent=True,
            max_get_states=0,
            history=history,
            forecasts=home.forecasts,
        ),
        oracle_steps=(OracleStep('set_state', eid, targets), OracleStep('stop')),
    )


# Calibrated family weights: boosted on high-cardinality/state-dependent SetState families
# and open-ended media play/search spans while keeping ~9% pronoun/anaphora continuations.
_FAMILY_WEIGHTS: tuple[tuple[Callable[..., OracleEpisode], float], ...] = (
    (_ep_direct_light, 0.095),
    (_ep_direct_other_device, 0.135),
    (_ep_direct_camera, 0.025),
    (_ep_media_query, 0.110),
    (_ep_relative_get_then_set, 0.110),
    (_ep_speak_state_deterministic, 0.095),
    (_ep_camera_status, 0.015),
    (_ep_camera_disambiguation, 0.020),
    (lambda r, h: _ep_conditional(r, h, truth=True), 0.040),
    (lambda r, h: _ep_conditional(r, h, truth=False), 0.030),
    (_ep_cross_entity_match, 0.055),
    (_ep_multi_entity_compound, 0.045),
    (_ep_camera_compound, 0.015),
    (_ep_mixed_speak_and_set, 0.045),
    (_ep_area_filter_action, 0.020),
    (_ep_weather_synthesis_answer, 0.040),
    (_ep_multi_clause_continuation, 0.090),
    (_ep_error_recovery, 0.015),
)


# ---------------------------------------------------------------------------
# Episode Sampling, Oracle Rollout, Materialization, Caching & Verification
# ---------------------------------------------------------------------------


def sample_episodes(
    n: int,
    *,
    seed: int = 42,
    catalog: HouseCatalog | None = None,
    media_split: str = 'train',
    augment: bool = True,
) -> list[OracleEpisode]:
    """Generate `n` exact-house oracle episodes covering all 14 smart-home task families."""
    if media_split not in _MEDIA_POOLS:
        raise ValueError(f"media_split must be one of {tuple(_MEDIA_POOLS)}, got {media_split!r}")
    cat = catalog or load_house_catalog()
    rng = random.Random(seed)
    builders = [fn for fn, _ in _FAMILY_WEIGHTS]
    weights = [w for _, w in _FAMILY_WEIGHTS]
    episodes: list[OracleEpisode] = []
    token = _SIM_AUGMENT_ENABLED.set(bool(augment))
    try:
        for _ in range(n):
            home = sample_house_episode_state(cat, rng)
            builder = rng.choices(builders, weights=weights, k=1)[0]
            if builder is _ep_media_query:
                ep = _ep_media_query(rng, home, media_split=media_split)
            else:
                ep = builder(rng, home)
            domain, pattern = categorize_episode(
                ep.scenario.command,
                history=ep.scenario.history,
                oracle_steps=ep.oracle_steps,
                expected_states=ep.scenario.expected_states,
                family=ep.family,
            )
            episodes.append(
                replace(
                    ep,
                    domain=domain,
                    pattern=pattern,
                    source='sim',
                    cluster_key=fuzzy_canonical_command(ep.scenario.command),
                )
            )
    finally:
        _SIM_AUGMENT_ENABLED.reset(token)
    return episodes


def augment_oracle_episode(
    rng: random.Random,
    ep: OracleEpisode,
    *,
    source: str | None = None,
    split: str | None = None,
    family: str | None = None,
    allow_grammar_noise: bool = True,
    allow_wrappers: bool = True,
    attach_history: bool = True,
    extra_stt_confusions: Mapping[str, Sequence[str]] | None = None,
) -> OracleEpisode:
    """Apply voice/STT augmentation and non-colliding prior history while preserving media spans and metadata."""
    # Check for extractive `media_query` span in oracle_steps so proper nouns are never corrupted.
    raw_query: str | None = None
    for st in ep.oracle_steps:
        if isinstance(st.property_targets, Mapping) and st.property_targets.get('media_query'):
            raw_query = str(st.property_targets['media_query'])
            break

    eff_wrappers = bool(allow_wrappers and ep.family != 'continuation')
    eff_steps = ep.oracle_steps
    eff_expected = ep.scenario.expected_states

    if raw_query:
        aug_cmd, exact_q = _augment_preserving_span(
            rng,
            ep.scenario.command,
            raw_query,
            allow_wrappers=eff_wrappers,
            respect_context=False,
        )
        if exact_q != raw_query:
            updated_steps: list[OracleStep] = []
            for st in ep.oracle_steps:
                if isinstance(st.property_targets, Mapping) and 'media_query' in st.property_targets:
                    pt = dict(st.property_targets)
                    pt['media_query'] = exact_q
                    updated_steps.append(OracleStep(op=st.op, entity_id=st.entity_id, property_targets=pt))
                else:
                    updated_steps.append(st)
            eff_steps = tuple(updated_steps)
            eff_expected = deepcopy(dict(ep.scenario.expected_states))
            for st_val in eff_expected.values():
                if isinstance(st_val, dict):
                    attrs = st_val.get('attributes')
                    if isinstance(attrs, dict):
                        if attrs.get('media_content_id') == raw_query:
                            attrs['media_content_id'] = exact_q
                        if attrs.get('media_search_query') == raw_query:
                            attrs['media_search_query'] = exact_q
    else:
        is_q = any(st.op in ('speak_state', 'answer') for st in ep.oracle_steps)
        eff_grammar = bool(allow_grammar_noise and ep.family not in ('continuation', 'real_log', 'real_log_aug', 'media_query'))
        aug_cmd = augment_utterance(
            rng,
            ep.scenario.command,
            is_question=is_q,
            allow_grammar_noise=eff_grammar,
            allow_wrappers=eff_wrappers,
            extra_stt_confusions=extra_stt_confusions,
        )

    hist = ep.scenario.history
    if attach_history and not hist:
        exclude_eids: set[str] = set()
        exclude_areas: set[str] = set()
        for st in eff_steps:
            if not st.entity_id:
                continue
            exclude_eids.add(st.entity_id)
            if st.entity_id in ep.home.area_names:
                exclude_areas.add(st.entity_id)
            spec = ep.home.catalog.entity_spec(st.entity_id)
            if spec is not None:
                if spec.area_id:
                    exclude_areas.add(spec.area_id)
                for member_id in spec.members:
                    exclude_eids.add(member_id)
        hist = sample_prior_history(
            rng,
            light_specs=ep.home.light_specs,
            area_names=ep.home.area_names,
            scene_specs=ep.home.scene_specs,
            humidifier_specs=ep.home.humidifier_specs,
            media_specs=ep.home.media_specs,
            vacuum_spec=ep.home.vacuum_spec,
            exclude_entity_ids=exclude_eids,
            exclude_area_ids=exclude_areas,
        )

    scen = replace(
        ep.scenario,
        command=aug_cmd,
        expected_states=eff_expected,
        history=hist,
    )
    domain, pattern = (ep.domain, ep.pattern) if (ep.domain and ep.pattern) else categorize_episode(
        aug_cmd,
        history=hist,
        oracle_steps=eff_steps,
        expected_states=eff_expected,
        family=family or ep.family,
    )
    return replace(
        ep,
        family=family if family is not None else ep.family,
        scenario=scen,
        oracle_steps=eff_steps,
        domain=domain,
        pattern=pattern,
        source=source if source is not None else ep.source,
        split=split if split is not None else ep.split,
        cluster_key=ep.cluster_key or fuzzy_canonical_command(aug_cmd),
    )


async def roll_oracle_episode(
    episode: OracleEpisode,
    *,
    context_mode: str = DEFAULT_CONTEXT_MODE,
    entity_texts: Mapping[str, str] | None = None,
    _base_candidates: tuple[EntityCandidate, ...] | None = None,
) -> tuple[list[StepperExample], list[SetStateExample], list[SpeakStateExample]]:
    """Execute `episode.oracle_steps` inside `SimulatedHATools` and harvest specialist examples."""
    mode = normalize_context_mode(context_mode)
    sim = SimulatedHATools(
        episode.scenario.initial_states,
        episode.scenario.forecasts,
        faults=episode.scenario.faults,
        valid_vacuum_areas=episode.scenario.valid_vacuum_areas,
    )
    entities = episode.home.build_entities(sim)
    if _base_candidates is None:
        ent_texts = (
            dict(entity_texts)
            if entity_texts is not None
            else format_agentic_entity_texts(entities, episode.home.area_names, context_mode=mode)
        )
        base_candidates = tuple(build_agentic_candidates(entities, ent_texts, set()))
    else:
        base_candidates = _base_candidates

    trace_lines: list[str] = []
    state_cache: dict[str, EntityData] = {}
    fresh_fetched: set[str] = set()
    stepper_examples: list[StepperExample] = []
    set_state_examples: list[SetStateExample] = []
    speak_state_examples: list[SpeakStateExample] = []

    from nano_voice_agent.runtime.types import Choice, ChoiceAnswer, NoulAnswer, SpanAnswer, SystemOneResponse

    try:
        for step in episode.oracle_steps:
            if not fresh_fetched:
                candidates = base_candidates
            else:
                candidates = tuple(
                    EntityCandidate(
                        entity_id=c.entity_id,
                        text=c.text,
                        can_get=c.entity_id not in fresh_fetched,
                        can_set=c.can_set,
                        can_speak=c.can_speak,
                    )
                    for c in base_candidates
                )
            context = format_agentic_context(
                episode.scenario.command,
                trace_lines,
                episode.scenario.history,
                context_mode=mode,
            )
            stepper_examples.append(
                StepperExample(
                    context=context,
                    candidates=candidates,
                    target_op=step.op,
                    target_entity_id=step.entity_id,
                    family=episode.family,
                    source=episode.source,
                )
            )

            if step.op in ('stop', 'answer'):
                break

            assert step.entity_id is not None
            entity = entities[step.entity_id]

            if step.op == 'get_state':
                data = await entity.fetch()
                state_cache[entity.id] = data
                fresh_fetched.add(entity.id)
                trace_lines.append(format_trace_line('get', entity.describe_compact(data), context_mode=mode))
            elif step.op == 'speak_state':
                speak_qs = entity.speak_questions()
                prop_ctx = format_agentic_context(
                    episode.scenario.command,
                    trace_lines,
                    episode.scenario.history,
                    prompt_suffix=speak_state_prompt_suffix(entity.friendly_name, context_mode=mode),
                    context_mode=mode,
                )
                speak_state_examples.append(
                    SpeakStateExample(
                        context=prop_ctx,
                        questions=speak_qs,
                        targets=dict(step.property_targets),
                        family=episode.family,
                        source=episode.source,
                    )
                )
                live_data = state_cache.get(entity.id)
                if live_data is None:
                    live_data = await entity.fetch()
                    state_cache[entity.id] = live_data
                    fresh_fetched.add(entity.id)
                selected_props = [
                    k.removeprefix('speak_')
                    for k, v in step.property_targets.items()
                    if k.startswith('speak_') and v
                ]
                sentence = entity.speak(selected_props, live_data).strip()
                trace_lines.append(format_trace_line('speak', sentence, context_mode=mode))
            elif step.op == 'set_state':
                cached_data = state_cache.get(entity.id)
                data_for_set = cached_data if cached_data is not None else entity.static_attrs
                questions = entity.questions(data_for_set)
                prop_ctx = format_agentic_context(
                    episode.scenario.command,
                    trace_lines,
                    episode.scenario.history,
                    prompt_suffix=set_state_prompt_suffix(entity.friendly_name, context_mode=mode),
                    context_mode=mode,
                )
                set_state_examples.append(
                    SetStateExample(
                        context=prop_ctx,
                        questions=questions,
                        targets=dict(step.property_targets),
                        family=episode.family,
                        source=episode.source,
                    )
                )

                # Decode oracle targets through real `Entity.parse()` + `Entity.write()`.
                qa: dict[str, Any] = {}
                for qname, qspec in questions.items():
                    if qspec['type'] == 'noul':
                        qa[qname] = NoulAnswer(1.0 if step.property_targets.get(qname) else 0.0)
                    elif qspec['type'] == 'span':
                        span_val = str(step.property_targets.get(qname, '') or '')
                        qa[qname] = SpanAnswer(text=span_val, confidence=1.0 if span_val else 0.0)
                    else:
                        chosen = str(step.property_targets.get(qname, ''))
                        qa[qname] = ChoiceAnswer([
                            Choice(name=opt, confidence=1.0 if opt == chosen else 0.0)
                            for opt in qspec['choices']
                        ])
                values = entity.parse(SystemOneResponse(qa), data_for_set)
                write_res: WriteResult = await entity.write(values, cached_data, allow_fetch=False)

                invalidate_entity_cache(entity, entities, state_cache, fresh_fetched)

                if not write_res.ok:
                    msg = write_res.speech or f'failed to update {entity.friendly_name}'
                    trace_lines.append(format_trace_line('error', msg, context_mode=mode))
                else:
                    body = _describe_delta_action(entity, values, cached_data, write_res)
                    trace_lines.append(format_trace_line('set', body, context_mode=mode))
    finally:
        # Cancel any in-memory timer tasks created during this simulation episode.
        if 'harness.timer' in entities:
            timers = entities['harness.timer']._timers
            while timers.cancel_next() is not None:
                pass

    return stepper_examples, set_state_examples, speak_state_examples


def materialize_dataset(
    episodes: Sequence[OracleEpisode],
    *,
    context_mode: str = DEFAULT_CONTEXT_MODE,
) -> tuple[list[StepperExample], list[SetStateExample], list[SpeakStateExample]]:
    """Run all oracle episodes and partition every query strictly by specialist model type."""
    mode = normalize_context_mode(context_mode)

    async def _run_all() -> tuple[list[StepperExample], list[SetStateExample], list[SpeakStateExample]]:
        all_stepper: list[StepperExample] = []
        all_set: list[SetStateExample] = []
        all_speak: list[SpeakStateExample] = []

        # Precompute fixed 64-entity candidate list once across all episodes (identical topology).
        base_candidates: tuple[EntityCandidate, ...] | None = None
        if episodes:
            first_ep = episodes[0]
            tmp_sim = SimulatedHATools(first_ep.scenario.initial_states, first_ep.scenario.forecasts)
            tmp_ents = first_ep.home.build_entities(tmp_sim)
            ent_texts = format_agentic_entity_texts(tmp_ents, first_ep.home.area_names, context_mode=mode)
            base_candidates = tuple(build_agentic_candidates(tmp_ents, ent_texts, set()))
            if 'harness.timer' in tmp_ents:
                t = tmp_ents['harness.timer']._timers
                while t.cancel_next() is not None:
                    pass

        with contextlib.redirect_stdout(io.StringIO()), _zero_sim_sleep():
            for ep in episodes:
                s_ex, set_ex, spk_ex = await roll_oracle_episode(
                    ep,
                    context_mode=mode,
                    _base_candidates=base_candidates,
                )
                all_stepper.extend(s_ex)
                all_set.extend(set_ex)
                all_speak.extend(spk_ex)
        return all_stepper, all_set, all_speak

    return asyncio.run(_run_all())


# ---------------------------------------------------------------------------
# Fast Disk Serialization & Caching (`data/datasets/`)
# ---------------------------------------------------------------------------


def _datagen_code_fingerprint() -> str:
    """Short SHA-256 fingerprint of generator code, entities, and catalog so stale `.pkl` caches are never reused."""
    from nano_voice_agent.config import DEMO_CATALOG_PATH, PACKAGE_ROOT

    here = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for fname in ('data_gen.py', 'augment.py', 'capability_digest.py'):
        fp = here / fname
        if fp.is_file():
            h.update(fname.encode('utf-8'))
            h.update(fp.read_bytes())
    for extra in (PACKAGE_ROOT / 'sim' / 'catalog.py', DEMO_CATALOG_PATH):
        if extra.is_file():
            h.update(extra.name.encode('utf-8'))
            h.update(extra.read_bytes())
    entities_dir = PACKAGE_ROOT / 'entities'
    if entities_dir.is_dir():
        for ent_file in sorted(entities_dir.glob('*.py')):
            h.update(f'entities/{ent_file.name}'.encode('utf-8'))
            h.update(ent_file.read_bytes())
    return h.hexdigest()[:8]


def dataset_cache_path(
    n: int,
    *,
    seed: int = 42,
    context_mode: str = 'standard',
    cache_dir: Path = DEFAULT_DATASET_DIR,
) -> Path:
    """Return canonical cache file path keyed on `(n, seed, context_mode, code_fingerprint)`."""
    fp = _datagen_code_fingerprint()
    return Path(cache_dir) / f'exact_house_n{n}_s{seed}_{context_mode}_{fp}.pkl'


def save_materialized_dataset(
    path: Path,
    stepper_examples: Sequence[StepperExample],
    set_state_examples: Sequence[SetStateExample],
    speak_state_examples: Sequence[SpeakStateExample],
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Save materialized specialist example splits to `path` plus a `.meta.json` sidecar."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'stepper': list(stepper_examples),
        'set_state': list(set_state_examples),
        'speak_state': list(speak_state_examples),
        'metadata': dict(metadata or {}),
    }
    tmp = out.with_suffix(out.suffix + '.tmp')
    with tmp.open('wb') as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(out)

    meta_summary = {
        **dict(metadata or {}),
        'counts': {
            'stepper': len(stepper_examples),
            'set_state': len(set_state_examples),
            'speak_state': len(speak_state_examples),
        },
        'stepper_ops': dict(Counter(ex.target_op for ex in stepper_examples)),
        'stepper_families': dict(Counter(ex.family for ex in stepper_examples)),
    }
    out.with_suffix('.meta.json').write_text(json.dumps(meta_summary, indent=2) + '\n', encoding='utf-8')
    return out


def load_materialized_dataset(
    path: Path,
) -> tuple[list[StepperExample], list[SetStateExample], list[SpeakStateExample]]:
    """Load cached `(stepper, set_state, speak_state)` example splits from disk."""
    with Path(path).open('rb') as fh:
        payload = pickle.load(fh)
    return payload['stepper'], payload['set_state'], payload['speak_state']


def load_or_build_dataset(
    n: int,
    *,
    seed: int = 42,
    context_mode: str = 'standard',
    cache_dir: Path = DEFAULT_DATASET_DIR,
    catalog: HouseCatalog | None = None,
    force_rebuild: bool = False,
) -> tuple[list[StepperExample], list[SetStateExample], list[SpeakStateExample]]:
    """Load cached materialized specialist splits or generate, materialize, and cache them."""
    path = dataset_cache_path(n, seed=seed, context_mode=context_mode, cache_dir=cache_dir)
    if path.is_file() and not force_rebuild:
        return load_materialized_dataset(path)

    t0 = time.perf_counter()
    cat = catalog or load_house_catalog()
    episodes = sample_episodes(n, seed=seed, catalog=cat)
    stepper_ex, set_ex, speak_ex = materialize_dataset(episodes, context_mode=context_mode)
    elapsed = round(time.perf_counter() - t0, 2)
    save_materialized_dataset(
        path,
        stepper_ex,
        set_ex,
        speak_ex,
        metadata={
            'n_commands': n,
            'seed': seed,
            'context_mode': context_mode,
            'catalog_snapshot_at': cat.snapshot_at,
            'build_seconds': elapsed,
        },
    )
    return stepper_ex, set_ex, speak_ex


# ---------------------------------------------------------------------------
# Oracle Episode Verification Through Real `AgenticEnv` + `evaluate_episode()`
# ---------------------------------------------------------------------------


class _OracleStepper:
    """Replays an episode's exact `OracleStep` sequence through `AgenticHarness`."""

    name = 'oracle-stepper'
    model = 'oracle-stepper'

    def __init__(self, steps: Sequence[OracleStep]) -> None:
        self._steps = list(steps)
        self._idx = 0

    def predict(self, context: str, candidates: Sequence[EntityCandidate], *, force_terminal: bool = False):
        from nano_voice_agent.runtime.agentic.types import StepPrediction

        if self._idx >= len(self._steps):
            return StepPrediction(op='stop', entity_id=None, confidence=1.0)
        st = self._steps[self._idx]
        self._idx += 1
        return StepPrediction(op=st.op, entity_id=st.entity_id, confidence=1.0)


class _OracleSetState:
    """Replays oracle `set_state` property answers through `AgenticHarness`."""

    name = 'oracle-set-state'
    model = 'oracle-set-state'

    def __init__(self, steps: Sequence[OracleStep]) -> None:
        self._targets = [s.property_targets for s in steps if s.op == 'set_state']
        self._idx = 0

    def predict(self, context: str, questions: Mapping[str, Any]):
        from nano_voice_agent.runtime.agentic.types import ParamSelectorPrediction
        from nano_voice_agent.runtime.types import Choice, ChoiceAnswer, NoulAnswer, SpanAnswer, SystemOneResponse

        tgt = self._targets[self._idx] if self._idx < len(self._targets) else {}
        self._idx += 1
        qa: dict[str, Any] = {}
        for qname, qspec in questions.items():
            if qspec['type'] == 'noul':
                qa[qname] = NoulAnswer(1.0 if tgt.get(qname) else 0.0)
            elif qspec['type'] == 'span':
                span_val = str(tgt.get(qname, '') or '')
                qa[qname] = SpanAnswer(text=span_val, confidence=1.0 if span_val else 0.0)
            else:
                chosen = str(tgt.get(qname, ''))
                qa[qname] = ChoiceAnswer([
                    Choice(name=opt, confidence=1.0 if opt == chosen else 0.0)
                    for opt in qspec['choices']
                ])
        return ParamSelectorPrediction(response=SystemOneResponse(qa))


class _OracleSpeakState:
    """Replays oracle `speak_state` noul answers through `AgenticHarness`."""

    name = 'oracle-readout-selector'
    model = 'oracle-readout-selector'

    def __init__(self, steps: Sequence[OracleStep]) -> None:
        self._targets = [s.property_targets for s in steps if s.op == 'speak_state']
        self._idx = 0

    def predict(self, context: str, questions: Mapping[str, Any]):
        from nano_voice_agent.runtime.agentic.types import ReadoutSelectorPrediction
        from nano_voice_agent.runtime.types import NoulAnswer, SystemOneResponse

        tgt = self._targets[self._idx] if self._idx < len(self._targets) else {}
        self._idx += 1
        qa = {qname: NoulAnswer(1.0 if tgt.get(qname) else 0.0) for qname in questions}
        return ReadoutSelectorPrediction(response=SystemOneResponse(qa))


def verify_oracle_episodes(
    episodes: Sequence[OracleEpisode],
    *,
    context_mode: str = DEFAULT_CONTEXT_MODE,
) -> dict[str, Any]:
    """Replay `episodes` through real `AgenticEnv` and check `evaluate_episode()` pass rates."""
    mode = normalize_context_mode(context_mode)

    async def _run() -> list[tuple[OracleEpisode, EpisodeEval]]:
        out: list[tuple[OracleEpisode, EpisodeEval]] = []
        with contextlib.redirect_stdout(io.StringIO()), _zero_sim_sleep():
            for ep in episodes:
                env = AgenticEnv(
                    stepper=_OracleStepper(ep.oracle_steps),
                    set_state_model=_OracleSetState(ep.oracle_steps),
                    speak_state_model=_OracleSpeakState(ep.oracle_steps),
                    max_steps=max(6, len(ep.oracle_steps) + 1),
                    context_mode=mode,
                )
                ev = await env.run_episode(
                    ep.scenario,
                    ep.home.build_entities,
                    area_names=ep.home.area_names,
                )
                out.append((ep, ev))
        return out

    results = asyncio.run(_run())
    failures: list[dict[str, Any]] = []
    for ep, ev in results:
        if not (ev.world_match and ev.speech_match and not ev.unintended_writes):
            failures.append({
                'family': ep.family,
                'command': ep.scenario.command,
                'world_match': ev.world_match,
                'speech_match': ev.speech_match,
                'unintended_writes': ev.unintended_writes,
                'speech': ev.loop_result.result.speech,
                'expected_spoken': ep.scenario.expected_spoken_substrings,
                'expected_states': ep.scenario.expected_states,
            })

    total = len(results)
    passed = total - len(failures)
    return {
        'total': total,
        'passed': passed,
        'pass_rate': passed / max(1, total),
        'failures': failures[:20],
    }
