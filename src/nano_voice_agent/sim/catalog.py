"""Exact Home Assistant house catalog snapshot, offline entity builder, and episode state sampler.

Replaces synthetic randomized-house domain randomization with a faithful snapshot of the
user's real Home Assistant catalog (63 HA entities + ``harness.timer`` = 64 entities total).
House topology, entity IDs, areas, hardware limits, TV volume pairing, and auto-light links
remain 100% fixed while per-episode dynamic runtime states are randomized within each
device's real capabilities.
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import random
from typing import TYPE_CHECKING, Any

import nano_voice_agent.config as app_config
from nano_voice_agent.entities.auto_lights import AutoLightsEntity
from nano_voice_agent.entities.camera import CameraEntity
from nano_voice_agent.entities.domain import DomainSummaryEntity
from nano_voice_agent.entities.entity import Entities, Entity
from nano_voice_agent.entities.light import (
    _BRIGHTNESS_LEVELS,
    _COLOR_RGB,
    _TEMP_LEVELS,
    AllLightsEntity,
    AreaLightsEntity,
    LightEntity,
    status_ring_entity_id,
)
from nano_voice_agent.entities.media_player import MediaPlayerEntity
from nano_voice_agent.entities.switch import SwitchEntity
from nano_voice_agent.entities.timer import TimerEntity
from nano_voice_agent.entities.vacuum import VacuumEntity
from nano_voice_agent.entities.weather import (
    WeatherCurrentEntity,
    WeatherDailyEntity,
    WeatherHourlyEntity,
)
from nano_voice_agent.runtime.ha_adapter import HACatalog, HATools
from nano_voice_agent.timers import Timers

if TYPE_CHECKING:
    from nano_voice_agent.sim.ha_sim import SimulatedHATools

SCHEMA_VERSION = 1
DEFAULT_CATALOG_PATH = app_config.DEMO_CATALOG_PATH

_WEATHER_CONDS: tuple[str, ...] = (
    'sunny',
    'cloudy',
    'partlycloudy',
    'rainy',
    'snowy',
    'clear-night',
    'windy',
)
_MEDIA_TITLES: tuple[tuple[str, str], ...] = (
    ('Dune', 'Hans Zimmer'),
    ('The Office', 'NBC'),
    ('Bohemian Rhapsody', 'Queen'),
    ('Planet Earth', 'BBC'),
    ('Midnight City', 'M83'),
    ('Interstellar', 'Hans Zimmer'),
)
_TV_APPS: tuple[str, ...] = ('Netflix', 'YouTube', 'Spotify')
_SPEAKER_APPS: tuple[str, ...] = ('Spotify', 'YouTube Music')
_RGB_PALETTE: tuple[tuple[int, int, int], ...] = tuple(_COLOR_RGB.values())
_COLOR_MODES_WITH_RGB: frozenset[str] = frozenset({'rgb', 'xy', 'hs', 'rgbw', 'rgbww'})


# ---------------------------------------------------------------------------
# Typed Catalog Specification Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AreaSpec:
    """One Home Assistant area in exact catalog order."""

    area_id: str
    name: str
    floor_id: str | None = None
    floor_name: str | None = None


@dataclass(frozen=True)
class BaseEntitySpec:
    """One base Home Assistant entity row surviving catalog filtering and TV pairing."""

    entity_id: str
    domain: str
    friendly_name: str
    area_id: str | None = None
    platform: str | None = None
    device_class: str | None = None
    static_attrs: dict[str, Any] = field(default_factory=dict)
    members: tuple[str, ...] = ()
    group_attr_key: str | None = None
    volume_entity_id: str | None = None
    ma_entity_id: str | None = None
    fan_speed_list: tuple[str, ...] = ()
    temperature_unit: str | None = None
    wind_speed_unit: str | None = None
    has_precipitation_probability: bool = True


@dataclass(frozen=True)
class CompanionEntitySpec:
    """Hidden companion HA entity (e.g. Cast TV volume target) not exposed in `Entities`."""

    entity_id: str
    domain: str
    friendly_name: str
    area_id: str | None = None
    platform: str | None = None
    paired_to: str | None = None


@dataclass(frozen=True)
class AutoLightSpec:
    """One `AutoLightsEntity` link (or `auto_lights.all`) mapping to HA automation entity IDs."""

    entity_id: str
    friendly_name: str
    automations: tuple[str, ...]
    sensors: str


@dataclass(frozen=True)
class AdaptiveSwitchSpec:
    """One Home Assistant Adaptive Lighting switch tracking `manual_control` lights."""

    entity_id: str
    friendly_name: str


@dataclass(frozen=True)
class HouseCatalog:
    """Immutable offline specification of the user's exact Home Assistant house catalog."""

    schema_version: int
    snapshot_at: str
    areas: tuple[AreaSpec, ...]
    entities: tuple[BaseEntitySpec, ...]
    companion_entities: tuple[CompanionEntitySpec, ...]
    auto_lights: tuple[AutoLightSpec, ...]
    auto_lights_all: AutoLightSpec | None
    adaptive_lighting_switches: tuple[AdaptiveSwitchSpec, ...]
    catalog_entity_order: tuple[str, ...]

    @property
    def area_names(self) -> dict[str, str]:
        """Ordered mapping of `area_id -> area friendly name`."""
        return {a.area_id: a.name for a in self.areas}

    @property
    def lights(self) -> tuple[BaseEntitySpec, ...]:
        """All `light.*` base entities (including groups and status ring)."""
        return tuple(e for e in self.entities if e.domain == 'light')

    @property
    def group_lights(self) -> tuple[BaseEntitySpec, ...]:
        """Light entities backed by an HA or MQTT/Zigbee2MQTT light group."""
        return tuple(e for e in self.lights if e.members)

    @property
    def single_lights(self) -> tuple[BaseEntitySpec, ...]:
        """Individual physical lights excluding group lights and the speaker status ring."""
        ring_id = status_ring_entity_id()
        return tuple(e for e in self.lights if not e.members and e.entity_id != ring_id)

    @property
    def lights_supporting_temp(self) -> tuple[BaseEntitySpec, ...]:
        """Lights whose `supported_color_modes` includes `color_temp`."""
        return tuple(
            e for e in self.lights
            if 'color_temp' in (e.static_attrs.get('supported_color_modes') or ())
        )

    @property
    def non_empty_area_ids(self) -> tuple[str, ...]:
        """Area IDs that contain at least one non-status-ring light (excludes empty areas like `office`)."""
        ring_id = status_ring_entity_id()
        populated = {
            e.area_id for e in self.lights
            if e.area_id and e.entity_id != ring_id
        }
        return tuple(a.area_id for a in self.areas if a.area_id in populated)

    @property
    def humidifiers(self) -> tuple[BaseEntitySpec, ...]:
        """All `humidifier.*` base entities."""
        return tuple(e for e in self.entities if e.domain == 'humidifier')

    @property
    def media_players(self) -> tuple[BaseEntitySpec, ...]:
        """All visible `media_player.*` base entities (after TV companion pairing)."""
        return tuple(e for e in self.entities if e.domain == 'media_player')

    @property
    def vacuums(self) -> tuple[BaseEntitySpec, ...]:
        """All `vacuum.*` base entities."""
        return tuple(e for e in self.entities if e.domain == 'vacuum')

    @property
    def scenes(self) -> tuple[BaseEntitySpec, ...]:
        """All `scene.*` base entities."""
        return tuple(e for e in self.entities if e.domain == 'scene')

    @property
    def cameras(self) -> tuple[BaseEntitySpec, ...]:
        """All camera privacy switch or camera entities."""
        return tuple(
            e for e in self.entities
            if e.domain == 'camera' or e.platform in ('cameras', 'camera_privacy') or (e.domain == 'switch' and e.entity_id.endswith('_camera'))
        )

    @property
    def weather_bases(self) -> tuple[BaseEntitySpec, ...]:
        """All base `weather.*` entities (each expands to `_current`, `_hourly`, `_daily`)."""
        return tuple(e for e in self.entities if e.domain == 'weather')

    @property
    def template_rows(self) -> list[dict[str, Any]]:
        """Minimal `HACatalog.template_rows`-compatible area + entity row list."""
        rows: list[dict[str, Any]] = [
            {
                'kind': 'area',
                'area_id': a.area_id,
                'name': a.name,
                'floor_id': a.floor_id,
                'floor_name': a.floor_name,
            }
            for a in self.areas
        ]
        for ent in self.entities:
            rows.append({
                'kind': 'entity',
                'entity_id': ent.entity_id,
                'domain': ent.domain,
                'platform': ent.platform,
                'friendly_name': ent.friendly_name,
                'area_id': ent.area_id,
                'device_class': ent.device_class,
                'members': list(ent.members) if ent.members else None,
                'static_attrs': deepcopy(ent.static_attrs),
            })
        return rows

    def entity_spec(self, entity_id: str) -> BaseEntitySpec | None:
        """Look up a base entity spec by its exact HA `entity_id`."""
        for ent in self.entities:
            if ent.entity_id == entity_id:
                return ent
        return None

    def build_entities(
        self,
        sim: SimulatedHATools,
        *,
        pending_timer_minutes: Sequence[int] = (),
        include_timer: bool = True,
    ) -> Entities:
        """Construct the exact `Entities` registry matching live `HACatalog` (+ `harness.timer`)."""
        ents = Entities()

        # 1. Instantiate base HA entities in exact `HACatalog._get_entities()` order.
        for spec in self.entities:
            if spec.domain == 'weather':
                for weather_cls in (WeatherCurrentEntity, WeatherHourlyEntity, WeatherDailyEntity):
                    w_ent = weather_cls(
                        base_id=spec.entity_id,
                        friendly_name=spec.friendly_name,
                        area_id=spec.area_id,
                        ha_tools=sim,
                    )
                    ents[w_ent.id] = w_ent
                continue

            if spec.domain == 'switch':
                is_cam = spec.platform in ('cameras', 'camera_privacy') or spec.entity_id.endswith('_camera')
                entity_cls = CameraEntity if is_cam else SwitchEntity
                ents[spec.entity_id] = entity_cls(
                    id=spec.entity_id,
                    friendly_name=spec.friendly_name,
                    area_id=spec.area_id,
                    ha_tools=sim,
                )
                continue

            entity_cls = HACatalog.ENTITY_CLASSES.get(spec.domain)
            if entity_cls is None:
                continue
            ent = entity_cls(
                id=spec.entity_id,
                friendly_name=spec.friendly_name,
                area_id=spec.area_id,
                ha_tools=sim,
            )
            if spec.static_attrs:
                ent.static_attrs = {'attributes': deepcopy(spec.static_attrs)}
            if isinstance(ent, LightEntity) and spec.members and hasattr(ent, 'member_ids'):
                ent.member_ids = tuple(spec.members)
            if isinstance(ent, MediaPlayerEntity):
                if spec.volume_entity_id:
                    ent.volume_entity_id = spec.volume_entity_id
                if spec.ma_entity_id:
                    ent.ma_entity_id = spec.ma_entity_id
            ents[spec.entity_id] = ent

        # 2. Build AreaLightsEntity for every HA area in order, then AllLightsEntity.
        areas_map: dict[str, str] = {}
        for area in self.areas:
            area_ent = AreaLightsEntity(
                id=area.area_id,
                friendly_name=area.name,
                all_entities=ents,
                ha_tools=sim,
            )
            areas_map[area.area_id] = area_ent.friendly_name
            ents[area.area_id] = area_ent

        ents[AllLightsEntity.id] = AllLightsEntity(all_entities=ents, ha_tools=sim)

        # 3. Attach full area map to every VacuumEntity.
        for ent in ents:
            if isinstance(ent, VacuumEntity):
                ent.areas = dict(areas_map)

        # 4. Build domain summary entities matching `HACatalog._SUMMARY_DOMAINS`.
        for dom in HACatalog._SUMMARY_DOMAINS:
            members = [e for e in ents if e.domain == dom and not e.id.startswith('domain.')]
            if members:
                summary = DomainSummaryEntity(dom, members, sim)
                ents[summary.id] = summary

        # 5. Build AutoLightsEntity links, `auto_lights.all`, and `domain.automation`.
        link_entities: list[AutoLightsEntity] = []
        for al in self.auto_lights:
            ae = AutoLightsEntity(
                id=al.entity_id,
                friendly_name=al.friendly_name,
                automations=list(al.automations),
                sensors=al.sensors,
                ha_tools=sim,
            )
            ents[ae.id] = ae
            link_entities.append(ae)

        if self.auto_lights_all is not None:
            all_ae = AutoLightsEntity(
                id=self.auto_lights_all.entity_id,
                friendly_name=self.auto_lights_all.friendly_name,
                automations=list(self.auto_lights_all.automations),
                sensors=self.auto_lights_all.sensors,
                ha_tools=sim,
            )
            ents[all_ae.id] = all_ae

        if link_entities:
            auto_summary = DomainSummaryEntity('automation', link_entities, sim)
            ents[auto_summary.id] = auto_summary

        # 6. Attach in-memory `harness.timer` matching `BaseHarness._init_common()`.
        if include_timer:
            timers = Timers()
            now = timers.now()
            for mins in pending_timer_minutes:
                timers.add(now + timedelta(minutes=mins))
            ents['harness.timer'] = TimerEntity(timers)

        return ents


@dataclass
class HouseCatalogHome:
    """One episode state over the fixed `HouseCatalog` (drop-in compatible with `SampledHome`)."""

    catalog: HouseCatalog
    initial_states: dict[str, dict[str, Any]]
    forecasts: dict[tuple[str, str], list[dict[str, Any]]]
    pending_timer_minutes: list[int] = field(default_factory=list)

    @property
    def area_names(self) -> dict[str, str]:
        return self.catalog.area_names

    @property
    def light_specs(self) -> list[tuple[str, str, str | None]]:
        return [(e.entity_id, e.friendly_name, e.area_id) for e in self.catalog.lights]

    @property
    def humidifier_specs(self) -> list[tuple[str, str, str | None]]:
        return [(e.entity_id, e.friendly_name, e.area_id) for e in self.catalog.humidifiers]

    @property
    def media_specs(self) -> list[tuple[str, str, str | None]]:
        return [(e.entity_id, e.friendly_name, e.area_id) for e in self.catalog.media_players]

    @property
    def vacuum_spec(self) -> tuple[str, str]:
        vac = self.catalog.vacuums[0]
        return (vac.entity_id, vac.friendly_name)

    @property
    def scene_specs(self) -> list[tuple[str, str]]:
        return [(e.entity_id, e.friendly_name) for e in self.catalog.scenes]

    @property
    def camera_specs(self) -> list[tuple[str, str, str | None]]:
        return [(e.entity_id, e.friendly_name, e.area_id) for e in self.catalog.cameras]

    def build_entities(self, sim: SimulatedHATools) -> Entities:
        """Instantiate the exact 64-entity `Entities` registry bound to `sim`."""
        return self.catalog.build_entities(sim, pending_timer_minutes=self.pending_timer_minutes)


# ---------------------------------------------------------------------------
# Live Home Assistant Snapshot & Serialization (Zero Secrets)
# ---------------------------------------------------------------------------


def _serialize_snapshot(payload: dict[str, Any]) -> str:
    """Format a catalog snapshot deterministically as UTF-8 JSON."""
    return json.dumps(payload, indent=2, ensure_ascii=False) + '\n'


def _catalog_from_dict(raw: Mapping[str, Any]) -> HouseCatalog:
    """Parse a JSON snapshot dictionary into a typed `HouseCatalog`."""
    areas = tuple(
        AreaSpec(
            area_id=str(a['area_id']),
            name=str(a['name']),
            floor_id=a.get('floor_id'),
            floor_name=a.get('floor_name'),
        )
        for a in raw.get('areas', ())
    )
    entities = tuple(
        BaseEntitySpec(
            entity_id=str(e['entity_id']),
            domain=str(e['domain']),
            friendly_name=str(e['friendly_name']),
            area_id=e.get('area_id'),
            platform=e.get('platform'),
            device_class=e.get('device_class'),
            static_attrs=deepcopy(dict(e.get('static_attrs') or {})),
            members=tuple(e.get('members') or ()),
            group_attr_key=e.get('group_attr_key'),
            volume_entity_id=e.get('volume_entity_id'),
            ma_entity_id=e.get('ma_entity_id'),
            fan_speed_list=tuple(e.get('fan_speed_list') or ()),
            temperature_unit=e.get('temperature_unit'),
            wind_speed_unit=e.get('wind_speed_unit'),
            has_precipitation_probability=bool(e.get('has_precipitation_probability', True)),
        )
        for e in raw.get('entities', ())
    )
    companions = tuple(
        CompanionEntitySpec(
            entity_id=str(c['entity_id']),
            domain=str(c['domain']),
            friendly_name=str(c['friendly_name']),
            area_id=c.get('area_id'),
            platform=c.get('platform'),
            paired_to=c.get('paired_to'),
        )
        for c in raw.get('companion_entities', ())
    )
    auto_lights = tuple(
        AutoLightSpec(
            entity_id=str(a['entity_id']),
            friendly_name=str(a['friendly_name']),
            automations=tuple(a.get('automations') or ()),
            sensors=str(a.get('sensors') or 'motion sensor'),
        )
        for a in raw.get('auto_lights', ())
    )
    raw_all = raw.get('auto_lights_all')
    auto_lights_all = (
        AutoLightSpec(
            entity_id=str(raw_all['entity_id']),
            friendly_name=str(raw_all['friendly_name']),
            automations=tuple(raw_all.get('automations') or ()),
            sensors=str(raw_all.get('sensors') or 'motion and door sensors'),
        )
        if isinstance(raw_all, Mapping)
        else None
    )
    adaptive_switches = tuple(
        AdaptiveSwitchSpec(
            entity_id=str(s['entity_id']),
            friendly_name=str(s.get('friendly_name') or s['entity_id']),
        )
        for s in raw.get('adaptive_lighting_switches', ())
    )
    return HouseCatalog(
        schema_version=int(raw.get('schema_version', SCHEMA_VERSION)),
        snapshot_at=str(raw.get('snapshot_at', '')),
        areas=areas,
        entities=entities,
        companion_entities=companions,
        auto_lights=auto_lights,
        auto_lights_all=auto_lights_all,
        adaptive_lighting_switches=adaptive_switches,
        catalog_entity_order=tuple(str(eid) for eid in raw.get('catalog_entity_order', ())),
    )


async def snapshot_from_ha(ha_tools: HATools) -> dict[str, Any]:
    """Read live Home Assistant catalog and static metadata into a secret-free snapshot dict."""
    catalog = await HACatalog.load(ha_tools)
    all_states = await ha_tools.all_states()
    state_by_id = {s['entity_id']: s for s in all_states if isinstance(s, dict) and 'entity_id' in s}

    # 1. Areas in exact HA inventory order.
    areas: list[dict[str, Any]] = [
        {
            'area_id': row['area_id'],
            'name': row['name'],
            'floor_id': row.get('floor_id'),
            'floor_name': row.get('floor_name'),
        }
        for row in catalog.template_rows
        if row.get('kind') == 'area'
    ]

    # 2. Index raw template rows for companion lookup and base entity order.
    entity_rows = [row for row in catalog.template_rows if row.get('kind') == 'entity']
    row_by_id = {row['entity_id']: row for row in entity_rows if row.get('entity_id')}

    # 3. Capture surviving base HA entities in exact template_rows order.
    base_entities: list[dict[str, Any]] = []
    referenced_companions: dict[str, str] = {}
    for row in entity_rows:
        eid = row.get('entity_id')
        domain = row.get('domain')
        if not eid or (domain not in HACatalog.ENTITY_CLASSES and domain != 'weather' and eid not in catalog.entities):
            continue

        # Weather rows expand to `<base>_current/_hourly/_daily`; keep the base row if present.
        if domain == 'weather':
            if f'{eid}_current' not in catalog.entities:
                continue
            st = state_by_id.get(eid) or {}
            attrs = st.get('attributes') or {}
            has_precip_prob = True
            try:
                sample_fc = await ha_tools.forecast(eid, 'hourly')
                has_precip_prob = any(
                    isinstance(item, dict) and item.get('precipitation_probability') is not None
                    for item in sample_fc[:6]
                )
            except Exception:
                has_precip_prob = True
            base_entities.append({
                'entity_id': eid,
                'domain': 'weather',
                'friendly_name': row.get('friendly_name'),
                'area_id': row.get('area_id'),
                'platform': row.get('platform'),
                'temperature_unit': attrs.get('temperature_unit') or '°C',
                'wind_speed_unit': attrs.get('wind_speed_unit') or 'km/h',
                'has_precipitation_probability': has_precip_prob,
            })
            continue

        # Skip hidden companion media players that `_pair_tvs` removed from `catalog.entities`.
        if eid not in catalog.entities:
            continue

        ent_obj: Entity = catalog.entities[eid]
        entry: dict[str, Any] = {
            'entity_id': eid,
            'domain': domain,
            'friendly_name': ent_obj.friendly_name,
            'area_id': ent_obj.area_id,
            'platform': row.get('platform'),
        }
        if row.get('device_class') is not None:
            entry['device_class'] = row['device_class']
        if ent_obj.static_attrs and isinstance(ent_obj.static_attrs.get('attributes'), dict):
            entry['static_attrs'] = deepcopy(ent_obj.static_attrs['attributes'])

        # Record light group membership and attribute key (`entity_id` vs `group_entities`).
        if domain == 'light' and row.get('members'):
            entry['members'] = list(row['members'])
            live_attrs = (state_by_id.get(eid) or {}).get('attributes') or {}
            if live_attrs.get('entity_id'):
                entry['group_attr_key'] = 'entity_id'
            elif live_attrs.get('group_entities'):
                entry['group_attr_key'] = 'group_entities'
            else:
                entry['group_attr_key'] = 'entity_id' if row.get('platform') == 'group' else 'group_entities'

        # Record TV paired companion volume and Music Assistant entity IDs.
        if isinstance(ent_obj, MediaPlayerEntity):
            if ent_obj.volume_entity_id:
                entry['volume_entity_id'] = ent_obj.volume_entity_id
                referenced_companions[ent_obj.volume_entity_id] = eid
            if ent_obj.ma_entity_id:
                entry['ma_entity_id'] = ent_obj.ma_entity_id
                if ent_obj.ma_entity_id != eid:
                    referenced_companions[ent_obj.ma_entity_id] = eid

        # Record real vacuum fan speed options.
        if isinstance(ent_obj, VacuumEntity):
            live_attrs = (state_by_id.get(eid) or {}).get('attributes') or {}
            if isinstance(live_attrs.get('fan_speed_list'), list):
                entry['fan_speed_list'] = list(live_attrs['fan_speed_list'])

        base_entities.append(entry)

    # 4. Record hidden companion entities actually referenced by `volume_entity_id`.
    companions: list[dict[str, Any]] = []
    for comp_id, parent_id in referenced_companions.items():
        comp_row = row_by_id.get(comp_id) or {}
        companions.append({
            'entity_id': comp_id,
            'domain': comp_row.get('domain') or comp_id.split('.')[0],
            'friendly_name': comp_row.get('friendly_name') or comp_id,
            'area_id': comp_row.get('area_id'),
            'platform': comp_row.get('platform'),
            'paired_to': parent_id,
        })

    # 5. Record automatic-light links and `auto_lights.all` in exact catalog order.
    auto_lights: list[dict[str, Any]] = []
    auto_lights_all: dict[str, Any] | None = None
    for ent in catalog.entities:
        if not isinstance(ent, AutoLightsEntity):
            continue
        item = {
            'entity_id': ent.id,
            'friendly_name': ent.friendly_name,
            'automations': list(ent.automations),
            'sensors': ent.sensors,
        }
        if ent.id == 'auto_lights.all':
            auto_lights_all = item
        else:
            auto_lights.append(item)

    # 6. Record real Adaptive Lighting switches (without runtime values or secrets).
    adaptive_switches: list[dict[str, Any]] = [
        {
            'entity_id': st['entity_id'],
            'friendly_name': str((st.get('attributes') or {}).get('friendly_name') or st['entity_id']),
        }
        for st in all_states
        if isinstance(st, dict)
        and str(st.get('entity_id', '')).startswith('switch.')
        and isinstance(st.get('attributes'), dict)
        and 'manual_control' in st['attributes']
    ]

    return {
        'schema_version': SCHEMA_VERSION,
        'snapshot_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'areas': areas,
        'entities': base_entities,
        'companion_entities': companions,
        'auto_lights': auto_lights,
        'auto_lights_all': auto_lights_all,
        'adaptive_lighting_switches': adaptive_switches,
        'catalog_entity_order': [ent.id for ent in catalog.entities],
    }


def refresh_house_catalog(
    out_path: Path = DEFAULT_CATALOG_PATH,
    *,
    host: str | None = None,
    token: str | None = None,
) -> HouseCatalog:
    """Connect to live Home Assistant, snapshot the exact house catalog, and save to `out_path`."""
    env_file = app_config.read_env_file()
    resolved_host = host or env_file.get('HASS_HOST')
    resolved_token = token or env_file.get('HASS_TOKEN')
    if not resolved_host or not resolved_token:
        cfg_host, cfg_token = app_config.hass_credentials()
        resolved_host = resolved_host or cfg_host
        resolved_token = resolved_token or cfg_token

    async def _run() -> dict[str, Any]:
        tools = HATools(host=resolved_host, token=resolved_token)
        try:
            return await snapshot_from_ha(tools)
        finally:
            await tools.aclose()

    payload = asyncio.run(_run())
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    app_config.atomic_write(out_file, _serialize_snapshot(payload))
    return _catalog_from_dict(payload)


def load_house_catalog(path: Path = DEFAULT_CATALOG_PATH) -> HouseCatalog:
    """Load the offline Home Assistant house catalog snapshot from JSON."""
    raw = json.loads(Path(path).read_text(encoding='utf-8'))
    return _catalog_from_dict(raw)


# ---------------------------------------------------------------------------
# Per-Episode Dynamic State Sampler (Fixed Topology, Randomized Runtime State)
# ---------------------------------------------------------------------------


def _sample_single_light_state(spec: BaseEntitySpec, rng: random.Random) -> dict[str, Any]:
    """Sample one physical light's dynamic state respecting its exact hardware limits."""
    attrs: dict[str, Any] = deepcopy(spec.static_attrs)
    modes = set(attrs.get('supported_color_modes') or ())
    is_on = rng.random() < 0.50
    if not is_on:
        return {'state': 'off', 'attributes': attrs}

    # Pick brightness from the standard discrete level set so relative steps align cleanly.
    _, pct = rng.choice(_BRIGHTNESS_LEVELS)
    attrs['brightness'] = round(pct * 255 / 100)

    if 'color_temp' in modes:
        low_k = int(attrs.get('min_color_temp_kelvin', 2000))
        high_k = int(attrs.get('max_color_temp_kelvin', 6500))
        has_color = bool(_COLOR_MODES_WITH_RGB & modes)
        if has_color and rng.random() < 0.20:
            attrs['rgb_color'] = list(rng.choice(_RGB_PALETTE))
            attrs['color_mode'] = 'xy' if 'xy' in modes else 'rgb'
        else:
            valid_temps = [k for _, k in _TEMP_LEVELS if low_k <= k <= high_k]
            kelvin = rng.choice(valid_temps) if valid_temps else max(low_k, min(high_k, 4000))
            attrs['color_temp_kelvin'] = kelvin
            attrs['color_mode'] = 'color_temp'
    elif _COLOR_MODES_WITH_RGB & modes:
        attrs['rgb_color'] = list(rng.choice(_RGB_PALETTE))
        attrs['color_mode'] = 'rgb' if 'rgb' in modes else 'xy'
    else:
        attrs['color_mode'] = 'brightness'

    return {'state': 'on', 'attributes': attrs}


def _derive_group_light_state(
    spec: BaseEntitySpec,
    states: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    """Derive a light group's state consistently from its member lights while preserving group attrs."""
    attrs: dict[str, Any] = deepcopy(spec.static_attrs)
    if spec.group_attr_key and spec.members:
        attrs[spec.group_attr_key] = list(spec.members)

    on_members = [
        states[mid] for mid in spec.members
        if mid in states and states[mid].get('state') == 'on'
    ]
    if not on_members:
        return {'state': 'off', 'attributes': attrs}

    # Aggregate representative brightness and color mode from currently-on members.
    b_vals = [
        int(m['attributes']['brightness'])
        for m in on_members
        if isinstance((m.get('attributes') or {}).get('brightness'), (int, float))
    ]
    if b_vals:
        attrs['brightness'] = round(sum(b_vals) / len(b_vals))

    modes = set(attrs.get('supported_color_modes') or ())
    first_attrs = on_members[0].get('attributes') or {}
    if 'color_temp' in modes and 'color_temp_kelvin' in first_attrs:
        low_k = int(attrs.get('min_color_temp_kelvin', 2000))
        high_k = int(attrs.get('max_color_temp_kelvin', 6500))
        attrs['color_temp_kelvin'] = max(low_k, min(high_k, int(first_attrs['color_temp_kelvin'])))
        attrs['color_mode'] = 'color_temp'
    elif (_COLOR_MODES_WITH_RGB & modes) and 'rgb_color' in first_attrs:
        attrs['rgb_color'] = list(first_attrs['rgb_color'])
        attrs['color_mode'] = 'xy' if 'xy' in modes else 'rgb'
    elif 'color_temp' in modes:
        low_k = int(attrs.get('min_color_temp_kelvin', 2000))
        high_k = int(attrs.get('max_color_temp_kelvin', 6500))
        attrs['color_temp_kelvin'] = max(low_k, min(high_k, 2700))
        attrs['color_mode'] = 'color_temp'
    else:
        attrs['color_mode'] = 'brightness'

    return {'state': 'on', 'attributes': attrs}


def _assign_adaptive_switch(light_spec: BaseEntitySpec, switches: Sequence[AdaptiveSwitchSpec]) -> str:
    """Map one light to its closest real Adaptive Lighting switch ID."""
    sw_ids = [s.entity_id for s in switches]
    if not sw_ids:
        return 'switch.adaptive_lighting_default'
    eid = light_spec.entity_id
    if 'shower' in eid:
        for sid in sw_ids:
            if 'shower' in sid:
                return sid
    if 'bathroom' in eid or (light_spec.area_id or '').endswith('bathroom'):
        for sid in sw_ids:
            if 'bathroom' in sid:
                return sid
    if 'lamp' in eid or 'nightstand' in eid or 'closet' in eid or 'bedroom' in eid:
        for sid in sw_ids:
            if 'lamp' in sid:
                return sid
    return sw_ids[0]


def sample_house_episode_state(catalog: HouseCatalog, rng: random.Random) -> HouseCatalogHome:
    """Sample randomized runtime states and forecasts for one episode on the fixed `catalog`."""
    states: dict[str, dict[str, Any]] = {}
    forecasts: dict[tuple[str, str], list[dict[str, Any]]] = {}
    # Deterministic reference timestamp derived from `rng` so validation/train splits never drift with wall clock.
    now_utc = datetime(2026, 6, 15, rng.randint(0, 23), 0, 0, tzinfo=timezone.utc)

    # 1. Sample individual physical lights first, then derive consistent group-light states.
    for spec in catalog.lights:
        if not spec.members:
            states[spec.entity_id] = _sample_single_light_state(spec, rng)
    for spec in catalog.group_lights:
        states[spec.entity_id] = _derive_group_light_state(spec, states)

    # 2. Sample humidifiers within their real hardware mode & humidity bounds.
    for spec in catalog.humidifiers:
        attrs = deepcopy(spec.static_attrs)
        modes = list(attrs.get('available_modes') or ['auto', 'normal', 'sleep'])
        min_h = int(attrs.get('min_humidity', 30))
        max_h = int(attrs.get('max_humidity', 80))
        attrs['mode'] = rng.choice(modes)
        attrs['humidity'] = rng.choice(range(min_h, max_h + 1, 5))
        attrs['current_humidity'] = rng.randint(25, 70)
        states[spec.entity_id] = {'state': rng.choice(['on', 'off']), 'attributes': attrs}

    # 3. Sample visible media players and mirror paired volume/Music Assistant companions (e.g. `tv_2`, `tv_4`).
    companion_by_id = {c.entity_id: c for c in catalog.companion_entities}
    for spec in catalog.media_players:
        attrs = deepcopy(spec.static_attrs)
        is_speaker = spec.device_class == 'speaker'
        mp_state = rng.choice(['playing', 'paused', 'idle', 'off'])
        vol = round(rng.choice(range(10, 75, 5)) / 100, 2)
        muted = rng.random() < 0.20
        attrs['volume_level'] = vol
        attrs['is_volume_muted'] = muted
        if mp_state != 'off':
            title, artist = rng.choice(_MEDIA_TITLES)
            attrs['app_name'] = rng.choice(_SPEAKER_APPS if is_speaker else _TV_APPS)
            if mp_state in ('playing', 'paused'):
                attrs['media_title'] = title
                attrs['media_artist'] = artist
                attrs['media_position'] = rng.randint(30, 1800)
                attrs['media_duration'] = 3600
                attrs['shuffle'] = rng.random() < 0.25
                attrs['repeat'] = rng.choice(['off', 'all', 'one'])
        states[spec.entity_id] = {'state': mp_state, 'attributes': attrs}

        # Ensure paired hidden companions exist in `states` so volume_set and music_assistant.play_media never fail.
        if spec.volume_entity_id:
            comp = companion_by_id.get(spec.volume_entity_id)
            comp_attrs: dict[str, Any] = {
                'friendly_name': comp.friendly_name if comp else spec.friendly_name,
                'volume_level': vol,
                'is_volume_muted': muted,
            }
            states[spec.volume_entity_id] = {'state': mp_state, 'attributes': comp_attrs}
        if spec.ma_entity_id and spec.ma_entity_id != spec.entity_id:
            ma_comp = companion_by_id.get(spec.ma_entity_id)
            ma_attrs: dict[str, Any] = {
                'friendly_name': ma_comp.friendly_name if ma_comp else spec.friendly_name,
                'volume_level': vol,
                'is_volume_muted': muted,
                'mass_player_type': 'player',
            }
            states[spec.ma_entity_id] = {'state': mp_state, 'attributes': ma_attrs}

    # 4. Sample vacuums with real fan speed choices.
    for spec in catalog.vacuums:
        fan_speeds = list(spec.fan_speed_list) or ['light', 'normal', 'deep']
        states[spec.entity_id] = {
            'state': rng.choice(['docked', 'cleaning', 'idle', 'returning']),
            'attributes': {
                'battery_level': rng.randint(20, 100),
                'fan_speed': rng.choice(fan_speeds),
                'fan_speed_list': fan_speeds,
            },
        }

    # 5. Sample scene last-activated timestamps and exposed switches (e.g. Circadian Night Mode).
    for spec in catalog.scenes:
        offset_hours = rng.randint(1, 48)
        states[spec.entity_id] = {
            'state': (now_utc - timedelta(hours=offset_hours)).isoformat(),
            'attributes': {},
        }
    for spec in catalog.entities:
        if spec.domain == 'switch':
            states[spec.entity_id] = {'state': rng.choice(['on', 'off']), 'attributes': {}}

    # 6. Sample automation states for all auto-light links (mostly uniform per link, occasionally mixed).
    for al in catalog.auto_lights:
        roll = rng.random()
        if roll < 0.65:
            for aid in al.automations:
                states[aid] = {'state': 'on', 'attributes': {}}
        elif roll < 0.90:
            for aid in al.automations:
                states[aid] = {'state': 'off', 'attributes': {}}
        else:
            for aid in al.automations:
                states[aid] = {'state': rng.choice(['on', 'off']), 'attributes': {}}

    # 7. Populate real Adaptive Lighting switches so `adaptive` commands work on every controllable light.
    sw_manual: dict[str, list[str]] = {
        sw.entity_id: [] for sw in catalog.adaptive_lighting_switches
    }
    if not sw_manual:
        sw_manual['switch.adaptive_lighting_default'] = []

    ring_id = status_ring_entity_id()
    for spec in catalog.lights:
        if spec.entity_id == ring_id:
            continue
        target_sw = _assign_adaptive_switch(spec, catalog.adaptive_lighting_switches)
        sw_manual.setdefault(target_sw, []).append(spec.entity_id)

    for sw_id, manual_lights in sw_manual.items():
        states[sw_id] = {
            'state': 'on',
            'attributes': {'manual_control': manual_lights},
        }

    # 8. Sample coherent current + 48h hourly + 7d daily weather using an isolated child RNG.
    w_rng = random.Random(rng.getrandbits(64))
    base_temp_c = w_rng.randint(-12, 30)
    base_cond = w_rng.choice(_WEATHER_CONDS)
    base_humidity = w_rng.randint(30, 88)
    base_wind = w_rng.randint(3, 35)
    base_cloud = w_rng.choice([0, 15, 35, 60, 85, 100])
    base_rain_prob = w_rng.choice([50, 70, 90]) if base_cond in ('rainy', 'snowy') else w_rng.choice([0, 10, 20, 40])
    base_precip = round(w_rng.uniform(0.5, 6.0), 1) if base_cond in ('rainy', 'snowy') else 0.0

    for idx, spec in enumerate(catalog.weather_bases):
        t_unit = spec.temperature_unit or '°C'
        w_unit = spec.wind_speed_unit or 'km/h'
        delta = 0 if idx == 0 else w_rng.choice([-1, 0, 1])
        cur_temp = float(base_temp_c + delta)
        cur_hum = max(15, min(100, base_humidity + w_rng.randint(-5, 5)))
        cur_wind = max(0, base_wind + w_rng.randint(-3, 3))
        cur_feels = round(cur_temp + w_rng.uniform(-4.0, 2.5), 1)
        states[spec.entity_id] = {
            'state': base_cond,
            'attributes': {
                'temperature': cur_temp,
                'apparent_temperature': cur_feels,
                'temperature_unit': t_unit,
                'humidity': cur_hum,
                'wind_speed': cur_wind,
                'wind_speed_unit': w_unit,
                'cloud_coverage': base_cloud,
                'precipitation_probability': base_rain_prob,
                'precipitation': base_precip,
                'precipitation_unit': 'mm',
            },
        }

        hourly_entries: list[dict[str, Any]] = []
        for h in range(1, 49):
            h_cond = w_rng.choice(_WEATHER_CONDS)
            h_temp = round(cur_temp + w_rng.randint(-5, 5), 1)
            h_prob = w_rng.choice([40, 60, 80, 95]) if h_cond in ('rainy', 'snowy') else w_rng.choice([0, 10, 20, 30])
            h_precip = round(w_rng.uniform(0.4, 5.0), 1) if h_cond in ('rainy', 'snowy') else 0.0
            entry: dict[str, Any] = {
                'datetime': (now_utc + timedelta(hours=h)).isoformat(),
                'temperature': h_temp,
                'apparent_temperature': round(h_temp + w_rng.uniform(-3.5, 2.0), 1),
                'condition': h_cond,
                'cloud_coverage': w_rng.choice([0, 20, 45, 70, 95]),
                'precipitation_probability': h_prob,
                'precipitation': h_precip,
                'humidity': max(20, min(100, cur_hum + w_rng.randint(-10, 10))),
                'wind_speed': max(0, cur_wind + w_rng.randint(-5, 8)),
            }
            hourly_entries.append(entry)

        daily_entries: list[dict[str, Any]] = []
        for d in range(7):
            d_cond = w_rng.choice(_WEATHER_CONDS)
            hi = round(cur_temp + w_rng.randint(1, 7), 1)
            lo = round(cur_temp - w_rng.randint(3, 9), 1)
            d_prob = w_rng.choice([50, 70, 85, 95]) if d_cond in ('rainy', 'snowy') else w_rng.choice([0, 10, 20, 35])
            d_precip = round(w_rng.uniform(1.0, 12.0), 1) if d_cond in ('rainy', 'snowy') else 0.0
            daily_entries.append({
                'datetime': (now_utc + timedelta(days=d)).isoformat(),
                'temperature': hi,
                'templow': lo,
                'apparent_temperature': round(hi + w_rng.uniform(-3.0, 2.5), 1),
                'condition': d_cond,
                'cloud_coverage': w_rng.choice([10, 30, 55, 80, 100]),
                'precipitation_probability': d_prob,
                'precipitation': d_precip,
                'humidity': max(20, min(100, cur_hum + w_rng.randint(-10, 10))),
                'wind_speed': max(0, cur_wind + w_rng.randint(-5, 10)),
            })

        forecasts[(spec.entity_id, 'hourly')] = hourly_entries
        forecasts[(spec.entity_id, 'daily')] = daily_entries

    # 9. Optional pending timer(s).
    pending_timers = [rng.choice([5, 10, 15, 25])] if rng.random() < 0.40 else []

    return HouseCatalogHome(
        catalog=catalog,
        initial_states=states,
        forecasts=forecasts,
        pending_timer_minutes=pending_timers,
    )


# ---------------------------------------------------------------------------
# CLI Helper (`python -m training.agentic.house_catalog --refresh`)
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description='Snapshot or inspect the exact Home Assistant house catalog.')
    parser.add_argument('--refresh', action='store_true', help='Re-snapshot live Home Assistant into JSON')
    parser.add_argument('--out', type=Path, default=DEFAULT_CATALOG_PATH, help='Catalog JSON path')
    args = parser.parse_args()

    if args.refresh:
        cat = refresh_house_catalog(args.out)
        print(
            f'Refreshed {args.out}: {len(cat.catalog_entity_order)} HA entities '
            f'(+ harness.timer = {len(cat.catalog_entity_order) + 1}), '
            f'{len(cat.areas)} areas, {len(cat.auto_lights)} auto-lights'
        )
    else:
        cat = load_house_catalog(args.out)
        print(
            f'Loaded {args.out}: {len(cat.catalog_entity_order)} HA entities '
            f'(+ harness.timer = {len(cat.catalog_entity_order) + 1}), '
            f'{len(cat.areas)} areas, {len(cat.auto_lights)} auto-lights '
            f'(snapshot_at={cat.snapshot_at})'
        )


if __name__ == '__main__':
    main()
