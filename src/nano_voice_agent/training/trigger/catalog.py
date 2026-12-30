"""Real and synthetic Home Assistant catalogs with strictly split-disjoint vocabularies."""

from __future__ import annotations

import copy
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nano_voice_agent.runtime.trigger.types import (
    AUG_EXCLUDED_ENTITIES,
    CATALOG_PATH,
    HOUSE_SPACE_PATH,
    SEED,
    default_entity_aliases,
    default_entity_capabilities,
    format_entity_text,
)

_SLUG_RE = re.compile(r'[^a-z0-9]+')

# Strictly disjoint synthetic vocabularies per split so val/test measure unseen-catalog generalization.
# Every room, person, fixture, scene, media player, source, sound mode, humidifier, mode, vacuum, and
# weather name is disjoint across 'train', 'val', and 'test' (and avoids real-home names in val/test).
SPLIT_VOCABULARIES: dict[str, dict[str, Any]] = {
    'train': {
        'rooms': (
            ('foyer', 'Foyer', ('foyer', 'front entry', 'entryway')),
            ('parlor', 'Parlor', ('parlor', 'front room')),
            ('pantry', 'Pantry', ('pantry', 'food pantry')),
            ('mudroom', 'Mudroom', ('mudroom', 'mud room')),
            ('sunroom', 'Sunroom', ('sunroom', 'sun room')),
            ('loft', 'Loft', ('loft', 'upstairs loft')),
            ('nursery', 'Nursery', ('nursery', 'baby room')),
            ('laundry', 'Laundry Room', ('laundry room', 'laundry')),
            ('garage', 'Garage', ('garage', 'car garage')),
            ('basement', 'Basement', ('basement', 'downstairs')),
            ('attic', 'Attic', ('attic', 'top floor')),
            ('patio', 'Patio', ('patio', 'back patio')),
            ('balcony', 'Balcony', ('balcony', 'upper balcony')),
            ('cellar', 'Cellar', ('cellar', 'wine cellar')),
            ('corridor', 'Corridor', ('corridor', 'main corridor')),
            ('playroom', 'Playroom', ('playroom', 'play room')),
        ),
        'persons': (
            'Alice', 'Bruno', 'Clara', 'Devon', 'Elena', 'Felix',
            'Grace', 'Henry', 'Iris', 'Jonah', 'Kira', 'Lucas',
        ),
        'fixtures': (
            'Sconce', 'Chandelier', 'Pendant', 'Floor Lamp', 'Track Light',
            'Ceiling Light', 'Wall Washer', 'Reading Lamp', 'Accent Strip', 'Desk Lamp',
        ),
        'scenes': (
            'Movie Night', 'Morning Boost', 'Dinner Party', 'Cozy Evening',
            'Deep Focus', 'Sunset Glow', 'Wake Up', 'Party Vibes',
            'Game Time', 'Late Night', 'Bright Clean', 'Relax Mode',
        ),
        'media_players': (
            'Projector', 'Soundbar', 'Stereo Receiver', 'Living Display', 'Smart Screen', 'Home Theater',
        ),
        'media_sources': (
            'HDMI 1', 'HDMI 2', 'Apple TV', 'PlayStation', 'Bluetooth', 'Cable Box', 'AirPlay', 'Optical',
        ),
        'sound_modes': (
            'Cinema', 'Music', 'Sports', 'Night', 'Surround', 'Direct',
        ),
        'humidifiers': (
            'Mist Tower', 'Air Humidifier', 'Vaporizer', 'Cool Mist',
        ),
        'humidifier_modes': (
            'auto', 'manual', 'sleep', 'turbo', 'eco',
        ),
        'vacuums': (
            'Roborock', 'Sweeper Bot', 'Floor Rover', 'Dusty', 'CleanBot', 'Mop Rover',
        ),
        'weathers': (
            'Local Forecast', 'Home Weather', 'City Sky', 'Neighborhood Weather',
        ),
    },
    'val': {
        'rooms': (
            ('study', 'Study', ('study', 'home study')),
            ('solarium', 'Solarium', ('solarium', 'glass room')),
            ('veranda', 'Veranda', ('veranda', 'front veranda')),
            ('conservatory', 'Conservatory', ('conservatory', 'garden room')),
            ('atelier', 'Atelier', ('atelier', 'art studio')),
            ('alcove', 'Alcove', ('alcove', 'reading alcove')),
            ('vestibule', 'Vestibule', ('vestibule', 'side entry')),
            ('terrace', 'Terrace', ('terrace', 'roof terrace')),
        ),
        'persons': (
            'Margo', 'Nolan', 'Olive', 'Percy', 'Quinn', 'Rowan',
        ),
        'fixtures': (
            'Lantern', 'Torchiere', 'Globe Light', 'Cove Light',
            'Table Lamp', 'Vanity Bar', 'Recessed Can', 'Spot Beam',
        ),
        'scenes': (
            'Cinema Chill', 'Dawn Warmth', 'Supper Time', 'Fireside Calm',
            'Study Sprint', 'Twilight Hue', 'Early Rise', 'Weekend Lounge',
        ),
        'media_players': (
            'OLED Monitor', 'Amplifier', 'AV Deck', 'Wall Cinema',
        ),
        'media_sources': (
            'DisplayPort', 'Roku Ultra', 'Nintendo Switch', 'Chromecast', 'AUX Line', 'Coaxial',
        ),
        'sound_modes': (
            'Dolby Atmos', 'Dialogue', 'Concert', 'Flat', 'Bass Boost', 'Clear Voice',
        ),
        'humidifiers': (
            'Evaporator', 'Hydra Unit', 'Dew Maker', 'Climate Mister',
        ),
        'humidifier_modes': (
            'smart', 'steady', 'quiet', 'boost', 'night',
        ),
        'vacuums': (
            'Eufy Bot', 'Tidy Scout', 'Whisker Vac', 'Glide Cleaner',
        ),
        'weathers': (
            'Regional Meteo', 'Valley Forecast', 'Town Outlook',
        ),
    },
    'test': {
        'rooms': (
            ('library', 'Library', ('library', 'book room')),
            ('gallery', 'Gallery', ('gallery', 'hall gallery')),
            ('lounge', 'Lounge', ('lounge', 'media lounge')),
            ('workshop', 'Workshop', ('workshop', 'tool shop')),
            ('breezeway', 'Breezeway', ('breezeway', 'covered walkway')),
            ('mezzanine', 'Mezzanine', ('mezzanine', 'upper landing')),
            ('porch', 'Porch', ('porch', 'screened porch')),
            ('greenhouse', 'Greenhouse', ('greenhouse', 'plant room')),
        ),
        'persons': (
            'Soren', 'Tessa', 'Uriel', 'Verna', 'Wyatt', 'Zelda',
        ),
        'fixtures': (
            'Uplight', 'Swag Lamp', 'Flush Mount', 'Task Lamp',
            'Picture Light', 'Neon Tube', 'Bollard Light', 'Halo Ring',
        ),
        'scenes': (
            'Theater Dark', 'Sunrise Crisp', 'Banquet Bright', 'Amber Unwind',
            'Flow State', 'Dusk Mellow', 'First Light', 'Midnight Dim',
        ),
        'media_players': (
            'Laser Screen', 'HiFi Console', 'Turntable Hub', 'Studio Monitor',
        ),
        'media_sources': (
            'USB-C Video', 'Fire Cube', 'Xbox Series', 'Sonos Line', 'Phono Input', 'ARC Audio',
        ),
        'sound_modes': (
            'Studio Ref', 'Theater Max', 'Acoustic', 'Late Whisper', 'Spatial 3D', 'Pure Audio',
        ),
        'humidifiers': (
            'Moisture Dock', 'Steam Diffuser', 'Aero Mist', 'Hygro Station',
        ),
        'humidifier_modes': (
            'adaptive', 'custom', 'whisper', 'rapid', 'saver',
        ),
        'vacuums': (
            'Dreame Bot', 'Sweep Droid', 'Orbit Vac', 'Sparkle Rover',
        ),
        'weathers': (
            'Metro Weather', 'District Sky', 'Coastal Forecast',
        ),
    },
}


def _slug(text: str) -> str:
    """Normalize a display label into a Home Assistant snake_case slug."""
    return _SLUG_RE.sub('_', text.strip().lower()).strip('_')


def _dedup_forms(forms: list[str]) -> tuple[str, ...]:
    """Deduplicate spoken forms while preserving first-seen casing and order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in forms:
        cleaned = ' '.join(str(raw).strip().split())
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            ordered.append(cleaned)
    return tuple(ordered)


@dataclass(frozen=True)
class EntitySpec:
    """Immutable metadata for one real or synthetic Home Assistant entity."""

    entity_id: str
    friendly_name: str
    target_label: str
    domain: str
    entity_class: str
    area_id: str | None
    area_name: str | None
    spoken_forms: tuple[str, ...] = ()
    sample_attrs: dict[str, Any] = field(default_factory=dict)
    requires_explicit_person: bool = False
    person_tokens: tuple[str, ...] = ()

    @property
    def runtime_aliases(self) -> tuple[str, ...]:
        """Deterministic aliases reproducible at runtime from HA entity metadata alone."""
        return default_entity_aliases(
            self.entity_id,
            self.friendly_name,
            self.target_label,
            self.domain,
            self.area_name or '',
        )

    @property
    def runtime_capabilities(self) -> str:
        """Deterministic capabilities string reproducible at runtime from HA entity metadata."""
        sensors = str(self.sample_attrs.get('sensors') or '')
        return default_entity_capabilities(self.entity_id, self.domain, sensors=sensors)

    @property
    def canonical_text(self) -> str:
        """Canonical Stage-2 key text matching `format_entity_text`."""
        return format_entity_text(
            self.entity_id,
            self.target_label or self.friendly_name,
            self.domain,
            self.area_name or '',
            aliases=self.runtime_aliases,
            capabilities=self.runtime_capabilities,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this entity spec into a JSON-compatible dictionary."""
        return {
            'entity_id': self.entity_id,
            'friendly_name': self.friendly_name,
            'target_label': self.target_label,
            'domain': self.domain,
            'entity_class': self.entity_class,
            'area_id': self.area_id,
            'area_name': self.area_name,
            'spoken_forms': list(self.spoken_forms),
            'aliases': list(self.runtime_aliases),
            'capabilities': self.runtime_capabilities,
            'text': self.canonical_text,
            'sample_attrs': copy.deepcopy(self.sample_attrs),
            'requires_explicit_person': self.requires_explicit_person,
            'person_tokens': list(self.person_tokens),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EntitySpec:
        """Reconstruct an `EntitySpec` from a serialized dictionary."""
        return cls(
            entity_id=str(data['entity_id']),
            friendly_name=str(data['friendly_name']),
            target_label=str(data.get('target_label') or data['friendly_name']),
            domain=str(data['domain']),
            entity_class=str(data['entity_class']),
            area_id=data.get('area_id'),
            area_name=data.get('area_name'),
            spoken_forms=tuple(str(s) for s in (data.get('spoken_forms') or ())),
            sample_attrs=copy.deepcopy(dict(data.get('sample_attrs') or {})),
            requires_explicit_person=bool(data.get('requires_explicit_person', False)),
            person_tokens=tuple(str(t) for t in (data.get('person_tokens') or ())),
        )


@dataclass(frozen=True)
class CatalogSpec:
    """Immutable specification of one home's areas and entities."""

    catalog_id: str
    split: str
    areas: dict[str, str]
    entities: tuple[EntitySpec, ...]

    def by_id(self) -> dict[str, EntitySpec]:
        """Map each `entity_id` in this catalog to its `EntitySpec`."""
        return {entity.entity_id: entity for entity in self.entities}

    def by_domain(self, domain: str) -> tuple[EntitySpec, ...]:
        """Return all entities in this catalog belonging to `domain`."""
        return tuple(entity for entity in self.entities if entity.domain == domain)

    def shuffled(self, rng: random.Random) -> CatalogSpec:
        """Return a copy of this catalog with its entity ordering shuffled."""
        items = list(self.entities)
        rng.shuffle(items)
        return CatalogSpec(
            catalog_id=self.catalog_id,
            split=self.split,
            areas=dict(self.areas),
            entities=tuple(items),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this catalog into a JSON-compatible dictionary."""
        return {
            'catalog_id': self.catalog_id,
            'split': self.split,
            'areas': dict(self.areas),
            'entities': [entity.to_dict() for entity in self.entities],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CatalogSpec:
        """Reconstruct a `CatalogSpec` from a serialized dictionary."""
        return cls(
            catalog_id=str(data['catalog_id']),
            split=str(data['split']),
            areas={str(k): str(v) for k, v in (data.get('areas') or {}).items()},
            entities=tuple(EntitySpec.from_dict(item) for item in (data.get('entities') or ())),
        )


def load_real_catalog(
    catalog_path: Path | str = CATALOG_PATH,
    house_space_path: Path | str = HOUSE_SPACE_PATH,
) -> CatalogSpec:
    """Load the real Home Assistant catalog and merge spoken forms from `house_space.json`."""
    cat_path = Path(catalog_path)
    hs_path = Path(house_space_path)
    raw = json.loads(cat_path.read_text(encoding='utf-8'))
    areas: dict[str, str] = {str(k): str(v) for k, v in (raw.get('areas') or {}).items()}

    # Load optional spoken-form aliases from house_space.json
    spoken_map: dict[str, list[str]] = {}
    if hs_path.exists():
        hs_raw = json.loads(hs_path.read_text(encoding='utf-8'))
        spoken_map = dict(hs_raw.get('spoken_forms') or {})

    # Convert every non-excluded entity while folding top-level metadata into sample_attrs
    entities: list[EntitySpec] = []
    for entity_id, meta in (raw.get('entities') or {}).items():
        if entity_id in AUG_EXCLUDED_ENTITIES:
            continue

        sample_attrs = copy.deepcopy(dict(meta.get('sample_attrs') or {}))
        if 'lights' in meta:
            sample_attrs['lights'] = [
                {'entity_id': str(light['entity_id']), 'friendly_name': str(light['friendly_name'])}
                for light in (meta['lights'] or [])
                if light.get('entity_id') not in AUG_EXCLUDED_ENTITIES
            ]
        if 'sensors' in meta:
            sample_attrs['sensors'] = str(meta['sensors'])
        if 'automations' in meta:
            sample_attrs['automations'] = [str(a) for a in (meta['automations'] or [])]
        if 'volume_entity_id' in meta:
            sample_attrs['volume_entity_id'] = str(meta['volume_entity_id'])
        if meta.get('entity_class') == 'VacuumEntity' and 'areas' not in sample_attrs:
            sample_attrs['areas'] = dict(areas)

        friendly_name = str(meta.get('friendly_name') or entity_id)
        target_label = str(meta.get('target_label') or friendly_name)
        raw_forms = list(spoken_map.get(entity_id) or [])
        if not raw_forms:
            raw_forms.append(friendly_name)

        entities.append(
            EntitySpec(
                entity_id=str(entity_id),
                friendly_name=friendly_name,
                target_label=target_label,
                domain=str(meta['domain']),
                entity_class=str(meta['entity_class']),
                area_id=meta.get('area_id'),
                area_name=meta.get('area_name'),
                spoken_forms=_dedup_forms(raw_forms),
                sample_attrs=sample_attrs,
                requires_explicit_person=bool(meta.get('requires_explicit_person', False)),
                person_tokens=tuple(str(t).lower() for t in (meta.get('person_tokens') or ())),
            )
        )

    return CatalogSpec(
        catalog_id='real_home',
        split='real',
        areas=areas,
        entities=tuple(entities),
    )


def _build_synthetic_home(split: str, index: int, rng: random.Random) -> CatalogSpec:
    """Build one synthetic home catalog drawing exclusively from `SPLIT_VOCABULARIES[split]`."""
    vocab = SPLIT_VOCABULARIES[split]
    entities: list[EntitySpec] = []

    # Sample 4-8 areas from this split's disjoint room pool
    room_pool = list(vocab['rooms'])
    n_areas = rng.randint(4, min(8, len(room_pool)))
    chosen_rooms = rng.sample(room_pool, k=n_areas)
    areas: dict[str, str] = {area_id: area_name for area_id, area_name, _ in chosen_rooms}
    room_aliases: dict[str, tuple[str, ...]] = {area_id: aliases for area_id, _, aliases in chosen_rooms}

    # Pick 2-3 household persons for person-owned lights
    persons = rng.sample(list(vocab['persons']), k=min(3, len(vocab['persons'])))
    person_slots_remaining = rng.randint(1, 2)

    # Create 2-4 LightEntity per area + one AreaLightsEntity per area
    all_home_lights: list[EntitySpec] = []
    for area_idx, (area_id, area_name, aliases) in enumerate(chosen_rooms):
        n_lights = rng.randint(2, 4)
        fixtures = rng.sample(list(vocab['fixtures']), k=n_lights)
        area_lights: list[EntitySpec] = []

        for light_idx, fixture in enumerate(fixtures):
            is_person_light = (
                person_slots_remaining > 0
                and light_idx == n_lights - 1
                and (area_idx < 2 or rng.random() < 0.4)
            )
            if is_person_light:
                person = persons[(area_idx + light_idx) % len(persons)]
                person_slots_remaining -= 1
                friendly_name = f"{person}'s {fixture}"
                entity_id = f'light.{_slug(person)}_{_slug(area_id)}_{_slug(fixture)}'
                forms = _dedup_forms([
                    friendly_name,
                    f'{person} {fixture.lower()}',
                    f"{person}'s {area_name.lower()} {fixture.lower()}",
                    f'{person} {area_name.lower()} light',
                ])
                req_person = True
                person_tokens = (person.lower(),)
            else:
                friendly_name = f'{area_name} {fixture}'
                entity_id = f'light.{area_id}_{_slug(fixture)}'
                forms = _dedup_forms([
                    friendly_name.lower(),
                    friendly_name,
                    *[f'{alias} {fixture.lower()}' for alias in aliases],
                    fixture.lower(),
                ])
                req_person = False
                person_tokens = ()

            min_k = rng.choice((2000, 2200, 2700))
            max_k = rng.choice((5000, 6000, 6500))
            light_spec = EntitySpec(
                entity_id=entity_id,
                friendly_name=friendly_name,
                target_label=friendly_name,
                domain='light',
                entity_class='LightEntity',
                area_id=area_id,
                area_name=area_name,
                spoken_forms=forms,
                sample_attrs={
                    'min_color_temp_kelvin': min_k,
                    'max_color_temp_kelvin': max_k,
                    'supported_features': 44,
                },
                requires_explicit_person=req_person,
                person_tokens=person_tokens,
            )
            area_lights.append(light_spec)
            all_home_lights.append(light_spec)
            entities.append(light_spec)

        # AreaLightsEntity covering every light in this area
        area_forms = _dedup_forms([
            f'{area_name.lower()} lights',
            f'the {area_name} lights',
            f'all lights in the {area_name.lower()}',
            *[f'{alias} lights' for alias in aliases],
        ])
        entities.append(
            EntitySpec(
                entity_id=area_id,
                friendly_name=area_name,
                target_label=f'All lights in the {area_name}',
                domain='light',
                entity_class='AreaLightsEntity',
                area_id=area_id,
                area_name=area_name,
                spoken_forms=area_forms,
                sample_attrs={
                    'lights': [
                        {'entity_id': light.entity_id, 'friendly_name': light.friendly_name}
                        for light in area_lights
                    ]
                },
            )
        )

    # Whole-house AllLightsEntity
    entities.append(
        EntitySpec(
            entity_id='all_lights',
            friendly_name='All lights',
            target_label='All lights',
            domain='light',
            entity_class='AllLightsEntity',
            area_id=None,
            area_name=None,
            spoken_forms=('all lights', 'all the lights', 'every light', 'house lights'),
            sample_attrs={
                'lights': [
                    {'entity_id': light.entity_id, 'friendly_name': light.friendly_name}
                    for light in all_home_lights
                ]
            },
        )
    )

    # 1-2 MediaPlayerEntity instances with dynamic source_list and sound_mode_list
    n_media = rng.randint(1, 2)
    media_names = rng.sample(list(vocab['media_players']), k=n_media)
    media_areas = rng.sample(chosen_rooms, k=n_media)
    for mp_name, (area_id, area_name, aliases) in zip(media_names, media_areas):
        sources = rng.sample(list(vocab['media_sources']), k=rng.randint(3, min(5, len(vocab['media_sources']))))
        sound_modes = rng.sample(list(vocab['sound_modes']), k=rng.randint(2, min(4, len(vocab['sound_modes']))))
        friendly = mp_name if n_media == 1 else f'{area_name} {mp_name}'
        forms = _dedup_forms([
            friendly.lower(),
            mp_name.lower(),
            f'{area_name.lower()} {mp_name.lower()}',
            *[f'{alias} {mp_name.lower()}' for alias in aliases],
        ])
        entities.append(
            EntitySpec(
                entity_id=f'media_player.{area_id}_{_slug(mp_name)}',
                friendly_name=friendly,
                target_label=friendly,
                domain='media_player',
                entity_class='MediaPlayerEntity',
                area_id=area_id,
                area_name=area_name,
                spoken_forms=forms,
                sample_attrs={
                    'source_list': sources,
                    'sound_mode_list': sound_modes,
                    'supported_features': 153529,
                },
            )
        )

    # 1-2 HumidifierEntity instances with dynamic modes and humidity bounds
    n_hum = rng.randint(1, 2)
    hum_names = rng.sample(list(vocab['humidifiers']), k=n_hum)
    hum_areas = rng.sample(chosen_rooms, k=n_hum)
    for hum_name, (area_id, area_name, aliases) in zip(hum_names, hum_areas):
        modes = rng.sample(list(vocab['humidifier_modes']), k=rng.randint(3, min(4, len(vocab['humidifier_modes']))))
        min_h = rng.choice((25, 30, 35))
        max_h = rng.choice((70, 75, 80, 85))
        friendly = f'{area_name} {hum_name}' if n_hum > 1 else hum_name
        forms = _dedup_forms([
            friendly.lower(),
            hum_name.lower(),
            f'{area_name.lower()} humidifier',
            'humidifier',
            *[f'{alias} {hum_name.lower()}' for alias in aliases],
        ])
        entities.append(
            EntitySpec(
                entity_id=f'humidifier.{area_id}_{_slug(hum_name)}',
                friendly_name=friendly,
                target_label=friendly,
                domain='humidifier',
                entity_class='HumidifierEntity',
                area_id=area_id,
                area_name=area_name,
                spoken_forms=forms,
                sample_attrs={
                    'available_modes': modes,
                    'min_humidity': min_h,
                    'max_humidity': max_h,
                    'supported_features': 1,
                },
            )
        )

    # 1 VacuumEntity covering every area in this home
    vac_name = rng.choice(vocab['vacuums'])
    vac_area_id, vac_area_name, _ = chosen_rooms[0]
    entities.append(
        EntitySpec(
            entity_id=f'vacuum.{_slug(vac_name)}',
            friendly_name=vac_name,
            target_label=vac_name,
            domain='vacuum',
            entity_class='VacuumEntity',
            area_id=vac_area_id,
            area_name=vac_area_name,
            spoken_forms=_dedup_forms([vac_name.lower(), vac_name, 'vacuum', 'robot vacuum', 'vacuum cleaner']),
            sample_attrs={
                'areas': dict(areas),
                'supported_features': 29500,
            },
        )
    )

    # 2-4 SceneEntity instances
    n_scenes = rng.randint(2, 4)
    for scene_name in rng.sample(list(vocab['scenes']), k=n_scenes):
        entities.append(
            EntitySpec(
                entity_id=f'scene.{_slug(scene_name)}',
                friendly_name=scene_name,
                target_label=scene_name,
                domain='scene',
                entity_class='SceneEntity',
                area_id=None,
                area_name=None,
                spoken_forms=_dedup_forms([scene_name, scene_name.lower(), f'{scene_name.lower()} scene']),
                sample_attrs={},
            )
        )

    # 2-3 AutoLightsEntity instances + auto_lights.all
    n_auto = rng.randint(2, 3)
    auto_candidates = [light for light in all_home_lights if not light.requires_explicit_person]
    if len(auto_candidates) < n_auto:
        auto_candidates = list(all_home_lights)
    auto_targets = rng.sample(auto_candidates, k=min(n_auto, len(auto_candidates)))
    all_auto_ids: list[str] = []
    for light in auto_targets:
        light_slug = light.entity_id.removeprefix('light.')
        has_door = rng.random() < 0.35
        sensors = 'motion sensor and door sensor' if has_door else 'motion sensor'
        auto_ids = [f'automation.{light_slug}_on', f'automation.{light_slug}_off']
        all_auto_ids.extend(auto_ids)
        friendly = f'Automatic lights for the {light.friendly_name}'
        area_aliases = room_aliases.get(light.area_id or '', ())
        forms = _dedup_forms([
            friendly,
            f'{light.friendly_name.lower()} automatic lights',
            f'{light.friendly_name.lower()} auto lights',
            f'{light.friendly_name.lower()} motion sensor',
            *[f'{alias} automatic lights' for alias in area_aliases],
        ])
        entities.append(
            EntitySpec(
                entity_id=f'auto_lights.{light_slug}',
                friendly_name=friendly,
                target_label=f'{friendly}: pause or resume the {sensors} turning them on and off by themselves',
                domain='automation',
                entity_class='AutoLightsEntity',
                area_id=None,
                area_name=None,
                spoken_forms=forms,
                sample_attrs={'sensors': sensors, 'automations': auto_ids},
                requires_explicit_person=light.requires_explicit_person,
                person_tokens=light.person_tokens,
            )
        )

    entities.append(
        EntitySpec(
            entity_id='auto_lights.all',
            friendly_name='All automatic lights',
            target_label='All automatic lights: pause or resume the motion and door sensors turning them on and off by themselves',
            domain='automation',
            entity_class='AutoLightsEntity',
            area_id=None,
            area_name=None,
            spoken_forms=('all automatic lights', 'all auto lights', 'automatic lights', 'motion sensors'),
            sample_attrs={'sensors': 'motion and door sensors', 'automations': all_auto_ids},
        )
    )

    # 1 TimerEntity
    entities.append(
        EntitySpec(
            entity_id='harness.timer',
            friendly_name='Timer',
            target_label='Timer: set, cancel, or change a timer',
            domain='timer',
            entity_class='TimerEntity',
            area_id=None,
            area_name=None,
            spoken_forms=('timer', 'timers', 'alarm timer'),
            sample_attrs={},
        )
    )

    # 1 WeatherEntity
    weather_name = rng.choice(vocab['weathers'])
    entities.append(
        EntitySpec(
            entity_id=f'weather.{_slug(weather_name)}',
            friendly_name=weather_name,
            target_label=f'Weather: current conditions and forecast ({weather_name})',
            domain='weather',
            entity_class='WeatherEntity',
            area_id=None,
            area_name=None,
            spoken_forms=_dedup_forms([
                'the weather', 'weather', 'weather forecast', 'outside temperature', weather_name.lower(),
            ]),
            sample_attrs={'supported_features': 3},
        )
    )

    return CatalogSpec(
        catalog_id=f'synth_{split}_{index:02d}',
        split=split,
        areas=areas,
        entities=tuple(entities),
    )


def generate_synthetic_homes(
    *,
    n_train: int = 16,
    n_val: int = 4,
    n_test: int = 4,
    seed: int = SEED,
) -> dict[str, list[CatalogSpec]]:
    """Generate synthetic home catalogs across `train`, `val`, and `test` with disjoint vocabularies."""
    rng = random.Random(seed)
    counts = {'train': n_train, 'val': n_val, 'test': n_test}
    return {
        split: [_build_synthetic_home(split, i, rng) for i in range(count)]
        for split, count in counts.items()
    }


def save_catalogs(catalogs_by_split: dict[str, list[CatalogSpec]], path: Path | str) -> None:
    """Write split-grouped catalogs to a JSON file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        split: [catalog.to_dict() for catalog in catalogs]
        for split, catalogs in catalogs_by_split.items()
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding='utf-8')


def load_catalogs(path: Path | str) -> dict[str, list[CatalogSpec]]:
    """Load split-grouped catalogs previously saved with `save_catalogs`."""
    in_path = Path(path)
    raw = json.loads(in_path.read_text(encoding='utf-8'))
    return {
        str(split): [CatalogSpec.from_dict(item) for item in catalogs]
        for split, catalogs in raw.items()
    }


__all__ = [
    'CatalogSpec',
    'EntitySpec',
    'SPLIT_VOCABULARIES',
    'generate_synthetic_homes',
    'load_catalogs',
    'load_real_catalog',
    'save_catalogs',
]
