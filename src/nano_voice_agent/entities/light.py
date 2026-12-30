"""Single, area-group, and whole-house Home Assistant light entities."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
import json
import os
from typing import TYPE_CHECKING, Any

from nano_voice_agent.entities.entity import Access, EntityData, Entities, Entity, Enum, Levels, POWER, Property, ServiceCall, EntityValue, Trigger, WriteResult, at

if TYPE_CHECKING:
    from nano_voice_agent.runtime.ha_adapter import HATools

# Saturated, full-value sRGB lighting palette (CSS3 names like pink, orange, green, and purple
# are screen pigments that look washed out, dim, or hue-shifted on emissive LEDs).
_COLOR_RGB: dict[str, tuple[int, int, int]] = {
    'red': (255, 0, 0),
    'green': (0, 255, 0),
    'blue': (0, 0, 255),
    'yellow': (255, 200, 0),
    'purple': (160, 0, 255),
    'orange': (255, 130, 0),
    'pink': (255, 0, 128),
}

# Raw-RGB lights (e.g. Govee) drive LED PWM linearly, whereas Home Assistant gamma-decodes RGB
# before converting to CIE xy; linearizing sRGB keeps raw-RGB and xy lights perceptually aligned.
_RGB_GAMMA = 2.2

COLORS = list(_COLOR_RGB)

BRIGHTNESS = Levels({
    'sleep': (5, 'Sleep, the lowest night light'),
    'dim': (25, 'Dim, a soft low light'),
    'medium': (50, 'Medium, half brightness'),
    'bright': (75, 'Bright'),
    'brightest': (100, 'Brightest, full brightness'),
}, unit='%')

TEMPERATURE = Levels({
    'candlelight': (2000, 'Candlelight, the warmest orange glow'),
    'warm': (2700, 'Warm white, like a household bulb'),
    'neutral': (4000, 'Neutral white'),
    'cool': (5000, 'Cool white, slightly blue'),
    'daylight': (6500, 'Daylight, the coolest and bluest white'),
}, unit='K')

_TEMPERATURE_NAMES = {kelvin: name for name, (kelvin, _) in TEMPERATURE.levels.items()}
_BRIGHTNESS_LEVELS: tuple[tuple[str, int], ...] = tuple((name, pct) for name, (pct, _) in BRIGHTNESS.levels.items())
_TEMP_LEVELS: tuple[tuple[str, int], ...] = tuple((name, kelvin) for name, (kelvin, _) in TEMPERATURE.levels.items())
_BRIGHTNESS_STEP_TOLERANCE = 3
_TEMP_STEP_TOLERANCE = 150


def _step_ordered_level(
    levels: Sequence[tuple[str, int]],
    current: int,
    direction: str,
    *,
    tolerance: int,
) -> str:
    """Pick the next higher ('up') or lower ('down') named level relative to `current`."""
    if direction == 'up':
        for name, val in levels:
            if val > current + tolerance:
                return name
        return levels[-1][0]
    for name, val in reversed(levels):
        if val < current - tolerance:
            return name
    return levels[0][0]


def _resolve_light_values(
    raw_values: dict[str, Any],
    live_state: tuple[bool, int | None, int | None, int, int],
) -> dict[str, Any]:
    """Resolve `power='toggle'`, `brightness_step`, and `temperature_step` against live light state."""
    is_on, brightness_pct, temp_k, low_k, high_k = live_state
    resolved = dict(raw_values)

    # Resolve power='toggle' by inverting the current on/off state.
    if resolved.get('power') == 'toggle':
        resolved['power'] = 'off' if is_on else 'on'

    # Resolve brightness_step='up'/'down' when no explicit brightness was requested.
    b_step = resolved.get('brightness_step')
    if 'brightness' not in resolved and b_step in ('up', 'down'):
        if not is_on:
            if b_step == 'up':
                resolved.setdefault('power', 'on')
                resolved['brightness'] = 'dim'
            else:
                # Stepping down while already off keeps the light off rather than turning it on.
                resolved.setdefault('power', 'off')
        else:
            cur_pct = brightness_pct if brightness_pct is not None else 50
            resolved['brightness'] = _step_ordered_level(
                _BRIGHTNESS_LEVELS,
                cur_pct,
                b_step,
                tolerance=_BRIGHTNESS_STEP_TOLERANCE,
            )

    # Resolve temperature_step='warmer'/'cooler' clamped to the light's supported Kelvin bounds.
    t_step = resolved.get('temperature_step')
    if 'temperature' not in resolved and t_step in ('warmer', 'cooler'):
        avail = [(name, k) for name, k in _TEMP_LEVELS if low_k <= k <= high_k] or list(_TEMP_LEVELS)
        cur_k = temp_k if temp_k is not None else 4000
        direction = 'down' if t_step == 'warmer' else 'up'
        resolved['temperature'] = _step_ordered_level(avail, cur_k, direction, tolerance=_TEMP_STEP_TOLERANCE)

    return resolved


def _adaptive_domain(switch: EntityData) -> str:
    """Return the HA service domain owning an adaptive switch ('circadian' or 'adaptive_lighting')."""
    attrs = switch.get('attributes') if isinstance(switch, Mapping) else None
    if isinstance(attrs, Mapping) and attrs.get('integration') == 'circadian':
        return 'circadian'
    return 'adaptive_lighting'


def _describe_light_action(subject: str, values: dict[str, EntityValue]) -> str:
    if values.get('active_only'):
        subject = f'{subject} (currently on)'
    if values.get('power') == 'off':
        return f'{subject} turned off'
    parts: list[str] = []
    if values.get('power') == 'on':
        parts.append('turned on')
    if 'adaptive' in values:
        parts.append('set to adaptive lighting')
    else:
        if 'brightness' in values:
            parts.append(f'brightness set to {BRIGHTNESS.format(values["brightness"])}')
        if 'temperature' in values:
            kelvin = values['temperature']
            name = _TEMPERATURE_NAMES.get(kelvin)
            temp = f'{name} ({TEMPERATURE.format(kelvin)})' if name else TEMPERATURE.format(kelvin)
            parts.append(f'color temperature set to {temp}')
        elif 'color' in values:
            parts.append(f'color set to {values["color"]}')
    return f'{subject} {", ".join(parts)}' if parts else f'{subject} updated'


def _clamp_temperature(kelvin: int, data: EntityData) -> int:
    # a level past the light's own limits, such as daylight on a light that stops at 5000K, is its nearest limit
    low, high = at('attributes.min_color_temp_kelvin', 2000)(data), at('attributes.max_color_temp_kelvin', 6500)(data)
    return min(max(kelvin, low), high)


def _color_to_rgb(color: str, data: EntityData) -> list[int]:
    """Convert a spoken color name to RGB, linearizing gamma for raw-RGB lights."""
    rgb = _COLOR_RGB[color]
    if 'rgb' in at('attributes.supported_color_modes', ())(data):
        return [round(255 * (c / 255) ** _RGB_GAMMA) for c in rgb]
    return list(rgb)

# Optional status-ring entity ID excluded from room/all-lights groups when configured.
STATUS_RING = ''


def status_ring_entity_id() -> str:
    """Return the configured status-ring entity ID, or empty string when unset."""
    return (os.getenv('STATUS_RING_ENTITY_ID') or '').strip() or STATUS_RING


class LightEntity(Entity):
    domain = 'light'
    properties = [
        POWER,
        Property('brightness', 'brightness', Access.READ_WRITE, BRIGHTNESS,
                 # Home Assistant reports brightness from 0 to 255
                 path='attributes.brightness', from_ha=lambda brightness: round(brightness / 255 * 100),
                 service='turn_on', field='brightness_pct'),
        Property('temperature', 'color temperature', Access.READ_WRITE, TEMPERATURE,
                 path='attributes.color_temp_kelvin', service='turn_on', field='color_temp_kelvin', to_ha=_clamp_temperature),
        Property('color', 'color', Access.WRITE, Enum(COLORS), service='turn_on', field='rgb_color', to_ha=_color_to_rgb),
        Property('rgb_color', 'color (red, green, blue)', Access.READ, path='attributes.rgb_color'),
        Property('adaptive', 'go back to adaptive lighting, which sets the brightness and color temperature through the day', Access.WRITE, Trigger()),
    ]

    def __init__(
        self,
        id: str,
        friendly_name: str,
        area_id: str | None,
        ha_tools: HATools | None,
        *,
        member_ids: Sequence[str] = (),
    ):
        super().__init__(id, friendly_name, area_id, ha_tools)
        # Member light entity IDs when this light is a Home Assistant or Zigbee2MQTT light group.
        self.member_ids: tuple[str, ...] = tuple(member_ids)

    def affected_entity_ids(self) -> frozenset[str]:
        """Return this light's ID plus any group member light IDs for cache/wave conflict tracking."""
        return frozenset({self.id, *self.member_ids})

    def calls(self, values: dict[str, EntityValue], data: EntityData) -> list[ServiceCall]:
        # every property but power is written with turn_on, which would turn the light back on, so off wins
        if values.get('power') == 'off':
            values = {'power': 'off'}
        # Home Assistant rejects a color and a color temperature in one call, so a color temperature wins
        elif 'temperature' in values:
            values = {name: value for name, value in values.items() if name != 'color'}
        return super().calls(values, data)

    def _validated_calls(self, values: dict[str, EntityValue], data: EntityData) -> list[ServiceCall]:
        """Filter `values` to valid writable properties for `data` and build service calls."""
        properties = {prop.name: prop for prop in self.writable_properties}
        valid_values = {
            name: value
            for name, value in values.items()
            if name in properties and properties[name].options.valid(value, data)
        }
        return self.calls(valid_values, data)

    async def write(
        self,
        values: dict[str, EntityValue],
        data: EntityData | None = None,
        *,
        allow_fetch: bool = True,
        _adaptive_states: Mapping[str, EntityData] | None = None,
    ) -> WriteResult:
        # without adaptive, or when turned off, the light is written like any other entity
        if 'adaptive' not in values or values.get('power') == 'off':
            return await super().write(values, data, allow_fetch=allow_fetch)

        # Adaptive Lighting sets the brightness and color itself, so only the power is written before it
        if 'power' in values:
            result = await super().write({'power': values['power']}, data, allow_fetch=allow_fetch)
            if not result.ok:
                return result

        # hand the light back to Adaptive Lighting
        return await self._resume_adaptive(states=_adaptive_states)

    async def _resume_adaptive(self, *, states: Mapping[str, EntityData] | None = None) -> WriteResult:
        """Hand this light (and its group members) back to Adaptive Lighting, reusing `states` if supplied."""
        # Read every state once if caller did not pre-fetch them, since Adaptive Lighting switches are not in the catalog.
        state_map = (
            states
            if states is not None
            else {state['entity_id']: state for state in await self._hatools.all_states()}
        )

        # Adaptive Lighting's switches, each listing the lights taken over by hand in manual_control
        switches = [
            state for state in state_map.values()
            if state['entity_id'].startswith('switch.') and 'manual_control' in (state.get('attributes') or {})
        ]
        if not switches:
            return WriteResult(False)

        # this light, and its lights if it is a group
        mine = {self.id, *self.member_ids, *self._members(state_map.get(self.id, {}))}

        for switch in switches:
            # the taken-over lights that share a light with this one, such as a hidden group of the same lights
            lights = [
                id for id in (switch.get('attributes') or {}).get('manual_control') or []
                if mine & {id, *self._members(state_map.get(id, {}))}
            ]
            if not lights:
                continue

            # give them back, and Circadian / Adaptive Lighting adapts the ones that are on right away
            try:
                await self._hatools.call(domain=_adaptive_domain(switch), service='set_manual_control',
                                         entity_id=switch['entity_id'],
                                         data={'lights': lights, 'manual_control': False})
            except Exception as e:
                print(f'{switch["entity_id"]} set_manual_control failed: {e}')
                return WriteResult(False)
        return WriteResult(True)

    @staticmethod
    def _members(state: EntityData) -> list[str]:
        # a Home Assistant group lists its lights as entity_id, a Zigbee2MQTT group as group_entities
        attrs = state.get('attributes') if isinstance(state, dict) else None
        if not isinstance(attrs, dict):
            return []
        return attrs.get('entity_id') or attrs.get('group_entities') or []

    @staticmethod
    def _live_state(data: EntityData) -> tuple[bool, int | None, int | None, int, int]:
        """Read `(is_on, brightness_pct, color_temp_kelvin, min_k, max_k)` from one light state dict."""
        is_on = data.get('state') == 'on'
        raw_b = at('attributes.brightness')(data)
        raw_t = at('attributes.color_temp_kelvin')(data)
        low_k = int(at('attributes.min_color_temp_kelvin', 2000)(data))
        high_k = int(at('attributes.max_color_temp_kelvin', 6500)(data))
        return (
            is_on,
            round(raw_b / 255 * 100) if isinstance(raw_b, (int, float)) else None,
            int(raw_t) if isinstance(raw_t, (int, float)) else None,
            low_k,
            high_k,
        )

    def resolve_values(self, raw_values: dict[str, Any], data: EntityData) -> dict[str, EntityValue]:
        """Resolve light relative tokens (`toggle`, `brightness_step`, `temperature_step`) against live state."""
        return super().resolve_values(_resolve_light_values(raw_values, self._live_state(data)), data)

    def _revert_values(
        self,
        pre_data: EntityData,
        written_values: dict[str, EntityValue],
        upcoming_values: Mapping[str, EntityValue],
    ) -> dict[str, EntityValue]:
        """Compute best-effort revert values for this light from its pre-write snapshot."""
        pre_state = self.read(pre_data)
        was_on = pre_state.get('power') == 'on'
        overwrite_keys = set(upcoming_values)

        # If the replacement clause is turning this same light off, skip restoring other properties.
        if upcoming_values.get('power') == 'off':
            return {}

        # When previously off: turn back off unless the replacement updates this same light directly.
        if not was_on:
            if upcoming_values:
                return {}
            return {'power': 'off'} if 'power' not in overwrite_keys else {}

        # Previously on: restore any modified properties not about to be overwritten.
        revert: dict[str, EntityValue] = {}
        for prop_name in written_values:
            if prop_name in overwrite_keys:
                continue
            if prop_name == 'color' and 'temperature' in overwrite_keys:
                continue
            if prop_name == 'temperature' and 'color' in overwrite_keys:
                continue
            if prop_name == 'power':
                revert['power'] = 'on'
            elif prop_name == 'brightness' and 'brightness' in pre_state:
                revert['brightness'] = max(5, min(100, int(pre_state['brightness'])))
            elif prop_name == 'temperature' and 'temperature' in pre_state:
                revert['temperature'] = max(2000, min(6500, int(pre_state['temperature'])))
            elif prop_name == 'color' and 'temperature' in pre_state:
                revert['temperature'] = max(2000, min(6500, int(pre_state['temperature'])))
        return revert

    async def revert(
        self,
        pre_data: EntityData,
        written_values: dict[str, EntityValue],
        upcoming_values: dict[str, EntityValue] | None = None,
        *,
        upcoming_by_entity: Mapping[str, Mapping[str, EntityValue]] | None = None,
    ) -> bool:
        """Restore this light's pre-write state for properties not overwritten by `upcoming_values`."""
        revert_vals = self._revert_values(pre_data, written_values, upcoming_values or {})
        if not revert_vals:
            return False
        return (await self.write(revert_vals, pre_data)).ok

    def _describe_action(self, values: dict[str, EntityValue], data: EntityData) -> str:
        return _describe_light_action(self.friendly_name, values)

    def describe_compact(self, data: EntityData) -> str:
        """Compact single-line light state for the agentic scratchpad."""
        vals = self.read(data)
        if not vals:
            return f'{self.friendly_name}: no state'
        if vals.get('power') == 'off':
            return f'{self.friendly_name}: off'
        parts: list[str] = [str(vals.get('power', 'on'))]
        if 'brightness' in vals:
            parts.append(f'brightness={vals["brightness"]}%')
        color_mode = str(((data.get('attributes') or {}).get('color_mode') or '')).lower()
        prefer_rgb = color_mode in ('rgb', 'xy', 'hs', 'rgbw', 'rgbww')
        if prefer_rgb and 'rgb_color' in vals:
            parts.append(f'rgb={vals["rgb_color"]}')
        elif 'temperature' in vals:
            parts.append(f'temp={vals["temperature"]}K')
        elif 'rgb_color' in vals:
            parts.append(f'rgb={vals["rgb_color"]}')
        return f'{self.friendly_name}: {", ".join(parts)}'

    def speak(self, props: Sequence[str], data: EntityData) -> str:
        """Render selected light properties into a natural spoken sentence."""
        vals = self.read(data)
        if not vals:
            return f"I don't have the current state for {self.friendly_name}."
        if vals.get('power') == 'off':
            return f'{self.friendly_name} is off.'
        chosen = list(props) if props else ['power', 'brightness']
        details: list[str] = []
        if 'brightness' in chosen and 'brightness' in vals:
            details.append(f'{vals["brightness"]}% brightness')
        if 'temperature' in chosen and 'temperature' in vals:
            kelvin = int(vals['temperature'])
            name = _TEMPERATURE_NAMES.get(kelvin)
            details.append(f'{name} white ({kelvin}K)' if name else f'{kelvin}K')
        if 'rgb_color' in chosen and 'rgb_color' in vals:
            details.append(f'color RGB {vals["rgb_color"]}')
        if details:
            return f'{self.friendly_name} is on at {", ".join(details)}.'
        return f'{self.friendly_name} is on.'


# Filter modifier for area/all-lights writes so off lights stay off when adjusting only lit lights.
ACTIVE_ONLY = Property(
    'active_only',
    'apply only to lights that are currently on',
    Access.WRITE,
    Trigger(),
)


class AreaLightsEntity(Entity):
    """All lights in one Home Assistant area, read, resolved, written, and reverted per member light."""

    domain = 'light'
    ROUTING_RULES = (
        'Prefer bare area IDs (e.g. kitchen, hallway, living_room, bedroom, office, bathroom) for generic room light commands; use specific light group IDs (e.g. light.kitchen_spotlights, light.bedroom_nightstands) only when explicitly named.',
        'When modifying ONLY lights that are currently on ("lights that are currently on", "active lights", "lights that are on"), use set_state on the area or all_lights with {"include_active_only": true, ...} plus the target setting (brightness/temperature/color/adaptive/power) — do NOT loop per-bulb and do NOT call get_state unless a relative delta is also requested.',
        'Never set color on color-temp-only or brightness-only lights, and never set temperature on RGB-only or brightness-only lights.',
    )
    OUTPUT_POLICY = (
        'Writes with active_only=true modify only currently-on member lights (skipping partially-lit HA groups) '
        'and speak a no-op message with zero HA calls if no lights are currently on.'
    )
    properties = [*LightEntity.properties, ACTIVE_ONLY]

    def __init__(self, id: str, friendly_name: str, all_entities: Entities, ha_tools: HATools | None):
        super().__init__(id, friendly_name, id, ha_tools)
        ring_id = status_ring_entity_id()
        self.lights: list[LightEntity] = [
            entity for entity in all_entities.in_area(id)
            if isinstance(entity, LightEntity) and entity.id != ring_id
        ]

    def affected_entity_ids(self) -> frozenset[str]:
        """Return the IDs of every member light controlled by this area group."""
        return frozenset(light.id for light in self.lights)

    @property
    def target_label(self) -> str:
        # the area's name alone reads like any light named after the room, so the planner is told it is all of them
        return f'All lights in the {self.friendly_name}'

    @property
    def _action_subject(self) -> str:
        return f'{self.friendly_name} lights'

    @property
    def _no_active_lights_speech(self) -> str:
        """Spoken no-op message when `active_only` finds no currently-on lights in this group."""
        return f'No {self._action_subject} are currently on.'

    @staticmethod
    def _live_state(data: EntityData) -> tuple[bool, int | None, int | None, int, int]:
        """Aggregate `(is_on, avg_brightness_pct, avg_temp_k, min_k, max_k)` across member light states."""
        states = [s for s in data.values() if isinstance(s, dict)]
        on_states = [s for s in states if s.get('state') == 'on']
        is_on = bool(on_states)
        b_vals = [
            round(b / 255 * 100)
            for s in on_states
            if isinstance((b := at('attributes.brightness')(s)), (int, float))
        ]
        t_vals = [
            int(t)
            for s in on_states
            if isinstance((t := at('attributes.color_temp_kelvin')(s)), (int, float))
        ]
        lows = [
            int(v)
            for s in states
            if isinstance((v := at('attributes.min_color_temp_kelvin')(s)), (int, float))
        ]
        highs = [
            int(v)
            for s in states
            if isinstance((v := at('attributes.max_color_temp_kelvin')(s)), (int, float))
        ]
        return (
            is_on,
            round(sum(b_vals) / len(b_vals)) if b_vals else None,
            round(sum(t_vals) / len(t_vals)) if t_vals else None,
            min(lows) if lows else 2000,
            max(highs) if highs else 6500,
        )

    def parse(self, response, data: EntityData) -> dict[str, EntityValue]:
        """Parse group light answers, dropping `active_only` when no concrete setting was selected."""
        values = super().parse(response, data)
        if set(values) == {'active_only'}:
            return {}
        return values

    def resolve_values(self, raw_values: dict[str, Any], data: EntityData) -> dict[str, EntityValue]:
        """Resolve relative light tokens against the aggregated live state of this area's lights."""
        resolved = super().resolve_values(_resolve_light_values(raw_values, self._live_state(data)), data)
        if set(resolved) == {'active_only'}:
            return {}
        return resolved

    def _active_member_lights(self, data: EntityData) -> list[LightEntity]:
        """Return member lights that are currently on, skipping groups with any off or unknown member."""
        if not isinstance(data, Mapping):
            return []
        active: list[LightEntity] = []
        for light in self.lights:
            raw = data.get(light.id)
            if not isinstance(raw, Mapping) or raw.get('state') != 'on':
                continue
            # Light groups report state='on' if ANY member is on; only include them if every member is known on.
            members = light.member_ids or tuple(LightEntity._members(raw))
            if members and not all(
                isinstance(data.get(mid), Mapping) and data[mid].get('state') == 'on'
                for mid in members
            ):
                continue
            active.append(light)
        return active

    async def fetch(self) -> EntityData:
        # one read per light, by light ID
        return dict(zip(
            [light.id for light in self.lights],
            await asyncio.gather(*(light.fetch() for light in self.lights)),
        ))

    def describe(self, data: EntityData) -> str:
        return '\n'.join(
            light.describe(data.get(light.id, {}) if isinstance(data, dict) else {})
            for light in self.lights
        )

    def describe_compact(self, data: EntityData) -> str:
        """Compact one-line summary of member lights for the agentic scratchpad."""
        if not self.lights:
            return f'{self._action_subject}: no lights'
        on_parts: list[str] = []
        off_count = 0
        for light in self.lights:
            raw = data.get(light.id, {}) if isinstance(data, dict) else {}
            vals = light.read(raw) if isinstance(raw, dict) else {}
            if vals.get('power') == 'on':
                details: list[str] = []
                if 'brightness' in vals:
                    details.append(f'{vals["brightness"]}%')
                color_mode = str(((raw.get('attributes') or {}).get('color_mode') or '')).lower()
                if color_mode in ('rgb', 'xy', 'hs', 'rgbw', 'rgbww') and 'rgb_color' in vals:
                    details.append(f'rgb={vals["rgb_color"]}')
                elif 'temperature' in vals:
                    details.append(f'{vals["temperature"]}K')
                elif 'rgb_color' in vals:
                    details.append(f'rgb={vals["rgb_color"]}')
                suffix = f'({",".join(details)})' if details else ''
                on_parts.append(f'{light.friendly_name}=on{suffix}')
            else:
                off_count += 1
        if not on_parts:
            return f'{self._action_subject}: all off ({off_count})'
        if off_count == 0:
            return f'{self._action_subject}: {", ".join(on_parts)}'
        return f'{self._action_subject}: {", ".join(on_parts)}; {off_count} off'

    def speak_questions(self) -> dict:
        """Ask whether to speak the area/all lights summary or specific aggregate properties."""
        return {
            'speak_summary': {
                'type': 'noul',
                'question': f'Should the assistant speak which {self._action_subject} are on or off?',
            },
            'speak_brightness': {
                'type': 'noul',
                'question': f'Should the assistant speak the brightness of the {self._action_subject}?',
            },
            'speak_temperature': {
                'type': 'noul',
                'question': f'Should the assistant speak the color temperature of the {self._action_subject}?',
            },
        }

    def speak(self, props: Sequence[str], data: EntityData) -> str:
        """Render a deterministic spoken summary of this area/all lights group."""
        if not self.lights:
            return f'There are no lights in {self._action_subject}.'
        on_lights: list[tuple[LightEntity, dict[str, EntityValue]]] = []
        for light in self.lights:
            vals = light.read(data.get(light.id, {})) if isinstance(data, dict) else {}
            if vals.get('power') == 'on':
                on_lights.append((light, vals))
        if not on_lights:
            return f'All {self._action_subject} are off.'
        chosen = set(props) if props else {'summary'}
        include_b = 'brightness' in chosen
        include_t = 'temperature' in chosen
        items: list[str] = []
        for light, vals in on_lights:
            extra: list[str] = []
            if include_b and 'brightness' in vals:
                extra.append(f'{vals["brightness"]}%')
            if include_t and 'temperature' in vals:
                extra.append(f'{vals["temperature"]}K')
            items.append(f'{light.friendly_name} ({", ".join(extra)})' if extra else light.friendly_name)
        if len(on_lights) == len(self.lights) and not (include_b or include_t):
            return f'All {len(on_lights)} {self._action_subject} are on.'
        names = ', '.join(items[:-1]) + f', and {items[-1]}' if len(items) > 1 else items[0]
        noun = 'light is' if len(on_lights) == 1 else 'lights are'
        return f'{len(on_lights)} {noun} on in {self._action_subject}: {names}.'

    def _describe_action(self, values: dict[str, EntityValue], data: EntityData) -> str:
        return _describe_light_action(self._action_subject, values)

    async def _write_batched_service_calls(
        self,
        values: dict[str, EntityValue],
        data: EntityData | None,
        *,
        lights: Sequence[LightEntity] | None = None,
    ) -> bool:
        """Group member light writes with identical `(service, data)` into multi-entity HA calls."""
        target_lights = self.lights if lights is None else lights
        grouped: dict[tuple[str, str], tuple[str, dict[str, Any], list[str]]] = {}
        all_valid = True
        for light in target_lights:
            light_data = data.get(light.id) if isinstance(data, dict) else None
            effective_data = light.static_attrs if light_data is None else light_data
            calls = light._validated_calls(values, effective_data)
            if not calls:
                all_valid = False
                continue
            for call in calls:
                key = (call.service, json.dumps(call.data, sort_keys=True))
                entry = grouped.get(key)
                target_id = call.entity_id or light.id
                if entry is None:
                    grouped[key] = (call.service, dict(call.data), [target_id])
                else:
                    entry[2].append(target_id)

        if not grouped:
            return False

        async def _dispatch(service: str, payload: dict[str, Any], entity_ids: list[str]) -> bool:
            target: str | list[str] = entity_ids[0] if len(entity_ids) == 1 else entity_ids
            try:
                await self._hatools.call(domain='light', service=service, entity_id=target, data=payload)
                return True
            except Exception as exc:
                print(f'{target} {service} failed: {exc}')
                return False

        outcomes = await asyncio.gather(*(
            _dispatch(service, payload, entity_ids)
            for service, payload, entity_ids in grouped.values()
        ))
        return all_valid and all(outcomes)

    async def _resume_adaptive_batched(
        self,
        state_map: Mapping[str, EntityData],
        *,
        lights: Sequence[LightEntity] | None = None,
    ) -> WriteResult:
        """Hand target member lights back to each Adaptive Lighting switch with one call per switch."""
        target_lights = self.lights if lights is None else lights
        switches = [
            state for state in state_map.values()
            if state['entity_id'].startswith('switch.') and 'manual_control' in (state.get('attributes') or {})
        ]
        if not switches:
            return WriteResult(False)

        # Union every targeted light and its hidden group members once across the group.
        mine: set[str] = set()
        for light in target_lights:
            mine.add(light.id)
            mine.update(light.member_ids)
            mine.update(LightEntity._members(state_map.get(light.id, {})))

        async def _release_switch(switch: EntityData) -> bool:
            lights = [
                eid for eid in (switch.get('attributes') or {}).get('manual_control') or []
                if mine & {eid, *LightEntity._members(state_map.get(eid, {}))}
            ]
            if not lights:
                return True
            try:
                await self._hatools.call(
                    domain=_adaptive_domain(switch),
                    service='set_manual_control',
                    entity_id=switch['entity_id'],
                    data={'lights': lights, 'manual_control': False},
                )
                return True
            except Exception as exc:
                print(f'{switch["entity_id"]} set_manual_control failed: {exc}')
                return False

        outcomes = await asyncio.gather(*(_release_switch(sw) for sw in switches))
        return WriteResult(all(outcomes))

    async def write(
        self,
        values: dict[str, EntityValue],
        data: EntityData | None = None,
        *,
        allow_fetch: bool = True,
    ) -> WriteResult:
        """Write target member lights, optionally filtering to currently-on lights and batching HA calls."""
        if not self.lights:
            return WriteResult(False)

        # Separate the `active_only` scope modifier from concrete light settings.
        active_only = bool(values.get('active_only'))
        light_values = {name: val for name, val in values.items() if name != 'active_only'}
        if not light_values:
            return WriteResult(False)

        # Filter to currently-on lights using cached or freshly fetched live states (always fail closed).
        if active_only:
            if data is None:
                if self._hatools is None:
                    return WriteResult(False)
                try:
                    data = await self.fetch()
                except Exception as exc:
                    print(f'{self.id} fetch failed for active_only write: {exc}')
                    return WriteResult(False)
            target_lights = self._active_member_lights(data)
            if not target_lights:
                return WriteResult(True, self._no_active_lights_speech)
        else:
            if data is None and allow_fetch:
                data = await self.fetch()
            target_lights = self.lights

        wants_adaptive = 'adaptive' in light_values and light_values.get('power') != 'off'
        can_batch = (
            self._hatools is not None
            and bool(getattr(self._hatools, 'supports_multi_entity_call', False))
            and all(light._hatools is self._hatools for light in target_lights)
        )

        # Production HATools path: batch identical (service, data) calls and single-shot adaptive release.
        if can_batch:
            if not wants_adaptive:
                return WriteResult(await self._write_batched_service_calls(light_values, data, lights=target_lights))
            if 'power' in light_values:
                if not await self._write_batched_service_calls({'power': light_values['power']}, data, lights=target_lights):
                    return WriteResult(False)
            state_map = {st['entity_id']: st for st in await self._hatools.all_states()}
            return await self._resume_adaptive_batched(state_map, lights=target_lights)

        # Per-light path for single-entity test doubles: still fetch all_states() once for adaptive writes.
        if wants_adaptive:
            if 'power' in light_values:
                power_results = await asyncio.gather(*(
                    light.write(
                        {'power': light_values['power']},
                        data.get(light.id) if isinstance(data, dict) else None,
                        allow_fetch=allow_fetch,
                    )
                    for light in target_lights
                ))
                if not all(res.ok for res in power_results):
                    return WriteResult(False)
            state_map = {st['entity_id']: st for st in await self._hatools.all_states()}
            results = await asyncio.gather(*(light._resume_adaptive(states=state_map) for light in target_lights))
            return WriteResult(bool(results) and all(res.ok for res in results))

        results = await asyncio.gather(*(
            light.write(
                light_values,
                data.get(light.id) if isinstance(data, dict) else None,
                allow_fetch=allow_fetch,
            )
            for light in target_lights
        ))
        return WriteResult(bool(results) and all(result.ok for result in results))

    async def revert(
        self,
        pre_data: EntityData,
        written_values: dict[str, EntityValue],
        upcoming_values: dict[str, EntityValue] | None = None,
        *,
        upcoming_by_entity: Mapping[str, Mapping[str, EntityValue]] | None = None,
    ) -> bool:
        """Best-effort restore each modified member light concurrently from its individual pre-write snapshot."""
        light_written = {name: val for name, val in written_values.items() if name != 'active_only'}
        if not light_written:
            return False
        base_upcoming = {name: val for name, val in (upcoming_values or {}).items() if name != 'active_only'}
        by_entity = upcoming_by_entity or {}
        target_lights = self._active_member_lights(pre_data) if written_values.get('active_only') else self.lights
        tasks = []
        for light in target_lights:
            light_pre = pre_data.get(light.id)
            if not isinstance(light_pre, dict):
                continue
            light_upcoming = {**base_upcoming, **(by_entity.get(light.id) or {})}
            tasks.append(light.revert(light_pre, light_written, light_upcoming, upcoming_by_entity=by_entity))
        if not tasks:
            return False
        results = await asyncio.gather(*tasks)
        return any(results)


class AllLightsEntity(AreaLightsEntity):
    """Every light in the home at once, excluding the speaker status ring."""

    id = 'all_lights'

    def __init__(self, all_entities: Entities, ha_tools: HATools | None):
        Entity.__init__(self, self.id, 'All lights', None, ha_tools)
        ring_id = status_ring_entity_id()
        self.lights = [
            entity for entity in all_entities
            if isinstance(entity, LightEntity) and entity.id != ring_id
        ]

    @property
    def target_label(self) -> str:
        return self.friendly_name

    @property
    def _action_subject(self) -> str:
        return self.friendly_name

    @property
    def _no_active_lights_speech(self) -> str:
        """Spoken no-op message when `active_only` finds no lights currently on in the home."""
        return 'No lights are currently on.'
