"""Home Assistant humidifier entity with VeSync mode-delay, low-water, relative-step, and revert handling."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from nano_voice_agent.entities.entity import Access, Entity, EntityData, EntityValue, Enum, POWER, Property, Range, ServiceCall, WriteResult, at

# Home Assistant / VeSync error text for an empty tank or a device that is actually off despite a stale HA state
_LOW_WATER_ERRORS = ('water lock', 'water lacks', 'low water', 'out of water')
_DEVICE_OFF_ERRORS = ('device is off', 'power off')
_HUMIDITY_STEP = 5


def _error_matches(error: Exception, phrases: tuple[str, ...]) -> bool:
    message = str(error).lower()
    return any(phrase in message for phrase in phrases)


class HumidifierEntity(Entity):
    """Home Assistant humidifier supporting power, modes, clamped target humidity, and relative steps."""

    domain = 'humidifier'
    properties = [
        POWER,
        # the humidifier takes about half a second to change mode, and refuses a target meant for the new mode until then
        Property('mode', 'mode', Access.READ_WRITE, Enum(at('attributes.available_modes', [])),
                 path='attributes.mode', service='set_mode', field='mode', delay=1000),
        Property('humidity', 'target humidity', Access.READ_WRITE,
                 Range(at('attributes.min_humidity', 0), at('attributes.max_humidity', 100), step=5, unit='%'),
                 path='attributes.humidity', service='set_humidity', field='humidity'),
        Property('room_humidity', 'room humidity', Access.READ, Range(0, 100, unit='%'), path='attributes.current_humidity'),
    ]

    def resolve_values(self, raw_values: dict[str, Any], data: EntityData) -> dict[str, EntityValue]:
        """Resolve humidifier `power='toggle'`, `humidity_step`, and live hardware humidity clamping."""
        min_h = int(at('attributes.min_humidity', 0)(data))
        max_h = int(at('attributes.max_humidity', 100)(data))
        resolved = dict(raw_values)

        # Resolve power='toggle' against live state.
        if resolved.get('power') == 'toggle':
            resolved['power'] = 'off' if data.get('state') == 'on' else 'on'

        # Resolve humidity_step='up'/'down' (+/- 5%) clamped to [min_humidity, max_humidity].
        h_step = resolved.get('humidity_step')
        if 'humidity' not in resolved and h_step in ('up', 'down'):
            raw_cur = at('attributes.humidity')(data)
            if raw_cur is None:
                raw_cur = at('attributes.current_humidity')(data)
            cur = int(round(raw_cur)) if isinstance(raw_cur, (int, float)) else (min_h + max_h) // 2
            delta = _HUMIDITY_STEP if h_step == 'up' else -_HUMIDITY_STEP
            resolved['humidity'] = max(min_h, min(max_h, cur + delta))
        elif 'humidity' in resolved:
            # Clamp explicit humidity predictions to the humidifier's live hardware limits.
            raw_val = resolved['humidity']
            num: int | None = None
            if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
                num = int(round(raw_val))
            elif isinstance(raw_val, str):
                try:
                    num = int(raw_val)
                except ValueError:
                    num = None
            if num is not None:
                resolved['humidity'] = max(min_h, min(max_h, num))

        return super().resolve_values(resolved, data)

    def calls(self, values: dict[str, EntityValue], data: EntityData) -> list[ServiceCall]:
        # if humidity is being set, turn the humidifier on if it is off, and change the mode to auto if it is normal
        values = dict(values)
        if 'humidity' in values:
            if data.get('state') == 'off':
                values['power'] = 'on'
            # if at('attributes.mode')(data) == 'normal':
            if data.get('attributes', {}).get('mode') == 'normal':
                values['mode'] = 'auto'

        return super().calls(values, data)

    async def write(
        self,
        values: dict[str, EntityValue],
        data: EntityData | None = None,
        *,
        allow_fetch: bool = True,
    ) -> WriteResult:
        if data is None:
            data = await self.fetch() if allow_fetch else self.static_attrs

        properties = {prop.name: prop for prop in self.writable_properties}
        values = {name: value for name, value in values.items() if name in properties and properties[name].options.valid(value, data)}
        calls = self.calls(values, data)
        if not calls:
            return WriteResult(False)

        error = await self._run_calls(calls)
        # VeSync polls slowly, so HA can report 'on' while the unit is off; turn it on and retry once
        if (error is not None and 'humidity' in values and values.get('power') != 'off'
                and not any(call.service == 'turn_on' for call in calls) and _error_matches(error, _DEVICE_OFF_ERRORS)):
            error = await self._run_calls(self.calls(values | {'power': 'on'}, data))

        if error is None:
            return WriteResult(True)
        if _error_matches(error, _LOW_WATER_ERRORS):
            return WriteResult(False, f'The {self.friendly_name} is low on water.')
        return WriteResult(False)

    def describe_compact(self, data: EntityData) -> str:
        """Compact one-line humidifier state for the agentic scratchpad."""
        vals = self.read(data)
        if not vals:
            return f'{self.friendly_name}: no state'
        parts: list[str] = []
        if 'power' in vals:
            parts.append(str(vals['power']))
        if 'mode' in vals:
            parts.append(f'mode={vals["mode"]}')
        if 'humidity' in vals:
            parts.append(f'target={vals["humidity"]}%')
        if 'room_humidity' in vals:
            parts.append(f'room={vals["room_humidity"]}%')
        return f'{self.friendly_name}: {", ".join(parts)}'

    def speak(self, props: Sequence[str], data: EntityData) -> str:
        """Render selected humidifier properties into a natural spoken sentence."""
        vals = self.read(data)
        if not vals:
            return f"I don't have the current state for {self.friendly_name}."
        chosen = [p for p in props if p in vals] if props else list(vals)
        if not chosen:
            chosen = list(vals)
        if chosen == ['room_humidity']:
            return f'The room humidity at {self.friendly_name} is {vals["room_humidity"]} percent.'
        if chosen == ['humidity']:
            return f'{self.friendly_name} target humidity is set to {vals["humidity"]} percent.'
        if chosen == ['power']:
            return f'{self.friendly_name} is {vals["power"]}.'
        if chosen == ['mode']:
            return f'{self.friendly_name} is in {vals["mode"]} mode.'
        parts: list[str] = []
        if 'mode' in chosen:
            parts.append(f'in {vals["mode"]} mode')
        if 'humidity' in chosen:
            parts.append(f'target humidity {vals["humidity"]} percent')
        if 'room_humidity' in chosen:
            parts.append(f'room humidity {vals["room_humidity"]} percent')
        if 'power' in chosen:
            if parts:
                return f'{self.friendly_name} is {vals["power"]}, {", ".join(parts)}.'
            return f'{self.friendly_name} is {vals["power"]}.'
        return f'{self.friendly_name}: {", ".join(parts)}.'

    async def revert(
        self,
        pre_data: EntityData,
        written_values: dict[str, EntityValue],
        upcoming_values: dict[str, EntityValue] | None = None,
        *,
        upcoming_by_entity: Mapping[str, Mapping[str, EntityValue]] | None = None,
    ) -> bool:
        """Restore pre-write humidifier state for properties not overwritten by `upcoming_values`."""
        upcoming = upcoming_values or {}
        overwrite_keys = set(upcoming)
        pre_state = self.read(pre_data)

        if pre_state.get('power') == 'off' and not upcoming:
            revert_vals: dict[str, EntityValue] = {'power': 'off'} if 'power' not in overwrite_keys else {}
        else:
            revert_vals = {
                prop_name: pre_state[prop_name]
                for prop_name in written_values
                if prop_name not in overwrite_keys and prop_name in pre_state
            }
            # Avoid pairing humidity with power='off' because HumidifierEntity forces power='on' for humidity.
            if revert_vals.get('power') == 'off':
                revert_vals = {'power': 'off'}

        if not revert_vals:
            return False
        return (await self.write(revert_vals, pre_data)).ok
