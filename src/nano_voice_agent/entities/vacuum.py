"""Home Assistant vacuum entity supporting room-targeted cleaning and self-correction revert."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from nano_voice_agent.entities.entity import Access, EntityData, Entity, Enum, Multi, Property, Range, ServiceCall, EntityValue, WriteResult, at

if TYPE_CHECKING:
    from nano_voice_agent.runtime.ha_adapter import HATools

_VACUUM_ACTIONS = {
    'clean': 'started cleaning',
    'stop': 'stopped',
    'return_to_base': 'returning to dock',
}


def _join_names(names: list[str]) -> str:
    if len(names) <= 2:
        return ' and '.join(names)
    return f'{", ".join(names[:-1])}, and {names[-1]}'


class VacuumEntity(Entity):
    domain = 'vacuum'
    properties = [
        Property('status', 'status', Access.READ, path='state'),
        Property('battery', 'battery', Access.READ, Range(0, 100, unit='%'), path='attributes.battery_level'),
        Property('fan_speed', 'fan speed', Access.READ, path='attributes.fan_speed'),
        Property('command', 'command', Access.WRITE, Enum({
            'clean': 'Start cleaning or vacuuming, either the whole home or some rooms',
            'stop': 'Stop cleaning and stay where it is',
            'return_to_base': 'Stop cleaning and go back home to its dock',
            'none': 'No command: the input only asks about the vacuum',
        }), required=True),
        # Home Assistant area IDs to clean; none is the whole home
        Property('rooms', 'rooms to clean', Access.WRITE, Multi(at('areas', {}))),
    ]

    def __init__(self, id: str, friendly_name: str, area_id: str | None, ha_tools: HATools | None):
        super().__init__(id, friendly_name, area_id, ha_tools)
        # area ID -> name of the areas it can clean, set by the catalog once every area is known
        self.areas: dict[str, str] = {}

    def _with_areas(self, data: EntityData) -> EntityData:
        """Include `self.areas` in `data` when the caller omitted `'areas'`."""
        return data if 'areas' in data or not self.areas else (data | {'areas': self.areas})

    def dynamic_option_candidates(self, data: EntityData) -> dict[str, tuple[bool, dict[str, str]]]:
        """Return live room candidates, falling back to `self.areas` when `data` omits `'areas'`."""
        return super().dynamic_option_candidates(self._with_areas(data))

    def resolve_values(self, raw_values: dict[str, Any], data: EntityData) -> dict[str, EntityValue]:
        """Validate room selections against `data['areas']` (or `self.areas` fallback)."""
        return super().resolve_values(raw_values, self._with_areas(data))

    def questions(self, data: EntityData | None = None) -> dict:
        """Build vacuum questions using `self.areas` fallback even when `data` omits `'areas'`."""
        effective = self._with_areas(self.static_attrs if data is None else data)
        return super().questions(effective)

    def parse(self, response, data: EntityData) -> dict[str, EntityValue]:
        return super().parse(response, self._with_areas(data))

    def report(self, response, data: EntityData) -> list[str]:
        return super().report(response, self._with_areas(data))

    async def write(
        self,
        values: dict[str, EntityValue],
        data: EntityData | None = None,
        *,
        allow_fetch: bool = True,
    ) -> WriteResult:
        if data is None:
            data = await self.fetch() if allow_fetch else self._with_areas(self.static_attrs)
        else:
            data = self._with_areas(data)
        return await super().write(values, data, allow_fetch=allow_fetch)

    async def fetch(self) -> EntityData:
        # the areas are offered as rooms to clean
        return await super().fetch() | {'areas': self.areas}

    async def revert(
        self,
        pre_data: EntityData,
        written_values: dict[str, EntityValue],
        upcoming_values: dict[str, EntityValue] | None = None,
        *,
        upcoming_by_entity: Mapping[str, Mapping[str, EntityValue]] | None = None,
    ) -> bool:
        """Dock or stop the vacuum if a prior clean command is retracted with no replacement command."""
        if written_values.get('command') != 'clean' or upcoming_values:
            return False
        prev_state = pre_data.get('state')
        revert_vals: dict[str, EntityValue] = {'command': 'return_to_base' if prev_state == 'docked' else 'stop'}
        return (await self.write(revert_vals, pre_data)).ok

    def calls(self, values: dict[str, EntityValue], data: EntityData) -> list[ServiceCall]:
        # rooms are only cleaned with the clean command, which the vacuum maps from Home Assistant areas to its own rooms
        command, rooms = values.get('command'), values.get('rooms')
        if command == 'clean' and rooms:
            return [ServiceCall('clean_area', {'cleaning_area_id': rooms})]
        if command == 'clean':
            return [ServiceCall('start')]
        if command in ('stop', 'return_to_base'):
            return [ServiceCall(command)]
        return []

    def _describe_action(self, values: dict[str, EntityValue], data: EntityData) -> str:
        command = values.get('command')
        if command == 'clean' and (rooms := values.get('rooms')):
            areas = (data or {}).get('areas') or self.areas
            return f'{self.friendly_name} started cleaning {_join_names([areas.get(r, r) for r in rooms])}'
        if action := _VACUUM_ACTIONS.get(command):
            return f'{self.friendly_name} {action}'
        return super()._describe_action(values, data)

    def describe_compact(self, data: EntityData) -> str:
        """Compact one-line vacuum state for the agentic scratchpad."""
        vals = self.read(data)
        if not vals:
            return f'{self.friendly_name}: no state'
        parts: list[str] = []
        if 'status' in vals:
            parts.append(str(vals['status']))
        if 'battery' in vals:
            parts.append(f'battery={vals["battery"]}%')
        if 'fan_speed' in vals:
            parts.append(f'fan={vals["fan_speed"]}')
        return f'{self.friendly_name}: {", ".join(parts)}'

    def speak(self, props: Sequence[str], data: EntityData) -> str:
        """Render selected vacuum properties into a natural spoken sentence."""
        vals = self.read(data)
        if not vals:
            return f"I don't have the current state for {self.friendly_name}."
        chosen = [p for p in props if p in vals] if props else list(vals)
        if not chosen:
            chosen = list(vals)
        if chosen == ['battery']:
            return f'{self.friendly_name} battery is at {vals["battery"]} percent.'
        if chosen == ['status']:
            return f'{self.friendly_name} is {vals["status"]}.'
        if chosen == ['fan_speed']:
            return f'{self.friendly_name} fan speed is {vals["fan_speed"]}.'
        parts: list[str] = []
        if 'status' in chosen:
            parts.append(str(vals['status']))
        if 'battery' in chosen:
            parts.append(f'battery at {vals["battery"]} percent')
        if 'fan_speed' in chosen:
            parts.append(f'fan speed {vals["fan_speed"]}')
        return f'{self.friendly_name} is {", ".join(parts)}.'
