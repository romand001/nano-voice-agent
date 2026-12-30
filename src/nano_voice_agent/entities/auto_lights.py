"""Automatic sensor-driven light automations entity for pausing, resuming, and reverting links."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from nano_voice_agent.entities.entity import Access, Entity, EntityData, EntityValue, Enum, JsonChoices, Property, WriteResult

if TYPE_CHECKING:
    from nano_voice_agent.runtime.ha_adapter import HATools

# Home Assistant automations that switch lights when a presence or door sensor changes, which a command pauses and
# resumes. The home panel finds the same links with the same rules (home-panel/src/auto-lights.ts).

# what each binary sensor trigger type says, and the device classes of the sensor that sends it
DEVICE_TRIGGERS: dict[str, set[str]] = {
    'occupied': {'occupancy'}, 'not_occupied': {'occupancy'},
    'motion': {'motion'}, 'no_motion': {'motion'},
    'present': {'presence'}, 'not_present': {'presence'},
    'opened': {'door', 'garage_door', 'opening'}, 'not_opened': {'door', 'garage_door', 'opening'},
}
SENSOR_CLASSES = set().union(*DEVICE_TRIGGERS.values())
DOOR_CLASSES = DEVICE_TRIGGERS['opened']
LIGHT_ACTIONS = {'light.turn_on', 'light.turn_off', 'light.toggle'}


@dataclass
class Sensor:
    device_id: str | None
    device_class: str | None


@dataclass
class AutoLink:
    # the automations that switch one set of lights from sensors, merged when they share a light
    automations: list[str]
    lights: set[str]                                    # the lights the automations name, and their groups' lights
    named: list[str] = field(default_factory=list)      # the lights the automations name, in order
    door: bool = False                                  # whether a door sensor is one of the triggers


def _list(value) -> list:
    return value if isinstance(value, list) else [value] if isinstance(value, str) else []


def _sensor_classes(trigger: dict, sensors: dict[str, Sensor]) -> set[str] | None:
    # the device classes a presence or door sensor trigger listens to, or None for any other trigger
    kind = trigger.get('trigger', trigger.get('platform'))
    if kind == 'device' and trigger.get('domain') == 'binary_sensor':
        # a device trigger by its type, which its device's binary sensor must send
        classes = DEVICE_TRIGGERS.get(trigger.get('type'), set()) & {
            sensor.device_class for sensor in sensors.values() if sensor.device_id == trigger.get('device_id')}
        return classes or None
    if kind == 'state':
        # a state trigger on binary sensors of those classes
        ids = _list(trigger.get('entity_id'))
        classes = [sensors[id].device_class if id in sensors else None for id in ids]
        return set(classes) if ids and all(c in SENSOR_CLASSES for c in classes) else None
    return None


def _action_lights(actions) -> list[str]:
    # the lights an automation's actions switch, anywhere in them, such as inside a choose
    if isinstance(actions, list):
        return [light for action in actions for light in _action_lights(action)]
    if not isinstance(actions, dict):
        return []
    own = []
    if actions.get('action', actions.get('service')) in LIGHT_ACTIONS:
        own = [*_list((actions.get('target') or {}).get('entity_id')), *_list(actions.get('entity_id')),
               *_list((actions.get('data') or {}).get('entity_id'))]
    return own + [light for value in actions.values() for light in _action_lights(value)]


def find_links(configs: dict[str, dict], sensors: dict[str, Sensor], members: dict[str, list[str]]) -> list[AutoLink]:
    """
    Every automation whose triggers are all presence or door sensors and whose actions switch lights, grouped into links.
    configs maps each automation to its config, sensors each binary sensor to its device and class, and members each
    light group to its lights.
    """
    links: list[AutoLink] = []
    for automation, config in configs.items():
        triggers = _list(config.get('triggers', config.get('trigger')))
        classes = [_sensor_classes(trigger, sensors) if isinstance(trigger, dict) else None for trigger in triggers]
        if not classes or None in classes:
            continue
        named = list(dict.fromkeys(_action_lights(config.get('actions', config.get('action')))))
        if not named:
            continue
        lights = {light for id in named for light in [id, *members.get(id, [])]}

        # this automation joins every link it shares a light with, which then become one
        link = AutoLink([automation], lights, named, door=any(c & DOOR_CLASSES for c in classes))
        for other in [other for other in links if other.lights & lights]:
            links.remove(other)
            link = AutoLink(other.automations + link.automations, other.lights | link.lights,
                            list(dict.fromkeys(other.named + link.named)), other.door or link.door)
        links.append(link)
    return links


class AutoLightsEntity(Entity):
    """
    Lights that turn on and off by themselves from presence and door sensors: the automations of one link, or of
    every link at once. Pausing turns the automations off, so the lights stay as they are until switched by hand.
    """

    domain = 'automation'
    properties = [
        Property('enabled', 'turning on and off by themselves', Access.READ_WRITE, Enum({
            'on': 'On: the lights turn on and off by themselves when the sensor sees someone or the door opens',
            'off': 'Off (paused): the lights stay as they are until switched by hand',
        }), path='state', required=True),
    ]

    def __init__(self, id: str, friendly_name: str, automations: list[str], sensors: str, ha_tools: HATools | None):
        super().__init__(id, friendly_name, None, ha_tools)
        self.automations = automations
        # what the sensors are called, for the planner
        self.sensors = sensors

    def affected_entity_ids(self) -> frozenset[str]:
        """Return this entity ID plus every underlying HA automation ID for cache invalidation."""
        return frozenset({self.id, *self.automations})

    @property
    def target_label(self) -> str:
        return f'{self.friendly_name}: pause or resume the {self.sensors} turning them on and off by themselves'

    async def fetch(self) -> EntityData:
        # on while every automation is
        states = [json.loads(state)['state'] for state in await asyncio.gather(*(self._hatools.state(id) for id in self.automations))]
        state = 'on' if all(s == 'on' for s in states) else 'off' if all(s == 'off' for s in states) else 'partly on'
        return {'state': state}

    def describe(self, data: EntityData) -> str:
        return f'{self.friendly_name}: {data.get("state", "unknown")}.'

    def describe_compact(self, data: EntityData) -> str:
        """Compact one-line automatic-lights status for the agentic scratchpad."""
        return f'{self.friendly_name}: {data.get("state", "unknown")}'

    def speak(self, props: Sequence[str], data: EntityData) -> str:
        """Render automatic-lights enabled status as a natural spoken sentence."""
        state = data.get('state')
        if state == 'on':
            return f'{self.friendly_name} are on.'
        if state == 'off':
            return f'{self.friendly_name} are paused.'
        if state == 'partly on':
            return f'{self.friendly_name} are partly on.'
        return f"I don't have the current state for {self.friendly_name}."

    def questions(self, data: EntityData | None = None) -> JsonChoices:
        effective_data = self.static_attrs if data is None else data
        return {'enabled': {
            'type': 'choice',
            'question': f'Should the {self.friendly_name} be on, turning on and off by themselves, or off (paused)?',
            'choices': self.properties[0].options.choices(effective_data),
        }}

    async def write(
        self,
        values: dict[str, EntityValue],
        data: EntityData | None = None,
        *,
        allow_fetch: bool = True,
    ) -> WriteResult:
        if values.get('enabled') not in ('on', 'off'):
            return WriteResult(False)
        on = values['enabled'] == 'on'
        try:
            await self._hatools.call(domain='automation', service='turn_on' if on else 'turn_off', entity_id=', '.join(self.automations))
        except Exception as e:
            print(f'{self.id} failed: {e}')
            return WriteResult(False)
        # nothing changes that can be seen, so it says what it did
        return WriteResult(True, f'{self.friendly_name} {"on" if on else "paused"}.')

    async def revert(
        self,
        pre_data: EntityData,
        written_values: dict[str, EntityValue],
        upcoming_values: dict[str, EntityValue] | None = None,
        *,
        upcoming_by_entity: Mapping[str, Mapping[str, EntityValue]] | None = None,
    ) -> bool:
        """Restore the prior enabled state of these automations unless overwritten by `upcoming_values`."""
        upcoming = upcoming_values or {}
        prev_enabled = pre_data.get('state')
        if 'enabled' in written_values and 'enabled' not in upcoming and prev_enabled in ('on', 'off'):
            return (await self.write({'enabled': prev_enabled}, pre_data)).ok
        return False


def auto_light_entities(configs: dict[str, dict], sensors: dict[str, Sensor], members: dict[str, list[str]],
                        names: dict[str, str], ha_tools: HATools | None) -> list[AutoLightsEntity]:
    # one entity per link, named for the light it names with the most lights, and one for all of them
    links = find_links(configs, sensors, members)
    if not links:
        return []
    entities = []
    for link in links:
        light = max(link.named, key=lambda id: len(members.get(id, [])))
        entities.append(AutoLightsEntity(
            f'auto_lights.{light.removeprefix("light.")}', f'Automatic lights for the {names.get(light, light)}',
            link.automations, 'motion sensor and door sensor' if link.door else 'motion sensor', ha_tools))
    every = [automation for link in links for automation in link.automations]
    entities.append(AutoLightsEntity('auto_lights.all', 'All automatic lights', every, 'motion and door sensors', ha_tools))
    return entities
