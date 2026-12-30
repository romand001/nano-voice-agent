"""Stateful in-memory Home Assistant simulator implementing the `HATools` contract."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from datetime import datetime, timezone
import json
from typing import Any
from urllib.parse import unquote, unquote_plus

from nano_voice_agent.entities.media_player import APPS

_APP_NAME_BY_URL: dict[str, str] = dict(APPS)


class SimulatedHAError(RuntimeError):
    """Simulated Home Assistant service or state error (e.g. low water, unmapped room)."""


class SimulatedHATools:
    """Stateful stand-in for `home_assistant.HATools` with realistic domain transitions and fault injection."""

    is_simulated: bool = True

    def __init__(
        self,
        states: Mapping[str, dict[str, Any]] | None = None,
        forecasts: Mapping[tuple[str, str], list[dict[str, Any]]] | None = None,
        *,
        faults: Mapping[tuple[str, str], str] | None = None,
        valid_vacuum_areas: set[str] | None = None,
    ) -> None:
        self.states: dict[str, dict[str, Any]] = deepcopy(dict(states or {}))
        self.forecasts: dict[tuple[str, str], list[dict[str, Any]]] = deepcopy(dict(forecasts or {}))
        # Optional fault injection keyed by `(entity_id, service)` or `(entity_id, '*')` -> error message.
        self.faults: dict[tuple[str, str], str] = dict(faults or {})
        self.valid_vacuum_areas: set[str] | None = set(valid_vacuum_areas) if valid_vacuum_areas is not None else None

        # Telemetry counters for simulator reward shaping and test assertions.
        self.calls: list[dict[str, Any]] = []
        self.reads: list[str] = []
        self.all_state_reads: int = 0
        self.forecast_reads: list[tuple[str, str]] = []

    def snapshot_states(self) -> dict[str, dict[str, Any]]:
        """Return a deep copy of all current simulated entity states."""
        return deepcopy(self.states)

    async def state(self, entity_id: str) -> str:
        """Read one simulated entity state as JSON."""
        self.reads.append(entity_id)
        fault = self.faults.get((entity_id, 'state')) or self.faults.get((entity_id, '*'))
        if fault:
            raise SimulatedHAError(fault)
        if entity_id not in self.states:
            raise SimulatedHAError(f'Entity not found: {entity_id}')
        return json.dumps(self.states[entity_id])

    async def all_states(self) -> list[dict[str, Any]]:
        """Read all simulated entity states in HA `/api/states` list format."""
        self.all_state_reads += 1
        return [{'entity_id': eid, **deepcopy(st)} for eid, st in self.states.items()]

    async def forecast(self, entity_id: str, type: str) -> list[dict[str, Any]]:
        """Read simulated hourly or daily weather forecast entries."""
        self.forecast_reads.append((entity_id, type))
        fault = (
            self.faults.get((entity_id, f'forecast_{type}'))
            or self.faults.get((entity_id, 'forecast'))
            or self.faults.get((entity_id, '*'))
        )
        if fault:
            raise SimulatedHAError(fault)
        key = (entity_id, type)
        if key not in self.forecasts:
            raise SimulatedHAError(f'Forecast not found: {entity_id} ({type})')
        return deepcopy(self.forecasts[key])

    async def call(
        self,
        domain: str,
        service: str,
        entity_id: str,
        data: Mapping[str, Any] | None = None,
    ) -> str:
        """Execute a simulated Home Assistant service call and mutate `self.states`."""
        payload = dict(data or {})
        self.calls.append({'domain': domain, 'service': service, 'entity_id': entity_id, 'data': payload})

        # Check injected faults before mutating state.
        fault = self.faults.get((entity_id, service)) or self.faults.get((entity_id, '*'))
        if fault:
            raise SimulatedHAError(fault)

        if domain == 'light':
            self._apply_light(entity_id, service, payload)
        elif domain == 'humidifier':
            self._apply_humidifier(entity_id, service, payload)
        elif domain == 'media_player':
            self._apply_media_player(entity_id, service, payload)
        elif domain == 'vacuum':
            self._apply_vacuum(entity_id, service, payload)
        elif domain == 'scene':
            self._apply_scene(entity_id, service)
        elif domain == 'automation':
            self._apply_automation(entity_id, service)
        elif domain == 'switch':
            self._apply_switch(entity_id, service)
        elif domain in ('adaptive_lighting', 'circadian'):
            self._apply_adaptive_lighting(entity_id, service, payload)
        elif domain == 'music_assistant':
            self._apply_music_assistant(entity_id, service, payload)
        else:
            raise SimulatedHAError(f'Unsupported simulated domain: {domain}')
        return '[]'

    def _ensure_entity(self, entity_id: str) -> dict[str, Any]:
        if entity_id not in self.states:
            raise SimulatedHAError(f'Unknown entity: {entity_id}')
        entry = self.states[entity_id]
        entry.setdefault('attributes', {})
        return entry

    def _apply_light(self, entity_id: str, service: str, data: dict[str, Any]) -> None:
        ent = self._ensure_entity(entity_id)
        attrs = ent['attributes']
        if service == 'turn_off':
            ent['state'] = 'off'
            attrs.pop('brightness', None)
            return
        if service == 'turn_on':
            ent['state'] = 'on'
            if 'brightness_pct' in data:
                pct = max(0, min(100, int(round(float(data['brightness_pct'])))))
                attrs['brightness'] = round(pct * 255 / 100)
            elif 'brightness' not in attrs:
                attrs['brightness'] = 255
            if 'color_temp_kelvin' in data:
                low = int(attrs.get('min_color_temp_kelvin', 2000))
                high = int(attrs.get('max_color_temp_kelvin', 6500))
                attrs['color_temp_kelvin'] = max(low, min(high, int(data['color_temp_kelvin'])))
                attrs.pop('rgb_color', None)
                attrs['color_mode'] = 'color_temp'
            elif 'rgb_color' in data:
                attrs['rgb_color'] = list(data['rgb_color'])
                attrs.pop('color_temp_kelvin', None)
                attrs['color_mode'] = 'rgb'
            return
        if service == 'toggle':
            self._apply_light(entity_id, 'turn_off' if ent.get('state') == 'on' else 'turn_on', data)
            return
        raise SimulatedHAError(f'Unsupported light service: {service}')

    def _apply_humidifier(self, entity_id: str, service: str, data: dict[str, Any]) -> None:
        ent = self._ensure_entity(entity_id)
        attrs = ent['attributes']
        if service == 'turn_off':
            ent['state'] = 'off'
            return
        if service == 'turn_on':
            ent['state'] = 'on'
            return
        if service == 'set_mode':
            mode = data.get('mode')
            avail = attrs.get('available_modes')
            if avail and mode not in avail:
                raise SimulatedHAError(f'Invalid humidifier mode: {mode}')
            attrs['mode'] = mode
            return
        if service == 'set_humidity':
            target = int(data['humidity'])
            low = int(attrs.get('min_humidity', 0))
            high = int(attrs.get('max_humidity', 100))
            if not low <= target <= high:
                raise SimulatedHAError(f'Humidity {target} out of range [{low}, {high}]')
            attrs['humidity'] = target
            return
        raise SimulatedHAError(f'Unsupported humidifier service: {service}')

    def _apply_media_player(self, entity_id: str, service: str, data: dict[str, Any]) -> None:
        ent = self._ensure_entity(entity_id)
        attrs = ent['attributes']
        if service == 'turn_off':
            ent['state'] = 'off'
            return
        if service == 'turn_on':
            if ent.get('state') in ('off', 'standby', None):
                ent['state'] = 'idle'
            return
        if service == 'select_source':
            if ent.get('state') in ('off', 'standby', None):
                return
            attrs['source'] = data.get('source')
            return
        if service == 'play_media':
            if ent.get('state') in ('off', 'standby', None):
                return
            media_id = str(data.get('media_content_id', ''))
            attrs['media_content_id'] = media_id
            if media_id.startswith('https://www.youtube.com/results?search_query='):
                attrs['app_name'] = 'YouTube'
                attrs['media_search_query'] = unquote_plus(media_id.split('search_query=', 1)[1])
            elif media_id.startswith('spotify:search:'):
                attrs['app_name'] = 'Spotify'
                attrs['media_search_query'] = unquote(media_id[len('spotify:search:'):])
            else:
                attrs['app_name'] = _APP_NAME_BY_URL.get(media_id, media_id)
            ent['state'] = 'playing'
            return
        if service == 'volume_set':
            attrs['volume_level'] = max(0.0, min(1.0, float(data['volume_level'])))
            return
        if service == 'volume_up':
            cur = float(attrs.get('volume_level', 0.3))
            attrs['volume_level'] = round(min(1.0, cur + 0.05), 2)
            return
        if service == 'volume_down':
            cur = float(attrs.get('volume_level', 0.3))
            attrs['volume_level'] = round(max(0.0, cur - 0.05), 2)
            return
        if service == 'volume_mute':
            attrs['is_volume_muted'] = bool(data.get('is_volume_muted'))
            return
        if service == 'select_sound_mode':
            attrs['sound_mode'] = data.get('sound_mode')
            return
        if service == 'shuffle_set':
            attrs['shuffle'] = bool(data.get('shuffle'))
            return
        if service == 'repeat_set':
            attrs['repeat'] = data.get('repeat')
            return
        if service == 'media_play':
            ent['state'] = 'playing'
            return
        if service == 'media_pause':
            ent['state'] = 'paused'
            return
        if service == 'media_stop':
            ent['state'] = 'idle'
            return
        if service in ('media_next_track', 'media_previous_track'):
            return
        if service == 'media_seek':
            attrs['media_position'] = float(data.get('seek_position', 0))
            return
        raise SimulatedHAError(f'Unsupported media_player service: {service}')

    def _apply_vacuum(self, entity_id: str, service: str, data: dict[str, Any]) -> None:
        ent = self._ensure_entity(entity_id)
        attrs = ent['attributes']
        if service == 'start':
            ent['state'] = 'cleaning'
            attrs['cleaning_areas'] = []
            return
        if service == 'clean_area':
            rooms = list(data.get('cleaning_area_id') or [])
            if self.valid_vacuum_areas is not None:
                bad = [r for r in rooms if r not in self.valid_vacuum_areas]
                if bad:
                    raise SimulatedHAError(f'Unmapped vacuum area(s): {", ".join(bad)}')
            ent['state'] = 'cleaning'
            attrs['cleaning_areas'] = rooms
            return
        if service == 'stop':
            ent['state'] = 'idle'
            return
        if service == 'return_to_base':
            ent['state'] = 'returning'
            return
        raise SimulatedHAError(f'Unsupported vacuum service: {service}')

    def _apply_scene(self, entity_id: str, service: str) -> None:
        if service != 'turn_on':
            raise SimulatedHAError(f'Unsupported scene service: {service}')
        ent = self._ensure_entity(entity_id)
        ent['state'] = datetime.now(timezone.utc).isoformat(timespec='seconds')

    def _apply_automation(self, entity_id: str, service: str) -> None:
        if service not in ('turn_on', 'turn_off'):
            raise SimulatedHAError(f'Unsupported automation service: {service}')
        new_state = 'on' if service == 'turn_on' else 'off'
        for raw_id in entity_id.split(','):
            eid = raw_id.strip()
            if eid:
                ent = self._ensure_entity(eid)
                ent['state'] = new_state

    def _apply_switch(self, entity_id: str, service: str) -> None:
        ent = self._ensure_entity(entity_id)
        if service == 'turn_on':
            ent['state'] = 'on'
        elif service == 'turn_off':
            ent['state'] = 'off'
        elif service == 'toggle':
            ent['state'] = 'off' if ent.get('state') == 'on' else 'on'
        else:
            raise SimulatedHAError(f'Unsupported switch service: {service}')

    def _apply_adaptive_lighting(self, entity_id: str, service: str, data: dict[str, Any]) -> None:
        if service != 'set_manual_control':
            raise SimulatedHAError(f'Unsupported adaptive_lighting service: {service}')
        ent = self._ensure_entity(entity_id)
        manual = list(ent['attributes'].get('manual_control') or [])
        lights = list(data.get('lights') or [])
        if data.get('manual_control') is False:
            ent['attributes']['manual_control'] = [lid for lid in manual if lid not in lights]
        else:
            for lid in lights:
                if lid not in manual:
                    manual.append(lid)
            ent['attributes']['manual_control'] = manual

    def _apply_music_assistant(self, entity_id: str, service: str, data: dict[str, Any]) -> None:
        if service != 'play_media':
            raise SimulatedHAError(f'Unsupported music_assistant service: {service}')
        ent = self._ensure_entity(entity_id)
        attrs = ent['attributes']
        media_id = str(data.get('media_id', '')).strip()
        ent['state'] = 'playing'
        attrs['app_name'] = 'Spotify'
        attrs['media_content_id'] = media_id
        attrs['media_title'] = media_id
        if 'enqueue' in data:
            attrs['enqueue'] = str(data['enqueue'])
