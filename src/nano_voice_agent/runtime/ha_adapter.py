"""Async Home Assistant HTTP client, typed service/state tools, and inventory catalog."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from functools import cached_property
import json
from typing import Any, Literal, TypeAlias

try:
    import aiohttp
except ImportError:  # Optional in offline training/simulator environments.
    aiohttp = None  # type: ignore[assignment]

import nano_voice_agent.config as app_config
from nano_voice_agent.config import AppConfig
from nano_voice_agent.entities.auto_lights import AutoLightsEntity, Sensor, auto_light_entities
from nano_voice_agent.entities.camera import CameraEntity
from nano_voice_agent.entities.domain import DomainSummaryEntity
from nano_voice_agent.entities.entity import Entities, Entity
from nano_voice_agent.entities.humidifier import HumidifierEntity
from nano_voice_agent.entities.light import AllLightsEntity, AreaLightsEntity, LightEntity
from nano_voice_agent.entities.media_player import PLAY_MEDIA, VOLUME_SET, MediaPlayerEntity
from nano_voice_agent.entities.scene import SceneEntity
from nano_voice_agent.entities.switch import SwitchEntity
from nano_voice_agent.entities.vacuum import VacuumEntity
from nano_voice_agent.entities.weather import (
    WeatherCurrentEntity,
    WeatherDailyEntity,
    WeatherHourlyEntity,
)
from nano_voice_agent.observability import data_log

RequestMethod: TypeAlias = Literal['GET', 'POST']
Domain: TypeAlias = Literal[
    'light',
    'number',
    'scene',
    'switch',
    'media_player',
    'vacuum',
    'humidifier',
    'adaptive_lighting',
    'circadian',
    'androidtv',
    'automation',
    'music_assistant',
]
Service: TypeAlias = Literal[
    'turn_on',
    'turn_off',
    'set_value',
    'media_play',
    'media_pause',
    'media_stop',
    'media_next_track',
    'media_previous_track',
    'media_seek',
    'play_media',
    'volume_up',
    'volume_down',
    'volume_set',
    'volume_mute',
    'select_source',
    'select_sound_mode',
    'select_focus',
    'shuffle_set',
    'repeat_set',
    'start',
    'stop',
    'return_to_base',
    'clean_area',
    'set_humidity',
    'set_mode',
    'set_manual_control',
    'adb_command',
]

# a turn's record keeps Home Assistant's response up to this size; every state at once is far larger
LOGGED_RESPONSE_LIMIT = 64 * 1024


class HAError(RuntimeError):
    """Error raised when a Home Assistant HTTP request, service call, or inventory load fails."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        body: str = '',
        url: str = '',
    ) -> None:
        super().__init__(message)
        self.status = status
        self.body = body
        self.url = url


def _json_or_text(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return text


class HA:
    """Async Home Assistant HTTP client backed by a lazy, persistent `aiohttp.ClientSession`."""

    def __init__(self) -> None:
        self._session: aiohttp.ClientSession | None = None
        self._session_loop: asyncio.AbstractEventLoop | None = None

    def _get_session(self) -> aiohttp.ClientSession:
        """Return an open `aiohttp.ClientSession` bound to the active running event loop."""
        loop = asyncio.get_running_loop()
        session = getattr(self, '_session', None)
        session_loop = getattr(self, '_session_loop', None)
        if session is None or session.closed or session_loop is not loop:
            connector = aiohttp.TCPConnector(keepalive_timeout=300)
            session = aiohttp.ClientSession(connector=connector)
            self._session = session
            self._session_loop = loop
        return session

    async def aclose(self) -> None:
        """Close the persistent `aiohttp.ClientSession` if one is currently open."""
        session = getattr(self, '_session', None)
        self._session = None
        self._session_loop = None
        if session is not None and not session.closed:
            await session.close()

    async def request(
        self,
        token: str,
        method: RequestMethod,
        url: str,
        body: Mapping[str, Any] | None = None,
        timeout: float = 30,
        label: str | None = None,
    ) -> tuple[int, str]:
        """Send one authenticated JSON request to Home Assistant and record it in the active turn log."""
        headers = {
            'Authorization': f'Bearer {token}',
            'Content-Type': 'application/json',
        }
        data = None if body is None else json.dumps(body).encode('utf-8')
        client_timeout = aiohttp.ClientTimeout(total=timeout)

        # send the HTTP request over the pooled session and log timing + status + response
        with data_log.timed(label, 'ha', method=method, url=url, body=body) as logged:
            session = self._get_session()
            try:
                async with session.request(
                    method,
                    url,
                    data=data,
                    headers=headers,
                    timeout=client_timeout,
                ) as resp:
                    status = resp.status
                    text = await resp.text(errors='replace')
            except (aiohttp.ClientError, TimeoutError, asyncio.TimeoutError) as err:
                raise HAError(f'Request to {url} failed: {err}', url=url) from err

            logged['status'] = status
            if len(text) <= LOGGED_RESPONSE_LIMIT:
                logged['response'] = _json_or_text(text)
            else:
                logged['response_bytes'] = len(text)
        return status, text


class HATools(HA):
    """Typed async client for Home Assistant service calls, entity state reads, WS cache, and weather forecasts."""

    supports_multi_entity_call: bool = True

    def __init__(
        self,
        host: str | None = None,
        token: str | None = None,
        *,
        config: AppConfig | None = None,
    ) -> None:
        super().__init__()
        if host is not None and token is not None:
            resolved_host, resolved_token = host, token
        elif config is not None:
            resolved_host = host if host is not None else config.hass_host
            resolved_token = token if token is not None else config.hass_token
        else:
            cfg_host, cfg_token = app_config.hass_credentials()
            resolved_host = host if host is not None else cfg_host
            resolved_token = token if token is not None else cfg_token
        self._host = resolved_host.rstrip('/')
        self._token = resolved_token

        # Optional background WebSocket state_changed cache (started explicitly via start_ws_cache()).
        self._ws_cache: dict[str, dict[str, Any]] | None = None
        self._ws_ready: bool = False
        self._ws_task: asyncio.Task[None] | None = None

    @property
    def host(self) -> str:
        """Configured Home Assistant base URL without a trailing slash."""
        return self._host

    @property
    def token(self) -> str:
        """Configured Home Assistant long-lived bearer token."""
        return self._token

    def _ws_url(self) -> str:
        """Derive the Home Assistant WebSocket endpoint URL from `self._host`."""
        if self._host.startswith('https://'):
            return 'wss://' + self._host[len('https://'):] + '/api/websocket'
        if self._host.startswith('http://'):
            return 'ws://' + self._host[len('http://'):] + '/api/websocket'
        return f'{self._host}/api/websocket'

    @staticmethod
    def _apply_ws_state_event(cache: dict[str, dict[str, Any]], msg: Mapping[str, Any]) -> None:
        """Apply one Home Assistant `state_changed` event payload to `cache` in place."""
        if msg.get('type') != 'event':
            return
        ev = msg.get('event') or {}
        if ev.get('event_type') != 'state_changed':
            return
        ev_data = ev.get('data') or {}
        eid = ev_data.get('entity_id')
        if not eid:
            return
        new_state = ev_data.get('new_state')
        if new_state is None:
            cache.pop(eid, None)
        elif isinstance(new_state, dict):
            cache[eid] = new_state

    async def start_ws_cache(self, *, ready_timeout: float = 5.0) -> None:
        """Start the background Home Assistant `/api/websocket` state cache and await initial sync."""
        if aiohttp is None:
            return
        if self._ws_task is not None and not self._ws_task.done():
            return
        initial_done = asyncio.Event()
        self._ws_task = asyncio.create_task(self._ws_loop(initial_done), name='ha-ws-state-cache')
        try:
            await asyncio.wait_for(initial_done.wait(), timeout=ready_timeout)
        except TimeoutError:
            pass

    async def _ws_loop(self, initial_done: asyncio.Event) -> None:
        """Maintain a subscribed `/api/websocket` connection with auto-reconnect backoff."""
        backoff = 1.0
        while True:
            try:
                session = self._get_session()
                async with session.ws_connect(self._ws_url(), heartbeat=30.0) as ws:
                    # 1. Authenticate against Home Assistant's WebSocket API.
                    hello = await ws.receive_json()
                    if hello.get('type') != 'auth_required':
                        raise HAError(f'Unexpected HA WebSocket greeting: {hello}')
                    await ws.send_json({'type': 'auth', 'access_token': self._token})
                    auth_resp = await ws.receive_json()
                    if auth_resp.get('type') != 'auth_ok':
                        raise HAError(f'HA WebSocket authentication failed: {auth_resp}')

                    # 2. Subscribe to state_changed BEFORE requesting get_states so no transitions are missed.
                    await ws.send_json({'id': 1, 'type': 'subscribe_events', 'event_type': 'state_changed'})
                    await ws.send_json({'id': 2, 'type': 'get_states'})

                    sub_ok = False
                    states_result: list[dict[str, Any]] | None = None
                    buffered_events: list[dict[str, Any]] = []
                    while not (sub_ok and states_result is not None):
                        raw_msg = await ws.receive()
                        if raw_msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            raise HAError('HA WebSocket closed during initial sync')
                        if raw_msg.type != aiohttp.WSMsgType.TEXT:
                            continue
                        payload = json.loads(raw_msg.data)
                        msg_type = payload.get('type')
                        if msg_type == 'result':
                            if not payload.get('success', False):
                                raise HAError(f'HA WebSocket command {payload.get("id")} failed: {payload}')
                            if payload.get('id') == 1:
                                sub_ok = True
                            elif payload.get('id') == 2:
                                states_result = payload.get('result') or []
                        elif msg_type == 'event':
                            buffered_events.append(payload)

                    # 3. Seed the in-memory cache and replay any state_changed events received during seeding.
                    cache: dict[str, dict[str, Any]] = {
                        st['entity_id']: st
                        for st in states_result
                        if isinstance(st, dict) and 'entity_id' in st
                    }
                    for buffered in buffered_events:
                        self._apply_ws_state_event(cache, buffered)
                    self._ws_cache = cache
                    self._ws_ready = True
                    backoff = 1.0
                    initial_done.set()

                    # 4. Stream live state_changed updates into `_ws_cache` until disconnected.
                    async for raw_msg in ws:
                        if raw_msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                        if raw_msg.type != aiohttp.WSMsgType.TEXT:
                            continue
                        self._apply_ws_state_event(cache, json.loads(raw_msg.data))
            except asyncio.CancelledError:
                self._ws_ready = False
                initial_done.set()
                raise
            except Exception:
                self._ws_ready = False
                initial_done.set()
            else:
                self._ws_ready = False

            await asyncio.sleep(backoff)
            backoff = min(backoff * 2.0, 30.0)

    async def aclose(self) -> None:
        """Cancel any active WebSocket cache task and close the persistent HTTP session."""
        task = self._ws_task
        self._ws_task = None
        self._ws_ready = False
        if task is not None and not task.done():
            task.cancel()
            try:
                if task.get_loop() is asyncio.get_running_loop():
                    await task
            except asyncio.CancelledError:
                pass
        await super().aclose()

    async def call(
        self,
        domain: Domain,
        service: Service,
        entity_id: str | Sequence[str],
        data: Mapping[str, Any] | None = None,
    ) -> str:
        """Invoke a Home Assistant service on one or more `entity_id`s and return the raw JSON response text."""
        if isinstance(entity_id, str):
            target_entity_id: str | list[str] = entity_id
            label_target = entity_id
        else:
            target_entity_id = list(entity_id)
            label_target = ', '.join(target_entity_id)
        url = f'{self._host}/api/services/{domain}/{service}'
        status, text = await self.request(
            token=self._token,
            method='POST',
            url=url,
            body={**(data or {}), 'entity_id': target_entity_id},
            label=f'HA {domain}.{service} {label_target}'.rstrip(),
        )
        if status != 200:
            raise HAError(
                f'Service call {domain}.{service} for entity {label_target} failed with status {status}: {text}',
                status=status,
                body=text,
                url=url,
            )
        return text

    async def state(self, entity_id: str, *, log: bool = True) -> str:
        """Fetch the raw JSON state payload for a single Home Assistant entity (using WS cache when ready)."""
        if self._ws_ready and self._ws_cache is not None:
            cached = self._ws_cache.get(entity_id)
            if cached is not None:
                return json.dumps(cached)
        url = f'{self._host}/api/states/{entity_id}'
        status, text = await self.request(
            token=self._token,
            method='GET',
            url=url,
            label=f'HA state {entity_id}' if log else None,
        )
        if status != 200:
            raise HAError(
                f'State read for entity {entity_id} failed with status {status}: {text}',
                status=status,
                body=text,
                url=url,
            )
        return text

    async def all_states(self) -> list[dict[str, Any]]:
        """Fetch and decode the full list of Home Assistant entity state objects (using WS cache when ready)."""
        if self._ws_ready and self._ws_cache is not None:
            return [dict(state) for state in self._ws_cache.values()]
        url = f'{self._host}/api/states'
        status, text = await self.request(
            token=self._token,
            method='GET',
            url=url,
            label='HA states',
        )
        if status != 200:
            raise HAError(
                f'State read for all entities failed with status {status}: {text}',
                status=status,
                body=text,
                url=url,
            )
        return json.loads(text)

    async def forecast(self, entity_id: str, type: Literal['daily', 'hourly']) -> list[dict[str, Any]]:
        """Fetch daily or hourly weather forecast entries for `entity_id`."""
        url = f'{self._host}/api/services/weather/get_forecasts?return_response'
        status, text = await self.request(
            token=self._token,
            method='POST',
            url=url,
            body={'entity_id': entity_id, 'type': type},
            label=f'HA {type} forecast {entity_id}',
        )
        if status != 200:
            raise HAError(
                f'{type} forecast read for entity {entity_id} failed with status {status}: {text}',
                status=status,
                body=text,
                url=url,
            )
        return json.loads(text)['service_response'][entity_id]['forecast']


class HACatalog:
    """Loads Home Assistant areas, devices, entities, and automatic-light rules into an `Entities` registry."""

    # entity class for each domain; weather and switch are handled explicitly in _get_entities()
    # exclude AreaLightsEntity, which is built after all entities are created
    ENTITY_CLASSES: dict[str, type[Entity]] = {
        'light': LightEntity,
        'scene': SceneEntity,
        'media_player': MediaPlayerEntity,
        'vacuum': VacuumEntity,
        'humidifier': HumidifierEntity,
    }

    def __init__(self, ha_tools: HATools) -> None:
        self._ha_tools = ha_tools
        self._host = ha_tools.host
        self._token = ha_tools.token
        self._inventory_template = (app_config.PACKAGE_ROOT / 'entities' / 'inventory_template.txt').read_text(encoding='utf-8')
        self._template_status: int = 0
        self._template_body: str = ''
        self._entities: Entities = Entities()

    @classmethod
    async def load(cls, ha_tools: HATools) -> HACatalog:
        """Asynchronously load the Home Assistant catalog on the running event loop sharing `ha_tools`."""
        catalog = cls(ha_tools)
        await catalog._populate()
        return catalog

    @staticmethod
    def _format_catalog_log(fields: Mapping[str, Any]) -> str | None:
        """Format the single-line Home Assistant catalog summary on a successful load."""
        if 'entities' not in fields:
            return None
        n_ent = fields['entities']
        n_area = fields['areas']
        parts = [
            f"{n_ent} {'entity' if n_ent == 1 else 'entities'}",
            f"{n_area} {'area' if n_area == 1 else 'areas'}",
        ]
        if n_auto := fields.get('auto_lights'):
            parts.append(f"{n_auto} {'auto-light' if n_auto == 1 else 'auto-lights'}")
        return f"HA catalog: {', '.join(parts)}"

    async def _populate(self) -> None:
        """Fetch inventory and automation configs, then instantiate all entities sharing one `HATools`."""
        with data_log.timed(self._format_catalog_log) as logged:
            self._template_status, self._template_body = await self._fetch_inventory()

            if self._template_status != 200:
                raise HAError(
                    f'Inventory template returned status {self._template_status}: {self._template_body}',
                    status=self._template_status,
                    body=self._template_body,
                    url=f'{self._host}/api/template',
                )

            self._entities = self._get_entities()

            # the lights that turn on and off by themselves, from the configs of the automations that switch them
            automations = {
                row['entity_id']: row['automation_id']
                for row in self.template_rows
                if row['kind'] == 'entity' and row.get('domain') == 'automation' and row.get('automation_id')
            }
            link_count = 0
            if automations:
                configs = await self._fetch_automations(automations)
                auto_entities = self._auto_lights(configs)
                for entity in auto_entities:
                    self._entities[entity.id] = entity
                # Expose a domain summary over individual automatic-light links when present.
                link_entities = [e for e in auto_entities if e.id != 'auto_lights.all']
                link_count = len(link_entities)
                if link_entities:
                    summary = DomainSummaryEntity('automation', link_entities, self._ha_tools)
                    self._entities[summary.id] = summary

            logged['entities'] = len(self._entities)
            logged['areas'] = sum(1 for row in self.template_rows if row['kind'] == 'area')
            logged['auto_lights'] = link_count

    @cached_property
    def template_rows(self) -> list[dict[str, Any]]:
        """Parsed JSON-lines rows emitted by `inventory_template.txt`."""
        rows = []
        for line_no, raw in enumerate(self._template_body.splitlines(), start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as err:
                raise HAError(f'Inventory template returned non-JSON on line {line_no}: {line[:200]}') from err
            if not isinstance(row, dict) or not isinstance(row.get('kind'), str):
                raise HAError(f'Inventory template returned an unexpected row: {line[:200]}')
            rows.append(row)
        if not rows:
            raise HAError('Inventory template returned no areas, devices, or entities.')
        return rows

    _SUMMARY_DOMAINS: tuple[str, ...] = ('humidifier', 'media_player', 'vacuum')

    def _get_entities(self) -> Entities:
        """Instantiate entity, split-weather, area-lights, all-lights, and domain summary objects sharing `self._ha_tools`."""
        entities: Entities = Entities()
        for row in [row for row in self.template_rows if row['kind'] == 'entity']:
            entity_id = row.get('entity_id')
            if entity_id is None:
                raise HAError('Entity row missing entity_id.')

            domain = row.get('domain')
            # Split each weather entity into compact current, hourly, and daily targets across all harnesses.
            if domain == 'weather':
                for weather_cls in (WeatherCurrentEntity, WeatherHourlyEntity, WeatherDailyEntity):
                    w_ent = weather_cls(
                        base_id=entity_id,
                        friendly_name=row.get('friendly_name'),
                        area_id=row.get('area_id'),
                        ha_tools=self._ha_tools,
                    )
                    entities[w_ent.id] = w_ent
                continue

            # Expose camera privacy/recording switches as first-class CameraEntity instances.
            if domain == 'switch' and (row.get('platform') in ('cameras', 'camera_privacy') or entity_id.endswith('_camera')):
                cam_slug = entity_id.removeprefix('switch.').removesuffix('_camera')
                entities[entity_id] = CameraEntity(
                    id=entity_id,
                    friendly_name=row.get('friendly_name') or entity_id.removeprefix('switch.').replace('_', ' ').title(),
                    area_id=row.get('area_id') or (cam_slug or None),
                    ha_tools=self._ha_tools,
                )
                continue

            # Expose generic Home Assistant switches (excluding internal adaptive-lighting control switches).
            if domain == 'switch' and row.get('platform') not in ('adaptive_lighting', 'circadian'):
                entities[entity_id] = SwitchEntity(
                    id=entity_id,
                    friendly_name=row.get('friendly_name') or entity_id.removeprefix('switch.').replace('_', ' ').title(),
                    area_id=row.get('area_id'),
                    ha_tools=self._ha_tools,
                )
                continue

            # build the entity class of its domain, skipping domains without one
            entity_cls: type[Entity] | None = HACatalog.ENTITY_CLASSES.get(domain)
            if entity_cls is None:
                continue
            entity = entity_cls(
                id=entity_id,
                friendly_name=row.get('friendly_name'),
                area_id=row.get('area_id'),
                ha_tools=self._ha_tools,
            )
            if isinstance((raw_static := row.get('static_attrs')), dict):
                cleaned = {k: v for k, v in raw_static.items() if v is not None}
                if cleaned:
                    entity.static_attrs = {'attributes': cleaned}
            if isinstance(entity, LightEntity) and isinstance((raw_members := row.get('members')), list):
                entity.member_ids = tuple(str(m) for m in raw_members if m)
            entities[entity_id] = entity

        # loop over area rows after all entities exist, so each area can collect its lights
        areas: dict[str, str] = {}
        for row in [row for row in self.template_rows if row['kind'] == 'area']:
            area_id = row.get('area_id')
            if area_id is None:
                raise HAError('Area row missing area_id.')

            area = AreaLightsEntity(
                id=area_id,
                friendly_name=row.get('name'),
                all_entities=entities,
                ha_tools=self._ha_tools,
            )
            areas[area_id] = area.friendly_name
            entities[area_id] = area

        # every light at once, built from the single lights only so none is written twice
        entities[AllLightsEntity.id] = AllLightsEntity(all_entities=entities, ha_tools=self._ha_tools)

        # a vacuum cleans by area, so it is given every area
        for entity in entities:
            if isinstance(entity, VacuumEntity):
                entity.areas = areas

        self._pair_tvs(entities)

        # Add read-only domain summary targets after TV pairing so hidden companions are excluded.
        for dom in self._SUMMARY_DOMAINS:
            members = [ent for ent in entities if ent.domain == dom and not ent.id.startswith('domain.')]
            if members:
                summary = DomainSummaryEntity(dom, members, self._ha_tools)
                entities[summary.id] = summary

        return entities

    def _pair_tvs(self, entities: Entities) -> None:
        """Pair Android TV Remote players with Cast/ADB volume companions and Music Assistant playback entities."""
        devices_by_id = {
            row['device_id']: row
            for row in self.template_rows
            if row.get('kind') == 'device' and row.get('device_id')
        }
        entity_rows = {
            row['entity_id']: row
            for row in self.template_rows
            if row['kind'] == 'entity' and row.get('domain') == 'media_player' and row.get('entity_id')
        }

        def _is_ma_display(row: Mapping[str, Any]) -> bool:
            """Return True for Music Assistant's non-playable Dashboard display shadow entity."""
            if row.get('platform') != 'music_assistant':
                return False
            dev = devices_by_id.get(row.get('device_id') or '') or {}
            if str(dev.get('model') or '').strip().lower() == 'dashboard display':
                return True
            features = int(row.get('supported_features') or 0)
            return row.get('device_class') == 'tv' and not (features & PLAY_MEDIA)

        for tv_id, tv_row in entity_rows.items():
            area_id = tv_row.get('area_id')
            if tv_row.get('platform') != 'androidtv_remote' or not area_id or tv_id not in entities:
                continue

            area_rows = [
                row
                for row in entity_rows.values()
                if row.get('area_id') == area_id and row['entity_id'] in entities
            ]
            adb = next((row for row in area_rows if row.get('platform') == 'androidtv'), None)
            casts = [
                row
                for row in area_rows
                if row.get('platform') == 'cast' and row.get('device_class') != 'speaker'
            ]
            cast = next(
                (row for row in casts if row.get('device_class') == 'tv'),
                casts[0] if len(casts) == 1 else None,
            )

            if not ((tv_row.get('supported_features') or 0) & VOLUME_SET):
                for companion in (cast, adb):
                    if companion and ((companion.get('supported_features') or 0) & VOLUME_SET):
                        entities[tv_id].volume_entity_id = companion['entity_id']
                        break

            # Pair Music Assistant companion(s) by area or matching name (MA entities often have area_id=None).
            tv_name = str(tv_row.get('friendly_name') or '').strip().lower()
            tv_dev = devices_by_id.get(tv_row.get('device_id') or '') or {}
            tv_hw = (
                str(tv_dev.get('manufacturer') or '').strip().lower(),
                str(tv_dev.get('model') or '').strip().lower(),
            )
            ma_matches: list[dict[str, Any]] = []
            for row in entity_rows.values():
                if row.get('platform') != 'music_assistant' or row['entity_id'] not in entities:
                    continue
                row_area = row.get('area_id')
                row_name = str(row.get('friendly_name') or '').strip().lower()
                if row_area == area_id or (row_area is None and tv_name and row_name == tv_name):
                    ma_matches.append(row)

            playable_ma = [
                row for row in ma_matches
                if not _is_ma_display(row) and (int(row.get('supported_features') or 0) & PLAY_MEDIA)
            ]
            if not playable_ma:
                playable_ma = [row for row in ma_matches if not _is_ma_display(row)]
            if playable_ma:
                def _ma_rank(row: Mapping[str, Any]) -> tuple[int, int, int]:
                    dev = devices_by_id.get(row.get('device_id') or '') or {}
                    hw = (
                        str(dev.get('manufacturer') or '').strip().lower(),
                        str(dev.get('model') or '').strip().lower(),
                    )
                    hw_match = 1 if (any(tv_hw) and hw == tv_hw) else 0
                    has_play = 1 if (int(row.get('supported_features') or 0) & PLAY_MEDIA) else 0
                    return (hw_match, has_play, int(row.get('supported_features') or 0))

                best_ma = max(playable_ma, key=_ma_rank)
                entities[tv_id].ma_entity_id = best_ma['entity_id']

            for companion in (cast, adb, *ma_matches):
                if companion and companion['entity_id'] in entities:
                    del entities[companion['entity_id']]

        # Hide stray non-playable MA display entities and self-bind any standalone MA speakers.
        for eid, row in list(entity_rows.items()):
            if eid not in entities or row.get('platform') != 'music_assistant':
                continue
            if _is_ma_display(row):
                del entities[eid]
            elif isinstance(entities[eid], MediaPlayerEntity) and entities[eid].ma_entity_id is None:
                entities[eid].ma_entity_id = eid

    async def _fetch_automations(self, automations: dict[str, str]) -> dict[str, dict[str, Any]]:
        """Fetch each automation's config by ID, skipping entries Home Assistant cannot serve."""
        async def fetch(automation_id: str) -> tuple[int, str]:
            return await self._ha_tools.request(
                token=self._token,
                method='GET',
                url=f'{self._host}/api/config/automation/config/{automation_id}',
            )

        responses = await asyncio.gather(*(fetch(automation_id) for automation_id in automations.values()))
        return {
            entity_id: json.loads(text)
            for entity_id, (status, text) in zip(automations, responses)
            if status == 200
        }

    def _auto_lights(self, configs: dict[str, dict[str, Any]]) -> list[AutoLightsEntity]:
        rows = [row for row in self.template_rows if row['kind'] == 'entity']
        sensors = {
            row['entity_id']: Sensor(row.get('device_id'), row.get('device_class'))
            for row in rows
            if row.get('domain') == 'binary_sensor'
        }
        members = {row['entity_id']: row['members'] for row in rows if row.get('members')}
        names = {row['entity_id']: row.get('friendly_name') for row in rows if row.get('domain') == 'light'}
        return auto_light_entities(configs, sensors, members, names, self._ha_tools)

    async def _fetch_inventory(self) -> tuple[int, str]:
        """Fetch the rendered Home Assistant inventory template."""
        return await self._ha_tools.request(
            token=self._token,
            method='POST',
            url=f'{self._host}/api/template',
            body={'template': self._inventory_template},
        )

    @property
    def entities(self) -> Entities:
        """All Home Assistant entities built from this catalog."""
        return self._entities
