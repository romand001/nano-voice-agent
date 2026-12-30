"""Home Assistant media player entity supporting power, sources, apps, volume, playback, and revert."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import asyncio
from datetime import datetime, timezone
import json
import re
from typing import TYPE_CHECKING, Any, ClassVar
from urllib.parse import quote, quote_plus
import urllib.request

from nano_voice_agent.entities.entity import Access, Bool, EntityData, Entity, Enum, JsonChoices, Property, PropertyIntent, Range, ServiceCall, Text, EntityValue, WriteResult, at
from nano_voice_agent.runtime.types import SystemOneResponse

if TYPE_CHECKING:
    from nano_voice_agent.runtime.ha_adapter import HATools

_PLAYBACK_ACTIONS = {
    'media_play': 'resumed playback',
    'media_pause': 'paused',
    'media_stop': 'stopped',
    'media_next_track': 'skipped to next track',
    'media_previous_track': 'went back to previous track',
}

# an app is opened from a link
APPS = {
    'https://www.netflix.com/title': 'Netflix',
    'https://www.youtube.com': 'YouTube',
    'spotify://': 'Spotify',
}

# milliseconds to wait after turning the media player on, since it ignores other commands until it is on
POWER_DELAY = 500

# MediaPlayerEntityFeature flags
VOLUME_SET = 4
VOLUME_MUTE = 8
PLAY_MEDIA = 512
VOLUME_STEP = 1024
SELECT_SOUND_MODE = 65536

# App URL constants for media search/play routing
YOUTUBE_APP_URL = 'https://www.youtube.com'
SPOTIFY_APP_URL = 'spotify://'
NETFLIX_APP_URL = 'https://www.netflix.com/title'

# Open-ended media request modes paired with `media_query`
MEDIA_ACTIONS = {
    'play': 'Play specific media',
    'search': 'Search for media',
}

# seconds to move from the current position, negative to go back
SEEKS = {
    '-600': 'Back 10 minutes',
    '-300': 'Back 5 minutes',
    '-60': 'Back 1 minute',
    '-30': 'Back 30 seconds',
    '-10': 'Back 10 seconds',
    '10': 'Forward 10 seconds',
    '30': 'Forward 30 seconds',
    '60': 'Forward 1 minute',
    '300': 'Forward 5 minutes',
    '600': 'Forward 10 minutes',
}


def seek_position(offset: str, data: EntityData) -> float:
    # the position is reported as of media_position_updated_at, and keeps moving while playing
    attributes = data.get('attributes') or {} if isinstance(data, dict) else {}
    position = attributes.get('media_position', 0)
    updated_at = attributes.get('media_position_updated_at')
    if isinstance(data, dict) and data.get('state') == 'playing' and updated_at:
        position += (datetime.now(timezone.utc) - datetime.fromisoformat(updated_at)).total_seconds()
    position = max(0, position + int(offset))
    duration = attributes.get('media_duration')
    return min(position, duration) if duration else position


_YT_VIDEO_RENDERER_RE = re.compile(r'"videoRenderer"\s*:\s*\{\s*"videoId"\s*:\s*"([A-Za-z0-9_-]{11})"')
_YT_VIDEO_ID_RE = re.compile(r'"videoId"\s*:\s*"([A-Za-z0-9_-]{11})"')


def _fetch_youtube_top_video_id_sync(query: str, timeout: float = 3.0) -> str | None:
    """Fetch YouTube search HTML and return the first canonical video ID, or None on error."""
    url = f'https://www.youtube.com/results?search_query={quote_plus(query)}'
    req = urllib.request.Request(
        url,
        headers={
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36',
            'Accept-Language': 'en-US,en;q=0.9',
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read(524_288).decode('utf-8', errors='ignore')
    except Exception:
        return None
    match = _YT_VIDEO_RENDERER_RE.search(body) or _YT_VIDEO_ID_RE.search(body)
    return match.group(1) if match else None


async def resolve_youtube_video_url(query: str, *, timeout: float = 3.0) -> str | None:
    """Resolve the top YouTube watch URL (`youtube.com/watch?v=...`) for a play query."""
    cleaned = query.strip()
    if not cleaned:
        return None
    video_id = await asyncio.to_thread(_fetch_youtube_top_video_id_sync, cleaned, timeout)
    return f'https://www.youtube.com/watch?v={video_id}' if video_id else None


class MediaPlayerEntity(Entity):
    domain = 'media_player'
    ROUTING_RULES: ClassVar[tuple[str, ...]] = (
        'Use set_state on the primary TV media_player entity for opening TV apps ("open YouTube", "open Spotify", "open Netflix") even when "on the TV" is omitted.',
        'For "play <query> on YouTube" or "search <query> on YouTube", set include_app=true, app="https://www.youtube.com", include_media_action=true, media_action="play"|"search", include_media_query=true, media_query="<query>".',
        'For "play <query> on Spotify" (or "open Spotify and play <query>"), set include_app=true, app="spotify://", include_media_action=true, media_action="play", include_media_query=true, media_query="<query>".',
        'Never emit a bare media_play without media_query when the user named a specific song, artist, podcast, or video.',
    )
    OUTPUT_POLICY: ClassVar[str] = (
        'YouTube play resolves and launches the top matching video URL (falling back to search results on error); '
        'YouTube search opens search results; Spotify play dispatches directly via Music Assistant.'
    )
    properties = [
        Property('status', 'status', Access.READ, path='state'),
        # any state but off and standby is on, such as playing or paused
        Property('power', 'power', Access.READ_WRITE, Enum(['on', 'off']), path='state',
                 from_ha=lambda state: 'off' if state in ('off', 'standby') else 'on', service=lambda value: f'turn_{value}',
                 delay=POWER_DELAY),
        Property('source', 'source, input, or app', Access.READ_WRITE, Enum(at('attributes.source_list', [])),
                 path='attributes.source', service='select_source', field='source'),
        Property('app', 'app', Access.READ_WRITE, Enum(APPS), path='attributes.app_name', service='play_media', field='media_content_id'),
        Property('title', 'playing', Access.READ, path='attributes.media_title'),
        Property('artist', 'artist', Access.READ, path='attributes.media_artist'),
        Property('volume', 'volume', Access.READ_WRITE, Range(0, 100, step=5, unit='%'),
                 path='attributes.volume_level', from_ha=lambda level: round(level * 100),
                 service='volume_set', field='volume_level', to_ha=lambda volume, data: volume / 100),
        Property('volume_step', 'volume step', Access.WRITE,
                 Enum({'volume_up': 'Turn the volume up a step', 'volume_down': 'Turn the volume down a step'}),
                 service=lambda value: value),
        Property('mute', 'mute', Access.READ_WRITE, Bool(), path='attributes.is_volume_muted', service='volume_mute', field='is_volume_muted'),
        Property('sound_mode', 'sound mode', Access.READ_WRITE, Enum(at('attributes.sound_mode_list', [])),
                 path='attributes.sound_mode', service='select_sound_mode', field='sound_mode'),
        Property('focus', 'audio focus', Access.READ_WRITE, Enum(at('attributes.focus_preset_list', [])),
                 path='attributes.focus_preset', service='select_focus', field='focus'),
        Property('shuffle', 'shuffle', Access.READ_WRITE, Bool(), path='attributes.shuffle', service='shuffle_set', field='shuffle'),
        Property('repeat', 'repeat mode', Access.READ_WRITE,
                 Enum({'off': 'Repeat off', 'all': 'Repeat everything', 'one': 'Repeat the current track'}),
                 path='attributes.repeat', service='repeat_set', field='repeat'),
        Property('playback', 'playback', Access.WRITE, Enum({
            'media_play': 'Play or resume',
            'media_pause': 'Pause',
            'media_stop': 'Stop',
            'media_next_track': 'Skip to the next track or episode',
            'media_previous_track': 'Go back to the previous track or episode',
        }), service=lambda value: value),
        Property('seek', 'position within what is playing', Access.WRITE, Enum(SEEKS),
                 service='media_seek', field='seek_position', to_ha=seek_position),
        Property('media_action', 'media action', Access.WRITE, Enum(MEDIA_ACTIONS)),
        Property('media_query', 'media query', Access.WRITE, Text()),
    ]

    _REVERTIBLE_PROPS = frozenset({'power', 'source', 'volume', 'mute', 'sound_mode', 'focus', 'shuffle', 'repeat'})
    _AUDIO_COMPANION_ATTRS: ClassVar[tuple[str, ...]] = (
        'volume_level',
        'is_volume_muted',
        'sound_mode',
        'sound_mode_list',
        'focus_preset',
        'focus_preset_list',
    )
    _AUDIO_COMPANION_PROPS: ClassVar[frozenset[str]] = frozenset({
        'volume',
        'volume_step',
        'mute',
        'sound_mode',
        'focus',
    })
    _AUDIO_COMPANION_SERVICES: ClassVar[frozenset[str]] = frozenset({
        'volume_set',
        'volume_up',
        'volume_down',
        'volume_mute',
        'select_sound_mode',
        'select_focus',
    })

    def __init__(self, id: str, friendly_name: str, area_id: str | None, ha_tools: HATools | None):
        super().__init__(id, friendly_name, area_id, ha_tools)
        # companion entity for volume_set when this player only supports volume steps
        self.volume_entity_id: str | None = None
        # full audio companion owning volume, volume_step, mute, and sound_mode
        self.audio_companion_entity_id: str | None = None
        # companion Music Assistant player entity used for Spotify / audio playback
        self.ma_entity_id: str | None = None

    def affected_entity_ids(self) -> frozenset[str]:
        """Return physical entity IDs mutated when this media player or its companions are written."""
        ids = {self.id}
        if self.audio_companion_entity_id:
            ids.add(self.audio_companion_entity_id)
        if self.volume_entity_id:
            ids.add(self.volume_entity_id)
        if self.ma_entity_id:
            ids.add(self.ma_entity_id)
        return frozenset(ids)

    @classmethod
    def _merge_audio_attrs(cls, primary: EntityData, companion: EntityData | None) -> EntityData:
        """Overlay companion audio state, features, and `sound_mode_list` onto `primary` without mutating either."""
        if not isinstance(companion, dict):
            return primary
        comp_attrs = companion.get('attributes')
        if not isinstance(comp_attrs, dict):
            return primary
        merged_attrs = dict(primary.get('attributes') or {}) if isinstance(primary, dict) else {}
        changed = False
        for key in cls._AUDIO_COMPANION_ATTRS:
            if key in comp_attrs and comp_attrs[key] is not None:
                merged_attrs[key] = comp_attrs[key]
                changed = True
        comp_features = comp_attrs.get('supported_features')
        if isinstance(comp_features, int):
            audio_bits = comp_features & (VOLUME_SET | VOLUME_MUTE | VOLUME_STEP | SELECT_SOUND_MODE)
            if audio_bits:
                base_features = merged_attrs.get('supported_features')
                merged_attrs['supported_features'] = (base_features if isinstance(base_features, int) else 0) | audio_bits
                changed = True
        if not changed:
            return primary
        base = dict(primary) if isinstance(primary, dict) else {}
        base['attributes'] = merged_attrs
        return base

    def _with_live_audio_options(self, data: EntityData) -> EntityData:
        """Overlay live `sound_mode_list` and `focus_preset_list` from the HA WebSocket state cache."""
        ws_ready = getattr(self._hatools, '_ws_ready', False)
        ws_cache = getattr(self._hatools, '_ws_cache', None)
        if not (ws_ready and isinstance(ws_cache, dict)):
            return data
        audio_id = self.audio_companion_entity_id or self.id
        cached = ws_cache.get(audio_id)
        if not isinstance(cached, dict):
            return data
        cached_attrs = cached.get('attributes')
        if not isinstance(cached_attrs, dict):
            return data
        attrs = dict(data.get('attributes') or {}) if isinstance(data, dict) else {}
        changed = False
        for key in ('sound_mode_list', 'focus_preset_list'):
            live_list = cached_attrs.get(key)
            if isinstance(live_list, list) and attrs.get(key) != live_list:
                attrs[key] = list(live_list)
                changed = True
        if not changed:
            return data
        base = dict(data) if isinstance(data, dict) else {}
        base['attributes'] = attrs
        return base

    def _with_live_ws_state(self, data: EntityData) -> EntityData:
        """Overlay live primary `'state'` from the HA WebSocket cache when `data` has no state."""
        if isinstance(data, dict) and data.get('state') is not None:
            return data
        ws_ready = getattr(self._hatools, '_ws_ready', False)
        ws_cache = getattr(self._hatools, '_ws_cache', None)
        if not (ws_ready and isinstance(ws_cache, dict)):
            return data
        cached_primary = ws_cache.get(self.id)
        if not isinstance(cached_primary, dict):
            return data
        live_state = cached_primary.get('state')
        # Ignore unknown/unavailable HA states so callers still safely wake the device.
        if not isinstance(live_state, str) or not live_state or live_state in ('unknown', 'unavailable'):
            return data
        base = dict(data) if isinstance(data, dict) else {}
        base['state'] = live_state
        return base

    def _resolve_audio_data(self, data: EntityData | None) -> EntityData:
        """Return `data` (or `self.static_attrs`), refreshed with live cached audio options and primary state."""
        base = self.static_attrs if data is None else data
        if data is not None and data is not self.static_attrs:
            return base
        return self._with_live_ws_state(self._with_live_audio_options(base))

    async def fetch(self) -> EntityData:
        """Fetch live state, merging audio attributes and features from any paired audio companion."""
        if not self.audio_companion_entity_id:
            return await super().fetch()

        companion_id = self.audio_companion_entity_id

        async def _fetch_companion() -> EntityData | None:
            try:
                return json.loads(await self._hatools.state(companion_id))
            except Exception:
                return None

        primary, companion = await asyncio.gather(super().fetch(), _fetch_companion())
        return self._merge_audio_attrs(primary, companion)

    def questions(self, data: EntityData | None = None) -> JsonChoices:
        return super().questions(self._resolve_audio_data(data))

    def dynamic_option_candidates(self, data: EntityData) -> dict[str, tuple[bool, dict[str, str]]]:
        return super().dynamic_option_candidates(self._resolve_audio_data(data))

    def parse(self, response: SystemOneResponse, data: EntityData) -> dict[str, EntityValue]:
        return super().parse(response, self._resolve_audio_data(data))

    def report(self, response: SystemOneResponse, data: EntityData) -> list[str]:
        return super().report(response, self._resolve_audio_data(data))

    def report_intent(self, intent: PropertyIntent, data: EntityData) -> list[str]:
        return super().report_intent(intent, self._resolve_audio_data(data))

    def resolve_values(self, raw_values: dict[str, Any], data: EntityData) -> dict[str, EntityValue]:
        """Resolve media player `power='toggle'` against live state (standby counts as off)."""
        effective = self._resolve_audio_data(data)
        if raw_values.get('power') == 'toggle':
            is_on = effective.get('state') not in ('off', 'standby', None)
            resolved = dict(raw_values)
            resolved['power'] = 'off' if is_on else 'on'
            return super().resolve_values(resolved, effective)
        return super().resolve_values(raw_values, effective)

    async def revert(
        self,
        pre_data: EntityData,
        written_values: dict[str, EntityValue],
        upcoming_values: dict[str, EntityValue] | None = None,
        *,
        upcoming_by_entity: Mapping[str, Mapping[str, EntityValue]] | None = None,
    ) -> bool:
        """Restore pre-write media player state for properties not overwritten by `upcoming_values`."""
        upcoming = upcoming_values or {}
        overwrite_keys = set(upcoming)
        if self.audio_companion_entity_id and upcoming_by_entity:
            comp_upcoming = upcoming_by_entity.get(self.audio_companion_entity_id) or {}
            overwrite_keys |= set(comp_upcoming) & self._AUDIO_COMPANION_PROPS
        pre_state = self.read(pre_data)

        if self.audio_companion_entity_id is None:
            if pre_state.get('power') == 'off' and not upcoming:
                revert_vals: dict[str, EntityValue] = {'power': 'off'} if 'power' not in overwrite_keys else {}
            else:
                revert_vals = {}
                for prop_name in written_values:
                    if prop_name in overwrite_keys:
                        continue
                    if prop_name == 'volume_step' and 'volume' in pre_state and 'volume' not in overwrite_keys:
                        revert_vals['volume'] = pre_state['volume']
                    elif prop_name in pre_state and prop_name in self._REVERTIBLE_PROPS:
                        revert_vals[prop_name] = pre_state[prop_name]
                if revert_vals.get('power') == 'off':
                    revert_vals = {'power': 'off'}
        else:
            # With an independent audio companion, TV power and companion audio properties revert independently.
            revert_vals = {}
            tv_was_off = pre_state.get('power') == 'off'
            wrote_tv = any(k not in self._AUDIO_COMPANION_PROPS for k in written_values)
            upcoming_tv = any(k not in self._AUDIO_COMPANION_PROPS for k in upcoming)
            if tv_was_off and wrote_tv and not upcoming_tv and 'power' not in overwrite_keys:
                revert_vals['power'] = 'off'
            for prop_name in written_values:
                if prop_name in overwrite_keys:
                    continue
                if prop_name == 'volume_step' and 'volume' in pre_state and 'volume' not in overwrite_keys:
                    revert_vals['volume'] = pre_state['volume']
                elif prop_name in pre_state and prop_name in self._REVERTIBLE_PROPS:
                    if tv_was_off and prop_name not in self._AUDIO_COMPANION_PROPS and prop_name != 'power':
                        continue
                    revert_vals[prop_name] = pre_state[prop_name]

        if not revert_vals:
            return False
        return (await self.write(revert_vals, pre_data)).ok

    def _report_choice(self, prop: Property, key: str) -> str:
        # an app's key is its link, so report shows its name, such as netflix
        return APPS[key].lower() if prop.name == 'app' and key in APPS else key

    def _media_query_call(
        self,
        query: str,
        action: str,
        app: str | None,
        *,
        resolved_youtube_url: str | None = None,
    ) -> ServiceCall:
        """Build the HA service call for an open-ended media play or search query."""
        cleaned = query.strip()
        if app == YOUTUBE_APP_URL:
            # YouTube play launches the resolved top video URL when available, falling back to search results.
            yt_url = (
                resolved_youtube_url
                if (action == 'play' and resolved_youtube_url)
                else f'https://www.youtube.com/results?search_query={quote_plus(cleaned)}'
            )
            return ServiceCall(
                service='play_media',
                data={
                    'media_content_id': yt_url,
                    'media_content_type': 'url',
                },
            )
        if app == SPOTIFY_APP_URL:
            if action == 'search':
                return ServiceCall(
                    service='play_media',
                    data={
                        'media_content_id': f'spotify:search:{quote(cleaned, safe="")}',
                        'media_content_type': 'url',
                    },
                )
            if self.ma_entity_id:
                return ServiceCall(
                    domain='music_assistant',
                    service='play_media',
                    entity_id=self.ma_entity_id,
                    data={'media_id': cleaned, 'enqueue': 'play'},
                )
            return ServiceCall(
                service='play_media',
                data={
                    'media_content_id': f'spotify:search:{quote(cleaned, safe="")}',
                    'media_content_type': 'url',
                },
            )
        if app == NETFLIX_APP_URL:
            return ServiceCall(
                service='play_media',
                data={'media_content_id': NETFLIX_APP_URL, 'media_content_type': 'url'},
            )
        # No app specified: search defaults to YouTube; play defaults to Music Assistant when paired.
        if action == 'search' or not self.ma_entity_id:
            yt_url = (
                resolved_youtube_url
                if (action == 'play' and resolved_youtube_url)
                else f'https://www.youtube.com/results?search_query={quote_plus(cleaned)}'
            )
            return ServiceCall(
                service='play_media',
                data={
                    'media_content_id': yt_url,
                    'media_content_type': 'url',
                },
            )
        return ServiceCall(
            domain='music_assistant',
            service='play_media',
            entity_id=self.ma_entity_id,
            data={'media_id': cleaned, 'enqueue': 'play'},
        )

    def calls(
        self,
        values: dict[str, EntityValue],
        data: EntityData,
        *,
        resolved_youtube_url: str | None = None,
    ) -> list[ServiceCall]:
        # an exact volume sets the level directly, so drop any extra step the model also asked for
        filtered = dict(values)
        if 'volume' in filtered and 'volume_step' in filtered:
            filtered.pop('volume_step', None)

        raw_query = filtered.pop('media_query', None)
        raw_action = filtered.pop('media_action', None)
        query = raw_query.strip() if isinstance(raw_query, str) else ''

        media_call: ServiceCall | None = None
        if query:
            # Open-ended media query supersedes bare app launch and bare media_play resume.
            app = filtered.pop('app', None)
            if filtered.get('playback') == 'media_play':
                filtered.pop('playback', None)
            action = str(raw_action) if raw_action in MEDIA_ACTIONS else 'play'
            media_call = self._media_query_call(
                query,
                action,
                str(app) if isinstance(app, str) else None,
                resolved_youtube_url=resolved_youtube_url,
            )

        # Wake the player before launching an app, switching source, or running a local play_media query
        # whenever live state is off/standby or unknown (no-fetch writes); POWER_DELAY runs after turn_on.
        needs_wake = (
            'app' in filtered
            or 'source' in filtered
            or (media_call is not None and media_call.domain is None)
        )
        if needs_wake and filtered.get('power') != 'off' and data.get('state') in ('off', 'standby', None):
            filtered['power'] = 'on'

        # an app is opened as a link, and audio services delegate to paired volume/audio companions
        calls = super().calls(filtered, data)
        volume_target = self.audio_companion_entity_id or self.volume_entity_id
        for call in calls:
            if call.service == 'play_media' and call.domain is None:
                call.data['media_content_type'] = 'url'
            elif call.service == 'volume_set' and volume_target:
                call.entity_id = volume_target
            elif call.service in self._AUDIO_COMPANION_SERVICES and self.audio_companion_entity_id:
                call.entity_id = self.audio_companion_entity_id

        if media_call is not None:
            # Run after turn_on (so POWER_DELAY applies) and before follow-up adjustments.
            insert_at = 1 if calls and calls[0].service == 'turn_on' else 0
            calls.insert(insert_at, media_call)
        return calls

    async def write(
        self,
        values: dict[str, EntityValue],
        data: EntityData | None = None,
        *,
        allow_fetch: bool = True,
    ) -> WriteResult:
        """Execute media player writes, resolving the top YouTube video URL for live `play` queries."""
        if data is None:
            data = await self.fetch() if allow_fetch else self._resolve_audio_data(None)
        else:
            data = self._resolve_audio_data(data)

        # Keep only valid writable values before checking whether live YouTube resolution applies.
        properties = {prop.name: prop for prop in self.writable_properties}
        valid_values = {
            name: value
            for name, value in values.items()
            if name in properties and properties[name].options.valid(value, data)
        }

        resolved_yt_url: str | None = None
        raw_query = valid_values.get('media_query')
        query = raw_query.strip() if isinstance(raw_query, str) else ''
        raw_action = valid_values.get('media_action')
        action = str(raw_action) if raw_action in MEDIA_ACTIONS else 'play'
        app = valid_values.get('app')
        is_yt_play = bool(
            query
            and action == 'play'
            and (app == YOUTUBE_APP_URL or (app is None and not self.ma_entity_id))
        )
        if is_yt_play and not getattr(self._hatools, 'is_simulated', False):
            resolved_yt_url = await resolve_youtube_video_url(query)

        calls = self.calls(valid_values, data, resolved_youtube_url=resolved_yt_url)
        if not calls:
            return WriteResult(False)
        return WriteResult(await self._run_calls(calls) is None)

    def _describe_action(self, values: dict[str, EntityValue], data: EntityData) -> str:
        filtered = dict(values)
        if 'volume' in filtered and 'volume_step' in filtered:
            filtered.pop('volume_step', None)
        raw_query = filtered.get('media_query')
        if isinstance(raw_query, str) and raw_query.strip():
            query = raw_query.strip()
            action = str(filtered.get('media_action') or 'play')
            app = filtered.get('app')
            app_label = APPS.get(str(app)) if isinstance(app, str) else None
            verb = 'searching' if action == 'search' else 'playing'
            media_desc = f'{verb} "{query}" on {app_label}' if app_label else f'{verb} "{query}"'
            rest = {
                k: v
                for k, v in filtered.items()
                if k not in ('media_query', 'media_action', 'app') and not (k == 'playback' and v == 'media_play')
            }
            parts = [self._describe_property(prop, rest[prop.name]) for prop in self.writable_properties if prop.name in rest]
            insert_at = 1 if 'power' in rest else 0
            parts.insert(insert_at, media_desc)
            return f'{self.friendly_name} {", ".join(parts)}'
        filtered.pop('media_action', None)
        filtered.pop('media_query', None)
        return super()._describe_action(filtered, data)

    def describe_compact(self, data: EntityData) -> str:
        """Compact one-line media player state for the agentic scratchpad."""
        vals = self.read(data)
        if not vals:
            return f'{self.friendly_name}: no state'
        parts: list[str] = [str(vals.get('status') or vals.get('power') or 'unknown')]
        if 'app' in vals:
            parts.append(f'app={vals["app"]}')
        elif 'source' in vals:
            parts.append(f'source={vals["source"]}')
        if 'title' in vals:
            parts.append(f'title="{vals["title"]}"')
        if 'volume' in vals:
            parts.append(f'vol={vals["volume"]}%')
        if vals.get('mute') is True:
            parts.append('muted')
        if 'sound_mode' in vals:
            parts.append(f'sound_mode={vals["sound_mode"]}')
        if 'focus' in vals:
            parts.append(f'focus={vals["focus"]}')
        return f'{self.friendly_name}: {", ".join(parts)}'

    def speak(self, props: Sequence[str], data: EntityData) -> str:
        """Render selected media player properties into a natural spoken sentence."""
        vals = self.read(data)
        if not vals:
            return f"I don't have the current state for {self.friendly_name}."
        chosen = [p for p in props if p in vals] if props else [p for p in ('status', 'title', 'app', 'volume') if p in vals]
        if not chosen:
            chosen = list(vals)
        if chosen == ['volume']:
            return f'{self.friendly_name} volume is at {vals["volume"]} percent.'
        if chosen == ['mute']:
            return f'{self.friendly_name} is {"muted" if vals["mute"] else "unmuted"}.'
        if chosen == ['power']:
            return f'{self.friendly_name} is {vals["power"]}.'
        if chosen == ['sound_mode']:
            return f'{self.friendly_name} sound mode is {vals["sound_mode"]}.'
        if chosen == ['focus']:
            return f'{self.friendly_name} audio focus is {vals["focus"]}.'
        parts: list[str] = []
        if 'status' in chosen:
            parts.append(str(vals['status']))
        elif 'power' in chosen:
            parts.append(str(vals['power']))
        if 'title' in chosen:
            title_str = f'{vals["title"]} by {vals["artist"]}' if 'artist' in chosen else str(vals['title'])
            parts.append(f'playing {title_str}')
        elif 'artist' in chosen:
            parts.append(f'artist {vals["artist"]}')
        if 'app' in chosen:
            parts.append(f'on {vals["app"]}')
        elif 'source' in chosen:
            parts.append(f'on {vals["source"]}')
        if 'volume' in chosen:
            parts.append(f'volume {vals["volume"]} percent')
        if 'mute' in chosen and vals['mute']:
            parts.append('muted')
        if 'sound_mode' in chosen:
            parts.append(f'sound mode {vals["sound_mode"]}')
        if 'focus' in chosen:
            parts.append(f'audio focus {vals["focus"]}')
        if 'shuffle' in chosen:
            parts.append(f'shuffle {"on" if vals["shuffle"] else "off"}')
        if 'repeat' in chosen:
            parts.append(f'repeat {vals["repeat"]}')
        return f'{self.friendly_name} is {", ".join(parts)}.' if parts else f'{self.friendly_name} is {vals.get("status", "ready")}.'

    @staticmethod
    def _describe_property(prop: Property, value: EntityValue) -> str:
        match prop.name:
            case 'source': return f'switched to {value}'
            case 'app': return f'opened {APPS.get(value, value)}'
            case 'volume_step': return 'volume turned up' if value == 'volume_up' else 'volume turned down'
            case 'mute': return 'muted' if value else 'unmuted'
            case 'shuffle': return f'shuffle turned {"on" if value else "off"}'
            case 'repeat': return 'repeat turned off' if value == 'off' else f'repeat set to {value}'
            case 'playback': return _PLAYBACK_ACTIONS.get(value, str(value))
            case 'focus': return f'audio focus set to {value}'
            case 'seek':
                seek = str(value)
                return f'seeked {SEEKS[seek].lower()}' if seek in SEEKS else f'seeked {seek}s'
            case _: return Entity._describe_property(prop, value)
