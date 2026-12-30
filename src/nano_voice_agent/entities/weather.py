"""Read-only Home Assistant weather entities (compact current, hourly, and daily targets)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
import json
import math
from typing import Any, ClassVar

from nano_voice_agent.entities.entity import Access, Entity, EntityData, JsonChoices, Property, Range


def _local_now_str() -> str:
    """Format the current local time concisely for weather context lines."""
    return datetime.now().astimezone().strftime('%a %H:%M')


def _fmt_temp(value: Any, unit: str = '') -> str:
    """Format a temperature value cleanly without trailing `.0` noise."""
    if value is None:
        return ''
    try:
        num = float(value)
        num_str = str(int(round(num))) if abs(num - round(num)) < 0.05 else f'{num:.1f}'
    except (TypeError, ValueError):
        num_str = str(value)
    return f'{num_str}{unit}'


def _parse_local_dt(raw: Any) -> datetime | None:
    """Parse an ISO timestamp into local timezone, returning None on invalid input."""
    if not isinstance(raw, str) or not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace('Z', '+00:00'))
    except ValueError:
        return None
    return dt.astimezone() if dt.tzinfo is not None else dt


def _parse_daily_dt(raw: Any) -> datetime | None:
    """Parse a daily forecast timestamp, keeping the UTC date for date-only UTC-midnight markers."""
    if not isinstance(raw, str) or not raw:
        return None
    if raw.endswith(('T00:00:00+00:00', 'T00:00:00Z')) and len(raw) >= 10:
        try:
            return datetime.fromisoformat(raw[:10])
        except ValueError:
            return None
    return _parse_local_dt(raw)


def _fmt_condition(raw: Any) -> str:
    """Convert HA condition slugs like `partlycloudy` into spoken/readable words."""
    text = str(raw or '').strip()
    mapping = {
        'partlycloudy': 'partly cloudy',
        'clear-night': 'clear',
        'lightning-rainy': 'thunderstorms',
        'snowy-rainy': 'sleet',
        'windy-variant': 'windy',
    }
    return mapping.get(text, text.replace('-', ' ').replace('_', ' '))


def _to_float(value: Any) -> float | None:
    """Convert numeric weather attribute to float, returning None if missing or non-numeric."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
        return num if math.isfinite(num) else None
    except (TypeError, ValueError):
        return None


def _compute_feels_like(
    temp: Any,
    humidity: Any = None,
    wind_speed: Any = None,
    *,
    temp_unit: str = '°C',
    wind_unit: str = 'km/h',
) -> float | None:
    """Compute feels-like temperature from temp, humidity, and wind when native apparent_temperature is absent."""
    t_raw = _to_float(temp)
    if t_raw is None:
        return None

    is_f = 'f' in str(temp_unit or '').lower()
    t_c = (t_raw - 32.0) * 5.0 / 9.0 if is_f else t_raw

    # Convert wind speed to km/h and m/s for standard wind-chill and Steadman formulas.
    w_raw = _to_float(wind_speed)
    w_unit = str(wind_unit or 'km/h').lower()
    if w_raw is None:
        w_kmh: float | None = None
    elif 'mph' in w_unit or 'mi/h' in w_unit:
        w_kmh = w_raw * 1.60934
    elif 'm/s' in w_unit:
        w_kmh = w_raw * 3.6
    else:
        w_kmh = w_raw

    rh = _to_float(humidity)

    # Canadian/NWS wind chill for cold windy conditions.
    if t_c <= 10.0 and w_kmh is not None and w_kmh >= 4.8:
        feels_c = 13.12 + 0.6215 * t_c - 11.37 * (w_kmh ** 0.16) + 0.3965 * t_c * (w_kmh ** 0.16)
    elif rh is not None and w_kmh is not None:
        # Australian BoM Steadman apparent temperature for mild/warm conditions.
        vapour_pressure = (max(0.0, min(100.0, rh)) / 100.0) * 6.105 * math.exp(17.27 * t_c / (237.7 + t_c))
        feels_c = t_c + 0.33 * vapour_pressure - 0.70 * (w_kmh / 3.6) - 4.00
    else:
        return None

    feels = (feels_c * 9.0 / 5.0 + 32.0) if is_f else feels_c
    return round(feels, 1)


def _extract_feels_like(
    entry: dict[str, Any],
    *,
    temp_unit: str = '°C',
    wind_unit: str = 'km/h',
) -> float | None:
    """Return native apparent/feels-like temperature if available, else compute fallback."""
    for key in ('apparent_temperature', 'feels_like'):
        val = _to_float(entry.get(key))
        if val is not None:
            return round(val, 1)
    return _compute_feels_like(
        entry.get('temperature'),
        entry.get('humidity'),
        entry.get('wind_speed'),
        temp_unit=temp_unit,
        wind_unit=wind_unit,
    )


_RAINY_CONDITIONS = frozenset({'rainy', 'pouring', 'lightning-rainy', 'snowy-rainy', 'hail'})


def _speak_rain_sentence(attrs: dict[str, Any], raw_condition: str) -> str:
    """Format a concise spoken rain/precipitation status sentence."""
    prob = _to_float(attrs.get('precipitation_probability'))
    precip = _to_float(attrs.get('precipitation'))
    precip_unit = str(attrs.get('precipitation_unit') or 'mm')
    is_raining = raw_condition in _RAINY_CONDITIONS

    if is_raining:
        cond_word = _fmt_condition(raw_condition)
        if precip is not None and precip > 0:
            unit_word = 'millimeters' if precip_unit == 'mm' else precip_unit
            return f"It's currently {cond_word} with {precip:.1f} {unit_word} of precipitation."
        if prob is not None:
            return f"It's currently {cond_word} with a {int(round(prob))} percent chance of rain."
        return f"It's currently {cond_word}."

    if precip is not None and precip > 0:
        unit_word = 'millimeters' if precip_unit == 'mm' else precip_unit
        if prob is not None:
            return f'There is a {int(round(prob))} percent chance of rain with {precip:.1f} {unit_word} of precipitation.'
        return f'Expect about {precip:.1f} {unit_word} of precipitation.'

    if prob is not None:
        pct = int(round(prob))
        if pct <= 0:
            return 'No rain expected.'
        return f'There is a {pct} percent chance of rain.'

    return 'No rain right now.'


def _speak_cloudiness_sentence(attrs: dict[str, Any], cond: str) -> str:
    """Format a concise spoken cloudiness sentence from cloud_coverage or condition."""
    cloud = _to_float(attrs.get('cloud_coverage'))
    if cloud is not None:
        return f'Cloud cover is {int(round(cloud))} percent.'
    if cond:
        return f'Skies are {cond}.'
    return 'Cloud cover is unavailable.'


class WeatherCurrentEntity(Entity):
    """Compact read-only current weather entity fetching only `/api/states/{base_id}`."""

    domain = 'weather'
    ROUTING_RULES: ClassVar[tuple[str, ...]] = (
        'Use speak_state on *_current ONLY for present-time weather questions (temperature, weather now, feels-like, rain now, cloudiness, humidity, wind).',
        'If the user asks only for the current temperature, set ONLY {"speak_temperature": true}.',
        'If the user asks for the general weather right now ("what is the weather"), set {"speak_temperature": true, "speak_feels_like": true, "speak_rain": true, "speak_cloudiness": true}.',
        'If the user asks for a single current attribute (feels-like, rain, cloudiness, humidity, wind), set only that speak_<prop> flag.',
        'NEVER target *_current for future times ("in 1 hour", "tonight", "tomorrow", "Friday") or daily high/low queries.',
    )
    OUTPUT_POLICY: ClassVar[str] = (
        'Temperature queries return only the temperature; general weather queries return temperature, '
        'feels-like temperature, rain/precipitation, and cloudiness.'
    )
    properties = [
        Property('condition', 'current weather condition', Access.READ, path='state'),
        Property('temperature', 'current temperature', Access.READ, path='attributes.temperature'),
        Property('feels_like', 'feels-like temperature', Access.READ, path='attributes.apparent_temperature'),
        Property('rain', 'rain and precipitation', Access.READ, path='attributes.precipitation_probability'),
        Property('cloudiness', 'cloudiness', Access.READ, path='attributes.cloud_coverage'),
        Property('humidity', 'outside humidity', Access.READ, Range(0, 100, unit='%'), path='attributes.humidity'),
        Property('wind_speed', 'wind speed', Access.READ, path='attributes.wind_speed'),
    ]

    def __init__(self, base_id: str, friendly_name: str, area_id: str | None, ha_tools):
        super().__init__(f'{base_id}_current', f'{friendly_name} Current', area_id, ha_tools)
        self._ha_entity_id = base_id
        self._base_name = friendly_name

    @property
    def target_label(self) -> str:
        return f'Weather now: current conditions and temperature ({self._base_name})'

    async def fetch(self) -> EntityData:
        data = json.loads(await self._hatools.state(self._ha_entity_id))
        attrs = data.setdefault('attributes', {}) if isinstance(data, dict) else {}
        # Providers like Open-Meteo omit apparent_temperature/cloud_coverage/humidity/precipitation on current state
        # while providing them on hourly[0]; enrich missing fields via a single fast hourly forecast lookup.
        missing_keys = ('apparent_temperature', 'cloud_coverage', 'humidity', 'precipitation')
        if (
            not getattr(self._hatools, 'is_simulated', False)
            and isinstance(attrs, dict)
            and any(attrs.get(k) is None for k in missing_keys)
        ):
            try:
                hourly = await self._hatools.forecast(self._ha_entity_id, 'hourly')
            except Exception:
                hourly = []
            if hourly and isinstance(hourly[0], dict):
                # Pick the hourly entry closest to current local time (falling back to hourly[0]).
                now_ts = datetime.now().astimezone().timestamp()
                best = hourly[0]
                best_diff = float('inf')
                for slot in hourly[:4]:
                    if not isinstance(slot, dict):
                        continue
                    dt = _parse_local_dt(slot.get('datetime'))
                    if dt is not None:
                        diff = abs(dt.timestamp() - now_ts)
                        if diff < best_diff:
                            best_diff = diff
                            best = slot
                for k in ('apparent_temperature', 'cloud_coverage', 'humidity', 'precipitation', 'precipitation_probability'):
                    if attrs.get(k) is None and best.get(k) is not None:
                        attrs[k] = best[k]
        return data

    def describe_compact(self, data: EntityData) -> str:
        """Format current weather as a compact ~25-token line for the Ettin scratchpad."""
        attrs = data.get('attributes') or {}
        unit = str(attrs.get('temperature_unit') or '°')
        wind_unit = str(attrs.get('wind_speed_unit') or '')
        parts: list[str] = []
        if cond := _fmt_condition(data.get('state')):
            parts.append(cond)
        if (temp := attrs.get('temperature')) is not None:
            parts.append(_fmt_temp(temp, unit))
        if (feels := _extract_feels_like(attrs, temp_unit=unit, wind_unit=wind_unit)) is not None:
            parts.append(f'feels={_fmt_temp(feels, unit)}')
        if (cloud := _to_float(attrs.get('cloud_coverage'))) is not None:
            parts.append(f'cloud={int(round(cloud))}%')
        if (prob := _to_float(attrs.get('precipitation_probability'))) is not None:
            parts.append(f'rain={int(round(prob))}%')
        elif (precip := _to_float(attrs.get('precipitation'))) is not None and precip > 0:
            parts.append(f'rain={precip:.1f}mm')
        if (hum := attrs.get('humidity')) is not None:
            parts.append(f'humidity={hum}%')
        if (wind := attrs.get('wind_speed')) is not None:
            parts.append(f'wind={wind}{(" " + wind_unit) if wind_unit else ""}')
        body = ', '.join(parts) if parts else 'no data'
        return f'Weather now ({_local_now_str()}): {body}'

    def describe(self, data: EntityData) -> str:
        """Format rich current weather details for LLM answer synthesis."""
        attrs = data.get('attributes') or {}
        unit = str(attrs.get('temperature_unit') or '°C')
        wind_unit = str(attrs.get('wind_speed_unit') or 'km/h')
        precip_unit = str(attrs.get('precipitation_unit') or 'mm')
        fields: list[str] = []
        if cond := _fmt_condition(data.get('state')):
            fields.append(f'condition={cond}')
        if (temp := attrs.get('temperature')) is not None:
            fields.append(f'temperature={_fmt_temp(temp, unit)}')
        if (feels := _extract_feels_like(attrs, temp_unit=unit, wind_unit=wind_unit)) is not None:
            fields.append(f'feels_like={_fmt_temp(feels, unit)}')
        if (cloud := _to_float(attrs.get('cloud_coverage'))) is not None:
            fields.append(f'cloud_coverage={int(round(cloud))}%')
        if (prob := _to_float(attrs.get('precipitation_probability'))) is not None:
            fields.append(f'rain_probability={int(round(prob))}%')
        if (precip := _to_float(attrs.get('precipitation'))) is not None:
            fields.append(f'precipitation={precip:.1f} {precip_unit}')
        if (hum := attrs.get('humidity')) is not None:
            fields.append(f'humidity={hum}%')
        if (wind := attrs.get('wind_speed')) is not None:
            fields.append(f'wind={wind} {wind_unit}'.strip())
        return f'Current weather ({_local_now_str()}): ' + (', '.join(fields) if fields else 'unavailable')

    def speak(self, props: Sequence[str], data: EntityData) -> str:
        """Render selected current weather properties into a natural spoken sentence."""
        attrs = data.get('attributes') or {}
        raw_cond = str(data.get('state') or '').strip()
        cond = _fmt_condition(raw_cond)
        temp = attrs.get('temperature')
        unit = str(attrs.get('temperature_unit') or '°C')
        wind_unit = str(attrs.get('wind_speed_unit') or '')
        feels = _extract_feels_like(attrs, temp_unit=unit, wind_unit=wind_unit)
        hum = attrs.get('humidity')
        wind = attrs.get('wind_speed')

        chosen = set(props) if props else {'temperature', 'feels_like', 'rain', 'cloudiness'}
        parts: list[str] = []

        # Primary temperature / feels-like / condition lead sentence.
        want_temp = 'temperature' in chosen and temp is not None
        want_feels = 'feels_like' in chosen and feels is not None
        want_cond = 'condition' in chosen and bool(cond)

        if want_temp and want_feels and want_cond:
            parts.append(f"It's currently {_fmt_temp(temp)} degrees, feels like {_fmt_temp(feels)} degrees, and {cond}.")
        elif want_temp and want_feels:
            parts.append(f"It's currently {_fmt_temp(temp)} degrees and feels like {_fmt_temp(feels)} degrees.")
        elif want_temp and want_cond:
            parts.append(f"It's currently {_fmt_temp(temp)} degrees and {cond}.")
        elif want_temp:
            parts.append(f"It's currently {_fmt_temp(temp)} degrees outside.")
        elif want_feels:
            parts.append(f'It feels like {_fmt_temp(feels)} degrees outside.')
        elif want_cond:
            parts.append(f"It's currently {cond} outside.")
        elif 'feels_like' in chosen:
            parts.append("I don't have the feels-like temperature right now.")

        if 'cloudiness' in chosen:
            parts.append(_speak_cloudiness_sentence(attrs, cond))
        if 'rain' in chosen:
            parts.append(_speak_rain_sentence(attrs, raw_cond))
        if 'humidity' in chosen and hum is not None:
            parts.append(f'Humidity is {hum} percent.')
        if 'wind_speed' in chosen and wind is not None:
            suffix = f' {wind_unit}' if wind_unit else ''
            parts.append(f'Wind speed is {wind}{suffix}.')

        if not parts:
            return f'Current weather: {cond or "unavailable"}.'
        return ' '.join(parts)


class WeatherHourlyEntity(Entity):
    """Read-only hourly forecast entity fetching only `weather.get_forecasts(hourly)`."""

    domain = 'weather'
    MAX_HOURS = 12
    MAX_HOURS_LLM = 48
    ROUTING_RULES: ClassVar[tuple[str, ...]] = (
        'Use get_state(*_hourly) -> answer for any specific future-hour or near-term weather query ("in 1 hour", "in 2 hours", "at 6 PM", "tonight", "will it rain later", "cloudiness this evening").',
        'Use speak_state(*_hourly, {"speak_hourly": true}) only for generic "what is the hourly forecast?" requests.',
    )
    OUTPUT_POLICY: ClassVar[str] = (
        'When answering from hourly data: return only temperature if temperature was asked; '
        'return temperature, feels-like, rain/precipitation, and cloudiness if general weather was asked.'
    )
    properties = [
        Property('hourly', 'hourly forecast', Access.READ),
    ]

    def __init__(self, base_id: str, friendly_name: str, area_id: str | None, ha_tools):
        super().__init__(f'{base_id}_hourly', f'{friendly_name} Hourly', area_id, ha_tools)
        self._ha_entity_id = base_id
        self._base_name = friendly_name

    @property
    def target_label(self) -> str:
        return f'Hourly weather forecast ({self._base_name})'

    async def fetch(self) -> EntityData:
        hourly = await self._hatools.forecast(self._ha_entity_id, 'hourly')
        return {'hourly_forecast': hourly}

    def describe_compact(self, data: EntityData) -> str:
        """Format the next 12 hours as a compact ~70-90 token line for the Ettin scratchpad."""
        entries = (data.get('hourly_forecast') or [])[: self.MAX_HOURS]
        if not entries:
            return f'Hourly weather ({_local_now_str()}): unavailable'
        slots: list[str] = []
        for entry in entries:
            dt = _parse_local_dt(entry.get('datetime'))
            label = dt.strftime('%H:%M') if dt else ''
            temp = _fmt_temp(entry.get('temperature'), '°')
            cond = _fmt_condition(entry.get('condition'))
            extras: list[str] = []
            if (prob := _to_float(entry.get('precipitation_probability'))) is not None:
                extras.append(f'{int(round(prob))}%')
            elif (precip := _to_float(entry.get('precipitation'))) is not None and precip > 0:
                extras.append(f'{precip:.1f}mm')
            if (cloud := _to_float(entry.get('cloud_coverage'))) is not None:
                extras.append(f'c{int(round(cloud))}%')
            piece = ' '.join(p for p in (label, temp, cond, *extras) if p)
            if piece:
                slots.append(piece.strip())
        return f'Hourly weather ({_local_now_str()}): ' + ' | '.join(slots)

    def describe(self, data: EntityData) -> str:
        """Format up to 48 hours of rich forecast fields for LLM answer synthesis."""
        entries = (data.get('hourly_forecast') or [])[: self.MAX_HOURS_LLM]
        if not entries:
            return f'Hourly weather ({_local_now_str()}): unavailable'
        lines: list[str] = [f'Hourly weather forecast (now: {_local_now_str()}):']
        for entry in entries:
            dt = _parse_local_dt(entry.get('datetime'))
            ts = dt.strftime('%a %H:%M') if dt else str(entry.get('datetime') or 'unknown')
            parts: list[str] = []
            if (temp := entry.get('temperature')) is not None:
                parts.append(f'temp={_fmt_temp(temp, "°C")}')
            if (feels := _extract_feels_like(entry)) is not None:
                parts.append(f'feels_like={_fmt_temp(feels, "°C")}')
            if cond := _fmt_condition(entry.get('condition')):
                parts.append(f'cond={cond}')
            if (cloud := _to_float(entry.get('cloud_coverage'))) is not None:
                parts.append(f'cloud={int(round(cloud))}%')
            if (prob := _to_float(entry.get('precipitation_probability'))) is not None:
                parts.append(f'rain_prob={int(round(prob))}%')
            if (precip := _to_float(entry.get('precipitation'))) is not None:
                if precip > 0:
                    parts.append(f'precip={precip:.1f}mm')
                elif prob is None:
                    parts.append('rain=none')
            lines.append(f'- {ts}: ' + ', '.join(parts))
        return '\n'.join(lines)

    def speak_questions(self) -> JsonChoices:
        return {
            'speak_hourly': {
                'type': 'noul',
                'question': 'Should the assistant speak the upcoming hourly weather forecast?',
            }
        }

    def speak(self, props: Sequence[str], data: EntityData) -> str:
        """Render a concise spoken summary of the next several hours."""
        entries = (data.get('hourly_forecast') or [])[:6]
        if not entries:
            return "I don't have the hourly weather forecast right now."
        temps = [float(e['temperature']) for e in entries if e.get('temperature') is not None]
        conds = [_fmt_condition(e.get('condition')) for e in entries if e.get('condition')]
        rain_probs = [int(round(float(e['precipitation_probability']))) for e in entries if e.get('precipitation_probability') is not None]
        parts: list[str] = []
        if conds:
            parts.append(f'Over the next {len(entries)} hours, expect {conds[0]}')
        else:
            parts.append(f'Over the next {len(entries)} hours')
        if temps:
            lo, hi = _fmt_temp(min(temps)), _fmt_temp(max(temps))
            parts[-1] += f' with temperatures between {lo} and {hi} degrees.' if lo != hi else f' around {hi} degrees.'
        else:
            parts[-1] += '.'
        if rain_probs and max(rain_probs) >= 30:
            parts.append(f'Up to a {max(rain_probs)} percent chance of precipitation.')
        return ' '.join(parts)


class WeatherDailyEntity(Entity):
    """Read-only daily forecast entity fetching only `weather.get_forecasts(daily)`."""

    domain = 'weather'
    MAX_DAYS = 5
    MAX_DAYS_LLM = 7
    ROUTING_RULES: ClassVar[tuple[str, ...]] = (
        'Use get_state(*_daily) -> answer for any daily high/low query ("low today", "high tomorrow"), specific future day ("temperature tomorrow", "weather on Friday"), or multi-day outlook ("rain this weekend", "warmest day this week").',
        'Use speak_state(*_daily, {"speak_daily": true}) only for generic "what is the daily forecast?" requests.',
    )
    OUTPUT_POLICY: ClassVar[str] = (
        'When answering from daily data: return only the requested high/low or temperature if temperature was asked; '
        'return high/low temperature, feels-like, rain/precipitation, and cloudiness if general weather was asked.'
    )
    properties = [
        Property('daily', 'daily forecast', Access.READ),
    ]

    def __init__(self, base_id: str, friendly_name: str, area_id: str | None, ha_tools):
        super().__init__(f'{base_id}_daily', f'{friendly_name} Daily', area_id, ha_tools)
        self._ha_entity_id = base_id
        self._base_name = friendly_name

    @property
    def target_label(self) -> str:
        return f'Daily weather forecast ({self._base_name})'

    async def fetch(self) -> EntityData:
        daily = await self._hatools.forecast(self._ha_entity_id, 'daily')
        # Enrich daily cloud_coverage from hourly slots when the provider omits cloud_coverage on daily (e.g. Open-Meteo).
        if (
            not getattr(self._hatools, 'is_simulated', False)
            and daily
            and any(isinstance(e, dict) and e.get('cloud_coverage') is None for e in daily)
        ):
            try:
                hourly = await self._hatools.forecast(self._ha_entity_id, 'hourly')
            except Exception:
                hourly = []
            if hourly:
                clouds_local: dict[str, list[float]] = {}
                clouds_utc: dict[str, list[float]] = {}
                for slot in hourly:
                    if not isinstance(slot, dict):
                        continue
                    cc = _to_float(slot.get('cloud_coverage'))
                    raw_dt = str(slot.get('datetime') or '')
                    dt = _parse_local_dt(raw_dt)
                    if cc is not None and dt is not None:
                        clouds_local.setdefault(dt.strftime('%Y-%m-%d'), []).append(cc)
                        if len(raw_dt) >= 10:
                            clouds_utc.setdefault(raw_dt[:10], []).append(cc)
                enriched: list[dict[str, Any]] = []
                for entry in daily:
                    if not isinstance(entry, dict):
                        continue
                    copy_e = dict(entry)
                    if copy_e.get('cloud_coverage') is None:
                        raw_dt = str(copy_e.get('datetime') or '')
                        dt = _parse_local_dt(raw_dt)
                        vals = None
                        if raw_dt.endswith(('T00:00:00+00:00', 'T00:00:00Z')) and len(raw_dt) >= 10:
                            vals = clouds_utc.get(raw_dt[:10])
                        if not vals and dt is not None:
                            vals = clouds_local.get(dt.strftime('%Y-%m-%d'))
                        if not vals and len(raw_dt) >= 10:
                            vals = clouds_utc.get(raw_dt[:10])
                        if vals:
                            copy_e['cloud_coverage'] = round(sum(vals) / len(vals))
                    enriched.append(copy_e)
                daily = enriched
        return {'daily_forecast': daily}

    def describe_compact(self, data: EntityData) -> str:
        """Format the next 5 days as a compact ~60-80 token line for the Ettin scratchpad."""
        entries = (data.get('daily_forecast') or [])[: self.MAX_DAYS]
        if not entries:
            return f'Daily weather ({_local_now_str()}): unavailable'
        slots: list[str] = []
        for entry in entries:
            dt = _parse_daily_dt(entry.get('datetime'))
            day = dt.strftime('%a') if dt else ''
            hi = _fmt_temp(entry.get('temperature'))
            lo = _fmt_temp(entry.get('templow'))
            temps = f'{hi}/{lo}°' if hi and lo else (f'{hi}°' if hi else '')
            cond = _fmt_condition(entry.get('condition'))
            extras: list[str] = []
            if (prob := _to_float(entry.get('precipitation_probability'))) is not None:
                extras.append(f'{int(round(prob))}%')
            elif (precip := _to_float(entry.get('precipitation'))) is not None and precip > 0:
                extras.append(f'{precip:.1f}mm')
            if (cloud := _to_float(entry.get('cloud_coverage'))) is not None:
                extras.append(f'c{int(round(cloud))}%')
            piece = ' '.join(p for p in (day, temps, cond, *extras) if p)
            if piece:
                slots.append(piece.strip())
        return f'Daily weather ({_local_now_str()}): ' + ' | '.join(slots)

    def describe(self, data: EntityData) -> str:
        """Format up to 7 days of rich forecast fields for LLM answer synthesis."""
        entries = (data.get('daily_forecast') or [])[: self.MAX_DAYS_LLM]
        if not entries:
            return f'Daily weather ({_local_now_str()}): unavailable'
        lines: list[str] = [f'Daily weather forecast (now: {_local_now_str()}):']
        for entry in entries:
            dt = _parse_daily_dt(entry.get('datetime'))
            day = dt.strftime('%a %b %d') if dt else str(entry.get('datetime') or 'unknown')
            parts: list[str] = []
            if (hi := entry.get('temperature')) is not None:
                parts.append(f'high={_fmt_temp(hi, "°C")}')
            if (lo := entry.get('templow')) is not None:
                parts.append(f'low={_fmt_temp(lo, "°C")}')
            if (feels := _extract_feels_like(entry)) is not None:
                parts.append(f'feels_like={_fmt_temp(feels, "°C")}')
            if cond := _fmt_condition(entry.get('condition')):
                parts.append(f'cond={cond}')
            if (cloud := _to_float(entry.get('cloud_coverage'))) is not None:
                parts.append(f'cloud={int(round(cloud))}%')
            if (prob := _to_float(entry.get('precipitation_probability'))) is not None:
                parts.append(f'rain_prob={int(round(prob))}%')
            if (precip := _to_float(entry.get('precipitation'))) is not None:
                if precip > 0:
                    parts.append(f'precip={precip:.1f}mm')
                elif prob is None:
                    parts.append('rain=none')
            lines.append(f'- {day}: ' + ', '.join(parts))
        return '\n'.join(lines)

    def speak_questions(self) -> JsonChoices:
        return {
            'speak_daily': {
                'type': 'noul',
                'question': 'Should the assistant speak the daily weather forecast?',
            }
        }

    def speak(self, props: Sequence[str], data: EntityData) -> str:
        """Render a concise spoken summary for the next two daily entries."""
        entries = (data.get('daily_forecast') or [])[:2]
        if not entries:
            return "I don't have the daily weather forecast right now."
        today = datetime.now().astimezone().date()
        sentences: list[str] = []
        for idx, entry in enumerate(entries):
            dt = _parse_daily_dt(entry.get('datetime'))
            if dt is not None and (delta := (dt.date() - today).days) >= 0:
                label = 'Today' if delta == 0 else ('Tomorrow' if delta == 1 else dt.strftime('%A'))
            else:
                label = 'Today' if idx == 0 else ('Tomorrow' if idx == 1 else (dt.strftime('%A') if dt else 'Next'))
            cond = _fmt_condition(entry.get('condition'))
            hi = _fmt_temp(entry.get('temperature'))
            lo = _fmt_temp(entry.get('templow'))
            parts: list[str] = [label]
            if cond:
                parts.append(f'is {cond}')
            if hi and lo:
                parts.append(f'with a high of {hi} and a low of {lo}')
            elif hi:
                parts.append(f'with a high of {hi}')
            sentences.append(' '.join(parts) + '.')
        return ' '.join(sentences)


WeatherEntity = WeatherCurrentEntity
