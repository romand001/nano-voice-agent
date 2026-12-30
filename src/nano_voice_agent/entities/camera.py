"""Home Assistant camera privacy/recording switch entity for pausing and resuming."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from nano_voice_agent.entities.entity import Entity, EntityData, EntityValue, JsonChoices, POWER, WriteResult


class CameraEntity(Entity):
    """Camera privacy/recording switch entity (`on`=resumed/live, `off`=paused/privacy mode)."""

    domain = 'switch'
    properties = [POWER]

    def describe(self, data: EntityData) -> str:
        """Render full multi-line camera status for LLM context."""
        state = data.get('state') if isinstance(data, Mapping) else None
        if state == 'on':
            return f'{self.friendly_name}:\n\tpower on (active).'
        if state == 'off':
            return f'{self.friendly_name}:\n\tpower off (paused, privacy mode).'
        return f'{self.friendly_name}: no state available.'

    def describe_compact(self, data: EntityData) -> str:
        """Compact single-line camera status for the agentic scratchpad."""
        state = data.get('state') if isinstance(data, Mapping) else None
        if state == 'on':
            return f'{self.friendly_name}: on (active)'
        if state == 'off':
            return f'{self.friendly_name}: off (paused, privacy mode)'
        return f'{self.friendly_name}: no state'

    def speak(self, props: Sequence[str], data: EntityData) -> str:
        """Render camera active/paused status into a concise natural spoken sentence."""
        del props
        state = data.get('state') if isinstance(data, Mapping) else None
        if state == 'on':
            return f'{self.friendly_name} is on and active.'
        if state == 'off':
            return f'{self.friendly_name} is paused in privacy mode.'
        return f"I don't have the current state for {self.friendly_name}."

    def questions(self, data: EntityData | None = None) -> JsonChoices:
        """Return camera power change noul and choice questions."""
        return {
            'include_power': {
                'type': 'noul',
                'question': f'Does the command ask to change the {self.friendly_name} power?',
            },
            'power': {
                'type': 'choice',
                'question': f'What should the {self.friendly_name} power be set to?',
                'choices': {
                    'on': 'On (resumed, live)',
                    'off': 'Off (paused, privacy mode)',
                },
            },
        }

    def resolve_values(self, raw_values: dict[str, Any], data: EntityData) -> dict[str, EntityValue]:
        """Resolve `toggle`/`pause`/`resume` tokens against live camera state."""
        resolved = dict(raw_values)
        raw_power = resolved.get('power')
        if raw_power == 'toggle':
            resolved['power'] = 'off' if isinstance(data, Mapping) and data.get('state') == 'on' else 'on'
        elif raw_power == 'pause':
            resolved['power'] = 'off'
        elif raw_power == 'resume':
            resolved['power'] = 'on'
        return super().resolve_values(resolved, data)

    def _describe_action(self, values: dict[str, EntityValue], data: EntityData) -> str:
        power = values.get('power')
        if power == 'off':
            return f'{self.friendly_name} paused.'
        if power == 'on':
            return f'{self.friendly_name} resumed.'
        return super()._describe_action(values, data)

    async def write(
        self,
        values: dict[str, EntityValue],
        data: EntityData | None = None,
        *,
        allow_fetch: bool = True,
    ) -> WriteResult:
        """Turn the camera switch on (resumed) or off (paused) and return a deterministic confirmation."""
        res = await super().write(values, data, allow_fetch=allow_fetch)
        if not res.ok:
            return res
        power = values.get('power')
        speech = f'{self.friendly_name} {"resumed" if power == "on" else "paused"}.'
        return WriteResult(True, speech)

    async def revert(
        self,
        pre_data: EntityData,
        written_values: dict[str, EntityValue],
        upcoming_values: dict[str, EntityValue] | None = None,
        *,
        upcoming_by_entity: Mapping[str, Mapping[str, EntityValue]] | None = None,
    ) -> bool:
        """Restore the prior on/off state unless overwritten by `upcoming_values`."""
        upcoming = upcoming_values or {}
        prev_power = pre_data.get('state') if isinstance(pre_data, Mapping) else None
        if 'power' in written_values and 'power' not in upcoming and prev_power in ('on', 'off'):
            return (await self.write({'power': prev_power}, pre_data)).ok
        return False
