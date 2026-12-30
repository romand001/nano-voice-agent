"""Read-only domain summary entities exposing compact cross-device state in one fetch."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import TYPE_CHECKING

from nano_voice_agent.entities.entity import Access, Entity, EntityData, JsonChoices, Property

if TYPE_CHECKING:
    from nano_voice_agent.runtime.ha_adapter import HATools

_DOMAIN_LABELS: dict[str, tuple[str, str]] = {
    'humidifier': ('All humidifiers', 'All humidifiers: status, mode, and humidity'),
    'media_player': ('All media players', 'All media players: TVs and speakers status'),
    'vacuum': ('All vacuums', 'All vacuums: cleaning status and battery'),
    'automation': ('All automatic light links', 'All automatic light links: motion and door sensor status'),
}


class DomainSummaryEntity(Entity):
    """Read-only summary target covering every entity in one Home Assistant domain."""

    domain = 'domain'
    properties = [
        Property('summary', 'domain status summary', Access.READ),
    ]

    def __init__(
        self,
        target_domain: str,
        members: Sequence[Entity],
        ha_tools: HATools | None,
    ) -> None:
        friendly_name, label = _DOMAIN_LABELS.get(
            target_domain,
            (f'All {target_domain}s', f'All {target_domain} entities: status summary'),
        )
        super().__init__(f'domain.{target_domain}', friendly_name, None, ha_tools)
        self.domain = target_domain  # type: ignore[misc]
        self._target_label = label
        self.members: list[Entity] = list(members)

    def affected_entity_ids(self) -> frozenset[str]:
        """Return this summary ID plus all member affected IDs so writes invalidate cached summaries."""
        ids = {self.id}
        for member in self.members:
            ids.update(member.affected_entity_ids())
        return frozenset(ids)

    @property
    def target_label(self) -> str:
        return self._target_label

    async def fetch(self) -> EntityData:
        """Fetch live state for every member entity using one `all_states()` call when possible."""
        if not self.members:
            return {}
        # Composite entities (such as AutoLightsEntity) compute state across multiple HA automations.
        if self.domain == 'automation' or self._hatools is None:
            fetched = await asyncio.gather(*(member.fetch() for member in self.members))
            return {member.id: data for member, data in zip(self.members, fetched)}

        raw_states = await self._hatools.all_states()
        by_id = {row['entity_id']: row for row in raw_states if isinstance(row, dict) and 'entity_id' in row}
        return {member.id: by_id.get(member.id, {}) for member in self.members}

    def describe_compact(self, data: EntityData) -> str:
        """Format a single-line compact summary across all member entities."""
        if not self.members:
            return f'{self.friendly_name}: none'
        parts = [
            member.describe_compact(data.get(member.id, {}) if isinstance(data, dict) else {})
            for member in self.members
        ]
        return f'{self.friendly_name}: ' + ' | '.join(parts)

    def describe(self, data: EntityData) -> str:
        return self.describe_compact(data)

    def speak_questions(self) -> JsonChoices:
        return {
            'speak_summary': {
                'type': 'noul',
                'question': f'Should the assistant speak the status summary for {self.friendly_name}?',
            }
        }

    def speak(self, props: Sequence[str], data: EntityData) -> str:
        """Render a deterministic spoken summary across all member entities."""
        if not self.members:
            return f'There are no {self.friendly_name.lower()}.'
        sentences = [
            member.speak([], data.get(member.id, {}) if isinstance(data, dict) else {})
            for member in self.members
        ]
        return ' '.join(s for s in sentences if s)
