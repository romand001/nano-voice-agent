"""Home Assistant scene entity activated as a stateless trigger."""

from __future__ import annotations

from nano_voice_agent.entities.entity import Access, Entity, EntityData, EntityValue, Property, Trigger


class SceneEntity(Entity):
    """One-shot Home Assistant scene entity."""

    domain = 'scene'
    properties = [
        # a scene's state is the time it was last activated
        Property('last_activated', 'last activated', Access.READ, path='state'),
        Property('activate', 'be activated', Access.WRITE, Trigger(), service='turn_on'),
    ]

    def _describe_action(self, values: dict[str, EntityValue], data: EntityData) -> str:
        suffix = 'activated' if self.friendly_name.lower().endswith('scene') else 'scene activated'
        return f'{self.friendly_name} {suffix}'

    def speak_questions(self) -> dict:
        """Scenes are one-shot triggers without meaningful spoken status readouts."""
        return {}
