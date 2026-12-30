"""Home Assistant switch entity (used for Circadian Night Mode)."""

from __future__ import annotations

from nano_voice_agent.entities.entity import Entity, POWER


class SwitchEntity(Entity):
    """Stateful on/off Home Assistant switch entity."""

    domain = 'switch'
    properties = [POWER]
