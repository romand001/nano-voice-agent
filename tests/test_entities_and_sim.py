"""Tests for demo house catalog, declarative HA entities, conflict-aware write waves, and simulator physics."""

from __future__ import annotations

import asyncio
import random

import pytest

from nano_voice_agent.entities.camera import CameraEntity
from nano_voice_agent.entities.light import LightEntity
from nano_voice_agent.entities.switch import SwitchEntity
from nano_voice_agent.runtime.execution import group_write_waves
from nano_voice_agent.sim.catalog import load_house_catalog, sample_house_episode_state
from nano_voice_agent.sim.ha_sim import SimulatedHAError, SimulatedHATools


def test_demo_house_catalog_builds_all_domains() -> None:
    catalog = load_house_catalog()
    assert len(catalog.areas) == 8
    assert len(catalog.lights) >= 15
    assert len(catalog.group_lights) >= 3
    assert len(catalog.cameras) == 1
    assert catalog.cameras[0].entity_id == "switch.patio_camera"

    home = sample_house_episode_state(catalog, random.Random(123))
    sim = SimulatedHATools(home.initial_states, home.forecasts)
    entities = catalog.build_entities(sim, include_timer=True)

    assert "light.office_desk_lamp" in entities
    assert "office" in entities
    assert "all_lights" in entities
    assert "switch.patio_camera" in entities
    assert isinstance(entities["switch.patio_camera"], CameraEntity)
    assert isinstance(entities["switch.coffee_maker"], SwitchEntity)
    assert "harness.timer" in entities
    assert "weather.home_weather_current" in entities
    assert "auto_lights.all" in entities


def test_light_write_revert_and_conflict_waves() -> None:
    async def _run() -> None:
        catalog = load_house_catalog()
        home = sample_house_episode_state(catalog, random.Random(7))
        home.initial_states["light.office_desk_lamp"]["state"] = "off"
        home.initial_states["light.living_room_floor_lamp"]["state"] = "off"
        sim = SimulatedHATools(home.initial_states, home.forecasts)
        entities = catalog.build_entities(sim)

        desk: LightEntity = entities["light.office_desk_lamp"]  # type: ignore[assignment]
        floor: LightEntity = entities["light.living_room_floor_lamp"]  # type: ignore[assignment]
        office_area = entities["office"]

        disjoint_waves = group_write_waves([(desk, {"power": "on"}, {}), (floor, {"power": "on"}, {})])
        assert len(disjoint_waves) == 1
        overlap_waves = group_write_waves([(office_area, {"power": "on"}, {}), (desk, {"brightness": "dim"}, {})])
        assert len(overlap_waves) == 2

        pre = await desk.fetch()
        res = await desk.write({"power": "on", "brightness": "bright"}, pre, allow_fetch=False)
        assert res.ok
        assert sim.states["light.office_desk_lamp"]["state"] == "on"
        reverted = await desk.revert(pre, {"power": "on", "brightness": "bright"})
        assert reverted
        assert sim.states["light.office_desk_lamp"]["state"] == "off"

    asyncio.run(_run())


def test_simulator_fault_injection_and_camera_privacy() -> None:
    async def _run() -> None:
        catalog = load_house_catalog()
        home = sample_house_episode_state(catalog, random.Random(99))
        home.initial_states["switch.patio_camera"]["state"] = "on"
        sim = SimulatedHATools(
            home.initial_states,
            home.forecasts,
            faults={("humidifier.living_room_humidifier", "turn_on"): "water tank is empty"},
        )
        entities = catalog.build_entities(sim)

        cam: CameraEntity = entities["switch.patio_camera"]  # type: ignore[assignment]
        res = await cam.write({"power": "off"}, await cam.fetch(), allow_fetch=False)
        assert res.ok
        assert "paused" in res.speech.lower()
        assert sim.states["switch.patio_camera"]["state"] == "off"

        with pytest.raises(SimulatedHAError, match="water tank is empty"):
            await sim.call("humidifier", "turn_on", "humidifier.living_room_humidifier")

    asyncio.run(_run())
