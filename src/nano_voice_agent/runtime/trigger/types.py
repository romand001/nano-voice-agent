"""Shared types, constants, protocols, and model-dir resolution for the 3-stage voice pipeline."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from nano_voice_agent.config import (
    CATALOG_PATH,
    DATA_DIR,
    SEED,
    TEACHERS,
    TEST_FRACTION,
    VALIDATION_FRACTION,
)
from nano_voice_agent.entities.entity import JsonChoices
from nano_voice_agent.contract.contract import GATE_LABELS, GATE_TO_ID, NONE_ENTITY_TEXT, format_entity_text
from nano_voice_agent.runtime.types import SystemOneResponse

# Shared backbone, paths, and Stage 1 (5-class streaming trigger gate) constants
PIPELINE_BACKBONE = 'jhu-clsp/ettin-encoder-17m'
TRIGGER_MAX_TOKENS = 256
ENTITY_MAX_TOKENS = 256
ENTITY_DIM = 256
ACTION_MAX_TOKENS = 1536
ACTION_SPECIAL_TOKENS: tuple[str, ...] = ('<<Q>>', '<<OPT>>', '<<NOUL>>')
AUG_EXCLUDED_ENTITIES: frozenset[str] = frozenset()
HOUSE_SPACE_PATH = DATA_DIR / 'datasets' / 'house_space.json'
PIPELINE_DATA_DIR = DATA_DIR / 'datasets' / 'pipeline'
PIPELINE_SHARED_DIR = PIPELINE_DATA_DIR / 'shared'
TRIGGER_DATA_DIR = DATA_DIR / 'datasets' / 'trigger'
ENTITY_DATA_DIR = PIPELINE_DATA_DIR / 'entity'
ACTION_DATA_DIR = PIPELINE_DATA_DIR / 'action'
GOLDEN_REAL_DATA_DIR = PIPELINE_DATA_DIR / 'golden_real'
TRIGGER_CHECKPOINT_PATH = DATA_DIR / 'checkpoints' / 'trigger_gate.pt'
PIPELINE_EXPORT_DIR = DATA_DIR / 'exported' / 'agentic'
TRIGGER_EXPORT_DIR = PIPELINE_EXPORT_DIR / 'trigger'
DEFAULT_STREAM_THRESHOLD = 0.80
MAX_STREAM_THRESHOLD = 0.75
DEFAULT_TURN_END_THRESHOLD = 0.35
DEFAULT_ACCIDENTAL_STREAM_THRESHOLD = 0.92
MIN_ACCIDENTAL_WORDS = 3

# Stage 2 (entity bi-encoder + cross-encoder reranker) constants
NONE_ENTITY_ID = 'none'
ENTITY_RERANKER_TOP_K = 5
ENTITY_MAX_SELECTED = 4
DEFAULT_ENTITY_THRESHOLD = 0.50
DEFAULT_NONE_THRESHOLD = 0.50

# Stage 3 (action selector) status-query noul and threshold
STATUS_QUERY_QUESTION_NAME = 'is_status_query'
STATUS_QUERY_QUESTION_TEXT = (
    'Is the user only asking about the current status or state of this entity '
    'without asking to change anything?'
)
DEFAULT_STATUS_QUERY_THRESHOLD = 0.50


def infer_entity_kind(entity_id: str, domain: str) -> str:
    """Disambiguate single lights, area light groups, whole-home lights, domain summaries, and auto-lights."""
    eid = (entity_id or '').strip()
    dom = (domain or '').strip()
    if eid == NONE_ENTITY_ID or dom == NONE_ENTITY_ID:
        return NONE_ENTITY_ID
    if eid.startswith('domain.'):
        return f'domain_{dom}' if dom else 'domain_summary'
    if eid == 'all_lights':
        return 'all_lights'
    if eid.startswith('auto_lights.') or dom == 'automation':
        return 'auto_lights'
    if dom == 'light' and not eid.startswith('light.'):
        return 'area_lights'
    if dom == 'weather':
        if eid.endswith('_current'):
            return 'weather_current'
        if eid.endswith('_hourly'):
            return 'weather_hourly'
        if eid.endswith('_daily'):
            return 'weather_daily'
    if dom == 'camera' or eid.startswith('camera.') or (dom == 'switch' and eid.endswith('_camera')):
        return 'camera'
    return dom or 'entity'


def default_entity_aliases(
    entity_id: str,
    friendly_name: str,
    target_label: str,
    domain: str,
    area: str = '',
) -> tuple[str, ...]:
    """Derive deterministic, runtime-reproducible aliases from HA entity metadata alone."""
    kind = infer_entity_kind(entity_id, domain)
    fn = (friendly_name or '').strip()
    lbl_low = (target_label or fn).strip().lower()
    if kind == 'area_lights':
        name = (area or fn).strip()
        return (f'{name} lights',) if name else ()
    if kind == 'all_lights':
        return ('every light', 'house lights')
    if kind == 'auto_lights':
        if entity_id == 'auto_lights.all':
            return ('all auto lights', 'motion sensors')
        prefix = 'Automatic lights for the '
        if fn.startswith(prefix) and len(fn) > len(prefix):
            return (f'{fn[len(prefix):]} auto lights',)
        return ('auto lights',)
    if kind == 'vacuum':
        return ('robot vacuum',) if 'vacuum' not in lbl_low else ()
    if kind == 'timer':
        return ('timer',)
    if kind == 'weather_current':
        return ('weather now', 'current temperature')
    if kind == 'weather_hourly':
        return ('hourly weather', 'hourly forecast')
    if kind == 'weather_daily':
        return ('daily weather', 'weekly forecast')
    if kind == 'camera':
        return ('camera', 'security camera')
    if kind.startswith('domain_'):
        return (f'all {domain}s',) if domain else ()
    return ()


def default_entity_capabilities(entity_id: str, domain: str, sensors: str = '') -> str:
    """Derive deterministic, runtime-reproducible capability summary from entity kind/domain."""
    kind = infer_entity_kind(entity_id, domain)
    if kind.startswith('domain_'):
        return f'read-only summary of all {domain} entities'
    if kind == 'light':
        return 'power, brightness, color temp, color, adaptive'
    if kind == 'area_lights':
        return 'room lights group, power, brightness, color temp, color, adaptive'
    if kind == 'all_lights':
        return 'all house lights, power, brightness, color temp, color, adaptive'
    if kind == 'auto_lights':
        clean_sensors = ' '.join((sensors or '').strip().split()) or 'motion sensors'
        return f'pause/resume automatic {clean_sensors}'
    if kind == 'media_player':
        return 'power, volume, mute, playback, apps, source'
    if kind == 'humidifier':
        return 'power, mode, target humidity'
    if kind == 'vacuum':
        return 'clean rooms, stop, return to dock'
    if kind == 'scene':
        return 'activate scene'
    if kind == 'timer':
        return 'set, cancel, modify timer'
    if kind == 'camera':
        return 'power, pause/resume privacy mode'
    if kind == 'weather_current':
        return 'read-only current weather, temperature, humidity, wind'
    if kind == 'weather_hourly':
        return 'read-only hourly weather forecast'
    if kind == 'weather_daily':
        return 'read-only daily multi-day weather forecast'
    return ''


def format_entity_text(
    entity_id: str,
    label: str,
    domain: str,
    area: str = '',
    aliases: Sequence[str] = (),
    capabilities: str = '',
) -> str:
    """Format compact, disambiguated entity text matching `ettin.pipeline.config.format_entity_text`."""
    eid = (entity_id or '').strip()
    if eid == NONE_ENTITY_ID:
        return NONE_ENTITY_TEXT

    clean_label = (label or '').strip() or eid
    kind = infer_entity_kind(eid, domain)
    parts = [clean_label, kind]

    clean_area = (area or '').strip()
    if clean_area:
        parts.append(f'area: {clean_area}')

    # Append up to 3 compact, non-redundant aliases to aid colloquial recall without bloating tokens.
    if aliases:
        label_low = clean_label.lower()
        seen = {label_low}
        clean_aliases: list[str] = []
        for raw in aliases:
            al = ' '.join(str(raw).strip().split())
            al_low = al.lower()
            if al and al_low not in seen:
                seen.add(al_low)
                clean_aliases.append(al)
                if len(clean_aliases) >= 3:
                    break
        if clean_aliases:
            parts.append(f'aliases: {", ".join(clean_aliases)}')

    clean_caps = ' '.join((capabilities or '').strip().split())
    if clean_caps:
        parts.append(f'caps: {clean_caps}')

    return ' | '.join(part for part in parts if part)


def format_entity_for_runtime(entity: Any, area_names: dict[str, str] | None = None) -> str:
    """Format a runtime `Entity` object identically to `ettin`'s `EntitySpec.canonical_text`."""
    names = area_names or {}
    area_id = getattr(entity, 'area_id', None) or ''
    area_name = names.get(area_id, '') if area_id else ''
    friendly_name = getattr(entity, 'friendly_name', '') or ''
    target_label = getattr(entity, 'target_label', friendly_name) or friendly_name
    sensors = str(getattr(entity, 'sensors', '') or '')
    aliases = default_entity_aliases(entity.id, friendly_name, target_label, entity.domain, area=area_name)
    capabilities = default_entity_capabilities(entity.id, entity.domain, sensors=sensors)
    return format_entity_text(
        entity.id,
        target_label,
        entity.domain,
        area=area_name,
        aliases=aliases,
        capabilities=capabilities,
    )


def format_action_context(state: str, entity_description: str) -> str:
    """Combine streaming command state with live target entity description for Stage 3."""
    return f'{state.strip()}\n\nTarget entity state:\n{entity_description.strip()}'


@dataclass(frozen=True)
class TriggerPrediction:
    """Stage 1 output: trigger gate decision and calibrated class probabilities."""

    should_trigger: bool
    action: str
    confidence: float
    gate_probs: dict[str, float]
    turn_end_threshold: float = DEFAULT_TURN_END_THRESHOLD


@dataclass(frozen=True)
class EntitySelection:
    """Stage 2 output: zero, one, or more selected Home Assistant entities plus scores and top-k candidates."""

    entity_ids: tuple[str, ...] = ()
    confidence: float = 0.0
    scores: dict[str, float] = field(default_factory=dict)
    top_k: tuple[tuple[str, float], ...] = ()

    @property
    def entity_id(self) -> str | None:
        """Primary selected entity ID, or None if no entity matched."""
        return self.entity_ids[0] if self.entity_ids else None


@dataclass(frozen=True)
class ActionPrediction:
    """Stage 3 output: decoded property answers plus status-query classification."""

    response: SystemOneResponse
    is_status_query: bool = False
    status_query_confidence: float = 0.0


class TriggerGateProtocol(Protocol):
    """Runtime interface for Stage 1 trigger gate models."""

    name: str
    model: str

    def predict(self, state: str, *, turn_end: bool = False) -> TriggerPrediction: ...


class EntitySelectorProtocol(Protocol):
    """Runtime interface for Stage 2 bi-encoder + optional reranker entity selector models."""

    name: str
    model: str

    def index_entities(self, entities: Sequence[Any], area_names: dict[str, str] | None = None) -> None: ...

    def select(self, state: str, *, top_k: int = ENTITY_RERANKER_TOP_K) -> EntitySelection: ...


class ActionSelectorProtocol(Protocol):
    """Runtime interface for Stage 3 state-aware action selector models."""

    name: str
    model: str

    def predict(
        self,
        state: str,
        entity_description: str,
        questions: JsonChoices,
        *,
        entity_domain: str = '',
    ) -> ActionPrediction: ...


def resolve_stage_model_dir(
    stage: str,
    configured: str | None,
    root: Path,
    env_name: str,
    required_files: Sequence[str] | None = None,
    *,
    harness_mode: str | None = 'cascade',
) -> Path:
    """Resolve an explicit or default export directory for a pipeline stage and verify required files."""
    files = tuple(required_files) if required_files is not None else (
        'meta.json',
        f'{stage}.onnx',
        f'{stage}-tokenizer.json',
    )

    # Validate explicit override path first when configured.
    raw = configured.strip() if isinstance(configured, str) else ''
    if raw:
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = root / path
        missing = [name for name in files if not (path / name).is_file()]
        if missing:
            raise ValueError(f'{env_name} ({path}) is missing required file(s): {", ".join(missing)}')
        return path

    # Check active versioned release slot for the specified harness mode before checked-in defaults.
    if harness_mode:
        from nano_voice_agent.runtime.registry import resolve_active_model_dir

        active_dir = resolve_active_model_dir(harness_mode, stage, root, required_files=files)
        if active_dir is not None:
            return active_dir

    # Fall back to standard local export and HF cache directories.
    candidates = (
        root / 'data' / 'exported' / 'agentic' / stage,
        root / 'models_cache' / 'agentic' / stage,
    )
    for candidate in candidates:
        if all((candidate / name).is_file() for name in files):
            return candidate

    raise ValueError(
        f'Pipeline {stage} model files not found. Set {env_name} or copy '
        f'{", ".join(files)} (and {stage}.onnx.data if external weights are used) into {candidates[0]}.'
    )
