"""Shared types, constants, compressed context formatters, and protocols for the 3-Stage Cascade."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from nano_voice_agent.contract.contract import NONE_ENTITY_TEXT
from nano_voice_agent.entities.entity import JsonChoices
from nano_voice_agent.runtime.agentic.types import (
    AGENTIC_MAX_TOKENS,
    SET_STATE_SPECIAL_TOKENS,
    format_agentic_context,
    format_trace_line,
    resolve_agentic_model_dir,
    set_state_prompt_suffix,
    speak_state_prompt_suffix,
)
from nano_voice_agent.runtime.registry import resolve_active_model_dir
from nano_voice_agent.runtime.trigger.action_packing import normalize_action_questions
from nano_voice_agent.runtime.types import SystemOneResponse

# Canonical Cascade architecture defaults (compressed context, 32M Stage 2 & Stage 3 backbones).
CASCADE_CONTEXT_MODE = 'compressed'
CASCADE_ENTITY_BACKBONE = 'jhu-clsp/ettin-encoder-32m'
CASCADE_ACTION_BACKBONE = 'jhu-clsp/ettin-encoder-32m'
CASCADE_ENTITY_DIM = 256
CASCADE_ENTITY_MAX_TOKENS = 256
CASCADE_RERANKER_MAX_TOKENS = 384
CASCADE_RERANKER_TOP_K = 6
CASCADE_MAX_SELECTED = 4
CASCADE_ACTION_MAX_TOKENS = AGENTIC_MAX_TOKENS

CASCADE_NONE_ENTITY_ID = 'none'
CASCADE_NONE_ENTITY_TEXT = NONE_ENTITY_TEXT
RERANKER_SPECIAL_TOKENS: tuple[str, ...] = ('<<CAND>>', '<<NONE>>')
ACTION_SPECIAL_TOKENS: tuple[str, ...] = SET_STATE_SPECIAL_TOKENS

DEFAULT_ENTITY_THRESHOLD = 0.50
DEFAULT_NONE_THRESHOLD = 0.50
DEFAULT_STATUS_QUERY_THRESHOLD = 0.50

# Compact status-query noul appended to Stage 3 writable schemas.
STATUS_QUERY_QUESTION_NAME = 'is_status_query'
STATUS_QUERY_QUESTION_TEXT = 'status query only?'


@dataclass(frozen=True)
class EntitySelection:
    """Stage 2 output: 0..N selected entities with calibrated probabilities and ranked top-K candidates."""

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
    """Stage 3 output: decoded choice/noul/span property answers plus status-query classification."""

    response: SystemOneResponse
    is_status_query: bool = False
    status_query_confidence: float = 0.0


class EntitySelectorProtocol(Protocol):
    """Runtime interface for Cascade Stage 2 bi-encoder + top-K cross-encoder reranker."""

    name: str
    model: str

    def index_entities(self, entities: Sequence[Any], area_names: dict[str, str] | None = None) -> None: ...

    def select(self, context: str, *, top_k: int = CASCADE_RERANKER_TOP_K) -> EntitySelection: ...


class ActionSelectorProtocol(Protocol):
    """Runtime interface for Cascade Stage 3 state-aware action selector (`ParamSelector` arch v3 + status query)."""

    name: str
    model: str

    def predict(
        self,
        context: str,
        questions: JsonChoices,
        *,
        entity_domain: str = '',
    ) -> ActionPrediction: ...

    def predict_batch(
        self,
        items: Sequence[tuple[str, Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]], str]],
    ) -> list[ActionPrediction]: ...


def format_cascade_entity_context(
    clause_text: str,
    history: Sequence[Any] = (),
) -> str:
    """Format compressed `H:/Q:` multi-clause context for Stage 2 entity selection."""
    return format_agentic_context(
        clause_text,
        (),
        history,
        prompt_suffix='',
        context_mode=CASCADE_CONTEXT_MODE,
    )


def format_cascade_action_context(
    clause_text: str,
    entity_name: str,
    compact_state: str,
    history: Sequence[Any] = (),
    *,
    peer_states: Sequence[str] = (),
) -> str:
    """Format compressed `H:/Q:/G:/Set <Entity>:` context with target + peer live states for Stage 3."""
    trace_lines: list[str] = []
    if compact_state:
        trace_lines.append(format_trace_line('get', compact_state, context_mode=CASCADE_CONTEXT_MODE))
    for peer in peer_states:
        if peer and peer != compact_state:
            trace_lines.append(format_trace_line('get', peer, context_mode=CASCADE_CONTEXT_MODE))
    return format_agentic_context(
        clause_text,
        tuple(trace_lines),
        history,
        prompt_suffix=set_state_prompt_suffix(entity_name, CASCADE_CONTEXT_MODE),
        context_mode=CASCADE_CONTEXT_MODE,
    )


def format_cascade_speak_context(
    clause_text: str,
    entity_name: str,
    history: Sequence[Any] = (),
) -> str:
    """Format compressed `H:/Q:/Speak <Entity>:` context matching shared `ReadoutSelectorModel` training."""
    return format_agentic_context(
        clause_text,
        (),
        history,
        prompt_suffix=speak_state_prompt_suffix(entity_name, CASCADE_CONTEXT_MODE),
        context_mode=CASCADE_CONTEXT_MODE,
    )


def ensure_status_query_question(
    questions: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    *,
    question_name: str = STATUS_QUERY_QUESTION_NAME,
    question_text: str = STATUS_QUERY_QUESTION_TEXT,
) -> list[dict[str, Any]]:
    """Return normalized questions with the compact `is_status_query` noul appended if missing."""
    normalized = normalize_action_questions(questions)
    if not any(q['name'] == question_name for q in normalized):
        normalized.append({
            'type': 'noul',
            'name': question_name,
            'instructions': question_text,
        })
    return normalized


def resolve_cascade_model_dir(
    stage: str,
    configured: str | None,
    root: Path,
    env_name: str,
    required_files: Sequence[str] | None = None,
) -> Path:
    """Resolve an explicit, registry-active, or default export directory for a Cascade model stage."""
    # TriggerGate and ReadoutSelector are shared directly with the Agentic lineup.
    if stage in ('trigger', 'readout', 'speak_state'):
        return resolve_agentic_model_dir(stage, configured, root, env_name, required_files=required_files)

    files = tuple(required_files) if required_files is not None else (
        'meta.json',
        f'{stage}.onnx',
        f'{stage}-tokenizer.json',
    )

    raw = configured.strip() if isinstance(configured, str) else ''
    if raw:
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = root / path
        missing = [name for name in files if not (path / name).is_file()]
        if missing:
            raise ValueError(f'{env_name} ({path}) is missing required file(s): {", ".join(missing)}')
        return path

    active_slot_dir = resolve_active_model_dir('cascade', stage, root, required_files=files)
    if active_slot_dir is not None:
        return active_slot_dir

    candidates = (
        root / 'data' / 'exported' / 'cascade' / stage,
        root / 'models_cache' / 'cascade' / stage,
    )
    for candidate in candidates:
        if all((candidate / name).is_file() for name in files):
            return candidate

    raise ValueError(
        f'Cascade {stage} model files not found. Set {env_name} or copy '
        f'{", ".join(files)} into {candidates[0]}.'
    )
