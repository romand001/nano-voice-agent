"""Canonical Streaming v4 contract constants, formatting, and pure-Python decision rules.

Shared single source of truth for ``voice-harness`` (standalone runtime) and ``ettin``
(training, evaluation, export). Pure Python stdlib only (no torch/numpy).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

SCHEMA_VERSION = 4

# 5-class streaming trigger gate (indices 0..3 preserved verbatim from v3).
GATE_LABELS: tuple[str, ...] = ("wait", "execute_now", "execute_prev", "conversation", "accidental")
V3_GATE_LABELS: tuple[str, ...] = ("wait", "execute_now", "execute_prev", "conversation")
GATE_TO_ID: dict[str, int] = {label: i for i, label in enumerate(GATE_LABELS)}

# 2-logit independent auxiliary binary head (`is_status_query`, `is_correction`).
AUX_LABELS: tuple[str, ...] = ("is_status_query", "is_correction")
AUX_TO_ID: dict[str, int] = {label: i for i, label in enumerate(AUX_LABELS)}

# Canonical ONNX output tensor ordering (v4 extends v3 indices 0..3 with indices 4..6).
V3_OUTPUT_NAMES: tuple[str, ...] = ("gate_logits", "entity_query", "entity_key", "prop_logits")
OUTPUT_NAMES: tuple[str, ...] = (
    "gate_logits",
    "entity_query",
    "entity_key",
    "prop_logits",
    "option_query",
    "option_key",
    "aux_logits",
)

# Canonical out-of-catalog / unactionable entity sentinel appended to v4 entity banks.
NONE_ENTITY_ID = "__none__"
NONE_ENTITY_TEXT = "No matching entity | none"

CONTINUATION_MARKER = "User continues the command as such:"

__all__ = [
    "SCHEMA_VERSION",
    "GATE_LABELS",
    "V3_GATE_LABELS",
    "GATE_TO_ID",
    "AUX_LABELS",
    "AUX_TO_ID",
    "V3_OUTPUT_NAMES",
    "OUTPUT_NAMES",
    "NONE_ENTITY_ID",
    "NONE_ENTITY_TEXT",
    "CONTINUATION_MARKER",
    "format_entity_text",
    "format_option_text",
    "active_clause_word_count",
    "decide_gate_action",
    "select_entities_from_probs",
]


def _flatten_floats(values: Any) -> list[float]:
    """Convert a 1D sequence or array-like (including NumPy arrays / tensors) into a flat list of floats."""
    if hasattr(values, "reshape") and hasattr(values, "tolist"):
        return [float(x) for x in values.reshape(-1).tolist()]
    return [float(x) for x in values]


def format_entity_text(entity_id: str, friendly_name: str, domain: str, area: str = "") -> str:
    """Canonical entity description text encoded once at startup into the entity embedding bank."""
    eid = (entity_id or "").strip()
    if eid == NONE_ENTITY_ID:
        return NONE_ENTITY_TEXT
    parts = [(friendly_name or "").strip() or eid, (domain or "").strip()]
    if area and area.strip():
        parts.append(f"area: {area.strip()}")
    return " | ".join(p for p in parts if p)


def format_option_text(domain: str, prop_name: str, option_id: str, label: str = "") -> str:
    """Canonical dynamic option text encoded into the option key embedding bank."""
    display = (label or "").strip() or (option_id or "").strip().replace("_", " ")
    return f"{(domain or '').strip()} | {(prop_name or '').strip()} | {display}"


def active_clause_word_count(state: str) -> int:
    """Count whitespace-separated words in the active unacted clause of ``state``."""
    text = state or ""
    if CONTINUATION_MARKER in text:
        text = text.rsplit(CONTINUATION_MARKER, 1)[-1]
    return len(text.split())


def decide_gate_action(
    gate_probs: Sequence[float] | Any,
    *,
    gate_labels: Sequence[str] = GATE_LABELS,
    stream_threshold: float = 0.80,
    turn_end: bool = False,
    turn_end_threshold: float = 0.35,
    accidental_stream_threshold: float = 0.92,
    accidental_min_words: int = 3,
    word_count: int | None = None,
    allow_execute_prev: bool = True,
) -> tuple[str, float]:
    """Select the streaming gate action and confidence from 4-class (v3) or 5-class (v4) probabilities."""
    probs = _flatten_floats(gate_probs)
    if len(probs) < 4:
        raise ValueError(f"Expected at least 4 gate probabilities, got {len(probs)}")
    labels = tuple(gate_labels) if len(gate_labels) >= len(probs) else GATE_LABELS[: len(probs)]
    has_accidental = len(probs) > 4 and len(labels) > 4

    p_wait, p_now, p_prev, p_conv = probs[0], probs[1], probs[2], probs[3]
    p_acc = probs[4] if has_accidental else 0.0

    # At turn end, drop accidental speech first, then collapse execute_prev into execute_now.
    if turn_end:
        exec_score = p_now + p_prev
        conv_score = p_conv
        non_wait_prob = 1.0 - p_wait
        if has_accidental and p_acc >= exec_score and p_acc >= conv_score and non_wait_prob >= turn_end_threshold:
            return labels[4], p_acc
        actionable_prob = exec_score + conv_score
        if actionable_prob < turn_end_threshold:
            return labels[0], p_wait
        if conv_score > exec_score:
            return labels[3], conv_score
        return labels[1], exec_score

    # Mid-stream, evaluate actionable classes against stream_threshold and guard accidental by word count.
    eligible: list[tuple[float, str]] = []
    actionable_indices = (1, 2, 3) if allow_execute_prev else (1, 3)
    for idx in actionable_indices:
        p = probs[idx]
        if p >= stream_threshold:
            eligible.append((p, labels[idx]))

    words_ok = word_count is None or int(word_count) >= int(accidental_min_words)
    if has_accidental and words_ok and p_acc >= accidental_stream_threshold:
        eligible.append((p_acc, labels[4]))

    if eligible:
        best_p, best_action = max(eligible, key=lambda item: item[0])
        return best_action, best_p
    return labels[0], p_wait


def select_entities_from_probs(
    candidate_probs: Iterable[tuple[str, float]],
    none_prob: float,
    *,
    entity_threshold: float = 0.50,
    none_threshold: float = 0.50,
    multi_entity_margin: float | None = None,
    max_selected: int = 5,
    none_entity_id: str = NONE_ENTITY_ID,
) -> list[tuple[str, float]]:
    """Apply multi-entity thresholding and ``__none__`` rejection to ``(entity_id, prob)`` scores."""
    ranked = sorted(
        ((str(eid), float(prob)) for eid, prob in candidate_probs if str(eid) != none_entity_id),
        key=lambda item: item[1],
        reverse=True,
    )
    if not ranked:
        return []

    # Reject the whole match when __none__ beats top-1 above none_threshold or top-1 fails entity_threshold.
    top1_id, top1_prob = ranked[0]
    none_p = float(none_prob)
    ent_thr = float(entity_threshold)
    if (none_p >= float(none_threshold) and none_p >= top1_prob) or top1_prob < ent_thr:
        return []

    # Retain top-1 plus up to max_selected secondary entities clearing threshold and optional margin.
    selected: list[tuple[str, float]] = [(top1_id, top1_prob)]
    limit = max(1, int(max_selected))
    for eid, prob in ranked[1:]:
        if len(selected) >= limit:
            break
        if prob < ent_thr:
            break
        if multi_entity_margin is not None and prob < (top1_prob - float(multi_entity_margin)):
            break
        selected.append((eid, prob))
    return selected
