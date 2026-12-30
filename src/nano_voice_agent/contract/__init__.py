"""Single Source of Truth contract & ITN-safe tokenizer shared across voice-harness and ettin."""

from __future__ import annotations

from nano_voice_agent.contract.contract import (
    AUX_LABELS,
    AUX_TO_ID,
    CONTINUATION_MARKER,
    GATE_LABELS,
    GATE_TO_ID,
    NONE_ENTITY_ID,
    NONE_ENTITY_TEXT,
    OUTPUT_NAMES,
    SCHEMA_VERSION,
    V3_GATE_LABELS,
    V3_OUTPUT_NAMES,
    active_clause_word_count,
    decide_gate_action,
    format_entity_text,
    format_option_text,
    select_entities_from_probs,
)
from nano_voice_agent.contract.splits import (
    DOMAINS,
    PATTERNS,
    VALID_SPLITS,
    categorize_episode,
    categorize_record,
    cluster_owner_split,
    fuzzy_canonical_command,
    skeleton_cluster_key,
)
from nano_voice_agent.contract.tokenizer import (
    WAKE_TOKENS,
    _NORM_STRIP,
    _TRAILING_PUNCT,
    _WORD_TOKEN,
    extract_command_tokens,
    extract_command_words,
    format_clause,
    strip_wake_prefix,
    tokenize_words,
)

__all__ = [
    # Contract constants & decision functions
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
    # Tokenizer constants & functions
    "_WORD_TOKEN",
    "_NORM_STRIP",
    "_TRAILING_PUNCT",
    "WAKE_TOKENS",
    "strip_wake_prefix",
    "tokenize_words",
    "extract_command_tokens",
    "extract_command_words",
    "format_clause",
    # Splits & categorizer
    "DOMAINS",
    "PATTERNS",
    "VALID_SPLITS",
    "fuzzy_canonical_command",
    "skeleton_cluster_key",
    "categorize_episode",
    "categorize_record",
    "cluster_owner_split",
]
