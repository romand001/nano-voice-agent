"""Generic data-provenance guard ensuring external/proprietary LLM outputs never enter training splits."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

# Default denylist of external/proprietary cloud LLM prefixes that must never be distilled into training data.
DEFAULT_DISALLOWED_PROVIDERS: tuple[str, ...] = (
    "claude",
    "anthropic",
    "sonnet",
    "opus",
    "haiku",
    "openai",
    "gpt-",
    "chatgpt",
)

ALLOWED_LOCAL_PROVIDERS: frozenset[str] = frozenset({
    "",
    "none",
    "local",
    "nano",
    "ettin",
    "ettin-streaming",
    "ettin-agentic",
    "agentic",
    "synthetic",
    "oracle",
    "simulator",
})


def is_disallowed_provider(provider: str | None, *, extra_disallowed: Sequence[str] = ()) -> bool:
    """Return True if `provider` matches any disallowed external LLM substring."""
    low = str(provider or "").strip().lower()
    if not low:
        return False
    denylist = (*DEFAULT_DISALLOWED_PROVIDERS, *(s.lower() for s in extra_disallowed))
    return any(tok in low for tok in denylist)


def enforce_clean_provenance(
    records: Sequence[Mapping[str, Any]],
    *,
    source: str = "dataset",
    provider_keys: Sequence[str] = ("provider", "s1_provider", "source_provider", "teacher"),
) -> None:
    """Raise `ValueError` if any record in `records` carries a disallowed external LLM provenance tag."""
    for idx, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            continue
        for key in provider_keys:
            val = rec.get(key)
            if val and is_disallowed_provider(str(val)):
                raise ValueError(
                    f"Provenance violation in {source} row {idx}: disallowed {key}={val!r}"
                )
