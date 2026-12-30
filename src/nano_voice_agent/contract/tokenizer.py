"""Canonical ITN-safe streaming command tokenizer shared across runtime and training.

Pure Python stdlib only (no torch/numpy).
"""

from __future__ import annotations

from collections.abc import Sequence
import os
import re

# Keep ITN outputs atomic (clock times, meridiem markers, hyphenated words, signed/decimal/percent numbers).
_WORD_TOKEN = re.compile(
    r"(?<!\d)\d{1,2}:\d{2}(?!\d)"
    r"|(?<![A-Za-z])(?:a\.m\.|p\.m\.)(?![A-Za-z0-9])"
    r"|[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+"
    r"|-?\d+(?:\.\d+)?%?(?:(?![A-Za-z0-9'])|(?=(?:a\.m\.|p\.m\.)(?![A-Za-z0-9])))"
    r"|[A-Za-z0-9']+",
    re.IGNORECASE,
)
_NORM_STRIP = re.compile(r"[^a-z0-9']+")
_TRAILING_PUNCT = re.compile(r"[?!]+")

DEFAULT_WAKE_TOKENS: frozenset[str] = frozenset({"assistant", "computer"})
WAKE_TOKENS: frozenset[str] = DEFAULT_WAKE_TOKENS


def active_wake_tokens() -> frozenset[str]:
    """Return configured wake tokens from `WAKE_WORDS` env var, or `DEFAULT_WAKE_TOKENS`."""
    raw = (os.getenv("WAKE_WORDS") or "").strip()
    if not raw:
        return WAKE_TOKENS
    tokens = frozenset(w.strip().lower() for w in raw.split(",") if w.strip())
    return tokens or WAKE_TOKENS
_WAKE_WORD = re.compile(r"[a-z0-9']+")
_WAKE_PREFIX_PUNCT = " \t,.;:!?-\"'"

__all__ = [
    "_WORD_TOKEN",
    "_NORM_STRIP",
    "_TRAILING_PUNCT",
    "WAKE_TOKENS",
    "strip_wake_prefix",
    "tokenize_words",
    "extract_command_tokens",
    "extract_command_words",
    "format_clause",
]


def strip_wake_prefix(text: str) -> str:
    """Drop the first wake token and everything before it.

    Returns the text unchanged when no wake token is present.
    """
    if not text:
        return text or ""
    wake = active_wake_tokens()
    for match in _WAKE_WORD.finditer(text.lower()):
        if match.group(0) in wake:
            return text[match.end() :].lstrip(_WAKE_PREFIX_PUNCT)
    return text


def tokenize_words(text: str) -> list[str]:
    """Extract atomic ITN-safe surface word tokens without stripping wake prefixes."""
    return _WORD_TOKEN.findall(text or "")


def extract_command_tokens(transcript: str) -> tuple[list[str], list[str], list[str]]:
    """Extract aligned ``(surface_words, norm_words, trailing_punct)`` after the first wake word."""
    body = strip_wake_prefix(transcript or "")
    surface_words: list[str] = []
    norm_words: list[str] = []
    trailing_punct: list[str] = []

    wake = active_wake_tokens()
    # Scan ITN-safe surface tokens, filter empty/wake tokens, and preserve immediate ?/! punctuation.
    for match in _WORD_TOKEN.finditer(body):
        surface = match.group(0)
        norm = _NORM_STRIP.sub("", surface.lower())
        if not any(ch.isalnum() for ch in norm) or norm in wake:
            continue
        punct_match = _TRAILING_PUNCT.match(body, match.end())
        surface_words.append(surface)
        norm_words.append(norm)
        trailing_punct.append(punct_match.group(0) if punct_match else "")
    return surface_words, norm_words, trailing_punct


def extract_command_words(transcript: str) -> tuple[list[str], list[str]]:
    """Extract aligned ``(surface_words, norm_words)`` after the first wake word.

    ``surface_words`` preserves atomic ITN tokens (times, meridiem markers, decimals,
    signed numbers, percentages, hyphenated words) with original casing; ``norm_words``
    holds punctuation-stripped lowercase alphanumeric+apostrophe tokens for drift-tolerant
    anchor matching. Wake tokens are ignored so repeated wake words are never treated as
    command words.
    """
    surface_words, norm_words, _ = extract_command_tokens(transcript)
    return surface_words, norm_words


def format_clause(surface_words: Sequence[str], trailing_punct: Sequence[str]) -> str:
    """Join surface tokens while preserving trailing clause punctuation (e.g. ``?``) from the transcript."""
    return " ".join(f"{word}{punct}" for word, punct in zip(surface_words, trailing_punct))
