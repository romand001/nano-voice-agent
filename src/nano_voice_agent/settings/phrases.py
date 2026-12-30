"""Phrases: whole commands that activate a scene or stand in for a prompt, saved to phrases.json."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from nano_voice_agent.config import ROOT, atomic_write
from nano_voice_agent.speech.turn_detection import WAKE_TOKENS, transcript_words

PHRASES_PATH = ROOT / "phrases.json"


class PhraseError(ValueError):
    """A phrase row is missing, duplicated, or names an unknown scene."""


@dataclass(frozen=True)
class Phrase:
    phrase: str                 # as the user typed it
    scene: str | None = None    # scene entity id to activate, without the decision models
    prompt: str | None = None   # command text that replaces the phrase

    def as_dict(self) -> dict:
        out: dict[str, str] = {"phrase": self.phrase}
        if self.scene is not None:
            out["scene"] = self.scene
        if self.prompt is not None:
            out["prompt"] = self.prompt
        return out


def normalize(text: str) -> tuple[str, ...]:
    """Return lowercase command words with wake tokens stripped for exact phrase matching."""
    return tuple(word for word in transcript_words(text) if word not in WAKE_TOKENS)


def _parse(rows, scenes: set[str] | None) -> list[Phrase]:
    # scenes is None when loading the file, which is checked against the catalog only on save
    if not isinstance(rows, list):
        raise PhraseError("phrases must be a list")
    phrases: list[Phrase] = []
    seen: dict[tuple[str, ...], str] = {}
    for n, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise PhraseError(f"Phrase {n} must be an object")
        text = row.get("phrase")
        if not isinstance(text, str) or not text.strip():
            raise PhraseError(f"Phrase {n} is empty")
        text = text.strip()
        if any(word in WAKE_TOKENS for word in transcript_words(text)):
            raise PhraseError(f"'{text}' contains the wake word")
        words = normalize(text)
        if not words:
            raise PhraseError(f"'{text}' has no words")
        if words in seen:
            raise PhraseError(f"'{text}' is the same phrase as '{seen[words]}'")
        seen[words] = text

        scene, prompt = row.get("scene"), row.get("prompt")
        if isinstance(prompt, str):
            prompt = prompt.strip() or None
        if (scene is None) == (prompt is None):
            raise PhraseError(f"'{text}' needs either a scene or a prompt")
        if scene is not None:
            if not isinstance(scene, str) or (scenes is not None and scene not in scenes):
                raise PhraseError(f"'{text}' links to an unknown scene: {scene}")
        elif not isinstance(prompt, str):
            raise PhraseError(f"'{text}' has an invalid prompt")
        phrases.append(Phrase(text, scene=scene, prompt=prompt))
    return phrases


def load(path: Path | None = None) -> list[Phrase]:
    """Read the phrases file, creating it empty when missing. A bad one is logged and ignored."""
    path = path or PHRASES_PATH
    try:
        if not path.is_file():
            atomic_write(path, "[]\n")
            return []
        return _parse(json.loads(path.read_text(encoding="utf-8")), None)
    except (OSError, ValueError) as err:
        print(f"Ignoring {path.name}: {err}")
        return []


_current: list[Phrase] = load()
_cache_source: list[Phrase] | None = None
_normalized_index: dict[tuple[str, ...], Phrase] = {}
_snapshot_dicts_cache: list[dict] = []
_snapshot_hash_cache: str | None = None
_snapshot_hash_root: Path | None = None


def _ensure_cache() -> None:
    """Rebuild normalized lookup index and serialized dict cache whenever `_current` changes."""
    global _cache_source, _normalized_index, _snapshot_dicts_cache, _snapshot_hash_cache, _snapshot_hash_root
    if _cache_source is _current:
        return
    _cache_source = _current
    _normalized_index = {normalize(phrase.phrase): phrase for phrase in _current}
    _snapshot_dicts_cache = [phrase.as_dict() for phrase in _current]
    _snapshot_hash_cache = None
    _snapshot_hash_root = None


def snapshot() -> list[Phrase]:
    """Return the currently active list of spoken phrases."""
    return _current


def snapshot_hash() -> str | None:
    """Return the cached `data_log.snapshot('phrases', ...)` digest for the active phrases."""
    global _snapshot_hash_cache, _snapshot_hash_root
    from nano_voice_agent.observability import data_log

    _ensure_cache()
    if _snapshot_hash_cache is not None and _snapshot_hash_root == data_log.ROOT:
        return _snapshot_hash_cache
    digest = data_log.snapshot('phrases', _snapshot_dicts_cache)
    if digest is not None:
        _snapshot_hash_cache = digest
        _snapshot_hash_root = data_log.ROOT
    return digest


def match(command: str) -> Phrase | None:
    """The phrase that is the whole command, if any, resolved via the cached normalized index."""
    _ensure_cache()
    words = normalize(command)
    if not words:
        return None
    return _normalized_index.get(words)


def update(rows, scenes: set[str], path: Path | None = None) -> list[Phrase]:
    """Validate, write the phrases file, and use the new phrases from the next turn."""
    global _current
    path = path or PHRASES_PATH
    phrases = _parse(rows, scenes)
    serialized = [phrase.as_dict() for phrase in phrases]
    atomic_write(path, json.dumps(serialized, indent=2) + "\n")
    _current = phrases
    _ensure_cache()
    return phrases
