"""Live endpoint and TV reply volume settings for the harness, saved to voice-harness.env."""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass

from nano_voice_agent.config import ENV_PATH, write_env_file

# Keys required in every PUT /api/mic payload; optional keys fall back to current values when omitted.
_REQUIRED_KEYS = (
    "WORD_HOLD_SEC",
    "NO_WORDS_SEC",
    "MAX_UTTERANCE_SEC",
    "REPLY_VOLUME",
)

# With 160 ms streaming chunks and Silero VAD, word hold can safely go down to 0.4 s.
WORD_HOLD_MIN_SEC = 0.4
INCOMPLETE_HOLD_DEFAULT_SEC = 2.5
INCOMPLETE_HOLD_MIN_SEC = 0.8
INCOMPLETE_HOLD_MAX_SEC = 10.0
VAD_THRESHOLD_DEFAULT = 0.30
VAD_THRESHOLD_MIN = 0.10
VAD_THRESHOLD_MAX = 0.90
TRIGGER_STREAM_THRESHOLD_DEFAULT = 0.75
TRIGGER_STREAM_THRESHOLD_MIN = 0.30
TRIGGER_STREAM_THRESHOLD_MAX = 0.99
_VOICE_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


class MicSettingsError(ValueError):
    """Harness mic settings are missing or out of range."""


@dataclass(frozen=True)
class HarnessSettings:
    word_hold_sec: float
    no_words_sec: float
    max_utterance_sec: float
    # the TV's volume (0-100) while it speaks a reply; its own comes back after
    reply_volume: int = 15
    # patient pause budget when the user stops mid-thought on an incomplete command
    incomplete_hold_sec: float = INCOMPLETE_HOLD_DEFAULT_SEC
    # Silero VAD speech probability threshold sent to STT (applies from the next wake)
    vad_threshold: float = VAD_THRESHOLD_DEFAULT
    # mid-stream TriggerGateModel probability cutoff for acting before silence/turn-end
    trigger_stream_threshold: float = TRIGGER_STREAM_THRESHOLD_DEFAULT
    # opt-in one-line summary log in stt.service when idle speech closes without waking
    wake_debug_log: bool = False
    # selected TTS voice id (empty uses the TTS server's configured default voice)
    tts_voice: str = ""


def _env_float(key: str, default: float) -> float:
    raw = os.getenv(key)
    if raw in (None, ""):
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_ranged_float(key: str, default: float, lo: float, hi: float) -> float:
    value = _env_float(key, default)
    if not math.isfinite(value) or not lo <= value <= hi:
        return default
    return value


def _env_bool(key: str, default: bool) -> bool:
    raw = (os.getenv(key) or "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


def _env_voice(key: str, default: str = "") -> str:
    raw = (os.getenv(key) or "").strip()
    if not raw:
        return default
    return raw if _VOICE_NAME_RE.fullmatch(raw) else default


def _load_settings() -> HarnessSettings:
    return HarnessSettings(
        word_hold_sec=max(WORD_HOLD_MIN_SEC, _env_float("WORD_HOLD_SEC", 1.0)),
        incomplete_hold_sec=_env_ranged_float(
            "INCOMPLETE_HOLD_SEC",
            INCOMPLETE_HOLD_DEFAULT_SEC,
            INCOMPLETE_HOLD_MIN_SEC,
            INCOMPLETE_HOLD_MAX_SEC,
        ),
        no_words_sec=_env_float("NO_WORDS_SEC", 2.5),
        max_utterance_sec=_env_float("MAX_UTTERANCE_SEC", 15),
        vad_threshold=_env_ranged_float(
            "VAD_THRESHOLD", VAD_THRESHOLD_DEFAULT, VAD_THRESHOLD_MIN, VAD_THRESHOLD_MAX
        ),
        trigger_stream_threshold=_env_ranged_float(
            "TRIGGER_STREAM_THRESHOLD",
            TRIGGER_STREAM_THRESHOLD_DEFAULT,
            TRIGGER_STREAM_THRESHOLD_MIN,
            TRIGGER_STREAM_THRESHOLD_MAX,
        ),
        wake_debug_log=_env_bool("WAKE_DEBUG_LOG", False),
        reply_volume=_env_volume("REPLY_VOLUME", 15),
        tts_voice=_env_voice("TTS_VOICE", ""),
    )


def _env_volume(key: str, default: int) -> int:
    try:
        volume = int(os.getenv(key) or default)
    except ValueError:
        return default
    return volume if 0 <= volume <= 100 else default


_current: HarnessSettings = _load_settings()


def snapshot() -> HarnessSettings:
    """Return the current harness settings (safe to read from the asyncio loop)."""
    return _current


def harness_dict() -> dict[str, float | int | bool | str]:
    """Return the active harness endpoint settings formatted by env key."""
    s = _current
    return {
        "WORD_HOLD_SEC": s.word_hold_sec,
        "INCOMPLETE_HOLD_SEC": s.incomplete_hold_sec,
        "NO_WORDS_SEC": s.no_words_sec,
        "MAX_UTTERANCE_SEC": s.max_utterance_sec,
        "VAD_THRESHOLD": s.vad_threshold,
        "TRIGGER_STREAM_THRESHOLD": s.trigger_stream_threshold,
        "WAKE_DEBUG_LOG": s.wake_debug_log,
        "REPLY_VOLUME": s.reply_volume,
        "TTS_VOICE": s.tts_voice,
    }


def _require_float(key: str, value, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MicSettingsError(f"{key} must be a number")
    number = float(value)
    if not math.isfinite(number) or not lo <= number <= hi:
        raise MicSettingsError(f"{key} must be between {lo} and {hi}, got {number}")
    return number


def _require_bool(key: str, value) -> bool:
    if not isinstance(value, bool):
        raise MicSettingsError(f"{key} must be a boolean")
    return value


def validate_voice(value, key: str = "TTS_VOICE") -> str:
    """Validate and normalize an optional TTS voice id (empty string selects server default)."""
    if not isinstance(value, str):
        raise MicSettingsError(f"{key} must be a string")
    voice = value.strip()
    if voice and not _VOICE_NAME_RE.fullmatch(voice):
        raise MicSettingsError(f"{key} contains invalid characters: {voice!r}")
    return voice


def _parse_harness(values: dict) -> HarnessSettings:
    """Validate a dashboard tuning payload; extra legacy keys such as REPLY_OUTPUT are ignored."""
    if not isinstance(values, dict):
        raise MicSettingsError("harness must be an object")
    missing = [key for key in _REQUIRED_KEYS if key not in values]
    if missing:
        raise MicSettingsError(f"Missing harness keys: {', '.join(missing)}")
    cur = _current
    return HarnessSettings(
        word_hold_sec=_require_float("WORD_HOLD_SEC", values["WORD_HOLD_SEC"], WORD_HOLD_MIN_SEC, 5),
        incomplete_hold_sec=(
            _require_float(
                "INCOMPLETE_HOLD_SEC",
                values["INCOMPLETE_HOLD_SEC"],
                INCOMPLETE_HOLD_MIN_SEC,
                INCOMPLETE_HOLD_MAX_SEC,
            )
            if "INCOMPLETE_HOLD_SEC" in values
            else cur.incomplete_hold_sec
        ),
        no_words_sec=_require_float("NO_WORDS_SEC", values["NO_WORDS_SEC"], 0.5, 15),
        max_utterance_sec=_require_float(
            "MAX_UTTERANCE_SEC", values["MAX_UTTERANCE_SEC"], 1, 60
        ),
        vad_threshold=(
            _require_float("VAD_THRESHOLD", values["VAD_THRESHOLD"], VAD_THRESHOLD_MIN, VAD_THRESHOLD_MAX)
            if "VAD_THRESHOLD" in values
            else cur.vad_threshold
        ),
        trigger_stream_threshold=(
            _require_float(
                "TRIGGER_STREAM_THRESHOLD",
                values["TRIGGER_STREAM_THRESHOLD"],
                TRIGGER_STREAM_THRESHOLD_MIN,
                TRIGGER_STREAM_THRESHOLD_MAX,
            )
            if "TRIGGER_STREAM_THRESHOLD" in values
            else cur.trigger_stream_threshold
        ),
        wake_debug_log=(
            _require_bool("WAKE_DEBUG_LOG", values["WAKE_DEBUG_LOG"])
            if "WAKE_DEBUG_LOG" in values
            else cur.wake_debug_log
        ),
        reply_volume=_require_volume("REPLY_VOLUME", values["REPLY_VOLUME"]),
        tts_voice=(
            validate_voice(values["TTS_VOICE"], "TTS_VOICE")
            if "TTS_VOICE" in values
            else cur.tts_voice
        ),
    )


def _require_volume(key: str, value) -> int:
    number = _require_float(key, value, 0, 100)
    if number != int(number):
        raise MicSettingsError(f"{key} must be a whole number, got {number}")
    return int(number)


def update_harness(values: dict) -> dict:
    """Validate, persist to voice-harness.env, and replace in-memory settings."""
    global _current
    settings = _parse_harness(values)
    stored = {
        "WORD_HOLD_SEC": str(settings.word_hold_sec),
        "INCOMPLETE_HOLD_SEC": str(settings.incomplete_hold_sec),
        "NO_WORDS_SEC": str(settings.no_words_sec),
        "MAX_UTTERANCE_SEC": str(settings.max_utterance_sec),
        "VAD_THRESHOLD": str(settings.vad_threshold),
        "TRIGGER_STREAM_THRESHOLD": str(settings.trigger_stream_threshold),
        "WAKE_DEBUG_LOG": "1" if settings.wake_debug_log else "0",
        "REPLY_VOLUME": str(settings.reply_volume),
        "TTS_VOICE": settings.tts_voice,
    }
    write_env_file(stored, ENV_PATH)
    for key, text in stored.items():
        os.environ[key] = text
    _current = settings
    return harness_dict()
