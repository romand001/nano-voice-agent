"""Utterance end from streaming transcript words. No I/O."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from nano_voice_agent.contract.tokenizer import WAKE_TOKENS, strip_wake_prefix
from nano_voice_agent.speech.protocols.stt_lines import Verdict
from nano_voice_agent.settings.harness import HarnessSettings

# Scored audio with no wake token by this point is a false wake.
WAKE_VERIFY_SEC = 2.0
# The STT server prepends pre-roll. These clocks count from the first sample,
# so 0.5 s of extra slack stays in the budget alongside the wake onset.
REWIND_SLACK_SEC = 0.5
# Trailing words that strongly signal an unfinished command while the user thinks.
TRAILING_INCOMPLETE_WORDS = frozenset({
    "a", "an", "the", "my", "our", "your", "their", "this", "these", "those",
    "to", "for", "at", "of", "by", "from", "with", "into", "about", "around",
    "and", "or", "but", "then", "also",
    "set", "make", "change", "put", "switch",
    "um", "uh", "erm", "hmm",
})
HoldMode = Literal["default", "acted", "held", "incomplete"]
_WORD = re.compile(r"[a-z0-9']+")


def transcript_words(text: str) -> tuple[str, ...]:
    return tuple(_WORD.findall((text or "").lower()))


def command_words(words: tuple[str, ...]) -> tuple[str, ...]:
    """Words that count as the command.

    After the first wake token, only the words that follow it count. Wake
    tokens themselves never count. A transcript with no wake token keeps
    every other word.
    """
    for index, word in enumerate(words):
        if word in WAKE_TOKENS:
            return tuple(item for item in words[index + 1 :] if item not in WAKE_TOKENS)
    return tuple(word for word in words if word not in WAKE_TOKENS)


@dataclass(frozen=True)
class SegmentDecision:
    finished: bool = False
    dropped: bool = False
    rejected: bool = False
    nbytes: int = 0
    transcript: str = ""

    @property
    def verdict(self) -> Verdict:
        if self.rejected:
            return "reject"
        if self.dropped:
            return "drop"
        return "end"


class UtteranceSegmenter:
    """End one utterance when scored words stop arriving.

    A session ends once a wake token has been seen, a command word exists
    after that token, and that word sequence has stayed unchanged for
    ``word_hold_sec`` of audio the recognizer has already scored. No command
    word by ``no_words_sec`` plus ``REWIND_SLACK_SEC`` drops the turn. No wake
    token by ``WAKE_VERIFY_SEC`` plus ``REWIND_SLACK_SEC`` rejects it. Loudness
    is not consulted.
    """

    def __init__(self, settings: HarnessSettings, bytes_per_sec: int):
        if bytes_per_sec <= 0:
            raise ValueError("bytes_per_sec must be positive")
        self._bps = bytes_per_sec
        self.wake_seen = False
        self._transcript = ""
        self._words: tuple[str, ...] = ()
        self._hold_bytes = 0
        self._words_changed = False
        self._closed = False
        self._total = 0
        self._vad_speech: bool | None = None
        self._vad_silence_start: int | None = None
        self._hold_mode: HoldMode = "default"
        self._reply_hold: int | None = None
        self._word_hold = max(1, int(settings.word_hold_sec * self._bps))
        self._incomplete_hold = max(self._word_hold, int(settings.incomplete_hold_sec * self._bps))
        self._no_words = max(1, int((settings.no_words_sec + REWIND_SLACK_SEC) * self._bps))
        self._verify = max(1, int((WAKE_VERIFY_SEC + REWIND_SLACK_SEC) * self._bps))
        self._max_len = max(1, int(settings.max_utterance_sec * self._bps))

    def _ends_incomplete(self) -> bool:
        """Return True when the latest command word is a dangling connector, preposition, or filler."""
        cmd = command_words(self._words)
        return bool(cmd) and cmd[-1] in TRAILING_INCOMPLETE_WORDS

    def _effective_hold_mode(self) -> HoldMode:
        """Combine streaming gate hold hint with the dangling-word safety net."""
        if self._hold_mode == "acted":
            return "acted"
        if self._hold_mode == "incomplete" or self._ends_incomplete():
            return "incomplete"
        return self._hold_mode

    def _active_word_hold(self) -> int:
        """Return the active post-word hold budget in bytes for the current semantic state."""
        mode = self._effective_hold_mode()
        if mode == "incomplete":
            return max(self._word_hold, self._incomplete_hold)
        if mode == "acted" and self._reply_hold is not None:
            return min(self._word_hold, self._reply_hold)
        return self._word_hold

    def set_hold_mode(self, mode: HoldMode, *, reply_hold_sec: float | None = None) -> SegmentDecision:
        """Update the semantic hold hint from ``StreamingCommandSession`` and finish if already satisfied."""
        self._hold_mode = mode
        if mode == "acted" and reply_hold_sec is not None:
            self._reply_hold = max(1, int(reply_hold_sec * self._bps))
        else:
            self._reply_hold = None
        if self._closed:
            return SegmentDecision()
        if decision := self._check_limits():
            return decision
        # Also re-check VAD fast-end immediately if transitioning into acted while already silent.
        if (
            self._vad_speech is False
            and self._vad_silence_start is not None
            and (vad_decision := self._check_vad_fast_end(self._total))
        ):
            return vad_decision
        return SegmentDecision()

    def note_transcript(self, text: str) -> None:
        """Record a transcript that already covers the audio fed so far."""
        self._transcript = text or ""
        words = transcript_words(self._transcript)
        if any(word in WAKE_TOKENS for word in words):
            self.wake_seen = True
        if words != self._words:
            self._words = words
            self._hold_bytes = 0
            self._words_changed = True
        else:
            self._words_changed = False

    def _check_limits(self) -> SegmentDecision | None:
        if self._total >= self._max_len:
            return self._finish()
        if not self.wake_seen and self._total >= self._verify:
            return self._reject()
        if (
            self.wake_seen
            and command_words(self._words)
            and self._hold_bytes >= self._active_word_hold()
        ):
            return self._finish()
        if (
            self.wake_seen
            and not command_words(self._words)
            and self._total >= self._no_words
        ):
            return self._finish()
        return None

    def _check_vad_fast_end(self, nbytes: int) -> SegmentDecision | None:
        """End early on sustained VAD silence according to the active semantic hold mode."""
        if not (self.wake_seen and command_words(self._words) and self._vad_silence_start is not None):
            return None
        mode = self._effective_hold_mode()
        # Never cut off an unfinished thought early on VAD silence; let incomplete_hold govern it.
        if mode == "incomplete":
            return None
        active = self._active_word_hold()
        # All non-incomplete modes (default, held, acted) fast-end on 0.45 s of continuous VAD silence.
        vad_silence_bytes = min(active, max(1, int(0.45 * self._bps)))
        min_post_word_bytes = min(active, max(1, int(0.25 * self._bps)))
        if (
            (nbytes - self._vad_silence_start) >= vad_silence_bytes
            and self._hold_bytes >= min_post_word_bytes
        ):
            return self._finish()
        return None

    def advance(self, nbytes: int) -> SegmentDecision:
        """Move the scored-audio clock forward.

        The STT server keeps the samples. The harness only needs the byte count
        for the hold, wake, and length clocks.
        """
        if nbytes <= 0 or self._closed:
            return SegmentDecision()
        self._total += nbytes
        if not self._words_changed:
            self._hold_bytes += nbytes
        self._words_changed = False
        if decision := self._check_limits():
            return decision
        return SegmentDecision(nbytes=nbytes)

    def note_vad(self, nbytes: int, is_speech: bool) -> SegmentDecision:
        """Record a streaming Silero VAD update and fast-end once post-word silence settles."""
        if self._closed:
            return SegmentDecision()

        # Advance byte clocks up to the VAD offset without double-counting already-scored audio.
        delta = max(0, nbytes - self._total)
        if delta > 0:
            self._total = nbytes
            if not self._words_changed:
                self._hold_bytes += delta
            self._words_changed = False

        # Track the onset of continuous silence; any speech resets the silence clock.
        if is_speech:
            self._vad_speech = True
            self._vad_silence_start = None
        else:
            self._vad_speech = False
            if self._vad_silence_start is None:
                self._vad_silence_start = nbytes

        if decision := self._check_limits():
            return decision

        if not is_speech and (vad_decision := self._check_vad_fast_end(nbytes)):
            return vad_decision

        return SegmentDecision(nbytes=delta)

    def finish(self) -> SegmentDecision:
        """End on a stalled read or a disconnect.

        A turn that already has a wake token and a command word is kept.
        Anything else with no wake token is rejected.
        """
        if self._closed or self._total <= 0:
            return SegmentDecision()
        return self._finish()

    def _reject(self) -> SegmentDecision:
        captured = self._total
        self._total = 0
        self._closed = True
        self._hold_bytes = 0
        return SegmentDecision(
            finished=True,
            dropped=True,
            rejected=True,
            nbytes=captured,
            transcript=self._transcript,
        )

    def _finish(self) -> SegmentDecision:
        if not self.wake_seen:
            return self._reject()
        captured = self._total
        self._total = 0
        self._closed = True
        self._hold_bytes = 0
        return SegmentDecision(
            finished=True,
            dropped=not command_words(self._words),
            nbytes=captured,
            transcript=self._transcript,
        )
