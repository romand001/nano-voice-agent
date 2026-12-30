"""Wire audio format and vectorized PCM helpers. No I/O."""

from __future__ import annotations

import io
import math
import os
import wave
from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = int(os.getenv("SAMPLE_RATE", "16000"))
CHANNELS = 1
SAMPLE_WIDTH = 2  # s16le


@dataclass(frozen=True)
class AudioFormat:
    sample_rate: int = SAMPLE_RATE
    channels: int = CHANNELS
    sample_width: int = SAMPLE_WIDTH  # s16le

    @property
    def bytes_per_sec(self) -> int:
        return self.sample_rate * self.channels * self.sample_width


WIRE_FORMAT = AudioFormat()


def pcm_to_wav(pcm: bytes, fmt: AudioFormat | None = None) -> bytes:
    """Wrap raw mono PCM bytes in an in-memory RIFF/WAV container."""
    fmt = fmt or WIRE_FORMAT
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(fmt.channels)
        wav_file.setsampwidth(fmt.sample_width)
        wav_file.setframerate(fmt.sample_rate)
        wav_file.writeframes(pcm)
    return buf.getvalue()


def _to_int16_bytes(values: np.ndarray) -> bytes:
    return np.clip(np.rint(values), -32768, 32767).astype("<i2").tobytes()


class Pcm16Resampler:
    """Incremental mono s16le resampler. Keeps one source sample of overlap
    so chunk boundaries do not click when TTS streams 22–24 kHz into 16 kHz."""

    def __init__(self, src_rate: int, dst_rate: int):
        if src_rate <= 0 or dst_rate <= 0:
            raise ValueError("sample rates must be positive")
        self.src_rate = src_rate
        self.dst_rate = dst_rate
        self._buf = np.empty(0, dtype="<i2")
        self._src_index = 0.0

    def push(self, pcm: bytes) -> bytes:
        """Append one PCM chunk and emit all resampled output samples ready so far."""
        if not pcm:
            return b""
        usable = len(pcm) & ~1
        if not usable:
            return b""
        incoming = np.frombuffer(pcm[:usable], dtype="<i2")
        if self.src_rate == self.dst_rate:
            return incoming.tobytes()
        self._buf = np.concatenate((self._buf, incoming)) if self._buf.size else incoming.copy()
        return self._emit(final=False)

    def flush(self) -> bytes:
        """Emit any remaining buffered tail samples and reset internal state."""
        if not self._buf.size:
            return b""
        if self.src_rate == self.dst_rate:
            out = self._buf.tobytes()
            self._buf = np.empty(0, dtype="<i2")
            return out
        out = self._emit(final=True)
        self._buf = np.empty(0, dtype="<i2")
        self._src_index = 0.0
        return out

    def _emit(self, final: bool) -> bytes:
        n_src = self._buf.size
        if n_src == 0:
            return b""
        if n_src == 1:
            if not final:
                return b""
            out = self._buf.tobytes()
            self._buf = np.empty(0, dtype="<i2")
            self._src_index = 0.0
            return out

        step = self.src_rate / self.dst_rate
        limit = n_src - 1
        pcm_out = b""
        if self._src_index < limit:
            count = int(math.ceil((limit - self._src_index) / step))
            positions = self._src_index + np.arange(count, dtype=np.float64) * step
            positions = positions[positions < limit]
            if positions.size:
                out = np.interp(positions, np.arange(n_src, dtype=np.float64), self._buf.astype(np.float64))
                pcm_out = _to_int16_bytes(out)
                self._src_index = float(positions[-1] + step)

        # Drop fully consumed source samples while preserving the active interpolation bracket.
        drop = min(int(self._src_index), n_src)
        if drop:
            self._buf = self._buf[drop:]
            self._src_index = max(0.0, self._src_index - drop)
        return pcm_out
