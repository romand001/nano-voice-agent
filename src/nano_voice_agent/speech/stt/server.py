'''
Streaming STT and VAD-gated ASR wake detection for the voice harness.

One process loads Nemotron streaming ASR (via sherpa-onnx) and Silero VAD, and
dials the speaker satellite over mutual TLS: each side shows a certificate from
the private CA made by ``smart-speaker/scripts/make_link_certs.py``, so nobody
else can hear the mic. Inside TLS, both sides speak a minimal 5-byte framed
capture-only protocol (``type:u8, length:be32, payload``) over one persistent
connection across turns: the satellite streams ``MIC_AUDIO`` frames continuously,
STT sends ``WAKE`` immediately on wake-word detection (lighting the satellite's
status ring locally), and sends ``TURN_END`` once the harness closes the turn
socket (turning the status ring off; spoken replies play on the TV speakers).

The harness lines are in ``protocols/stt_lines.py``. An ``a`` line can cross
the verdict on the wire; the harness skips it before ``p``.

Run it from the voice-harness checkout as ``python -m services.stt.stt_server``.
'''

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
from dataclasses import dataclass
import functools
import math
import os
import re
import socket
import ssl
import struct
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import sherpa_onnx

from nano_voice_agent.contract.tokenizer import WAKE_TOKENS
from nano_voice_agent.speech.protocols import stt_lines as lines
from nano_voice_agent.speech.protocols.stt_lines import Verdict
from nano_voice_agent.speech.stt.kws import KwsWakeSpotter
from nano_voice_agent.speech.stt.nemotron import (
    NemotronRecognizer as Recognizer,
    NemotronTranscript as Transcript,
)

HERE = Path(__file__).resolve().parent
_WAKE_WORD_RE = re.compile(r"[a-z0-9']+", re.IGNORECASE)


def has_wake_token(text: str) -> bool:
    """Return True when ``text`` contains any recognized wake word token."""
    if not text:
        return False
    return any(match.group(0).lower() in WAKE_TOKENS for match in _WAKE_WORD_RE.finditer(text))


def trim_before_wake(text: str) -> str:
    """Slice ``text`` starting at the first wake token so pre-wake chatter is excluded."""
    if not text:
        return ''
    for match in _WAKE_WORD_RE.finditer(text):
        if match.group(0).lower() in WAKE_TOKENS:
            return text[match.start() :]
    return text


@dataclass
class WakeHandoff:
    """Live ASR stream and residual buffered audio handed from ``AsrWakeWord`` to ``Turn``."""

    transcript: Any
    text: str
    pending_stt: bytes = b''
    pending_vad: bytes = b''
    vad_speech: bool | None = None
    wake_prefix: str = ''
    source: str = 'asr'


def _nodelay(writer: asyncio.StreamWriter) -> None:
    sock = writer.get_extra_info('socket')
    if sock is not None:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


SILERO_VAD_URL = 'https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx'


def default_vad_model_path() -> Path:
    configured = (os.environ.get('STT_VAD_MODEL_PATH') or '').strip()
    if configured:
        return Path(configured).expanduser()
    return Path.home() / '.cache' / 'nemotron-stt' / 'silero_vad.onnx'


def ensure_vad_model(model_path: Path | None = None, *, url: str = SILERO_VAD_URL) -> Path:
    """Return the cached Silero VAD ONNX file path, downloading atomically if absent."""
    target = model_path or default_vad_model_path()
    if target.is_file() and target.stat().st_size > 0:
        return target

    # Download into a sibling temp file and rename so interrupted starts never corrupt the cache.
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f'.{target.name}.', dir=target.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        print(f'Downloading silero_vad.onnx into {target}...', flush=True)
        urllib.request.urlretrieve(url, tmp_path)
        if not tmp_path.is_file() or tmp_path.stat().st_size <= 0:
            raise RuntimeError('Downloaded silero_vad.onnx is empty')
        tmp_path.replace(target)
        return target
    finally:
        tmp_path.unlink(missing_ok=True)


def _vad_enabled() -> bool:
    raw = (os.environ.get('STT_VAD_ENABLED') or '1').strip().lower()
    return raw not in ('0', 'false', 'no', 'off')


def _vad_threshold(default: float = 0.30) -> float:
    """Read Silero VAD speech threshold from STT_VAD_THRESHOLD or VAD_THRESHOLD."""
    raw = (os.environ.get('STT_VAD_THRESHOLD') or os.environ.get('VAD_THRESHOLD') or '').strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if math.isfinite(value) and 0.1 <= value <= 0.9 else default


def _wake_debug_log() -> bool:
    raw = (os.environ.get('WAKE_DEBUG_LOG') or '0').strip().lower()
    return raw in ('1', 'true', 'yes', 'on')


class SileroVad:
    """Streaming Silero VAD via sherpa-onnx. Blocking methods; call via asyncio.to_thread."""

    SAMPLE_RATE = Transcript.SAMPLE_RATE
    WINDOW_SAMPLES = 512

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        threshold: float | None = None,
        min_silence_duration: float = 0.25,
        min_speech_duration: float = 0.06,
        window_size: int = WINDOW_SAMPLES,
    ):
        self._model_path = ensure_vad_model(model_path)
        self.window_size = window_size
        self.window_bytes = window_size * 2
        self._min_silence_duration = min_silence_duration
        self._min_speech_duration = min_speech_duration
        self.threshold = _vad_threshold(0.30) if threshold is None else float(threshold)
        self._detector = self._build_detector(self.threshold)
        self._pending = bytearray()
        print(f'Loaded Silero VAD from {self._model_path} (window={window_size}, threshold={self.threshold})', flush=True)

    def _build_detector(self, threshold: float):
        """Construct a fresh sherpa-onnx VoiceActivityDetector for the configured threshold."""
        silero_cfg = sherpa_onnx.SileroVadModelConfig(
            model=str(self._model_path),
            threshold=threshold,
            min_silence_duration=self._min_silence_duration,
            min_speech_duration=self._min_speech_duration,
            window_size=self.window_size,
        )
        vad_cfg = sherpa_onnx.VadModelConfig(
            silero_vad=silero_cfg,
            sample_rate=self.SAMPLE_RATE,
            num_threads=1,
            provider='cpu',
        )
        return sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=30)

    def set_threshold(self, threshold: float) -> None:
        """Update the Silero VAD speech threshold live by rebuilding the lightweight detector."""
        if not math.isfinite(threshold) or not 0.1 <= threshold <= 0.9 or threshold == self.threshold:
            return
        self.threshold = float(threshold)
        self._detector = self._build_detector(self.threshold)
        self._pending.clear()
        print(f'Silero VAD threshold now {self.threshold}', flush=True)

    @classmethod
    def maybe_load(cls) -> SileroVad | None:
        """Load Silero VAD when STT_VAD_ENABLED is truthy, returning None cleanly on failure."""
        if not _vad_enabled():
            print('Silero VAD disabled via STT_VAD_ENABLED', flush=True)
            return None
        try:
            return cls()
        except Exception as exc:
            print(f'Silero VAD disabled ({exc})', flush=True)
            return None

    def reset(self) -> None:
        """Clear VAD state between voice turns."""
        self._pending.clear()
        self._detector.reset()

    def process(self, pcm: bytes) -> bool | None:
        """Feed s16le PCM in 512-sample frames and return the latest speech flag, or None if <1 frame."""
        self._pending.extend(pcm)
        processed = False
        while len(self._pending) >= self.window_bytes:
            frame = (
                np.frombuffer(memoryview(self._pending)[: self.window_bytes], dtype='<i2').astype(np.float32)
                / 32768.0
            )
            del self._pending[: self.window_bytes]
            self._detector.accept_waveform(frame)
            # Drain completed speech segments so internal buffers stay bounded.
            while not self._detector.empty():
                self._detector.pop()
            processed = True
        if not processed:
            return None
        return bool(self._detector.is_speech_detected())


_WORKER_EXECUTOR: concurrent.futures.ThreadPoolExecutor | None = None


def _worker_executor() -> concurrent.futures.ThreadPoolExecutor:
    """Return the single dedicated worker thread so ONNX Runtime CUDA allocates only one PerThreadContext."""
    global _WORKER_EXECUTOR
    if _WORKER_EXECUTOR is None:
        _WORKER_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix='stt-worker')
    return _WORKER_EXECUTOR


async def _to_worker(func, /, *args, **kwargs):
    """Run blocking ASR/VAD work on the single dedicated worker thread."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_worker_executor(), functools.partial(func, *args, **kwargs))


class FatalAsrError(RuntimeError):
    """Raised when idle ASR hits persistent runtime/CUDA errors instead of recovering."""


class AsrWakeWord:
    """VAD-gated streaming Nemotron ASR wake detector. Blocking methods; call via asyncio.to_thread."""

    BYTES_PER_SEC = Transcript.SAMPLE_RATE * 2
    # One 512-sample Silero VAD frame (32 ms) per worker-thread hop.
    BLOCK_BYTES = SileroVad.WINDOW_SAMPLES * 2
    # Pre-roll (640 ms = 20 x 32 ms VAD frames, > 1 x 560 ms chunk) so soft/far-field wake onsets are never clipped.
    VAD_PRE_ROLL_BYTES = int(0.64 * BYTES_PER_SEC)
    # Trailing silence kept open before closing an idle ASR stream so lookahead can finish decoding.
    SILENCE_CLOSE_SEC = 0.8
    # Roll over non-stop speech (e.g. TV/vocal music) at HARD_RESET_SEC with 1.5 s overlap to limit lyric context pollution.
    HARD_RESET_SEC = 6.0
    OVERLAP_BYTES = int(1.5 * BYTES_PER_SEC)
    # Seed a fresh Nemotron stream with recent pre-roll when KWS triggers so immediate post-wake words are preserved without old lyrics.
    KWS_HANDOFF_PREROLL_BYTES = int(0.65 * BYTES_PER_SEC)
    # Pre-roll retained in the saved turn WAV clip so the wake phrase is not clipped in logs.
    CLIP_PRE_ROLL_BYTES = int(1.2 * BYTES_PER_SEC)
    # Propagate FatalAsrError after this many consecutive decode failures so systemd restarts cleanly.
    MAX_CONSECUTIVE_ERRORS = 5

    def __init__(
        self,
        recognizer: Recognizer,
        vad: SileroVad | None = None,
        kws: KwsWakeSpotter | None = None,
    ):
        self._recognizer = recognizer
        self._vad = vad
        self._kws = kws
        chunk_bytes = getattr(recognizer, 'chunk_bytes', 0)
        self._dispatch_bytes = min(chunk_bytes, self.BLOCK_BYTES) if chunk_bytes > 0 else 1
        self._silence_close_bytes = max(
            int(self.SILENCE_CLOSE_SEC * self.BYTES_PER_SEC),
            int(1.5 * chunk_bytes) if chunk_bytes > 0 else 0,
        )
        self._hard_reset_bytes = int(self.HARD_RESET_SEC * self.BYTES_PER_SEC)
        self.model: dict[str, Any] = {
            'name': 'kws_vad_asr' if kws is not None else 'vad_asr',
            'stt_model': getattr(recognizer, 'MODEL_ID', None),
            'vad': 'silero' if vad is not None else 'none',
        }
        if kws is not None:
            self.model['kws'] = getattr(kws, 'MODEL_ID', 'sherpa_kws')
        self.score = 0.0
        self.debug_log = _wake_debug_log()
        self._transcript: Any = None
        self._handoff: WakeHandoff | None = None
        self._pre_roll = bytearray()
        self._pending_stt = bytearray()
        self._stream_bytes = 0
        self._silence_bytes = 0
        self._last_idle_text = ''
        self._last_vad_speech: bool | None = None
        self._consecutive_errors = 0
        kws_tag = f', kws={self.model["kws"]}' if kws is not None else ''
        print(
            f'Loaded VAD-gated ASR wake word ({self.model["stt_model"]}, vad={self.model["vad"]}{kws_tag})',
            flush=True,
        )

    def _open_stream(self, pre_roll: bytes = b'') -> None:
        """Open a quiet idle ASR stream and optionally seed it with pre-roll PCM."""
        self._transcript = self._recognizer.open(log_interim=False)
        self._pending_stt.clear()
        if pre_roll:
            self._pending_stt.extend(pre_roll)
        self._stream_bytes = len(self._pending_stt)
        self._silence_bytes = 0
        self._last_idle_text = ''

    def _close_stream(self, *, log_missed: bool = True) -> None:
        """Close any active idle ASR stream and return to zero-GPU standby."""
        transcript = self._transcript
        stream_bytes = self._stream_bytes
        idle_text = self._last_idle_text
        self._transcript = None
        self._pending_stt.clear()
        self._stream_bytes = 0
        self._silence_bytes = 0
        self._last_idle_text = ''
        if transcript is not None:
            if log_missed and self.debug_log and idle_text.strip():
                sec = stream_bytes / self.BYTES_PER_SEC
                print(f'Idle speech ({sec:.1f}s, no wake): {idle_text!r}', flush=True)
            with contextlib.suppress(Exception):
                transcript.close()

    def close(self) -> None:
        """Release any open idle or uncollected handoff ASR stream."""
        self._close_stream(log_missed=False)
        handoff = self._handoff
        self._handoff = None
        if handoff is not None and handoff.transcript is not None:
            with contextlib.suppress(Exception):
                handoff.transcript.close()

    def reset(self) -> None:
        """Clear idle ASR/VAD/KWS state between turns so prior audio cannot trigger again."""
        self.close()
        self._pre_roll.clear()
        self._last_vad_speech = None
        self._consecutive_errors = 0
        if self._vad is not None:
            self._vad.reset()
        if self._kws is not None:
            self._kws.reset()

    def append_unscored(self, pcm: bytes) -> None:
        """Attach trailing bytes left in SttServer's wake buffer to the pending handoff."""
        if not pcm or self._handoff is None:
            return
        self._handoff.pending_stt += pcm
        if self._vad is not None:
            self._handoff.pending_vad += pcm

    def take_handoff(self) -> WakeHandoff | None:
        """Transfer ownership of the live ASR wake handoff to ``SttServer``."""
        handoff = self._handoff
        self._handoff = None
        return handoff

    def _push_stt(self) -> str:
        """Push buffered PCM into the active idle ASR stream and return its latest transcript."""
        if self._transcript is None or not self._pending_stt:
            return ''
        chunk = bytes(self._pending_stt)
        self._pending_stt.clear()
        text, _decoded = self._transcript.push_if_ready(chunk)
        if text:
            self._last_idle_text = text
        return text

    def heard(self, pcm: bytes) -> bool:
        """Gate Nemotron ASR with Silero VAD and return True once a wake token is decoded."""
        if not pcm:
            return False
        try:
            woke = self._score_idle(pcm)
        except Exception as exc:
            # Isolate transient stream errors, but fail fast on persistent CUDA/runtime failures so systemd restarts.
            self._consecutive_errors += 1
            print(f'Idle ASR wake error ({exc!r}); resetting stream', flush=True)
            self._close_stream(log_missed=False)
            if self._vad is not None:
                with contextlib.suppress(Exception):
                    self._vad.reset()
            if self._consecutive_errors >= self.MAX_CONSECUTIVE_ERRORS:
                raise FatalAsrError(
                    f'Idle ASR failed {self._consecutive_errors} consecutive times: {exc}'
                ) from exc
            return False
        self._consecutive_errors = 0
        return woke

    def _score_idle(self, pcm: bytes) -> bool:
        """Step through ``pcm`` in VAD-sized slices, run always-on KWS + VAD-gated ASR, and detect wake."""
        step = self._vad.window_bytes if self._vad is not None else self.BLOCK_BYTES
        woke = False
        woke_source = 'asr'
        woke_text = ''
        trailing = b''

        for offset in range(0, len(pcm), step):
            frame = pcm[offset : offset + step]
            if self._vad is not None:
                speech = self._vad.process(frame)
                if speech is not None:
                    self._last_vad_speech = speech
            else:
                speech = True

            # Always-on CPU keyword spotter runs continuously without Silero VAD gating for loud-music barge-in.
            kws_hit = self._kws.process(frame) if self._kws is not None else None
            if kws_hit:
                self._pre_roll.extend(frame)
                del self._pre_roll[: -self.OVERLAP_BYTES]
                woke = True
                woke_source = 'kws'
                woke_text = kws_hit
                trailing = pcm[offset + step :]
                break

            # Idle standby: stay at 0% ASR compute until VAD detects active speech.
            if self._transcript is None:
                if speech is True:
                    pre_roll = bytes(self._pre_roll[-self.VAD_PRE_ROLL_BYTES :]) if self._vad is not None else b''
                    self._open_stream(pre_roll)
                    self._pending_stt.extend(frame)
                    self._stream_bytes += len(frame)
                self._pre_roll.extend(frame)
                del self._pre_roll[: -self.OVERLAP_BYTES]
                if self._transcript is None:
                    continue
            else:
                self._pre_roll.extend(frame)
                del self._pre_roll[: -self.OVERLAP_BYTES]
                self._pending_stt.extend(frame)
                self._stream_bytes += len(frame)
                if speech is True:
                    self._silence_bytes = 0
                elif speech is False:
                    self._silence_bytes += len(frame)

            # Decode ready chunks and exit immediately on wake so FRAME_WAKE leaves with zero extra work.
            if len(self._pending_stt) >= self._dispatch_bytes:
                text = self._push_stt()
                if has_wake_token(text):
                    woke = True
                    woke_text = text
                    trailing = pcm[offset + step :]
                    break

            # Close idle streams after sustained silence or roll over non-stop speech with overlap.
            if self._vad is not None and self._silence_bytes >= self._silence_close_bytes:
                text = self._push_stt()
                if has_wake_token(text):
                    woke = True
                    woke_text = text
                    trailing = pcm[offset + step :]
                    break
                self._close_stream()
            elif self._stream_bytes >= self._hard_reset_bytes:
                text = self._push_stt()
                if has_wake_token(text):
                    woke = True
                    woke_text = text
                    trailing = pcm[offset + step :]
                    break
                overlap = bytes(self._pre_roll[-self.OVERLAP_BYTES :])
                self._close_stream()
                self._open_stream(overlap)

        # Flush any remaining active bytes so small reads still decode promptly.
        if not woke and self._transcript is not None and self._pending_stt:
            text = self._push_stt()
            if has_wake_token(text):
                woke = True
                woke_text = text

        if not woke:
            return False

        # KWS wake: open a clean Nemotron stream seeded with short pre-roll (no old song lyrics!) unless ASR already heard wake.
        if woke_source == 'kws':
            if self._transcript is not None and has_wake_token(self._last_idle_text):
                transcript = self._transcript
                if hasattr(transcript, 'log_interim'):
                    transcript.log_interim = True
                trimmed = trim_before_wake(self._last_idle_text)
                wake_prefix = ''
                pending_stt = trailing
            else:
                self._close_stream(log_missed=False)
                transcript = self._recognizer.open(log_interim=True)
                from nano_voice_agent.config import wake_words_from_env

                primary_wake = wake_words_from_env()[0].capitalize()
                trimmed = primary_wake
                wake_prefix = primary_wake
                seed = bytes(self._pre_roll[-self.KWS_HANDOFF_PREROLL_BYTES :])
                pending_stt = seed + trailing
            self.score = 1.0
            self._handoff = WakeHandoff(
                transcript=transcript,
                text=trimmed,
                pending_stt=pending_stt,
                pending_vad=trailing if self._vad is not None else b'',
                vad_speech=self._last_vad_speech,
                wake_prefix=wake_prefix,
                source='kws',
            )
            self._transcript = None
            self._pending_stt.clear()
            self._stream_bytes = 0
            self._silence_bytes = 0
            self._last_idle_text = ''
            print(f'Wake word (kws: {woke_text!r})', flush=True)
            return True

        # ASR wake: hand the hot ASR stream and any trailing unscored frames directly to Turn.
        if hasattr(self._transcript, 'log_interim'):
            self._transcript.log_interim = True
        trimmed = trim_before_wake(woke_text)
        self.score = 1.0
        self._handoff = WakeHandoff(
            transcript=self._transcript,
            text=trimmed,
            pending_stt=trailing,
            pending_vad=trailing if self._vad is not None else b'',
            vad_speech=self._last_vad_speech,
            source='asr',
        )
        self._transcript = None
        self._pending_stt.clear()
        self._stream_bytes = 0
        self._silence_bytes = 0
        self._last_idle_text = ''
        print(f'Wake word (asr: {trimmed!r})', flush=True)
        return True


def speaker_tls(cert_dir: Path) -> ssl.SSLContext:
    '''
    Mutual TLS to the speaker: believe only our CA, and show the STT server's own certificate.
    '''

    tls = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=cert_dir / 'ca.pem')
    # the private CA is the pin; the speaker is dialed by IP or mDNS name, neither of which is in its certificate
    tls.check_hostname = False
    tls.load_cert_chain(cert_dir / 'stt.pem', cert_dir / 'stt.key')
    return tls


# Persistent capture-only framed protocol over the speaker mTLS link: 1-byte type + 4-byte big-endian length.
FRAME_HEADER = struct.Struct('>BI')
FRAME_MIC_AUDIO = 1
FRAME_TURN_END = 3
FRAME_WAKE = 5
MAX_FRAME_BYTES = 1024 * 1024


class SpeakerLink:
    '''
    Persistent framed mutual-TLS connection the STT server dialed on the speaker satellite.

    A dedicated background reader task consumes mic frames continuously so frame
    boundaries are never split by task cancellation.
    '''

    # Drain up to ~1 s of buffered mic PCM per read after a slow decode.
    READ_BYTES = 32768
    # Cap buffered mic PCM at 4.0 s so a brief GPU/worker stall never grows memory or lags behind live audio.
    MAX_MIC_BUF_BYTES = 128000
    # Covers the speaker's software ECDSA handshake.
    CONNECT_SEC = 5.0
    # Probe the idle socket so a dead speaker surfaces as a read error (~11 s).
    KEEPALIVE = {'TCP_KEEPIDLE': 5, 'TCP_KEEPINTVL': 2, 'TCP_KEEPCNT': 3}

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self._reader = reader
        self._writer = writer
        self._mic_buf = bytearray()
        self._mic_ready = asyncio.Event()
        self._closed = False
        self._mic_overflowed = False
        self._rx_task = asyncio.create_task(self._rx_loop())

    @property
    def closed(self) -> bool:
        return self._closed

    @classmethod
    async def dial(cls, host: str, port: int, tls: ssl.SSLContext) -> SpeakerLink:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port, ssl=tls), cls.CONNECT_SEC)
        _nodelay(writer)

        # Probe the idle socket so a dead speaker surfaces as a read error.
        sock = writer.get_extra_info('socket')
        if sock is not None:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            for name, value in cls.KEEPALIVE.items():
                if hasattr(socket, name):
                    sock.setsockopt(socket.IPPROTO_TCP, getattr(socket, name), value)

        print(f'Speaker connected at {host}:{port}', flush=True)
        return cls(reader, writer)

    async def _rx_loop(self) -> None:
        """Read framed mic audio for the lifetime of the socket without mid-frame cancellation."""
        try:
            while True:
                header = await self._reader.readexactly(FRAME_HEADER.size)
                frame_type, length = FRAME_HEADER.unpack(header)
                if length > MAX_FRAME_BYTES:
                    print(f'Speaker sent oversized frame ({length} bytes); closing', flush=True)
                    return
                payload = await self._reader.readexactly(length) if length else b''
                if frame_type == FRAME_MIC_AUDIO:
                    if payload:
                        self._mic_buf.extend(payload)
                        if len(self._mic_buf) > self.MAX_MIC_BUF_BYTES:
                            excess = len(self._mic_buf) - self.MAX_MIC_BUF_BYTES
                            del self._mic_buf[:excess]
                            if not self._mic_overflowed:
                                self._mic_overflowed = True
                                print(
                                    f'Mic buffer overflow (>{self.MAX_MIC_BUF_BYTES} B); dropping oldest audio to stay live',
                                    flush=True,
                                )
                        self._mic_ready.set()
                else:
                    print(f'Speaker sent unknown frame type {frame_type}; closing', flush=True)
                    return
        except (asyncio.IncompleteReadError, OSError):
            pass
        finally:
            self._closed = True
            self._mic_ready.set()

    async def read(self) -> bytes:
        # Cancel-safe: waits only on the event, never mid-frame on the StreamReader.
        while not self._mic_buf:
            if self._closed:
                return b''
            self._mic_ready.clear()
            await self._mic_ready.wait()
        chunk = bytes(self._mic_buf[: self.READ_BYTES])
        del self._mic_buf[: len(chunk)]
        if len(self._mic_buf) <= self.MAX_MIC_BUF_BYTES // 2:
            self._mic_overflowed = False
        if not self._mic_buf and not self._closed:
            self._mic_ready.clear()
        return chunk

    async def send_wake(self) -> None:
        """Notify the speaker immediately on wake-word detection so it lights the status ring locally."""
        self._writer.write(FRAME_HEADER.pack(FRAME_WAKE, 0))
        await self._writer.drain()

    async def end_turn(self) -> None:
        """Signal the end of a turn without closing the TLS connection."""
        self._writer.write(FRAME_HEADER.pack(FRAME_TURN_END, 0))
        await self._writer.drain()

    async def aclose(self) -> None:
        self._rx_task.cancel()
        await asyncio.gather(self._rx_task, return_exceptions=True)
        self._writer.close()
        try:
            await self._writer.wait_closed()
        except Exception as exc:
            print(f'Speaker close failed: {exc!r}', flush=True)


class HarnessLink:
    '''
    STT server's side of the harness line protocol. The only code here that knows the wire.
    '''

    CONNECT_SEC = 5.0

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self._reader = reader
        self._writer = writer

    @classmethod
    async def dial(cls, host: str, port: int) -> HarnessLink:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), cls.CONNECT_SEC)
        _nodelay(writer)
        return cls(reader, writer)

    async def wake(self, score: float, meta: dict[str, Any] | None = None) -> None:
        await self._write_line(lines.wake(score, meta))

    async def read_settings(self) -> lines.SttSettings:
        '''
        The harness answers the wake score with the dashboard's wake threshold and STT settings.
        '''

        return lines.parse_settings_info(await asyncio.wait_for(self._read_line(), self.CONNECT_SEC))

    async def report(self, nbytes: int, text: str) -> None:
        await self._write_line(lines.report(nbytes, text))

    async def vad(self, nbytes: int, is_speech: bool) -> None:
        await self._write_line(lines.vad(nbytes, is_speech))

    async def idle(self) -> None:
        await self._write_line(lines.IDLE)

    async def verdict(self) -> Verdict:
        '''
        Block until the harness ends the utterance. Audio lines are not answered.
        '''

        return lines.parse_verdict(await self._read_line())

    async def send_clip(self, pcm: bytes, *, final_transcript: str | None = None) -> None:
        # the harness records this clip, runs the turn, and closes the socket
        meta = {'final_transcript': final_transcript} if final_transcript is not None else None
        self._writer.write(f'{lines.clip_header(len(pcm), meta)}\n'.encode() + pcm)
        await self._writer.drain()

    async def wait_closed(self) -> None:
        """Wait until the harness closes the turn socket (EOF)."""
        try:
            while await self._reader.read(1024):
                pass
        except OSError:
            pass

    async def aclose(self) -> None:
        self._writer.close()
        with contextlib.suppress(Exception):
            await self._writer.wait_closed()

    async def _read_line(self) -> str:
        raw = await self._reader.readline()
        if not raw:
            raise ConnectionError('harness closed')
        return raw.decode('utf-8', errors='replace').strip()

    async def _write_line(self, line: str) -> None:
        self._writer.write(f'{line}\n'.encode())
        await self._writer.drain()


class Turn:
    '''
    One wake word: score speaker PCM until the harness rules, send the clip, and end the turn.
    '''

    # The speaker streams without gaps, so a read this slow means the network stalled.
    READ_IDLE_SEC = 1.0
    # Minimum byte stride between unchanged `a` reports (80 ms @ 16 kHz s16le).
    REPORT_STRIDE_BYTES = 2560
    # Emit periodic `v <nbytes> 0` heartbeats every ~160 ms while silent.
    VAD_SILENCE_REPORT_BYTES = 5120

    def __init__(
        self,
        speaker: SpeakerLink,
        harness: HarnessLink,
        transcript: Transcript,
        vad: SileroVad | None = None,
        handoff: WakeHandoff | None = None,
    ):
        self._speaker = speaker
        self._harness = harness
        self._transcript = transcript
        self._vad = vad
        self._handoff = handoff
        self._trim_before_wake = handoff is not None
        self._wake_prefix = handoff.wake_prefix if handoff is not None else ''
        self._clock_offset = 0
        self._audio = bytearray()
        self._pending_stt = bytearray()
        self._pending_vad = bytearray()
        self._last_text = ''
        self._last_reported_text = ''
        self._last_reported_bytes = 0
        self._last_vad_speech: bool | None = None
        self._last_vad_report_bytes = 0
        chunk_bytes = getattr(transcript, 'chunk_bytes', 0)
        if chunk_bytes > 0:
            max_batch = 2560 if vad is not None else 5120
            self._dispatch_bytes = min(chunk_bytes, max_batch)
        else:
            self._dispatch_bytes = 0

    def _normalize_text(self, text: str) -> str:
        """Drop pre-wake chatter and preserve the KWS wake prefix when Nemotron only hears the command."""
        if self._wake_prefix:
            if has_wake_token(text):
                return trim_before_wake(text)
            cleaned = (text or '').strip()
            return f'{self._wake_prefix} {cleaned}' if cleaned else self._wake_prefix
        return trim_before_wake(text) if self._trim_before_wake else text

    def _clock_bytes(self, pending_len: int) -> int:
        """Reported harness clock bytes, excluding pre-wake clip pre-roll on live ASR handoff."""
        return max(0, len(self._audio) - pending_len - self._clock_offset)

    async def run(self, first: bytes) -> bool:
        """Run one voice turn over the open speaker link. Returns False if the speaker disconnected."""
        # Score until the harness ends the utterance.
        verdict = await self._score_until_verdict(first)

        try:
            # Skip redundant tail-pad flush when >=2 chunks of trailing silence already decoded cleanly.
            if verdict == 'end':
                chunk_bytes = getattr(self._transcript, 'chunk_bytes', 0)
                bytes_since_change = getattr(self._transcript, 'bytes_since_change', 0)
                already_settled = (
                    bool(self._last_text) and chunk_bytes > 0 and bytes_since_change >= 2 * chunk_bytes
                )
                if already_settled:
                    text = self._last_text
                else:
                    pending = bytes(self._pending_stt)
                    self._pending_stt.clear()

                    def _finish_transcript() -> str:
                        if pending:
                            self._transcript.push(pending)
                        return self._transcript.finish()

                    text = self._normalize_text(await _to_worker(_finish_transcript))
            else:
                text = self._last_text

            seconds = len(self._audio) / (Transcript.SAMPLE_RATE * 2)
            print(f'STT {verdict} ({seconds:.2f}s): {text!r}', flush=True)
            await self._harness.send_clip(bytes(self._audio), final_transcript=text)

            # Keep the satellite LED ring on until the harness finishes a silent turn or starts TV playback.
            await self._harness.wait_closed()

            # Signal end of turn on the persistent link so the satellite turns off Listening Glow.
            await self._speaker.end_turn()
            return not self._speaker.closed
        except OSError:
            return False

    async def _score_until_verdict(self, first: bytes) -> Verdict:
        verdict = asyncio.create_task(self._harness.verdict())
        quiet = False
        try:
            # If handed a live stream from AsrWakeWord, seed clip/pending bytes and emit initial state immediately.
            if self._handoff is not None:
                self._audio.extend(first)
                self._pending_stt.extend(self._handoff.pending_stt)
                self._pending_vad.extend(self._handoff.pending_vad)
                self._last_text = self._normalize_text(self._handoff.text)
                self._last_vad_speech = self._handoff.vad_speech

                # Keep full pre-roll in self._audio for WAV playback, but start the harness clock near 0
                # (<= 32 ms) so pre-roll never eats into NO_WORDS_SEC or MAX_UTTERANCE_SEC.
                initial_scored = max(0, len(self._audio) - len(self._pending_stt))
                initial_clock = min(initial_scored, 1024)
                self._clock_offset = max(0, initial_scored - initial_clock)

                stt_scored = self._clock_bytes(len(self._pending_stt))
                if not verdict.done():
                    await self._harness.report(stt_scored, self._last_text)
                    self._last_reported_text = self._last_text
                    self._last_reported_bytes = stt_scored
                if (
                    self._vad is not None
                    and self._handoff.vad_speech is not None
                    and not verdict.done()
                ):
                    vad_scored = self._clock_bytes(len(self._pending_vad))
                    await self._harness.vad(vad_scored, self._handoff.vad_speech)
                    self._last_vad_report_bytes = vad_scored
                if not verdict.done() and (self._pending_stt or self._pending_vad):
                    await self._score(b'', verdict)

                pcm: bytes | None = None
                read_first = True
            else:
                pcm = first
                read_first = False

            while True:
                if not read_first:
                    # keep every byte for the clip, but stop scoring once the harness has ruled
                    if pcm:
                        self._audio.extend(pcm)
                        if not verdict.done():
                            await self._score(pcm, verdict)
                        quiet = False

                    # flush buffered PCM and tell the harness once per quiet stretch, and when the speaker hangs up
                    elif not quiet and not verdict.done():
                        await self._flush_pending(verdict)
                        if not verdict.done():
                            await self._harness.idle()
                        quiet = True
                read_first = False

                if verdict.done() or pcm == b'':
                    return await verdict

                # race the next read against the verdict; SpeakerLink.read() is cancel-safe
                read = asyncio.create_task(self._speaker.read())
                done, _ = await asyncio.wait(
                    {read, verdict},
                    timeout=self.READ_IDLE_SEC,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if read in done:
                    pcm = read.result()
                else:
                    read.cancel()
                    await asyncio.gather(read, return_exceptions=True)
                    pcm = None
        finally:
            # a harness EOF during a write leaves the verdict task holding an exception; retrieve it
            verdict.cancel()
            await asyncio.gather(verdict, return_exceptions=True)

    async def _flush_pending(self, verdict: asyncio.Task[Verdict]) -> None:
        """Push any buffered PCM and report final byte count before going idle or closing."""
        if self._pending_stt:
            await self._score(b'', verdict, force=True)
        clock_total = self._clock_bytes(0)
        if not verdict.done() and clock_total > self._last_reported_bytes:
            await self._harness.report(clock_total, self._last_text)
            self._last_reported_text = self._last_text
            self._last_reported_bytes = clock_total

    async def _score(self, pcm: bytes, verdict: asyncio.Task[Verdict], *, force: bool = False) -> None:
        if pcm:
            self._pending_stt.extend(pcm)
            if self._vad is not None:
                self._pending_vad.extend(pcm)

        # Dispatch STT only once buffered audio reaches dispatch_bytes (or forced flush on idle/EOF).
        stt_chunk = b''
        if self._pending_stt and (force or len(self._pending_stt) >= self._dispatch_bytes):
            stt_chunk = bytes(self._pending_stt)
            self._pending_stt.clear()

        # Dispatch VAD only on complete 512-sample (32 ms) frames.
        vad_chunk = b''
        if self._vad is not None and len(self._pending_vad) >= self._vad.window_bytes:
            usable = (len(self._pending_vad) // self._vad.window_bytes) * self._vad.window_bytes
            vad_chunk = bytes(self._pending_vad[:usable])
            del self._pending_vad[:usable]

        if not stt_chunk and not vad_chunk:
            return

        # Run ready STT and VAD slices in a single worker-thread hop.
        def _run_models() -> tuple[str | None, bool, bool | None]:
            t: str | None = None
            dec = False
            speech: bool | None = None
            if stt_chunk:
                t, dec = self._transcript.push_if_ready(stt_chunk)
            if vad_chunk and self._vad is not None:
                speech = self._vad.process(vad_chunk)
            return t, dec, speech

        text, decoded, vad_speech = await _to_worker(_run_models)

        # Emit transcript updates before VAD so new words register before silence checks.
        if text is not None:
            text = self._normalize_text(text)
            self._last_text = text
            stt_scored = self._clock_bytes(len(self._pending_stt))
            text_changed = text != self._last_reported_text
            stride_due = stt_scored - self._last_reported_bytes >= self.REPORT_STRIDE_BYTES
            if not verdict.done() and (text_changed or decoded or stride_due or force):
                await self._harness.report(stt_scored, text)
                self._last_reported_text = text
                self._last_reported_bytes = stt_scored

        # Emit VAD lines on speech/silence transitions or periodic silence heartbeats.
        if vad_speech is not None and not verdict.done():
            vad_scored = self._clock_bytes(len(self._pending_vad))
            transitioned = vad_speech != self._last_vad_speech
            silence_due = (not vad_speech) and (
                vad_scored - self._last_vad_report_bytes >= self.VAD_SILENCE_REPORT_BYTES
            )
            if transitioned or silence_due:
                await self._harness.vad(vad_scored, vad_speech)
                self._last_vad_speech = vad_speech
                self._last_vad_report_bytes = vad_scored


class SttServer:
    '''
    Keep one persistent mutual-TLS connection to the speaker satellite across turns,
    redialing only if the link drops.
    '''

    REDIAL_SEC = 1.0
    # Reconnect if the satellite stops sending continuous MIC_AUDIO frames while idle.
    IDLE_READ_TIMEOUT_SEC = 10.0

    def __init__(
        self,
        recognizer: Recognizer,
        wake: AsrWakeWord,
        tls: ssl.SSLContext,
        speaker: tuple[str, int],
        harness: tuple[str, int],
        vad: SileroVad | None = None,
    ):
        self._recognizer = recognizer
        self._wake = wake
        self._tls = tls
        self._speaker = speaker
        self._harness = harness
        self._vad = vad
        self._pending_vad_threshold: float | None = None

    async def run_forever(self) -> None:
        print(f'STT dialing speaker {self._speaker[0]}:{self._speaker[1]}', flush=True)
        while True:
            try:
                await self._serve_one_dial()
            except FatalAsrError:
                raise
            except Exception as exc:
                print(f'Speaker connection failed: {exc}', flush=True)
            await asyncio.sleep(self.REDIAL_SEC)

    async def _serve_one_dial(self) -> None:
        """Hold one mTLS connection open across turns until the speaker disconnects."""
        async with contextlib.aclosing(await SpeakerLink.dial(*self._speaker, self._tls)) as speaker:
            while await self._serve_one_turn(speaker):
                pass

    async def _serve_one_turn(self, speaker: SpeakerLink) -> bool:
        """Wait for a wake word and run one turn on the open connection."""
        first = await self._wait_for_wake(speaker)
        if not first:
            print('Speaker hung up while idle', flush=True)
            return False

        handoff: WakeHandoff | None = self._wake.take_handoff()
        transcript: Any = handoff.transcript if handoff is not None else None
        try:
            # Notify the speaker directly over the live mTLS link before dialing the harness so the LED ring lights immediately.
            try:
                await speaker.send_wake()
            except OSError:
                return False

            # Dial the harness so the turn starts immediately.
            async with contextlib.aclosing(await HarnessLink.dial(*self._harness)) as harness:
                # Report the score that woke us and speech provenance; the reply tunes the next wake.
                meta = {
                    'pre_roll_bytes': len(first),
                    'stt_model': getattr(self._recognizer, 'MODEL_ID', None),
                    'wake_model': getattr(self._wake, 'model', None),
                }
                await harness.wake(self._wake.score, {k: v for k, v in meta.items() if v is not None})
                remote = await harness.read_settings()
                if (
                    remote.vad_threshold is not None
                    and math.isfinite(remote.vad_threshold)
                    and 0.1 <= remote.vad_threshold <= 0.9
                ):
                    self._pending_vad_threshold = remote.vad_threshold
                if remote.wake_debug_log is not None and self._wake.debug_log != remote.wake_debug_log:
                    print(f'Wake debug log now {"on" if remote.wake_debug_log else "off"}', flush=True)
                    self._wake.debug_log = remote.wake_debug_log

                if transcript is None:
                    if self._vad is not None:
                        await _to_worker(self._vad.reset)
                    transcript = await _to_worker(self._recognizer.open)
                return await Turn(speaker, harness, transcript, vad=self._vad, handoff=handoff).run(first)
        finally:
            if transcript is not None:
                await _to_worker(transcript.close)
            # Apply any dashboard VAD threshold update cleanly right after the turn finishes.
            if self._pending_vad_threshold is not None and self._vad is not None:
                await _to_worker(self._vad.set_threshold, self._pending_vad_threshold)
                self._pending_vad_threshold = None

    async def _wait_for_wake(self, speaker: SpeakerLink) -> bytes:
        '''
        The last CLIP_PRE_ROLL_BYTES of mic audio once the wake word fires, or b'' if the speaker hung up.
        '''

        await _to_worker(self._wake.reset)
        recent = bytearray()
        pre_roll_cap = self._wake.CLIP_PRE_ROLL_BYTES
        wake_buf = bytearray()
        wake_block = self._wake.BLOCK_BYTES
        woke = False
        try:
            while True:
                try:
                    if self.IDLE_READ_TIMEOUT_SEC > 0:
                        pcm = await asyncio.wait_for(speaker.read(), self.IDLE_READ_TIMEOUT_SEC)
                    else:
                        pcm = await speaker.read()
                except asyncio.TimeoutError:
                    print(
                        f'Speaker audio stalled (no MIC_AUDIO for {self.IDLE_READ_TIMEOUT_SEC:.0f}s); reconnecting',
                        flush=True,
                    )
                    return b''
                if not pcm:
                    return b''
                recent.extend(pcm)
                del recent[: -pre_roll_cap]

                # Accumulate a full wake block on the event loop so 8 ms packets don't pay thread hops.
                if wake_block > 0:
                    wake_buf.extend(pcm)
                    if len(wake_buf) < wake_block:
                        continue
                    usable = (len(wake_buf) // wake_block) * wake_block
                    to_score = bytes(wake_buf[:usable])
                    del wake_buf[:usable]
                else:
                    to_score = pcm

                if await _to_worker(self._wake.heard, to_score):
                    woke = True
                    if wake_buf:
                        self._wake.append_unscored(bytes(wake_buf))
                    return bytes(recent)
        finally:
            if not woke:
                await _to_worker(self._wake.close)


async def main() -> None:
    recognizer = await _to_worker(Recognizer)
    vad = await _to_worker(SileroVad.maybe_load)
    kws = await _to_worker(KwsWakeSpotter.maybe_load)
    wake = AsrWakeWord(recognizer, vad=vad, kws=kws)
    tls = speaker_tls(Path(os.environ.get('CERT_DIR') or HERE / 'certs'))
    speaker = (os.environ.get('SPEAKER_HOST', 'living-room-speaker.local'), int(os.environ.get('SPEAKER_PORT', '5005')))
    harness = (os.environ.get('HARNESS_HOST', '127.0.0.1'), int(os.environ.get('HARNESS_PORT', '5005')))
    await SttServer(recognizer, wake, tls, speaker, harness, vad=vad).run_forever()


if __name__ == '__main__':
    asyncio.run(main())
