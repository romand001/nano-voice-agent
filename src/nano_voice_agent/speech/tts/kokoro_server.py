"""Local Kokoro-82M TTS server for nano-voice-agent.

One process loads Kokoro-82M (CUDA or CPU) and serves persistent TCP connections
(supporting single-shot ``TEXT``, incremental ``STREAM_TEXT``/``FLUSH``, and
``WARM`` wake-ups) in the frames of ``speech/protocols/kokoro_frames.py``.

Audio is s16le mono at Kokoro's native rate (24 kHz). The harness resamples it
to the satellite wire rate (16 kHz).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import json
import os
import queue as stdlib_queue
import re
import socket
import struct
import tempfile
import threading
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from nano_voice_agent.speech.protocols.kokoro_frames import (
    AUDIO,
    DONE,
    ENGLISH_KOKORO_PREFIXES,
    ERROR,
    FLUSH,
    HELLO,
    LIST_VOICES,
    MODEL_ID,
    READY,
    SET_VOICE,
    STREAM_TEXT,
    TEXT,
    VOICES,
    WARM,
    read_frame,
    write_frame,
)

KOKORO_MODEL_FILE = "kokoro-v1.0.onnx"
KOKORO_VOICES_FILE = "voices-v1.0.bin"
KOKORO_RELEASE_BASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1"
KOKORO_SAMPLE_RATE = 24000
MAX_TEXT = 4000
FRAME_TIMEOUT_SEC = 30.0
AUDIO_CHUNK_BYTES = 16384
CLAUSE_SPLIT_THRESHOLD = 180
CLAUSE_MIN_LEFT = 60
CLAUSE_MIN_RIGHT = 40
SENTENCE_PAUSE_SEC = 0.22
CLAUSE_PAUSE_SEC = 0.10
WARM_IDLE_SEC = 1.0

_SENTENCE_SPLIT = re.compile(
    r"(?<!\bMr\.)(?<!\bDr\.)(?<!\bSt\.)(?<!\bMs\.)(?<!\bvs\.)(?<!\bMrs\.)(?<![ap]\.m\.)(?<=[.!?])\s+",
    re.IGNORECASE,
)
_CLAUSE_BREAK = re.compile(r"(?<=[,;:])\s+")

_LOCK = threading.Lock()
_VOICE: Any = None
_SAMPLE_RATE = 0
_KOKORO_VOICE = "bm_george"
_KOKORO_LANG = "en-gb"
_KOKORO_SPEED = 1.0
_MISAKI_ENABLED = False
_MISAKI_G2P: dict[str, Any] = {}
_LAST_SYNTH = 0.0
_BG_TASKS: set[asyncio.Task[Any]] = set()
_TTS_EXECUTOR: concurrent.futures.ThreadPoolExecutor | None = None


def _tts_executor() -> concurrent.futures.ThreadPoolExecutor:
    """Return the single dedicated worker thread so Kokoro CUDA allocates only one PerThreadContext."""
    global _TTS_EXECUTOR
    if _TTS_EXECUTOR is None:
        _TTS_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts-worker")
    return _TTS_EXECUTOR


async def _to_worker(func, /, *args, **kwargs):
    """Run blocking TTS model work on the single dedicated worker thread."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_tts_executor(), functools.partial(func, *args, **kwargs))


def _data_dir() -> Path:
    raw = os.environ.get("KOKORO_DATA_DIR", "").strip()
    if raw:
        return Path(raw)
    return Path(__file__).resolve().parent / "voices"


def _tts_provider() -> str:
    raw = os.environ.get("TTS_PROVIDER", "cpu").strip().lower()
    return raw if raw in ("cpu", "cuda") else "cpu"


def _kokoro_lang(voice: str) -> str:
    configured = os.environ.get("KOKORO_LANG", "").strip().lower()
    if configured:
        return configured
    # Kokoro voice prefixes: b* = British English, a* = American English.
    return "en-gb" if voice.startswith("b") else "en-us"


def _kokoro_speed() -> float:
    try:
        value = float(os.environ.get("KOKORO_SPEED", "1.0").strip())
    except ValueError:
        return 1.0
    return value if 0.5 <= value <= 2.0 else 1.0


def _use_misaki_g2p() -> bool:
    """Return True when Misaki G2P is enabled via KOKORO_MISAKI (default on)."""
    raw = os.environ.get("KOKORO_MISAKI", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _load_misaki_for_lang(lang: str) -> Any | None:
    """Lazily initialize and cache a Misaki English G2P pipeline for ``en-us`` or ``en-gb``."""
    if lang not in ("en-us", "en-gb"):
        return None
    cached = _MISAKI_G2P.get(lang)
    if cached is not None:
        return cached
    try:
        import espeakng_loader
        from misaki import en, espeak
        from phonemizer.backend.espeak.wrapper import EspeakWrapper

        # Ensure bundled espeak-ng shared library and data path are registered for Misaki's OOD fallback.
        EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
        EspeakWrapper.set_library(espeakng_loader.get_library_path())

        is_british = lang == "en-gb"
        fallback = espeak.EspeakFallback(british=is_british)
        g2p = en.G2P(trf=False, british=is_british, fallback=fallback)
        _MISAKI_G2P[lang] = g2p
        return g2p
    except Exception as exc:
        print(f"Misaki G2P unavailable for {lang} ({exc}); falling back to espeak-ng", flush=True)
        return None


def _phonemize_misaki(text: str, lang: str) -> str | None:
    """Convert English text into Kokoro-native Misaki phonemes, or None to fall back to espeak-ng."""
    if not _MISAKI_ENABLED or lang not in ("en-us", "en-gb"):
        return None
    g2p = _load_misaki_for_lang(lang)
    if g2p is None:
        return None
    try:
        phonemes, _tokens = g2p(text)
    except Exception as exc:
        print(f"Misaki G2P failed for {text[:40]!r} ({exc}); falling back to espeak-ng", flush=True)
        return None
    cleaned = " ".join((phonemes or "").split())
    if not cleaned:
        return None
    vocab = getattr(getattr(_VOICE, "tokenizer", None), "vocab", None)
    if vocab is not None and not any(ch in vocab for ch in cleaned):
        return None
    return cleaned


def _create_audio(segment: str, *, voice: str, speed: float, lang: str) -> tuple[Any, int]:
    """Run Kokoro synthesis on one segment, using Misaki phonemes when enabled and available."""
    assert _VOICE is not None
    phonemes = _phonemize_misaki(segment, lang)
    if phonemes:
        try:
            return _VOICE.create(phonemes, voice=voice, speed=speed, lang=lang, is_phonemes=True)
        except TypeError:
            pass
    return _VOICE.create(segment, voice=voice, speed=speed, lang=lang)


def _ensure_file(dest: Path, url: str) -> Path:
    """Download a model asset atomically if it does not already exist."""
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", dir=dest.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        print(f"Downloading {dest.name} into {dest.parent}", flush=True)
        urllib.request.urlretrieve(url, tmp_path)
        tmp_path.replace(dest)
        return dest
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _split_long_sentence(sentence: str) -> list[str]:
    """Split only very long sentences (> ``CLAUSE_SPLIT_THRESHOLD``) at punctuation breaks to preserve cadence."""
    if len(sentence) <= CLAUSE_SPLIT_THRESHOLD:
        return [sentence]
    clauses: list[str] = []
    remaining = sentence
    while len(remaining) > CLAUSE_SPLIT_THRESHOLD:
        cut: int | None = None
        for match in _CLAUSE_BREAK.finditer(remaining):
            left = remaining[: match.start()].strip()
            right = remaining[match.end() :].strip()
            if len(left) >= CLAUSE_MIN_LEFT and len(right) >= CLAUSE_MIN_RIGHT:
                cut = match.start()
                break
        if cut is None:
            break
        clauses.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    if remaining:
        clauses.append(remaining)
    return clauses


def _split_sentences(text: str) -> list[str]:
    """Split replies into intact sentences (splitting only very long run-ons) so Kokoro keeps natural prosody."""
    raw_sentences = [part.strip() for part in _SENTENCE_SPLIT.split(text.strip()) if part.strip()]
    if not raw_sentences:
        return [text.strip()]
    segments: list[str] = []
    for sentence in raw_sentences:
        segments.extend(_split_long_sentence(sentence))
    return segments


def _pause_sec_after(segment: str) -> float:
    """Return a natural silence duration between consecutive sentences or long run-on clauses."""
    tail = segment.rstrip()
    if not tail:
        return 0.0
    if tail[-1] in ",;:":
        return CLAUSE_PAUSE_SEC
    return SENTENCE_PAUSE_SEC


def _silence_pcm(seconds: float) -> bytes:
    """Return s16le mono zero PCM for ``seconds`` at ``_SAMPLE_RATE``."""
    if seconds <= 0 or _SAMPLE_RATE <= 0:
        return b""
    return b"\x00\x00" * int(round(_SAMPLE_RATE * seconds))


def _load_kokoro(data_dir: Path) -> None:
    global _VOICE, _SAMPLE_RATE, _KOKORO_VOICE, _KOKORO_LANG, _KOKORO_SPEED, _MISAKI_ENABLED, _LAST_SYNTH
    import onnxruntime as ort
    from kokoro_onnx import Kokoro

    _KOKORO_VOICE = os.environ.get("KOKORO_VOICE", "bm_george").strip() or "bm_george"
    _KOKORO_LANG = _kokoro_lang(_KOKORO_VOICE)
    _KOKORO_SPEED = _kokoro_speed()

    model_path = _ensure_file(data_dir / KOKORO_MODEL_FILE, f"{KOKORO_RELEASE_BASE}/{KOKORO_MODEL_FILE}")
    voices_path = _ensure_file(data_dir / KOKORO_VOICES_FILE, f"{KOKORO_RELEASE_BASE}/{KOKORO_VOICES_FILE}")

    # Silence benign FP16 constant-folding warnings and avoid cuDNN live re-benchmark stalls on novel lengths.
    sess_options = ort.SessionOptions()
    sess_options.log_severity_level = 3
    if _tts_provider() == "cuda":
        providers: list[Any] = [
            (
                "CUDAExecutionProvider",
                {
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "arena_extend_strategy": "kSameAsRequested",
                },
            ),
            "CPUExecutionProvider",
        ]
    else:
        providers = ["CPUExecutionProvider"]

    started = time.perf_counter()
    sess = ort.InferenceSession(str(model_path), sess_options=sess_options, providers=providers)
    _VOICE = Kokoro.from_session(sess, str(voices_path))
    _SAMPLE_RATE = KOKORO_SAMPLE_RATE

    # Initialize Kokoro's native Misaki G2P when installed (falls back cleanly to espeak-ng if absent).
    _MISAKI_G2P.clear()
    _MISAKI_ENABLED = _use_misaki_g2p() and (_load_misaki_for_lang(_KOKORO_LANG) is not None)

    # Warm up CUDA/cuDNN kernels at startup so the first spoken turn has no cold-start delay.
    _create_audio("Ready.", voice=_KOKORO_VOICE, speed=_KOKORO_SPEED, lang=_KOKORO_LANG)
    _LAST_SYNTH = time.monotonic()
    elapsed = time.perf_counter() - started
    active = sess.get_providers()
    g2p_name = "misaki" if _MISAKI_ENABLED else "espeak"
    print(
        f"Loaded kokoro-82m ({_KOKORO_VOICE}, {_KOKORO_LANG}, {_SAMPLE_RATE} Hz, g2p={g2p_name}, providers={active}) in {elapsed:.2f}s",
        flush=True,
    )


def _load_model() -> None:
    data_dir = _data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    _load_kokoro(data_dir)


def _slice_pcm(pcm: bytes) -> Iterator[bytes]:
    """Slice a synthesized PCM buffer into ``AUDIO_CHUNK_BYTES`` chunks for immediate TCP streaming."""
    for offset in range(0, len(pcm), AUDIO_CHUNK_BYTES):
        yield pcm[offset : offset + AUDIO_CHUNK_BYTES]


def _all_kokoro_voices() -> set[str] | None:
    """Return the full set of voice ids loaded in Kokoro, or None for minimal test doubles."""
    if _VOICE is None:
        return None
    get_voices = getattr(_VOICE, "get_voices", None)
    if callable(get_voices):
        return set(get_voices())
    raw_voices = getattr(_VOICE, "voices", None)
    if hasattr(raw_voices, "keys"):
        return set(raw_voices.keys())
    return None


def _available_voices() -> dict[str, Any]:
    """Return the backend, default voice, and selectable English voice list for LIST_VOICES."""
    loaded = _all_kokoro_voices()
    if loaded is None:
        voices = [_KOKORO_VOICE]
    else:
        voices = sorted(v for v in loaded if v.startswith(ENGLISH_KOKORO_PREFIXES))
        if _KOKORO_VOICE and _KOKORO_VOICE not in voices:
            voices.append(_KOKORO_VOICE)
    return {"backend": "kokoro", "default": _KOKORO_VOICE, "voices": voices}


def _synthesize_pcm_chunks(
    text: str,
    voice: str | None = None,
    *,
    leading_pause_sec: float = 0.0,
) -> Iterator[bytes]:
    """Yield s16le mono PCM chunks at ``_SAMPLE_RATE`` from Kokoro with natural inter-sentence pauses."""
    global _LAST_SYNTH
    assert _VOICE is not None
    active_voice = voice or _KOKORO_VOICE
    active_lang = _kokoro_lang(active_voice) if voice else _KOKORO_LANG
    pending_pause = leading_pause_sec
    emitted_any = False
    for segment in _split_sentences(text):
        audio, _sr = _create_audio(segment, voice=active_voice, speed=_KOKORO_SPEED, lang=active_lang)
        _LAST_SYNTH = time.monotonic()
        if audio is not None and len(audio):
            pcm16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
            pcm_bytes = np.ascontiguousarray(pcm16).tobytes()
            if pending_pause > 0:
                pause = _silence_pcm(pending_pause)
                if pause:
                    pcm_bytes = pause + pcm_bytes
            yield from _slice_pcm(pcm_bytes)
            emitted_any = True
            pending_pause = _pause_sec_after(segment)
        elif emitted_any:
            pending_pause = max(pending_pause, _pause_sec_after(segment))


def _warm_gpu(voice: str | None = None) -> None:
    """Wake idle Kokoro CUDA clocks with a tiny non-blocking synthesis so real synthesis is never delayed."""
    global _LAST_SYNTH
    if _VOICE is None:
        return
    if (time.monotonic() - _LAST_SYNTH) <= WARM_IDLE_SEC:
        return
    if not _LOCK.acquire(blocking=False):
        return
    try:
        if (time.monotonic() - _LAST_SYNTH) <= WARM_IDLE_SEC:
            return
        active_voice = voice or _KOKORO_VOICE
        active_lang = _kokoro_lang(active_voice) if voice else _KOKORO_LANG
        _VOICE.create("a", voice=active_voice, speed=_KOKORO_SPEED, lang=active_lang)
        _LAST_SYNTH = time.monotonic()
    except Exception as exc:
        print(f"TTS GPU warm failed: {exc}", flush=True)
    finally:
        _LOCK.release()


def _produce(text: str, loop: asyncio.AbstractEventLoop, queue: asyncio.Queue, voice: str | None = None) -> None:
    try:
        with _LOCK:
            for pcm in _synthesize_pcm_chunks(text, voice=voice):
                if pcm:
                    asyncio.run_coroutine_threadsafe(queue.put(pcm), loop).result()
    except Exception as exc:
        asyncio.run_coroutine_threadsafe(queue.put(exc), loop).result()
        return
    asyncio.run_coroutine_threadsafe(queue.put(None), loop).result()


def _produce_stream(
    text_queue: stdlib_queue.Queue[str | None],
    stop_event: threading.Event,
    loop: asyncio.AbstractEventLoop,
    audio_queue: asyncio.Queue,
    voice: str | None = None,
) -> None:
    """Synthesize queued streaming sentences in order with natural breath pauses between consecutive sentences."""
    prev_clause: str | None = None
    try:
        while not stop_event.is_set():
            clause = text_queue.get()
            if clause is None or stop_event.is_set():
                break
            leading_pause = _pause_sec_after(prev_clause) if prev_clause is not None else 0.0
            produced = False
            with _LOCK:
                for pcm in _synthesize_pcm_chunks(clause, voice=voice, leading_pause_sec=leading_pause):
                    if stop_event.is_set():
                        break
                    if pcm:
                        produced = True
                        asyncio.run_coroutine_threadsafe(audio_queue.put(pcm), loop).result()
            if produced:
                prev_clause = clause
    except Exception as exc:
        asyncio.run_coroutine_threadsafe(audio_queue.put(exc), loop).result()
        return
    asyncio.run_coroutine_threadsafe(audio_queue.put(None), loop).result()


def _nodelay(writer: asyncio.StreamWriter) -> None:
    sock = writer.get_extra_info("socket")
    if sock is not None:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


async def _read_frame(reader: asyncio.StreamReader) -> tuple[int, bytes]:
    return await asyncio.wait_for(read_frame(reader), FRAME_TIMEOUT_SEC)


def _parse_hello(payload: bytes) -> str:
    model = payload.decode("utf-8")
    if model != MODEL_ID:
        raise ValueError(f"this server runs {MODEL_ID}, got {model!r}")
    return model


async def _handle_text_turn(
    payload: bytes,
    writer: asyncio.StreamWriter,
    peer: Any,
    *,
    voice: str | None = None,
) -> bool:
    """Handle one single-shot TEXT utterance and return True to keep the persistent connection open."""
    text = payload.decode("utf-8", errors="replace").strip()
    if len(text) > MAX_TEXT:
        await write_frame(writer, ERROR, b"text is too long")
        return False
    if not text:
        await write_frame(writer, DONE, b"")
        return True

    started = time.perf_counter()
    audio_queue: asyncio.Queue = asyncio.Queue()
    producer = asyncio.create_task(_to_worker(_produce, text, asyncio.get_running_loop(), audio_queue, voice))
    try:
        while True:
            item = await audio_queue.get()
            if item is None:
                await write_frame(writer, DONE, b"")
                break
            if isinstance(item, Exception):
                raise item
            await write_frame(writer, AUDIO, item)
    finally:
        await producer
    elapsed = time.perf_counter() - started
    print(f"TTS synthesized {len(text)} chars in {elapsed:.2f}s for {peer}", flush=True)
    return True


async def _handle_stream_turn(
    first_payload: bytes,
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    peer: Any,
    *,
    voice: str | None = None,
) -> bool:
    """Handle one incremental STREAM_TEXT* -> FLUSH turn concurrently and return True to keep connected."""
    first_text = first_payload.decode("utf-8", errors="replace").strip()
    if len(first_text) > MAX_TEXT:
        await write_frame(writer, ERROR, b"text is too long")
        return False

    started = time.perf_counter()
    total_chars = len(first_text)
    loop = asyncio.get_running_loop()
    text_queue: stdlib_queue.Queue[str | None] = stdlib_queue.Queue()
    stop_event = threading.Event()
    audio_queue: asyncio.Queue = asyncio.Queue()
    if first_text:
        text_queue.put(first_text)

    async def _write_audio() -> None:
        while True:
            item = await audio_queue.get()
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            await write_frame(writer, AUDIO, item)

    producer = asyncio.create_task(
        _to_worker(_produce_stream, text_queue, stop_event, loop, audio_queue, voice)
    )
    writer_task = asyncio.create_task(_write_audio())
    read_task: asyncio.Task[tuple[int, bytes]] | None = None
    flushed = False
    try:
        # Read incoming STREAM_TEXT frames until FLUSH while writer_task streams finished PCM concurrently.
        while True:
            read_task = asyncio.create_task(_read_frame(reader))
            done, _ = await asyncio.wait({read_task, writer_task}, return_when=asyncio.FIRST_COMPLETED)
            if writer_task in done:
                read_task.cancel()
                try:
                    await read_task
                except (asyncio.CancelledError, Exception):
                    pass
                read_task = None
                writer_task.result()
                break
            frame_type, payload = read_task.result()
            read_task = None
            if frame_type == STREAM_TEXT:
                chunk_text = payload.decode("utf-8", errors="replace").strip()
                total_chars += len(chunk_text)
                if total_chars > MAX_TEXT:
                    stop_event.set()
                    text_queue.put(None)
                    await write_frame(writer, ERROR, b"text is too long")
                    return False
                if chunk_text:
                    text_queue.put(chunk_text)
            elif frame_type == FLUSH:
                flushed = True
                text_queue.put(None)
                break
            else:
                stop_event.set()
                text_queue.put(None)
                await write_frame(writer, ERROR, b"expected stream_text or flush")
                return False

        await producer
        await writer_task
        await write_frame(writer, DONE, b"")
        elapsed = time.perf_counter() - started
        print(f"TTS streamed {total_chars} chars in {elapsed:.2f}s for {peer}", flush=True)
        return True
    finally:
        if not flushed:
            stop_event.set()
            text_queue.put(None)
        if read_task is not None and not read_task.done():
            read_task.cancel()
            try:
                await read_task
            except (asyncio.CancelledError, Exception):
                pass
        if not producer.done():
            try:
                await producer
            except Exception:
                pass
        if not writer_task.done():
            writer_task.cancel()
            try:
                await writer_task
            except (asyncio.CancelledError, Exception):
                pass
        elif not writer_task.cancelled():
            writer_task.exception()


async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """Serve a persistent TTS TCP connection supporting TEXT, STREAM_TEXT/FLUSH, WARM, SET_VOICE, and LIST_VOICES."""
    peer = writer.get_extra_info("peername")
    _nodelay(writer)
    conn_voice: str | None = None
    try:
        frame_type, payload = await _read_frame(reader)
        if frame_type != HELLO:
            await write_frame(writer, ERROR, b"expected hello")
            return
        try:
            _parse_hello(payload)
        except ValueError as exc:
            await write_frame(writer, ERROR, str(exc).encode())
            return
        await write_frame(writer, READY, struct.pack("!I", _SAMPLE_RATE))

        # Keep the connection open across utterances until EOF or protocol error.
        while True:
            try:
                frame_type, payload = await read_frame(reader)
            except asyncio.IncompleteReadError as exc:
                # A clean client disconnect between utterances is normal and should not spam logs.
                if not exc.partial:
                    return
                raise

            if frame_type == LIST_VOICES:
                encoded = json.dumps(_available_voices(), separators=(",", ":")).encode("utf-8")
                await write_frame(writer, VOICES, encoded)
                continue
            if frame_type == SET_VOICE:
                requested = payload.decode("utf-8", errors="replace").strip()
                if not requested:
                    conn_voice = None
                    await write_frame(writer, DONE, b"")
                    continue
                loaded = _all_kokoro_voices()
                if loaded is not None and requested not in loaded:
                    await write_frame(writer, ERROR, f"unknown voice: {requested}".encode("utf-8"))
                    return
                conn_voice = requested
                await write_frame(writer, DONE, b"")
                continue
            if frame_type == WARM:
                task = asyncio.create_task(_to_worker(_warm_gpu, conn_voice))
                _BG_TASKS.add(task)
                task.add_done_callback(_BG_TASKS.discard)
                await write_frame(writer, DONE, b"")
                continue
            if frame_type == TEXT:
                if not await _handle_text_turn(payload, writer, peer, voice=conn_voice):
                    return
                continue
            if frame_type == STREAM_TEXT:
                if not await _handle_stream_turn(payload, reader, writer, peer, voice=conn_voice):
                    return
                continue
            await write_frame(writer, ERROR, b"expected text")
            return
    except (asyncio.IncompleteReadError, asyncio.TimeoutError, ConnectionError, OSError) as exc:
        print(f"TTS session ended ({peer}): {exc}", flush=True)
    except Exception as exc:
        print(f"TTS session failed ({peer}): {exc}", flush=True)
        try:
            await write_frame(writer, ERROR, str(exc).encode())
        except Exception:
            pass
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass


async def main() -> None:
    await _to_worker(_load_model)
    host = os.environ.get("TTS_HOST", "0.0.0.0")
    port = int(os.environ.get("TTS_PORT", "8002"))
    server = await asyncio.start_server(_handle, host, port)
    print(f"Piper TTS listening on {host}:{port}", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
