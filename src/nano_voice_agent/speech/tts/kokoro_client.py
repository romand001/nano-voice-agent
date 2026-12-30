"""Kokoro-82M local streaming TTS client.

Maintains a reusable persistent TCP connection in the frames of
``speech/protocols/kokoro_frames.py`` supporting single-shot ``TEXT``, incremental
``STREAM_TEXT``/``FLUSH``, and ``WARM`` GPU wake-ups. Resamples native 24 kHz s16le
chunks to the target audio format.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
import json
import socket
import struct
from typing import Any

from nano_voice_agent.observability import data_log
from nano_voice_agent.speech.protocols.kokoro_frames import (
    AUDIO,
    DONE,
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
from nano_voice_agent.speech.audio import AudioFormat, Pcm16Resampler

CONNECT_SEC = 5.0
SYNTH_SEC = 30.0


class KokoroTTS:
    """Persistent async TCP client for the local Kokoro-82M TTS server."""

    def __init__(self, host: str, port: int):
        self._host = host
        self._port = port
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._sample_rate = 0
        self._conn_voice: str | None = None
        self._voice_provider: Callable[[], str] | None = None
        self._last_error: str | None = None
        self._conn_lock = asyncio.Lock()

    @property
    def last_error(self) -> str | None:
        """Error message from the most recent synthesis attempt, if it failed."""
        return self._last_error

    def set_voice_provider(self, provider: Callable[[], str] | None) -> None:
        """Register a zero-arg callable returning the live default voice id (empty for server default)."""
        self._voice_provider = provider

    def _resolve_voice(self, voice: str | None) -> str:
        """Pick the explicit voice override when given, otherwise the live configured voice."""
        if voice is not None:
            return voice.strip()
        if self._voice_provider is not None:
            return (self._voice_provider() or "").strip()
        return ""

    async def aclose(self) -> None:
        """Close the cached persistent TTS socket cleanly."""
        async with self._conn_lock:
            await self._drop_connection()

    async def _drop_connection(self) -> None:
        """Close and clear the cached TCP reader/writer without raising."""
        writer = self._writer
        self._reader = None
        self._writer = None
        self._sample_rate = 0
        self._conn_voice = None
        if writer is not None:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception as exc:
                print(f"TTS session close: {exc}")

    async def _ensure_connected(self) -> tuple[asyncio.StreamReader, asyncio.StreamWriter, int, bool]:
        """Return an open ``(reader, writer, src_rate, reused)`` connection, reconnecting if needed."""
        if (
            self._reader is not None
            and self._writer is not None
            and not self._writer.is_closing()
            and not self._reader.at_eof()
            and self._sample_rate > 0
        ):
            return self._reader, self._writer, self._sample_rate, True

        # Open a fresh TCP connection with TCP_NODELAY and perform the HELLO/READY handshake.
        await self._drop_connection()
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(self._host, self._port),
            timeout=CONNECT_SEC,
        )
        sock = writer.get_extra_info("socket")
        if sock is not None:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            await write_frame(writer, HELLO, MODEL_ID.encode("utf-8"))
            frame_type, payload = await asyncio.wait_for(read_frame(reader), CONNECT_SEC)
            if frame_type == ERROR:
                message = payload.decode("utf-8", errors="replace") or "TTS refused the session"
                raise RuntimeError(message)
            if frame_type != READY or len(payload) != 4:
                raise RuntimeError(f"TTS hello failed ({frame_type})")
            src_rate = struct.unpack("!I", payload)[0]
            if not 8000 <= src_rate <= 48000:
                raise RuntimeError(f"TTS sample rate {src_rate} is out of range")
        except BaseException:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
            raise

        self._reader = reader
        self._writer = writer
        self._sample_rate = src_rate
        return reader, writer, src_rate, False

    async def _sync_voice(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        voice: str,
    ) -> None:
        """Send SET_VOICE only when the requested voice differs from the connection's active voice."""
        desired = voice.strip()
        if desired == (self._conn_voice or ""):
            return
        await write_frame(writer, SET_VOICE, desired.encode("utf-8"))
        frame_type, payload = await asyncio.wait_for(read_frame(reader), CONNECT_SEC)
        if frame_type == ERROR:
            message = payload.decode("utf-8", errors="replace") or "TTS rejected voice"
            raise RuntimeError(message)
        if frame_type != DONE:
            raise RuntimeError(f"TTS set voice failed ({frame_type})")
        self._conn_voice = desired or None

    async def list_voices(self) -> dict[str, Any] | None:
        """Query the TTS server for its backend, default voice, and available English voices."""
        async with self._conn_lock:
            for attempt in range(2):
                completed = False
                retry = False
                reused = False
                try:
                    reader, writer, _src_rate, reused = await self._ensure_connected()
                    await write_frame(writer, LIST_VOICES, b"")
                    frame_type, payload = await asyncio.wait_for(read_frame(reader), CONNECT_SEC)
                    if frame_type == ERROR:
                        return None
                    if frame_type != VOICES:
                        return None
                    data = json.loads(payload.decode("utf-8"))
                    if not isinstance(data, dict) or not isinstance(data.get("voices"), list):
                        return None
                    voices = [str(v) for v in data["voices"] if isinstance(v, str) and v.strip()]
                    completed = True
                    return {
                        "backend": str(data.get("backend") or "kokoro"),
                        "default": str(data.get("default") or ""),
                        "voices": voices,
                    }
                except (ConnectionError, asyncio.IncompleteReadError, OSError):
                    if reused and attempt == 0:
                        retry = True
                    else:
                        return None
                except (asyncio.TimeoutError, ValueError, RuntimeError):
                    return None
                finally:
                    if not completed:
                        await self._drop_connection()
                if not retry:
                    return None
        return None

    async def warm(self) -> None:
        """Send a best-effort WARM frame on the persistent connection to wake GPU clocks."""
        if self._conn_lock.locked():
            return
        active_voice = self._resolve_voice(None)
        async with self._conn_lock:
            try:
                reader, writer, _src_rate, _reused = await self._ensure_connected()
                await self._sync_voice(reader, writer, active_voice)
                await write_frame(writer, WARM, b"")
                frame_type, _payload = await asyncio.wait_for(read_frame(reader), CONNECT_SEC)
                if frame_type != DONE:
                    await self._drop_connection()
            except Exception:
                await self._drop_connection()

    async def stream(self, text: str, fmt: AudioFormat, *, voice: str | None = None) -> AsyncIterator[bytes]:
        """Yield PCM in ``fmt``. A failure is logged and ends the stream early."""
        self._last_error = None
        text = (text or "").strip()
        if not text:
            return
        active_voice = self._resolve_voice(voice)
        print(f"Sending text to Piper @ {self._host}:{self._port}")
        log_fields: dict[str, Any] = {"model": MODEL_ID}
        if active_voice:
            log_fields["voice"] = active_voice
        with data_log.timed(None, "tts", **log_fields) as logged:
            sent = 0
            try:
                async for chunk in self._speak(text, fmt, voice=active_voice):
                    if chunk:
                        sent += len(chunk)
                        yield chunk
            except Exception as exc:
                self._last_error = str(exc)
                logged["error"] = str(exc)
                print(f"TTS failed: {exc}")
            finally:
                logged["bytes"] = sent

    async def _speak(self, text: str, fmt: AudioFormat, *, voice: str = "") -> AsyncIterator[bytes]:
        """Send one TEXT utterance on the persistent connection, retrying once if an idle socket closed."""
        payload_bytes = text.encode("utf-8")
        async with self._conn_lock:
            for attempt in range(2):
                reader, writer, src_rate, reused = await self._ensure_connected()
                resampler = Pcm16Resampler(src_rate, fmt.sample_rate)
                got_audio = False
                completed = False
                retry = False
                try:
                    await self._sync_voice(reader, writer, voice)
                    await write_frame(writer, TEXT, payload_bytes)
                    while True:
                        frame_type, payload = await asyncio.wait_for(read_frame(reader), SYNTH_SEC)
                        if frame_type == AUDIO:
                            out = resampler.push(payload)
                            if out:
                                got_audio = True
                                yield out
                        elif frame_type == DONE:
                            tail = resampler.flush()
                            if tail:
                                got_audio = True
                                yield tail
                            if not got_audio:
                                print("TTS returned no audio data.")
                            completed = True
                            return
                        elif frame_type == ERROR:
                            message = payload.decode("utf-8", errors="replace") or "TTS error"
                            raise RuntimeError(message)
                        else:
                            raise RuntimeError(f"TTS protocol error ({frame_type})")
                except (ConnectionError, asyncio.IncompleteReadError, OSError):
                    if reused and not got_audio and attempt == 0:
                        retry = True
                    else:
                        raise
                finally:
                    if not completed:
                        await self._drop_connection()
                if not retry:
                    return

    async def stream_clauses(
        self,
        clauses: AsyncIterator[str],
        fmt: AudioFormat,
        *,
        voice: str | None = None,
    ) -> AsyncIterator[bytes]:
        """Stream incremental text clauses to TTS and yield resampled PCM in ``fmt`` as each clause finishes."""
        self._last_error = None
        first_clause = ""
        async for raw in clauses:
            cleaned = (raw or "").strip()
            if cleaned:
                first_clause = cleaned
                break
        if not first_clause:
            return

        active_voice = self._resolve_voice(voice)
        print(f"Streaming clauses to Piper @ {self._host}:{self._port}")
        log_fields: dict[str, Any] = {"model": MODEL_ID}
        if active_voice:
            log_fields["voice"] = active_voice
        with data_log.timed(None, "tts", **log_fields) as logged:
            sent = 0
            try:
                async for chunk in self._speak_clauses(first_clause, clauses, fmt, voice=active_voice):
                    if chunk:
                        sent += len(chunk)
                        yield chunk
            except Exception as exc:
                self._last_error = str(exc)
                logged["error"] = str(exc)
                print(f"TTS failed: {exc}")
            finally:
                logged["bytes"] = sent

    async def _speak_clauses(
        self,
        first_clause: str,
        rest_clauses: AsyncIterator[str],
        fmt: AudioFormat,
        *,
        voice: str = "",
    ) -> AsyncIterator[bytes]:
        """Send STREAM_TEXT frames concurrently while receiving and resampling AUDIO frames until DONE."""
        sent_clauses: list[bytes] = [first_clause.encode("utf-8")]
        flushed = False

        async with self._conn_lock:
            for attempt in range(2):
                reader, writer, src_rate, reused = await self._ensure_connected()
                resampler = Pcm16Resampler(src_rate, fmt.sample_rate)
                got_audio = False
                completed = False
                retry = False
                sender: asyncio.Task[None] | None = None

                async def _send_loop(w: asyncio.StreamWriter) -> None:
                    nonlocal flushed
                    for item in list(sent_clauses):
                        await write_frame(w, STREAM_TEXT, item)
                    if not flushed:
                        async for raw in rest_clauses:
                            cleaned = (raw or "").strip()
                            if cleaned:
                                encoded = cleaned.encode("utf-8")
                                sent_clauses.append(encoded)
                                await write_frame(w, STREAM_TEXT, encoded)
                        flushed = True
                    await write_frame(w, FLUSH, b"")

                try:
                    await self._sync_voice(reader, writer, voice)
                    sender = asyncio.create_task(_send_loop(writer))
                    while True:
                        frame_type, payload = await asyncio.wait_for(read_frame(reader), SYNTH_SEC)
                        if frame_type == AUDIO:
                            out = resampler.push(payload)
                            if out:
                                got_audio = True
                                yield out
                        elif frame_type == DONE:
                            await sender
                            tail = resampler.flush()
                            if tail:
                                got_audio = True
                                yield tail
                            if not got_audio:
                                print("TTS returned no audio data.")
                            completed = True
                            return
                        elif frame_type == ERROR:
                            message = payload.decode("utf-8", errors="replace") or "TTS error"
                            raise RuntimeError(message)
                        else:
                            raise RuntimeError(f"TTS protocol error ({frame_type})")
                except (ConnectionError, asyncio.IncompleteReadError, OSError):
                    if reused and not got_audio and attempt == 0:
                        retry = True
                    else:
                        raise
                finally:
                    if sender is not None and not sender.done():
                        sender.cancel()
                        try:
                            await sender
                        except (asyncio.CancelledError, Exception):
                            pass
                    elif sender is not None and not sender.cancelled():
                        sender.exception()
                    if not completed:
                        await self._drop_connection()
                if not retry:
                    return
