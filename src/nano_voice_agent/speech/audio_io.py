"""Pluggable `AudioSource` and `AudioSink` abstractions for WAV replay, local laptop mic/speaker, and optional HTTP streams."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
import io
from pathlib import Path
import socket
from typing import Any, Protocol
import wave

from nano_voice_agent.speech.audio import Pcm16Resampler, SAMPLE_RATE


class AudioSource(Protocol):
    """Asynchronous stream of 16 kHz mono signed 16-bit PCM audio frames."""

    sample_rate: int

    def frames(self) -> AsyncIterator[bytes]:
        """Yield raw s16le mono PCM byte chunks."""


class AudioSink(Protocol):
    """Asynchronous playback sink accepting streamed 16 kHz mono s16le PCM bytes."""

    async def play(self, chunks: AsyncIterator[bytes], *, volume: int = 50) -> int:
        """Consume streamed PCM chunks and return total bytes written."""

    async def duck(self) -> None:
        """Optionally duck active background media on wake word detection."""

    async def unduck(self) -> None:
        """Optionally restore ducked media volume at turn end."""


class NullAudioSink:
    """No-op sink used in headless tests and text-only simulator runs."""

    async def play(self, chunks: AsyncIterator[bytes], *, volume: int = 50) -> int:
        del volume
        total = 0
        async for chunk in chunks:
            total += len(chunk)
        return total

    async def duck(self) -> None:
        return None

    async def unduck(self) -> None:
        return None


class WavFileSource:
    """Deterministic `AudioSource` streaming 16 kHz mono s16le PCM frames from a WAV file."""

    sample_rate: int = SAMPLE_RATE

    def __init__(self, path: str | Path, *, chunk_ms: int = 32, realtime: bool = False) -> None:
        self.path = Path(path)
        self.chunk_ms = max(10, int(chunk_ms))
        self.realtime = realtime

    async def frames(self) -> AsyncIterator[bytes]:
        with wave.open(str(self.path), "rb") as wf:
            src_rate = wf.getframerate()
            channels = wf.getnchannels()
            width = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())

        if width != 2:
            raise ValueError(f"Expected 16-bit PCM WAV ({self.path}), got sample width {width}")
        if channels > 1:
            import numpy as np

            arr = np.frombuffer(raw, dtype=np.int16).reshape(-1, channels)
            raw = arr.mean(axis=1).astype(np.int16).tobytes()
        if src_rate != SAMPLE_RATE:
            resampler = Pcm16Resampler(src_rate, SAMPLE_RATE)
            raw = resampler.push(raw) + resampler.flush()

        step_bytes = int(SAMPLE_RATE * (self.chunk_ms / 1000.0)) * 2
        for offset in range(0, len(raw), step_bytes):
            yield raw[offset : offset + step_bytes]
            if self.realtime:
                await asyncio.sleep(self.chunk_ms / 1000.0)


class WavFileSink:
    """`AudioSink` capturing streamed 16 kHz s16le mono PCM output into a WAV file."""

    def __init__(self, path: str | Path, *, sample_rate: int = SAMPLE_RATE) -> None:
        self.path = Path(path)
        self.sample_rate = sample_rate

    async def play(self, chunks: AsyncIterator[bytes], *, volume: int = 50) -> int:
        del volume
        buf = io.BytesIO()
        async for chunk in chunks:
            buf.write(chunk)
        pcm = buf.getvalue()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(self.path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            wf.writeframes(pcm)
        return len(pcm)

    async def duck(self) -> None:
        return None

    async def unduck(self) -> None:
        return None


class SoundDeviceMicSource:
    """Optional live microphone capture using `sounddevice` (`pip install 'nano-voice-agent[mic]'`)."""

    sample_rate: int = SAMPLE_RATE

    def __init__(self, *, chunk_ms: int = 32, device: int | str | None = None) -> None:
        self.chunk_ms = max(10, int(chunk_ms))
        self.device = device
        self._stop = asyncio.Event()

    def stop(self) -> None:
        """Signal the live microphone capture stream to terminate cleanly."""
        self._stop.set()

    async def frames(self) -> AsyncIterator[bytes]:
        import sounddevice as sd

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=64)
        blocksize = int(SAMPLE_RATE * (self.chunk_ms / 1000.0))

        def _callback(indata: Any, frames_count: int, time_info: Any, status: Any) -> None:
            del frames_count, time_info, status
            data = bytes(indata)
            try:
                loop.call_soon_threadsafe(queue.put_nowait, data)
            except asyncio.QueueFull:
                pass

        with sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            blocksize=blocksize,
            dtype="int16",
            channels=1,
            device=self.device,
            callback=_callback,
        ):
            while not self._stop.is_set():
                try:
                    yield await asyncio.wait_for(queue.get(), timeout=0.25)
                except asyncio.TimeoutError:
                    continue


class SoundDeviceSpeakerSink:
    """Optional local speaker playback sink using `sounddevice` (`pip install 'nano-voice-agent[mic]'`)."""

    def __init__(self, *, sample_rate: int = SAMPLE_RATE, device: int | str | None = None) -> None:
        self.sample_rate = sample_rate
        self.device = device

    async def play(self, chunks: AsyncIterator[bytes], *, volume: int = 75) -> int:
        import numpy as np
        import sounddevice as sd

        gain = max(0.0, min(1.0, float(volume) / 100.0))
        pcm_parts: list[bytes] = []
        async for chunk in chunks:
            pcm_parts.append(chunk)
        raw = b"".join(pcm_parts)
        if not raw:
            return 0
        audio = (np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0) * gain
        await asyncio.to_thread(sd.play, audio, self.sample_rate, device=self.device, blocking=True)
        return len(raw)

    async def duck(self) -> None:
        return None

    async def unduck(self) -> None:
        return None


class HttpStreamSink:
    """Optional generic HTTP/1.0 streaming `POST /say?volume=<0-100>` PCM sink for LAN speaker daemons."""

    def __init__(self, host: str, port: int, *, connect_sec: float = 2.0) -> None:
        self.host = host
        self.port = int(port)
        self.connect_sec = connect_sec

    async def play(self, chunks: AsyncIterator[bytes], *, volume: int = 50) -> int:
        vol = max(0, min(100, int(volume)))
        reader, writer = await asyncio.wait_for(asyncio.open_connection(self.host, self.port), self.connect_sec)
        sock = writer.get_extra_info("socket")
        if sock is not None:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sent = 0
        try:
            writer.write(f"POST /say?volume={vol} HTTP/1.0\r\n\r\n".encode())
            await writer.drain()
            status = await asyncio.wait_for(reader.readline(), self.connect_sec)
            if b" 200 " not in status:
                raise RuntimeError(f"HTTP audio sink rejected stream: {status!r}")
            async for chunk in chunks:
                sent += len(chunk)
                writer.write(chunk)
                await writer.drain()
            writer.write_eof()
            await asyncio.wait_for(reader.read(), timeout=120.0)
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass
        return sent

    async def duck(self) -> None:
        return None

    async def unduck(self) -> None:
        return None
