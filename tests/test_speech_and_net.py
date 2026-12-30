"""Tests for network peer allowlist, spoken-number ITN, AudioSource/AudioSink WAV round-trip, and Kokoro wire frames."""

from __future__ import annotations

import asyncio
from pathlib import Path
import struct
import wave

import pytest

from nano_voice_agent.net import peer_allowed
from nano_voice_agent.speech.audio_io import NullAudioSink, WavFileSink, WavFileSource
from nano_voice_agent.speech.chime import chime_pcm
from nano_voice_agent.speech.protocols import kokoro_frames
from nano_voice_agent.speech.stt.itn import normalize_spoken_numbers


def test_peer_allowed_loopback_and_lan_defaults() -> None:
    assert peer_allowed("127.0.0.1")
    assert peer_allowed("::1")
    assert peer_allowed("10.0.0.5")
    assert peer_allowed("192.168.1.42")
    assert not peer_allowed("8.8.8.8")
    assert peer_allowed("203.0.113.10", allowed=["203.0.113.0/24"])
    assert not peer_allowed("127.0.0.1", allowed=["203.0.113.10"])


def test_spoken_number_itn() -> None:
    assert "50%" in normalize_spoken_numbers("set kitchen lights to fifty percent")
    assert "4000" in normalize_spoken_numbers("set lamp to four thousand kelvin")
    assert "6:09" in normalize_spoken_numbers("set an alarm for six oh nine pm").lower()


def test_wav_source_sink_roundtrip_and_chime(tmp_path: Path) -> None:
    async def _run() -> None:
        pcm = chime_pcm()
        assert len(pcm) > 16000

        src_wav = tmp_path / "input_24k.wav"
        with wave.open(str(src_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(struct.pack("<h", 1000) * 2400)

        out_wav = tmp_path / "output_16k.wav"
        source = WavFileSource(src_wav, chunk_ms=20, realtime=False)
        sink = WavFileSink(out_wav)
        written = await sink.play(source.frames())
        assert written > 0
        assert out_wav.is_file()
        with wave.open(str(out_wav), "rb") as wf:
            assert wf.getframerate() == 16000
            assert wf.getnchannels() == 1

        null_sink = NullAudioSink()
        assert await null_sink.play(WavFileSource(out_wav).frames()) == written

    asyncio.run(_run())


def test_kokoro_wire_frame_roundtrip() -> None:
    async def _run() -> None:
        assert kokoro_frames.MODEL_ID == "kokoro-82m"
        reader = asyncio.StreamReader()
        header = struct.pack("!BI", kokoro_frames.HELLO, len(b"kokoro-82m")) + b"kokoro-82m"
        reader.feed_data(header)
        reader.feed_eof()
        kind, payload = await kokoro_frames.read_frame(reader)
        assert kind == kokoro_frames.HELLO
        assert payload == b"kokoro-82m"

    asyncio.run(_run())
