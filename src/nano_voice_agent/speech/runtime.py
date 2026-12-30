"""High-level streaming voice runtime coordinating AudioSink, KokoroTTS, Timers, and the active NLU harness."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
import contextlib
from typing import Any

from nano_voice_agent.config import AppConfig, load_config
from nano_voice_agent.runtime.agentic.harness import AgenticHarness
from nano_voice_agent.runtime.base import StreamingHarnessBase
from nano_voice_agent.runtime.execution import speech_stream_context
from nano_voice_agent.runtime.ha_adapter import HACatalog, HATools
from nano_voice_agent.runtime.cascade.harness import CascadeHarness
from nano_voice_agent.speech.audio import SAMPLE_RATE, WIRE_FORMAT
from nano_voice_agent.speech.audio_io import AudioSink, NullAudioSink
from nano_voice_agent.speech.chime import chime_pcm
from nano_voice_agent.speech.tts.kokoro_client import KokoroTTS


class VoiceHarness:
    """Binds a streaming NLU harness to Kokoro-82M TTS and a pluggable `AudioSink`."""

    def __init__(
        self,
        harness: StreamingHarnessBase,
        tts: KokoroTTS | None = None,
        sink: AudioSink | None = None,
        *,
        reply_volume: int = 50,
    ) -> None:
        self.harness = harness
        self.tts = tts
        self.sink: AudioSink = sink if sink is not None else NullAudioSink()
        self.reply_volume = reply_volume
        if hasattr(harness, "timers"):
            harness.timers.on_fire = self._on_timer_fire

    async def on_wake(self) -> None:
        """Duck active background playback and warm Kokoro TTS on wake detection."""
        await self.sink.duck()
        if self.tts is not None:
            with contextlib.suppress(Exception):
                await self.tts.warm()

    async def on_turn_end(self) -> None:
        """Restore ducked playback at the end of a voice turn."""
        await self.sink.unduck()

    async def speak(self, text: str) -> int:
        """Synthesize `text` via KokoroTTS and stream 16 kHz PCM into the active `AudioSink`."""
        cleaned = (text or "").strip()
        if not cleaned or self.tts is None:
            return 0
        chunks = self.tts.synthesize(cleaned, fmt=WIRE_FORMAT)
        return await self.sink.play(chunks, volume=self.reply_volume)

    async def run_text_turn(self, command: str) -> str:
        """Execute a complete text utterance and stream any spoken reply through TTS."""
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        with speech_stream_context(queue):
            result = await self.harness.run(command)
        if result.reply and self.tts is not None:
            await self.speak(result.reply)
        return result.reply

    async def _on_timer_fire(self, label: str) -> None:
        """Play the in-memory synthesized timer chime (and optional spoken label) when a timer fires."""
        pcm = chime_pcm()

        async def _chime_chunks() -> AsyncIterator[bytes]:
            yield pcm

        await self.sink.play(_chime_chunks(), volume=self.reply_volume)
        if label and self.tts is not None:
            await self.speak(f"Your {label} timer is done.")

    async def aclose(self) -> None:
        """Close underlying TTS, LLM, and Home Assistant connections."""
        if self.tts is not None:
            await self.tts.aclose()
        if hasattr(self.harness, "aclose"):
            await self.harness.aclose()


class Runtime:
    """Factory wiring `AppConfig` into either a live Home Assistant or simulator `VoiceHarness`."""

    @classmethod
    async def create(
        cls,
        config: AppConfig | None = None,
        *,
        sink: AudioSink | None = None,
        enable_tts: bool = False,
    ) -> VoiceHarness:
        cfg = config if config is not None else load_config(require_ha=True)
        ha_tools = HATools(config=cfg)
        catalog = await HACatalog.load(ha_tools)
        if cfg.harness_mode == "cascade":
            harness: StreamingHarnessBase = CascadeHarness(config=cfg, ha_tools=ha_tools, hacatalog=catalog)
        else:
            harness = AgenticHarness(config=cfg, ha_tools=ha_tools, hacatalog=catalog)
        tts = KokoroTTS(cfg.tts_host, cfg.tts_port) if enable_tts else None
        return VoiceHarness(harness, tts=tts, sink=sink)
