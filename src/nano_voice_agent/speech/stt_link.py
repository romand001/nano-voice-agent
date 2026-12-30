'''
Harness edge for STT: transcript lines in, verdict out.

The STT server dials the speaker satellite and scores the microphone itself.
This process only hears text, on 127.0.0.1, in the lines of
``protocols/stt_lines.py``.
'''

from __future__ import annotations

import asyncio
import socket
from collections.abc import AsyncIterator, Sequence
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from nano_voice_agent.runtime.execution import speech_stream_context
from nano_voice_agent.observability import data_log
from nano_voice_agent.observability.console import BOLD, CYAN, GRAY, paint
from nano_voice_agent.speech.protocols import stt_lines as lines
from nano_voice_agent.speech.protocols.stt_lines import AudioReport, Verdict, WakeInfo
from nano_voice_agent.speech.protocols.kokoro_frames import MODEL_ID as TTS_MODEL_ID
from nano_voice_agent.settings import phrases
from nano_voice_agent.settings.harness import snapshot
from nano_voice_agent.speech.audio import WIRE_FORMAT
from nano_voice_agent.speech.turn_detection import SegmentDecision, UtteranceSegmenter

if TYPE_CHECKING:
    from nano_voice_agent.speech.runtime import Runtime
    from nano_voice_agent.speech.streaming import StreamingCommandSession

# Tighten trailing hold once a mid-utterance reply has already been produced without cutting off clause 2.
_REPLY_TIGHTENED_HOLD_SEC = 0.35


async def _first_and_rest(stream: AsyncIterator[bytes]) -> tuple[bytes | None, AsyncIterator[bytes]]:
    """Pull the first non-empty PCM chunk from ``stream`` and return ``(first, stream)``."""
    async for chunk in stream:
        if chunk:
            return chunk, stream
    return None, stream


async def _prepend_audio(first: bytes, rest: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    """Yield ``first`` followed by all remaining non-empty chunks from ``rest``."""
    yield first
    async for chunk in rest:
        if chunk:
            yield chunk


async def _empty_audio() -> AsyncIterator[bytes]:
    """Empty async audio stream used to cleanly close an opened TV reply on TTS failure."""
    if False:
        yield b''


async def _iter_queued_clauses(
    prior: Sequence[str],
    first: str,
    queue: asyncio.Queue[str | None],
) -> AsyncIterator[str]:
    """Yield any prior deterministic replies, the peeked first clause, and queued LLM clauses until ``None``."""
    for text in prior:
        if text.strip():
            yield text
    if first.strip():
        yield first
    while True:
        item = await queue.get()
        if item is None:
            return
        if item.strip():
            yield item


async def _close_async_iter(stream: AsyncIterator[bytes]) -> None:
    """Close an async iterator cleanly if it exposes ``aclose()``."""
    aclose = getattr(stream, 'aclose', None)
    if callable(aclose):
        await aclose()


class SttLink:
    '''
    The harness side of the STT line protocol. The only code here that touches the socket.
    '''

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self._reader = reader
        self._writer = writer
        # Disable Nagle so small settings and verdict lines leave immediately.
        sock = writer.get_extra_info('socket')
        if sock is not None:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    async def read_wake_info(self) -> WakeInfo:
        '''
        The wake-word score and optional metadata that started this turn.
        '''
        return lines.parse_wake_info(await self._read_line())

    async def send_settings(
        self,
        *,
        vad_threshold: float | None = None,
        wake_debug_log: bool | None = None,
    ) -> None:
        await self._write_line(
            lines.settings(
                vad_threshold=vad_threshold,
                wake_debug_log=wake_debug_log,
            )
        )

    async def next_event(self) -> Any:
        '''
        The next STT event: AudioReport, VadReport, or None when the speaker went quiet.
        '''
        line = await self._read_line()
        if lines.is_vad(line):
            return lines.parse_vad(line)
        return lines.parse_report(line)

    async def send_verdict(self, verdict: Verdict) -> None:
        await self._write_line(verdict)

    async def read_clip_info(self) -> tuple[bytes, dict[str, Any]]:
        '''
        The captured utterance and clip metadata the STT server sends after the verdict.
        '''
        # STT may report once more before it reads the verdict
        line = await self._read_line()
        while lines.is_report(line):
            line = await self._read_line()

        # p <nbytes> [json], then the raw clip
        header = lines.parse_clip(line)
        return await self._reader.readexactly(header.nbytes), header.meta

    async def aclose(self) -> None:
        if self._writer.is_closing():
            return
        self._writer.close()
        try:
            await self._writer.wait_closed()
        except OSError:
            pass

    async def _read_line(self) -> str:
        raw = await self._reader.readline()
        if not raw:
            raise ConnectionError('STT server closed')
        return raw.decode('utf-8', errors='replace').rstrip('\r\n')

    async def _write_line(self, line: str) -> None:
        self._writer.write(f'{line}\n'.encode())
        await self._writer.drain()


class Turn:
    '''
    One wake word: follow the STT transcript to a verdict, then act on it.
    '''

    LOG_MESSAGE: dict[Verdict, str] = {
        'reject': 'Wake word not in the transcript ({duration:.2f}s); rejecting',
        'drop': 'Dropping utterance with no command ({duration:.2f}s)',
    }

    def __init__(self, link: SttLink, runtime: Runtime):
        self._link = link
        self._runtime = runtime

    async def run(self) -> None:
        # settings apply to this turn; the STT server applies VAD/debug changes from its next wake
        settings = snapshot()
        wake = await self._link.read_wake_info()
        notes: dict[str, Any] = {'wake_score': wake.score, 'settings': asdict(settings)}
        models: dict[str, Any] = {'tts': TTS_MODEL_ID}
        if 'stt_model' in wake.meta:
            models['stt'] = wake.meta['stt_model']
        if 'wake_model' in wake.meta:
            models['wake'] = wake.meta['wake_model']
        active_models_fn = getattr(self._runtime._harness, 'active_models_info', None)
        if callable(active_models_fn):
            models.update(active_models_fn())
        notes['models'] = models
        if 'pre_roll_bytes' in wake.meta:
            notes['pre_roll_bytes'] = wake.meta['pre_roll_bytes']
        if catalog_hash := getattr(self._runtime._harness, 'catalog_hash', None):
            notes['catalog'] = catalog_hash
        if phrases_hash := phrases.snapshot_hash():
            notes['phrases'] = phrases_hash
        data_log.note(**notes)
        await self._link.send_settings(
            vad_threshold=settings.vad_threshold,
            wake_debug_log=settings.wake_debug_log,
        )

        # Warm TTS GPU clocks and wake TV Wi-Fi in the background while the user is still speaking.
        on_wake = getattr(self._runtime, 'on_wake', None)
        if callable(on_wake):
            on_wake()

        clause_queue: asyncio.Queue[str | None] = asyncio.Queue()
        with speech_stream_context(clause_queue):
            session = self._runtime.start_streaming()
            try:
                # follow the transcript until the segmenter rules
                decision, stt_updates = await self._segment(
                    UtteranceSegmenter(settings, WIRE_FORMAT.bytes_per_sec),
                    session,
                )
                if not decision.finished:
                    print('STT left before the utterance ended')
                    data_log.note(verdict='left', transcript=decision.transcript, scored_bytes=decision.nbytes, stt_updates=stt_updates)
                    return
                data_log.note(verdict=decision.verdict, transcript=decision.transcript, scored_bytes=decision.nbytes, stt_updates=stt_updates)
                if session is not None and decision.verdict != 'end':
                    await session.cancel()

                # stop STT scoring and take the clip; a lost clip still runs the turn
                clip_meta: dict[str, Any] = {}
                try:
                    await self._link.send_verdict(decision.verdict)
                    pcm, clip_meta = await self._link.read_clip_info()
                except (ConnectionError, asyncio.IncompleteReadError, ValueError) as e:
                    print(f'STT stream error: {e}')
                    data_log.event('clip_error', error=str(e))
                    pcm = b''
                clip_notes: dict[str, Any] = {'audio_bytes': len(pcm)}
                flushed = clip_meta.get('final_transcript')
                if 'final_transcript' in clip_meta:
                    clip_notes['final_transcript'] = flushed
                data_log.note(**clip_notes)
                data_log.audio(pcm, WIRE_FORMAT)
                # Prefer the STT server's flushed final transcript when available so trailing lookahead words are not lost.
                transcript = flushed if isinstance(flushed, str) and flushed.strip() else decision.transcript
                await self._act(decision, pcm, session, transcript=transcript, clause_queue=clause_queue)
            finally:
                if session is not None:
                    await session.cancel()
                on_turn_end = getattr(self._runtime, 'on_turn_end', None)
                if callable(on_turn_end):
                    await on_turn_end()

    async def _segment(
        self,
        segmenter: UtteranceSegmenter,
        session: StreamingCommandSession | None = None,
    ) -> tuple[SegmentDecision, list[dict[str, Any]]]:
        """Follow STT audio/VAD events and streaming session transitions until the turn ends."""
        # STT reports a running total; the segmenter wants the new bytes
        scored = 0
        last_text: str | None = None
        updates: list[dict[str, Any]] = []
        event_task: asyncio.Task[Any] | None = None
        state_task: asyncio.Task[bool] | None = None
        try:
            while True:
                if event_task is None:
                    event_task = asyncio.create_task(self._link.next_event())
                wait_set: set[asyncio.Task[Any]] = {event_task}
                if session is not None:
                    if state_task is None:
                        state_task = asyncio.create_task(session.state_changed.wait())
                    wait_set.add(state_task)

                done, _ = await asyncio.wait(wait_set, return_when=asyncio.FIRST_COMPLETED)

                # React immediately to mid-utterance drop/halt or semantic hold-mode transitions.
                if state_task is not None and state_task in done:
                    state_task.result()
                    state_task = None
                    assert session is not None
                    session.state_changed.clear()
                    if session.dropped or session.halted:
                        decision = segmenter.finish()
                        if decision.finished:
                            return decision, updates
                    else:
                        reply_hold = _REPLY_TIGHTENED_HOLD_SEC if session.has_reply else None
                        decision = segmenter.set_hold_mode(session.hold_mode, reply_hold_sec=reply_hold)
                        if decision.finished:
                            return decision, updates

                if event_task in done:
                    event = event_task.result()
                    event_task = None
                    if event is None:
                        updates.append({'t_ms': data_log.elapsed_ms(), 'idle': True})
                        decision = segmenter.finish()
                        if decision.finished:
                            print('Speaker went quiet; ending utterance')
                    elif isinstance(event, AudioReport):
                        changed = event.text != last_text
                        if changed:
                            t_ms = data_log.elapsed_ms()
                            updates.append({'t_ms': t_ms, 'nbytes': event.nbytes, 'text': event.text})
                            last_text = event.text
                            if event.text.strip():
                                stamp = f'[+{t_ms / 1000:.2f}s] ' if t_ms is not None else ''
                                print(f'{paint(stamp, GRAY)}{paint("STT:", BOLD, CYAN)} {paint(event.text, CYAN)}')
                        segmenter.note_transcript(event.text)
                        if changed and session is not None and segmenter.wake_seen:
                            session.push(event.text)
                            reply_hold = _REPLY_TIGHTENED_HOLD_SEC if session.has_reply else None
                            segmenter.set_hold_mode(session.hold_mode, reply_hold_sec=reply_hold)
                        decision = segmenter.advance(event.nbytes - scored)
                        scored = max(scored, event.nbytes)
                    else:
                        decision = segmenter.note_vad(event.nbytes, event.is_speech)
                        scored = max(scored, event.nbytes)
                    if decision.finished:
                        return decision, updates
        except (ConnectionError, asyncio.IncompleteReadError, ValueError) as e:
            print(f'STT stream error: {e}')
            return segmenter.finish(), updates
        finally:
            for task in (event_task, state_task):
                if task is None:
                    continue
                if not task.done():
                    task.cancel()
                    try:
                        await task
                    except (asyncio.CancelledError, ConnectionError, asyncio.IncompleteReadError, ValueError):
                        pass
                elif not task.cancelled():
                    task.exception()

    async def _speak_stream(self, label_text: str, audio_stream: AsyncIterator[bytes]) -> None:
        """Close the STT link, overlap opening the TV with fetching the first PCM chunk, and play on TV."""
        try:
            # Close the STT link as soon as reply handling starts so the satellite turns off its LED ring.
            await self._link.aclose()
            tv, (first_chunk, rest) = await asyncio.gather(
                self._runtime.open_tv(label_text),
                _first_and_rest(audio_stream),
            )
            if tv is not None:
                data_log.note(reply_output=getattr(tv, 'output_name', 'tv'))
                await tv.play(_prepend_audio(first_chunk, rest) if first_chunk is not None else _empty_audio())
                return
            data_log.note(reply_output='none')
            print('TV unavailable; dropping spoken reply')
        finally:
            await _close_async_iter(audio_stream)

    async def _act(
        self,
        decision: SegmentDecision,
        pcm: bytes,
        session: StreamingCommandSession | None,
        *,
        transcript: str,
        clause_queue: asyncio.Queue[str | None],
    ) -> None:
        """Finish running the command and stream any spoken reply (overlapping TV open with TTS)."""
        # rejected and dropped turns are only logged
        if decision.verdict != 'end':
            duration = decision.nbytes / WIRE_FORMAT.bytes_per_sec
            print(self.LOG_MESSAGE[decision.verdict].format(duration=duration))
            return

        # feed the command to the harness and speak its reply
        print(f'Utterance captured: {len(pcm) / WIRE_FORMAT.bytes_per_sec:.2f}s')
        try:
            # Preserve any prior deterministic mid-stream replies if a later clause streams from the LLM.
            prior_replies = tuple(session.replies) if (session is not None and clause_queue.empty()) else ()

            async def _run_respond() -> str:
                try:
                    if session is not None:
                        return await self._runtime.finish_streaming(session, transcript)
                    return await self._runtime.respond(transcript)
                finally:
                    clause_queue.put_nowait(None)

            respond_task = asyncio.create_task(_run_respond())
            try:
                first_clause = await clause_queue.get()
                if first_clause is not None:
                    # Case 1: Streaming LLM clause arrived — overlap TV open with incremental clause TTS.
                    clauses = _iter_queued_clauses(prior_replies, first_clause, clause_queue)
                    await self._speak_stream(first_clause, self._runtime.speak_clauses(clauses))
                    await respond_task
                else:
                    # Case 2: Deterministic non-LLM reply — overlap TV open with first-chunk TTS synthesis.
                    reply = await respond_task
                    if reply.strip():
                        await self._speak_stream(reply, self._runtime.speak(reply))
            finally:
                if not respond_task.done():
                    respond_task.cancel()
                    try:
                        await respond_task
                    except (asyncio.CancelledError, Exception):
                        pass
                elif not respond_task.cancelled():
                    respond_task.exception()
        except Exception as e:
            print(f'Turn failed: {e}')
            data_log.note(error=repr(e))
