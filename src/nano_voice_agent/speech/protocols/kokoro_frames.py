"""Wire frames between the Kokoro-82M TTS client and server.

Shared by ``speech/tts/kokoro_client.py`` and ``speech/tts/kokoro_server.py``. A TCP
connection may be reused across multiple utterances and incremental clause
streams. Wire format (big-endian):

    uint8 type, uint32 length, payload

Client types: HELLO=1, TEXT=2, STREAM_TEXT=9, FLUSH=10, WARM=11,
SET_VOICE=12, LIST_VOICES=13.
Server types: READY=5, AUDIO=6, DONE=7, ERROR=8, VOICES=14.
HELLO carries the UTF-8 model id.
READY is the big-endian native sample rate of the AUDIO frames.
SET_VOICE carries a UTF-8 voice name (empty resets to the server default) and
is answered with DONE or ERROR.
LIST_VOICES carries an empty payload and is answered with VOICES containing
UTF-8 JSON: {"backend": str, "default": str, "voices": list[str]}.
"""

from __future__ import annotations

import asyncio
import struct

HELLO = 1
TEXT = 2
READY = 5
AUDIO = 6
DONE = 7
ERROR = 8
STREAM_TEXT = 9
FLUSH = 10
WARM = 11
SET_VOICE = 12
LIST_VOICES = 13
VOICES = 14

# Wire-protocol model identifier for the local Kokoro-82M TTS handshake.
MODEL_ID = "kokoro-82m"
TTS_VOICE_DEFAULT = "bm_george"
ENGLISH_KOKORO_PREFIXES: tuple[str, ...] = ("af_", "am_", "bf_", "bm_")
ENGLISH_KOKORO_VOICES: tuple[str, ...] = (
    "af_alloy",
    "af_aoede",
    "af_bella",
    "af_heart",
    "af_jessica",
    "af_kore",
    "af_nicole",
    "af_nova",
    "af_river",
    "af_sarah",
    "af_sky",
    "am_adam",
    "am_echo",
    "am_eric",
    "am_fenrir",
    "am_liam",
    "am_michael",
    "am_onyx",
    "am_puck",
    "am_santa",
    "bf_alice",
    "bf_emma",
    "bf_isabella",
    "bf_lily",
    "bm_daniel",
    "bm_fable",
    "bm_george",
    "bm_lewis",
)
MAX_FRAME = 2 * 1024 * 1024
HEADER = struct.Struct("!BI")


async def read_frame(reader: asyncio.StreamReader) -> tuple[int, bytes]:
    header = await reader.readexactly(HEADER.size)
    frame_type, length = HEADER.unpack(header)
    if length > MAX_FRAME:
        raise ValueError(f"frame length {length} exceeds {MAX_FRAME}")
    if length == 0:
        return frame_type, b""
    return frame_type, await reader.readexactly(length)


async def write_frame(writer: asyncio.StreamWriter, frame_type: int, payload: bytes) -> None:
    writer.write(HEADER.pack(frame_type, len(payload)) + payload)
    await writer.drain()
