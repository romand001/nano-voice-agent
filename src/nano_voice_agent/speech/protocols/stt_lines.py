'''
Lines between the STT server and the harness, on 127.0.0.1.

Shared by ``speech/stt_link.py`` and ``services/stt/stt_server.py``:

    w <wake_score> [json]             stt -> harness, once, on connect
    s <json>                          harness -> stt, once, for next wake / STT turn
    a <bytes_scored_so_far> <text>    stt -> harness, many, unanswered
    v <bytes_scored_so_far> <0|1>     stt -> harness, many, unanswered (VAD speech flag)
    idle                              stt -> harness, speaker went quiet
    end | reject | drop               harness -> stt, once
    p <nbytes>\\n<raw pcm>             stt -> harness, once

The STT server may send a few more ``a``/``idle`` lines before it reads the
verdict; the harness skips them before ``p``. After ``p`` the harness runs the
command (speaking any reply on the TV speakers) and closes the socket, which
tells the STT server to end the satellite turn.
'''

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal, TypeAlias, cast, get_args

Verdict: TypeAlias = Literal['end', 'reject', 'drop']

IDLE = 'idle'


@dataclass(frozen=True)
class AudioReport:
    '''
    One `a` line: bytes the STT server has scored so far and the text for them.
    '''
    nbytes: int
    text: str


@dataclass(frozen=True)
class VadReport:
    '''
    One `v` line: bytes scored so far and whether Silero VAD detects speech.
    '''
    nbytes: int
    is_speech: bool


@dataclass(frozen=True)
class WakeInfo:
    '''
    One `w` line: the wake score and optional JSON metadata (pre-roll length, speech model IDs).
    '''
    score: float
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SttSettings:
    '''
    One `s` line: optional STT settings (VAD threshold, wake debug flag).
    '''
    vad_threshold: float | None = None
    wake_debug_log: bool | None = None


@dataclass(frozen=True)
class ClipHeader:
    '''
    One `p` line: raw clip length and optional JSON metadata (such as the STT server's flushed final transcript).
    '''
    nbytes: int
    meta: dict[str, Any] = field(default_factory=dict)


def _format_meta(meta: dict[str, Any] | None) -> str:
    if not meta:
        return ''
    return ' ' + json.dumps(meta, separators=(',', ':'), ensure_ascii=False)


def _parse_meta(raw: str, label: str) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except ValueError as err:
        raise ValueError(f'expected JSON metadata in {label}, got {raw!r}') from err
    if not isinstance(parsed, dict):
        raise ValueError(f'expected a JSON object in {label}, got {raw!r}')
    return parsed


def wake(score: float, meta: dict[str, Any] | None = None) -> str:
    return f'w {score:.3f}{_format_meta(meta)}'


def settings(
    *,
    vad_threshold: float | None = None,
    wake_debug_log: bool | None = None,
) -> str:
    meta: dict[str, Any] = {}
    if vad_threshold is not None:
        meta['vad_threshold'] = vad_threshold
    if wake_debug_log is not None:
        meta['wake_debug_log'] = wake_debug_log
    return f's {json.dumps(meta, separators=(",", ":"), ensure_ascii=False)}'


def report(nbytes: int, text: str) -> str:
    return f'a {nbytes} {text}'.rstrip()


def vad(nbytes: int, is_speech: bool) -> str:
    return f'v {nbytes} {1 if is_speech else 0}'


def clip_header(nbytes: int, meta: dict[str, Any] | None = None) -> str:
    return f'p {nbytes}{_format_meta(meta)}'


def is_vad(line: str) -> bool:
    return line.startswith('v ')


def is_report(line: str) -> bool:
    return line == IDLE or line.startswith('a ') or line.startswith('v ')


def parse_wake_info(line: str) -> WakeInfo:
    verb, _, rest = line.partition(' ')
    score, _, meta = rest.partition(' ')
    if verb != 'w' or not score:
        raise ValueError(f'expected the wake score, got {line!r}')
    return WakeInfo(float(score), _parse_meta(meta, 'wake line'))


def parse_settings_info(line: str) -> SttSettings:
    verb, _, meta_raw = line.partition(' ')
    if verb != 's' or not meta_raw:
        raise ValueError(f'expected settings, got {line!r}')
    meta = _parse_meta(meta_raw, 'settings line')
    vad_threshold = meta.get('vad_threshold')
    if vad_threshold is not None:
        if isinstance(vad_threshold, bool) or not isinstance(vad_threshold, (int, float)):
            raise ValueError(f'expected numeric vad_threshold, got {vad_threshold!r}')
        vad_threshold = float(vad_threshold)
    wake_debug_log = meta.get('wake_debug_log')
    if wake_debug_log is not None and not isinstance(wake_debug_log, bool):
        raise ValueError(f'expected boolean wake_debug_log, got {wake_debug_log!r}')
    return SttSettings(vad_threshold=vad_threshold, wake_debug_log=wake_debug_log)


def parse_report(line: str) -> AudioReport | None:
    '''
    None means the speaker went quiet.
    '''
    if line == IDLE:
        return None
    verb, _, rest = line.partition(' ')
    nbytes, _, text = rest.partition(' ')
    if verb != 'a' or not nbytes.isdigit():
        raise ValueError(f'expected an audio line, got {line!r}')
    return AudioReport(int(nbytes), text)


def parse_vad(line: str) -> VadReport:
    """Parse one `v <nbytes> <0|1>` VAD line."""
    parts = line.split(' ')
    if len(parts) != 3 or parts[0] != 'v' or not parts[1].isdigit() or parts[2] not in ('0', '1'):
        raise ValueError(f'expected a VAD line, got {line!r}')
    return VadReport(int(parts[1]), parts[2] == '1')


def parse_verdict(line: str) -> Verdict:
    if line not in get_args(Verdict):
        raise ValueError(f'expected end, reject, or drop, got {line!r}')
    return cast(Verdict, line)


def parse_clip(line: str) -> ClipHeader:
    verb, _, rest = line.partition(' ')
    nbytes, _, meta = rest.partition(' ')
    if verb != 'p' or not nbytes.isdigit():
        raise ValueError(f'expected captured audio, got {line!r}')
    return ClipHeader(int(nbytes), _parse_meta(meta, 'clip header'))
