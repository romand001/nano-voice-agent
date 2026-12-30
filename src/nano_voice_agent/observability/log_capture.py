"""Copy stdout and stderr into voice-harness.log, which the dashboard tails, and into the current turn's record.

Rotation keeps about 2 MB, which matches "around 2 MB" in the service log the page is meant to show.
"""

from __future__ import annotations

import os
import sys
import threading
from collections.abc import Callable
from pathlib import Path

from nano_voice_agent.observability import data_log

LOG_PATH = Path(__file__).resolve().parent.parent / "voice-harness.log"
BACKUP = LOG_PATH.with_suffix(".log.1")
MAX_BYTES = 2 * 1024 * 1024
_READ_LIMIT = 200_000

_lock = threading.Lock()
_listeners_lock = threading.Lock()
_listeners: set[Callable[[], None]] = set()
_file = None
_tracked_file = None
_size = 0
_EXTRA_CRLF = 1 if os.linesep == "\r\n" else 0


def add_listener(callback: Callable[[], None]) -> None:
    """Register a thread-safe wakeup callback invoked whenever console output is written or cleared."""
    with _listeners_lock:
        _listeners.add(callback)


def remove_listener(callback: Callable[[], None]) -> None:
    """Unregister a previously added console wakeup callback."""
    with _listeners_lock:
        _listeners.discard(callback)


def _notify_listeners() -> None:
    with _listeners_lock:
        callbacks = tuple(_listeners)
    for cb in callbacks:
        try:
            cb()
        except Exception:
            pass


class _Tee:
    def __init__(self, stream):
        self._stream = stream

    def write(self, text: str) -> int:
        self._stream.write(text)
        # Flush the console stream only on line boundaries instead of every partial chunk.
        if "\n" in text:
            self._stream.flush()
        _append(text)
        data_log.output(text)
        return len(text)

    def flush(self) -> None:
        self._stream.flush()
        with _lock:
            if _file is not None and not _file.closed:
                _file.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


def install() -> None:
    global _file, _tracked_file, _size
    _file = _open()
    _tracked_file = _file
    _size = os.fstat(_file.fileno()).st_size
    sys.stdout = _Tee(sys.stdout)
    sys.stderr = _Tee(sys.stderr)


def clear() -> None:
    """Empty the log the dashboard is tailing. The open file appends, so later lines start it again."""
    global _size
    with _lock:
        LOG_PATH.write_text("", encoding="utf-8")
        BACKUP.unlink(missing_ok=True)
        _size = 0
    _notify_listeners()


def read_since(offset: int, limit: int = _READ_LIMIT) -> dict:
    """Return log bytes after `offset`. `reset` means the file was rotated."""
    offset = max(offset, 0)
    with _lock:
        if not LOG_PATH.is_file():
            return {"text": "", "next": 0, "reset": False}
        reset = offset > LOG_PATH.stat().st_size
        if reset:
            offset = 0
        with LOG_PATH.open("rb") as handle:
            handle.seek(offset)
            data = handle.read(limit)
    if len(data) == limit and b"\n" in data:
        data = data[: data.rfind(b"\n") + 1]
    return {"text": data.decode("utf-8", errors="replace"), "next": offset + len(data), "reset": reset}


def _open():
    return LOG_PATH.open("a", encoding="utf-8", errors="replace")


def _encoded_size(text: str) -> int:
    """Compute the on-disk byte length written for `text` in text mode."""
    byte_len = len(text.encode("utf-8", errors="replace"))
    if _EXTRA_CRLF and "\n" in text:
        byte_len += text.count("\n")
    return byte_len


def _append(text: str) -> None:
    """Append `text` synchronously to `LOG_PATH`, rotating via in-memory byte tracking."""
    global _file, _tracked_file, _size
    written = _encoded_size(text)
    with _lock:
        # Sync `_size` once whenever a fresh file handle is attached (e.g. startup or test monkeypatch).
        if _file is not _tracked_file:
            _size = os.fstat(_file.fileno()).st_size
            _tracked_file = _file
        if _size + written >= MAX_BYTES:
            _file.close()
            LOG_PATH.replace(BACKUP)
            _file = _open()
            _tracked_file = _file
            _size = 0
        _file.write(text)
        _file.flush()
        _size += written
    _notify_listeners()
