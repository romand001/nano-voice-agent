"""Durable log of every voice turn on disk, one JSON line per turn and one file per day.

    ~/harness-logs/2026-11-17.jsonl              one record per turn, in the order the turns ended
    ~/harness-logs/2026-11-17/<id>.wav           the turn's microphone clip
    ~/harness-logs/versions/<source>.tar.gz      the harness source a record's `harness.source` names
    ~/harness-logs/catalogs/<hash>.json          the Home Assistant catalog a record's `catalog` names
    ~/harness-logs/phrases/<hash>.json           the active phrases a record's `phrases` names

A record holds `schema`, the harness version, the turn's input and reply, and `events`: what the turn did, in
order, each an object with a `type`. Readers ignore fields and event types they don't know, so new ones are added
without bumping `schema`; it changes only when a field changes meaning or goes away.

`page` reads the records back, newest first, for the dashboard's Logs tab, and `delete` removes one.
"""

from __future__ import annotations

import atexit
import contextvars
import functools
import hashlib
import io
import json
import os
import queue
import secrets
import subprocess
import tarfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from nano_voice_agent.speech.audio import AudioFormat, pcm_to_wav

SCHEMA = 1
ROOT = Path.home() / 'harness-logs'
SOURCE_DIR = Path(__file__).resolve().parent.parent
SOURCE_SUFFIXES = {'.py', '.md', '.json', '.txt', '.html'}
# held while a day file is appended to or rewritten, so a delete can't drop a turn written meanwhile
_day_lock = threading.Lock()
_write_queue: queue.Queue[tuple[TurnRecord, int, Path]] = queue.Queue()
_writer_thread: threading.Thread | None = None
_writer_lock = threading.Lock()


def _writer_loop() -> None:
    """Drain queued turn records sequentially onto disk on a single daemon thread."""
    while True:
        record, duration_ms, root = _write_queue.get()
        try:
            _write_sync(record, duration_ms=duration_ms, root=root)
        finally:
            _write_queue.task_done()


def _ensure_writer_started() -> None:
    """Lazily start the single daemon writer thread for non-blocking turn logging."""
    global _writer_thread
    with _writer_lock:
        if _writer_thread is not None and _writer_thread.is_alive():
            return
        _writer_thread = threading.Thread(target=_writer_loop, name='data-log-writer', daemon=True)
        _writer_thread.start()


def flush() -> None:
    """Block until every queued turn record has been persisted to disk."""
    _write_queue.join()


atexit.register(flush)


class TurnRecord:

    def __init__(self):
        self.started = datetime.now().astimezone()
        self.id = self.started.strftime('%H%M%S-') + secrets.token_hex(2)
        self.fields: dict[str, Any] = {}
        self.events: list[dict[str, Any]] = []
        self.output: list[str] = []
        self.pcm = b''
        self.fmt: AudioFormat | None = None
        self._t0 = time.perf_counter()

    def ms(self) -> int:
        return round((time.perf_counter() - self._t0) * 1000)


_current: contextvars.ContextVar[TurnRecord | None] = contextvars.ContextVar('turn_record', default=None)


@contextmanager
def turn() -> Iterator[TurnRecord]:
    """Record everything noted while this block runs, including in tasks and threads it starts, as one turn."""
    record = TurnRecord()
    token = _current.set(record)
    try:
        yield record
    except BaseException as e:
        record.fields['error'] = repr(e)
        raise
    finally:
        _current.reset(token)
        _write(record)


def note(**fields: Any) -> None:
    """Set top-level fields of the current turn's record."""
    if record := _current.get():
        record.fields.update(fields)


def note_models(**models: Any) -> None:
    """Merge active model identifiers into the current turn record's `models` mapping."""
    if not models:
        return
    if record := _current.get():
        existing = record.fields.get('models')
        merged = dict(existing) if isinstance(existing, dict) else {}
        for k, v in models.items():
            if v is not None:
                merged[k] = v
        record.fields['models'] = merged


def event(type: str, **fields: Any) -> None:
    """Append one event to the current turn, stamped with milliseconds since the turn began."""
    if record := _current.get():
        record.events.append({'type': type, 't_ms': record.ms(), **fields})


@contextmanager
def timed(
    label: str | Callable[[dict[str, Any]], str | None] | None,
    type: str | None = None,
    **fields: Any,
) -> Iterator[dict[str, Any]]:
    """Time the block: print '   41ms  <label>', and given a type, append an event with its `ms` and `fields`.

    `label` may be a string or a callable receiving `fields` after the block finishes.
    The block adds what it learned to the fields it is handed; an exception becomes the event's `error`.
    """
    start = time.perf_counter()
    try:
        yield fields
    except Exception as e:
        fields['error'] = str(e)
        raise
    finally:
        ms = round((time.perf_counter() - start) * 1000)
        rendered = label(fields) if callable(label) else label
        if rendered:
            print(f'{ms:5}ms  {rendered}')
        if type:
            event(type, ms=ms, **fields)


def audio(pcm: bytes, fmt: AudioFormat) -> None:
    if record := _current.get():
        record.pcm, record.fmt = pcm, fmt


def output(text: str) -> None:
    """Keep what the current turn printed, so failures the events don't name are still in its record."""
    if record := _current.get():
        record.output.append(text)


def elapsed_ms() -> int | None:
    """Milliseconds since the current turn began, or None outside a turn."""
    if record := _current.get():
        return record.ms()
    return None


def snapshot(kind: str, data: Any) -> str | None:
    """Save JSON `data` once under `ROOT/<kind>/<hash>.json` and return its 16-char SHA-256 prefix."""
    try:
        payload = json.dumps(data, sort_keys=True, separators=(',', ':'), default=str, ensure_ascii=False).encode('utf-8')
        digest = hashlib.sha256(payload).hexdigest()[:16]
        target = ROOT / kind / f'{digest}.json'
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(f'{digest}.{secrets.token_hex(4)}.partial')
            partial.write_bytes(payload)
            partial.replace(target)
        return digest
    except Exception as e:
        print(f'Data log snapshot failed ({kind}): {e}')
        return None


def days() -> list[str]:
    """Every day with a record, newest first."""
    flush()
    return sorted((path.stem for path in ROOT.glob('*.jsonl')), reverse=True)


def turns(day: str) -> list[dict[str, Any]]:
    """Every record of one of `days()`, in the order they were written. A file is parsed again only once it has grown.

    Lines are appended, and only `delete` removes one, so a record's position among the older records of its day
    never changes.
    """
    flush()
    path = ROOT / f'{day}.jsonl'
    return _parse(path, path.stat().st_size)


def page(
    before: tuple[str, int] | None = None, limit: int = 50,
) -> tuple[list[tuple[str, dict[str, Any]]], tuple[str, int] | None]:
    """Up to `limit` records with their day, newest first, across days, and the cursor of the next older page.

    A cursor is a day and how many of its records are still older. Without one the page starts at the newest record.
    The returned cursor is None once the oldest record is in.
    """
    flush()
    found: list[tuple[str, dict[str, Any]]] = []
    for day in days():
        if before and day > before[0]:
            continue
        records = turns(day)
        end = before[1] if before and day == before[0] else len(records)
        start = max(0, end - (limit - len(found)))
        found += [(day, record) for record in reversed(records[start:end])]
        if len(found) == limit:
            return found, (day, start)
    return found, None


def delete(day: str, id: str) -> bool:
    """Remove the record `id` of one of `days()`, and its clip. False if the day has no such record.

    Only records newer than it move, so the cursor of a page that holds it still points at the same records.
    """
    flush()
    path = ROOT / f'{day}.jsonl'
    with _day_lock:
        kept, removed = [], None
        for line in path.read_bytes().splitlines(keepends=True):
            try:
                record = json.loads(line)
            except ValueError:
                record = None
            if removed is None and isinstance(record, dict) and record.get('id') == id:
                removed = record
            else:
                kept.append(line)
        if removed is None:
            return False
        partial = path.with_suffix('.partial')
        partial.write_bytes(b''.join(kept))
        partial.replace(path)
        _parse.cache_clear()
    if 'audio' in removed:
        (ROOT / removed['audio']).unlink(missing_ok=True)
    return True


@functools.lru_cache(maxsize=8)
def _parse(path: Path, size: int) -> list[dict[str, Any]]:
    records = []
    with path.open('rb') as file:
        for line in file.read(size).splitlines():
            try:
                records.append(json.loads(line))
            except ValueError:
                pass  # a line still being appended
    return records


@functools.cache
def version() -> dict[str, Any]:
    """The running harness: its git commit, whether the checkout differs from it, and a hash of its source.

    Call it at startup, before the files can change under the running process. The first call with a new source
    hash saves that source to versions/, so a record's code can always be recovered.
    """
    try:
        files = _source_files()
        digest = hashlib.sha256()
        for path in files:
            digest.update(path.encode() + b'\0' + (SOURCE_DIR / path).read_bytes() + b'\0')
        source = digest.hexdigest()[:16]
        _save_source(source, files)
        return {'commit': _git('rev-parse', 'HEAD'), 'dirty': bool(_git('status', '--porcelain')), 'source': source}
    except Exception as e:
        print(f'Harness version unknown: {e}')
        return {'error': str(e)}


def _git(*args: str) -> str:
    return subprocess.run(['git', *args], cwd=SOURCE_DIR, capture_output=True, text=True, check=True).stdout.strip()


def _source_files() -> list[str]:
    # tracked and untracked files git doesn't ignore, so secrets and phrases.json stay out; tests don't change behavior
    listed = _git('ls-files', '--cached', '--others', '--exclude-standard').splitlines()
    return sorted({
        path for path in listed
        if Path(path).suffix in SOURCE_SUFFIXES and not path.startswith('tests/') and (SOURCE_DIR / path).is_file()
    })


def _save_source(source: str, files: list[str]) -> None:
    target = ROOT / 'versions' / f'{source}.tar.gz'
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w:gz') as tar:
        for path in files:
            tar.add(SOURCE_DIR / path, arcname=path)
    partial = target.with_suffix('.partial')
    partial.write_bytes(buffer.getvalue())
    partial.replace(target)


def _write_sync(record: TurnRecord, *, duration_ms: int, root: Path) -> None:
    """Persist one `TurnRecord` (optional WAV clip + JSONL line) synchronously to `root`."""
    try:
        day = record.started.strftime('%Y-%m-%d')
        line: dict[str, Any] = {
            'schema': SCHEMA,
            'id': record.id,
            'at': record.started.isoformat(timespec='milliseconds'),
            'ms': duration_ms,
            'harness': version(),
            **record.fields,
            'events': record.events,
            'output': ''.join(record.output),
        }
        if record.pcm and record.fmt is not None:
            clip = root / day / f'{record.id}.wav'
            clip.parent.mkdir(parents=True, exist_ok=True)
            clip.write_bytes(pcm_to_wav(record.pcm, record.fmt))
            line['audio'] = f'{day}/{clip.name}'
        root.mkdir(parents=True, exist_ok=True)
        with _day_lock, (root / f'{day}.jsonl').open('a', encoding='utf-8') as file:
            file.write(json.dumps(line, default=str, ensure_ascii=False) + '\n')
    except Exception as e:
        print(f'Data log write failed: {e}')


def _write(record: TurnRecord) -> None:
    """Record turn duration immediately and persist either synchronously (under pytest) or via daemon writer."""
    duration_ms = record.ms()
    if os.environ.get('PYTEST_CURRENT_TEST'):
        _write_sync(record, duration_ms=duration_ms, root=ROOT)
        return
    _ensure_writer_started()
    _write_queue.put((record, duration_ms, ROOT))
