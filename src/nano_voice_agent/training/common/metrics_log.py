"""Pure-stdlib local JSONL metrics logger and reader for live training monitoring."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from nano_voice_agent.config import RUNS_DIR

_SAFE_NAME_RE = re.compile(r'[^a-zA-Z0-9._-]+')


def _utc_now_iso() -> str:
    """Return current UTC timestamp formatted as ISO-8601."""
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _sanitize_run_name(name: str | None) -> str:
    """Normalize a run name into a compact filesystem-safe slug."""
    cleaned = _SAFE_NAME_RE.sub('_', (name or '').strip()).strip('._-')
    return cleaned[:64] if cleaned else 'run'


def _clean_json_value(value: Any) -> Any:
    """Convert a value into strict browser-safe JSON (no NaN/Infinity)."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _clean_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_json_value(v) for v in value]
    # Handle scalar-like numeric objects (e.g. numpy/torch scalars) without importing them.
    item_fn = getattr(value, 'item', None)
    if callable(item_fn):
        try:
            return _clean_json_value(item_fn())
        except Exception:
            pass
    return str(value)


def _clean_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Sanitize a metrics dict, dropping keys with non-finite float values."""
    out: dict[str, Any] = {}
    for key, raw in metrics.items():
        val = _clean_json_value(raw)
        if val is not None:
            out[str(key)] = val
    return out


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON to `path` with brief retry for concurrent Windows readers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=False, allow_nan=False)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}.', suffix='.tmp')
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(text)
            f.flush()
        for attempt in range(4):
            try:
                os.replace(tmp_path, path)
                return
            except PermissionError:
                if attempt == 3:
                    raise
                time.sleep(0.015)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def create_run_dir(runs_dir: Path = RUNS_DIR, run_name: str | None = None) -> Path:
    """Create and return a unique `<runs_dir>/<YYYYMMDD_HHMMSS>_<name>` directory."""
    base = Path(runs_dir)
    base.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    slug = _sanitize_run_name(run_name)
    candidate = base / f'{stamp}_{slug}'
    suffix = 1
    while candidate.exists():
        suffix += 1
        candidate = base / f'{stamp}_{slug}_{suffix}'
    candidate.mkdir(parents=True, exist_ok=True)
    return candidate


class LocalMetricsLogger:
    """Append-only local JSONL logger writing `meta.json` and flushed `metrics.jsonl` steps."""

    def __init__(self, run_dir: Path, run_name: str, config: dict[str, Any] | None = None) -> None:
        """Create `run_dir`, write initial `meta.json`, and open `metrics.jsonl` for live appends."""
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.run_name = run_name or self.run_dir.name
        self.meta_path = self.run_dir / 'meta.json'
        self.metrics_path = self.run_dir / 'metrics.jsonl'
        self.summary: dict[str, Any] = {}
        self._last_step = -1
        self._finished = False

        # Persist initial run metadata immediately so the live dashboard discovers the run at step 0.
        now_ts = time.time()
        self._meta: dict[str, Any] = {
            'run_id': self.run_dir.name,
            'run_name': self.run_name,
            'pid': os.getpid(),
            'started_at': _utc_now_iso(),
            'started_ts': now_ts,
            'status': 'running',
            'config': _clean_json_value(config or {}),
        }
        _atomic_write_json(self.meta_path, self._meta)
        self._fp = self.metrics_path.open('a', encoding='utf-8')

    @classmethod
    def from_runs_dir(
        cls,
        runs_dir: Path = RUNS_DIR,
        run_name: str | None = None,
        config: dict[str, Any] | None = None,
    ) -> LocalMetricsLogger:
        """Allocate a timestamped folder under `runs_dir` and return a `LocalMetricsLogger`."""
        effective_name = run_name or str((config or {}).get('arch') or 'train')
        run_dir = create_run_dir(runs_dir, effective_name)
        return cls(run_dir, effective_name, config=config)

    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:
        """Append one metrics step to `metrics.jsonl` and flush immediately for live readers."""
        if not metrics:
            return
        if step is None:
            step = self._last_step + 1
        self._last_step = int(step)
        clean = _clean_metrics(metrics)
        if not clean:
            return

        # Re-open if someone logs after close, then write and flush one strict JSON line.
        if self._fp.closed:
            self._fp = self.metrics_path.open('a', encoding='utf-8')
        record = {'step': int(step), 'ts': time.time(), 'metrics': clean}
        self._fp.write(json.dumps(record, allow_nan=False) + '\n')
        self._fp.flush()

    def finish(self, status: str = 'done') -> None:
        """Close the JSONL stream and atomically mark `meta.json` with final status and timestamp."""
        if not self._fp.closed:
            self._fp.flush()
            self._fp.close()
        if self._finished:
            return
        self._finished = True
        self._meta['status'] = status
        self._meta['finished_at'] = _utc_now_iso()
        self._meta['finished_ts'] = time.time()
        if self.summary:
            self._meta['summary'] = _clean_json_value(self.summary)
        _atomic_write_json(self.meta_path, self._meta)


class _CompositeSummary:
    """Dict-like summary proxy forwarding updates to both local metadata and optional W&B run."""

    def __init__(self, local_logger: LocalMetricsLogger | None, wandb_run: Any) -> None:
        self._local = local_logger
        self._wandb = wandb_run

    def __setitem__(self, key: str, value: Any) -> None:
        if self._local is not None:
            self._local.summary[key] = value
        if self._wandb is not None and hasattr(self._wandb, 'summary'):
            self._wandb.summary[key] = value

    def update(self, mapping: dict[str, Any]) -> None:
        for k, v in mapping.items():
            self[k] = v


class CompositeRunLogger:
    """Unified run logger forwarding `.log()`, `.summary`, and `.finish()` to local JSONL and W&B."""

    def __init__(self, local_logger: LocalMetricsLogger | None, wandb_run: Any = None) -> None:
        """Wrap an optional `LocalMetricsLogger` and optional W&B run behind one interface."""
        self.local = local_logger
        self.wandb = wandb_run
        self.run_dir = local_logger.run_dir if local_logger is not None else None
        self.url = getattr(wandb_run, 'url', None)
        self.summary = _CompositeSummary(local_logger, wandb_run)

    def define_metric(self, *args: Any, **kwargs: Any) -> Any:
        """Forward W&B `define_metric` calls when a W&B run is active."""
        if self.wandb is not None and hasattr(self.wandb, 'define_metric'):
            return self.wandb.define_metric(*args, **kwargs)
        return None

    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:
        """Log metrics to local JSONL and optional W&B."""
        if self.local is not None:
            self.local.log(metrics, step=step)
        if self.wandb is not None:
            self.wandb.log(metrics, step=step)

    def finish(self, status: str = 'done') -> None:
        """Finish both local logger and optional W&B run safely."""
        try:
            if self.local is not None:
                self.local.finish(status=status)
        finally:
            if self.wandb is not None:
                self.wandb.finish()


def parse_metrics_jsonl(path: Path) -> list[dict[str, Any]]:
    """Parse `metrics.jsonl`, safely ignoring blank lines and partial in-flight trailing lines."""
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        raw_lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
    except OSError:
        return []
    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get('metrics'), dict):
            rows.append(obj)
    return rows


def read_run_meta(run_dir: Path) -> dict[str, Any]:
    """Read `meta.json` from `run_dir` with graceful defaults if missing or mid-write."""
    meta_path = run_dir / 'meta.json'
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            loaded = json.loads(meta_path.read_text(encoding='utf-8'))
            if isinstance(loaded, dict):
                meta = loaded
        except (OSError, json.JSONDecodeError):
            meta = {}
    meta.setdefault('run_id', run_dir.name)
    meta.setdefault('run_name', run_dir.name)
    meta.setdefault('status', 'unknown')
    meta.setdefault('config', {})
    return meta


def load_run(run_dir: Path) -> dict[str, Any]:
    """Load `{meta, rows}` for a single training run directory."""
    return {
        'meta': read_run_meta(run_dir),
        'rows': parse_metrics_jsonl(run_dir / 'metrics.jsonl'),
    }


def list_runs(runs_dir: Path) -> list[dict[str, Any]]:
    """List runs in `runs_dir` sorted newest-first with metadata and latest step summary."""
    base = Path(runs_dir)
    if not base.is_dir():
        return []

    items: list[tuple[float, str, dict[str, Any]]] = []
    for entry in base.iterdir():
        if not entry.is_dir():
            continue
        meta_path = entry / 'meta.json'
        metrics_path = entry / 'metrics.jsonl'
        if not meta_path.is_file() and not metrics_path.is_file():
            continue

        # Read metadata and latest valid row to build compact run summary for the UI dropdown.
        meta = read_run_meta(entry)
        rows = parse_metrics_jsonl(metrics_path)
        latest_step = rows[-1].get('step') if rows else None
        last_ts = rows[-1].get('ts') if rows else None
        latest_epoch = None
        for row in reversed(rows):
            ep = row['metrics'].get('epoch')
            if isinstance(ep, (int, float)):
                latest_epoch = ep
                break

        try:
            fallback_ts = meta_path.stat().st_mtime if meta_path.is_file() else entry.stat().st_mtime
        except OSError:
            fallback_ts = 0.0
        sort_ts = float(meta.get('started_ts') or fallback_ts)

        summary = {
            **meta,
            'run_id': entry.name,
            'latest_step': latest_step,
            'latest_epoch': latest_epoch,
            'num_rows': len(rows),
            'last_ts': last_ts,
        }
        items.append((sort_ts, entry.name, summary))

    items.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return [item[2] for item in items]
