"""Track-agnostic SQLite snapshot ledger, verdict cache, sticky splits, and run store."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from nano_voice_agent.training.common.model_cards import (
    compute_weights_sha256,
    normalize_model_card,
    read_model_card,
    write_model_card,
)

DEFAULT_STORE_ROOT = Path(__file__).resolve().parents[2] / 'data' / 'pipeline_store'

_VALID_SPLITS = ('train', 'val', 'test')
_SPLIT_ASSIGNMENTS_VERSION = '2'
_RUN_JSON_FIELDS = {
    'stage_results': 'stage_results_json',
    'params': 'params_json',
    'pinned_inputs': 'pinned_inputs_json',
}
_RUN_SCALAR_FIELDS = {
    'from_stage',
    'to_stage',
    'status',
    'current_stage',
    'error',
    'active_job_id',
    'log_path',
    'finished_at',
    'stage_results_json',
    'params_json',
    'pinned_inputs_json',
}


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def hash_dict(obj: Any) -> str:
    """Return a deterministic SHA-256 hex digest for any JSON-serializable object."""
    canonical = json.dumps(obj, sort_keys=True, separators=(',', ':'), default=str)
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def hash_file(path: Path) -> str:
    """Stream a file in chunks and return its SHA-256 hex digest."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def git_short_sha(repo: Path) -> str:
    """Return the short HEAD commit SHA for `repo`, or 'unknown' if unavailable."""
    try:
        proc = subprocess.run(
            ['git', 'rev-parse', '--short', 'HEAD'],
            cwd=str(Path(repo)),
            capture_output=True,
            text=True,
            timeout=5,
        )
        sha = proc.stdout.strip()
        return sha if proc.returncode == 0 and sha else 'unknown'
    except Exception:
        return 'unknown'


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically write JSON with brief retry for transient Windows file locks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, default=str)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}.', suffix='.tmp')
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            handle.write(text)
            handle.flush()
        for attempt in range(5):
            try:
                os.replace(tmp_path, path)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.03)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _safe_rename_dir(src: Path, dst: Path) -> None:
    """Rename a staging directory into its final snapshot path with Windows retry."""
    for attempt in range(6):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.05)


def _is_numeric(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


_MAJOR_MINOR_RE = re.compile(r'^[vV]?(\d+)\.(\d+)$')


def normalize_version_label(raw: Any) -> str:
    """Normalize a Major.Minor version string (e.g. `'v5.2'` -> `'5.2'`), preserving custom short tags."""
    text = str(raw or '').strip()
    if not text:
        return ''
    match = _MAJOR_MINOR_RE.match(text)
    if match:
        return f'{int(match.group(1))}.{int(match.group(2))}'
    return text.lstrip('vV') if re.match(r'^[vV]\d', text) else text


def parse_major_minor(version_label: Any) -> tuple[int, int] | None:
    """Parse a `'Major.Minor'` version label into `(major, minor)`, or None if not Major.Minor."""
    match = _MAJOR_MINOR_RE.match(str(version_label or '').strip())
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def format_display_name(version_label: str, name: str, fallback: str = '') -> str:
    """Format a concise human-readable label combining `version_label` and `name`."""
    ver = normalize_version_label(version_label)
    clean_name = str(name or '').strip()
    if ver and clean_name:
        return f'v{ver} · {clean_name}'
    if ver:
        return f'v{ver}'
    if clean_name:
        return clean_name
    return str(fallback or '')


def _decode_snapshot(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a SQLite `snapshots` row into a decoded Python dict."""
    keys = set(row.keys())
    raw_params = row['params_json'] if 'params_json' in keys and row['params_json'] else '{}'
    try:
        parsed_params = json.loads(raw_params) if isinstance(raw_params, str) else {}
    except json.JSONDecodeError:
        parsed_params = {}
    version_label = str(row['version_label'] or '') if 'version_label' in keys else ''
    name = str(row['name'] or '') if 'name' in keys else ''
    return {
        'id': row['id'],
        'track': row['track'],
        'stage_id': row['stage_id'],
        'version': int(row['version']),
        'version_label': version_label,
        'name': name,
        'display_name': format_display_name(version_label, name, row['id']),
        'status': row['status'],
        'upstream_refs': json.loads(row['upstream_refs_json']),
        'code_sha': row['code_sha'],
        'code_fingerprint': row['code_fingerprint'] if 'code_fingerprint' in keys else '',
        'config_hash': row['config_hash'],
        'params': parsed_params if isinstance(parsed_params, dict) else {},
        'artifact_dir': row['artifact_dir'],
        'metrics': json.loads(row['metrics_json']),
        'validation': json.loads(row['validation_json']),
        'note': row['note'],
        'pinned': bool(row['pinned']),
        'created_at': row['created_at'],
    }


def _decode_run(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a SQLite `pipeline_runs` row into a decoded Python dict."""
    return {
        'run_id': row['run_id'],
        'track': row['track'],
        'from_stage': row['from_stage'],
        'to_stage': row['to_stage'],
        'status': row['status'],
        'current_stage': row['current_stage'],
        'stage_results': json.loads(row['stage_results_json']),
        'params': json.loads(row['params_json']),
        'pinned_inputs': json.loads(row['pinned_inputs_json']),
        'error': row['error'],
        'active_job_id': row['active_job_id'],
        'log_path': row['log_path'],
        'created_at': row['created_at'],
        'updated_at': row['updated_at'],
        'finished_at': row['finished_at'],
    }


class StageStore:
    """SQLite-backed immutable snapshot store, run ledger, verdict cache, and sticky split registry."""

    def __init__(self, root: Path = DEFAULT_STORE_ROOT) -> None:
        self.root = Path(root)
        self.db_path = self.root / 'pipeline.db'
        self.stages_dir = self.root / 'stages'
        self.runs_dir = self.root / 'runs'
        self.cache_dir = self.root / 'cache'
        self._lock = threading.RLock()

        # Ensure store directory layout exists before initializing SQLite.
        self.stages_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        """Yield a locked, WAL-enabled SQLite connection and close it on exit for Windows safety."""
        with self._lock:
            conn = sqlite3.connect(str(self.db_path), timeout=10.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            try:
                conn.execute('PRAGMA journal_mode=WAL')
                conn.execute('PRAGMA busy_timeout=10000')
                yield conn
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_db(self) -> None:
        """Create all pipeline store tables and indexes if they do not exist."""
        with self._tx() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS snapshots (
                    id TEXT PRIMARY KEY,
                    track TEXT NOT NULL,
                    stage_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    version_label TEXT NOT NULL DEFAULT '',
                    name TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL,
                    upstream_refs_json TEXT NOT NULL,
                    code_sha TEXT NOT NULL,
                    code_fingerprint TEXT NOT NULL DEFAULT '',
                    config_hash TEXT NOT NULL,
                    params_json TEXT NOT NULL DEFAULT '{}',
                    artifact_dir TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    validation_json TEXT NOT NULL,
                    note TEXT NOT NULL,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_snapshots_track_stage
                    ON snapshots (track, stage_id, version DESC);

                CREATE TABLE IF NOT EXISTS pointers (
                    track TEXT NOT NULL,
                    stage_id TEXT NOT NULL,
                    pointer_name TEXT NOT NULL,
                    snapshot_id TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (track, stage_id, pointer_name)
                );

                CREATE TABLE IF NOT EXISTS pipeline_runs (
                    run_id TEXT PRIMARY KEY,
                    track TEXT NOT NULL,
                    from_stage TEXT NOT NULL,
                    to_stage TEXT NOT NULL,
                    status TEXT NOT NULL,
                    current_stage TEXT,
                    stage_results_json TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    pinned_inputs_json TEXT NOT NULL,
                    error TEXT,
                    active_job_id TEXT,
                    log_path TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    finished_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_runs_track_created
                    ON pipeline_runs (track, created_at DESC);

                CREATE TABLE IF NOT EXISTS verdict_cache (
                    cache_key TEXT PRIMARY KEY,
                    turn_id TEXT NOT NULL,
                    rubric_hash TEXT NOT NULL,
                    catalog_hash TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    worker_model TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS store_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS split_assignments (
                    track TEXT NOT NULL,
                    item_key TEXT NOT NULL,
                    split TEXT NOT NULL,
                    domain TEXT NOT NULL DEFAULT '',
                    pattern TEXT NOT NULL DEFAULT '',
                    category TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (track, item_key)
                );

                CREATE TABLE IF NOT EXISTS model_versions (
                    model_id TEXT PRIMARY KEY,
                    model_type TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    version_label TEXT NOT NULL DEFAULT '',
                    name TEXT NOT NULL DEFAULT '',
                    artifact_dir TEXT NOT NULL,
                    weights_sha256 TEXT NOT NULL DEFAULT '',
                    size_mb REAL,
                    backbone TEXT NOT NULL DEFAULT '',
                    arch TEXT NOT NULL DEFAULT '',
                    context_mode TEXT NOT NULL DEFAULT '',
                    catalog_hash TEXT NOT NULL DEFAULT '',
                    train_loss REAL,
                    val_loss REAL,
                    accuracy REAL,
                    primary_metric TEXT NOT NULL DEFAULT '',
                    train_samples INTEGER,
                    val_samples INTEGER,
                    test_samples INTEGER,
                    note TEXT NOT NULL DEFAULT '',
                    pinned INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    card_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_model_versions_type_ver
                    ON model_versions (model_type, version DESC);
                CREATE INDEX IF NOT EXISTS idx_model_versions_type_sha
                    ON model_versions (model_type, weights_sha256);

                CREATE TABLE IF NOT EXISTS combo_evals (
                    combo_key TEXT PRIMARY KEY,
                    track TEXT NOT NULL DEFAULT 'agentic',
                    stepper_id TEXT NOT NULL,
                    set_state_id TEXT NOT NULL,
                    speak_state_id TEXT NOT NULL,
                    dataset_snapshot_id TEXT NOT NULL DEFAULT '',
                    test_eval_json TEXT NOT NULL DEFAULT '{}',
                    e2e_json TEXT NOT NULL DEFAULT '{}',
                    golden_real_json TEXT NOT NULL DEFAULT '{}',
                    latency_json TEXT NOT NULL DEFAULT '{}',
                    evaluated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_combo_evals_ids
                    ON combo_evals (stepper_id, set_state_id, speak_state_id);
                """
            )
            # Idempotent migration for existing pipeline.db stores predating code_fingerprint/params_json/version_label/name.
            cols = {r['name'] for r in conn.execute('PRAGMA table_info(snapshots)').fetchall()}
            if 'code_fingerprint' not in cols:
                conn.execute("ALTER TABLE snapshots ADD COLUMN code_fingerprint TEXT NOT NULL DEFAULT ''")
            if 'params_json' not in cols:
                conn.execute("ALTER TABLE snapshots ADD COLUMN params_json TEXT NOT NULL DEFAULT '{}'")
            if 'version_label' not in cols:
                conn.execute("ALTER TABLE snapshots ADD COLUMN version_label TEXT NOT NULL DEFAULT ''")
            if 'name' not in cols:
                conn.execute("ALTER TABLE snapshots ADD COLUMN name TEXT NOT NULL DEFAULT ''")

            mv_cols = {r['name'] for r in conn.execute('PRAGMA table_info(model_versions)').fetchall()}
            if 'version_label' not in mv_cols:
                conn.execute("ALTER TABLE model_versions ADD COLUMN version_label TEXT NOT NULL DEFAULT ''")
            if 'name' not in mv_cols:
                conn.execute("ALTER TABLE model_versions ADD COLUMN name TEXT NOT NULL DEFAULT ''")

            ce_cols = {r['name'] for r in conn.execute('PRAGMA table_info(combo_evals)').fetchall()}
            if 'test_eval_json' not in ce_cols:
                conn.execute("ALTER TABLE combo_evals ADD COLUMN test_eval_json TEXT NOT NULL DEFAULT '{}'")

            # Idempotent migration for split_assignments v2 (domain/pattern/category + one-time skewed reset).
            sa_cols = {r['name'] for r in conn.execute('PRAGMA table_info(split_assignments)').fetchall()}
            if 'domain' not in sa_cols:
                conn.execute("ALTER TABLE split_assignments ADD COLUMN domain TEXT NOT NULL DEFAULT ''")
            if 'pattern' not in sa_cols:
                conn.execute("ALTER TABLE split_assignments ADD COLUMN pattern TEXT NOT NULL DEFAULT ''")
            if 'category' not in sa_cols:
                conn.execute("ALTER TABLE split_assignments ADD COLUMN category TEXT NOT NULL DEFAULT ''")

            meta_row = conn.execute(
                "SELECT value FROM store_meta WHERE key = 'split_assignments_version'"
            ).fetchone()
            if meta_row is None or str(meta_row['value']) != _SPLIT_ASSIGNMENTS_VERSION:
                conn.execute('DELETE FROM split_assignments')
                conn.execute(
                    "INSERT OR REPLACE INTO store_meta (key, value, updated_at) VALUES ('split_assignments_version', ?, ?)",
                    (_SPLIT_ASSIGNMENTS_VERSION, utc_now_iso()),
                )

    # ── Snapshots & Pointers ─────────────────────────────────────────────────────

    def create_staging_dir(self, track: str, stage_id: str) -> Path:
        """Create and return a unique `_tmp_<hex>` staging directory for a stage run."""
        stage_root = self.stages_dir / track / stage_id
        stage_root.mkdir(parents=True, exist_ok=True)
        staging = stage_root / f'_tmp_{uuid.uuid4().hex[:12]}'
        staging.mkdir(parents=True, exist_ok=False)
        return staging

    def commit_snapshot(
        self,
        track: str,
        stage_id: str,
        staging_dir: Path,
        *,
        upstream_refs: dict[str, str],
        code_sha: str,
        config_hash: str,
        metrics: dict[str, Any],
        validation: dict[str, Any],
        code_fingerprint: str = '',
        params: dict[str, Any] | None = None,
        status: str = 'passed',
        note: str = '',
        version_label: str = '',
        name: str = '',
        advance_latest: bool = True,
    ) -> dict[str, Any]:
        """Atomically finalize `staging_dir` as a versioned snapshot and optionally advance `latest`."""
        staging_path = Path(staging_dir)
        if not staging_path.is_dir():
            raise FileNotFoundError(f'Staging directory does not exist: {staging_path}')

        with self._tx() as conn:
            # Allocate next monotonic version for (track, stage_id).
            row = conn.execute(
                'SELECT COALESCE(MAX(version), 0) AS max_ver FROM snapshots WHERE track = ? AND stage_id = ?',
                (track, stage_id),
            ).fetchone()
            version = int(row['max_ver']) + 1

            # Build deterministic snapshot ID and manifest payload.
            now_dt = datetime.now(timezone.utc)
            stamp = now_dt.strftime('%Y%m%d_%H%M%S')
            created_at = now_dt.strftime('%Y-%m-%dT%H:%M:%SZ')
            short_hash = hash_dict(
                {
                    'track': track,
                    'stage_id': stage_id,
                    'version': version,
                    'upstream_refs': upstream_refs,
                    'code_sha': code_sha,
                    'code_fingerprint': code_fingerprint,
                    'config_hash': config_hash,
                }
            )[:8]
            snapshot_id = f'v{version:04d}_{stamp}_{short_hash}'

            stage_root = self.stages_dir / track / stage_id
            stage_root.mkdir(parents=True, exist_ok=True)
            final_dir = stage_root / snapshot_id
            clean_params = dict(params or {})
            clean_vlabel = normalize_version_label(version_label)
            clean_name = str(name or '').strip()

            record: dict[str, Any] = {
                'id': snapshot_id,
                'track': track,
                'stage_id': stage_id,
                'version': version,
                'version_label': clean_vlabel,
                'name': clean_name,
                'display_name': format_display_name(clean_vlabel, clean_name, snapshot_id),
                'status': status,
                'upstream_refs': dict(upstream_refs),
                'code_sha': code_sha,
                'code_fingerprint': str(code_fingerprint or ''),
                'config_hash': config_hash,
                'params': clean_params,
                'artifact_dir': str(final_dir),
                'metrics': dict(metrics),
                'validation': dict(validation),
                'note': note,
                'pinned': False,
                'created_at': created_at,
            }

            # Write manifest atomically inside staging before renaming to final immutable path.
            _atomic_write_json(staging_path / 'manifest.json', record)
            _safe_rename_dir(staging_path, final_dir)

            # Insert snapshot row and advance `latest` pointer when passed.
            conn.execute(
                """
                INSERT INTO snapshots (
                    id, track, stage_id, version, version_label, name, status,
                    upstream_refs_json, code_sha, code_fingerprint, config_hash, params_json,
                    artifact_dir, metrics_json, validation_json, note, pinned, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    snapshot_id,
                    track,
                    stage_id,
                    version,
                    clean_vlabel,
                    clean_name,
                    status,
                    json.dumps(record['upstream_refs'], sort_keys=True),
                    code_sha,
                    record['code_fingerprint'],
                    config_hash,
                    json.dumps(clean_params, sort_keys=True, default=str),
                    str(final_dir),
                    json.dumps(record['metrics'], sort_keys=True, default=str),
                    json.dumps(record['validation'], sort_keys=True, default=str),
                    note,
                    created_at,
                ),
            )
            if status == 'passed' and advance_latest:
                conn.execute(
                    """
                    INSERT INTO pointers (track, stage_id, pointer_name, snapshot_id, updated_at)
                    VALUES (?, ?, 'latest', ?, ?)
                    ON CONFLICT(track, stage_id, pointer_name)
                    DO UPDATE SET snapshot_id = excluded.snapshot_id, updated_at = excluded.updated_at
                    """,
                    (track, stage_id, snapshot_id, created_at),
                )

            return record

    def stamp_missing_code_fingerprint(self, track: str, stage_id: str, code_fingerprint: str) -> int:
        """Backfill baseline `code_fingerprint` once for legacy snapshots that predated code tracking."""
        if not code_fingerprint:
            return 0
        with self._tx() as conn:
            cur = conn.execute(
                """
                UPDATE snapshots
                SET code_fingerprint = ?
                WHERE track = ? AND stage_id = ? AND (code_fingerprint IS NULL OR code_fingerprint = '')
                """,
                (str(code_fingerprint), track, stage_id),
            )
            return int(cur.rowcount)

    def get_snapshot(self, snapshot_id: str) -> dict[str, Any] | None:
        """Fetch a single snapshot by its ID, or None if not found."""
        with self._tx() as conn:
            row = conn.execute('SELECT * FROM snapshots WHERE id = ?', (snapshot_id,)).fetchone()
            return _decode_snapshot(row) if row is not None else None

    def get_latest(self, track: str, stage_id: str, pointer_name: str = 'latest') -> dict[str, Any] | None:
        """Fetch the snapshot currently referenced by `(track, stage_id, pointer_name)`."""
        with self._tx() as conn:
            row = conn.execute(
                """
                SELECT s.*
                FROM pointers p
                JOIN snapshots s ON s.id = p.snapshot_id
                WHERE p.track = ? AND p.stage_id = ? AND p.pointer_name = ?
                """,
                (track, stage_id, pointer_name),
            ).fetchone()
            return _decode_snapshot(row) if row is not None else None

    def list_snapshots(self, track: str, stage_id: str, limit: int = 30) -> list[dict[str, Any]]:
        """List snapshots for `(track, stage_id)` ordered newest-first."""
        with self._tx() as conn:
            rows = conn.execute(
                'SELECT * FROM snapshots WHERE track = ? AND stage_id = ? ORDER BY version DESC LIMIT ?',
                (track, stage_id, max(1, int(limit))),
            ).fetchall()
            return [_decode_snapshot(r) for r in rows]

    def count_snapshots(self, track: str, stage_id: str) -> int:
        """Return total number of recorded snapshots for `(track, stage_id)`."""
        with self._tx() as conn:
            row = conn.execute(
                'SELECT COUNT(*) AS cnt FROM snapshots WHERE track = ? AND stage_id = ?',
                (track, stage_id),
            ).fetchone()
            return int(row['cnt'])

    def set_pointer(
        self,
        track: str,
        stage_id: str,
        snapshot_id: str,
        pointer_name: str = 'latest',
    ) -> dict[str, Any]:
        """Point `(track, stage_id, pointer_name)` to an existing snapshot."""
        with self._tx() as conn:
            row = conn.execute('SELECT track, stage_id FROM snapshots WHERE id = ?', (snapshot_id,)).fetchone()
            if row is None:
                raise ValueError(f'Unknown snapshot_id: {snapshot_id!r}')
            if row['track'] != track or row['stage_id'] != stage_id:
                raise ValueError(
                    f'Snapshot {snapshot_id!r} belongs to ({row["track"]}, {row["stage_id"]}), '
                    f'not ({track}, {stage_id})'
                )
            now = utc_now_iso()
            conn.execute(
                """
                INSERT INTO pointers (track, stage_id, pointer_name, snapshot_id, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(track, stage_id, pointer_name)
                DO UPDATE SET snapshot_id = excluded.snapshot_id, updated_at = excluded.updated_at
                """,
                (track, stage_id, pointer_name, snapshot_id, now),
            )
            return {
                'track': track,
                'stage_id': stage_id,
                'pointer_name': pointer_name,
                'snapshot_id': snapshot_id,
                'updated_at': now,
            }

    def pin_snapshot(self, snapshot_id: str, pinned: bool = True) -> dict[str, Any]:
        """Mark or unmark a snapshot as pinned so pruning will never delete it."""
        with self._tx() as conn:
            cur = conn.execute(
                'UPDATE snapshots SET pinned = ? WHERE id = ?',
                (1 if pinned else 0, snapshot_id),
            )
            if cur.rowcount == 0:
                raise ValueError(f'Unknown snapshot_id: {snapshot_id!r}')
            row = conn.execute('SELECT * FROM snapshots WHERE id = ?', (snapshot_id,)).fetchone()
            return _decode_snapshot(row)

    def diff_snapshots(self, snap_a_id: str, snap_b_id: str) -> dict[str, Any]:
        """Compare two snapshots, reporting numeric metric deltas and upstream/config/code diffs."""
        snap_a = self.get_snapshot(snap_a_id)
        if snap_a is None:
            raise ValueError(f'Unknown snapshot_id: {snap_a_id!r}')
        snap_b = self.get_snapshot(snap_b_id)
        if snap_b is None:
            raise ValueError(f'Unknown snapshot_id: {snap_b_id!r}')

        # Compute deltas for numeric metrics shared or present in either snapshot.
        metric_deltas: dict[str, dict[str, Any]] = {}
        metrics_a = snap_a.get('metrics') or {}
        metrics_b = snap_b.get('metrics') or {}
        for key in sorted(set(metrics_a) | set(metrics_b)):
            va = metrics_a.get(key)
            vb = metrics_b.get(key)
            if _is_numeric(va) and _is_numeric(vb):
                metric_deltas[key] = {'a': va, 'b': vb, 'delta': vb - va}

        # Identify upstream snapshot reference changes.
        upstream_diffs: dict[str, dict[str, Any]] = {}
        refs_a = snap_a.get('upstream_refs') or {}
        refs_b = snap_b.get('upstream_refs') or {}
        for stage_key in sorted(set(refs_a) | set(refs_b)):
            ra = refs_a.get(stage_key)
            rb = refs_b.get(stage_key)
            if ra != rb:
                upstream_diffs[stage_key] = {'a': ra, 'b': rb}

        return {
            'snap_a': snap_a_id,
            'snap_b': snap_b_id,
            'track_a': snap_a['track'],
            'track_b': snap_b['track'],
            'stage_a': snap_a['stage_id'],
            'stage_b': snap_b['stage_id'],
            'version_a': snap_a['version'],
            'version_b': snap_b['version'],
            'status_a': snap_a['status'],
            'status_b': snap_b['status'],
            'metric_deltas': metric_deltas,
            'upstream_ref_diffs': upstream_diffs,
            'config_hash_changed': snap_a['config_hash'] != snap_b['config_hash'],
            'config_hash': {'a': snap_a['config_hash'], 'b': snap_b['config_hash']},
            'code_sha_changed': snap_a['code_sha'] != snap_b['code_sha'],
            'code_sha': {'a': snap_a['code_sha'], 'b': snap_b['code_sha']},
        }

    def prune_snapshots(self, track: str, stage_id: str, *, keep_last: int = 10) -> list[str]:
        """Delete old snapshots beyond `keep_last`, preserving pinned and pointer-referenced ones."""
        keep_n = max(0, int(keep_last))
        with self._tx() as conn:
            rows = conn.execute(
                'SELECT * FROM snapshots WHERE track = ? AND stage_id = ? ORDER BY version DESC',
                (track, stage_id),
            ).fetchall()
            pointer_rows = conn.execute('SELECT snapshot_id FROM pointers').fetchall()
            protected = {r['snapshot_id'] for r in pointer_rows}
            for idx, row in enumerate(rows):
                if idx < keep_n or int(row['pinned']) != 0:
                    protected.add(row['id'])

            # Remove unreferenced artifact directories and DB rows.
            deleted_ids: list[str] = []
            stages_root_resolved = self.stages_dir.resolve()
            for row in rows:
                snap_id = row['id']
                if snap_id in protected:
                    continue
                artifact_path = Path(row['artifact_dir'])
                try:
                    resolved = artifact_path.resolve()
                    if resolved.is_dir() and resolved.is_relative_to(stages_root_resolved):
                        shutil.rmtree(resolved, ignore_errors=True)
                except OSError:
                    pass
                conn.execute('DELETE FROM snapshots WHERE id = ?', (snap_id,))
                deleted_ids.append(snap_id)

            return deleted_ids

    # ── Pipeline Runs ────────────────────────────────────────────────────────────

    def create_run(
        self,
        track: str,
        from_stage: str,
        to_stage: str,
        *,
        params: dict[str, Any] | None = None,
        pinned_inputs: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Create a new pipeline run ledger entry and initialize its log file."""
        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.strftime('%Y-%m-%dT%H:%M:%SZ')
        run_id = f"run_{now_dt.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"

        run_dir = self.runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / 'run.log'
        log_path.touch(exist_ok=True)

        params_dict = dict(params or {})
        pinned_dict = dict(pinned_inputs or {})

        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO pipeline_runs (
                    run_id, track, from_stage, to_stage, status, current_stage,
                    stage_results_json, params_json, pinned_inputs_json,
                    error, active_job_id, log_path, created_at, updated_at, finished_at
                ) VALUES (?, ?, ?, ?, 'running', ?, '{}', ?, ?, NULL, NULL, ?, ?, ?, NULL)
                """,
                (
                    run_id,
                    track,
                    from_stage,
                    to_stage,
                    from_stage,
                    json.dumps(params_dict, sort_keys=True, default=str),
                    json.dumps(pinned_dict, sort_keys=True),
                    str(log_path),
                    now_iso,
                    now_iso,
                ),
            )
            row = conn.execute('SELECT * FROM pipeline_runs WHERE run_id = ?', (run_id,)).fetchone()
            return _decode_run(row)

    def update_run(self, run_id: str, **fields: Any) -> dict[str, Any]:
        """Update selected fields on a pipeline run and bump `updated_at`."""
        if not fields:
            existing = self.get_run(run_id)
            if existing is None:
                raise ValueError(f'Unknown run_id: {run_id!r}')
            return existing

        # Translate high-level field names to SQLite columns and validate keys.
        assignments: list[str] = []
        values: list[Any] = []
        for key, value in fields.items():
            if key in _RUN_JSON_FIELDS:
                col = _RUN_JSON_FIELDS[key]
                assignments.append(f'{col} = ?')
                values.append(json.dumps(value, sort_keys=True, default=str))
            elif key in _RUN_SCALAR_FIELDS:
                assignments.append(f'{key} = ?')
                values.append(value)
            else:
                raise ValueError(f'Unsupported pipeline_runs field: {key!r}')

        assignments.append('updated_at = ?')
        values.append(utc_now_iso())
        values.append(run_id)

        with self._tx() as conn:
            cur = conn.execute(
                f"UPDATE pipeline_runs SET {', '.join(assignments)} WHERE run_id = ?",
                values,
            )
            if cur.rowcount == 0:
                raise ValueError(f'Unknown run_id: {run_id!r}')
            row = conn.execute('SELECT * FROM pipeline_runs WHERE run_id = ?', (run_id,)).fetchone()
            return _decode_run(row)

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        """Fetch a single pipeline run by `run_id`, or None if missing."""
        with self._tx() as conn:
            row = conn.execute('SELECT * FROM pipeline_runs WHERE run_id = ?', (run_id,)).fetchone()
            return _decode_run(row) if row is not None else None

    def list_runs(self, track: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        """List recent pipeline runs ordered newest-first, optionally filtered by track."""
        lim = max(1, int(limit))
        with self._tx() as conn:
            if track is not None:
                rows = conn.execute(
                    'SELECT * FROM pipeline_runs WHERE track = ? ORDER BY created_at DESC, rowid DESC LIMIT ?',
                    (track, lim),
                ).fetchall()
            else:
                rows = conn.execute(
                    'SELECT * FROM pipeline_runs ORDER BY created_at DESC, rowid DESC LIMIT ?',
                    (lim,),
                ).fetchall()
            return [_decode_run(r) for r in rows]

    def list_pending_agent_runs(self, track: str | None = None) -> list[dict[str, Any]]:
        """List all runs currently paused in `awaiting_agent` state."""
        with self._tx() as conn:
            if track is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM pipeline_runs
                    WHERE status = 'awaiting_agent' AND track = ?
                    ORDER BY updated_at DESC, rowid DESC
                    """,
                    (track,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM pipeline_runs
                    WHERE status = 'awaiting_agent'
                    ORDER BY updated_at DESC, rowid DESC
                    """
                ).fetchall()
            return [_decode_run(r) for r in rows]

    # ── Verdict Cache ────────────────────────────────────────────────────────────

    @staticmethod
    def make_verdict_key(turn_id: str, rubric_hash: str, catalog_hash: str) -> str:
        """Compute the canonical cache key for a `(turn_id, rubric_hash, catalog_hash)` triple."""
        raw = f'{turn_id}\x1f{rubric_hash}\x1f{catalog_hash}'.encode('utf-8')
        return hashlib.sha256(raw).hexdigest()

    def get_verdicts_by_keys(self, keys: Sequence[str]) -> dict[str, dict[str, Any]]:
        """Fetch cached verdicts matching `keys` in batched SQL queries."""
        unique_keys = list(dict.fromkeys(str(k) for k in keys))
        if not unique_keys:
            return {}

        results: dict[str, dict[str, Any]] = {}
        with self._tx() as conn:
            for offset in range(0, len(unique_keys), 500):
                batch = unique_keys[offset : offset + 500]
                placeholders = ','.join('?' for _ in batch)
                rows = conn.execute(
                    f'SELECT * FROM verdict_cache WHERE cache_key IN ({placeholders})',
                    batch,
                ).fetchall()
                for row in rows:
                    results[row['cache_key']] = {
                        'cache_key': row['cache_key'],
                        'turn_id': row['turn_id'],
                        'rubric_hash': row['rubric_hash'],
                        'catalog_hash': row['catalog_hash'],
                        'verdict': row['verdict'],
                        'payload': json.loads(row['payload_json']),
                        'worker_model': row['worker_model'],
                        'created_at': row['created_at'],
                    }
        return results

    def put_verdicts(self, rows: Sequence[dict[str, Any]]) -> int:
        """Upsert verdict cache entries and return the number of rows written."""
        if not rows:
            return 0

        now = utc_now_iso()
        prepared: list[tuple[str, str, str, str, str, str, str, str]] = []
        for item in rows:
            turn_id = str(item['turn_id'])
            rubric_hash = str(item['rubric_hash'])
            catalog_hash = str(item['catalog_hash'])
            cache_key = str(item.get('cache_key') or self.make_verdict_key(turn_id, rubric_hash, catalog_hash))
            verdict = str(item['verdict'])
            if 'payload_json' in item and isinstance(item['payload_json'], str):
                payload_json = item['payload_json']
            else:
                payload_json = json.dumps(item.get('payload', {}), sort_keys=True, default=str)
            worker_model = str(item.get('worker_model', ''))
            created_at = str(item.get('created_at') or now)
            prepared.append((cache_key, turn_id, rubric_hash, catalog_hash, verdict, payload_json, worker_model, created_at))

        with self._tx() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO verdict_cache (
                    cache_key, turn_id, rubric_hash, catalog_hash,
                    verdict, payload_json, worker_model, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                prepared,
            )
        return len(prepared)

    # ── Sticky Split Assignments ─────────────────────────────────────────────────

    @staticmethod
    def _parse_category_entry(raw: Any) -> tuple[str, str, str]:
        """Normalize a category spec (`(domain, pattern)` or `'domain:pattern'`) into `(domain, pattern, category)`."""
        if raw is None:
            return '', '', ''
        if isinstance(raw, (tuple, list)) and len(raw) >= 2:
            dom = str(raw[0] or '').strip()
            pat = str(raw[1] or '').strip()
            cat = f'{dom}:{pat}' if (dom and pat) else (dom or pat)
            return dom, pat, cat
        text = str(raw).strip()
        if ':' in text:
            dom, pat = text.split(':', 1)
            dom, pat = dom.strip(), pat.strip()
            cat = f'{dom}:{pat}' if (dom and pat) else (dom or pat)
            return dom, pat, cat
        return text, '', text

    def reset_split_assignments(self, track: str | None = None) -> int:
        """Delete sticky split assignments (for one `track` or all tracks) and return rows deleted."""
        with self._tx() as conn:
            if track is None:
                cur = conn.execute('DELETE FROM split_assignments')
            else:
                cur = conn.execute('DELETE FROM split_assignments WHERE track = ?', (track,))
            return int(cur.rowcount)

    def get_split_assignments(self, track: str) -> dict[str, dict[str, str]]:
        """Return stored `item_key -> {split, domain, pattern, category}` mapping for `track`."""
        with self._tx() as conn:
            rows = conn.execute(
                'SELECT item_key, split, domain, pattern, category FROM split_assignments WHERE track = ? ORDER BY item_key',
                (track,),
            ).fetchall()
            return {
                str(r['item_key']): {
                    'split': str(r['split']),
                    'domain': str(r['domain'] or ''),
                    'pattern': str(r['pattern'] or ''),
                    'category': str(r['category'] or ''),
                }
                for r in rows
            }

    def get_or_assign_splits(
        self,
        track: str,
        item_keys: Sequence[str],
        *,
        ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
        seed: int = 42,
        force_splits: Mapping[str, str] | None = None,
        categories: Mapping[str, tuple[str, str] | str] | None = None,
    ) -> dict[str, str]:
        """Return sticky train/val/test splits; existing DB assignments are never modified."""
        if len(ratios) != 3 or any(r < 0 for r in ratios) or sum(ratios) <= 0:
            raise ValueError(f'ratios must be three non-negative numbers summing > 0, got {ratios!r}')

        total_ratio = float(sum(ratios))
        norm_ratios = {split: float(r) / total_ratio for split, r in zip(_VALID_SPLITS, ratios)}
        unique_keys = list(dict.fromkeys(str(k) for k in item_keys))
        if not unique_keys:
            return {}

        cat_map = categories or {}
        parsed_cats: dict[str, tuple[str, str, str]] = {
            key: self._parse_category_entry(cat_map.get(key))
            for key in unique_keys
        }

        with self._tx() as conn:
            # Load existing sticky assignments for the requested keys.
            assigned: dict[str, str] = {}
            for offset in range(0, len(unique_keys), 500):
                batch = unique_keys[offset : offset + 500]
                placeholders = ','.join('?' for _ in batch)
                rows = conn.execute(
                    f'SELECT item_key, split FROM split_assignments WHERE track = ? AND item_key IN ({placeholders})',
                    [track, *batch],
                ).fetchall()
                for row in rows:
                    assigned[row['item_key']] = row['split']

            unseen = [k for k in unique_keys if k not in assigned]
            if not unseen:
                return {k: assigned[k] for k in unique_keys}

            # Count current track totals and per-stratum totals so incremental assignments preserve target ratios.
            counts = {s: 0 for s in _VALID_SPLITS}
            stratum_counts: dict[str, dict[str, int]] = {}
            for row in conn.execute(
                'SELECT split, category, COUNT(*) AS cnt FROM split_assignments WHERE track = ? GROUP BY split, category',
                (track,),
            ).fetchall():
                sp = row['split']
                cat = str(row['category'] or '')
                cnt = int(row['cnt'])
                if sp in counts:
                    counts[sp] += cnt
                    st_bucket = stratum_counts.setdefault(cat, {s: 0 for s in _VALID_SPLITS})
                    st_bucket[sp] += cnt

            # Apply force_splits first for unseen items only, then deterministically balance the rest.
            now = utc_now_iso()
            new_rows: list[tuple[str, str, str, str, str, str, str]] = []
            unforced: list[str] = []
            forced_map = force_splits or {}

            for key in unseen:
                dom, pat, cat = parsed_cats[key]
                if key in forced_map:
                    forced_split = str(forced_map[key])
                    if forced_split not in _VALID_SPLITS:
                        raise ValueError(f'Invalid split {forced_split!r} for key {key!r}; expected {_VALID_SPLITS}')
                    assigned[key] = forced_split
                    counts[forced_split] += 1
                    st_bucket = stratum_counts.setdefault(cat, {s: 0 for s in _VALID_SPLITS})
                    st_bucket[forced_split] += 1
                    new_rows.append((track, key, forced_split, dom, pat, cat, now))
                else:
                    unforced.append(key)

            # Sort unforced keys by (category, seeded hash) for order-independent, deterministic stratified assignment.
            use_stratified = categories is not None
            unforced.sort(
                key=lambda k: (
                    parsed_cats[k][2] if use_stratified else '',
                    hashlib.sha256(f'{seed}:{track}:{k}'.encode('utf-8')).hexdigest(),
                )
            )
            eligible_splits = [s for s in _VALID_SPLITS if norm_ratios[s] > 0.0]

            for key in unforced:
                dom, pat, cat = parsed_cats[key]
                next_global = sum(counts.values()) + 1
                if use_stratified:
                    st_bucket = stratum_counts.setdefault(cat, {s: 0 for s in _VALID_SPLITS})
                    next_stratum = sum(st_bucket.values()) + 1
                    chosen = max(
                        eligible_splits,
                        key=lambda s: (
                            (norm_ratios[s] * next_stratum - st_bucket[s])
                            + (norm_ratios[s] * next_global - counts[s])
                        ),
                    )
                    st_bucket[chosen] += 1
                else:
                    chosen = max(
                        eligible_splits,
                        key=lambda s: norm_ratios[s] * next_global - counts[s],
                    )
                assigned[key] = chosen
                counts[chosen] += 1
                new_rows.append((track, key, chosen, dom, pat, cat, now))

            conn.executemany(
                'INSERT OR IGNORE INTO split_assignments (track, item_key, split, domain, pattern, category, created_at) '
                'VALUES (?, ?, ?, ?, ?, ?, ?)',
                new_rows,
            )

            return {k: assigned[k] for k in unique_keys}

    # ── Snapshot Notes & Naming ──────────────────────────────────────────────────

    def update_snapshot_note(
        self,
        snapshot_id: str,
        note: str | None = None,
        *,
        version_label: str | None = None,
        name: str | None = None,
    ) -> dict[str, Any]:
        """Update `note`, `version_label`, and/or `name` on a snapshot in SQLite and its `manifest.json`."""
        with self._tx() as conn:
            row = conn.execute('SELECT * FROM snapshots WHERE id = ?', (snapshot_id,)).fetchone()
            if row is None:
                raise ValueError(f'Unknown snapshot_id: {snapshot_id!r}')
            existing = _decode_snapshot(row)
            new_note = existing['note'] if note is None else str(note or '')
            new_vlabel = (
                existing['version_label'] if version_label is None else normalize_version_label(version_label)
            )
            new_name = existing['name'] if name is None else str(name or '').strip()
            conn.execute(
                'UPDATE snapshots SET note = ?, version_label = ?, name = ? WHERE id = ?',
                (new_note, new_vlabel, new_name, snapshot_id),
            )
            refreshed = conn.execute('SELECT * FROM snapshots WHERE id = ?', (snapshot_id,)).fetchone()
            snap = _decode_snapshot(refreshed)
        manifest_path = Path(snap['artifact_dir']) / 'manifest.json'
        if manifest_path.is_file():
            try:
                _atomic_write_json(manifest_path, snap)
            except OSError:
                pass
        return snap

    def suggest_next_version(self, track: str = 'agentic') -> dict[str, str]:
        """Return `{current, next_minor, next_major}` derived from the highest Major.Minor version on `track`."""
        best: tuple[int, int] | None = None
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT version_label FROM snapshots WHERE track = ? AND version_label != ''",
                (str(track),),
            ).fetchall()
            for r in rows:
                parsed = parse_major_minor(r['version_label'])
                if parsed is not None and (best is None or parsed > best):
                    best = parsed
        if best is None:
            return {'current': '', 'next_minor': '1.0', 'next_major': '1.0'}
        major, minor = best
        return {
            'current': f'{major}.{minor}',
            'next_minor': f'{major}.{minor + 1}',
            'next_major': f'{major + 1}.0',
        }

    # ── Per-Model Version Registry ───────────────────────────────────────────────

    @staticmethod
    def _decode_model_version(row: sqlite3.Row) -> dict[str, Any]:
        keys = set(row.keys())
        try:
            card = json.loads(row['card_json'])
        except (TypeError, ValueError):
            card = {}
        if not isinstance(card, dict):
            card = {}
        vlabel = str(row['version_label'] or '') if 'version_label' in keys else str(card.get('version_label') or '')
        name = str(row['name'] or '') if 'name' in keys else str(card.get('name') or '')
        if vlabel and not card.get('version_label'):
            card['version_label'] = vlabel
        if name and not card.get('name'):
            card['name'] = name
        return {
            'model_id': row['model_id'],
            'model_type': row['model_type'],
            'version': int(row['version']),
            'version_label': vlabel,
            'name': name,
            'display_name': format_display_name(vlabel, name, row['model_id']),
            'artifact_dir': row['artifact_dir'],
            'weights_sha256': row['weights_sha256'],
            'size_mb': row['size_mb'],
            'backbone': row['backbone'],
            'arch': row['arch'],
            'context_mode': row['context_mode'],
            'catalog_hash': row['catalog_hash'],
            'train_loss': row['train_loss'],
            'val_loss': row['val_loss'],
            'accuracy': row['accuracy'],
            'primary_metric': row['primary_metric'],
            'train_samples': row['train_samples'],
            'val_samples': row['val_samples'],
            'test_samples': row['test_samples'],
            'note': row['note'],
            'pinned': bool(row['pinned']),
            'created_at': row['created_at'],
            'card': card,
            'metrics': card.get('metrics') or {},
            'samples': card.get('samples') or {},
            'compatibility': card.get('compatibility') or {},
            'training': card.get('training') or {},
            'lineage': card.get('lineage') or {},
            'runtime': card.get('runtime') or {},
        }

    def register_model_version(
        self,
        model_type: str,
        artifact_dir: Path,
        card: Mapping[str, Any] | None = None,
        *,
        model_id: str | None = None,
        note: str | None = None,
        pinned: bool | None = None,
        version_label: str | None = None,
        name: str | None = None,
        deduplicate_sha: bool = True,
        write_card: bool = True,
    ) -> dict[str, Any]:
        """Register an exported model directory in `model_versions` with SHA-256 deduplication."""
        folder = Path(artifact_dir)
        mtype = str(model_type).strip().lower()
        disk_card = read_model_card(folder) or {}
        merged_in: dict[str, Any] = {**disk_card, **dict(card or {})}
        if note is not None:
            merged_in['note'] = str(note)
        if pinned is not None:
            merged_in['pinned'] = bool(pinned)
        if version_label is not None:
            merged_in['version_label'] = normalize_version_label(version_label)
        elif merged_in.get('version_label'):
            merged_in['version_label'] = normalize_version_label(merged_in['version_label'])
        if name is not None:
            merged_in['name'] = str(name).strip()
        elif merged_in.get('name'):
            merged_in['name'] = str(merged_in['name']).strip()

        weights_sha = str(merged_in.get('weights_sha256') or compute_weights_sha256(folder))
        if weights_sha:
            merged_in['weights_sha256'] = weights_sha

        with self._tx() as conn:
            # Deduplicate identical exported weights so partial retrains never mint redundant versions.
            if deduplicate_sha and weights_sha:
                existing = conn.execute(
                    'SELECT * FROM model_versions WHERE model_type = ? AND weights_sha256 = ? ORDER BY version DESC LIMIT 1',
                    (mtype, weights_sha),
                ).fetchone()
                if existing is not None:
                    decoded = self._decode_model_version(existing)
                    # Backfill missing note/name/version_label/metrics/samples on the existing row if newly supplied.
                    ex_card = dict(decoded['card'])
                    changed = False
                    if note and not decoded['note']:
                        ex_card['note'] = str(note)
                        changed = True
                    if merged_in.get('version_label') and not decoded['version_label']:
                        ex_card['version_label'] = str(merged_in['version_label'])
                        changed = True
                    if merged_in.get('name') and not decoded['name']:
                        ex_card['name'] = str(merged_in['name'])
                        changed = True
                    new_norm = normalize_model_card(mtype, decoded['model_id'], merged_in, dir_path=folder)
                    for mk in ('train_loss', 'val_loss', 'accuracy'):
                        if ex_card.get('metrics', {}).get(mk) is None and new_norm['metrics'].get(mk) is not None:
                            ex_card.setdefault('metrics', {})[mk] = new_norm['metrics'][mk]
                            changed = True
                    if new_norm['metrics'].get('breakdown') and not ex_card.get('metrics', {}).get('breakdown'):
                        ex_card.setdefault('metrics', {})['breakdown'] = new_norm['metrics']['breakdown']
                        changed = True
                    for sk in ('train', 'val', 'test'):
                        if ex_card.get('samples', {}).get(sk) is None and new_norm['samples'].get(sk) is not None:
                            ex_card.setdefault('samples', {})[sk] = new_norm['samples'][sk]
                            changed = True
                    if changed:
                        ex_card = normalize_model_card(mtype, decoded['model_id'], ex_card, dir_path=folder)
                        ex_card['version'] = decoded['version']
                        conn.execute(
                            """
                            UPDATE model_versions
                            SET version_label = ?, name = ?,
                                train_loss = ?, val_loss = ?, accuracy = ?,
                                train_samples = ?, val_samples = ?, test_samples = ?,
                                note = ?, card_json = ?
                            WHERE model_id = ?
                            """,
                            (
                                str(ex_card.get('version_label') or ''),
                                str(ex_card.get('name') or ''),
                                ex_card['metrics'].get('train_loss'),
                                ex_card['metrics'].get('val_loss'),
                                ex_card['metrics'].get('accuracy'),
                                ex_card['samples'].get('train'),
                                ex_card['samples'].get('val'),
                                ex_card['samples'].get('test'),
                                ex_card['note'],
                                json.dumps(ex_card, sort_keys=True, default=str),
                                decoded['model_id'],
                            ),
                        )
                        if write_card and Path(decoded['artifact_dir']).is_dir():
                            write_model_card(Path(decoded['artifact_dir']), ex_card)
                        refreshed = conn.execute(
                            'SELECT * FROM model_versions WHERE model_id = ?', (decoded['model_id'],)
                        ).fetchone()
                        decoded = self._decode_model_version(refreshed)
                    if write_card and folder.is_dir() and folder.resolve() != Path(decoded['artifact_dir']).resolve():
                        write_model_card(folder, decoded['card'])
                    decoded['deduplicated'] = True
                    return decoded

            row_max = conn.execute(
                'SELECT COALESCE(MAX(version), 0) AS max_ver FROM model_versions WHERE model_type = ?',
                (mtype,),
            ).fetchone()
            version = int(row_max['max_ver']) + 1
            now_dt = datetime.now(timezone.utc)
            created_at = str(merged_in.get('created_at') or now_dt.strftime('%Y-%m-%dT%H:%M:%SZ'))
            stamp = now_dt.strftime('%Y%m%d_%H%M%S')
            short_h = (weights_sha or hash_dict({'type': mtype, 'dir': str(folder), 'v': version}))[:8]
            final_id = str(model_id).strip() if model_id else f'{mtype}_v{version:04d}_{stamp}_{short_h}'

            norm = normalize_model_card(mtype, final_id, {**merged_in, 'created_at': created_at}, dir_path=folder)
            norm['version'] = version
            norm['model_id'] = final_id

            if write_card and folder.is_dir():
                write_model_card(folder, norm)

            compat = norm.get('compatibility') or {}
            metrics = norm.get('metrics') or {}
            samples = norm.get('samples') or {}
            conn.execute(
                """
                INSERT INTO model_versions (
                    model_id, model_type, version, version_label, name, artifact_dir, weights_sha256, size_mb,
                    backbone, arch, context_mode, catalog_hash,
                    train_loss, val_loss, accuracy, primary_metric,
                    train_samples, val_samples, test_samples,
                    note, pinned, created_at, card_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    final_id,
                    mtype,
                    version,
                    str(norm.get('version_label') or ''),
                    str(norm.get('name') or ''),
                    str(folder),
                    str(norm.get('weights_sha256') or ''),
                    norm.get('size_mb'),
                    str(norm.get('backbone') or ''),
                    str(norm.get('arch') or mtype),
                    str(compat.get('context_mode') or ''),
                    str(compat.get('catalog_hash') or ''),
                    metrics.get('train_loss'),
                    metrics.get('val_loss'),
                    metrics.get('accuracy'),
                    str(metrics.get('primary_metric') or ''),
                    samples.get('train'),
                    samples.get('val'),
                    samples.get('test'),
                    str(norm.get('note') or ''),
                    1 if norm.get('pinned') else 0,
                    created_at,
                    json.dumps(norm, sort_keys=True, default=str),
                ),
            )
            inserted = conn.execute('SELECT * FROM model_versions WHERE model_id = ?', (final_id,)).fetchone()
            decoded = self._decode_model_version(inserted)
            decoded['deduplicated'] = False
            return decoded

    def get_model_version(self, model_id: str) -> dict[str, Any] | None:
        """Fetch a single workstation model version by `model_id`."""
        with self._tx() as conn:
            row = conn.execute('SELECT * FROM model_versions WHERE model_id = ?', (str(model_id),)).fetchone()
            return self._decode_model_version(row) if row is not None else None

    def find_model_by_sha(self, model_type: str, weights_sha256: str) -> dict[str, Any] | None:
        """Find the newest workstation model version matching `(model_type, weights_sha256)`."""
        if not weights_sha256:
            return None
        with self._tx() as conn:
            row = conn.execute(
                'SELECT * FROM model_versions WHERE model_type = ? AND weights_sha256 = ? ORDER BY version DESC LIMIT 1',
                (str(model_type).strip().lower(), str(weights_sha256)),
            ).fetchone()
            return self._decode_model_version(row) if row is not None else None

    def list_model_versions(self, model_type: str | None = None, *, limit: int = 200) -> list[dict[str, Any]]:
        """List workstation model versions newest-first, optionally filtered by `model_type`."""
        lim = max(1, int(limit))
        with self._tx() as conn:
            if model_type:
                rows = conn.execute(
                    'SELECT * FROM model_versions WHERE model_type = ? ORDER BY version DESC LIMIT ?',
                    (str(model_type).strip().lower(), lim),
                ).fetchall()
            else:
                rows = conn.execute(
                    'SELECT * FROM model_versions ORDER BY model_type ASC, version DESC LIMIT ?',
                    (lim,),
                ).fetchall()
            return [self._decode_model_version(r) for r in rows]

    def update_model_version(
        self,
        model_id: str,
        *,
        note: str | None = None,
        pinned: bool | None = None,
        name: str | None = None,
        version_label: str | None = None,
    ) -> dict[str, Any]:
        """Update `note`, `pinned`, `name`, and/or `version_label` on a workstation model version."""
        with self._tx() as conn:
            row = conn.execute('SELECT * FROM model_versions WHERE model_id = ?', (str(model_id),)).fetchone()
            if row is None:
                raise KeyError(f'Unknown model_id: {model_id!r}')
            decoded = self._decode_model_version(row)
            card = dict(decoded['card'])
            new_note = decoded['note'] if note is None else str(note)
            new_pinned = decoded['pinned'] if pinned is None else bool(pinned)
            new_name = decoded['name'] if name is None else str(name).strip()
            new_vlabel = (
                decoded['version_label'] if version_label is None else normalize_version_label(version_label)
            )
            card['note'] = new_note
            card['pinned'] = new_pinned
            card['name'] = new_name
            card['version_label'] = new_vlabel
            conn.execute(
                """
                UPDATE model_versions
                SET note = ?, pinned = ?, name = ?, version_label = ?, card_json = ?
                WHERE model_id = ?
                """,
                (
                    new_note,
                    1 if new_pinned else 0,
                    new_name,
                    new_vlabel,
                    json.dumps(card, sort_keys=True, default=str),
                    str(model_id),
                ),
            )
            refreshed = conn.execute('SELECT * FROM model_versions WHERE model_id = ?', (str(model_id),)).fetchone()
            out = self._decode_model_version(refreshed)
        folder = Path(out['artifact_dir'])
        if folder.is_dir():
            try:
                write_model_card(folder, out['card'])
            except OSError:
                pass
        return out

    def delete_model_version(self, model_id: str) -> dict[str, Any]:
        """Unregister an unpinned workstation model version from `model_versions`."""
        with self._tx() as conn:
            row = conn.execute('SELECT * FROM model_versions WHERE model_id = ?', (str(model_id),)).fetchone()
            if row is None:
                raise KeyError(f'Unknown model_id: {model_id!r}')
            if int(row['pinned']) != 0:
                raise ValueError(f'Model {model_id!r} is pinned; unpin before deleting')
            conn.execute('DELETE FROM model_versions WHERE model_id = ?', (str(model_id),))
            return {'deleted': True, 'model_id': str(model_id), 'model_type': row['model_type']}

    # ── Mix-and-Match Combo Evaluations ──────────────────────────────────────────

    @staticmethod
    def make_combo_key(
        stepper_id: str,
        set_state_id: str,
        speak_state_id: str,
        dataset_snapshot_id: str = '',
    ) -> str:
        """Compute deterministic cache key for a 3-specialist agentic combo evaluation."""
        return hash_dict({
            'stepper_id': str(stepper_id),
            'set_state_id': str(set_state_id),
            'speak_state_id': str(speak_state_id),
            'dataset_snapshot_id': str(dataset_snapshot_id or ''),
        })

    @staticmethod
    def _decode_combo_eval(row: sqlite3.Row) -> dict[str, Any]:
        keys = set(row.keys())
        test_raw = json.loads(row['test_eval_json']) if ('test_eval_json' in keys and row['test_eval_json']) else {}
        e2e_raw = json.loads(row['e2e_json']) if row['e2e_json'] else {}
        golden_raw = json.loads(row['golden_real_json']) if row['golden_real_json'] else {}
        test_eval = test_raw if test_raw else synthesize_legacy_test_eval(e2e_raw, golden_raw)
        return {
            'combo_key': row['combo_key'],
            'track': row['track'],
            'stepper_id': row['stepper_id'],
            'set_state_id': row['set_state_id'],
            'speak_state_id': row['speak_state_id'],
            'dataset_snapshot_id': row['dataset_snapshot_id'],
            'test_eval': test_eval,
            'e2e_eval': e2e_raw,
            'golden_real_eval': golden_raw,
            'latency_summary': json.loads(row['latency_json']) if row['latency_json'] else {},
            'evaluated_at': row['evaluated_at'],
        }

    def record_combo_eval(
        self,
        stepper_id: str,
        set_state_id: str,
        speak_state_id: str,
        *,
        test_eval: Mapping[str, Any] | None = None,
        e2e: Mapping[str, Any] | None = None,
        golden_real: Mapping[str, Any] | None = None,
        latency: Mapping[str, Any] | None = None,
        dataset_snapshot_id: str = '',
        track: str = 'agentic',
    ) -> dict[str, Any]:
        """Insert or update a cached OpenVINO mix-and-match combo evaluation."""
        combo_key = self.make_combo_key(stepper_id, set_state_id, speak_state_id, dataset_snapshot_id)
        now = utc_now_iso()
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO combo_evals (
                    combo_key, track, stepper_id, set_state_id, speak_state_id,
                    dataset_snapshot_id, test_eval_json, e2e_json, golden_real_json, latency_json, evaluated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(combo_key) DO UPDATE SET
                    test_eval_json = excluded.test_eval_json,
                    e2e_json = excluded.e2e_json,
                    golden_real_json = excluded.golden_real_json,
                    latency_json = excluded.latency_json,
                    evaluated_at = excluded.evaluated_at
                """,
                (
                    combo_key,
                    str(track),
                    str(stepper_id),
                    str(set_state_id),
                    str(speak_state_id),
                    str(dataset_snapshot_id or ''),
                    json.dumps(dict(test_eval or {}), sort_keys=True, default=str),
                    json.dumps(dict(e2e or {}), sort_keys=True, default=str),
                    json.dumps(dict(golden_real or {}), sort_keys=True, default=str),
                    json.dumps(dict(latency or {}), sort_keys=True, default=str),
                    now,
                ),
            )
            row = conn.execute('SELECT * FROM combo_evals WHERE combo_key = ?', (combo_key,)).fetchone()
            return self._decode_combo_eval(row)

    def get_combo_eval(
        self,
        stepper_id: str,
        set_state_id: str,
        speak_state_id: str,
        *,
        dataset_snapshot_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Look up a cached combo evaluation by `(stepper_id, set_state_id, speak_state_id)`."""
        with self._tx() as conn:
            if dataset_snapshot_id is not None:
                key = self.make_combo_key(stepper_id, set_state_id, speak_state_id, dataset_snapshot_id)
                row = conn.execute('SELECT * FROM combo_evals WHERE combo_key = ?', (key,)).fetchone()
                if row is not None:
                    return self._decode_combo_eval(row)
            row = conn.execute(
                """
                SELECT * FROM combo_evals
                WHERE stepper_id = ? AND set_state_id = ? AND speak_state_id = ?
                ORDER BY evaluated_at DESC LIMIT 1
                """,
                (str(stepper_id), str(set_state_id), str(speak_state_id)),
            ).fetchone()
            return self._decode_combo_eval(row) if row is not None else None

    def list_combo_evals(self, *, limit: int = 50) -> list[dict[str, Any]]:
        """List recent cached combo evaluations ordered newest-first."""
        with self._tx() as conn:
            rows = conn.execute(
                'SELECT * FROM combo_evals ORDER BY evaluated_at DESC LIMIT ?',
                (max(1, int(limit)),),
            ).fetchall()
            return [self._decode_combo_eval(r) for r in rows]


def synthesize_legacy_test_eval(
    e2e_eval: Mapping[str, Any] | None,
    golden_real_eval: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Build a read-only `test_eval` dict from legacy `golden_real_eval` / `e2e_eval` payloads."""
    golden = golden_real_eval if isinstance(golden_real_eval, Mapping) else {}
    e2e = e2e_eval if isinstance(e2e_eval, Mapping) else {}
    if not golden and not e2e:
        return {}

    def _norm_slice(src: Mapping[str, Any]) -> dict[str, Any]:
        total = src.get('total', src.get('episodes'))
        sr = src.get('success_rate')
        passed = src.get('passed')
        if passed is None and isinstance(total, (int, float)) and isinstance(sr, (int, float)):
            passed = round(float(total) * float(sr))
        wm = src.get('world_match_rate', src.get('world_match'))
        sm = src.get('spoken_match_rate', src.get('speech_match'))
        out: dict[str, Any] = {}
        if total is not None:
            out['total'] = total
            out['episodes'] = total
        if passed is not None:
            out['passed'] = passed
        if sr is not None:
            out['success_rate'] = sr
        if wm is not None:
            out['world_match_rate'] = wm
            out['world_match'] = wm
        if sm is not None:
            out['spoken_match_rate'] = sm
            out['speech_match'] = sm
        for k in ('zero_unintended', 'avg_reward', 'avg_ms_per_episode'):
            if src.get(k) is not None:
                out[k] = src[k]
        return out

    primary = golden if golden else e2e
    out = _norm_slice(primary)
    if out.get('avg_ms_per_episode') is None and e2e.get('avg_ms_per_episode') is not None:
        out['avg_ms_per_episode'] = e2e['avg_ms_per_episode']
    by_source: dict[str, Any] = {}
    if golden:
        by_source['real'] = _norm_slice(golden)
    if e2e:
        by_source['sim'] = _norm_slice(e2e)
    if by_source:
        out['by_source'] = by_source
    out['is_legacy_fallback'] = True
    return out


make_verdict_key = StageStore.make_verdict_key

