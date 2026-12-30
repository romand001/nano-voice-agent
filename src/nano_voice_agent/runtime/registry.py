"""Unified per-model-type versioned artifact registry, compatibility checks, and active slot management."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import tarfile
import tempfile
import threading
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
_MODEL_ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$')
_LFS_POINTER_PREFIX = b'version https://git-lfs.github.com/spec/'
_REGISTRY_LOCK = threading.RLock()

# Canonical specification for every local neural model type across Agentic and Cascade harness modes.
MODEL_TYPE_SPECS: dict[str, dict[str, Any]] = {
    'trigger': {
        'label': 'Trigger Gate',
        'short_label': 'Trigger',
        'required_files': ('meta.json', 'trigger.onnx', 'trigger-tokenizer.json'),
        'default_dirs': {'default': Path('data') / 'exported' / 'agentic' / 'trigger'},
        'env_vars': ('AGENTIC_TRIGGER_MODEL_DIR', 'TRIGGER_MODEL_DIR'),
        'harnesses': ('agentic', 'cascade'),
        'primary_metric': 'gate_accuracy',
    },
    'stepper': {
        'label': 'StepPlanner',
        'short_label': 'StepPlanner',
        'required_files': ('meta.json', 'stepper.onnx', 'stepper-tokenizer.json'),
        'alt_required_files': (('meta.json', 'planner.onnx', 'planner-tokenizer.json'),),
        'default_dirs': {'default': Path('data') / 'exported' / 'agentic' / 'stepper'},
        'env_vars': ('AGENTIC_PLANNER_MODEL_DIR', 'AGENTIC_STEPPER_MODEL_DIR'),
        'harnesses': ('agentic',),
        'primary_metric': 'val_acc',
    },
    'set_state': {
        'label': 'ParamSelector',
        'short_label': 'ParamSelector',
        'required_files': ('meta.json', 'set_state.onnx', 'set_state-tokenizer.json'),
        'alt_required_files': (('meta.json', 'param.onnx', 'param-tokenizer.json'),),
        'default_dirs': {'default': Path('data') / 'exported' / 'agentic' / 'set_state'},
        'env_vars': ('AGENTIC_PARAM_MODEL_DIR', 'AGENTIC_SET_STATE_MODEL_DIR'),
        'harnesses': ('agentic',),
        'primary_metric': 'val_exact',
    },
    'speak_state': {
        'label': 'ReadoutSelector',
        'short_label': 'ReadoutSelector',
        'required_files': ('meta.json', 'speak_state.onnx', 'speak_state-tokenizer.json'),
        'alt_required_files': (('meta.json', 'readout.onnx', 'readout-tokenizer.json'),),
        'default_dirs': {'default': Path('data') / 'exported' / 'agentic' / 'speak_state'},
        'env_vars': ('AGENTIC_READOUT_MODEL_DIR', 'AGENTIC_SPEAK_STATE_MODEL_DIR'),
        'harnesses': ('agentic', 'cascade'),
        'primary_metric': 'val_exact',
    },
    'entity': {
        'label': 'Entity Selector',
        'short_label': 'Entity',
        'required_files': ('meta.json', 'entity.onnx', 'entity-tokenizer.json'),
        'default_dirs': {'default': Path('data') / 'exported' / 'cascade' / 'entity'},
        'env_vars': ('CASCADE_ENTITY_MODEL_DIR', 'ENTITY_MODEL_DIR'),
        'harnesses': ('cascade',),
        'primary_metric': 'exact_match',
    },
    'action': {
        'label': 'Action Selector',
        'short_label': 'Action',
        'required_files': ('meta.json', 'action.onnx', 'action-tokenizer.json'),
        'default_dirs': {'default': Path('data') / 'exported' / 'cascade' / 'action'},
        'env_vars': ('CASCADE_ACTION_MODEL_DIR', 'ACTION_MODEL_DIR'),
        'harnesses': ('cascade',),
        'primary_metric': 'action_exact_match',
    },
}

MODEL_TYPES: tuple[str, ...] = tuple(MODEL_TYPE_SPECS.keys())

HARNESS_SLOTS: dict[str, tuple[str, ...]] = {
    'agentic': ('trigger', 'stepper', 'set_state', 'speak_state'),
    'cascade': ('trigger', 'entity', 'action', 'speak_state'),
}


def _utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _resolve_root(root: Path | None) -> Path:
    return Path(root) if root is not None else REPO_ROOT


def _resolve_releases_root(releases_root: Path | None, root: Path | None = None) -> Path:
    if releases_root is not None:
        return Path(releases_root)
    return _resolve_root(root) / 'models' / 'releases'


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write UTF-8 JSON to `path` via a unique sibling temp file and `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, default=str) + '\n'
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='wb',
            dir=path.parent,
            prefix=f'.{path.name}.',
            suffix='.tmp',
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(text.encode('utf-8'))
            tmp.flush()
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    """Read a JSON object from `path`, returning `None` if missing or invalid."""
    if not path.is_file():
        return None
    try:
        parsed = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


_MODEL_TYPE_ALIASES: dict[str, str] = {
    'planner': 'stepper',
    'step_planner': 'stepper',
    'param': 'set_state',
    'param_selector': 'set_state',
    'readout': 'speak_state',
    'readout_selector': 'speak_state',
}


def validate_model_type(model_type: str) -> str:
    """Validate and normalize a supported model type name (accepting Scheme 1 aliases)."""
    if not isinstance(model_type, str):
        raise ValueError(f'model_type must be a string, got {type(model_type).__name__}')
    cleaned = model_type.strip().lower()
    cleaned = _MODEL_TYPE_ALIASES.get(cleaned, cleaned)
    if cleaned not in MODEL_TYPE_SPECS:
        raise ValueError(f'Unknown model_type {model_type!r}; expected one of {", ".join(MODEL_TYPES)}')
    return cleaned


def validate_harness_mode(harness_mode: str) -> str:
    """Validate and normalize a supported harness mode name."""
    if not isinstance(harness_mode, str):
        raise ValueError(f'harness_mode must be a string, got {type(harness_mode).__name__}')
    cleaned = harness_mode.strip().lower()
    if cleaned not in HARNESS_SLOTS:
        raise ValueError(f'Unknown harness_mode {harness_mode!r}; expected one of {", ".join(HARNESS_SLOTS)}')
    return cleaned


def validate_model_id(model_id: str, *, allow_default: bool = False) -> str:
    """Validate a model iteration ID (alphanumeric plus `._-`, optional `default[:variant]`)."""
    if not isinstance(model_id, str):
        raise ValueError('model_id must be a string')
    cleaned = model_id.strip()
    if not cleaned:
        raise ValueError('model_id must not be empty')
    if allow_default and (cleaned == 'default' or cleaned.startswith('default:')):
        if '..' in cleaned or '/' in cleaned or '\\' in cleaned:
            raise ValueError(f'Invalid model_id {model_id!r}')
        return cleaned
    if '..' in cleaned or '/' in cleaned or '\\' in cleaned or ':' in cleaned:
        raise ValueError(f'Invalid model_id {model_id!r}: path traversal characters are forbidden')
    if not _MODEL_ID_RE.match(cleaned):
        raise ValueError(
            f'Invalid model_id {model_id!r}: must start with alphanumeric and contain only [A-Za-z0-9._-]'
        )
    return cleaned


def _is_lfs_pointer(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with path.open('rb') as fh:
            return fh.read(len(_LFS_POINTER_PREFIX)).startswith(_LFS_POINTER_PREFIX)
    except OSError:
        return False


def validate_model_dir(
    model_type: str,
    model_dir: Path,
    *,
    required_files: Sequence[str] | None = None,
) -> None:
    """Verify `model_dir` exists, has all required files for `model_type`, and has no Git LFS pointers."""
    mtype = validate_model_type(model_type)
    folder = Path(model_dir)
    if not folder.is_dir():
        raise ValueError(f'Model directory does not exist: {folder}')
    if required_files is not None:
        req = tuple(required_files)
        missing = [name for name in req if not (folder / name).is_file()]
        if missing:
            raise ValueError(f'{mtype} model dir {folder.name!r} is missing required file(s): {", ".join(missing)}')
    else:
        spec = MODEL_TYPE_SPECS[mtype]
        req_sets = (tuple(spec['required_files']), *(tuple(s) for s in spec.get('alt_required_files', ())))
        if not any(all((folder / name).is_file() for name in req_set) for req_set in req_sets):
            missing = [name for name in req_sets[0] if not (folder / name).is_file()]
            raise ValueError(f'{mtype} model dir {folder.name!r} is missing required file(s): {", ".join(missing)}')
    for child in folder.iterdir():
        if child.is_file() and (child.name.endswith('.onnx') or child.name.endswith('.onnx.data')):
            if _is_lfs_pointer(child):
                raise ValueError(f'{child} is a Git LFS pointer, not real model weights')


def compute_weights_sha256(model_dir: Path) -> str:
    """Compute a deterministic SHA-256 digest over all `.onnx`, `.onnx.data`, and tokenizer files in `model_dir`."""
    folder = Path(model_dir)
    digest = hashlib.sha256()
    if not folder.is_dir():
        return ''
    candidates = sorted(
        p for p in folder.iterdir()
        if p.is_file() and (p.name.endswith('.onnx') or p.name.endswith('.onnx.data') or p.name.endswith('-tokenizer.json'))
    )
    for path in candidates:
        digest.update(path.name.encode('utf-8') + b'\x00')
        with path.open('rb') as fh:
            while True:
                chunk = fh.read(65536)
                if not chunk:
                    break
                digest.update(chunk)
        digest.update(b'\x00')
    return digest.hexdigest()


def compute_dir_size_mb(model_dir: Path) -> float:
    """Return total size in megabytes of regular files in `model_dir`."""
    folder = Path(model_dir)
    if not folder.is_dir():
        return 0.0
    total = sum(p.stat().st_size for p in folder.rglob('*') if p.is_file())
    return round(total / (1024.0 * 1024.0), 2)


def _extract_meta_compat(meta: Mapping[str, Any]) -> dict[str, Any]:
    """Extract normalized compatibility contract fields from a model `meta.json`."""
    raw = meta.get('listwise') if isinstance(meta.get('listwise'), Mapping) else meta
    compat: dict[str, Any] = {}
    for key in (
        'context_mode',
        'max_tokens',
        'arch_version',
        'has_span_head',
        'compact_choice_labels',
        'schema_version',
        'catalog_hash',
        'stream_threshold',
        'turn_end_threshold',
        'accidental_stream_threshold',
        'min_accidental_words',
    ):
        if key in raw and raw[key] is not None:
            compat[key] = raw[key]
    return compat


def normalize_model_card(
    model_type: str,
    model_id: str,
    raw_card: Mapping[str, Any] | None = None,
    *,
    meta: Mapping[str, Any] | None = None,
    dir_path: Path | None = None,
) -> dict[str, Any]:
    """Build a canonical `model_card.json` payload combining stored card fields, `meta.json`, and file stats."""
    mtype = validate_model_type(model_type)
    card_in = dict(raw_card or {})
    meta_in = dict(meta or {})
    if not meta_in and dir_path is not None:
        meta_in = _read_json_dict(Path(dir_path) / 'meta.json') or {}

    inner_meta = meta_in.get('listwise') if isinstance(meta_in.get('listwise'), Mapping) else meta_in
    backbone = str(card_in.get('backbone') or inner_meta.get('base') or '')
    arch = str(card_in.get('arch') or inner_meta.get('arch') or mtype)
    arch_version = card_in.get('arch_version', inner_meta.get('arch_version'))

    weights_sha = str(card_in.get('weights_sha256') or '')
    size_mb = card_in.get('size_mb')
    if dir_path is not None and Path(dir_path).is_dir():
        if not weights_sha:
            weights_sha = compute_weights_sha256(Path(dir_path))
        if size_mb is None:
            size_mb = compute_dir_size_mb(Path(dir_path))

    compat = {**_extract_meta_compat(meta_in), **(card_in.get('compatibility') or {})}
    raw_metrics = card_in.get('metrics') if isinstance(card_in.get('metrics'), Mapping) else {}
    raw_samples = card_in.get('samples') if isinstance(card_in.get('samples'), Mapping) else {}
    raw_training = card_in.get('training') if isinstance(card_in.get('training'), Mapping) else {}
    raw_lineage = card_in.get('lineage') if isinstance(card_in.get('lineage'), Mapping) else {}
    raw_runtime = card_in.get('runtime') if isinstance(card_in.get('runtime'), Mapping) else {}

    benchmark_ms = raw_runtime.get('benchmark_ms')
    if benchmark_ms is None:
        benchmark_ms = inner_meta.get('benchmark_ms') or inner_meta.get('benchmark') or {}

    return {
        'schema_version': 1,
        'model_id': model_id,
        'model_type': mtype,
        'version': card_in.get('version'),
        'version_label': str(card_in.get('version_label') or ''),
        'name': str(card_in.get('name') or ''),
        'created_at': str(card_in.get('created_at') or ''),
        'installed_at': str(card_in.get('installed_at') or ''),
        'note': str(card_in.get('note') or ''),
        'pinned': bool(card_in.get('pinned', False)),
        'backbone': backbone,
        'arch': arch,
        'arch_version': arch_version,
        'weights_sha256': weights_sha,
        'size_mb': size_mb,
        'compatibility': compat,
        'metrics': {
            'train_loss': raw_metrics.get('train_loss'),
            'val_loss': raw_metrics.get('val_loss'),
            'accuracy': raw_metrics.get('accuracy'),
            'primary_metric': str(raw_metrics.get('primary_metric') or MODEL_TYPE_SPECS[mtype]['primary_metric']),
            'breakdown': dict(raw_metrics.get('breakdown') or {}),
        },
        'samples': {
            'train': raw_samples.get('train'),
            'val': raw_samples.get('val'),
            'test': raw_samples.get('test'),
            **{k: v for k, v in raw_samples.items() if k not in ('train', 'val', 'test')},
        },
        'training': dict(raw_training),
        'lineage': dict(raw_lineage),
        'runtime': {
            **dict(raw_runtime),
            'benchmark_ms': benchmark_ms if isinstance(benchmark_ms, Mapping) else {},
        },
    }


def read_model_card(
    model_type: str,
    model_dir: Path,
    *,
    fallback_id: str | None = None,
) -> dict[str, Any]:
    """Read `model_card.json` from `model_dir`, synthesizing normalized defaults from `meta.json` if absent."""
    folder = Path(model_dir)
    raw_card = _read_json_dict(folder / 'model_card.json')
    meta = _read_json_dict(folder / 'meta.json') or {}
    mid = str((raw_card or {}).get('model_id') or fallback_id or folder.name)
    return normalize_model_card(model_type, mid, raw_card, meta=meta, dir_path=folder)


def load_model_identity(
    model_dir: str | Path,
    *,
    model_type: str | None = None,
    fallback_base: str = 'unknown',
) -> dict[str, Any]:
    """Read compact runtime identity (`model_id`, `weights_sha256`, `note`) from a loaded model directory."""
    folder = Path(model_dir)
    card = _read_json_dict(folder / 'model_card.json')
    if card and card.get('model_id'):
        return {
            'model_id': str(card['model_id']),
            'model_type': str(card.get('model_type') or model_type or ''),
            'version_label': str(card.get('version_label') or ''),
            'name': str(card.get('name') or ''),
            'weights_sha256': str(card.get('weights_sha256') or '')[:12],
            'note': str(card.get('note') or ''),
            'backbone': str(card.get('backbone') or fallback_base),
            'path': str(folder),
        }
    # Derive readable default identifier for checked-in or legacy directories without a model_card.json.
    meta = _read_json_dict(folder / 'meta.json') or {}
    inner = meta.get('listwise') if isinstance(meta.get('listwise'), Mapping) else meta
    base = str(inner.get('base') or fallback_base)
    short_base = base.rsplit('/', 1)[-1]
    parent_name = folder.parent.name if folder.parent else ''
    if parent_name and parent_name not in ('agentic', 'cascade', 'pipeline', 's1', 'models'):
        derived_id = f'{folder.name}@{parent_name}'
    else:
        derived_id = f'default:{short_base}'
    return {
        'model_id': derived_id,
        'model_type': str(model_type or ''),
        'weights_sha256': '',
        'note': '',
        'backbone': base,
        'path': str(folder),
    }


def _default_dir_for_id(model_type: str, model_id: str, root: Path) -> Path | None:
    """Resolve a `'default'` or `'default:<variant>'` ID to its checked-in directory under `root`."""
    mtype = validate_model_type(model_type)
    defaults: dict[str, Path] = MODEL_TYPE_SPECS[mtype]['default_dirs']
    if model_id in defaults:
        return root / defaults[model_id]
    if model_id == 'default':
        first_rel = next(iter(defaults.values()))
        return root / first_rel
    return None


def resolve_model_iteration_dir(
    model_type: str,
    model_id: str,
    *,
    root: Path | None = None,
    releases_root: Path | None = None,
) -> Path | None:
    """Resolve a specific `(model_type, model_id)` (installed release or `'default*'`) to a directory."""
    mtype = validate_model_type(model_type)
    mid = validate_model_id(model_id, allow_default=True)
    base_root = _resolve_root(root)
    rel_root = _resolve_releases_root(releases_root, base_root)

    if mid == 'default' or mid.startswith('default:'):
        cand = _default_dir_for_id(mtype, mid, base_root)
        return cand if (cand is not None and cand.is_dir()) else None

    cand = rel_root / mtype / mid
    return cand if cand.is_dir() else None


def _empty_active_state() -> dict[str, Any]:
    return {
        'schema_version': 2,
        'active_by_harness': {
            h: {slot: None for slot in slots}
            for h, slots in HARNESS_SLOTS.items()
        },
        'history': [],
    }


def _normalize_combo_eval(raw: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Normalize `combo_eval` payloads while preserving `test_eval` and legacy `e2e_eval`/`golden_real_eval`."""
    if not isinstance(raw, Mapping):
        return None
    out: dict[str, Any] = {}
    if isinstance(raw.get('test_eval'), Mapping):
        out['test_eval'] = dict(raw['test_eval'])
    if isinstance(raw.get('latency_summary'), Mapping):
        out['latency_summary'] = dict(raw['latency_summary'])
    # Read-only compatibility for legacy `active.json` history entries.
    if isinstance(raw.get('e2e_eval'), Mapping):
        out['e2e_eval'] = dict(raw['e2e_eval'])
    if isinstance(raw.get('golden_real_eval'), Mapping):
        out['golden_real_eval'] = dict(raw['golden_real_eval'])
    for key, val in raw.items():
        if key not in out and val is not None:
            out[key] = val
    return out or None


def _normalize_active_state(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    state = _empty_active_state()
    if not isinstance(raw, Mapping):
        return state
    raw_by_h = raw.get('active_by_harness')
    if isinstance(raw_by_h, Mapping):
        for h, slots in HARNESS_SLOTS.items():
            h_map = raw_by_h.get(h)
            if isinstance(h_map, Mapping):
                for slot in slots:
                    val = h_map.get(slot)
                    if isinstance(val, str) and val.strip():
                        try:
                            state['active_by_harness'][h][slot] = validate_model_id(val, allow_default=True)
                        except ValueError:
                            state['active_by_harness'][h][slot] = None
    raw_hist = raw.get('history')
    if isinstance(raw_hist, list):
        hist_out: list[dict[str, Any]] = []
        for entry in raw_hist:
            if not isinstance(entry, dict):
                continue
            item = dict(entry)
            if 'combo_eval' in item:
                norm_ce = _normalize_combo_eval(item.get('combo_eval'))
                if norm_ce is not None:
                    item['combo_eval'] = norm_ce
                else:
                    item.pop('combo_eval', None)
            hist_out.append(item)
        state['history'] = hist_out
    return state


def get_active_state(
    releases_root: Path | None = None,
    *,
    root: Path | None = None,
) -> dict[str, Any]:
    """Read normalized `active.json` state."""
    base_root = _resolve_root(root)
    rel_root = _resolve_releases_root(releases_root, base_root)
    raw = _read_json_dict(rel_root / 'active.json')
    return _normalize_active_state(raw)


def resolve_active_model_dir(
    harness_mode: str,
    model_type: str,
    root: Path,
    *,
    required_files: Sequence[str] | None = None,
    releases_root: Path | None = None,
) -> Path | None:
    """Return the active versioned directory for `(harness_mode, model_type)` if explicitly activated, else `None`."""
    try:
        hmode = validate_harness_mode(harness_mode)
        mtype = validate_model_type(model_type)
    except ValueError:
        return None
    if mtype not in HARNESS_SLOTS[hmode]:
        return None

    base_root = _resolve_root(root)
    rel_root = _resolve_releases_root(releases_root, base_root)
    state = get_active_state(rel_root, root=base_root)
    chosen = state['active_by_harness'].get(hmode, {}).get(mtype)
    if not chosen:
        return None

    cand = resolve_model_iteration_dir(mtype, chosen, root=base_root, releases_root=rel_root)
    if cand is None:
        return None
    try:
        validate_model_dir(mtype, cand, required_files=required_files)
    except ValueError:
        return None
    return cand


def _safe_member_relpath(raw_name: str) -> PurePosixPath | None:
    """Validate one tar member path and return a safe relative POSIX path, or `None` for root `.`."""
    if not raw_name or '\x00' in raw_name:
        raise ValueError(f'Unsafe tar member path: {raw_name!r}')
    normalized = raw_name.replace('\\', '/')
    if normalized.startswith('/') or PurePosixPath(normalized).is_absolute():
        raise ValueError(f'Absolute tar member path rejected: {raw_name!r}')
    win_path = PureWindowsPath(raw_name)
    if win_path.is_absolute() or win_path.drive:
        raise ValueError(f'Drive-qualified tar member path rejected: {raw_name!r}')
    parts = [part for part in PurePosixPath(normalized).parts if part not in ('', '.')]
    if not parts:
        return None
    if any(part == '..' for part in parts):
        raise ValueError(f'Path traversal tar member rejected: {raw_name!r}')
    return PurePosixPath(*parts)


def _extract_tar_safely(tar_bytes: bytes, dest_dir: Path) -> None:
    """Safely extract regular files and directories from `tar_bytes` into `dest_dir`."""
    dest_resolved = dest_dir.resolve()
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode='r:*') as archive:
        for member in archive.getmembers():
            if member.issym() or member.islnk() or not (member.isfile() or member.isdir()):
                raise ValueError(f'Unsupported tar member type for {member.name!r}')
            rel = _safe_member_relpath(member.name)
            if rel is None:
                continue
            target = (dest_dir / Path(*rel.parts)).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f'Tar member escapes staging directory: {member.name!r}')
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            src = archive.extractfile(member)
            if src is None:
                raise ValueError(f'Could not read tar member {member.name!r}')
            with src, target.open('wb') as dst:
                shutil.copyfileobj(src, dst)


def _locate_single_model_payload(model_type: str, extract_dir: Path) -> Path:
    """Locate the folder containing `model_type`'s required files (root or single nested folder)."""
    req = MODEL_TYPE_SPECS[model_type]['required_files']
    if all((extract_dir / name).is_file() for name in req):
        return extract_dir
    child_dirs = [c for c in extract_dir.iterdir() if c.is_dir() and not c.name.startswith('.')]
    if len(child_dirs) == 1 and all((child_dirs[0] / name).is_file() for name in req):
        return child_dirs[0]
    if (extract_dir / model_type).is_dir() and all((extract_dir / model_type / name).is_file() for name in req):
        return extract_dir / model_type
    return extract_dir


def _is_model_active_anywhere(state: Mapping[str, Any], model_type: str, model_id: str) -> bool:
    for h_map in (state.get('active_by_harness') or {}).values():
        if isinstance(h_map, Mapping) and h_map.get(model_type) == model_id:
            return True
    return False


def install_model_tar(
    model_type: str,
    model_id: str,
    tar_bytes: bytes,
    *,
    card: Mapping[str, Any] | None = None,
    releases_root: Path | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """Safely extract, validate, write `model_card.json`, and atomically install one model iteration."""
    mtype = validate_model_type(model_type)
    mid = validate_model_id(model_id, allow_default=False)
    if not tar_bytes:
        raise ValueError('Model archive is empty')
    if card is not None and not isinstance(card, Mapping):
        raise ValueError('card must be a dict')

    rel_root = _resolve_releases_root(releases_root, root)
    type_root = rel_root / mtype
    type_root.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=f'.install-{mid}-', dir=type_root))
    backup_dir: Path | None = None
    try:
        _extract_tar_safely(tar_bytes, staging_dir)
        payload_dir = _locate_single_model_payload(mtype, staging_dir)
        validate_model_dir(mtype, payload_dir)

        existing_card = _read_json_dict(payload_dir / 'model_card.json') or {}
        merged_raw = {**existing_card, **(dict(card) if card else {}), 'installed_at': _utc_now_iso()}
        normalized_card = normalize_model_card(mtype, mid, merged_raw, dir_path=payload_dir)
        _atomic_write_json(payload_dir / 'model_card.json', normalized_card)

        target_dir = type_root / mid
        with _REGISTRY_LOCK:
            state = get_active_state(rel_root, root=root)
            if target_dir.exists():
                if _is_model_active_anywhere(state, mtype, mid):
                    # Allow idempotent re-install when exact weights already match; refresh metadata only.
                    existing_sha = compute_weights_sha256(target_dir)
                    if existing_sha and existing_sha == normalized_card['weights_sha256']:
                        _atomic_write_json(target_dir / 'model_card.json', normalized_card)
                        return {
                            'model_type': mtype,
                            'model_id': mid,
                            'path': str(target_dir),
                            'card': normalized_card,
                            'already_installed': True,
                        }
                    raise ValueError(f'Model {mtype}/{mid} is currently active and cannot be overwritten')
                backup_dir = Path(tempfile.mkdtemp(prefix=f'.backup-{mid}-', dir=type_root))
                backup_dir.rmdir()
                os.replace(target_dir, backup_dir)
            try:
                os.replace(payload_dir, target_dir)
            except OSError:
                if backup_dir is not None and backup_dir.exists() and not target_dir.exists():
                    os.replace(backup_dir, target_dir)
                    backup_dir = None
                raise

        if backup_dir is not None:
            shutil.rmtree(backup_dir, ignore_errors=True)
        return {
            'model_type': mtype,
            'model_id': mid,
            'path': str(target_dir),
            'card': normalized_card,
            'already_installed': False,
        }
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def check_harness_compatibility(
    harness_mode: str,
    slots: Mapping[str, str | None],
    *,
    root: Path | None = None,
    releases_root: Path | None = None,
) -> dict[str, Any]:
    """Validate that selected iterations exist, pass file checks, and agree on `context_mode`."""
    hmode = validate_harness_mode(harness_mode)
    base_root = _resolve_root(root)
    rel_root = _resolve_releases_root(releases_root, base_root)

    errors: list[str] = []
    warnings: list[str] = []
    resolved_cards: dict[str, dict[str, Any]] = {}
    context_modes: dict[str, str] = {}
    catalog_hashes: dict[str, str] = {}

    for mtype in HARNESS_SLOTS[hmode]:
        chosen = slots.get(mtype)
        effective_id = chosen if (isinstance(chosen, str) and chosen.strip()) else 'default'
        try:
            validate_model_id(effective_id, allow_default=True)
        except ValueError as err:
            errors.append(f'{mtype}: {err}')
            continue

        model_dir = resolve_model_iteration_dir(mtype, effective_id, root=base_root, releases_root=rel_root)
        if model_dir is None:
            # For batch_ettin, missing local default is allowed when using a cloud S1 provider.
            if hmode == 'batch' and effective_id == 'default':
                continue
            errors.append(f'{mtype}: iteration {effective_id!r} is not installed')
            continue

        try:
            validate_model_dir(mtype, model_dir)
        except ValueError as err:
            errors.append(str(err))
            continue

        card = read_model_card(mtype, model_dir, fallback_id=effective_id)
        resolved_cards[mtype] = card
        compat = card.get('compatibility') or {}
        if hmode == 'agentic' and mtype in ('stepper', 'set_state', 'speak_state'):
            cm = str(compat.get('context_mode') or 'standard').strip().lower()
            context_modes[mtype] = cm
        ch = str(compat.get('catalog_hash') or '').strip()
        if ch:
            catalog_hashes[mtype] = ch

    # Agentic harness enforces identical context_mode across stepper, set_state, and speak_state.
    if hmode == 'agentic' and len(set(context_modes.values())) > 1:
        detail = ', '.join(f'{k}={v}' for k, v in sorted(context_modes.items()))
        errors.append(f'Incompatible context_mode across agentic models ({detail}); all 3 must match.')

    if len(set(catalog_hashes.values())) > 1:
        warnings.append('Selected models were trained against different Home Assistant catalog hashes.')

    return {
        'ok': len(errors) == 0,
        'errors': errors,
        'warnings': warnings,
        'context_modes': context_modes,
        'cards': resolved_cards,
    }


def activate_models(
    harness_mode: str,
    slots: Mapping[str, str | None],
    *,
    note: str = '',
    combo_eval: Mapping[str, Any] | None = None,
    version_label: str = '',
    release_name: str = '',
    stage6_snapshot_id: str = '',
    root: Path | None = None,
    releases_root: Path | None = None,
) -> dict[str, Any]:
    """Validate compatibility and atomically update `active.json` for `harness_mode`."""
    hmode = validate_harness_mode(harness_mode)
    base_root = _resolve_root(root)
    rel_root = _resolve_releases_root(releases_root, base_root)

    with _REGISTRY_LOCK:
        state = get_active_state(rel_root, root=base_root)
        previous = dict(state['active_by_harness'][hmode])
        updated = dict(previous)

        for key, raw_val in slots.items():
            mtype = validate_model_type(key)
            if mtype not in HARNESS_SLOTS[hmode]:
                raise ValueError(f'Model type {mtype!r} does not belong to harness {hmode!r}')
            if raw_val is None or str(raw_val).strip() == '' or str(raw_val).strip() == 'default':
                updated[mtype] = None
            else:
                updated[mtype] = validate_model_id(str(raw_val), allow_default=True)

        compat = check_harness_compatibility(hmode, updated, root=base_root, releases_root=rel_root)
        if not compat['ok']:
            raise ValueError('; '.join(compat['errors']))

        state['active_by_harness'][hmode] = updated
        entry: dict[str, Any] = {
            'changed_at': _utc_now_iso(),
            'harness_mode': hmode,
            'active': dict(updated),
            'previous': previous,
            'note': str(note or ''),
        }
        if version_label:
            entry['version_label'] = str(version_label).strip()
        if release_name:
            entry['release_name'] = str(release_name).strip()
        if stage6_snapshot_id:
            entry['stage6_snapshot_id'] = str(stage6_snapshot_id).strip()
        norm_ce = _normalize_combo_eval(combo_eval)
        if norm_ce is not None:
            entry['combo_eval'] = norm_ce
        state['history'] = [*state['history'][-49:], entry]
        _atomic_write_json(rel_root / 'active.json', state)

    return {
        'harness_mode': hmode,
        'active': updated,
        'previous': previous,
        'warnings': compat['warnings'],
        'history': state['history'],
    }


def rollback_models(
    harness_mode: str,
    *,
    history_index: int | None = None,
    slots: Mapping[str, str | None] | None = None,
    root: Path | None = None,
    releases_root: Path | None = None,
) -> dict[str, Any]:
    """Atomically roll `harness_mode` back to a previous lineup in `active.json` history."""
    hmode = validate_harness_mode(harness_mode)
    base_root = _resolve_root(root)
    rel_root = _resolve_releases_root(releases_root, base_root)

    with _REGISTRY_LOCK:
        state = get_active_state(rel_root, root=base_root)
        current = dict(state['active_by_harness'][hmode])

        if slots is not None:
            target = dict(slots)
        else:
            h_hist = [e for e in state['history'] if e.get('harness_mode') == hmode]
            target = None
            if history_index is not None:
                if not (0 <= int(history_index) < len(h_hist)):
                    raise ValueError(f'Invalid history_index {history_index} for {hmode}')
                cand = h_hist[int(history_index)].get('active')
                if isinstance(cand, Mapping):
                    target = dict(cand)
            else:
                # Pick most recent history state whose active map differs from current and still validates.
                for entry in reversed(h_hist):
                    for key_name in ('previous', 'active'):
                        cand = entry.get(key_name)
                        if not isinstance(cand, Mapping) or dict(cand) == current:
                            continue
                        chk = check_harness_compatibility(hmode, cand, root=base_root, releases_root=rel_root)
                        if chk['ok']:
                            target = dict(cand)
                            break
                    if target is not None:
                        break
            if target is None:
                raise ValueError(f'No prior valid lineup found in history for harness {hmode!r}')

        return activate_models(
            hmode,
            target,
            note='Rolled back lineup',
            root=base_root,
            releases_root=rel_root,
        )


def update_model_note(
    model_type: str,
    model_id: str,
    note: str | None = None,
    *,
    pinned: bool | None = None,
    name: str | None = None,
    version_label: str | None = None,
    root: Path | None = None,
    releases_root: Path | None = None,
) -> dict[str, Any]:
    """Atomically update `note`, `pinned`, `name`, and/or `version_label` on a model's `model_card.json`."""
    mtype = validate_model_type(model_type)
    mid = validate_model_id(model_id, allow_default=True)
    base_root = _resolve_root(root)
    rel_root = _resolve_releases_root(releases_root, base_root)

    with _REGISTRY_LOCK:
        model_dir = resolve_model_iteration_dir(mtype, mid, root=base_root, releases_root=rel_root)
        if model_dir is None:
            raise ValueError(f'Model iteration not found: {mtype}/{mid}')
        card = read_model_card(mtype, model_dir, fallback_id=mid)
        if note is not None:
            card['note'] = str(note)
        if pinned is not None:
            card['pinned'] = bool(pinned)
        if name is not None:
            card['name'] = str(name).strip()
        if version_label is not None:
            card['version_label'] = str(version_label).strip().lstrip('vV')
        _atomic_write_json(model_dir / 'model_card.json', card)
        return card


def delete_model_iteration(
    model_type: str,
    model_id: str,
    *,
    root: Path | None = None,
    releases_root: Path | None = None,
) -> dict[str, Any]:
    """Delete an uninstalled/non-active, unpinned model iteration directory from `releases_root`."""
    mtype = validate_model_type(model_type)
    mid = validate_model_id(model_id, allow_default=False)
    base_root = _resolve_root(root)
    rel_root = _resolve_releases_root(releases_root, base_root)

    with _REGISTRY_LOCK:
        state = get_active_state(rel_root, root=base_root)
        if _is_model_active_anywhere(state, mtype, mid):
            raise ValueError(f'Cannot delete active model {mtype}/{mid}')
        target = rel_root / mtype / mid
        if not target.is_dir():
            raise ValueError(f'Installed model not found: {mtype}/{mid}')
        card = read_model_card(mtype, target, fallback_id=mid)
        if card.get('pinned'):
            raise ValueError(f'Cannot delete pinned model {mtype}/{mid}; unpin it first')
        shutil.rmtree(target)
        return {'deleted': True, 'model_type': mtype, 'model_id': mid}


def list_installed_models(
    *,
    root: Path | None = None,
    releases_root: Path | None = None,
) -> dict[str, Any]:
    """Return active slot mappings, harness definitions, installed iterations (plus defaults), and history."""
    base_root = _resolve_root(root)
    rel_root = _resolve_releases_root(releases_root, base_root)
    state = get_active_state(rel_root, root=base_root)
    active_by_harness = state['active_by_harness']

    models_by_type: dict[str, list[dict[str, Any]]] = {}
    for mtype, spec in MODEL_TYPE_SPECS.items():
        entries: list[dict[str, Any]] = []

        # 1. Versioned iterations installed under `models/releases/<model_type>/`.
        type_dir = rel_root / mtype
        if type_dir.is_dir():
            for child in type_dir.iterdir():
                if not child.is_dir() or child.name.startswith('.'):
                    continue
                try:
                    mid = validate_model_id(child.name, allow_default=False)
                except ValueError:
                    continue
                valid = True
                err_msg: str | None = None
                try:
                    validate_model_dir(mtype, child)
                except ValueError as err:
                    valid = False
                    err_msg = str(err)
                card = read_model_card(mtype, child, fallback_id=mid)
                active_in = [
                    h for h, h_map in active_by_harness.items()
                    if h_map.get(mtype) == mid
                ]
                entries.append({
                    **card,
                    'location': 'installed',
                    'is_default': False,
                    'valid': valid,
                    'error': err_msg,
                    'active_in': active_in,
                    'path': str(child),
                })

        entries.sort(
            key=lambda item: (str(item.get('created_at') or item.get('installed_at') or ''), item['model_id']),
            reverse=True,
        )

        # 2. Checked-in default model directories (always available as fallback/revert options).
        for def_id, rel_path in spec['default_dirs'].items():
            cand = base_root / rel_path
            if not cand.is_dir():
                continue
            valid = True
            err_msg = None
            try:
                validate_model_dir(mtype, cand)
            except ValueError as err:
                valid = False
                err_msg = str(err)
            card = read_model_card(mtype, cand, fallback_id=def_id)
            active_in = []
            for h, h_map in active_by_harness.items():
                if mtype not in HARNESS_SLOTS[h]:
                    continue
                cur_val = h_map.get(mtype)
                if cur_val == def_id or (cur_val is None and def_id in ('default', 'default:ettin-68m')):
                    active_in.append(h)
            entries.append({
                **card,
                'model_id': def_id,
                'location': 'default',
                'is_default': True,
                'valid': valid,
                'error': err_msg,
                'active_in': active_in,
                'path': str(cand),
            })

        models_by_type[mtype] = entries

    return {
        'active_by_harness': active_by_harness,
        'harnesses': {h: list(slots) for h, slots in HARNESS_SLOTS.items()},
        'model_types': {
            mtype: {
                'label': spec['label'],
                'short_label': spec['short_label'],
                'harnesses': list(spec['harnesses']),
                'primary_metric': spec['primary_metric'],
                'env_vars': list(spec['env_vars']),
            }
            for mtype, spec in MODEL_TYPE_SPECS.items()
        },
        'models': models_by_type,
        'history': state['history'],
    }
