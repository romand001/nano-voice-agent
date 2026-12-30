"""Pure-stdlib model card and artifact fingerprinting helpers shared across `ettin`."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

# Mirror canonical model specs from `voice-harness/models/registry.py`.
MODEL_TYPE_SPECS: dict[str, dict[str, Any]] = {
    'trigger': {'label': 'Trigger Gate', 'primary_metric': 'gate_accuracy'},
    'stepper': {'label': 'StepPlanner', 'primary_metric': 'val_acc'},
    'set_state': {'label': 'ParamSelector', 'primary_metric': 'val_exact'},
    'speak_state': {'label': 'ReadoutSelector', 'primary_metric': 'val_exact'},
    'entity': {'label': 'Entity Selector', 'primary_metric': 'exact_match'},
    'action': {'label': 'Action Selector', 'primary_metric': 'action_exact_match'},
    'streaming': {'label': 'Unified Streaming', 'primary_metric': 'gate_accuracy'},
    'batch_ettin': {'label': 'Batch Listwise Ettin', 'primary_metric': 'exact_match'},
}


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def compute_weights_sha256(model_dir: Path) -> str:
    """Compute a deterministic SHA-256 digest over `.onnx`, `.onnx.data`, and `-tokenizer.json` files."""
    folder = Path(model_dir)
    if not folder.is_dir():
        return ''
    digest = hashlib.sha256()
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


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        parsed = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _extract_meta_compat(meta: Mapping[str, Any]) -> dict[str, Any]:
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
    """Build a canonical `model_card.json` payload matching `voice-harness/models/registry.py`."""
    mtype = str(model_type).strip().lower()
    if mtype not in MODEL_TYPE_SPECS:
        raise ValueError(f'Unknown model_type: {model_type!r}')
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
        'model_id': str(model_id),
        'model_type': mtype,
        'version': card_in.get('version'),
        'version_label': str(card_in.get('version_label') or ''),
        'name': str(card_in.get('name') or ''),
        'created_at': str(card_in.get('created_at') or utc_now_iso()),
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


def read_model_card(model_dir: Path) -> dict[str, Any] | None:
    """Read `model_card.json` from `model_dir` if present."""
    return _read_json_dict(Path(model_dir) / 'model_card.json')


def write_model_card(model_dir: Path, card: Mapping[str, Any]) -> Path:
    """Atomically write `model_card.json` inside `model_dir`."""
    folder = Path(model_dir)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / 'model_card.json'
    text = json.dumps(card, indent=2, sort_keys=True, ensure_ascii=False, default=str) + '\n'
    fd, tmp_name = tempfile.mkstemp(dir=folder, prefix='.model_card.json.', suffix='.tmp')
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as fh:
            fh.write(text)
            fh.flush()
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target
