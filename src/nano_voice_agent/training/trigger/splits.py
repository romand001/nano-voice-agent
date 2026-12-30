"""Zero-leakage stratified group splitting and clean provenance filtering for training datasets."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
import random
import re
from typing import Any

from nano_voice_agent.contract.splits import (
    DOMAINS,
    PATTERNS,
    VALID_SPLITS,
    categorize_episode,
    categorize_record,
    cluster_owner_split,
    fuzzy_canonical_command,
)
from nano_voice_agent.training.provenance import ALLOWED_LOCAL_PROVIDERS, is_disallowed_provider

__all__ = [
    'ALLOWED_DATA_PROVIDERS',
    'DOMAINS',
    'PATTERNS',
    'VALID_SPLITS',
    'assign_group_splits',
    'categorize_episode',
    'categorize_record',
    'cluster_owner_split',
    'filter_clean_provenance',
    'fuzzy_canonical_command',
    'is_clean_provenance_record',
    'normalize_text',
]

ALLOWED_DATA_PROVIDERS: frozenset[str] = ALLOWED_LOCAL_PROVIDERS | frozenset({'programmatic', 'rule'})

_APOSTROPHE_RE = re.compile(r"['’]")
_NON_ALNUM_RE = re.compile(r'[^\w\s]')
_SPACE_RE = re.compile(r'\s+')


def normalize_text(text: str) -> str:
    """Lowercase text, strip punctuation, and collapse whitespace for exact deduplication/overlap checks."""
    cleaned = _APOSTROPHE_RE.sub('', (text or '').lower())
    cleaned = _NON_ALNUM_RE.sub(' ', cleaned)
    return _SPACE_RE.sub(' ', cleaned).strip()


def is_clean_provenance_record(record: dict[str, Any]) -> bool:
    """Return True iff `record` has no disallowed external LLM provenance."""
    teacher = record.get('teacher')
    teacher_provider = teacher.get('provider') if isinstance(teacher, dict) else (teacher if isinstance(teacher, str) else None)
    teacher_model = teacher.get('model') if isinstance(teacher, dict) else None
    top_provider = record.get('provider')

    for val in (teacher_provider, top_provider, teacher_model):
        if isinstance(val, str) and val.strip() and is_disallowed_provider(val):
            return False

    for prov in (teacher_provider, top_provider):
        if isinstance(prov, str) and prov.strip():
            if prov.strip().lower() not in ALLOWED_DATA_PROVIDERS:
                return False
    return True


def filter_clean_provenance(records: Iterable[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Filter an iterable of records to provenance-clean entries, returning `(kept, dropped_count)`."""
    kept: list[dict[str, Any]] = []
    dropped = 0
    for rec in records:
        if is_clean_provenance_record(rec):
            kept.append(rec)
        else:
            dropped += 1
    return kept, dropped


def _split_group_ids(
    group_ids: list[str],
    val_frac: float,
    test_frac: float,
    rng: random.Random,
) -> dict[str, str]:
    """Deterministically partition a list of group IDs into `train`/`val`/`test` with zero splitting."""
    ids = list(group_ids)
    rng.shuffle(ids)
    n = len(ids)
    if n == 0:
        return {}
    if n == 1:
        return {ids[0]: 'train'}
    if n == 2:
        return {ids[0]: 'train', ids[1]: 'val' if val_frac >= test_frac else 'test'}

    n_val = max(1, round(n * val_frac)) if val_frac > 0 else 0
    n_test = max(1, round(n * test_frac)) if test_frac > 0 else 0
    while n_val + n_test >= n:
        if n_val >= n_test and n_val > 0:
            n_val -= 1
        elif n_test > 0:
            n_test -= 1
        else:
            break

    out: dict[str, str] = {}
    for gid in ids[:n_test]:
        out[gid] = 'test'
    for gid in ids[n_test : n_test + n_val]:
        out[gid] = 'val'
    for gid in ids[n_test + n_val :]:
        out[gid] = 'train'
    return out


def assign_group_splits(
    records: list[dict[str, Any]],
    *,
    group_key: str = 'cluster_key',
    stratify_key: str | None = 'category',
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Partition `records` by whole `group_key` clusters, stratified by `stratify_key`, with zero cross-split leakage."""
    rng = random.Random(seed)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    group_stratum: dict[str, str] = {}

    for idx, rec in enumerate(records):
        gid = str(rec.get(group_key) or '').strip()
        if not gid:
            gid = fuzzy_canonical_command(str(rec.get('command') or rec.get('text') or f'row_{idx}'))
        groups[gid].append(rec)
        if gid not in group_stratum:
            group_stratum[gid] = str(rec.get(stratify_key) or 'default') if stratify_key else 'default'

    strata: dict[str, list[str]] = defaultdict(list)
    for gid, stratum in group_stratum.items():
        strata[stratum].append(gid)

    split_map: dict[str, str] = {}
    for stratum in sorted(strata):
        split_map.update(_split_group_ids(sorted(strata[stratum]), val_frac, test_frac, rng))

    out: dict[str, list[dict[str, Any]]] = {'train': [], 'val': [], 'test': []}
    for gid, recs in groups.items():
        sp = split_map.get(gid, 'train')
        out[sp].extend(recs)
    return out
