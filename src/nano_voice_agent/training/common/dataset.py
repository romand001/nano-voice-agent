"""JSONL reading/writing, gzip compression helpers, and turn-level train/val/test splitting."""

import gzip
import json
import os
import random
import tempfile
from pathlib import Path

from typing import Callable

from nano_voice_agent.config import SEED, TEST_FRACTION, VALIDATION_FRACTION


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def compress_jsonl(path: Path) -> bytes:
    """Read a JSONL file and return gzip-compressed UTF-8 bytes."""
    return gzip.compress(path.read_bytes())


def decompress_jsonl(data: bytes) -> list[dict]:
    """Decompress gzipped JSONL bytes into parsed records."""
    text = gzip.decompress(data).decode('utf-8')
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def write_jsonl(path: Path, records) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(
        mode='w',
        encoding='utf-8',
        dir=path.parent,
        prefix=f'.{path.name}.',
        suffix='.tmp',
        delete=False,
    )
    tmp_path = Path(tmp.name)
    count = 0
    try:
        with tmp:
            for record in records:
                tmp.write(json.dumps(record, ensure_ascii=False) + '\n')
                count += 1
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return count


def split_turns(
    examples: list[dict],
    *,
    separate_synthetic: bool = False,
    group_key: str | Callable[[dict], str] = 'turn',
) -> tuple[list[dict], list[dict], list[dict]]:
    """Split examples into `(train, val, test)` by whole group using a fixed seed."""
    # Group by turn/trajectory so related queries stay in the same split.
    grouped: dict[str, list[dict]] = {}
    for ex in examples:
        key = group_key(ex) if callable(group_key) else ex[group_key]
        grouped.setdefault(key, []).append(ex)

    if separate_synthetic:
        real_turns, synth_turns = [], []
        for turn in grouped.values():
            if any(ex.get('synthetic') for ex in turn):
                synth_turns.append(turn)
            else:
                real_turns.append(turn)
        pool = real_turns if real_turns else synth_turns
    else:
        real_turns, synth_turns = [], []
        pool = list(grouped.values())

    if not pool:
        return [], [], []

    rng = random.Random(SEED)
    rng.shuffle(pool)
    if separate_synthetic and real_turns and synth_turns:
        rng.shuffle(synth_turns)

    if len(pool) == 1:
        n_test, n_val = 0, 0
    elif len(pool) == 2:
        n_test, n_val = 1, 0
    else:
        n_test = max(1, round(len(pool) * TEST_FRACTION))
        n_val = max(1, round(len(pool) * VALIDATION_FRACTION))
        while n_test + n_val >= len(pool):
            if n_val >= n_test and n_val > 1:
                n_val -= 1
            elif n_test > 1:
                n_test -= 1
            else:
                break

    test = [ex for turn in pool[:n_test] for ex in turn]
    val = [ex for turn in pool[n_test:n_test + n_val] for ex in turn]
    train = [ex for turn in pool[n_test + n_val:] for ex in turn]
    if separate_synthetic and real_turns and synth_turns:
        train.extend(ex for turn in synth_turns for ex in turn)
    return train, val, test
