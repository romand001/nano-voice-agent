"""Torch-free OpenVINO CPU runtime adapter for Stage 1 (`TriggerGateModel`)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import threading

from nano_voice_agent.contract.contract import active_clause_word_count, decide_gate_action
from nano_voice_agent.runtime.openvino_runner import (
    DEFAULT_THREADS as DEFAULT_NLU_THREADS,
    FastTokenizer,
    NpuBucketSpec,
    OpenVINORunner,
    left_truncate_encode,
    softmax,
)
from nano_voice_agent.runtime.trigger.types import (
    DEFAULT_ACCIDENTAL_STREAM_THRESHOLD,
    DEFAULT_STREAM_THRESHOLD,
    DEFAULT_TURN_END_THRESHOLD,
    GATE_LABELS,
    MAX_STREAM_THRESHOLD,
    MIN_ACCIDENTAL_WORDS,
    TriggerPrediction,
    resolve_stage_model_dir,
)


@dataclass(frozen=True)
class _TriggerSpec:
    """Metadata and on-disk bundle layout for an exported Stage 1 `trigger_gate` model."""

    META_FILE = 'meta.json'
    ONNX_FILE = 'trigger.onnx'
    TOKENIZER_FILE = 'trigger-tokenizer.json'
    REQUIRED_FILES = (META_FILE, ONNX_FILE, TOKENIZER_FILE)

    base: str
    gate_labels: tuple[str, ...]
    max_tokens: int
    stream_threshold: float
    turn_end_threshold: float
    accidental_stream_threshold: float
    min_accidental_words: int
    cls_id: int
    sep_id: int
    pad_id: int

    @classmethod
    def load(cls, model_dir: Path) -> _TriggerSpec:
        """Load and validate Stage 1 `meta.json`."""
        meta_path = model_dir / cls.META_FILE
        with meta_path.open(encoding='utf-8') as f:
            meta = json.load(f)
        if meta.get('arch') != 'trigger_gate':
            raise ValueError(f'Expected arch="trigger_gate" in {meta_path}, got {meta.get("arch")!r}')
        labels = tuple(str(lbl) for lbl in (meta.get('gate_labels') or GATE_LABELS))
        return cls(
            base=str(meta.get('base', 'trigger-gate')),
            gate_labels=labels,
            max_tokens=int(meta.get('max_tokens', 256)),
            stream_threshold=float(meta.get('stream_threshold', DEFAULT_STREAM_THRESHOLD)),
            turn_end_threshold=float(meta.get('turn_end_threshold', DEFAULT_TURN_END_THRESHOLD)),
            accidental_stream_threshold=float(
                meta.get('accidental_stream_threshold', DEFAULT_ACCIDENTAL_STREAM_THRESHOLD)
            ),
            min_accidental_words=int(meta.get('min_accidental_words', MIN_ACCIDENTAL_WORDS)),
            cls_id=int(meta['cls_id']),
            sep_id=int(meta['sep_id']),
            pad_id=int(meta['pad_id']),
        )


def _resolve_stream_threshold(meta_threshold: float) -> float:
    """Resolve the mid-stream trigger threshold from `TRIGGER_STREAM_THRESHOLD` or cap `meta_threshold` at `MAX_STREAM_THRESHOLD`."""
    # Honor an explicit finite (0, 1) env override; otherwise cap over-calibrated meta exports.
    raw = (os.getenv('TRIGGER_STREAM_THRESHOLD') or '').strip()
    if raw:
        try:
            override = float(raw)
        except ValueError:
            override = float('nan')
        if math.isfinite(override) and 0.0 < override < 1.0:
            return override
    return min(float(meta_threshold), MAX_STREAM_THRESHOLD)


def _warmup_feed(spec: _TriggerSpec) -> dict:
    """Build a minimal valid warmup batch for OpenVINO CPU compilation."""
    import numpy as np

    ids = np.full((1, 8), spec.pad_id, dtype=np.int64)
    ids[0, 0] = spec.cls_id
    ids[0, 1] = spec.sep_id
    mask = np.zeros((1, 8), dtype=np.int64)
    mask[0, :2] = 1
    return {'input_ids': ids, 'attention_mask': mask}


class TriggerGateModel:
    """ONNX Runtime CUDA / OpenVINO CPU adapter for Stage 1 5-class streaming trigger gate."""

    name = 'trigger-gate'
    MODEL_DIR_ENV = 'TRIGGER_MODEL_DIR'
    DEFAULT_THREADS = DEFAULT_NLU_THREADS

    def __init__(
        self,
        model_dir: str | Path,
        threads: int | None = None,
        *,
        _tokenizer: Callable[[str], Sequence[int]] | None = None,
        _runner: OpenVINORunner | None = None,
    ):
        folder = Path(model_dir)
        self._spec = _TriggerSpec.load(folder)
        self.model = self._spec.base
        self.model_dir = str(folder)
        from nano_voice_agent.runtime.registry import load_model_identity

        self.model_identity = load_model_identity(folder, model_type='trigger', fallback_base=self._spec.base)
        self.model_id = self.model_identity['model_id']
        self._tokenizer = _tokenizer or FastTokenizer(folder / _TriggerSpec.TOKENIZER_FILE)
        self._runner = _runner or OpenVINORunner(
            folder / _TriggerSpec.ONNX_FILE,
            num_outputs=1,
            threads=threads,
            warmup_feed=_warmup_feed(self._spec),
            npu_buckets=NpuBucketSpec(
                buckets=((64, None), (128, None)),
                pad_id=self._spec.pad_id,
            ),
        )
        # 1-entry cache avoids duplicate ONNX inference when turn_end=True re-evaluates the final word state.
        self._cache_lock = threading.Lock()
        self._last_state: str | None = None
        self._last_raw_outputs: tuple | None = None

    @property
    def stream_threshold(self) -> float:
        """Active mid-stream trigger threshold, resolving live `TRIGGER_STREAM_THRESHOLD` overrides dynamically."""
        return _resolve_stream_threshold(self._spec.stream_threshold)

    @property
    def turn_end_threshold(self) -> float:
        """Calibrated turn-end trigger threshold loaded from meta.json."""
        return self._spec.turn_end_threshold

    @classmethod
    def resolve_model_dir(cls, configured: str | None, root: Path, env_name: str = MODEL_DIR_ENV) -> Path:
        return resolve_stage_model_dir('trigger', configured, root, env_name, required_files=_TriggerSpec.REQUIRED_FILES)

    def predict(self, state: str, *, turn_end: bool = False) -> TriggerPrediction:
        """Run one Stage 1 forward pass (or reuse cached raw logits on identical state) and return the decision."""
        # Reuse raw ONNX logits when only `turn_end` changed on the same input state.
        with self._cache_lock:
            raw_outputs = self._last_raw_outputs if self._last_state == state else None

        if raw_outputs is None:
            feed = left_truncate_encode(
                [state],
                self._tokenizer,
                max_tokens=self._spec.max_tokens,
                cls_id=self._spec.cls_id,
                sep_id=self._spec.sep_id,
                pad_id=self._spec.pad_id,
            )
            raw_outputs = self._runner.infer(feed)
            with self._cache_lock:
                self._last_state = state
                self._last_raw_outputs = raw_outputs

        (gate_logits,) = raw_outputs
        probs = softmax(gate_logits[0])
        gate_prob_map = {lbl: float(p) for lbl, p in zip(self._spec.gate_labels, probs)}

        word_count = active_clause_word_count(state)
        action, conf = decide_gate_action(
            probs,
            gate_labels=self._spec.gate_labels,
            turn_end=turn_end,
            stream_threshold=self.stream_threshold,
            turn_end_threshold=self._spec.turn_end_threshold,
            accidental_stream_threshold=self._spec.accidental_stream_threshold,
            accidental_min_words=self._spec.min_accidental_words,
            word_count=word_count,
            allow_execute_prev=True,
        )
        return TriggerPrediction(
            should_trigger=action not in ('wait', 'accidental'),
            action=action,
            confidence=float(conf),
            gate_probs=gate_prob_map,
            turn_end_threshold=self._spec.turn_end_threshold,
        )
