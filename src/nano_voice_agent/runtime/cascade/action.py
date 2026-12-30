"""Torch-free OpenVINO/CUDA/NPU runtime adapter for Cascade Stage 3 (`ActionSelectorModel`)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from nano_voice_agent.entities.entity import JsonChoices
from nano_voice_agent.runtime.agentic.set_state import decode_span_answers, pack_set_state_query
from nano_voice_agent.runtime.cascade.types import (
    CASCADE_ACTION_MAX_TOKENS,
    CASCADE_CONTEXT_MODE,
    DEFAULT_STATUS_QUERY_THRESHOLD,
    STATUS_QUERY_QUESTION_NAME,
    STATUS_QUERY_QUESTION_TEXT,
    ActionPrediction,
    ensure_status_query_question,
    resolve_cascade_model_dir,
)
from nano_voice_agent.runtime.openvino_runner import (
    DEFAULT_THREADS as DEFAULT_NLU_THREADS,
    FastTokenizer,
    NpuBucketSpec,
    OpenVINORunner,
    check_not_lfs_pointer,
)
from nano_voice_agent.runtime.trigger.action_packing import (
    ActionPackedSequence,
    collate_action_packed_numpy,
    decode_action_to_response,
)
from nano_voice_agent.runtime.types import ChoiceAnswer, SystemOneResponse


@dataclass(frozen=True)
class _CascadeActionSpec:
    """Metadata and bundle layout for an exported Cascade Stage 3 `cascade_action` model."""

    META_FILE = 'meta.json'
    ONNX_FILE = 'action.onnx'
    TOKENIZER_FILE = 'action-tokenizer.json'
    REQUIRED_FILES = (META_FILE, ONNX_FILE, TOKENIZER_FILE)

    base: str
    onnx_file: str
    tokenizer_file: str
    max_tokens: int
    compact_choice_labels: bool
    status_query_threshold: float
    status_query_question_name: str
    status_query_question_text: str
    has_span_head: bool
    cls_id: int
    sep_id: int
    pad_id: int
    q_id: int
    opt_id: int
    noul_id: int

    @property
    def special_ids(self) -> dict[str, int]:
        return {
            'cls_id': self.cls_id,
            'sep_id': self.sep_id,
            'pad_id': self.pad_id,
            'q_id': self.q_id,
            'opt_id': self.opt_id,
            'noul_id': self.noul_id,
        }

    @classmethod
    def load(cls, model_dir: Path) -> _CascadeActionSpec:
        check_not_lfs_pointer(model_dir / cls.ONNX_FILE)
        check_not_lfs_pointer(model_dir / f'{cls.ONNX_FILE}.data')
        meta_path = model_dir / cls.META_FILE
        with meta_path.open(encoding='utf-8') as f:
            meta = json.load(f)
        if meta.get('arch') not in ('cascade_action', 'action_selector'):
            raise ValueError(f'Expected arch="cascade_action" in {meta_path}, got {meta.get("arch")!r}')
        return cls(
            base=str(meta.get('base', 'cascade-action')),
            onnx_file=str(meta.get('onnx_file', cls.ONNX_FILE)),
            tokenizer_file=str(meta.get('tokenizer_file', cls.TOKENIZER_FILE)),
            max_tokens=int(meta.get('max_tokens', CASCADE_ACTION_MAX_TOKENS)),
            compact_choice_labels=bool(meta.get('compact_choice_labels', True)),
            status_query_threshold=float(meta.get('status_query_threshold', DEFAULT_STATUS_QUERY_THRESHOLD)),
            status_query_question_name=str(meta.get('status_query_question_name', STATUS_QUERY_QUESTION_NAME)),
            status_query_question_text=str(meta.get('status_query_question_text', STATUS_QUERY_QUESTION_TEXT)),
            has_span_head=bool(meta.get('has_span_head', True)),
            cls_id=int(meta['cls_id']),
            sep_id=int(meta['sep_id']),
            pad_id=int(meta['pad_id']),
            q_id=int(meta['q_id']),
            opt_id=int(meta['opt_id']),
            noul_id=int(meta['noul_id']),
        )


def _warmup_feed(spec: _CascadeActionSpec) -> dict:
    """Build a minimal 5-input warmup feed for OpenVINO/CUDA/NPU compilation."""
    import numpy as np

    ids = np.full((1, 16), spec.pad_id, dtype=np.int64)
    ids[0, 0] = spec.cls_id
    ids[0, 3] = spec.sep_id
    ids[0, 4] = spec.q_id
    ids[0, 5] = spec.opt_id
    ids[0, 7] = spec.opt_id
    ids[0, 9] = spec.noul_id
    ids[0, 15] = spec.sep_id
    return {
        'input_ids': ids,
        'attention_mask': np.ones((1, 16), dtype=np.int64),
        'ctx_mask': np.array([[1, 1, 1, 1] + [0] * 12], dtype=np.int64),
        'marker_pos': np.array([[5, 7, 9]], dtype=np.int64),
        'q_pos': np.array([[4, 4, 9]], dtype=np.int64),
    }


class ActionSelectorModel:
    """OpenVINO/CUDA/NPU adapter for Cascade Stage 3 state-aware action selector (`ParamSelector` arch v3 + status query)."""

    name = 'cascade-action'
    MODEL_DIR_ENV = 'CASCADE_ACTION_MODEL_DIR'
    DEFAULT_THREADS = DEFAULT_NLU_THREADS
    DEFAULT_BATCH_SIZE = 8

    def __init__(
        self,
        model_dir: str | Path,
        threads: int | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        *,
        _tokenizer: Callable[[str], Sequence[int]] | None = None,
        _runner: OpenVINORunner | None = None,
    ) -> None:
        folder = Path(model_dir)
        self._spec = _CascadeActionSpec.load(folder)
        self.model = self._spec.base
        self.model_dir = str(folder)
        from nano_voice_agent.runtime.registry import load_model_identity

        self.model_identity = load_model_identity(folder, model_type='action', fallback_base=self._spec.base)
        self.model_id = self.model_identity['model_id']
        self._batch_size = max(1, int(batch_size))
        self._tokenizer = _tokenizer or FastTokenizer(folder / self._spec.tokenizer_file)
        self._runner = _runner or OpenVINORunner(
            folder / self._spec.onnx_file,
            num_outputs=2 if self._spec.has_span_head else 1,
            threads=threads,
            warmup_feed=_warmup_feed(self._spec),
            npu_buckets=NpuBucketSpec(
                buckets=((256, 32), (512, 96), (1024, 256)),
                pad_id=self._spec.pad_id,
                marker_keys=('marker_pos', 'q_pos'),
                marker_outputs=(0,),
                seq_outputs=(1,) if self._spec.has_span_head else (),
            ),
        )

    @property
    def context_mode(self) -> str:
        return CASCADE_CONTEXT_MODE

    @property
    def has_span_head(self) -> bool:
        return self._spec.has_span_head

    @classmethod
    def resolve_model_dir(cls, configured: str | None, root: Path, env_name: str = MODEL_DIR_ENV) -> Path:
        return resolve_cascade_model_dir('action', configured, root, env_name, required_files=_CascadeActionSpec.REQUIRED_FILES)

    def _finalize_prediction(self, merged: SystemOneResponse, entity_domain: str) -> ActionPrediction:
        """Compute status-query classification from the dedicated `is_status_query` noul."""
        del entity_domain
        sq_ans = merged.noul_answers.get(self._spec.status_query_question_name)
        sq_conf = float(sq_ans.noul) if sq_ans is not None else 0.0
        is_status_query = sq_conf >= self._spec.status_query_threshold

        return ActionPrediction(
            response=merged,
            is_status_query=is_status_query,
            status_query_confidence=sq_conf,
        )

    def predict_batch(
        self,
        items: Sequence[tuple[str, Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]], str]],
    ) -> list[ActionPrediction]:
        """Pack multiple entity action queries with compressed `H:/Q:/G:` context and run batched inference."""
        if not items:
            return []

        merged_by_item: list[SystemOneResponse] = []
        domains: list[str] = []
        has_seqs: list[bool] = []
        flat_work: list[tuple[int, ActionPackedSequence]] = []

        for idx, (context, questions, raw_domain) in enumerate(items):
            domain = raw_domain or ''
            domains.append(domain)
            qs = ensure_status_query_question(
                questions,
                question_name=self._spec.status_query_question_name,
                question_text=self._spec.status_query_question_text,
            )
            seqs = pack_set_state_query(
                context,
                qs,
                self._tokenizer,
                self._spec.special_ids,
                max_tokens=self._spec.max_tokens,
                compact_choice_labels=self._spec.compact_choice_labels,
                context_mode=CASCADE_CONTEXT_MODE,
            )
            merged = SystemOneResponse()
            merged_by_item.append(merged)
            has_seqs.append(bool(seqs))
            for seq in seqs:
                for name in seq.empty_choice_names:
                    merged[name] = ChoiceAnswer([])
                if seq.marker_pos or any(sl.q_type == 'span' for sl in seq.slices):
                    flat_work.append((idx, seq))

        for start in range(0, len(flat_work), self._batch_size):
            chunk_pairs = flat_work[start : start + self._batch_size]
            chunk_seqs = [seq for _, seq in chunk_pairs]
            feed = collate_action_packed_numpy(chunk_seqs, self._spec.pad_id)
            outputs = self._runner.infer(feed)
            logits = outputs[0]
            span_batch = outputs[1] if (self._spec.has_span_head and len(outputs) >= 2) else None
            for row_i, (item_idx, seq) in enumerate(chunk_pairs):
                decoded = decode_action_to_response([seq], logits[row_i : row_i + 1])
                target_merged = merged_by_item[item_idx]
                for name, ans in decoded:
                    target_merged[name] = ans
                if span_batch is not None:
                    span_answers = decode_span_answers([seq], span_batch[row_i : row_i + 1])
                    for name, ans in span_answers.items():
                        target_merged[name] = ans

        return [
            self._finalize_prediction(merged, domain) if present else ActionPrediction(response=SystemOneResponse())
            for merged, domain, present in zip(merged_by_item, domains, has_seqs)
        ]

    def predict(
        self,
        context: str,
        questions: JsonChoices,
        *,
        entity_domain: str = '',
    ) -> ActionPrediction:
        """Pack compressed context + questions, run inference, and return `ActionPrediction`."""
        return self.predict_batch([(context, questions, entity_domain)])[0]
