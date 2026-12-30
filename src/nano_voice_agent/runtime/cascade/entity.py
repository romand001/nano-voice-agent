"""Torch-free OpenVINO/CUDA/NPU runtime adapter for Cascade Stage 2 (`EntitySelectorModel`)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from nano_voice_agent.contract.contract import (
    NONE_ENTITY_TEXT,
    select_entities_from_probs as _contract_select_entities,
)
from nano_voice_agent.runtime.agentic.types import format_agentic_entity_texts
from nano_voice_agent.runtime.cascade.types import (
    CASCADE_CONTEXT_MODE,
    CASCADE_ENTITY_DIM,
    CASCADE_ENTITY_MAX_TOKENS,
    CASCADE_MAX_SELECTED,
    CASCADE_NONE_ENTITY_ID,
    CASCADE_RERANKER_MAX_TOKENS,
    CASCADE_RERANKER_TOP_K,
    DEFAULT_ENTITY_THRESHOLD,
    DEFAULT_NONE_THRESHOLD,
    EntitySelection,
    resolve_cascade_model_dir,
)
from nano_voice_agent.runtime.openvino_runner import (
    DEFAULT_THREADS as DEFAULT_NLU_THREADS,
    FastTokenizer,
    NpuBucketSpec,
    OpenVINORunner,
    check_not_lfs_pointer,
    left_truncate_encode,
    sigmoid,
    softmax,
)


def select_entities_from_probs(
    candidate_probs: Sequence[tuple[str, float]],
    none_prob: float,
    *,
    entity_threshold: float = DEFAULT_ENTITY_THRESHOLD,
    none_threshold: float = DEFAULT_NONE_THRESHOLD,
    multi_entity_margin: float | None = None,
    max_selected: int = CASCADE_MAX_SELECTED,
    none_entity_id: str = CASCADE_NONE_ENTITY_ID,
) -> list[tuple[str, float]]:
    """Apply shared multi-entity thresholding and `none` gating via `contract`."""
    return _contract_select_entities(
        candidate_probs,
        none_prob,
        entity_threshold=entity_threshold,
        none_threshold=none_threshold,
        multi_entity_margin=multi_entity_margin,
        max_selected=max_selected,
        none_entity_id=none_entity_id,
    )


@dataclass(frozen=True)
class _ThresholdSpec:
    """Calibrated multi-entity selection thresholds."""

    entity_threshold: float = DEFAULT_ENTITY_THRESHOLD
    none_threshold: float = DEFAULT_NONE_THRESHOLD
    multi_entity_margin: float | None = None
    max_selected: int = CASCADE_MAX_SELECTED

    @classmethod
    def from_mapping(cls, raw: dict[str, Any], fallback: _ThresholdSpec | None = None) -> _ThresholdSpec:
        fb = fallback or cls()
        margin = raw.get('multi_entity_margin', fb.multi_entity_margin)
        return cls(
            entity_threshold=float(raw.get('entity_threshold', fb.entity_threshold)),
            none_threshold=float(raw.get('none_threshold', fb.none_threshold)),
            multi_entity_margin=None if margin is None else float(margin),
            max_selected=int(raw.get('max_selected', fb.max_selected)),
        )


@dataclass(frozen=True)
class _RerankerSpec:
    """Metadata for Cascade Stage 2 top-K cross-encoder reranker (`entity_reranker.onnx`)."""

    onnx_file: str
    tokenizer_file: str
    max_tokens: int
    top_k: int
    cls_id: int
    sep_id: int
    pad_id: int
    cand_id: int
    none_id: int
    thresholds: _ThresholdSpec
    reranker_weight: float = 1.0

    @classmethod
    def load(
        cls,
        raw: dict[str, Any],
        top_thresholds: _ThresholdSpec,
        default_top_k: int,
        default_reranker_weight: float = 1.0,
    ) -> _RerankerSpec:
        return cls(
            onnx_file=str(raw.get('onnx_file', 'entity_reranker.onnx')),
            tokenizer_file=str(raw.get('tokenizer_file', 'entity_reranker-tokenizer.json')),
            max_tokens=int(raw.get('max_tokens', CASCADE_RERANKER_MAX_TOKENS)),
            top_k=int(raw.get('top_k', default_top_k)),
            cls_id=int(raw['cls_id']),
            sep_id=int(raw['sep_id']),
            pad_id=int(raw['pad_id']),
            cand_id=int(raw['cand_id']),
            none_id=int(raw['none_id']),
            thresholds=_ThresholdSpec.from_mapping(raw, fallback=top_thresholds),
            reranker_weight=float(raw.get('reranker_weight', default_reranker_weight)),
        )


@dataclass(frozen=True)
class _EntitySpec:
    """Metadata and bundle layout for an exported Cascade Stage 2 `cascade_entity` model."""

    META_FILE = 'meta.json'
    ONNX_FILE = 'entity.onnx'
    TOKENIZER_FILE = 'entity-tokenizer.json'
    REQUIRED_FILES = (META_FILE, ONNX_FILE, TOKENIZER_FILE)

    base: str
    bi_encoder_file: str
    bi_encoder_tokenizer: str
    max_tokens: int
    entity_dim: int
    logit_scale: float
    bce_bias: float | None
    none_entity_id: str
    none_entity_text: str
    cls_id: int
    sep_id: int
    pad_id: int
    bi_thresholds: _ThresholdSpec
    reranker: _RerankerSpec | None

    @classmethod
    def load(cls, model_dir: Path) -> _EntitySpec:
        check_not_lfs_pointer(model_dir / cls.ONNX_FILE)
        check_not_lfs_pointer(model_dir / f'{cls.ONNX_FILE}.data')
        meta_path = model_dir / cls.META_FILE
        with meta_path.open(encoding='utf-8') as f:
            meta = json.load(f)
        if meta.get('arch') not in ('cascade_entity', 'entity_selector'):
            raise ValueError(f'Expected arch="cascade_entity" in {meta_path}, got {meta.get("arch")!r}')

        top_thresholds = _ThresholdSpec.from_mapping(meta)
        bi_thresholds = _ThresholdSpec.from_mapping(
            dict(meta.get('bi_encoder_thresholds') or {}),
            fallback=top_thresholds,
        )
        default_top_k = int(meta.get('reranker_top_k', CASCADE_RERANKER_TOP_K))
        top_reranker_weight = float(meta.get('reranker_weight', 1.0))
        raw_reranker = meta.get('reranker')
        reranker = (
            _RerankerSpec.load(
                raw_reranker,
                top_thresholds,
                default_top_k,
                default_reranker_weight=top_reranker_weight,
            )
            if isinstance(raw_reranker, dict) and raw_reranker.get('enabled')
            else None
        )
        raw_bias = meta.get('bce_bias')
        return cls(
            base=str(meta.get('base', 'cascade-entity')),
            bi_encoder_file=str(meta.get('bi_encoder_file', cls.ONNX_FILE)),
            bi_encoder_tokenizer=str(meta.get('bi_encoder_tokenizer', cls.TOKENIZER_FILE)),
            max_tokens=int(meta.get('max_tokens', CASCADE_ENTITY_MAX_TOKENS)),
            entity_dim=int(meta.get('entity_dim', CASCADE_ENTITY_DIM)),
            logit_scale=float(meta.get('logit_scale', 15.0)),
            bce_bias=None if raw_bias is None else float(raw_bias),
            none_entity_id=str(meta.get('none_entity_id', CASCADE_NONE_ENTITY_ID)),
            none_entity_text=str(meta.get('none_entity_text', NONE_ENTITY_TEXT)),
            cls_id=int(meta['cls_id']),
            sep_id=int(meta['sep_id']),
            pad_id=int(meta['pad_id']),
            bi_thresholds=bi_thresholds,
            reranker=reranker,
        )


def pack_reranker_sequence(
    context: str,
    candidate_texts: Sequence[str],
    none_text: str,
    tokenizer: Callable[[str], Sequence[int]],
    *,
    max_tokens: int,
    cls_id: int,
    sep_id: int,
    cand_id: int,
    none_id: int,
) -> dict:
    """Pack `[CLS] <context> [SEP] <<CAND>> c_0 ... <<CAND>> c_{K-1} <<NONE>> none [SEP]` for reranking."""
    import numpy as np

    # Pre-encode candidates and none sentinel first so markers are never truncated.
    cand_bodies = [list(tokenizer(text)) for text in candidate_texts]
    none_body = list(tokenizer(none_text))
    ctx_body = list(tokenizer(context.strip()))

    tail_len = sum(1 + len(b) for b in cand_bodies) + (1 + len(none_body))
    min_ctx = min(len(ctx_body), 16)
    max_tail = max(len(cand_bodies) + 1, max_tokens - 3 - min_ctx)
    if tail_len > max_tail and cand_bodies:
        per_cand = max(1, (max_tail - (1 + len(none_body)) - len(cand_bodies)) // len(cand_bodies))
        cand_bodies = [b[:per_cand] for b in cand_bodies]
        tail_len = sum(1 + len(b) for b in cand_bodies) + (1 + len(none_body))
        if tail_len > max_tail:
            none_cap = max(0, max_tail - sum(1 + len(b) for b in cand_bodies) - 1)
            none_body = none_body[:none_cap]
            tail_len = sum(1 + len(b) for b in cand_bodies) + (1 + len(none_body))

    # Left-truncate context so the active `Q:` command at the tail stays intact.
    ctx_budget = max(0, max_tokens - 3 - tail_len)
    if len(ctx_body) > ctx_budget:
        ctx_body = ctx_body[-ctx_budget:] if ctx_budget > 0 else []

    ids: list[int] = [cls_id, *ctx_body, sep_id]
    ctx_len = len(ids)
    cand_pos: list[int] = []
    for body in cand_bodies:
        cand_pos.append(len(ids))
        ids.append(cand_id)
        ids.extend(body)
    cand_pos.append(len(ids))
    ids.append(none_id)
    ids.extend(none_body)
    ids.append(sep_id)

    seq_len = len(ids)
    ctx_mask = np.zeros((1, seq_len), dtype=np.int64)
    ctx_mask[0, :ctx_len] = 1
    return {
        'input_ids': np.asarray([ids], dtype=np.int64),
        'attention_mask': np.ones((1, seq_len), dtype=np.int64),
        'ctx_mask': ctx_mask,
        'cand_pos': np.asarray([cand_pos], dtype=np.int64),
    }


def _bi_warmup_feed(spec: _EntitySpec) -> dict:
    """Build a minimal warmup feed for the bi-encoder ONNX graph."""
    import numpy as np

    ids = np.full((1, 8), spec.pad_id, dtype=np.int64)
    ids[0, 0] = spec.cls_id
    ids[0, 1] = spec.sep_id
    mask = np.zeros((1, 8), dtype=np.int64)
    mask[0, :2] = 1
    return {'input_ids': ids, 'attention_mask': mask}


def _reranker_warmup_feed(spec: _RerankerSpec) -> dict:
    """Build a minimal warmup feed for the cross-encoder reranker ONNX graph."""
    import numpy as np

    ids = np.array(
        [[spec.cls_id, spec.pad_id, spec.sep_id, spec.cand_id, spec.pad_id, spec.none_id, spec.pad_id, spec.sep_id]],
        dtype=np.int64,
    )
    return {
        'input_ids': ids,
        'attention_mask': np.ones((1, 8), dtype=np.int64),
        'ctx_mask': np.array([[1, 1, 1, 0, 0, 0, 0, 0]], dtype=np.int64),
        'cand_pos': np.array([[3, 5]], dtype=np.int64),
    }


class EntitySelectorModel:
    """OpenVINO/CUDA/NPU adapter for Cascade Stage 2 bi-encoder + top-K cross-encoder reranker."""

    name = 'cascade-entity'
    MODEL_DIR_ENV = 'CASCADE_ENTITY_MODEL_DIR'
    DEFAULT_THREADS = DEFAULT_NLU_THREADS
    INDEX_BATCH_SIZE = 64

    def __init__(
        self,
        model_dir: str | Path,
        threads: int | None = None,
        *,
        _tokenizer: Callable[[str], Sequence[int]] | None = None,
        _runner: OpenVINORunner | None = None,
        _reranker_tokenizer: Callable[[str], Sequence[int]] | None = None,
        _reranker_runner: OpenVINORunner | None = None,
    ) -> None:
        folder = Path(model_dir)
        self._spec = _EntitySpec.load(folder)
        self.model = self._spec.base
        self.model_dir = str(folder)
        from nano_voice_agent.runtime.registry import load_model_identity

        self.model_identity = load_model_identity(folder, model_type='entity', fallback_base=self._spec.base)
        self.model_id = self.model_identity['model_id']
        self._tokenizer = _tokenizer or FastTokenizer(folder / self._spec.bi_encoder_tokenizer)
        self._runner = _runner or OpenVINORunner(
            folder / self._spec.bi_encoder_file,
            num_outputs=2,
            threads=threads,
            warmup_feed=_bi_warmup_feed(self._spec),
            npu_buckets=NpuBucketSpec(
                buckets=((64, None), (128, None)),
                pad_id=self._spec.pad_id,
            ),
        )

        # Load top-K cross-encoder reranker when present and enabled in meta.json.
        self._reranker_tokenizer: Callable[[str], Sequence[int]] | None = None
        self._reranker_runner: OpenVINORunner | None = None
        if self._spec.reranker is not None:
            r_spec = self._spec.reranker
            r_onnx = folder / r_spec.onnx_file
            r_tok = folder / r_spec.tokenizer_file
            if _reranker_runner is not None or (r_onnx.is_file() and r_tok.is_file()):
                if r_onnx.is_file():
                    check_not_lfs_pointer(r_onnx)
                    check_not_lfs_pointer(folder / f'{r_spec.onnx_file}.data')
                self._reranker_tokenizer = _reranker_tokenizer or FastTokenizer(r_tok)
                self._reranker_runner = _reranker_runner or OpenVINORunner(
                    r_onnx,
                    num_outputs=1,
                    threads=threads,
                    warmup_feed=_reranker_warmup_feed(r_spec),
                    npu_buckets=NpuBucketSpec(
                        buckets=((192, 8), (384, 8)),
                        pad_id=r_spec.pad_id,
                        marker_keys=('cand_pos',),
                        marker_outputs=(0,),
                    ),
                )

        self._entity_ids: list[str] = []
        self._entity_texts: list[str] = []
        self._non_none_indices: list[int] = []
        self._entity_bank = None
        self._none_index: int | None = None

    @property
    def reranker_enabled(self) -> bool:
        return self._reranker_runner is not None and self._spec.reranker is not None

    @classmethod
    def resolve_model_dir(cls, configured: str | None, root: Path, env_name: str = MODEL_DIR_ENV) -> Path:
        return resolve_cascade_model_dir('entity', configured, root, env_name, required_files=_EntitySpec.REQUIRED_FILES)

    def index_entities(self, entities: Sequence[Any], area_names: dict[str, str] | None = None) -> None:
        """Encode all catalog entities (compressed labels) plus `none` into L2-normalized bi-encoder keys."""
        import numpy as np

        ent_list = list(entities)
        formatted_map = format_agentic_entity_texts(
            [e for e in ent_list if str(e.id) != self._spec.none_entity_id],
            area_names or {},
            context_mode=CASCADE_CONTEXT_MODE,
        )

        ids: list[str] = []
        texts: list[str] = []
        has_none = False
        for ent in ent_list:
            eid = str(ent.id)
            if eid == self._spec.none_entity_id:
                has_none = True
                ids.append(eid)
                texts.append(self._spec.none_entity_text)
            else:
                ids.append(eid)
                texts.append(formatted_map.get(eid, getattr(ent, 'friendly_name', eid)))

        if not has_none:
            ids.append(self._spec.none_entity_id)
            texts.append(self._spec.none_entity_text)

        # Encode entity keys in bounded batches so dynamic ONNX batch limits are respected.
        chunks: list[np.ndarray] = []
        for start in range(0, len(texts), self.INDEX_BATCH_SIZE):
            feed = left_truncate_encode(
                texts[start : start + self.INDEX_BATCH_SIZE],
                self._tokenizer,
                max_tokens=self._spec.max_tokens,
                cls_id=self._spec.cls_id,
                sep_id=self._spec.sep_id,
                pad_id=self._spec.pad_id,
            )
            _, keys = self._runner.infer(feed)
            chunks.append(np.asarray(keys, dtype=np.float64))

        bank = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, self._spec.entity_dim), dtype=np.float64)
        norms = np.linalg.norm(bank, axis=-1, keepdims=True)
        self._entity_bank = bank / np.clip(norms, 1e-8, None)
        self._entity_ids = ids
        self._entity_texts = texts
        self._non_none_indices = [i for i, eid in enumerate(ids) if eid != self._spec.none_entity_id]
        self._none_index = ids.index(self._spec.none_entity_id)

    def select(self, context: str, *, top_k: int = CASCADE_RERANKER_TOP_K) -> EntitySelection:
        """Retrieve top-K entities via bi-encoder, rerank with cross-encoder, and apply multi-entity thresholds."""
        import numpy as np

        if self._entity_bank is None or not self._entity_ids:
            return EntitySelection()

        # 1. Bi-encoder query embedding and scaled cosine similarity across the cached catalog.
        feed = left_truncate_encode(
            [context],
            self._tokenizer,
            max_tokens=self._spec.max_tokens,
            cls_id=self._spec.cls_id,
            sep_id=self._spec.sep_id,
            pad_id=self._spec.pad_id,
        )
        e_query, _ = self._runner.infer(feed)
        q_vec = np.asarray(e_query[0], dtype=np.float64)
        q_vec = q_vec / max(1e-8, float(np.linalg.norm(q_vec)))
        logits = (self._entity_bank @ q_vec) * self._spec.logit_scale

        non_none_indices = self._non_none_indices

        # 2. Cross-encoder rerank over top-K retrieved candidates (with optional calibrated score blend).
        if self.reranker_enabled and non_none_indices:
            r_spec = self._spec.reranker
            assert r_spec is not None and self._reranker_tokenizer is not None and self._reranker_runner is not None
            k = max(1, min(len(non_none_indices), int(r_spec.top_k)))
            top_idx = sorted(non_none_indices, key=lambda i: float(logits[i]), reverse=True)[:k]
            cand_ids = [self._entity_ids[i] for i in top_idx]
            cand_texts = [self._entity_texts[i] for i in top_idx]
            r_feed = pack_reranker_sequence(
                context,
                cand_texts,
                self._spec.none_entity_text,
                self._reranker_tokenizer,
                max_tokens=r_spec.max_tokens,
                cls_id=r_spec.cls_id,
                sep_id=r_spec.sep_id,
                cand_id=r_spec.cand_id,
                none_id=r_spec.none_id,
            )
            (r_logits,) = self._reranker_runner.infer(r_feed)
            row = np.asarray(r_logits[0], dtype=np.float64).reshape(-1)
            rr_cand_probs = [sigmoid(float(row[i])) for i in range(len(cand_ids))]
            rr_none_prob = sigmoid(float(row[len(cand_ids)]))
            w = float(r_spec.reranker_weight)
            if w < 1.0:
                if self._spec.bce_bias is not None:
                    bi_all = [sigmoid(float(x) - self._spec.bce_bias) for x in logits]
                else:
                    bi_all = softmax(logits)
                cand_probs = [
                    (eid, w * rr_p + (1.0 - w) * float(bi_all[idx]))
                    for eid, idx, rr_p in zip(cand_ids, top_idx, rr_cand_probs)
                ]
                bi_none = float(bi_all[self._none_index]) if self._none_index is not None else 0.0
                none_prob = w * rr_none_prob + (1.0 - w) * bi_none
            else:
                cand_probs = list(zip(cand_ids, rr_cand_probs))
                none_prob = rr_none_prob
            thresholds = r_spec.thresholds
            effective_none_threshold = thresholds.none_threshold
        else:
            if self._spec.bce_bias is not None:
                all_probs = [sigmoid(float(x) - self._spec.bce_bias) for x in logits]
                effective_none_threshold = self._spec.bi_thresholds.none_threshold
            else:
                all_probs = softmax(logits)
                effective_none_threshold = 0.0
            cand_probs = [(self._entity_ids[i], float(all_probs[i])) for i in non_none_indices]
            none_prob = float(all_probs[self._none_index]) if self._none_index is not None else 0.0
            thresholds = self._spec.bi_thresholds

        # 3. Apply multi-entity selection thresholds and package EntitySelection.
        selected = select_entities_from_probs(
            cand_probs,
            none_prob,
            entity_threshold=thresholds.entity_threshold,
            none_threshold=effective_none_threshold,
            multi_entity_margin=thresholds.multi_entity_margin,
            max_selected=thresholds.max_selected,
            none_entity_id=self._spec.none_entity_id,
        )
        all_scored = sorted(
            [*cand_probs, (self._spec.none_entity_id, float(none_prob))],
            key=lambda item: item[1],
            reverse=True,
        )
        top_k_n = max(1, int(top_k), len(selected))
        selected_ids = tuple(eid for eid, _ in selected)
        scores = {eid: float(prob) for eid, prob in selected}
        confidence = float(selected[0][1]) if selected else float(none_prob)
        return EntitySelection(
            entity_ids=selected_ids,
            confidence=confidence,
            scores=scores,
            top_k=tuple((eid, float(prob)) for eid, prob in all_scored[:top_k_n]),
        )
