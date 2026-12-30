"""Torch-free OpenVINO CPU runtime adapter for the dedicated noul-only `ReadoutSelectorModel`."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from nano_voice_agent.entities.entity import JsonChoices
from nano_voice_agent.runtime.agentic.types import (
    AGENTIC_MAX_TOKENS,
    DEFAULT_CONTEXT_MODE,
    ReadoutSelectorPrediction,
    compress_questions,
    fit_pinned_context_sections,
    normalize_context_mode,
    resolve_agentic_model_dir,
    split_context_sections,
)
from nano_voice_agent.runtime.openvino_runner import FastTokenizer, NpuBucketSpec, OpenVINORunner, sigmoid
from nano_voice_agent.runtime.types import NoulAnswer, SystemOneResponse

_CHUNK_CTX_RESERVE = 192


@dataclass
class SpeakPackedSequence:
    """Single packed encoder input sequence covering context and `speak_*` noul markers."""

    input_ids: list[int]
    ctx_len: int
    marker_pos: list[int]
    question_names: list[str]


def _build_speak_sequence(
    ctx_ids: Sequence[int],
    chunk_qs: Sequence[tuple[str, list[int]]],
    *,
    cls_id: int,
    sep_id: int,
) -> SpeakPackedSequence:
    """Assemble `[CLS] <context> [SEP] <<NOUL>> q_0 ... [SEP]` with marker offsets."""
    ids: list[int] = [cls_id, *ctx_ids, sep_id]
    ctx_len = len(ids)
    marker_pos: list[int] = []
    question_names: list[str] = []

    for name, tokens in chunk_qs:
        marker_pos.append(len(ids))
        question_names.append(name)
        ids.extend(tokens)

    ids.append(sep_id)
    return SpeakPackedSequence(
        input_ids=ids,
        ctx_len=ctx_len,
        marker_pos=marker_pos,
        question_names=question_names,
    )


def pack_speak_state_query(
    context: str,
    questions: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    encode: Callable[[str], Sequence[int]],
    special_ids: Mapping[str, int],
    *,
    max_tokens: int = AGENTIC_MAX_TOKENS,
    context_mode: str = DEFAULT_CONTEXT_MODE,
) -> list[SpeakPackedSequence]:
    """Pack agentic context + noul-only `speak_*` questions with command-pinned truncation."""
    norm_qs = compress_questions(questions, context_mode=context_mode)
    if not norm_qs:
        return []

    cls_id = int(special_ids['cls_id'])
    sep_id = int(special_ids['sep_id'])
    noul_id = int(special_ids['noul_id'])

    # Pre-encode every speak question with only a leading <<NOUL>> marker (no <<Q>>/<<OPT>> tokens).
    enc_qs: list[tuple[str, list[int]]] = []
    for q in norm_qs:
        if q['type'] != 'noul':
            raise ValueError(f'ReadoutSelectorModel only supports noul questions, got {q["type"]!r} for {q["name"]!r}')
        enc_qs.append((q['name'], [noul_id, *encode(q['instructions'])]))

    hist_str, cmd_str, trace_str, tail_str = split_context_sections(context)
    hist_ids = list(encode(hist_str)) if hist_str else []
    cmd_ids = list(encode(cmd_str)) if cmd_str else []
    trace_ids = list(encode(trace_str)) if trace_str else []
    tail_ids = list(encode(tail_str)) if tail_str else []
    full_ctx_ids = hist_ids + cmd_ids + trace_ids + tail_ids

    total_q_len = sum(len(toks) for _, toks in enc_qs)

    # Fast path: entire context + all speak questions fit within max_tokens.
    if len(full_ctx_ids) + total_q_len + 3 <= max_tokens:
        return [_build_speak_sequence(full_ctx_ids, enc_qs, cls_id=cls_id, sep_id=sep_id)]

    # Single-sequence fit by trimming oldest history then trace while preserving active command & target tail.
    q_single_limit = max_tokens - min(_CHUNK_CTX_RESERVE, max(32, max_tokens // 4))
    if total_q_len <= q_single_limit:
        ctx_budget = max_tokens - total_q_len - 3
        fitted = fit_pinned_context_sections(hist_ids, cmd_ids, trace_ids, tail_ids, ctx_budget)
        return [_build_speak_sequence(fitted, enc_qs, cls_id=cls_id, sep_id=sep_id)]

    # Fallback multi-chunk split when speak questions exceed a single-sequence budget.
    max_single_q = max(len(toks) for _, toks in enc_qs)
    max_ctx_allowed = max(1, max_tokens - max_single_q - 3)
    target_ctx_cap = min(max_ctx_allowed, max(_CHUNK_CTX_RESERVE - 3, max_tokens // 3))
    shared_ctx = fit_pinned_context_sections(hist_ids, cmd_ids, trace_ids, tail_ids, target_ctx_cap)
    q_chunk_budget = max(1, max_tokens - len(shared_ctx) - 3)

    chunks: list[list[tuple[str, list[int]]]] = []
    cur: list[tuple[str, list[int]]] = []
    cur_len = 0
    for item in enc_qs:
        q_len = len(item[1])
        if cur and cur_len + q_len > q_chunk_budget:
            chunks.append(cur)
            cur = [item]
            cur_len = q_len
        else:
            cur.append(item)
            cur_len += q_len
    if cur:
        chunks.append(cur)

    out: list[SpeakPackedSequence] = []
    for ch in chunks:
        ch_q_len = sum(len(toks) for _, toks in ch)
        ch_ctx = shared_ctx
        if len(ch_ctx) + ch_q_len + 3 > max_tokens:
            rem = max(0, max_tokens - ch_q_len - 3)
            ch_ctx = fit_pinned_context_sections(hist_ids, cmd_ids, trace_ids, tail_ids, rem)
        out.append(_build_speak_sequence(ch_ctx, ch, cls_id=cls_id, sep_id=sep_id))
    return out


def collate_speak_packed_numpy(seqs: Sequence[SpeakPackedSequence], pad_id: int) -> dict:
    """Collate `SpeakPackedSequence` objects into 4 padded `int64` NumPy input arrays."""
    import numpy as np

    bsz = len(seqs)
    max_len = max(len(s.input_ids) for s in seqs)
    max_m = max(1, max(len(s.marker_pos) for s in seqs))

    input_ids = np.full((bsz, max_len), pad_id, dtype=np.int64)
    attention_mask = np.zeros((bsz, max_len), dtype=np.int64)
    ctx_mask = np.zeros((bsz, max_len), dtype=np.int64)
    marker_pos = np.zeros((bsz, max_m), dtype=np.int64)

    for i, s in enumerate(seqs):
        slen = len(s.input_ids)
        input_ids[i, :slen] = s.input_ids
        attention_mask[i, :slen] = 1
        ctx_mask[i, : s.ctx_len] = 1
        mlen = len(s.marker_pos)
        if mlen:
            marker_pos[i, :mlen] = s.marker_pos

    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'ctx_mask': ctx_mask,
        'marker_pos': marker_pos,
    }


def decode_speak_to_response(seqs: Sequence[SpeakPackedSequence], logits_batch: Any) -> SystemOneResponse:
    """Decode `(B, M)` scalar noul logits into a `SystemOneResponse`."""
    import numpy as np

    arr = np.asarray(logits_batch, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    response = SystemOneResponse()
    for seq, row in zip(seqs, arr):
        for idx, name in enumerate(seq.question_names):
            response[name] = NoulAnswer(noul=sigmoid(float(row[idx])))
    return response


@dataclass(frozen=True)
class _ReadoutSelectorSpec:
    """Metadata and on-disk bundle layout for an exported `ReadoutSelector` specialist model."""

    META_FILE = 'meta.json'
    ONNX_FILE = 'speak_state.onnx'
    TOKENIZER_FILE = 'speak_state-tokenizer.json'
    REQUIRED_FILES = (META_FILE, ONNX_FILE, TOKENIZER_FILE)
    VALID_ARCHS = ('readout_selector', 'agentic_speak_state')

    base: str
    onnx_file: str
    tokenizer_file: str
    max_tokens: int
    context_mode: str
    cls_id: int
    sep_id: int
    pad_id: int
    noul_id: int

    @property
    def special_ids(self) -> dict[str, int]:
        return {
            'cls_id': self.cls_id,
            'sep_id': self.sep_id,
            'pad_id': self.pad_id,
            'noul_id': self.noul_id,
        }

    @classmethod
    def load(cls, model_dir: Path) -> _ReadoutSelectorSpec:
        """Load and validate `meta.json` for `ReadoutSelector` (accepting new and legacy `arch` values)."""
        meta_path = model_dir / cls.META_FILE
        with meta_path.open(encoding='utf-8') as f:
            meta = json.load(f)
        if meta.get('arch') not in cls.VALID_ARCHS:
            raise ValueError(
                f'Expected arch in {cls.VALID_ARCHS} in {meta_path}, got {meta.get("arch")!r}'
            )
        # Resolve preferred Scheme 1 filenames if present, falling back to legacy `speak_state.*` layout.
        default_onnx = 'readout.onnx' if (model_dir / 'readout.onnx').is_file() else cls.ONNX_FILE
        default_tok = (
            'readout-tokenizer.json'
            if (model_dir / 'readout-tokenizer.json').is_file()
            else cls.TOKENIZER_FILE
        )
        return cls(
            base=str(meta.get('base', 'readout-selector')),
            onnx_file=str(meta.get('onnx_file', default_onnx)),
            tokenizer_file=str(meta.get('tokenizer_file', default_tok)),
            max_tokens=int(meta.get('max_tokens', AGENTIC_MAX_TOKENS)),
            context_mode=normalize_context_mode(meta.get('context_mode', DEFAULT_CONTEXT_MODE)),
            cls_id=int(meta['cls_id']),
            sep_id=int(meta['sep_id']),
            pad_id=int(meta['pad_id']),
            noul_id=int(meta['noul_id']),
        )


_SpeakStateSpec = _ReadoutSelectorSpec


def _warmup_feed(spec: _ReadoutSelectorSpec) -> dict:
    """Build a minimal 4-input warmup feed for OpenVINO CPU compilation."""
    import numpy as np

    ids = np.full((1, 12), spec.pad_id, dtype=np.int64)
    ids[0, 0] = spec.cls_id
    ids[0, 3] = spec.sep_id
    ids[0, 4] = spec.noul_id
    ids[0, 7] = spec.noul_id
    ids[0, 11] = spec.sep_id
    return {
        'input_ids': ids,
        'attention_mask': np.ones((1, 12), dtype=np.int64),
        'ctx_mask': np.array([[1, 1, 1, 1] + [0] * 8], dtype=np.int64),
        'marker_pos': np.array([[4, 7]], dtype=np.int64),
    }


class ReadoutSelectorModel:
    """OpenVINO CPU runtime adapter scoring single-channel noul-only `speak_state` questions."""

    name = 'readout-selector'
    MODEL_DIR_ENV = 'AGENTIC_READOUT_MODEL_DIR'
    LEGACY_MODEL_DIR_ENV = 'AGENTIC_SPEAK_STATE_MODEL_DIR'
    DEFAULT_THREADS = 4
    DEFAULT_BATCH_SIZE = 8

    def __init__(
        self,
        model_dir: str | Path,
        threads: int = DEFAULT_THREADS,
        batch_size: int = DEFAULT_BATCH_SIZE,
        *,
        _tokenizer: Callable[[str], Sequence[int]] | None = None,
        _runner: OpenVINORunner | None = None,
    ) -> None:
        folder = Path(model_dir)
        self._spec = _ReadoutSelectorSpec.load(folder)
        self.model = self._spec.base
        self.model_dir = str(folder)
        from nano_voice_agent.runtime.registry import load_model_identity

        self.model_identity = load_model_identity(folder, model_type='speak_state', fallback_base=self._spec.base)
        self.model_id = self.model_identity['model_id']
        self._batch_size = max(1, int(batch_size))
        self._tokenizer = _tokenizer or FastTokenizer(folder / self._spec.tokenizer_file)
        self._runner = _runner or OpenVINORunner(
            folder / self._spec.onnx_file,
            num_outputs=1,
            threads=threads,
            warmup_feed=_warmup_feed(self._spec),
            npu_buckets=NpuBucketSpec(
                buckets=((192, 16),),
                pad_id=self._spec.pad_id,
                marker_keys=('marker_pos',),
                marker_outputs=(0,),
            ),
        )

    @property
    def context_mode(self) -> str:
        """Context representation mode (`'standard'` or `'compressed'`) recorded in `meta.json`."""
        return self._spec.context_mode

    @classmethod
    def resolve_model_dir(
        cls,
        configured: str | None,
        root: Path,
        env_name: str = MODEL_DIR_ENV,
        *,
        fallback_configured: str | None = None,
    ) -> Path:
        """Resolve an explicit, registry-active, or default export directory for `ReadoutSelector`."""
        return resolve_agentic_model_dir(
            'readout',
            configured,
            root,
            env_name,
            required_files=None,
            fallback_configured=fallback_configured,
        )

    def predict(
        self,
        context: str,
        questions: JsonChoices,
    ) -> ReadoutSelectorPrediction:
        """Pack context + `speak_*` noul questions, run batched OpenVINO inference, and return `ReadoutSelectorPrediction`."""
        seqs = pack_speak_state_query(
            context,
            questions,
            self._tokenizer,
            self._spec.special_ids,
            max_tokens=self._spec.max_tokens,
            context_mode=self._spec.context_mode,
        )
        if not seqs:
            return ReadoutSelectorPrediction(response=SystemOneResponse())

        merged = SystemOneResponse()
        non_empty = [seq for seq in seqs if seq.marker_pos]
        for start in range(0, len(non_empty), self._batch_size):
            chunk = non_empty[start : start + self._batch_size]
            feed = collate_speak_packed_numpy(chunk, self._spec.pad_id)
            (logits,) = self._runner.infer(feed)
            decoded = decode_speak_to_response(chunk, logits)
            for name, ans in decoded:
                merged[name] = ans

        return ReadoutSelectorPrediction(response=merged)


# Backwards-compatible alias for pre-Scheme-1 callers.
SpeakStateModel = ReadoutSelectorModel
