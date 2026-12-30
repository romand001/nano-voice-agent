"""Torch-free OpenVINO CPU runtime adapter for the dedicated `ParamSelectorModel` (`set_state` specialist)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

from nano_voice_agent.entities.entity import JsonChoices
from nano_voice_agent.runtime.agentic.types import (
    AGENTIC_MAX_TOKENS,
    DEFAULT_CONTEXT_MODE,
    ParamSelectorPrediction,
    compress_questions,
    fit_pinned_context_sections,
    normalize_context_mode,
    resolve_agentic_model_dir,
    split_context_sections,
)
from nano_voice_agent.runtime.openvino_runner import FastTokenizer, NpuBucketSpec, OpenVINORunner, softmax
from nano_voice_agent.runtime.trigger.action_packing import (
    ActionPackedSequence,
    _build_sequence,
    _encode_question,
    collate_action_packed_numpy,
    decode_action_to_response,
)
from nano_voice_agent.runtime.types import ChoiceAnswer, SpanAnswer, SystemOneResponse

_CHUNK_CTX_RESERVE = 192
DEFAULT_MAX_SPAN_TOKENS = 32


def _encode_cmd_with_offsets(
    encode: Callable[[str], Sequence[int]],
    cmd_str: str,
) -> tuple[list[int], tuple[tuple[int, int], ...]]:
    """Encode `cmd_str` returning `(ids, char_offsets)` when the tokenizer exposes offsets."""
    if not cmd_str:
        return [], ()
    fn = getattr(encode, 'encode_with_offsets', None)
    if callable(fn):
        ids, offsets = fn(cmd_str)
        return list(ids), tuple((int(a), int(b)) for a, b in offsets)
    return list(encode(cmd_str)), ()


def _cmd_body_char_bounds(cmd_str: str) -> tuple[int, int]:
    """Return `(start, end)` character bounds of the spoken clause inside a formatted `Q:` or quoted command line."""
    end = len(cmd_str.rstrip('\r\n'))
    if cmd_str.startswith('Q:'):
        return 2, max(2, end)
    if cmd_str.startswith('"'):
        if end > 1 and cmd_str[end - 1] == '"':
            return 1, end - 1
        return 1, max(1, end)
    return 0, end


def _fit_ctx_with_cmd_window(
    hist_ids: Sequence[int],
    cmd_ids: Sequence[int],
    trace_ids: Sequence[int],
    tail_ids: Sequence[int],
    budget: int,
) -> tuple[list[int], int, int]:
    """Fit context sections into `budget`, also returning `(cmd_offset_in_ctx, cmd_kept_len)`."""
    fitted = fit_pinned_context_sections(hist_ids, cmd_ids, trace_ids, tail_ids, budget)
    if budget <= 0 or not cmd_ids:
        return fitted, 0, 0
    if len(hist_ids) + len(cmd_ids) + len(trace_ids) + len(tail_ids) <= budget:
        return fitted, len(hist_ids), len(cmd_ids)
    rem_for_hist = budget - len(cmd_ids) - len(trace_ids) - len(tail_ids)
    if rem_for_hist >= 0:
        return fitted, rem_for_hist, len(cmd_ids)
    rem_for_trace = budget - len(cmd_ids) - len(tail_ids)
    if rem_for_trace >= 0:
        return fitted, 0, len(cmd_ids)
    tail_cap = min(len(tail_ids), max(0, budget // 3))
    cmd_cap = max(0, budget - tail_cap)
    return fitted, 0, min(len(cmd_ids), cmd_cap)


def _attach_cmd_span_window(
    seq: ActionPackedSequence,
    cmd_str: str,
    cmd_offsets: Sequence[tuple[int, int]],
    cmd_offset_in_ctx: int,
    cmd_kept_len: int,
) -> ActionPackedSequence:
    """Attach active-command token range and clipped char offsets onto `seq` for span extraction."""
    if not cmd_str or cmd_kept_len <= 0:
        return seq
    if not cmd_offsets:
        seq.cmd_text = cmd_str
        seq.cmd_tok_start = 1 + cmd_offset_in_ctx
        seq.cmd_tok_end = 1 + cmd_offset_in_ctx + cmd_kept_len
        seq.cmd_token_offsets = ()
        return seq

    body_start, body_end = _cmd_body_char_bounds(cmd_str)
    kept = min(cmd_kept_len, len(cmd_offsets))
    valid_ks: list[int] = []
    clipped_offsets: list[tuple[int, int]] = []
    for k in range(kept):
        cs, ce = cmd_offsets[k]
        lo = max(cs, body_start)
        hi = min(ce, body_end)
        if hi > lo:
            valid_ks.append(k)
            clipped_offsets.append((lo, hi))

    if not valid_ks:
        return seq

    # `[CLS]` occupies position 0 in `seq.input_ids`, shifting `ctx_ids` by +1.
    first_k, last_k = valid_ks[0], valid_ks[-1]
    seq.cmd_text = cmd_str
    seq.cmd_tok_start = 1 + cmd_offset_in_ctx + first_k
    seq.cmd_tok_end = 1 + cmd_offset_in_ctx + last_k + 1
    seq.cmd_token_offsets = tuple(
        (max(cmd_offsets[k][0], body_start), min(cmd_offsets[k][1], body_end))
        for k in range(first_k, last_k + 1)
    )
    return seq


def _trim_ws_bounds(text: str, cs: int, ce: int) -> tuple[int, int]:
    """Trim leading and trailing whitespace from a `[cs, ce)` character span in `text`."""
    while cs < ce and text[cs].isspace():
        cs += 1
    while ce > cs and text[ce - 1].isspace():
        ce -= 1
    return cs, ce


def align_span_target(seq: ActionPackedSequence, target_text: str) -> tuple[int, int] | None:
    """Map `target_text` to relative `(start_idx, end_idx)` token indices inside `seq`'s active command window."""
    cleaned = target_text.strip()
    if not cleaned or not seq.cmd_token_offsets or seq.cmd_tok_end <= seq.cmd_tok_start:
        return None
    body_lo = seq.cmd_token_offsets[0][0]
    body_hi = seq.cmd_token_offsets[-1][1]
    body_slice = seq.cmd_text[body_lo:body_hi]

    pos = body_slice.find(cleaned)
    if pos < 0:
        pos = body_slice.lower().find(cleaned.lower())
    if pos < 0:
        return None

    t_start = body_lo + pos
    t_end = t_start + len(cleaned)
    overlapping: list[int] = []
    for idx, (cs, ce) in enumerate(seq.cmd_token_offsets):
        ns, ne = _trim_ws_bounds(seq.cmd_text, cs, ce)
        if ns < ne and ns < t_end and ne > t_start:
            overlapping.append(idx)
    if not overlapping:
        return None
    return overlapping[0], overlapping[-1]


def decode_span_answers(
    seqs: Sequence[ActionPackedSequence],
    span_logits_batch: Any,
    *,
    max_span_tokens: int = DEFAULT_MAX_SPAN_TOKENS,
) -> dict[str, SpanAnswer]:
    """Decode `(B, S, 2)` span start/end logits into `SpanAnswer`s sliced from the active command."""
    import numpy as np

    arr = np.asarray(span_logits_batch, dtype=np.float64)
    out: dict[str, SpanAnswer] = {}
    for seq, row in zip(seqs, arr):
        span_slices = [sl for sl in seq.slices if sl.q_type == 'span']
        if not span_slices:
            continue
        start_tok = seq.cmd_tok_start
        end_tok = min(seq.cmd_tok_end, row.shape[0])
        n_toks = end_tok - start_tok
        if n_toks <= 0 or len(seq.cmd_token_offsets) < n_toks:
            for sl in span_slices:
                out[sl.name] = SpanAnswer(text='', confidence=0.0)
            continue

        s_logits = row[start_tok:end_tok, 0]
        e_logits = row[start_tok:end_tok, 1]
        s_probs = softmax(s_logits)
        e_probs = softmax(e_logits)

        best_score = -float('inf')
        best_i = 0
        best_j = 0
        cap = max(1, int(max_span_tokens))
        for i in range(n_toks):
            j_lim = min(n_toks, i + cap)
            for j in range(i, j_lim):
                score = float(s_logits[i] + e_logits[j])
                if score > best_score:
                    best_score = score
                    best_i = i
                    best_j = j

        char_start = seq.cmd_token_offsets[best_i][0]
        char_end = seq.cmd_token_offsets[best_j][1]
        extracted = seq.cmd_text[char_start:char_end].strip()
        conf = math.sqrt(max(0.0, float(s_probs[best_i]) * float(e_probs[best_j])))
        for sl in span_slices:
            out[sl.name] = SpanAnswer(
                text=extracted,
                confidence=conf,
                start_char=char_start,
                end_char=char_end,
            )
    return out


def pack_set_state_query(
    context: str,
    questions: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    encode: Callable[[str], Sequence[int]],
    special_ids: Mapping[str, int],
    *,
    max_tokens: int = AGENTIC_MAX_TOKENS,
    compact_choice_labels: bool = False,
    context_mode: str = DEFAULT_CONTEXT_MODE,
) -> list[ActionPackedSequence]:
    """Pack agentic context + listwise `set_state` questions into 1+ sequences with command-pinned truncation."""
    norm_qs = compress_questions(questions, context_mode=context_mode)
    if not norm_qs:
        return []

    cls_id = int(special_ids['cls_id'])
    sep_id = int(special_ids['sep_id'])
    q_id = int(special_ids['q_id'])
    opt_id = int(special_ids['opt_id'])
    noul_id = int(special_ids['noul_id'])

    # Pre-encode every choice/noul/span question so option markers are never truncated mid-question.
    enc_qs = []
    empty_choice_names: list[str] = []
    for q in norm_qs:
        eq = _encode_question(
            q,
            encode,
            q_id,
            opt_id,
            noul_id,
            compact_choice_labels=compact_choice_labels,
        )
        if eq is None:
            empty_choice_names.append(q['name'])
        else:
            enc_qs.append(eq)

    hist_str, cmd_str, trace_str, tail_str = split_context_sections(context)
    hist_ids = list(encode(hist_str)) if hist_str else []
    cmd_ids, cmd_offsets = _encode_cmd_with_offsets(encode, cmd_str)
    trace_ids = list(encode(trace_str)) if trace_str else []
    tail_ids = list(encode(tail_str)) if tail_str else []
    full_ctx_ids = hist_ids + cmd_ids + trace_ids + tail_ids

    if not enc_qs:
        ctx_ids, cmd_off, cmd_kept = _fit_ctx_with_cmd_window(
            hist_ids, cmd_ids, trace_ids, tail_ids, max(0, max_tokens - 3)
        )
        seq = _build_sequence(ctx_ids, (), empty_choice_names, cls_id=cls_id, sep_id=sep_id)
        return [_attach_cmd_span_window(seq, cmd_str, cmd_offsets, cmd_off, cmd_kept)]

    total_q_len = sum(len(eq.tokens) for eq in enc_qs)

    # Fast path: entire context + all questions fit within max_tokens.
    if len(full_ctx_ids) + total_q_len + 3 <= max_tokens:
        seq = _build_sequence(full_ctx_ids, enc_qs, empty_choice_names, cls_id=cls_id, sep_id=sep_id)
        return [_attach_cmd_span_window(seq, cmd_str, cmd_offsets, len(hist_ids), len(cmd_ids))]

    # Single-sequence fit by trimming oldest history then trace while preserving active command & target tail.
    q_single_limit = max_tokens - min(_CHUNK_CTX_RESERVE, max(32, max_tokens // 4))
    if total_q_len <= q_single_limit:
        ctx_budget = max_tokens - total_q_len - 3
        fitted, cmd_off, cmd_kept = _fit_ctx_with_cmd_window(hist_ids, cmd_ids, trace_ids, tail_ids, ctx_budget)
        seq = _build_sequence(fitted, enc_qs, empty_choice_names, cls_id=cls_id, sep_id=sep_id)
        return [_attach_cmd_span_window(seq, cmd_str, cmd_offsets, cmd_off, cmd_kept)]

    # Multi-chunk split sharing the pinned context when total questions exceed a single sequence.
    max_single_q = max(len(eq.tokens) for eq in enc_qs)
    max_ctx_allowed = max(1, max_tokens - max_single_q - 3)
    target_ctx_cap = min(max_ctx_allowed, max(_CHUNK_CTX_RESERVE - 3, max_tokens // 3))
    shared_ctx, shared_off, shared_kept = _fit_ctx_with_cmd_window(
        hist_ids, cmd_ids, trace_ids, tail_ids, target_ctx_cap
    )
    q_chunk_budget = max(1, max_tokens - len(shared_ctx) - 3)

    chunks = []
    cur = []
    cur_len = 0
    for eq in enc_qs:
        q_len = len(eq.tokens)
        if cur and cur_len + q_len > q_chunk_budget:
            chunks.append(cur)
            cur = [eq]
            cur_len = q_len
        else:
            cur.append(eq)
            cur_len += q_len
    if cur:
        chunks.append(cur)

    out: list[ActionPackedSequence] = []
    for idx, ch in enumerate(chunks):
        ch_q_len = sum(len(eq.tokens) for eq in ch)
        ch_ctx, ch_off, ch_kept = shared_ctx, shared_off, shared_kept
        if len(ch_ctx) + ch_q_len + 3 > max_tokens:
            rem = max(0, max_tokens - ch_q_len - 3)
            ch_ctx, ch_off, ch_kept = _fit_ctx_with_cmd_window(hist_ids, cmd_ids, trace_ids, tail_ids, rem)
        seq = _build_sequence(
            ch_ctx,
            ch,
            empty_choice_names if idx == 0 else [],
            cls_id=cls_id,
            sep_id=sep_id,
        )
        out.append(_attach_cmd_span_window(seq, cmd_str, cmd_offsets, ch_off, ch_kept))
    return out


@dataclass(frozen=True)
class _ParamSelectorSpec:
    """Metadata and on-disk bundle layout for an exported `ParamSelector` specialist model."""

    META_FILE = 'meta.json'
    ONNX_FILE = 'set_state.onnx'
    TOKENIZER_FILE = 'set_state-tokenizer.json'
    REQUIRED_FILES = (META_FILE, ONNX_FILE, TOKENIZER_FILE)
    VALID_ARCHS = ('param_selector', 'agentic_set_state')

    base: str
    onnx_file: str
    tokenizer_file: str
    max_tokens: int
    compact_choice_labels: bool
    context_mode: str
    cls_id: int
    sep_id: int
    pad_id: int
    q_id: int
    opt_id: int
    noul_id: int
    has_span_head: bool = False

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
    def load(cls, model_dir: Path) -> _ParamSelectorSpec:
        """Load and validate `meta.json` for `ParamSelector` (accepting new and legacy `arch` values)."""
        meta_path = model_dir / cls.META_FILE
        with meta_path.open(encoding='utf-8') as f:
            meta = json.load(f)
        if meta.get('arch') not in cls.VALID_ARCHS:
            raise ValueError(
                f'Expected arch in {cls.VALID_ARCHS} in {meta_path}, got {meta.get("arch")!r}'
            )
        # Resolve preferred Scheme 1 filenames if present, falling back to legacy `set_state.*` layout.
        default_onnx = 'param.onnx' if (model_dir / 'param.onnx').is_file() else cls.ONNX_FILE
        default_tok = (
            'param-tokenizer.json'
            if (model_dir / 'param-tokenizer.json').is_file()
            else cls.TOKENIZER_FILE
        )
        return cls(
            base=str(meta.get('base', 'param-selector')),
            onnx_file=str(meta.get('onnx_file', default_onnx)),
            tokenizer_file=str(meta.get('tokenizer_file', default_tok)),
            max_tokens=int(meta.get('max_tokens', AGENTIC_MAX_TOKENS)),
            compact_choice_labels=bool(meta.get('compact_choice_labels', False)),
            context_mode=normalize_context_mode(meta.get('context_mode', DEFAULT_CONTEXT_MODE)),
            cls_id=int(meta['cls_id']),
            sep_id=int(meta['sep_id']),
            pad_id=int(meta['pad_id']),
            q_id=int(meta['q_id']),
            opt_id=int(meta['opt_id']),
            noul_id=int(meta['noul_id']),
            has_span_head=bool(meta.get('has_span_head', False)),
        )


_SetStateSpec = _ParamSelectorSpec


def _warmup_feed(spec: _ParamSelectorSpec) -> dict:
    """Build a minimal 5-input warmup feed for OpenVINO CPU compilation."""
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


class ParamSelectorModel:
    """OpenVINO CPU runtime adapter scoring listwise `set_state` choice + noul + span questions."""

    name = 'param-selector'
    MODEL_DIR_ENV = 'AGENTIC_PARAM_MODEL_DIR'
    LEGACY_MODEL_DIR_ENV = 'AGENTIC_SET_STATE_MODEL_DIR'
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
        self._spec = _ParamSelectorSpec.load(folder)
        self.model = self._spec.base
        self.model_dir = str(folder)
        from nano_voice_agent.runtime.registry import load_model_identity

        self.model_identity = load_model_identity(folder, model_type='set_state', fallback_base=self._spec.base)
        self.model_id = self.model_identity['model_id']
        self._batch_size = max(1, int(batch_size))
        self._tokenizer = _tokenizer or FastTokenizer(folder / self._spec.tokenizer_file)
        self._runner = _runner or OpenVINORunner(
            folder / self._spec.onnx_file,
            num_outputs=2 if self._spec.has_span_head else 1,
            threads=threads,
            warmup_feed=_warmup_feed(self._spec),
            npu_buckets=NpuBucketSpec(
                # 512x96 fits companion-paired TV queries (~72 markers) without spilling into 1024x256.
                buckets=((256, 32), (512, 96), (1024, 256)),
                pad_id=self._spec.pad_id,
                marker_keys=('marker_pos', 'q_pos'),
                marker_outputs=(0,),
                seq_outputs=(1,) if self._spec.has_span_head else (),
            ),
        )

    @property
    def context_mode(self) -> str:
        """Context representation mode (`'standard'` or `'compressed'`) recorded in `meta.json`."""
        return self._spec.context_mode

    @property
    def has_span_head(self) -> bool:
        """Whether this model bundle exports a token-level extractive span head."""
        return self._spec.has_span_head

    @classmethod
    def resolve_model_dir(
        cls,
        configured: str | None,
        root: Path,
        env_name: str = MODEL_DIR_ENV,
        *,
        fallback_configured: str | None = None,
    ) -> Path:
        """Resolve an explicit, registry-active, or default export directory for `ParamSelector`."""
        return resolve_agentic_model_dir(
            'param',
            configured,
            root,
            env_name,
            required_files=None,
            fallback_configured=fallback_configured,
        )

    def predict_scored(
        self,
        context: str,
        questions: JsonChoices,
    ) -> tuple[ParamSelectorPrediction, list[tuple[ActionPackedSequence, Any]]]:
        """Run batched OpenVINO inference, returning `(ParamSelectorPrediction, span_logits_per_seq)`."""
        seqs = pack_set_state_query(
            context,
            questions,
            self._tokenizer,
            self._spec.special_ids,
            max_tokens=self._spec.max_tokens,
            compact_choice_labels=self._spec.compact_choice_labels,
            context_mode=self._spec.context_mode,
        )
        if not seqs:
            return ParamSelectorPrediction(response=SystemOneResponse()), []

        merged = SystemOneResponse()
        for seq in seqs:
            for name in seq.empty_choice_names:
                merged[name] = ChoiceAnswer([])

        span_rows: list[tuple[ActionPackedSequence, Any]] = []
        non_empty = [seq for seq in seqs if seq.marker_pos or any(sl.q_type == 'span' for sl in seq.slices)]
        for start in range(0, len(non_empty), self._batch_size):
            chunk = non_empty[start : start + self._batch_size]
            feed = collate_action_packed_numpy(chunk, self._spec.pad_id)
            outputs = self._runner.infer(feed)
            logits = outputs[0]
            decoded = decode_action_to_response(chunk, logits)
            for name, ans in decoded:
                merged[name] = ans
            if self._spec.has_span_head and len(outputs) >= 2:
                span_batch = outputs[1]
                span_answers = decode_span_answers(chunk, span_batch)
                for name, ans in span_answers.items():
                    merged[name] = ans
                for i, seq in enumerate(chunk):
                    span_rows.append((seq, span_batch[i]))

        return ParamSelectorPrediction(response=merged), span_rows

    def predict(
        self,
        context: str,
        questions: JsonChoices,
    ) -> ParamSelectorPrediction:
        """Pack context + `set_state` questions, run batched OpenVINO inference, and return `ParamSelectorPrediction`."""
        pred, _ = self.predict_scored(context, questions)
        return pred


# Backwards-compatible alias for pre-Scheme-1 callers.
SetStateModel = ParamSelectorModel
