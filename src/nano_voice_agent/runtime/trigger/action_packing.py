"""Torch-free OpenVINO CPU runtime adapter for Stage 3 (`ActionSelectorModel`)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from nano_voice_agent.entities.entity import JsonChoices
from nano_voice_agent.runtime.openvino_runner import (
    DEFAULT_THREADS as DEFAULT_NLU_THREADS,
    FastTokenizer,
    NpuBucketSpec,
    OpenVINORunner,
    sigmoid,
    softmax,
)
from nano_voice_agent.runtime.trigger.types import (
    ActionPrediction,
    DEFAULT_STATUS_QUERY_THRESHOLD,
    STATUS_QUERY_QUESTION_NAME,
    STATUS_QUERY_QUESTION_TEXT,
    format_action_context,
    resolve_stage_model_dir,
)
from nano_voice_agent.runtime.types import Choice, ChoiceAnswer, NoulAnswer, SystemOneResponse

ACTION_MAX_TOKENS = 1536
CHOICE_CHANNEL = 0
NOUL_CHANNEL = 1

_ENTITY_STATE_HEADER = '\n\nTarget entity state:\n'
_MIN_CTX_FLOOR = 64
_CHUNK_CTX_RESERVE = 160


@dataclass
class ActionQuestionSlice:
    """Slice of marker indices in an `ActionPackedSequence` belonging to one question."""

    name: str
    q_type: str
    option_names: list[str]
    start: int
    end: int
    channel: int


@dataclass
class ActionPackedSequence:
    """Single packed encoder input sequence covering context and one or more questions."""

    input_ids: list[int]
    ctx_len: int
    marker_pos: list[int]
    q_pos: list[int]
    slices: list[ActionQuestionSlice]
    empty_choice_names: list[str] = field(default_factory=list)
    # Active-command span window `[cmd_tok_start, cmd_tok_end)` inside `input_ids` with char offsets into `cmd_text`.
    cmd_text: str = ''
    cmd_tok_start: int = 0
    cmd_tok_end: int = 0
    cmd_token_offsets: tuple[tuple[int, int], ...] = ()


@dataclass
class _EncodedQuestion:
    """Pre-encoded question token span with marker and question positions relative to offset 0."""

    name: str
    q_type: str
    option_names: list[str]
    channel: int
    tokens: list[int]
    rel_marker_pos: list[int]
    rel_q_pos: list[int]


def normalize_action_questions(
    questions: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Normalize canonical list-form or `JsonChoices` dict-form questions into canonical question dicts."""
    items: list[tuple[str, Mapping[str, Any]]] = []
    if isinstance(questions, Mapping):
        for name, spec in questions.items():
            items.append((str(name), spec))
    else:
        for spec in questions:
            items.append((str(spec['name']), spec))

    out: list[dict[str, Any]] = []
    for name, spec in items:
        q_type = str(spec.get('type', 'noul'))
        instructions = str(spec.get('instructions') if 'instructions' in spec else spec.get('question', ''))
        if q_type == 'choice':
            raw_criteria = spec.get('criteria') if 'criteria' in spec else spec.get('choices')
            criteria = {str(k): str(v) for k, v in (raw_criteria or {}).items()}
            out.append({
                'type': 'choice',
                'name': name,
                'instructions': instructions,
                'criteria': criteria,
            })
        elif q_type == 'span':
            out.append({
                'type': 'span',
                'name': name,
                'instructions': instructions,
            })
        else:
            out.append({
                'type': 'noul',
                'name': name,
                'instructions': instructions,
            })
    return out


def ensure_status_query_question(
    questions: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    *,
    question_name: str = STATUS_QUERY_QUESTION_NAME,
    question_text: str = STATUS_QUERY_QUESTION_TEXT,
) -> list[dict[str, Any]]:
    """Return a copy of `questions` with the `is_status_query` noul appended if missing."""
    normalized = normalize_action_questions(questions)
    if not any(q['name'] == question_name for q in normalized):
        normalized.append({
            'type': 'noul',
            'name': question_name,
            'instructions': question_text,
        })
    return normalized


def format_choice_items(
    criteria: Mapping[str, str],
    instructions: str = '',
    *,
    compact: bool = False,
) -> list[tuple[str, str]]:
    """Format `(option_id, label_text)` with duplicate disambiguation and optional shared-suffix compaction."""
    counts = Counter(criteria.values())
    items = [
        (oid, f'{text} ({oid})' if counts[text] > 1 else text)
        for oid, text in criteria.items()
    ]
    if not compact or len(items) < 6:
        return items

    # Compact repeated trailing words (e.g., "0 minutes past the hour" -> "0") when redundant with instructions.
    split_labels = [label.split() for _, label in items]
    min_len = min(len(parts) for parts in split_labels)
    if min_len < 2:
        return items

    instr_low = instructions.lower()
    for k in range(min_len - 1, 0, -1):
        tail = split_labels[0][-k:]
        if not all(parts[-k:] == tail for parts in split_labels[1:]):
            continue
        suffix = ' '.join(tail)
        if suffix.lower() not in instr_low:
            continue
        trimmed = [' '.join(parts[:-k]).strip() for parts in split_labels]
        if all(trimmed) and len(set(trimmed)) == len(trimmed):
            return [(oid, label) for (oid, _), label in zip(items, trimmed)]
    return items


def _encode_question(
    q: Mapping[str, Any],
    encode: Callable[[str], Sequence[int]],
    q_id: int,
    opt_id: int,
    noul_id: int,
    *,
    compact_choice_labels: bool = False,
) -> _EncodedQuestion | None:
    """Pre-encode a single choice or noul question into tokens and relative marker offsets."""
    if q['type'] == 'choice':
        criteria = q.get('criteria') or {}
        if not criteria:
            return None
        tokens: list[int] = [q_id]
        tokens.extend(encode(q['instructions']))
        rel_marker_pos: list[int] = []
        rel_q_pos: list[int] = []
        items = format_choice_items(criteria, q['instructions'], compact=compact_choice_labels)
        for _, label in items:
            rel_marker_pos.append(len(tokens))
            rel_q_pos.append(0)
            tokens.append(opt_id)
            tokens.extend(encode(label))
        return _EncodedQuestion(
            name=q['name'],
            q_type='choice',
            option_names=[oid for oid, _ in items],
            channel=CHOICE_CHANNEL,
            tokens=tokens,
            rel_marker_pos=rel_marker_pos,
            rel_q_pos=rel_q_pos,
        )

    if q['type'] == 'span':
        tokens = [q_id]
        tokens.extend(encode(q['instructions']))
        return _EncodedQuestion(
            name=q['name'],
            q_type='span',
            option_names=[],
            channel=CHOICE_CHANNEL,
            tokens=tokens,
            rel_marker_pos=[],
            rel_q_pos=[],
        )

    tokens = [noul_id]
    tokens.extend(encode(q['instructions']))
    return _EncodedQuestion(
        name=q['name'],
        q_type='noul',
        option_names=[],
        channel=NOUL_CHANNEL,
        tokens=tokens,
        rel_marker_pos=[0],
        rel_q_pos=[0],
    )


def _fit_context_ids(
    state_ids: list[int],
    header_ids: list[int],
    desc_ids: list[int],
    budget: int,
    *,
    floor: int,
) -> list[int] | None:
    """Fit context tokens into `budget` by left-truncating `state` first, then trimming `entity_description`."""
    if budget <= 0:
        return None
    if len(state_ids) + len(header_ids) + len(desc_ids) <= budget:
        return state_ids + header_ids + desc_ids

    state_floor = min(floor, len(state_ids))
    desc_floor = min(floor, len(desc_ids))

    # Step (a): Left-truncate state (keeping newest tail tokens) while keeping entity description intact.
    state_budget = budget - len(header_ids) - len(desc_ids)
    if state_budget >= state_floor:
        trimmed_state = state_ids[-state_budget:] if state_budget > 0 else []
        return trimmed_state + header_ids + desc_ids

    # Step (b): Hold state at its floor and trim entity_description down to its floor.
    trimmed_state = state_ids[-state_floor:] if state_floor > 0 else []
    desc_budget = budget - len(trimmed_state) - len(header_ids)
    if desc_budget >= desc_floor:
        trimmed_desc = desc_ids[:desc_budget] if desc_budget > 0 else []
        return trimmed_state + header_ids + trimmed_desc

    return None


def _build_sequence(
    ctx_ids: list[int],
    chunk_qs: Sequence[_EncodedQuestion],
    empty_choice_names: list[str],
    *,
    cls_id: int,
    sep_id: int,
) -> ActionPackedSequence:
    """Assemble one `ActionPackedSequence` from context tokens and pre-encoded question chunks."""
    ids = [cls_id] + list(ctx_ids) + [sep_id]
    ctx_len = len(ids)
    marker_pos: list[int] = []
    q_pos: list[int] = []
    slices: list[ActionQuestionSlice] = []

    for eq in chunk_qs:
        offset = len(ids)
        start = len(marker_pos)
        ids.extend(eq.tokens)
        marker_pos.extend(offset + p for p in eq.rel_marker_pos)
        q_pos.extend(offset + p for p in eq.rel_q_pos)
        slices.append(
            ActionQuestionSlice(
                name=eq.name,
                q_type=eq.q_type,
                option_names=list(eq.option_names),
                start=start,
                end=len(marker_pos),
                channel=eq.channel,
            )
        )

    ids.append(sep_id)
    return ActionPackedSequence(
        input_ids=ids,
        ctx_len=ctx_len,
        marker_pos=marker_pos,
        q_pos=q_pos,
        slices=slices,
        empty_choice_names=list(empty_choice_names),
    )


def pack_action_query(
    state: str,
    entity_description: str,
    questions: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    encode: Callable[[str], Sequence[int]],
    special_ids: Mapping[str, int],
    *,
    max_tokens: int = ACTION_MAX_TOKENS,
    compact_choice_labels: bool = False,
) -> list[ActionPackedSequence]:
    """Pack a single-entity action query into 1+ sequences without ever truncating option markers."""
    norm_qs = normalize_action_questions(questions)
    if not norm_qs:
        return []

    cls_id = int(special_ids['cls_id'])
    sep_id = int(special_ids['sep_id'])
    q_id = int(special_ids['q_id'])
    opt_id = int(special_ids['opt_id'])
    noul_id = int(special_ids['noul_id'])

    # Pre-encode every question up front so option markers are always reserved in full.
    enc_qs: list[_EncodedQuestion] = []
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

    full_ctx_ids = list(encode(format_action_context(state, entity_description)))
    if not enc_qs:
        ctx_ids = full_ctx_ids[: max(0, max_tokens - 3)]
        return [_build_sequence(ctx_ids, (), empty_choice_names, cls_id=cls_id, sep_id=sep_id)]

    total_q_len = sum(len(eq.tokens) for eq in enc_qs)

    # Fast path: entire context + all questions fit within max_tokens.
    if len(full_ctx_ids) + total_q_len + 3 <= max_tokens:
        return [_build_sequence(full_ctx_ids, enc_qs, empty_choice_names, cls_id=cls_id, sep_id=sep_id)]

    # Split context pieces to support safe left-truncation of state before trimming entity_description.
    state_ids = list(encode(state.strip()))
    header_ids = list(encode(_ENTITY_STATE_HEADER))
    desc_ids = list(encode(entity_description.strip()))
    floor = min(_MIN_CTX_FLOOR, max(4, (max_tokens - 12) // 4))
    q_single_limit = (
        max_tokens - _CHUNK_CTX_RESERVE
        if max_tokens >= 256
        else max_tokens - (2 * floor + len(header_ids) + 4)
    )

    # Try fitting all questions into one sequence by trimming state first, then entity_description.
    if total_q_len <= q_single_limit:
        ctx_budget = max_tokens - total_q_len - 3
        fitted = _fit_context_ids(state_ids, header_ids, desc_ids, ctx_budget, floor=floor)
        if fitted is not None:
            return [_build_sequence(fitted, enc_qs, empty_choice_names, cls_id=cls_id, sep_id=sep_id)]

    # Step (c): Questions exceed single-sequence budget; split cleanly across chunks sharing context.
    max_single_q = max(len(eq.tokens) for eq in enc_qs)
    max_ctx_allowed = max(1, max_tokens - max_single_q - 3)
    target_ctx_cap = min(max_ctx_allowed, max(_CHUNK_CTX_RESERVE - 3, max_tokens // 3))
    if len(full_ctx_ids) <= target_ctx_cap:
        shared_ctx = full_ctx_ids
    else:
        shared_ctx = _fit_context_ids(state_ids, header_ids, desc_ids, target_ctx_cap, floor=floor)
        if shared_ctx is None:
            keep_desc = min(len(desc_ids), max(0, max_ctx_allowed - len(header_ids)))
            keep_state = max(0, max_ctx_allowed - len(header_ids) - keep_desc)
            tail_state = state_ids[-keep_state:] if keep_state > 0 else []
            shared_ctx = (tail_state + header_ids + desc_ids[:keep_desc])[:max_ctx_allowed]

    q_chunk_budget = max_tokens - len(shared_ctx) - 3
    chunks: list[list[_EncodedQuestion]] = []
    cur: list[_EncodedQuestion] = []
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
        ch_ctx = shared_ctx
        if len(ch_ctx) + ch_q_len + 3 > max_tokens:
            rem = max(0, max_tokens - ch_q_len - 3)
            ch_ctx = shared_ctx[-rem:] if rem > 0 else []
        out.append(
            _build_sequence(
                ch_ctx,
                ch,
                empty_choice_names if idx == 0 else [],
                cls_id=cls_id,
                sep_id=sep_id,
            )
        )
    return out


def collate_action_packed_numpy(seqs: Sequence[ActionPackedSequence], pad_id: int) -> dict:
    """Collate `ActionPackedSequence` objects into padded `int64` NumPy arrays."""
    import numpy as np

    bsz = len(seqs)
    max_len = max(len(s.input_ids) for s in seqs)
    max_m = max(1, max(len(s.marker_pos) for s in seqs))

    input_ids = np.full((bsz, max_len), pad_id, dtype=np.int64)
    attention_mask = np.zeros((bsz, max_len), dtype=np.int64)
    ctx_mask = np.zeros((bsz, max_len), dtype=np.int64)
    marker_pos = np.zeros((bsz, max_m), dtype=np.int64)
    q_pos = np.zeros((bsz, max_m), dtype=np.int64)

    for i, s in enumerate(seqs):
        slen = len(s.input_ids)
        input_ids[i, :slen] = s.input_ids
        attention_mask[i, :slen] = 1
        ctx_mask[i, : s.ctx_len] = 1
        mlen = len(s.marker_pos)
        if mlen:
            marker_pos[i, :mlen] = s.marker_pos
            q_pos[i, :mlen] = s.q_pos

    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'ctx_mask': ctx_mask,
        'marker_pos': marker_pos,
        'q_pos': q_pos,
    }


def decode_action_to_response(seqs: Sequence[ActionPackedSequence], logits_batch: Any) -> SystemOneResponse:
    """Decode `(B, M, 2)` logits into a `SystemOneResponse`."""
    import numpy as np

    arr = np.asarray(logits_batch, dtype=np.float64)
    response = SystemOneResponse()
    for seq, row in zip(seqs, arr):
        for empty_name in seq.empty_choice_names:
            response[empty_name] = ChoiceAnswer([])
        for sl in seq.slices:
            if sl.q_type == 'choice':
                probs = softmax(row[sl.start : sl.end, sl.channel])
                response[sl.name] = ChoiceAnswer([
                    Choice(name=oid, confidence=float(prob))
                    for oid, prob in zip(sl.option_names, probs)
                ])
            elif sl.q_type == 'noul':
                response[sl.name] = NoulAnswer(noul=sigmoid(float(row[sl.start, sl.channel])))
    return response


@dataclass(frozen=True)
class _ActionSpec:
    """Metadata and bundle layout for an exported Stage 3 `action_selector` model."""

    META_FILE = 'meta.json'
    ONNX_FILE = 'action.onnx'
    TOKENIZER_FILE = 'action-tokenizer.json'
    REQUIRED_FILES = (META_FILE, ONNX_FILE, TOKENIZER_FILE)

    base: str
    onnx_file: str
    tokenizer_file: str
    max_tokens: int
    status_query_threshold: float
    compact_choice_labels: bool
    status_query_question_name: str
    status_query_question_text: str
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
    def load(cls, model_dir: Path) -> _ActionSpec:
        meta_path = model_dir / cls.META_FILE
        with meta_path.open(encoding='utf-8') as f:
            meta = json.load(f)
        if meta.get('arch') != 'action_selector':
            raise ValueError(f'Expected arch="action_selector" in {meta_path}, got {meta.get("arch")!r}')
        return cls(
            base=str(meta.get('base', 'action-selector')),
            onnx_file=str(meta.get('onnx_file', cls.ONNX_FILE)),
            tokenizer_file=str(meta.get('tokenizer_file', cls.TOKENIZER_FILE)),
            max_tokens=int(meta.get('max_tokens', ACTION_MAX_TOKENS)),
            status_query_threshold=float(meta.get('status_query_threshold', DEFAULT_STATUS_QUERY_THRESHOLD)),
            compact_choice_labels=bool(meta.get('compact_choice_labels', False)),
            status_query_question_name=str(meta.get('status_query_question_name', STATUS_QUERY_QUESTION_NAME)),
            status_query_question_text=str(meta.get('status_query_question_text', STATUS_QUERY_QUESTION_TEXT)),
            cls_id=int(meta['cls_id']),
            sep_id=int(meta['sep_id']),
            pad_id=int(meta['pad_id']),
            q_id=int(meta['q_id']),
            opt_id=int(meta['opt_id']),
            noul_id=int(meta['noul_id']),
        )


def _warmup_feed(spec: _ActionSpec) -> dict:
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


class ActionSelectorModel:
    """ONNX Runtime CUDA / OpenVINO CPU adapter for Stage 3 state-aware action selector."""

    name = 'action-selector'
    MODEL_DIR_ENV = 'ACTION_MODEL_DIR'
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
    ):
        folder = Path(model_dir)
        self._spec = _ActionSpec.load(folder)
        self.model = self._spec.base
        self.model_dir = str(folder)
        from nano_voice_agent.runtime.registry import load_model_identity

        self.model_identity = load_model_identity(folder, model_type='action', fallback_base=self._spec.base)
        self.model_id = self.model_identity['model_id']
        self._batch_size = max(1, int(batch_size))
        self._tokenizer = _tokenizer or FastTokenizer(folder / self._spec.tokenizer_file)
        self._runner = _runner or OpenVINORunner(
            folder / self._spec.onnx_file,
            num_outputs=1,
            threads=threads,
            warmup_feed=_warmup_feed(self._spec),
            npu_buckets=NpuBucketSpec(
                buckets=((256, 32), (512, 64), (1024, 256)),
                pad_id=self._spec.pad_id,
                marker_keys=('marker_pos', 'q_pos'),
                marker_outputs=(0,),
            ),
        )

    @classmethod
    def resolve_model_dir(cls, configured: str | None, root: Path, env_name: str = MODEL_DIR_ENV) -> Path:
        return resolve_stage_model_dir('action', configured, root, env_name, required_files=_ActionSpec.REQUIRED_FILES)

    def _finalize_prediction(self, merged: SystemOneResponse, entity_domain: str) -> ActionPrediction:
        """Compute status-query precedence (including vacuum `command='none'`) for one decoded entity."""
        sq_ans = merged.noul_answers.get(self._spec.status_query_question_name)
        sq_conf = float(sq_ans.noul) if sq_ans is not None else 0.0
        is_status_query = sq_conf >= self._spec.status_query_threshold

        if entity_domain == 'vacuum' and 'command' in merged.choice_answers:
            cmd_choices = merged.choice_answers['command'].choices
            if cmd_choices:
                best_cmd = max(cmd_choices, key=lambda c: c.confidence)
                if best_cmd.name == 'none' and best_cmd.confidence >= 0.5:
                    is_status_query = True
                    sq_conf = max(sq_conf, float(best_cmd.confidence))

        return ActionPrediction(
            response=merged,
            is_status_query=is_status_query,
            status_query_confidence=sq_conf,
        )

    def predict_batch(
        self,
        items: Sequence[tuple[str, str, Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]], str | None]],
    ) -> list[ActionPrediction]:
        """Pack multiple entity action queries and run batched inference across all sequences."""
        if not items:
            return []

        # Pack each entity's questions up front while tracking which sequences belong to which item.
        merged_by_item: list[SystemOneResponse] = []
        domains: list[str] = []
        has_seqs: list[bool] = []
        flat_work: list[tuple[int, ActionPackedSequence]] = []

        for idx, item in enumerate(items):
            state, entity_description, questions, raw_domain = item
            domain = raw_domain or ''
            domains.append(domain)
            qs = ensure_status_query_question(
                questions,
                question_name=self._spec.status_query_question_name,
                question_text=self._spec.status_query_question_text,
            )
            seqs = pack_action_query(
                state,
                entity_description,
                qs,
                self._tokenizer,
                self._spec.special_ids,
                max_tokens=self._spec.max_tokens,
                compact_choice_labels=self._spec.compact_choice_labels,
            )
            merged = SystemOneResponse()
            merged_by_item.append(merged)
            has_seqs.append(bool(seqs))
            for seq in seqs:
                for name in seq.empty_choice_names:
                    merged[name] = ChoiceAnswer([])
                if seq.marker_pos:
                    flat_work.append((idx, seq))

        # Run a single batched forward pass per chunk of sequences and route each decoded row to its item.
        for start in range(0, len(flat_work), self._batch_size):
            chunk_pairs = flat_work[start : start + self._batch_size]
            chunk_seqs = [seq for _, seq in chunk_pairs]
            feed = collate_action_packed_numpy(chunk_seqs, self._spec.pad_id)
            (logits,) = self._runner.infer(feed)
            for row_i, (item_idx, seq) in enumerate(chunk_pairs):
                decoded = decode_action_to_response([seq], logits[row_i : row_i + 1])
                target_merged = merged_by_item[item_idx]
                for name, ans in decoded:
                    target_merged[name] = ans

        return [
            self._finalize_prediction(merged, domain) if present else ActionPrediction(response=SystemOneResponse())
            for merged, domain, present in zip(merged_by_item, domains, has_seqs)
        ]

    def predict(
        self,
        state: str,
        entity_description: str,
        questions: JsonChoices,
        *,
        entity_domain: str = '',
    ) -> ActionPrediction:
        """Pack context + live entity description + questions, infer, and decode `ActionPrediction`."""
        return self.predict_batch([(state, entity_description, questions, entity_domain)])[0]
