"""Torch-free OpenVINO CPU runtime adapter for the single cross-encoder `StepPlannerModel`."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import threading
from typing import Any

from nano_voice_agent.runtime.agentic.types import (
    AGENTIC_MAX_TOKENS,
    AGENTIC_OPS,
    DEFAULT_CONTEXT_MODE,
    EntityCandidate,
    StepPrediction,
    fit_pinned_context_sections,
    normalize_context_mode,
    resolve_agentic_model_dir,
    split_context_sections,
)
from nano_voice_agent.runtime.openvino_runner import (
    DEFAULT_THREADS as DEFAULT_NLU_THREADS,
    FastTokenizer,
    NpuBucketSpec,
    OpenVINORunner,
    softmax,
)

_MASK_VALUE = -1e9
_ENTITY_OPS: tuple[str, str, str] = ('get_state', 'set_state', 'speak_state')
_GLOBAL_OPS: tuple[str, str] = ('stop', 'answer')


@dataclass(frozen=True)
class _StepPlannerSpec:
    """Metadata and on-disk bundle layout for an exported `StepPlanner` cross-encoder."""

    META_FILE = 'meta.json'
    ONNX_FILE = 'stepper.onnx'
    TOKENIZER_FILE = 'stepper-tokenizer.json'
    REQUIRED_FILES = (META_FILE, ONNX_FILE, TOKENIZER_FILE)
    VALID_ARCHS = ('step_planner', 'agentic_stepper')

    base: str
    onnx_file: str
    tokenizer_file: str
    max_tokens: int
    context_mode: str
    cls_id: int
    sep_id: int
    pad_id: int
    stop_id: int
    answer_id: int
    ent_id: int

    @classmethod
    def load(cls, model_dir: Path) -> _StepPlannerSpec:
        """Load and validate `meta.json` for `StepPlanner` (accepting new and legacy `arch` values)."""
        meta_path = model_dir / cls.META_FILE
        with meta_path.open(encoding='utf-8') as f:
            meta = json.load(f)
        if meta.get('arch') not in cls.VALID_ARCHS:
            raise ValueError(
                f'Expected arch in {cls.VALID_ARCHS} in {meta_path}, got {meta.get("arch")!r}'
            )
        # Resolve preferred Scheme 1 filenames if present, falling back to legacy `stepper.*` layout.
        default_onnx = 'planner.onnx' if (model_dir / 'planner.onnx').is_file() else cls.ONNX_FILE
        default_tok = (
            'planner-tokenizer.json'
            if (model_dir / 'planner-tokenizer.json').is_file()
            else cls.TOKENIZER_FILE
        )
        return cls(
            base=str(meta.get('base', 'step-planner')),
            onnx_file=str(meta.get('onnx_file', default_onnx)),
            tokenizer_file=str(meta.get('tokenizer_file', default_tok)),
            max_tokens=int(meta.get('max_tokens', AGENTIC_MAX_TOKENS)),
            context_mode=normalize_context_mode(meta.get('context_mode', DEFAULT_CONTEXT_MODE)),
            cls_id=int(meta['cls_id']),
            sep_id=int(meta['sep_id']),
            pad_id=int(meta['pad_id']),
            stop_id=int(meta['stop_id']),
            answer_id=int(meta['answer_id']),
            ent_id=int(meta['ent_id']),
        )


_StepperSpec = _StepPlannerSpec


@dataclass(frozen=True)
class _CompiledStepperTail:
    """Pre-tokenized static `[<<STOP>> stop <<ANSWER>> answer <<ENT>> ... [SEP]]` suffix and relative marker offsets."""

    tail_ids: tuple[int, ...]
    rel_stop_pos: int
    rel_answer_pos: int
    rel_ent_pos: tuple[int, ...]
    tail_len: int


def compile_stepper_tail(
    candidate_texts: Sequence[str],
    tokenizer: Callable[[str], Sequence[int]],
    *,
    max_tokens: int,
    sep_id: int,
    stop_id: int,
    answer_id: int,
    ent_id: int,
) -> _CompiledStepperTail:
    """Pre-encode and trim the static global + entity catalog suffix once for reuse across steps."""
    stop_body = list(tokenizer('stop'))
    answer_body = list(tokenizer('answer'))
    cand_bodies = [list(tokenizer(text)) for text in candidate_texts]

    # Reserve exact marker + entity label budget, trimming entity descriptions only if catalog is unusually huge.
    global_tail_len = (1 + len(stop_body)) + (1 + len(answer_body))
    ent_tail_len = sum(1 + len(b) for b in cand_bodies)
    tail_len = global_tail_len + ent_tail_len
    min_ctx = 64
    max_tail = max(global_tail_len + len(cand_bodies), max_tokens - 3 - min_ctx)
    if tail_len > max_tail and cand_bodies:
        per_cand = max(1, (max_tail - global_tail_len - len(cand_bodies)) // len(cand_bodies))
        cand_bodies = [b[:per_cand] for b in cand_bodies]
        tail_len = global_tail_len + sum(1 + len(b) for b in cand_bodies)

    # Assemble static suffix tokens and offsets relative to the end of `[CLS] <context> [SEP]`.
    tail_ids: list[int] = [stop_id, *stop_body]
    rel_stop_pos = 0
    rel_answer_pos = len(tail_ids)
    tail_ids.append(answer_id)
    tail_ids.extend(answer_body)

    rel_ent_pos: list[int] = []
    for body in cand_bodies:
        rel_ent_pos.append(len(tail_ids))
        tail_ids.append(ent_id)
        tail_ids.extend(body)

    tail_ids.append(sep_id)
    return _CompiledStepperTail(
        tail_ids=tuple(tail_ids),
        rel_stop_pos=rel_stop_pos,
        rel_answer_pos=rel_answer_pos,
        rel_ent_pos=tuple(rel_ent_pos),
        tail_len=tail_len,
    )


def pack_stepper_sequence(
    context: str,
    candidates: Sequence[EntityCandidate],
    tokenizer: Callable[[str], Sequence[int]],
    *,
    max_tokens: int,
    cls_id: int,
    sep_id: int,
    stop_id: int,
    answer_id: int,
    ent_id: int,
    _compiled_tail: _CompiledStepperTail | None = None,
) -> dict:
    """Pack `[CLS] <context> [SEP] <<STOP>> stop <<ANSWER>> answer <<ENT>> c_0 ... [SEP]` for inference."""
    import numpy as np

    tail = _compiled_tail or compile_stepper_tail(
        [c.text for c in candidates],
        tokenizer,
        max_tokens=max_tokens,
        sep_id=sep_id,
        stop_id=stop_id,
        answer_id=answer_id,
        ent_id=ent_id,
    )

    # Fit context into remaining budget, trimming oldest history first then oldest trace while pinning active command.
    ctx_budget = max(0, max_tokens - 3 - tail.tail_len)
    hist_str, cmd_str, trace_str, tail_str = split_context_sections(context)
    ctx_ids = fit_pinned_context_sections(
        tokenizer(hist_str) if hist_str else (),
        tokenizer(cmd_str) if cmd_str else (),
        tokenizer(trace_str) if trace_str else (),
        tokenizer(tail_str) if tail_str else (),
        ctx_budget,
    )

    # Combine context prefix with the pre-compiled static suffix and shift relative marker positions.
    ids: list[int] = [cls_id, *ctx_ids, sep_id]
    ctx_len = len(ids)
    ids.extend(tail.tail_ids)

    stop_pos = ctx_len + tail.rel_stop_pos
    answer_pos = ctx_len + tail.rel_answer_pos
    ent_pos = [ctx_len + pos for pos in tail.rel_ent_pos]

    seq_len = len(ids)
    ctx_mask = np.zeros((1, seq_len), dtype=np.int64)
    ctx_mask[0, :ctx_len] = 1

    # Ensure ent_pos has at least 1 valid dummy index if candidates is empty (ONNX shapes require >=1).
    ent_pos_arr = np.asarray([ent_pos if ent_pos else [stop_pos]], dtype=np.int64)
    return {
        'input_ids': np.asarray([ids], dtype=np.int64),
        'attention_mask': np.ones((1, seq_len), dtype=np.int64),
        'ctx_mask': ctx_mask,
        'global_pos': np.asarray([[stop_pos, answer_pos]], dtype=np.int64),
        'ent_pos': ent_pos_arr,
    }


def decode_stepper_logits_scored(
    global_logits: Any,
    ent_logits: Any,
    candidates: Sequence[EntityCandidate],
    *,
    force_terminal: bool = False,
) -> tuple[StepPrediction, dict[tuple[str, str | None], float]]:
    """Apply hard action masks, compute one joint softmax, and return `(StepPrediction, action_probs)`."""
    import numpy as np

    g_arr = np.asarray(global_logits, dtype=np.float64).reshape(-1)
    if g_arr.size < 2:
        raise ValueError(f'Expected at least 2 global logits [stop, answer], got shape {np.asarray(global_logits).shape}')

    actions: list[tuple[str, str | None]] = [(_GLOBAL_OPS[0], None), (_GLOBAL_OPS[1], None)]
    raw_scores: list[float] = [float(g_arr[0]), float(g_arr[1])]

    if candidates:
        e_arr = np.asarray(ent_logits, dtype=np.float64)
        if e_arr.ndim == 3:
            e_arr = e_arr[0]
        if e_arr.shape[0] < len(candidates) or e_arr.shape[1] < 3:
            raise ValueError(
                f'Expected ent_logits shape (>= {len(candidates)}, >= 3), got {tuple(e_arr.shape)}'
            )
        for idx, cand in enumerate(candidates):
            flags = (cand.can_get, cand.can_set, cand.can_speak)
            for ch, (op_name, allowed) in enumerate(zip(_ENTITY_OPS, flags)):
                actions.append((op_name, cand.entity_id))
                if force_terminal or not allowed:
                    raw_scores.append(_MASK_VALUE)
                else:
                    raw_scores.append(float(e_arr[idx, ch]))

    probs = softmax(raw_scores)
    scored = [
        (op, eid, float(prob))
        for (op, eid), prob in zip(actions, probs)
    ]
    best_op, best_eid, best_prob = max(scored, key=lambda item: item[2])

    op_probs: dict[str, float] = {op: 0.0 for op in AGENTIC_OPS}
    action_probs: dict[tuple[str, str | None], float] = {}
    for op, eid, prob in scored:
        op_probs[op] = op_probs.get(op, 0.0) + prob
        action_probs[(op, eid)] = prob

    pred = StepPrediction(
        op=best_op,
        entity_id=best_eid,
        confidence=float(best_prob),
        op_probs=op_probs,
    )
    return pred, action_probs


def decode_stepper_logits(
    global_logits: Any,
    ent_logits: Any,
    candidates: Sequence[EntityCandidate],
    *,
    force_terminal: bool = False,
) -> StepPrediction:
    """Apply hard action masks, compute one joint softmax over all actions, and return `StepPrediction`."""
    pred, _ = decode_stepper_logits_scored(
        global_logits,
        ent_logits,
        candidates,
        force_terminal=force_terminal,
    )
    return pred


def _warmup_feed(spec: _StepPlannerSpec) -> dict:
    """Build a minimal 5-input warmup feed for OpenVINO CPU compilation."""
    import numpy as np

    ids = np.array(
        [[spec.cls_id, spec.pad_id, spec.sep_id, spec.stop_id, spec.answer_id, spec.ent_id, spec.pad_id, spec.sep_id]],
        dtype=np.int64,
    )
    return {
        'input_ids': ids,
        'attention_mask': np.ones((1, 8), dtype=np.int64),
        'ctx_mask': np.array([[1, 1, 1, 0, 0, 0, 0, 0]], dtype=np.int64),
        'global_pos': np.array([[3, 4]], dtype=np.int64),
        'ent_pos': np.array([[5]], dtype=np.int64),
    }


class StepPlannerModel:
    """ONNX Runtime CUDA / OpenVINO CPU adapter for the single cross-encoder joint Op x Entity `StepPlanner`."""

    name = 'step-planner'
    MODEL_DIR_ENV = 'AGENTIC_PLANNER_MODEL_DIR'
    LEGACY_MODEL_DIR_ENV = 'AGENTIC_STEPPER_MODEL_DIR'
    DEFAULT_THREADS = DEFAULT_NLU_THREADS

    def __init__(
        self,
        model_dir: str | Path,
        threads: int | None = None,
        *,
        _tokenizer: Callable[[str], Sequence[int]] | None = None,
        _runner: OpenVINORunner | None = None,
    ) -> None:
        folder = Path(model_dir)
        self._spec = _StepPlannerSpec.load(folder)
        self.model = self._spec.base
        self.model_dir = str(folder)
        from nano_voice_agent.runtime.registry import load_model_identity

        self.model_identity = load_model_identity(folder, model_type='stepper', fallback_base=self._spec.base)
        self.model_id = self.model_identity['model_id']
        self._tokenizer = _tokenizer or FastTokenizer(folder / self._spec.tokenizer_file)
        self._runner = _runner or OpenVINORunner(
            folder / self._spec.onnx_file,
            num_outputs=2,
            threads=threads,
            warmup_feed=_warmup_feed(self._spec),
            npu_buckets=NpuBucketSpec(
                buckets=((512, 80), (768, 80)),
                pad_id=self._spec.pad_id,
                marker_keys=('ent_pos',),
                marker_outputs=(1,),
            ),
        )
        # Cache tokenized static catalog suffix across steps when candidate texts are unchanged.
        self._tail_lock = threading.Lock()
        self._cached_tail_key: tuple[str, ...] | None = None
        self._cached_tail: _CompiledStepperTail | None = None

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
        """Resolve an explicit, registry-active, or default export directory for `StepPlanner`."""
        return resolve_agentic_model_dir(
            'planner',
            configured,
            root,
            env_name,
            required_files=None,
            fallback_configured=fallback_configured,
        )

    def _get_compiled_tail(self, candidates: Sequence[EntityCandidate]) -> _CompiledStepperTail:
        """Return a cached compiled catalog suffix for `candidates`, rebuilding only when texts change."""
        key = tuple(c.text for c in candidates)
        with self._tail_lock:
            if self._cached_tail is not None and self._cached_tail_key == key:
                return self._cached_tail

        compiled = compile_stepper_tail(
            key,
            self._tokenizer,
            max_tokens=self._spec.max_tokens,
            sep_id=self._spec.sep_id,
            stop_id=self._spec.stop_id,
            answer_id=self._spec.answer_id,
            ent_id=self._spec.ent_id,
        )
        with self._tail_lock:
            self._cached_tail_key = key
            self._cached_tail = compiled
        return compiled

    def predict_scored(
        self,
        context: str,
        candidates: Sequence[EntityCandidate],
        *,
        force_terminal: bool = False,
    ) -> tuple[StepPrediction, dict[tuple[str, str | None], float]]:
        """Score `{stop, answer}` and all valid `(op, entity)` actions, returning `(prediction, action_probs)`."""
        compiled_tail = self._get_compiled_tail(candidates)
        feed = pack_stepper_sequence(
            context,
            candidates,
            self._tokenizer,
            max_tokens=self._spec.max_tokens,
            cls_id=self._spec.cls_id,
            sep_id=self._spec.sep_id,
            stop_id=self._spec.stop_id,
            answer_id=self._spec.answer_id,
            ent_id=self._spec.ent_id,
            _compiled_tail=compiled_tail,
        )
        global_logits, ent_logits = self._runner.infer(feed)
        return decode_stepper_logits_scored(
            global_logits,
            ent_logits,
            candidates,
            force_terminal=force_terminal,
        )

    def predict(
        self,
        context: str,
        candidates: Sequence[EntityCandidate],
        *,
        force_terminal: bool = False,
    ) -> StepPrediction:
        """Score `{stop, answer}` and all valid `(op, entity)` actions in one cross-encoder pass."""
        pred, _ = self.predict_scored(context, candidates, force_terminal=force_terminal)
        return pred


# Backwards-compatible alias for pre-Scheme-1 callers.
JointStepperModel = StepPlannerModel
