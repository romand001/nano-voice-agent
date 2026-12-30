"""PyTorch specialist student models, masked losses, and live `AgenticEnv` adapters.

Provides:
- `StepPlannerStudent`: single cross-encoder joint Op x Entity planner (`global_logits[B,2]`, `ent_logits[B,N,3]`)
- `ParamSelectorStudent`: dedicated 2-channel (`choice`, `noul`) + span specialist for `set_state`
- `ReadoutSelectorStudent`: dedicated lightweight 1-channel (`noul`) specialist for `speak_state`
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
import contextlib
import math
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer

from nano_voice_agent.entities.entity import JsonChoices
from nano_voice_agent.runtime.agentic.set_state import align_span_target, decode_span_answers, pack_set_state_query
from nano_voice_agent.runtime.agentic.speak_state import (
    SpeakPackedSequence,
    collate_speak_packed_numpy,
    decode_speak_to_response,
    pack_speak_state_query,
)
from nano_voice_agent.runtime.agentic.stepper import compile_stepper_tail, decode_stepper_logits, pack_stepper_sequence
from nano_voice_agent.runtime.agentic.types import (
    AGENTIC_MAX_TOKENS,
    DEFAULT_CONTEXT_MODE,
    EntityCandidate,
    ParamSelectorPrediction,
    ReadoutSelectorPrediction,
    SET_STATE_SPECIAL_TOKENS,
    SPEAK_STATE_SPECIAL_TOKENS,
    STEPPER_SPECIAL_TOKENS,
    StepPrediction,
    normalize_context_mode,
)
from nano_voice_agent.runtime.trigger.action_packing import (
    ActionPackedSequence,
    CHOICE_CHANNEL,
    NOUL_CHANNEL,
    collate_action_packed_numpy,
    decode_action_to_response,
)
from nano_voice_agent.training.agentic.calibration import CalibrationTracker

DEFAULT_BACKBONE = 'jhu-clsp/ettin-encoder-32m'
DEFAULT_SPEAK_BACKBONE = 'jhu-clsp/ettin-encoder-17m'
DEFAULT_ARCH_VERSION = 3
DEFAULT_SPEAK_ARCH_VERSION = 4
_MASK_VALUE = -1e9
_TOK_CACHE_LIMIT = 65536
_TAIL_CACHE_LIMIT = 4096
_ARANGE_CACHE: dict[tuple[str, int], torch.Tensor] = {}
_ENTITY_OPS: tuple[str, str, str] = ('get_state', 'set_state', 'speak_state')


def _cached_arange(k: int, device: torch.device) -> torch.Tensor:
    """Return a cached `[0, 1, ..., k-1]` float32 tensor on `device` to avoid per-slice GPU allocations."""
    key = (str(device), k)
    arr = _ARANGE_CACHE.get(key)
    if arr is None:
        arr = torch.arange(k, device=device, dtype=torch.float32)
        if len(_ARANGE_CACHE) >= 256:
            _ARANGE_CACHE.clear()
        _ARANGE_CACHE[key] = arr
    return arr


def _lru_cache_set(cache: OrderedDict, key: Any, value: Any, limit: int) -> None:
    """Insert into a bounded LRU `OrderedDict`, evicting only the oldest entry when full."""
    cache[key] = value
    cache.move_to_end(key)
    if len(cache) > limit:
        cache.popitem(last=False)


def _predict_autocast(device: torch.device):
    """Enable BF16 autocast on CUDA/ROCm during inference `.predict()` calls."""
    if device.type == 'cuda':
        return torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16)
    return contextlib.nullcontext()

# Semantic anchor tokens used to initialize newly resized special tokens at base vocab norm.
_SPECIAL_TOKEN_ANCHORS: dict[str, str] = {
    '<<STOP>>': '.',
    '<<ANSWER>>': '!',
    '<<ENT>>': ':',
    '<<Q>>': '?',
    '<<OPT>>': '-',
    '<<NOUL>>': '?',
}

# Ordered numeric/level slots where ordinal SORD + Squared-EMD losses preserve monotonic proximity.
_ORDINAL_CHOICE_SLOTS: frozenset[str] = frozenset({
    'brightness',
    'temperature',
    'humidity',
    'volume',
    'hours',
    'minutes',
    'seconds',
    'clock_hour',
    'clock_minute',
})
_TIMER_DURATION_SLOTS: frozenset[str] = frozenset({'hours', 'minutes', 'seconds'})
_TIMER_CLOCK_SLOTS: frozenset[str] = frozenset({'clock_hour', 'clock_minute'})


def _special_base_ids(tokenizer) -> tuple[int, int, int]:
    """Resolve `(cls_id, sep_id, pad_id)` cleanly from a HuggingFace tokenizer."""
    cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else (tokenizer.bos_token_id or 0)
    sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else (tokenizer.eos_token_id or 1)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    return int(cls_id), int(sep_id), int(pad_id)


def _load_encoder(base: str, *, backbone_dropout: float = 0.05) -> nn.Module:
    """Load an Ettin/ModernBERT backbone with `reference_compile=False` and calibrated dropout."""
    cfg = AutoConfig.from_pretrained(base)
    if hasattr(cfg, 'reference_compile'):
        cfg.reference_compile = False
    # Ettin checkpoints ship with 0.0 dropout; mild dropout prevents small-data memorization and enables R-Drop.
    if backbone_dropout > 0.0:
        for attr in ('attention_dropout', 'mlp_dropout'):
            if hasattr(cfg, attr) and float(getattr(cfg, attr) or 0.0) == 0.0:
                setattr(cfg, attr, float(backbone_dropout))
        if hasattr(cfg, 'embedding_dropout') and float(getattr(cfg, 'embedding_dropout') or 0.0) == 0.0:
            cfg.embedding_dropout = float(backbone_dropout) * 0.5
    return AutoModel.from_pretrained(base, config=cfg).float()


def _init_special_token_embeddings(
    encoder: nn.Module,
    tokenizer,
    special_tokens: Sequence[str],
    old_vocab_size: int,
) -> None:
    """Initialize newly added special token rows to base-vocab L2 norm using semantic anchors."""
    emb = encoder.get_input_embeddings()
    if emb is None or not hasattr(emb, 'weight'):
        return
    weight = emb.weight.data
    base_rows = weight[:old_vocab_size]
    if base_rows.numel() == 0:
        return
    target_norm = float(base_rows.norm(dim=-1).mean().item())
    gen = torch.Generator(device='cpu').manual_seed(1337)
    with torch.no_grad():
        for tok in special_tokens:
            tid = int(tokenizer.convert_tokens_to_ids(tok))
            if tid < old_vocab_size or tid >= weight.shape[0]:
                continue
            anchor_text = _SPECIAL_TOKEN_ANCHORS.get(tok, '?')
            anchor_ids = tokenizer.encode(anchor_text, add_special_tokens=False)
            if anchor_ids and anchor_ids[0] < old_vocab_size:
                vec = weight[anchor_ids[0]].detach().clone()
            else:
                vec = base_rows.mean(dim=0).detach().clone()
            noise = torch.randn(vec.shape, generator=gen, dtype=vec.dtype).to(vec.device) * (0.08 * target_norm / math.sqrt(vec.numel()))
            vec = vec + noise
            vec_norm = float(vec.norm().item())
            if vec_norm > 1e-6:
                vec = vec * (target_norm / vec_norm)
            weight[tid].copy_(vec)


class _MarkerContextCrossAttention(nn.Module):
    """Lightweight ONNX-safe multi-head cross-attention from markers `[B, M, H]` to context tokens `[B, S, H]`."""

    def __init__(self, hidden_size: int, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        # Pick the largest head count <= num_heads dividing hidden_size cleanly.
        heads = num_heads
        while heads > 1 and hidden_size % heads != 0:
            heads -= 1
        self.num_heads = heads
        self.head_dim = hidden_size // heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.attn_drop = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(hidden_size)

    def forward(
        self,
        query: torch.Tensor,
        ctx_hidden: torch.Tensor,
        ctx_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, m_len, h_dim = query.shape
        s_len = ctx_hidden.shape[1]
        q = self.q_proj(query).view(bsz, m_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(ctx_hidden).view(bsz, s_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(ctx_hidden).view(bsz, s_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Explicit matmul + additive mask exports cleanly via torch.onnx.export(dynamo=True) and avoids
        # experimental AOTriton non-square head_dim=96 SDPA launch failures on Windows ROCm (gfx1150).
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        mask_f = ctx_mask.to(scores.dtype).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, S]
        scores = scores + (1.0 - mask_f) * (-1e4)
        attn = torch.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, m_len, h_dim)
        return self.out_norm(self.out_proj(ctx))


class StepPlannerStudent(nn.Module):
    """Single cross-encoder joint Op x Entity `StepPlanner` (`global_logits[B,2]`, `ent_logits[B,N,3]`)."""

    name = 'step-planner-pt'

    def __init__(
        self,
        base: str = DEFAULT_BACKBONE,
        max_tokens: int = AGENTIC_MAX_TOKENS,
        dropout: float = 0.1,
        context_mode: str = DEFAULT_CONTEXT_MODE,
        *,
        arch_version: int = DEFAULT_ARCH_VERSION,
        backbone_dropout: float = 0.07,
    ) -> None:
        super().__init__()
        self.base = base
        self.model = base
        self.max_tokens = int(max_tokens)
        self.context_mode = normalize_context_mode(context_mode)
        self.arch_version = int(arch_version)

        self.tokenizer = AutoTokenizer.from_pretrained(base)
        old_vocab = len(self.tokenizer)
        self.tokenizer.add_special_tokens({'additional_special_tokens': list(STEPPER_SPECIAL_TOKENS)})
        self.encoder = _load_encoder(base, backbone_dropout=backbone_dropout if self.arch_version >= 2 else 0.0)
        self.encoder.resize_token_embeddings(len(self.tokenizer))
        if self.arch_version >= 2:
            _init_special_token_embeddings(self.encoder, self.tokenizer, STEPPER_SPECIAL_TOKENS, old_vocab)

        h = int(self.encoder.config.hidden_size)
        # Normalize encoder hidden states before Hadamard products to eliminate pretrained outlier-dim explosions.
        self.pre_norm: nn.LayerNorm | None = nn.LayerNorm(h) if self.arch_version >= 2 else None
        # Global head scores [stop, answer] from [h_marker, h_ctx, h_marker * h_ctx].
        self.global_head = nn.Sequential(
            nn.Linear(3 * h, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h, 1),
        )
        # Entity head scores [get_state, set_state, speak_state] per entity marker.
        self.ent_head = nn.Sequential(
            nn.Linear(3 * h, 2 * h),
            nn.LayerNorm(2 * h),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * h, 3),
        )

        cls_id, sep_id, pad_id = _special_base_ids(self.tokenizer)
        self.special_ids: dict[str, int] = {
            'cls_id': cls_id,
            'sep_id': sep_id,
            'pad_id': pad_id,
            'stop_id': int(self.tokenizer.convert_tokens_to_ids('<<STOP>>')),
            'answer_id': int(self.tokenizer.convert_tokens_to_ids('<<ANSWER>>')),
            'ent_id': int(self.tokenizer.convert_tokens_to_ids('<<ENT>>')),
        }
        self._tok_cache: OrderedDict[str, list[int]] = OrderedDict()
        self._tail_cache: OrderedDict[tuple[str, ...], Any] = OrderedDict()

    def encode_text(self, text: str) -> list[int]:
        ids = self._tok_cache.get(text)
        if ids is None:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            _lru_cache_set(self._tok_cache, text, ids, _TOK_CACHE_LIMIT)
        return ids

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        ctx_mask: torch.Tensor,
        global_pos: torch.Tensor,
        ent_pos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(global_logits[B, 2], ent_logits[B, N, 3])` in one cross-encoder forward pass."""
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.pre_norm is not None:
            hidden = self.pre_norm(hidden)
        w = ctx_mask.to(hidden.dtype).unsqueeze(-1)
        h_ctx = (hidden * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)

        # Gather global [stop, answer] marker hidden states.
        idx_g = global_pos.unsqueeze(-1).expand(-1, -1, hidden.size(-1))
        h_g = torch.gather(hidden, 1, idx_g)
        h_cg = h_ctx.unsqueeze(1).expand_as(h_g)
        g_feat = torch.cat([h_g, h_cg, h_g * h_cg], dim=-1)
        global_logits = self.global_head(g_feat).squeeze(-1)

        # Gather per-entity marker hidden states.
        idx_e = ent_pos.unsqueeze(-1).expand(-1, -1, hidden.size(-1))
        h_e = torch.gather(hidden, 1, idx_e)
        h_ce = h_ctx.unsqueeze(1).expand_as(h_e)
        e_feat = torch.cat([h_e, h_ce, h_e * h_ce], dim=-1)
        ent_logits = self.ent_head(e_feat)
        return global_logits, ent_logits

    def pack(self, context: str, candidates: Sequence[EntityCandidate]) -> dict[str, np.ndarray]:
        """Pack one stepper step into exact runtime NumPy arrays, reusing cached static entity tails."""
        cand_key = tuple(c.text for c in candidates)
        tail = self._tail_cache.get(cand_key)
        if tail is None:
            tail = compile_stepper_tail(
                cand_key,
                self.encode_text,
                max_tokens=self.max_tokens,
                sep_id=self.special_ids['sep_id'],
                stop_id=self.special_ids['stop_id'],
                answer_id=self.special_ids['answer_id'],
                ent_id=self.special_ids['ent_id'],
            )
            _lru_cache_set(self._tail_cache, cand_key, tail, _TAIL_CACHE_LIMIT)
        return pack_stepper_sequence(
            context,
            candidates,
            self.encode_text,
            max_tokens=self.max_tokens,
            cls_id=self.special_ids['cls_id'],
            sep_id=self.special_ids['sep_id'],
            stop_id=self.special_ids['stop_id'],
            answer_id=self.special_ids['answer_id'],
            ent_id=self.special_ids['ent_id'],
            _compiled_tail=tail,
        )

    @torch.inference_mode()
    def predict(
        self,
        context: str,
        candidates: Sequence[EntityCandidate],
        *,
        force_terminal: bool = False,
    ) -> StepPrediction:
        """Implement `StepPlannerProtocol` directly on PyTorch so `AgenticEnv` runs live rollouts."""
        dev = next(self.parameters()).device
        feed_np = self.pack(context, candidates)
        feed = {k: torch.from_numpy(v).to(dev) for k, v in feed_np.items()}
        with _predict_autocast(dev):
            g_logits, e_logits = self(**feed)
        return decode_stepper_logits(
            g_logits.detach().cpu().float().numpy(),
            e_logits.detach().cpu().float().numpy(),
            candidates,
            force_terminal=force_terminal,
        )


def collate_stepper_batch(
    feeds: Sequence[Mapping[str, np.ndarray]],
    pad_id: int,
) -> dict[str, torch.Tensor]:
    """Collate multiple single-example packed stepper feeds into padded `torch.long` batch tensors."""
    bsz = len(feeds)
    max_len = max(int(f['input_ids'].shape[1]) for f in feeds)
    max_ent = max(int(f['ent_pos'].shape[1]) for f in feeds)

    input_ids = np.full((bsz, max_len), pad_id, dtype=np.int64)
    attention_mask = np.zeros((bsz, max_len), dtype=np.int64)
    ctx_mask = np.zeros((bsz, max_len), dtype=np.int64)
    global_pos = np.zeros((bsz, 2), dtype=np.int64)
    ent_pos = np.zeros((bsz, max_ent), dtype=np.int64)

    for i, f in enumerate(feeds):
        slen = int(f['input_ids'].shape[1])
        elen = int(f['ent_pos'].shape[1])
        input_ids[i, :slen] = f['input_ids'][0]
        attention_mask[i, :slen] = f['attention_mask'][0]
        ctx_mask[i, :slen] = f['ctx_mask'][0]
        global_pos[i] = f['global_pos'][0]
        ent_pos[i, :elen] = f['ent_pos'][0]

    return {
        'input_ids': torch.from_numpy(input_ids),
        'attention_mask': torch.from_numpy(attention_mask),
        'ctx_mask': torch.from_numpy(ctx_mask),
        'global_pos': torch.from_numpy(global_pos),
        'ent_pos': torch.from_numpy(ent_pos),
    }


def stepper_action_index(
    op: str,
    entity_id: str | None,
    candidates: Sequence[EntityCandidate],
) -> int:
    """Map `(op, entity_id)` to its flat index in `[stop, answer, ent_0*(get,set,speak), ...]`."""
    if op == 'stop':
        return 0
    if op == 'answer':
        return 1
    ch = _ENTITY_OPS.index(op)
    for idx, cand in enumerate(candidates):
        if cand.entity_id == entity_id:
            return 2 + idx * 3 + ch
    raise ValueError(f'Target entity {entity_id!r} not found in candidates for op={op!r}')


def stepper_masked_flat_logits(
    global_row: torch.Tensor,
    ent_row: torch.Tensor,
    candidates: Sequence[EntityCandidate],
    *,
    force_terminal: bool = False,
) -> torch.Tensor:
    """Flatten `[global_row(2), ent_row(:N, 3)]` with identical hard validity masks as runtime decoding."""
    n = len(candidates)
    g = global_row.float()
    if n == 0:
        return g
    e = ent_row[:n, :3].float().reshape(-1)
    flat = torch.cat([g, e], dim=0)

    # Build the validity mask on CPU once to avoid issuing O(3*N) single-element GPU writes per example.
    invalid_cpu: list[bool] = [False, False]
    if force_terminal:
        invalid_cpu.extend([True] * (3 * n))
    else:
        for cand in candidates:
            invalid_cpu.append(not cand.can_get)
            invalid_cpu.append(not cand.can_set)
            invalid_cpu.append(not cand.can_speak)
    mask = torch.tensor(invalid_cpu, dtype=torch.bool, device=flat.device)
    return flat.masked_fill(mask, _MASK_VALUE)


def build_stepper_valid_mask_np(
    candidates_batch: Sequence[Sequence[EntityCandidate]],
    max_ent: int,
    *,
    force_terminal: bool | Sequence[bool] = False,
) -> np.ndarray:
    """Build a `[B, 2 + 3 * max_ent]` CPU boolean mask of valid unmasked stepper actions for vectorized loss."""
    bsz = len(candidates_batch)
    width = 2 + 3 * max_ent
    valid = np.zeros((bsz, width), dtype=np.bool_)
    valid[:, 0] = True
    valid[:, 1] = True
    is_seq_ft = isinstance(force_terminal, Sequence) and not isinstance(force_terminal, (str, bytes))
    for i, cands in enumerate(candidates_batch):
        ft = bool(force_terminal[i]) if is_seq_ft else bool(force_terminal)
        if ft:
            continue
        for idx, cand in enumerate(cands):
            base = 2 + idx * 3
            if cand.can_get:
                valid[i, base] = True
            if cand.can_set:
                valid[i, base + 1] = True
            if cand.can_speak:
                valid[i, base + 2] = True
    return valid


def stepper_batch_loss_and_nll(
    global_logits: torch.Tensor,
    ent_logits: torch.Tensor,
    valid_mask: torch.Tensor,
    target_indices: torch.Tensor,
    *,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute vectorized masked label-smoothed CE loss and unweighted NLL sum over a stepper batch with zero GPU syncs."""
    bsz = global_logits.size(0)
    flat = torch.cat([global_logits.float(), ent_logits.float().reshape(bsz, -1)], dim=1)
    # Match `stepper_masked_flat_logits`: mask invalid slots to `-inf` so masked actions receive exact zero probability.
    masked_logits = flat.masked_fill(~valid_mask, float('-inf'))
    log_p = F.log_softmax(masked_logits, dim=1)

    row_idx = torch.arange(bsz, device=flat.device)
    target_log_p = log_p[row_idx, target_indices]
    nll_per_ex = -target_log_p
    nll_sum = nll_per_ex.detach().sum()

    eps = float(label_smoothing)
    if eps > 0.0:
        # Restrict smoothing strictly to valid unmasked actions (replace `-inf` with 0 before summing valid log-probs).
        valid_f = valid_mask.to(log_p.dtype)
        n_valid = valid_f.sum(dim=1)
        safe_log_p = torch.where(valid_mask, log_p, torch.zeros_like(log_p))
        smooth_loss = -(1.0 - eps) * target_log_p - (eps / n_valid.clamp_min(1.0)) * safe_log_p.sum(dim=1)
        per_ex_loss = torch.where(n_valid > 1.0, smooth_loss, nll_per_ex)
    else:
        per_ex_loss = nll_per_ex
    return per_ex_loss.mean(), nll_sum


class _StudentOffsetEncoder:
    """Callable tokenizer adapter exposing `__call__` and Rust `encode_with_offsets` for zero-skew packing."""

    def __init__(self, student: ParamSelectorStudent) -> None:
        self._student = student

    def __call__(self, text: str) -> list[int]:
        return self._student.encode_text(text)

    def encode_with_offsets(self, text: str) -> tuple[list[int], tuple[tuple[int, int], ...]]:
        return self._student.encode_text_with_offsets(text)


class ParamSelectorStudent(nn.Module):
    """Dedicated 2-channel (`choice`, `noul`) + extractive span (`arch_version >= 3`) `ParamSelector` for `set_state`."""

    name = 'param-selector-pt'

    def __init__(
        self,
        base: str = DEFAULT_BACKBONE,
        max_tokens: int = AGENTIC_MAX_TOKENS,
        dropout: float = 0.1,
        compact_choice_labels: bool = True,
        context_mode: str = DEFAULT_CONTEXT_MODE,
        *,
        arch_version: int = DEFAULT_ARCH_VERSION,
        backbone_dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.base = base
        self.model = base
        self.max_tokens = int(max_tokens)
        self.compact_choice_labels = bool(compact_choice_labels)
        self.context_mode = normalize_context_mode(context_mode)
        self.arch_version = int(arch_version)

        self.tokenizer = AutoTokenizer.from_pretrained(base)
        old_vocab = len(self.tokenizer)
        self.tokenizer.add_special_tokens({'additional_special_tokens': list(SET_STATE_SPECIAL_TOKENS)})
        self.encoder = _load_encoder(base, backbone_dropout=backbone_dropout if self.arch_version >= 2 else 0.0)
        self.encoder.resize_token_embeddings(len(self.tokenizer))
        if self.arch_version >= 2:
            _init_special_token_embeddings(self.encoder, self.tokenizer, SET_STATE_SPECIAL_TOKENS, old_vocab)

        h = int(self.encoder.config.hidden_size)
        # Pre-norm removes massive pretrained outlier dims; cross-attn lets every option attend directly to Q:/G:.
        self.pre_norm: nn.LayerNorm | None = nn.LayerNorm(h) if self.arch_version >= 2 else None
        self.ctx_attn: _MarkerContextCrossAttention | None = (
            _MarkerContextCrossAttention(h, num_heads=4, dropout=dropout) if self.arch_version >= 2 else None
        )
        self.head = nn.Sequential(
            nn.Linear(5 * h, 2 * h),
            nn.LayerNorm(2 * h),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * h, 2),
        )
        # Token-level extractive span head predicting `(start_logit, end_logit)` per sequence position.
        self.span_head: nn.Module | None = (
            nn.Sequential(
                nn.Linear(h, h),
                nn.LayerNorm(h),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(h, 2),
            )
            if self.arch_version >= 3
            else None
        )

        cls_id, sep_id, pad_id = _special_base_ids(self.tokenizer)
        self.special_ids: dict[str, int] = {
            'cls_id': cls_id,
            'sep_id': sep_id,
            'pad_id': pad_id,
            'q_id': int(self.tokenizer.convert_tokens_to_ids('<<Q>>')),
            'opt_id': int(self.tokenizer.convert_tokens_to_ids('<<OPT>>')),
            'noul_id': int(self.tokenizer.convert_tokens_to_ids('<<NOUL>>')),
        }
        self._tok_cache: OrderedDict[str, list[int]] = OrderedDict()
        self._tok_offset_cache: OrderedDict[str, tuple[list[int], tuple[tuple[int, int], ...]]] = OrderedDict()
        self._offset_encoder = _StudentOffsetEncoder(self)

    @property
    def has_span_head(self) -> bool:
        """Whether this student includes the token-level extractive span head (`arch_version >= 3`)."""
        return self.span_head is not None

    def encode_text(self, text: str) -> list[int]:
        ids = self._tok_cache.get(text)
        if ids is None:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            _lru_cache_set(self._tok_cache, text, ids, _TOK_CACHE_LIMIT)
        return ids

    def encode_text_with_offsets(self, text: str) -> tuple[list[int], tuple[tuple[int, int], ...]]:
        """Encode `text` via the fast Rust backend tokenizer, returning `(ids, char_offsets)` matching runtime."""
        cached = self._tok_offset_cache.get(text)
        if cached is not None:
            return cached
        backend = getattr(self.tokenizer, 'backend_tokenizer', None)
        if backend is not None:
            enc = backend.encode(text, add_special_tokens=False)
            result = (list(enc.ids), tuple((int(a), int(b)) for a, b in enc.offsets))
        else:
            enc = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
            ids = list(enc['input_ids'])
            offs = tuple((int(a), int(b)) for a, b in enc.get('offset_mapping', ()))
            result = (ids, offs)
        _lru_cache_set(self._tok_offset_cache, text, result, _TOK_CACHE_LIMIT)
        return result

    def pack(self, context: str, questions: JsonChoices) -> list[ActionPackedSequence]:
        """Pack one `set_state` query using command-pinned truncation and active-command offsets."""
        return pack_set_state_query(
            context,
            questions,
            self._offset_encoder,
            self.special_ids,
            max_tokens=self.max_tokens,
            compact_choice_labels=self.compact_choice_labels,
            context_mode=self.context_mode,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        ctx_mask: torch.Tensor,
        marker_pos: torch.Tensor,
        q_pos: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Compute `(B, M, 2)` choice/noul logits, plus `(B, S, 2)` span start/end logits when `arch_version >= 3`."""
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.pre_norm is not None:
            hidden = self.pre_norm(hidden)
        idx_m = marker_pos.unsqueeze(-1).expand(-1, -1, hidden.size(-1))
        idx_q = q_pos.unsqueeze(-1).expand(-1, -1, hidden.size(-1))
        h_m = torch.gather(hidden, 1, idx_m)
        h_q = torch.gather(hidden, 1, idx_q)
        if self.ctx_attn is not None:
            # Query-conditioned cross-attention lets markers attend selectively to Q: and G: across full length.
            h_c = self.ctx_attn(h_m + h_q, hidden, ctx_mask)
        else:
            w = ctx_mask.to(hidden.dtype).unsqueeze(-1)
            h_ctx = (hidden * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
            h_c = h_ctx.unsqueeze(1).expand_as(h_m)
        feat = torch.cat([h_m, h_c, h_q, h_m * h_c, h_m * h_q], dim=-1)
        logits = self.head(feat)
        if self.span_head is not None:
            span_logits = self.span_head(hidden)
            return logits, span_logits
        return logits

    @torch.inference_mode()
    def predict(
        self,
        context: str,
        questions: JsonChoices,
        batch_size: int = 8,
    ) -> ParamSelectorPrediction:
        """Implement `ParamSelectorProtocol` directly on PyTorch so `AgenticEnv` runs live rollouts."""
        from nano_voice_agent.runtime.types import ChoiceAnswer, SystemOneResponse

        seqs = self.pack(context, questions)
        if not seqs:
            return ParamSelectorPrediction(response=SystemOneResponse())

        dev = next(self.parameters()).device
        pad_id = self.special_ids['pad_id']

        merged = SystemOneResponse()
        for seq in seqs:
            for name in seq.empty_choice_names:
                merged[name] = ChoiceAnswer([])

        non_empty = [s for s in seqs if s.marker_pos or any(sl.q_type == 'span' for sl in s.slices)]
        for start in range(0, len(non_empty), batch_size):
            chunk = non_empty[start : start + batch_size]
            feed_np = collate_action_packed_numpy(chunk, pad_id)
            feed = {k: torch.from_numpy(v).to(dev) for k, v in feed_np.items()}
            with _predict_autocast(dev):
                out = self(**feed)
            if isinstance(out, tuple):
                logits_t, span_t = out
                span_np = span_t.detach().cpu().float().numpy()
            else:
                logits_t, span_np = out, None
            logits = logits_t.detach().cpu().float().numpy()
            decoded = decode_action_to_response(chunk, logits)
            for name, ans in decoded:
                merged[name] = ans
            if span_np is not None:
                for name, ans in decode_span_answers(chunk, span_np).items():
                    merged[name] = ans
        return ParamSelectorPrediction(response=merged)


def inactive_timer_slots(
    question_names: Sequence[str] | Mapping[str, Any],
    targets: Mapping[str, Any],
) -> frozenset[str]:
    """Return timer choice names ignored by `TimerEntity.write()` for `targets`."""
    names = set(question_names.keys()) if isinstance(question_names, Mapping) else set(question_names)
    if 'action' not in names or 'when' not in names:
        return frozenset()
    action = str(targets.get('action', ''))
    if action == 'cancel':
        return frozenset({'when', *_TIMER_DURATION_SLOTS, *_TIMER_CLOCK_SLOTS})
    when = str(targets.get('when', ''))
    if when == 'clock':
        return _TIMER_DURATION_SLOTS
    if when == 'duration':
        return _TIMER_CLOCK_SLOTS
    return frozenset()


def _asymmetric_noul_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    gamma_neg: float = 1.5,
    gamma_pos: float = 0.0,
    clip: float = 0.03,
    pos_weight: float = 1.0,
) -> torch.Tensor:
    """Compute calibrated Asymmetric Loss (Ridnik et al. ICCV 2021) for sparse multi-label nouls."""
    probs = torch.sigmoid(logits)
    xs_pos = probs
    xs_neg = 1.0 - probs
    if clip > 0.0:
        xs_neg = (xs_neg + clip).clamp(max=1.0)
    los_pos = targets * torch.log(xs_pos.clamp(min=1e-7)) * pos_weight
    los_neg = (1.0 - targets) * torch.log(xs_neg.clamp(min=1e-7))
    if gamma_neg > 0.0 or gamma_pos > 0.0:
        pt = xs_pos * targets + xs_neg * (1.0 - targets)
        one_sided_gamma = gamma_pos * targets + gamma_neg * (1.0 - targets)
        weight = torch.pow((1.0 - pt).clamp(min=0.0), one_sided_gamma).detach()
        loss = -(los_pos + los_neg) * weight
    else:
        loss = -(los_pos + los_neg)
    return loss.mean()


def set_state_sequence_loss_and_nll(
    logits_row: torch.Tensor,
    seq: ActionPackedSequence,
    targets: Mapping[str, Any],
    *,
    span_logits_row: torch.Tensor | None = None,
    ordinal_tau: float = 0.18,
    emd_weight: float = 0.15,
    label_smoothing: float = 0.015,
    noul_gamma_neg: float = 1.5,
    noul_clip: float = 0.02,
    noul_weight: float = 2.0,
    span_weight: float = 1.5,
    span_label_smoothing: float = 0.01,
    mask_inactive_timer: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None, int]:
    """Compute `(loss, unweighted_nll_sum_tensor, n_decisions)` in one pass with zero GPU-to-CPU syncs."""
    dev = logits_row.device
    logits_f = logits_row.float()
    choice_losses: list[torch.Tensor] = []
    span_losses: list[torch.Tensor] = []
    nll_terms: list[torch.Tensor] = []
    n_decisions = 0
    noul_indices: list[int] = []
    noul_ys: list[float] = []

    skipped = inactive_timer_slots([sl.name for sl in seq.slices], targets) if mask_inactive_timer else frozenset()

    for sl in seq.slices:
        if sl.q_type == 'choice':
            if sl.name in skipped or sl.name not in targets or not sl.option_names:
                continue
            label = str(targets[sl.name])
            if label not in sl.option_names:
                continue
            opt_idx = sl.option_names.index(label)
            q_logits = logits_f[sl.start : sl.end, CHOICE_CHANNEL]
            k = len(sl.option_names)
            log_p = F.log_softmax(q_logits, dim=0)
            nll_terms.append((-log_p[opt_idx]).detach())
            n_decisions += 1

            if sl.name in _ORDINAL_CHOICE_SLOTS and k >= 3 and ordinal_tau > 0.0:
                # SORD soft ordinal targets + Squared EMD teach monotonic numeric proximity while keeping argmax sharp.
                idx_grid = _cached_arange(k, dev)
                soft_y = F.softmax(-torch.abs(idx_grid - float(opt_idx)) / float(ordinal_tau), dim=0)
                loss_c = -(soft_y * log_p).sum()
                if emd_weight > 0.0:
                    cdf_p = torch.cumsum(log_p.exp(), dim=0)
                    cdf_y = (idx_grid >= float(opt_idx)).to(torch.float32)
                    loss_c = loss_c + float(emd_weight) * ((cdf_p - cdf_y) ** 2).mean()
                choice_losses.append(loss_c)
            elif label_smoothing > 0.0 and k >= 2:
                eps = float(label_smoothing)
                loss_c = -(1.0 - eps) * log_p[opt_idx] - (eps / float(k)) * log_p.sum()
                choice_losses.append(loss_c)
            else:
                choice_losses.append(-log_p[opt_idx])
        elif sl.q_type == 'span':
            if span_logits_row is None or sl.name not in targets:
                continue
            raw_span = targets.get(sl.name)
            if not isinstance(raw_span, str) or not raw_span.strip():
                continue
            if not targets.get(f'include_{sl.name}', True):
                continue
            aligned = align_span_target(seq, raw_span)
            if aligned is None:
                continue
            rel_s, rel_e = aligned
            cmd_len = seq.cmd_tok_end - seq.cmd_tok_start
            if cmd_len <= 0 or rel_e >= cmd_len:
                continue
            s_logits = span_logits_row[seq.cmd_tok_start : seq.cmd_tok_end, 0].float()
            e_logits = span_logits_row[seq.cmd_tok_start : seq.cmd_tok_end, 1].float()
            log_ps = F.log_softmax(s_logits, dim=0)
            log_pe = F.log_softmax(e_logits, dim=0)
            nll_terms.append((0.5 * (-log_ps[rel_s] - log_pe[rel_e])).detach())
            n_decisions += 1
            if span_label_smoothing > 0.0 and cmd_len >= 2:
                eps = float(span_label_smoothing)
                ls = -(1.0 - eps) * log_ps[rel_s] - (eps / float(cmd_len)) * log_ps.sum()
                le = -(1.0 - eps) * log_pe[rel_e] - (eps / float(cmd_len)) * log_pe.sum()
            else:
                ls = -log_ps[rel_s]
                le = -log_pe[rel_e]
            span_losses.append(0.5 * (ls + le))
        else:
            raw = targets.get(sl.name, 0.0)
            y_val = 1.0 if raw is True else 0.0 if raw is False else float(raw)
            noul_indices.append(sl.start)
            noul_ys.append(y_val)

    # Scale multi-choice entities by 1/sqrt(K) so 4-7 choice entities (e.g. timer) are not diluted 7x.
    total: torch.Tensor | None = None
    if choice_losses:
        total = torch.stack(choice_losses).sum() / math.sqrt(float(len(choice_losses)))
    if noul_indices:
        noul_logits = logits_f[noul_indices, NOUL_CHANNEL]
        ys = torch.tensor(noul_ys, dtype=torch.float32, device=dev)
        noul_term = float(noul_weight) * _asymmetric_noul_loss(
            noul_logits,
            ys,
            gamma_neg=noul_gamma_neg,
            clip=noul_clip,
            pos_weight=1.0,
        )
        total = noul_term if total is None else total + noul_term
        nll_terms.append(F.binary_cross_entropy_with_logits(noul_logits.detach(), ys, reduction='sum'))
        n_decisions += len(noul_indices)
    if span_losses:
        span_term = float(span_weight) * torch.stack(span_losses).mean()
        total = span_term if total is None else total + span_term

    nll_sum = torch.stack(nll_terms).sum() if nll_terms else None
    return total, nll_sum, n_decisions


def set_state_sequence_loss(
    logits_row: torch.Tensor,
    seq: ActionPackedSequence,
    targets: Mapping[str, Any],
    *,
    span_logits_row: torch.Tensor | None = None,
    ordinal_tau: float = 0.18,
    emd_weight: float = 0.15,
    label_smoothing: float = 0.015,
    noul_gamma_neg: float = 1.5,
    noul_clip: float = 0.02,
    noul_weight: float = 2.0,
    span_weight: float = 1.5,
    span_label_smoothing: float = 0.01,
    mask_inactive_timer: bool = True,
) -> torch.Tensor | None:
    """Compute sqrt-balanced choice (SORD/CE), calibrated ASL noul, and extractive span loss across one `set_state` sequence."""
    loss, _, _ = set_state_sequence_loss_and_nll(
        logits_row,
        seq,
        targets,
        span_logits_row=span_logits_row,
        ordinal_tau=ordinal_tau,
        emd_weight=emd_weight,
        label_smoothing=label_smoothing,
        noul_gamma_neg=noul_gamma_neg,
        noul_clip=noul_clip,
        noul_weight=noul_weight,
        span_weight=span_weight,
        span_label_smoothing=span_label_smoothing,
        mask_inactive_timer=mask_inactive_timer,
    )
    return loss


@torch.no_grad()
def set_state_sequence_nll(
    logits_row: torch.Tensor,
    seq: ActionPackedSequence,
    targets: Mapping[str, Any],
    *,
    span_logits_row: torch.Tensor | None = None,
    mask_inactive_timer: bool = True,
) -> tuple[float, int]:
    """Compute exact unweighted per-decision NLL sum and decision count for `set_state` perplexity."""
    dev = logits_row.device
    logits_f = logits_row.detach().float()
    nll_sum = 0.0
    n_decisions = 0
    noul_indices: list[int] = []
    noul_ys: list[float] = []

    skipped = inactive_timer_slots([sl.name for sl in seq.slices], targets) if mask_inactive_timer else frozenset()

    for sl in seq.slices:
        if sl.q_type == 'choice':
            if sl.name in skipped or sl.name not in targets or not sl.option_names:
                continue
            label = str(targets[sl.name])
            if label not in sl.option_names:
                continue
            opt_idx = sl.option_names.index(label)
            q_logits = logits_f[sl.start : sl.end, CHOICE_CHANNEL]
            log_p = F.log_softmax(q_logits, dim=0)
            nll_sum += float((-log_p[opt_idx]).item())
            n_decisions += 1
        elif sl.q_type == 'span':
            if span_logits_row is None or sl.name not in targets:
                continue
            raw_span = targets.get(sl.name)
            if not isinstance(raw_span, str) or not raw_span.strip():
                continue
            if not targets.get(f'include_{sl.name}', True):
                continue
            aligned = align_span_target(seq, raw_span)
            if aligned is None:
                continue
            rel_s, rel_e = aligned
            cmd_len = seq.cmd_tok_end - seq.cmd_tok_start
            if cmd_len <= 0 or rel_e >= cmd_len:
                continue
            s_logits = span_logits_row[seq.cmd_tok_start : seq.cmd_tok_end, 0].detach().float()
            e_logits = span_logits_row[seq.cmd_tok_start : seq.cmd_tok_end, 1].detach().float()
            log_ps = F.log_softmax(s_logits, dim=0)
            log_pe = F.log_softmax(e_logits, dim=0)
            nll_sum += float((0.5 * (-log_ps[rel_s] - log_pe[rel_e])).item())
            n_decisions += 1
        else:
            raw = targets.get(sl.name, 0.0)
            y_val = 1.0 if raw is True else 0.0 if raw is False else float(raw)
            noul_indices.append(sl.start)
            noul_ys.append(y_val)

    if noul_indices:
        noul_logits = logits_f[noul_indices, NOUL_CHANNEL]
        ys = torch.tensor(noul_ys, dtype=torch.float32, device=dev)
        bce = F.binary_cross_entropy_with_logits(noul_logits, ys, reduction='sum')
        nll_sum += float(bce.item())
        n_decisions += len(noul_indices)

    return nll_sum, n_decisions


@torch.no_grad()
def collect_set_state_calibration(
    logits_row: torch.Tensor,
    seq: ActionPackedSequence,
    targets: Mapping[str, Any],
    tracker: CalibrationTracker,
    *,
    span_logits_row: torch.Tensor | None = None,
    mask_inactive_timer: bool = True,
) -> dict[str, tuple[float, int]]:
    """Record per-decision logits into `tracker` and return `(nll_sum, count)` broken out by head (`choice`/`noul`/`span`)."""
    logits_np = logits_row.detach().cpu().float().numpy()
    span_np = span_logits_row.detach().cpu().float().numpy() if span_logits_row is not None else None
    skipped = inactive_timer_slots([sl.name for sl in seq.slices], targets) if mask_inactive_timer else frozenset()

    choice_nll = noul_nll = span_nll = 0.0
    choice_cnt = noul_cnt = span_cnt = 0

    for sl in seq.slices:
        if sl.q_type == 'choice':
            if sl.name in skipped or sl.name not in targets or not sl.option_names:
                continue
            label = str(targets[sl.name])
            if label not in sl.option_names:
                continue
            opt_idx = sl.option_names.index(label)
            q_logits = logits_np[sl.start : sl.end, CHOICE_CHANNEL]
            choice_nll += tracker.add_categorical_logits(q_logits, opt_idx)
            choice_cnt += 1
        elif sl.q_type == 'span':
            if span_np is None or sl.name not in targets:
                continue
            raw_span = targets.get(sl.name)
            if not isinstance(raw_span, str) or not raw_span.strip():
                continue
            if not targets.get(f'include_{sl.name}', True):
                continue
            aligned = align_span_target(seq, raw_span)
            if aligned is None:
                continue
            rel_s, rel_e = aligned
            cmd_len = seq.cmd_tok_end - seq.cmd_tok_start
            if cmd_len <= 0 or rel_e >= cmd_len:
                continue
            s_logits = span_np[seq.cmd_tok_start : seq.cmd_tok_end, 0]
            e_logits = span_np[seq.cmd_tok_start : seq.cmd_tok_end, 1]
            # Weight start and end boundaries 0.5 each so one span equals one decision in total NLL.
            ls = tracker.add_categorical_logits(s_logits, rel_s, weight=0.5)
            le = tracker.add_categorical_logits(e_logits, rel_e, weight=0.5)
            span_nll += 0.5 * (ls + le)
            span_cnt += 1
        else:
            raw = targets.get(sl.name, 0.0)
            y_val = 1.0 if raw is True else 0.0 if raw is False else float(raw)
            noul_nll += tracker.add_binary_logit(float(logits_np[sl.start, NOUL_CHANNEL]), y_val)
            noul_cnt += 1

    return {
        'choice': (choice_nll, choice_cnt),
        'noul': (noul_nll, noul_cnt),
        'span': (span_nll, span_cnt),
    }


class ReadoutSelectorStudent(nn.Module):
    """Dedicated single-channel noul-only cross-encoder `ReadoutSelector` (`logits[B, M]`) for `speak_state`."""

    name = 'readout-selector-pt'

    def __init__(
        self,
        base: str = DEFAULT_SPEAK_BACKBONE,
        max_tokens: int = AGENTIC_MAX_TOKENS,
        dropout: float = 0.12,
        context_mode: str = DEFAULT_CONTEXT_MODE,
        *,
        arch_version: int = DEFAULT_SPEAK_ARCH_VERSION,
        backbone_dropout: float = 0.12,
    ) -> None:
        super().__init__()
        self.base = base
        self.model = base
        self.max_tokens = int(max_tokens)
        self.context_mode = normalize_context_mode(context_mode)
        self.arch_version = int(arch_version)

        self.tokenizer = AutoTokenizer.from_pretrained(base)
        old_vocab = len(self.tokenizer)
        self.tokenizer.add_special_tokens({'additional_special_tokens': list(SPEAK_STATE_SPECIAL_TOKENS)})
        self.encoder = _load_encoder(base, backbone_dropout=backbone_dropout if self.arch_version >= 2 else 0.0)
        self.encoder.resize_token_embeddings(len(self.tokenizer))
        if self.arch_version >= 2:
            _init_special_token_embeddings(self.encoder, self.tokenizer, SPEAK_STATE_SPECIAL_TOKENS, old_vocab)

        h = int(self.encoder.config.hidden_size)
        self.pre_norm: nn.LayerNorm | None = nn.LayerNorm(h) if self.arch_version >= 2 else None
        # Cross-attention lets each speak_* marker attend directly to relevant Q:/G: context tokens (same 4 ONNX inputs).
        self.ctx_attn: _MarkerContextCrossAttention | None = (
            _MarkerContextCrossAttention(h, num_heads=4, dropout=dropout) if self.arch_version >= 4 else None
        )
        # Single-channel noul head over [h_m, h_c, h_m * h_c] -> scalar logit per speak_* marker.
        self.head = nn.Sequential(
            nn.Linear(3 * h, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h, 1),
        )

        cls_id, sep_id, pad_id = _special_base_ids(self.tokenizer)
        self.special_ids: dict[str, int] = {
            'cls_id': cls_id,
            'sep_id': sep_id,
            'pad_id': pad_id,
            'noul_id': int(self.tokenizer.convert_tokens_to_ids('<<NOUL>>')),
        }
        self._tok_cache: OrderedDict[str, list[int]] = OrderedDict()

    def encode_text(self, text: str) -> list[int]:
        ids = self._tok_cache.get(text)
        if ids is None:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            _lru_cache_set(self._tok_cache, text, ids, _TOK_CACHE_LIMIT)
        return ids

    def pack(self, context: str, questions: JsonChoices) -> list[SpeakPackedSequence]:
        """Pack one noul-only `speak_state` query using command-pinned truncation."""
        return pack_speak_state_query(
            context,
            questions,
            self.encode_text,
            self.special_ids,
            max_tokens=self.max_tokens,
            context_mode=self.context_mode,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        ctx_mask: torch.Tensor,
        marker_pos: torch.Tensor,
    ) -> torch.Tensor:
        """Compute `(B, M)` scalar noul logits for all `<<NOUL>>` markers in one pass."""
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.pre_norm is not None:
            hidden = self.pre_norm(hidden)
        idx_m = marker_pos.unsqueeze(-1).expand(-1, -1, hidden.size(-1))
        h_m = torch.gather(hidden, 1, idx_m)
        if self.ctx_attn is not None:
            h_c = self.ctx_attn(h_m, hidden, ctx_mask)
        else:
            w = ctx_mask.to(hidden.dtype).unsqueeze(-1)
            h_ctx = (hidden * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
            h_c = h_ctx.unsqueeze(1).expand_as(h_m)
        feat = torch.cat([h_m, h_c, h_m * h_c], dim=-1)
        return self.head(feat).squeeze(-1)

    @torch.inference_mode()
    def predict(
        self,
        context: str,
        questions: JsonChoices,
        batch_size: int = 8,
    ) -> ReadoutSelectorPrediction:
        """Implement `ReadoutSelectorProtocol` directly on PyTorch so `AgenticEnv` runs live rollouts."""
        from nano_voice_agent.runtime.types import SystemOneResponse

        seqs = self.pack(context, questions)
        if not seqs:
            return ReadoutSelectorPrediction(response=SystemOneResponse())

        dev = next(self.parameters()).device
        pad_id = self.special_ids['pad_id']

        merged = SystemOneResponse()
        non_empty = [s for s in seqs if s.marker_pos]
        for start in range(0, len(non_empty), batch_size):
            chunk = non_empty[start : start + batch_size]
            feed_np = collate_speak_packed_numpy(chunk, pad_id)
            feed = {k: torch.from_numpy(v).to(dev) for k, v in feed_np.items()}
            with _predict_autocast(dev):
                logits = self(**feed).detach().cpu().float().numpy()
            decoded = decode_speak_to_response(chunk, logits)
            for name, ans in decoded:
                merged[name] = ans
        return ReadoutSelectorPrediction(response=merged)


def speak_state_sequence_loss_and_nll(
    logits_row: torch.Tensor,
    seq: SpeakPackedSequence,
    targets: Mapping[str, Any],
    *,
    gamma_neg: float = 0.5,
    clip: float = 0.0,
    label_smoothing: float = 0.02,
) -> tuple[torch.Tensor | None, torch.Tensor | None, int]:
    """Compute `(loss, unweighted_nll_sum_tensor, n_markers)` in one pass with zero GPU-to-CPU syncs."""
    if not seq.question_names:
        return None, None, 0
    dev = logits_row.device
    n = len(seq.question_names)
    logits_f = logits_row[:n].float()
    raw_ys = torch.tensor(
        [
            1.0 if targets.get(name, 0.0) is True else 0.0 if targets.get(name, 0.0) is False else float(targets.get(name, 0.0))
            for name in seq.question_names
        ],
        dtype=torch.float32,
        device=dev,
    )
    nll_sum = F.binary_cross_entropy_with_logits(logits_f.detach(), raw_ys, reduction='sum')
    # Apply mild symmetric label smoothing so small-data binary logits stay calibrated and avoid extreme overconfidence.
    eps = max(0.0, min(0.25, float(label_smoothing)))
    ys = raw_ys * (1.0 - eps) + 0.5 * eps if eps > 0.0 else raw_ys
    loss = 2.0 * _asymmetric_noul_loss(logits_f, ys, gamma_neg=gamma_neg, clip=clip, pos_weight=1.0)
    return loss, nll_sum, n


def speak_state_sequence_loss(
    logits_row: torch.Tensor,
    seq: SpeakPackedSequence,
    targets: Mapping[str, Any],
    *,
    gamma_neg: float = 0.5,
    clip: float = 0.0,
    label_smoothing: float = 0.02,
) -> torch.Tensor | None:
    """Compute calibrated soft-label binary loss across all `speak_*` markers in one packed sequence."""
    loss, _, _ = speak_state_sequence_loss_and_nll(
        logits_row,
        seq,
        targets,
        gamma_neg=gamma_neg,
        clip=clip,
        label_smoothing=label_smoothing,
    )
    return loss


@torch.no_grad()
def speak_state_sequence_nll(
    logits_row: torch.Tensor,
    seq: SpeakPackedSequence,
    targets: Mapping[str, Any],
) -> tuple[float, int]:
    """Compute exact unweighted per-marker binary NLL sum and marker count for `speak_state` perplexity."""
    if not seq.question_names:
        return 0.0, 0
    dev = logits_row.device
    n = len(seq.question_names)
    logits_f = logits_row[:n].detach().float()
    ys = torch.tensor(
        [
            1.0 if targets.get(name, 0.0) is True else 0.0 if targets.get(name, 0.0) is False else float(targets.get(name, 0.0))
            for name in seq.question_names
        ],
        dtype=torch.float32,
        device=dev,
    )
    bce = F.binary_cross_entropy_with_logits(logits_f, ys, reduction='sum')
    return float(bce.item()), n


@torch.no_grad()
def collect_speak_state_calibration(
    logits_row: torch.Tensor,
    seq: SpeakPackedSequence,
    targets: Mapping[str, Any],
    tracker: CalibrationTracker,
) -> tuple[float, int]:
    """Record per-marker binary logits into `tracker` and return `(nll_sum, marker_count)`."""
    if not seq.question_names:
        return 0.0, 0
    n = len(seq.question_names)
    logits_np = logits_row[:n].detach().cpu().float().numpy()
    nll_sum = 0.0
    for idx, name in enumerate(seq.question_names):
        raw = targets.get(name, 0.0)
        y_val = 1.0 if raw is True else 0.0 if raw is False else float(raw)
        nll_sum += tracker.add_binary_logit(float(logits_np[idx]), y_val)
    return nll_sum, n


# Backwards-compatible aliases for pre-Scheme-1 callers.
JointStepperStudent = StepPlannerStudent
SetStateStudent = ParamSelectorStudent
SpeakStateStudent = ReadoutSelectorStudent
