"""PyTorch student models, losses, and live `CascadeEnv` adapters for the 3-Stage Cascade.

Provides:
- `EntitySelectorStudent`: 32M bi-encoder (`pre_norm`, `[cls, mean, last]` pooling, dual 256-d GELU projections)
- `EntityRerankerStudent`: 32M top-K cross-encoder reranker (`<<CAND>>`/`<<NONE>>`, `pre_norm`, 4-head cross-attn)
- `CascadeEntityPairAdapter`: PyTorch `EntitySelectorProtocol` adapter combining bi-encoder + optional reranker
- `ActionSelectorStudent`: 32M `ParamSelectorStudent` arch-v3 subclass adding `is_status_query` + `predict_batch()`
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from nano_voice_agent.contract.contract import NONE_ENTITY_TEXT, select_entities_from_probs
from nano_voice_agent.entities.entity import JsonChoices
from nano_voice_agent.runtime.agentic.set_state import decode_span_answers
from nano_voice_agent.runtime.agentic.types import format_agentic_entity_texts
from nano_voice_agent.runtime.cascade.entity import pack_reranker_sequence
from nano_voice_agent.runtime.cascade.types import (
    CASCADE_ACTION_BACKBONE,
    CASCADE_ACTION_MAX_TOKENS,
    CASCADE_CONTEXT_MODE,
    CASCADE_ENTITY_BACKBONE,
    CASCADE_ENTITY_DIM,
    CASCADE_ENTITY_MAX_TOKENS,
    CASCADE_MAX_SELECTED,
    CASCADE_NONE_ENTITY_ID,
    CASCADE_RERANKER_MAX_TOKENS,
    CASCADE_RERANKER_TOP_K,
    DEFAULT_ENTITY_THRESHOLD,
    DEFAULT_NONE_THRESHOLD,
    DEFAULT_STATUS_QUERY_THRESHOLD,
    RERANKER_SPECIAL_TOKENS,
    STATUS_QUERY_QUESTION_NAME,
    STATUS_QUERY_QUESTION_TEXT,
    ActionPrediction,
    EntitySelection,
    ensure_status_query_question,
)
from nano_voice_agent.runtime.openvino_runner import left_truncate_encode
from nano_voice_agent.runtime.trigger.action_packing import (
    ActionPackedSequence,
    collate_action_packed_numpy,
    decode_action_to_response,
)
from nano_voice_agent.runtime.types import ChoiceAnswer, SystemOneResponse
from nano_voice_agent.training.agentic.students import (
    DEFAULT_ARCH_VERSION,
    ParamSelectorStudent,
    _MarkerContextCrossAttention,
    _asymmetric_noul_loss,
    _init_special_token_embeddings,
    _load_encoder,
    _lru_cache_set,
    _predict_autocast,
    _special_base_ids,
)

CASCADE_ENTITY_ARCH_VERSION = 2
CASCADE_RERANKER_ARCH_VERSION = 2
_TOK_CACHE_LIMIT = 65536


def _init_reranker_special_tokens(
    encoder: nn.Module,
    tokenizer,
    old_vocab_size: int,
) -> None:
    """Initialize `<<CAND>>` and `<<NONE>>` embeddings near base-vocab norm using semantic anchors."""
    emb = encoder.get_input_embeddings()
    if emb is None or not hasattr(emb, 'weight'):
        return
    weight = emb.weight.data
    base_rows = weight[:old_vocab_size]
    if base_rows.numel() == 0:
        return
    target_norm = float(base_rows.norm(dim=-1).mean().item())
    anchors = {'<<CAND>>': ':', '<<NONE>>': '!'}
    gen = torch.Generator(device='cpu').manual_seed(2026)
    with torch.no_grad():
        for tok in RERANKER_SPECIAL_TOKENS:
            tid = int(tokenizer.convert_tokens_to_ids(tok))
            if tid < old_vocab_size or tid >= weight.shape[0]:
                continue
            anchor_ids = tokenizer.encode(anchors.get(tok, ':'), add_special_tokens=False)
            if anchor_ids and anchor_ids[0] < old_vocab_size:
                vec = weight[anchor_ids[0]].detach().clone()
            else:
                vec = base_rows.mean(dim=0).detach().clone()
            noise = torch.randn(vec.shape, generator=gen, dtype=vec.dtype).to(vec.device) * (
                0.08 * target_norm / math.sqrt(vec.numel())
            )
            vec = vec + noise
            vnorm = float(vec.norm().item())
            if vnorm > 1e-6:
                vec = vec * (target_norm / vnorm)
            weight[tid].copy_(vec)


class EntitySelectorStudent(nn.Module):
    """32M bi-encoder retrieving exact-house entities with `pre_norm`, `[cls, mean, last]` pooling, and dual projections."""

    name = 'cascade-entity-pt'

    def __init__(
        self,
        base: str = CASCADE_ENTITY_BACKBONE,
        *,
        entity_dim: int = CASCADE_ENTITY_DIM,
        max_tokens: int = CASCADE_ENTITY_MAX_TOKENS,
        dropout: float = 0.1,
        backbone_dropout: float = 0.07,
        init_logit_scale: float = 15.0,
        init_bce_bias: float = 8.0,
        arch_version: int = CASCADE_ENTITY_ARCH_VERSION,
    ) -> None:
        super().__init__()
        self.base = base
        self.model = base
        self.entity_dim = int(entity_dim)
        self.max_tokens = int(max_tokens)
        self.arch_version = int(arch_version)

        self.tokenizer = AutoTokenizer.from_pretrained(base)
        self.encoder = _load_encoder(base, backbone_dropout=backbone_dropout)
        h = int(self.encoder.config.hidden_size)
        self.pre_norm = nn.LayerNorm(h)

        # Dual 2-layer GELU projections map 3H pooled representation into L2-normalized 256-d query/key spaces.
        self.query_proj = nn.Sequential(
            nn.Linear(3 * h, self.entity_dim),
            nn.LayerNorm(self.entity_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.entity_dim, self.entity_dim),
        )
        self.key_proj = nn.Sequential(
            nn.Linear(3 * h, self.entity_dim),
            nn.LayerNorm(self.entity_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.entity_dim, self.entity_dim),
        )
        self.log_logit_scale = nn.Parameter(torch.tensor(math.log(float(init_logit_scale)), dtype=torch.float32))
        self.bce_bias = nn.Parameter(torch.tensor(float(init_bce_bias), dtype=torch.float32))

        cls_id, sep_id, pad_id = _special_base_ids(self.tokenizer)
        self.special_ids: dict[str, int] = {'cls_id': cls_id, 'sep_id': sep_id, 'pad_id': pad_id}
        self._tok_cache: OrderedDict[str, list[int]] = OrderedDict()

    @property
    def logit_scale_value(self) -> float:
        return float(self.log_logit_scale.detach().clamp(math.log(1.0), math.log(50.0)).exp().item())

    def encode_text(self, text: str) -> list[int]:
        ids = self._tok_cache.get(text)
        if ids is None:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            _lru_cache_set(self._tok_cache, text, ids, _TOK_CACHE_LIMIT)
        return ids

    def _pool(self, hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Pool `[h_cls, h_mean, h_last]` using purely ONNX/NPU-safe tensor ops."""
        h = self.pre_norm(hidden)
        h_cls = h[:, 0, :]
        w = attention_mask.to(h.dtype).unsqueeze(-1)
        h_mean = (h * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
        last_idx = (attention_mask.sum(dim=1) - 1).clamp(min=0)
        idx = last_idx.view(-1, 1, 1).expand(-1, 1, h.size(-1))
        h_last = torch.gather(h, 1, idx).squeeze(1)
        return torch.cat([h_cls, h_mean, h_last], dim=-1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return L2-normalized `(query_emb[B, D], key_emb[B, D])` matching the runtime ONNX graph."""
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        pooled = self._pool(hidden, attention_mask)
        q_emb = F.normalize(self.query_proj(pooled), p=2, dim=-1, eps=1e-6)
        k_emb = F.normalize(self.key_proj(pooled), p=2, dim=-1, eps=1e-6)
        return q_emb, k_emb

    def pack_texts(self, texts: Sequence[str]) -> dict[str, torch.Tensor]:
        """Encode a batch of queries or entity descriptors using exact runtime left-truncation rules."""
        feed_np = left_truncate_encode(
            texts,
            self.encode_text,
            max_tokens=self.max_tokens,
            cls_id=self.special_ids['cls_id'],
            sep_id=self.special_ids['sep_id'],
            pad_id=self.special_ids['pad_id'],
        )
        return {k: torch.from_numpy(v) for k, v in feed_np.items()}


def bi_encoder_entity_loss(
    query_emb: torch.Tensor,
    key_bank: torch.Tensor,
    target_mask: torch.Tensor,
    log_logit_scale: torch.Tensor,
    bce_bias: torch.Tensor,
    *,
    hard_neg_k: int = 8,
    bce_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute multi-positive SupCon InfoNCE + hard-negative-balanced BCE over the full catalog bank."""
    scale = log_logit_scale.float().clamp(math.log(1.0), math.log(50.0)).exp()
    sim = torch.matmul(query_emb.float(), key_bank.float().t()) * scale  # [B, C]
    pos_mask = target_mask.bool()
    neg_mask = ~pos_mask

    # 1. Multi-positive InfoNCE: each positive competes against all negatives (never other positives).
    neg_logits = sim.masked_fill(~neg_mask, float('-inf'))
    log_sum_neg = torch.logsumexp(neg_logits, dim=1, keepdim=True)  # [B, 1]
    # For each positive p: -log(exp(s_p) / (exp(s_p) + sum_n exp(s_n))) = softplus(log_sum_neg - s_p).
    pos_losses = F.softplus(log_sum_neg - sim) * pos_mask.float()
    pos_counts = pos_mask.float().sum(dim=1).clamp_min(1.0)
    infonce = (pos_losses.sum(dim=1) / pos_counts).mean()

    # 2. Hard-negative-balanced BCE on `(sim - bce_bias)` for sharp multi-entity probability calibration.
    bce_logits = sim - bce_bias.float()
    raw_bce = F.binary_cross_entropy_with_logits(bce_logits, pos_mask.float(), reduction='none')
    pos_bce = (raw_bce * pos_mask.float()).sum(dim=1) / pos_counts

    k = min(int(hard_neg_k), max(1, sim.size(1) - 1))
    neg_scores = sim.masked_fill(pos_mask, float('-inf'))
    top_neg_idx = neg_scores.topk(k, dim=1).indices
    hard_neg_bce = torch.gather(raw_bce, 1, top_neg_idx).mean(dim=1)
    all_neg_bce = (raw_bce * neg_mask.float()).sum(dim=1) / neg_mask.float().sum(dim=1).clamp_min(1.0)
    bce_loss = (pos_bce + 0.7 * hard_neg_bce + 0.3 * all_neg_bce).mean()

    total = infonce + float(bce_weight) * bce_loss
    return total, bce_logits.detach()


class EntityRerankerStudent(nn.Module):
    """32M top-K cross-encoder reranker scoring `<<CAND>>` entities and `<<NONE>>` jointly."""

    name = 'cascade-entity-reranker-pt'

    def __init__(
        self,
        base: str = CASCADE_ENTITY_BACKBONE,
        *,
        max_tokens: int = CASCADE_RERANKER_MAX_TOKENS,
        dropout: float = 0.1,
        backbone_dropout: float = 0.07,
        arch_version: int = CASCADE_RERANKER_ARCH_VERSION,
    ) -> None:
        super().__init__()
        self.base = base
        self.model = base
        self.max_tokens = int(max_tokens)
        self.arch_version = int(arch_version)

        self.tokenizer = AutoTokenizer.from_pretrained(base)
        old_vocab = len(self.tokenizer)
        self.tokenizer.add_special_tokens({'additional_special_tokens': list(RERANKER_SPECIAL_TOKENS)})
        self.encoder = _load_encoder(base, backbone_dropout=backbone_dropout)
        self.encoder.resize_token_embeddings(len(self.tokenizer))
        _init_reranker_special_tokens(self.encoder, self.tokenizer, old_vocab)

        h = int(self.encoder.config.hidden_size)
        self.pre_norm = nn.LayerNorm(h)
        self.ctx_attn = _MarkerContextCrossAttention(h, num_heads=4, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(4 * h, 2 * h),
            nn.LayerNorm(2 * h),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * h, 1),
        )

        cls_id, sep_id, pad_id = _special_base_ids(self.tokenizer)
        self.special_ids: dict[str, int] = {
            'cls_id': cls_id,
            'sep_id': sep_id,
            'pad_id': pad_id,
            'cand_id': int(self.tokenizer.convert_tokens_to_ids('<<CAND>>')),
            'none_id': int(self.tokenizer.convert_tokens_to_ids('<<NONE>>')),
        }
        self._tok_cache: OrderedDict[str, list[int]] = OrderedDict()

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
        cand_pos: torch.Tensor,
    ) -> torch.Tensor:
        """Compute `(B, K+1)` logits for `[cand_0..cand_{K-1}, none]` matching the runtime ONNX graph."""
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        hidden = self.pre_norm(hidden)
        idx = cand_pos.unsqueeze(-1).expand(-1, -1, hidden.size(-1))
        h_m = torch.gather(hidden, 1, idx)
        h_c = self.ctx_attn(h_m, hidden, ctx_mask)
        feat = torch.cat([h_m, h_c, h_m * h_c, torch.abs(h_m - h_c)], dim=-1)
        return self.head(feat).squeeze(-1)

    def pack(self, context: str, candidate_texts: Sequence[str], none_text: str = NONE_ENTITY_TEXT) -> dict[str, np.ndarray]:
        """Pack one reranker sequence identically to `runtime/cascade/entity.py`."""
        return pack_reranker_sequence(
            context,
            candidate_texts,
            none_text,
            self.encode_text,
            max_tokens=self.max_tokens,
            cls_id=self.special_ids['cls_id'],
            sep_id=self.special_ids['sep_id'],
            cand_id=self.special_ids['cand_id'],
            none_id=self.special_ids['none_id'],
        )


def collate_reranker_batch(
    feeds: Sequence[Mapping[str, np.ndarray]],
    pad_id: int,
) -> dict[str, torch.Tensor]:
    """Collate single-example packed reranker feeds into padded `torch.long` batch tensors."""
    bsz = len(feeds)
    max_len = max(int(f['input_ids'].shape[1]) for f in feeds)
    max_c = max(int(f['cand_pos'].shape[1]) for f in feeds)

    input_ids = np.full((bsz, max_len), pad_id, dtype=np.int64)
    attention_mask = np.zeros((bsz, max_len), dtype=np.int64)
    ctx_mask = np.zeros((bsz, max_len), dtype=np.int64)
    cand_pos = np.zeros((bsz, max_c), dtype=np.int64)
    cand_valid = np.zeros((bsz, max_c), dtype=np.bool_)

    for i, f in enumerate(feeds):
        slen = int(f['input_ids'].shape[1])
        clen = int(f['cand_pos'].shape[1])
        input_ids[i, :slen] = f['input_ids'][0]
        attention_mask[i, :slen] = f['attention_mask'][0]
        ctx_mask[i, :slen] = f['ctx_mask'][0]
        cand_pos[i, :clen] = f['cand_pos'][0]
        cand_valid[i, :clen] = True

    return {
        'input_ids': torch.from_numpy(input_ids),
        'attention_mask': torch.from_numpy(attention_mask),
        'ctx_mask': torch.from_numpy(ctx_mask),
        'cand_pos': torch.from_numpy(cand_pos),
        'cand_valid': torch.from_numpy(cand_valid),
    }


def reranker_batch_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    gamma_neg: float = 1.0,
) -> torch.Tensor:
    """Compute masked ASL/BCE loss across valid `(K+1)` reranker candidate slots."""
    flat_logits = logits.float()[valid_mask]
    flat_targets = targets.float()[valid_mask]
    if flat_logits.numel() == 0:
        return logits.sum() * 0.0
    return _asymmetric_noul_loss(flat_logits, flat_targets, gamma_neg=gamma_neg, gamma_pos=0.0, clip=0.02)


class CascadeEntityPairAdapter:
    """PyTorch `EntitySelectorProtocol` wrapper for live `CascadeEnv` evaluation of checkpoints."""

    name = 'cascade-entity-pt'

    def __init__(
        self,
        bi_encoder: EntitySelectorStudent,
        reranker: EntityRerankerStudent | None = None,
        *,
        top_k: int = CASCADE_RERANKER_TOP_K,
        reranker_weight: float = 0.85,
        entity_threshold: float = DEFAULT_ENTITY_THRESHOLD,
        none_threshold: float = DEFAULT_NONE_THRESHOLD,
        multi_entity_margin: float | None = None,
        max_selected: int = CASCADE_MAX_SELECTED,
    ) -> None:
        self.bi_encoder = bi_encoder
        self.reranker = reranker
        self.model = bi_encoder.base
        self.top_k = int(top_k)
        self.reranker_weight = float(reranker_weight)
        self.entity_threshold = float(entity_threshold)
        self.none_threshold = float(none_threshold)
        self.multi_entity_margin = multi_entity_margin
        self.max_selected = int(max_selected)

        self._entity_ids: list[str] = []
        self._entity_texts: list[str] = []
        self._non_none_indices: list[int] = []
        self._none_index: int | None = None
        self._entity_bank: np.ndarray | None = None

    @torch.inference_mode()
    def index_entities(self, entities: Sequence[Any], area_names: dict[str, str] | None = None) -> None:
        """Encode all exact-house entities plus `none` into L2-normalized bi-encoder keys."""
        ent_list = list(entities)
        formatted = format_agentic_entity_texts(
            [e for e in ent_list if str(e.id) != CASCADE_NONE_ENTITY_ID],
            area_names or {},
            context_mode=CASCADE_CONTEXT_MODE,
        )
        ids: list[str] = []
        texts: list[str] = []
        for ent in ent_list:
            eid = str(ent.id)
            if eid == CASCADE_NONE_ENTITY_ID:
                continue
            ids.append(eid)
            texts.append(formatted.get(eid, getattr(ent, 'friendly_name', eid)))
        ids.append(CASCADE_NONE_ENTITY_ID)
        texts.append(NONE_ENTITY_TEXT)

        dev = next(self.bi_encoder.parameters()).device
        self.bi_encoder.eval()
        feed = {k: v.to(dev) for k, v in self.bi_encoder.pack_texts(texts).items()}
        with _predict_autocast(dev):
            _, keys = self.bi_encoder(**feed)
        bank = keys.detach().cpu().float().numpy().astype(np.float64)
        norms = np.linalg.norm(bank, axis=-1, keepdims=True)
        self._entity_bank = bank / np.clip(norms, 1e-8, None)
        self._entity_ids = ids
        self._entity_texts = texts
        self._non_none_indices = [i for i, eid in enumerate(ids) if eid != CASCADE_NONE_ENTITY_ID]
        self._none_index = len(ids) - 1

    @torch.inference_mode()
    def select(self, context: str, *, top_k: int = CASCADE_RERANKER_TOP_K) -> EntitySelection:
        """Select 0..N exact-house entities via bi-encoder retrieval + optional top-K cross-encoder reranking."""
        if self._entity_bank is None or not self._entity_ids:
            return EntitySelection()

        dev = next(self.bi_encoder.parameters()).device
        self.bi_encoder.eval()
        feed = {k: v.to(dev) for k, v in self.bi_encoder.pack_texts([context]).items()}
        with _predict_autocast(dev):
            q_emb, _ = self.bi_encoder(**feed)
        q_vec = q_emb[0].detach().cpu().float().numpy().astype(np.float64)
        q_vec = q_vec / max(1e-8, float(np.linalg.norm(q_vec)))
        scale = self.bi_encoder.logit_scale_value
        bias = float(self.bi_encoder.bce_bias.detach().item())
        logits = (self._entity_bank @ q_vec) * scale
        bi_probs = 1.0 / (1.0 + np.exp(-np.clip(logits - bias, -40.0, 40.0)))

        if self.reranker is not None and self._non_none_indices:
            k = max(1, min(len(self._non_none_indices), self.top_k))
            top_idx = sorted(self._non_none_indices, key=lambda i: float(logits[i]), reverse=True)[:k]
            cand_ids = [self._entity_ids[i] for i in top_idx]
            cand_texts = [self._entity_texts[i] for i in top_idx]
            r_dev = next(self.reranker.parameters()).device
            self.reranker.eval()
            r_np = self.reranker.pack(context, cand_texts, NONE_ENTITY_TEXT)
            r_feed = {k_name: torch.from_numpy(val).to(r_dev) for k_name, val in r_np.items()}
            with _predict_autocast(r_dev):
                r_logits = self.reranker(**r_feed)[0].detach().cpu().float().numpy()
            rr_probs = 1.0 / (1.0 + np.exp(-np.clip(r_logits, -40.0, 40.0)))
            w = self.reranker_weight
            cand_probs = [
                (eid, float(w * rr_probs[pos] + (1.0 - w) * bi_probs[idx]))
                for pos, (eid, idx) in enumerate(zip(cand_ids, top_idx))
            ]
            bi_none = float(bi_probs[self._none_index]) if self._none_index is not None else 0.0
            none_prob = float(w * rr_probs[len(cand_ids)] + (1.0 - w) * bi_none)
        else:
            cand_probs = [(self._entity_ids[i], float(bi_probs[i])) for i in self._non_none_indices]
            none_prob = float(bi_probs[self._none_index]) if self._none_index is not None else 0.0

        selected = select_entities_from_probs(
            cand_probs,
            none_prob,
            entity_threshold=self.entity_threshold,
            none_threshold=self.none_threshold,
            multi_entity_margin=self.multi_entity_margin,
            max_selected=self.max_selected,
            none_entity_id=CASCADE_NONE_ENTITY_ID,
        )
        all_scored = sorted(
            [*cand_probs, (CASCADE_NONE_ENTITY_ID, float(none_prob))],
            key=lambda item: item[1],
            reverse=True,
        )
        selected_ids = tuple(eid for eid, _ in selected)
        scores = {eid: float(prob) for eid, prob in selected}
        return EntitySelection(
            entity_ids=selected_ids,
            confidence=float(selected[0][1]) if selected else float(none_prob),
            scores=scores,
            top_k=tuple((eid, float(prob)) for eid, prob in all_scored[: max(1, int(top_k), len(selected))]),
        )


class ActionSelectorStudent(ParamSelectorStudent):
    """32M Stage 3 ActionSelector built directly on `ParamSelectorStudent` arch v3 with `is_status_query`."""

    name = 'cascade-action-pt'

    def __init__(
        self,
        base: str = CASCADE_ACTION_BACKBONE,
        *,
        max_tokens: int = CASCADE_ACTION_MAX_TOKENS,
        dropout: float = 0.1,
        compact_choice_labels: bool = True,
        arch_version: int = DEFAULT_ARCH_VERSION,
        backbone_dropout: float = 0.10,
        status_query_threshold: float = DEFAULT_STATUS_QUERY_THRESHOLD,
    ) -> None:
        super().__init__(
            base=base,
            max_tokens=max_tokens,
            dropout=dropout,
            compact_choice_labels=compact_choice_labels,
            context_mode=CASCADE_CONTEXT_MODE,
            arch_version=arch_version,
            backbone_dropout=backbone_dropout,
        )
        self.status_query_threshold = float(status_query_threshold)

    def pack(self, context: str, questions: JsonChoices | Sequence[Mapping[str, Any]]) -> list[ActionPackedSequence]:
        """Pack compressed Stage 3 query with `is_status_query` appended automatically."""
        augmented = ensure_status_query_question(
            questions,
            question_name=STATUS_QUERY_QUESTION_NAME,
            question_text=STATUS_QUERY_QUESTION_TEXT,
        )
        return super().pack(context, augmented)  # type: ignore[arg-type]

    @torch.inference_mode()
    def predict_batch(
        self,
        items: Sequence[tuple[str, Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]], str]],
        batch_size: int = 8,
    ) -> list[ActionPrediction]:
        """Implement `ActionSelectorProtocol.predict_batch()` directly on PyTorch for live `CascadeEnv` rollouts."""
        if not items:
            return []
        dev = next(self.parameters()).device
        pad_id = self.special_ids['pad_id']
        self.eval()

        merged_by_item: list[SystemOneResponse] = []
        flat_work: list[tuple[int, ActionPackedSequence]] = []
        for idx, (context, questions, _domain) in enumerate(items):
            seqs = self.pack(context, questions)
            merged = SystemOneResponse()
            merged_by_item.append(merged)
            for seq in seqs:
                for name in seq.empty_choice_names:
                    merged[name] = ChoiceAnswer([])
                if seq.marker_pos or any(sl.q_type == 'span' for sl in seq.slices):
                    flat_work.append((idx, seq))

        for start in range(0, len(flat_work), batch_size):
            chunk_pairs = flat_work[start : start + batch_size]
            chunk_seqs = [seq for _, seq in chunk_pairs]
            feed_np = collate_action_packed_numpy(chunk_seqs, pad_id)
            feed = {k: torch.from_numpy(v).to(dev) for k, v in feed_np.items()}
            with _predict_autocast(dev):
                out = self(**feed)
            if isinstance(out, tuple):
                logits_np = out[0].detach().cpu().float().numpy()
                span_np = out[1].detach().cpu().float().numpy()
            else:
                logits_np = out.detach().cpu().float().numpy()
                span_np = None

            for row_i, (item_idx, seq) in enumerate(chunk_pairs):
                target_merged = merged_by_item[item_idx]
                for name, ans in decode_action_to_response([seq], logits_np[row_i : row_i + 1]):
                    target_merged[name] = ans
                if span_np is not None:
                    for name, ans in decode_span_answers([seq], span_np[row_i : row_i + 1]).items():
                        target_merged[name] = ans

        results: list[ActionPrediction] = []
        for merged in merged_by_item:
            sq_ans = merged.noul_answers.get(STATUS_QUERY_QUESTION_NAME)
            sq_conf = float(sq_ans.noul) if sq_ans is not None else 0.0
            results.append(
                ActionPrediction(
                    response=merged,
                    is_status_query=sq_conf >= self.status_query_threshold,
                    status_query_confidence=sq_conf,
                )
            )
        return results

    @torch.inference_mode()
    def predict(
        self,
        context: str,
        questions: JsonChoices,
        *,
        entity_domain: str = '',
    ) -> ActionPrediction:
        """Implement `ActionSelectorProtocol.predict()` directly on PyTorch."""
        return self.predict_batch([(context, questions, entity_domain)])[0]
