"""Model 1 (`TriggerGateStudent`): streaming 5-class trigger gate on `ettin-encoder-17m`."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from nano_voice_agent.runtime.trigger.types import (
    DEFAULT_ACCIDENTAL_STREAM_THRESHOLD,
    DEFAULT_STREAM_THRESHOLD,
    DEFAULT_TURN_END_THRESHOLD,
    GATE_LABELS,
    GATE_TO_ID,
    MIN_ACCIDENTAL_WORDS,
    PIPELINE_BACKBONE,
    TRIGGER_MAX_TOKENS,
)

TRIGGER_BASE = PIPELINE_BACKBONE


def _left_truncate_ids(token_ids: list[int], content_budget: int) -> list[int]:
    """Keep the newest `content_budget` tokens so the latest spoken words stay intact."""
    if len(token_ids) <= content_budget:
        return token_ids
    return token_ids[-content_budget:]


class TriggerGateStudent(nn.Module):
    """Dedicated Ettin-17M encoder predicting 5-class streaming trigger gate logits."""

    def __init__(
        self,
        base: str = TRIGGER_BASE,
        max_tokens: int = TRIGGER_MAX_TOKENS,
        *,
        dropout: float = 0.1,
        backbone_dropout: float = 0.1,
    ):
        super().__init__()
        self.base = base
        self.max_tokens = int(max_tokens)
        self.tokenizer = AutoTokenizer.from_pretrained(base)

        # Load backbone config with reference_compile disabled and calibrated dropout (Ettin ships with 0.0).
        cfg = AutoConfig.from_pretrained(base)
        if hasattr(cfg, 'reference_compile'):
            cfg.reference_compile = False
        if backbone_dropout > 0.0:
            for attr in ('attention_dropout', 'mlp_dropout'):
                if hasattr(cfg, attr) and float(getattr(cfg, attr) or 0.0) == 0.0:
                    setattr(cfg, attr, float(backbone_dropout))
            if hasattr(cfg, 'embedding_dropout') and float(getattr(cfg, 'embedding_dropout') or 0.0) == 0.0:
                cfg.embedding_dropout = float(backbone_dropout) * 0.5
        self.backbone = AutoModel.from_pretrained(base, config=cfg)
        hidden_size = int(self.backbone.config.hidden_size)
        pooled_dim = 3 * hidden_size

        # Build 3H -> 5 trigger classification head over [h_cls, h_mean, h_last].
        self.head = nn.Module()
        self.head.pool_norm = nn.LayerNorm(pooled_dim)
        self.head.dropout = nn.Dropout(dropout)
        self.head.gate = nn.Linear(pooled_dim, len(GATE_LABELS))

    @property
    def special_ids(self) -> dict[str, int]:
        """Return tokenizer CLS, SEP, and PAD token IDs."""
        cls_id = self.tokenizer.cls_token_id
        sep_id = self.tokenizer.sep_token_id
        pad_id = self.tokenizer.pad_token_id
        if cls_id is None or sep_id is None or pad_id is None:
            raise ValueError('Tokenizer must define cls_token_id, sep_token_id, and pad_token_id')
        return {'cls_id': int(cls_id), 'sep_id': int(sep_id), 'pad_id': int(pad_id)}

    def encode_texts(self, texts: Sequence[str]) -> list[list[int]]:
        """Tokenize strings as `[CLS] + left_truncated_tokens + [SEP]` within `max_tokens`."""
        ids = self.special_ids
        cls_id, sep_id = ids['cls_id'], ids['sep_id']
        budget = max(1, self.max_tokens - 2)
        out: list[list[int]] = []
        for text in texts:
            body = _left_truncate_ids(self.tokenizer.encode(text, add_special_tokens=False), budget)
            out.append([cls_id, *body, sep_id])
        return out

    def collate_ids(self, seqs: Sequence[Sequence[int]]) -> dict[str, torch.Tensor]:
        """Pad pre-tokenized token ID lists into `(input_ids, attention_mask)` tensors."""
        pad_id = self.special_ids['pad_id']
        max_len = max((len(s) for s in seqs), default=2)
        bsz = len(seqs)
        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        for i, seq in enumerate(seqs):
            n = len(seq)
            if n:
                input_ids[i, :n] = torch.tensor(seq, dtype=torch.long)
                attention_mask[i, :n] = 1
        return {'input_ids': input_ids, 'attention_mask': attention_mask}

    def collate_texts(self, texts: Sequence[str]) -> dict[str, torch.Tensor]:
        """Tokenize and pad raw strings into a model-ready batch dictionary."""
        return self.collate_ids(self.encode_texts(texts))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Encode inputs, pool `[h_cls, h_mean, h_last]` via ONNX-safe `gather`, and return `(B, 5)` logits."""
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

        # Compute CLS, masked mean, and final active-token representations.
        h_cls = hidden[:, 0, :]
        mask_f = attention_mask.unsqueeze(-1).to(hidden.dtype)
        h_mean = (hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        last_idx = attention_mask.sum(dim=1).clamp(min=1) - 1
        gather_idx = last_idx.unsqueeze(1).unsqueeze(2).expand(-1, 1, hidden.size(-1))
        h_last = torch.gather(hidden, 1, gather_idx).squeeze(1)

        pooled = torch.cat([h_cls, h_mean, h_last], dim=-1)
        return self.head.gate(self.head.dropout(self.head.pool_norm(pooled)))
