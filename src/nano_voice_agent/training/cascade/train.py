"""ROCm BF16 trainer for the 3-Stage Cascade (32M Entity bi-encoder + 32M Reranker + 32M ActionSelector + shared ReadoutSelector)."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import copy
import gc
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from nano_voice_agent.contract.contract import NONE_ENTITY_TEXT, select_entities_from_probs
from nano_voice_agent.runtime.agentic.set_state import decode_span_answers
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
    DEFAULT_STATUS_QUERY_THRESHOLD,
    STATUS_QUERY_QUESTION_NAME,
    STATUS_QUERY_QUESTION_TEXT,
)
from nano_voice_agent.runtime.trigger.action_packing import (
    CHOICE_CHANNEL,
    NOUL_CHANNEL,
    collate_action_packed_numpy,
    decode_action_to_response,
)
from nano_voice_agent.training.agentic.students import (
    DEFAULT_ARCH_VERSION,
    DEFAULT_SPEAK_BACKBONE,
    DEFAULT_SPEAK_ARCH_VERSION,
    ReadoutSelectorStudent,
    inactive_timer_slots,
    set_state_sequence_loss_and_nll,
)
from nano_voice_agent.training.agentic.train import (
    _ModelEMA,
    _autocast,
    _make_optimizer,
    _resolve_device,
    _safe_ppl,
    _seed_all,
    _wsd_schedule,
    train_speak_state_sft,
)
from nano_voice_agent.training.cascade.data import (
    CascadeActionExample,
    CascadeDatasetBundle,
    CascadeEntityExample,
    augment_speak_examples_with_answer_negatives,
    load_or_build_cascade_bundle,
    summarize_cascade_bundle,
)
from nano_voice_agent.training.cascade.models import (
    CASCADE_ENTITY_ARCH_VERSION,
    CASCADE_RERANKER_ARCH_VERSION,
    ActionSelectorStudent,
    EntityRerankerStudent,
    EntitySelectorStudent,
    bi_encoder_entity_loss,
    collate_reranker_batch,
    reranker_batch_loss,
)


def _normalize_span(text: str) -> str:
    return ' '.join((text or '').strip().lower().split())


def _ordered_catalog_bank(entity_texts: dict[str, str]) -> tuple[list[str], list[str]]:
    """Return canonical `(ids, texts)` with all house entities followed by `none`."""
    ids = [eid for eid in entity_texts if eid != CASCADE_NONE_ENTITY_ID]
    texts = [entity_texts[eid] for eid in ids]
    ids.append(CASCADE_NONE_ENTITY_ID)
    texts.append(NONE_ENTITY_TEXT)
    return ids, texts


def _sweep_entity_thresholds(
    examples: Sequence[CascadeEntityExample],
    cand_probs_list: Sequence[list[tuple[str, float]]],
    none_probs: Sequence[float],
    *,
    max_selected: int = CASCADE_MAX_SELECTED,
) -> dict[str, Any]:
    """Grid-search `(entity_threshold, none_threshold, multi_entity_margin)` for peak exact-set match."""
    best_acc = -1.0
    best_cfg: dict[str, Any] = {
        'entity_threshold': 0.50,
        'none_threshold': 0.50,
        'multi_entity_margin': None,
        'max_selected': int(max_selected),
    }
    if not examples:
        return best_cfg

    targets = [set(ex.target_entity_ids) for ex in examples]
    for eth in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65):
        for nth in (0.40, 0.50, 0.60, 0.70):
            for margin in (None, 0.15, 0.25, 0.35):
                exact = 0
                for target_set, cprobs, nprob in zip(targets, cand_probs_list, none_probs):
                    sel = select_entities_from_probs(
                        cprobs,
                        nprob,
                        entity_threshold=eth,
                        none_threshold=nth,
                        multi_entity_margin=margin,
                        max_selected=max_selected,
                        none_entity_id=CASCADE_NONE_ENTITY_ID,
                    )
                    if {eid for eid, _ in sel} == target_set:
                        exact += 1
                acc = exact / len(examples)
                if acc > best_acc:
                    best_acc = acc
                    best_cfg = {
                        'entity_threshold': float(eth),
                        'none_threshold': float(nth),
                        'multi_entity_margin': margin,
                        'max_selected': int(max_selected),
                        'exact_set_acc': round(acc, 5),
                    }
    return best_cfg


@torch.inference_mode()
def _score_bi_encoder_split(
    model: EntitySelectorStudent,
    examples: Sequence[CascadeEntityExample],
    catalog_ids: Sequence[str],
    catalog_texts: Sequence[str],
    device: torch.device,
    *,
    batch_size: int = 128,
    top_k: int = CASCADE_RERANKER_TOP_K,
) -> dict[str, Any]:
    """Encode full catalog + split queries and compute recall@K, top1, and calibrated probabilities."""
    model.eval()
    bank_feed = {k: v.to(device) for k, v in model.pack_texts(catalog_texts).items()}
    with _autocast(device):
        _, bank_keys = model(**bank_feed)
    bank = bank_keys.float().cpu().numpy()
    scale = model.logit_scale_value
    bias = float(model.bce_bias.detach().item())

    non_none_idx = [i for i, eid in enumerate(catalog_ids) if eid != CASCADE_NONE_ENTITY_ID]
    none_idx = catalog_ids.index(CASCADE_NONE_ENTITY_ID)

    all_logits: list[np.ndarray] = []
    for start in range(0, len(examples), batch_size):
        chunk = [ex.context for ex in examples[start : start + batch_size]]
        q_feed = {k: v.to(device) for k, v in model.pack_texts(chunk).items()}
        with _autocast(device):
            q_emb, _ = model(**q_feed)
        logits = (q_emb.float().cpu().numpy() @ bank.T) * scale
        all_logits.append(logits)

    logit_mat = np.concatenate(all_logits, axis=0) if all_logits else np.zeros((0, len(catalog_ids)), dtype=np.float32)
    probs_mat = 1.0 / (1.0 + np.exp(-np.clip(logit_mat - bias, -40.0, 40.0)))

    cand_probs_list: list[list[tuple[str, float]]] = []
    none_probs: list[float] = []
    top_k_indices: list[list[int]] = []
    recall_hits = 0
    exact_05 = 0

    for row_i, ex in enumerate(examples):
        row_logits = logit_mat[row_i]
        row_probs = probs_mat[row_i]
        cprobs = [(catalog_ids[i], float(row_probs[i])) for i in non_none_idx]
        nprob = float(row_probs[none_idx])
        cand_probs_list.append(cprobs)
        none_probs.append(nprob)

        ranked = sorted(non_none_idx, key=lambda idx: float(row_logits[idx]), reverse=True)[:top_k]
        top_k_indices.append(ranked)
        ranked_ids = {catalog_ids[idx] for idx in ranked}
        target_set = set(ex.target_entity_ids)
        if target_set.issubset(ranked_ids):
            recall_hits += 1

        sel = select_entities_from_probs(
            cprobs,
            nprob,
            entity_threshold=0.50,
            none_threshold=0.50,
            max_selected=CASCADE_MAX_SELECTED,
            none_entity_id=CASCADE_NONE_ENTITY_ID,
        )
        if {eid for eid, _ in sel} == target_set:
            exact_05 += 1

    n = max(1, len(examples))
    return {
        'recall_at_k': recall_hits / n,
        'exact_at_05': exact_05 / n,
        'cand_probs_list': cand_probs_list,
        'none_probs': none_probs,
        'probs_mat': probs_mat,
        'top_k_indices': top_k_indices,
    }


def train_entity_selector(
    train_examples: Sequence[CascadeEntityExample],
    val_examples: Sequence[CascadeEntityExample],
    entity_texts: dict[str, str],
    *,
    save_path: Path,
    base: str = CASCADE_ENTITY_BACKBONE,
    epochs: int = 18,
    batch_size: int = 64,
    backbone_lr: float = 4.5e-5,
    head_lr: float = 5.0e-4,
    weight_decay: float = 0.01,
    llrd: float = 0.92,
    ema_decay: float = 0.992,
    patience: int = 6,
    seed: int = 42,
    device: torch.device | None = None,
) -> tuple[EntitySelectorStudent, dict[str, Any]]:
    """Train the 32M Stage 2 bi-encoder with live catalog gradients, multi-positive InfoNCE, and hard-neg BCE."""
    _seed_all(seed)
    dev = device or _resolve_device()
    rng = random.Random(seed)
    t0 = time.perf_counter()

    model = EntitySelectorStudent(
        base=base,
        entity_dim=CASCADE_ENTITY_DIM,
        max_tokens=CASCADE_ENTITY_MAX_TOKENS,
    ).to(dev)

    catalog_ids, catalog_texts = _ordered_catalog_bank(entity_texts)
    id_to_idx = {eid: idx for idx, eid in enumerate(catalog_ids)}
    none_idx = id_to_idx[CASCADE_NONE_ENTITY_ID]
    num_catalog = len(catalog_ids)

    # Pre-tokenize static catalog texts once so per-step live bank encoding has zero tokenization overhead.
    bank_feed_cpu = model.pack_texts(catalog_texts)

    # Pre-build dense target binary masks [N_train, num_catalog].
    train_masks = np.zeros((len(train_examples), num_catalog), dtype=np.float32)
    for i, ex in enumerate(train_examples):
        if not ex.target_entity_ids:
            train_masks[i, none_idx] = 1.0
        else:
            for eid in ex.target_entity_ids:
                if eid in id_to_idx:
                    train_masks[i, id_to_idx[eid]] = 1.0

    steps_per_epoch = max(1, math.ceil(len(train_examples) / batch_size))
    opt = _make_optimizer(model, backbone_lr=backbone_lr, head_lr=head_lr, weight_decay=weight_decay, llrd=llrd)
    sched = _wsd_schedule(opt, total_steps=max(1, epochs * steps_per_epoch), warmup_ratio=0.10, stable_ratio=0.40)
    ema = _ModelEMA(model, decay=ema_decay) if ema_decay > 0.0 else None

    best_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    best_metrics: dict[str, Any] = {}
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_examples)))
        rng.shuffle(order)
        loss_sum = 0.0
        n_batches = 0

        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            q_texts = [train_examples[i].context for i in idxs]
            q_feed = {k: v.to(dev) for k, v in model.pack_texts(q_texts).items()}
            b_feed = {k: v.to(dev) for k, v in bank_feed_cpu.items()}
            targets = torch.from_numpy(train_masks[idxs]).to(dev)

            opt.zero_grad(set_to_none=True)
            with _autocast(dev):
                q_emb, _ = model(**q_feed)
                _, k_bank = model(**b_feed)
                loss, _ = bi_encoder_entity_loss(
                    q_emb,
                    k_bank,
                    targets,
                    model.log_logit_scale,
                    model.bce_bias,
                    hard_neg_k=8,
                    bce_weight=1.0,
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                model.log_logit_scale.clamp_(math.log(1.0), math.log(50.0))
            if ema is not None:
                ema.update(model)

            loss_sum += float(loss.detach().item())
            n_batches += 1

        # Evaluate EMA weights on validation set for recall@K and exact-set match.
        eval_ctx = ema.apply_to(model) if ema is not None else torch.no_grad()
        with eval_ctx:
            val_res = _score_bi_encoder_split(model, val_examples, catalog_ids, catalog_texts, dev)
            # Prioritize high Recall@6 (critical ceiling for reranker) plus strong exact-set match.
            composite = 0.65 * val_res['exact_at_05'] + 0.35 * val_res['recall_at_k']
            train_loss = loss_sum / max(1, n_batches)
            print(
                f'[cascade-entity] ep {epoch:02d}/{epochs} '
                f'train_loss={train_loss:.4f} val_exact@0.5={val_res["exact_at_05"]:.4f} '
                f'val_recall@6={val_res["recall_at_k"]:.4f} scale={model.logit_scale_value:.2f}',
                flush=True,
            )
            if composite > best_score:
                best_score = composite
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_metrics = {
                    'train_loss': round(train_loss, 5),
                    'val_exact_05': round(val_res['exact_at_05'], 5),
                    'val_recall_at_6': round(val_res['recall_at_k'], 5),
                }
                stale_epochs = 0
            else:
                stale_epochs += 1

        if patience > 0 and stale_epochs >= patience:
            print(f'[cascade-entity] early stop at epoch {epoch} (best ep {best_epoch})', flush=True)
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    # Calibrate standalone bi-encoder thresholds on val split.
    val_final = _score_bi_encoder_split(model, val_examples, catalog_ids, catalog_texts, dev)
    bi_thresholds = _sweep_entity_thresholds(
        val_examples,
        val_final['cand_probs_list'],
        val_final['none_probs'],
        max_selected=CASCADE_MAX_SELECTED,
    )
    duration = round(time.perf_counter() - t0, 1)
    summary = {
        **best_metrics,
        'val_exact_calibrated': bi_thresholds.get('exact_set_acc', best_metrics.get('val_exact_05')),
        'val_recall_at_6': round(val_final['recall_at_k'], 5),
        'bi_encoder_thresholds': bi_thresholds,
        'best_epoch': best_epoch,
        'epochs': epochs,
        'duration_sec': duration,
    }
    print(f'[cascade-entity] calibrated val_exact={summary["val_exact_calibrated"]:.4f} thresholds={bi_thresholds}', flush=True)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            'arch': 'cascade_entity',
            'arch_version': CASCADE_ENTITY_ARCH_VERSION,
            'base': base,
            'entity_dim': CASCADE_ENTITY_DIM,
            'max_tokens': CASCADE_ENTITY_MAX_TOKENS,
            'logit_scale': model.logit_scale_value,
            'bce_bias': float(model.bce_bias.detach().item()),
            'bi_encoder_thresholds': bi_thresholds,
            'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
            'val_exact': summary['val_exact_calibrated'],
            'training_info': {
                'stage': 'cascade_entity_sft',
                'method': 'supcon_infonce_hardneg_bce',
                'accuracy': summary['val_exact_calibrated'],
                'primary_metric': 'val_exact_set',
                'train_loss': summary['train_loss'],
                'best_epoch': best_epoch,
                'epochs': epochs,
                'duration_sec': duration,
                'breakdown': {'val_recall_at_6': summary['val_recall_at_6']},
            },
        },
        save_path,
    )
    return model, summary


def _build_reranker_candidates(
    examples: Sequence[CascadeEntityExample],
    top_k_indices: Sequence[list[int]],
    catalog_ids: Sequence[str],
    catalog_texts: Sequence[str],
    *,
    top_k: int,
    ensure_positives: bool,
) -> list[tuple[list[str], list[str], list[float]]]:
    """Assemble per-example `(cand_ids, cand_texts, targets_k_plus_1)` from mined bi-encoder top-K."""
    id_to_idx = {eid: idx for idx, eid in enumerate(catalog_ids)}
    rows: list[tuple[list[str], list[str], list[float]]] = []
    for ex, top_idxs in zip(examples, top_k_indices):
        chosen = list(top_idxs[:top_k])
        target_set = set(ex.target_entity_ids)
        if ensure_positives and target_set:
            # Ensure every ground-truth target appears inside the training candidate window.
            for eid in ex.target_entity_ids:
                idx = id_to_idx.get(eid)
                if idx is None or idx in chosen:
                    continue
                replace_pos = next((p for p in range(len(chosen) - 1, -1, -1) if catalog_ids[chosen[p]] not in target_set), None)
                if replace_pos is not None:
                    chosen[replace_pos] = idx
                elif len(chosen) < top_k:
                    chosen.append(idx)

        c_ids = [catalog_ids[i] for i in chosen]
        c_texts = [catalog_texts[i] for i in chosen]
        labels = [1.0 if eid in target_set else 0.0 for eid in c_ids]
        labels.append(1.0 if not target_set else 0.0)
        rows.append((c_ids, c_texts, labels))
    return rows


@torch.inference_mode()
def _score_reranker_split(
    reranker: EntityRerankerStudent,
    examples: Sequence[CascadeEntityExample],
    cand_rows: Sequence[tuple[list[str], list[str], list[float]]],
    bi_probs_mat: np.ndarray,
    catalog_ids: Sequence[str],
    device: torch.device,
    *,
    batch_size: int = 64,
) -> tuple[list[list[float]], list[float]]:
    """Run reranker across `examples` and return per-example candidate probabilities and `none` probabilities."""
    reranker.eval()
    pad_id = reranker.special_ids['pad_id']
    rr_cand_probs: list[list[float]] = []
    rr_none_probs: list[float] = []

    for start in range(0, len(examples), batch_size):
        end = min(len(examples), start + batch_size)
        feeds = [reranker.pack(examples[i].context, cand_rows[i][1], NONE_ENTITY_TEXT) for i in range(start, end)]
        batch = collate_reranker_batch(feeds, pad_id)
        in_dict = {k: batch[k].to(device) for k in ('input_ids', 'attention_mask', 'ctx_mask', 'cand_pos')}
        with _autocast(device):
            logits = reranker(**in_dict).float().cpu().numpy()
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
        for row_i, ex_i in enumerate(range(start, end)):
            k = len(cand_rows[ex_i][0])
            rr_cand_probs.append([float(probs[row_i, j]) for j in range(k)])
            rr_none_probs.append(float(probs[row_i, k]))

    del bi_probs_mat, catalog_ids
    return rr_cand_probs, rr_none_probs


def _sweep_blend_and_thresholds(
    examples: Sequence[CascadeEntityExample],
    cand_rows: Sequence[tuple[list[str], list[str], list[float]]],
    rr_cand_probs: Sequence[list[float]],
    rr_none_probs: Sequence[float],
    bi_probs_mat: np.ndarray,
    catalog_ids: Sequence[str],
    *,
    max_selected: int = CASCADE_MAX_SELECTED,
) -> dict[str, Any]:
    """Jointly sweep reranker blend weight `w` and selection thresholds on validation split."""
    id_to_idx = {eid: idx for idx, eid in enumerate(catalog_ids)}
    none_idx = id_to_idx[CASCADE_NONE_ENTITY_ID]

    best: dict[str, Any] = {
        'reranker_weight': 1.0,
        'entity_threshold': 0.50,
        'none_threshold': 0.50,
        'multi_entity_margin': None,
        'max_selected': int(max_selected),
        'exact_set_acc': -1.0,
    }
    for w in (0.50, 0.65, 0.75, 0.85, 0.95, 1.00):
        blended_cands: list[list[tuple[str, float]]] = []
        blended_none: list[float] = []
        for i, (c_ids, _c_texts, _labels) in enumerate(cand_rows):
            bi_row = bi_probs_mat[i]
            cprobs = [
                (eid, float(w * rr_cand_probs[i][j] + (1.0 - w) * float(bi_row[id_to_idx[eid]])))
                for j, eid in enumerate(c_ids)
            ]
            nprob = float(w * rr_none_probs[i] + (1.0 - w) * float(bi_row[none_idx]))
            blended_cands.append(cprobs)
            blended_none.append(nprob)
        cfg = _sweep_entity_thresholds(examples, blended_cands, blended_none, max_selected=max_selected)
        if float(cfg.get('exact_set_acc', -1.0)) > float(best['exact_set_acc']):
            best = {**cfg, 'reranker_weight': float(w)}
    return best


def train_entity_reranker(
    bi_encoder: EntitySelectorStudent,
    train_examples: Sequence[CascadeEntityExample],
    val_examples: Sequence[CascadeEntityExample],
    entity_texts: dict[str, str],
    *,
    save_path: Path,
    base: str = CASCADE_ENTITY_BACKBONE,
    top_k: int = CASCADE_RERANKER_TOP_K,
    epochs: int = 12,
    batch_size: int = 32,
    backbone_lr: float = 3.5e-5,
    head_lr: float = 3.5e-4,
    weight_decay: float = 0.01,
    llrd: float = 0.92,
    rdrop_alpha: float = 0.4,
    ema_decay: float = 0.992,
    patience: int = 5,
    seed: int = 42,
    device: torch.device | None = None,
) -> tuple[EntityRerankerStudent, dict[str, Any]]:
    """Train the 32M Stage 2 top-K cross-encoder reranker on hard candidates mined from `bi_encoder`."""
    _seed_all(seed)
    dev = device or _resolve_device()
    rng = random.Random(seed)
    t0 = time.perf_counter()

    catalog_ids, catalog_texts = _ordered_catalog_bank(entity_texts)
    bi_encoder = bi_encoder.to(dev).eval()
    train_bi = _score_bi_encoder_split(bi_encoder, train_examples, catalog_ids, catalog_texts, dev, top_k=top_k)
    val_bi = _score_bi_encoder_split(bi_encoder, val_examples, catalog_ids, catalog_texts, dev, top_k=top_k)

    train_cands = _build_reranker_candidates(
        train_examples, train_bi['top_k_indices'], catalog_ids, catalog_texts, top_k=top_k, ensure_positives=True
    )
    val_cands = _build_reranker_candidates(
        val_examples, val_bi['top_k_indices'], catalog_ids, catalog_texts, top_k=top_k, ensure_positives=False
    )

    reranker = EntityRerankerStudent(
        base=base,
        max_tokens=CASCADE_RERANKER_MAX_TOKENS,
    ).to(dev)
    pad_id = reranker.special_ids['pad_id']

    steps_per_epoch = max(1, math.ceil(len(train_examples) / batch_size))
    opt = _make_optimizer(reranker, backbone_lr=backbone_lr, head_lr=head_lr, weight_decay=weight_decay, llrd=llrd)
    sched = _wsd_schedule(opt, total_steps=max(1, epochs * steps_per_epoch), warmup_ratio=0.10, stable_ratio=0.35)
    ema = _ModelEMA(reranker, decay=ema_decay) if ema_decay > 0.0 else None

    best_acc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    best_train_loss = 0.0
    stale = 0

    for epoch in range(1, epochs + 1):
        reranker.train()
        order = list(range(len(train_examples)))
        rng.shuffle(order)
        loss_sum = 0.0
        n_batches = 0

        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            feeds: list[dict[str, np.ndarray]] = []
            max_c = 0
            label_rows: list[list[float]] = []

            for i in idxs:
                c_ids, c_texts, labels = train_cands[i]
                # Randomly permute candidate slots each epoch so the reranker learns semantics, not rank position.
                perm = list(range(len(c_ids)))
                rng.shuffle(perm)
                shuf_texts = [c_texts[p] for p in perm]
                shuf_labels = [labels[p] for p in perm] + [labels[-1]]
                feeds.append(reranker.pack(train_examples[i].context, shuf_texts, NONE_ENTITY_TEXT))
                label_rows.append(shuf_labels)
                max_c = max(max_c, len(shuf_labels))

            batch = collate_reranker_batch(feeds, pad_id)
            in_dict = {k: batch[k].to(dev) for k in ('input_ids', 'attention_mask', 'ctx_mask', 'cand_pos')}
            valid_mask = batch['cand_valid'].to(dev)
            targets = torch.zeros((len(idxs), max_c), dtype=torch.float32, device=dev)
            for r_i, lbl in enumerate(label_rows):
                targets[r_i, : len(lbl)] = torch.tensor(lbl, dtype=torch.float32, device=dev)

            opt.zero_grad(set_to_none=True)
            with _autocast(dev):
                logits1 = reranker(**in_dict)
                loss = reranker_batch_loss(logits1, targets, valid_mask)
                if rdrop_alpha > 0.0:
                    logits2 = reranker(**in_dict)
                    loss2 = reranker_batch_loss(logits2, targets, valid_mask)
                    p1 = torch.sigmoid(logits1.float())[valid_mask].clamp(1e-6, 1.0 - 1e-6)
                    p2 = torch.sigmoid(logits2.float())[valid_mask].clamp(1e-6, 1.0 - 1e-6)
                    kl12 = p1 * torch.log(p1 / p2) + (1.0 - p1) * torch.log((1.0 - p1) / (1.0 - p2))
                    kl21 = p2 * torch.log(p2 / p1) + (1.0 - p2) * torch.log((1.0 - p2) / (1.0 - p1))
                    loss = 0.5 * (loss + loss2) + float(rdrop_alpha) * 0.5 * (kl12.mean() + kl21.mean())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(reranker.parameters(), 1.0)
            opt.step()
            sched.step()
            if ema is not None:
                ema.update(reranker)

            loss_sum += float(loss.detach().item())
            n_batches += 1

        eval_ctx = ema.apply_to(reranker) if ema is not None else torch.no_grad()
        with eval_ctx:
            rr_c, rr_n = _score_reranker_split(reranker, val_examples, val_cands, val_bi['probs_mat'], catalog_ids, dev)
            exact = 0
            for i, ex in enumerate(val_examples):
                cprobs = list(zip(val_cands[i][0], rr_c[i]))
                sel = select_entities_from_probs(
                    cprobs,
                    rr_n[i],
                    entity_threshold=0.50,
                    none_threshold=0.50,
                    max_selected=CASCADE_MAX_SELECTED,
                    none_entity_id=CASCADE_NONE_ENTITY_ID,
                )
                if {eid for eid, _ in sel} == set(ex.target_entity_ids):
                    exact += 1
            val_acc = exact / max(1, len(val_examples))
            tr_loss = loss_sum / max(1, n_batches)
            print(
                f'[cascade-reranker] ep {epoch:02d}/{epochs} train_loss={tr_loss:.4f} val_exact@0.5={val_acc:.4f}',
                flush=True,
            )
            if val_acc > best_acc:
                best_acc = val_acc
                best_epoch = epoch
                best_train_loss = tr_loss
                best_state = {k: v.detach().cpu().clone() for k, v in reranker.state_dict().items()}
                stale = 0
            else:
                stale += 1

        if patience > 0 and stale >= patience:
            print(f'[cascade-reranker] early stop at epoch {epoch} (best ep {best_epoch})', flush=True)
            break

    assert best_state is not None
    reranker.load_state_dict(best_state)
    reranker.eval()

    rr_c, rr_n = _score_reranker_split(reranker, val_examples, val_cands, val_bi['probs_mat'], catalog_ids, dev)
    cal = _sweep_blend_and_thresholds(
        val_examples,
        val_cands,
        rr_c,
        rr_n,
        val_bi['probs_mat'],
        catalog_ids,
        max_selected=CASCADE_MAX_SELECTED,
    )
    duration = round(time.perf_counter() - t0, 1)
    summary = {
        'train_loss': round(best_train_loss, 5),
        'val_exact_05': round(best_acc, 5),
        'val_exact_calibrated': float(cal['exact_set_acc']),
        'reranker_weight': float(cal['reranker_weight']),
        'thresholds': {
            'entity_threshold': float(cal['entity_threshold']),
            'none_threshold': float(cal['none_threshold']),
            'multi_entity_margin': cal['multi_entity_margin'],
            'max_selected': int(cal['max_selected']),
        },
        'top_k': int(top_k),
        'best_epoch': best_epoch,
        'epochs': epochs,
        'duration_sec': duration,
    }
    print(f'[cascade-reranker] calibrated val_exact={summary["val_exact_calibrated"]:.4f} cfg={cal}', flush=True)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            'arch': 'cascade_entity_reranker',
            'arch_version': CASCADE_RERANKER_ARCH_VERSION,
            'base': base,
            'max_tokens': CASCADE_RERANKER_MAX_TOKENS,
            'top_k': int(top_k),
            'reranker_weight': summary['reranker_weight'],
            'thresholds': summary['thresholds'],
            'state_dict': {k: v.detach().cpu() for k, v in reranker.state_dict().items()},
            'val_exact': summary['val_exact_calibrated'],
            'training_info': {
                'stage': 'cascade_reranker_sft',
                'method': 'asl_rdrop_hardneg_rerank',
                'accuracy': summary['val_exact_calibrated'],
                'primary_metric': 'val_exact_set',
                'train_loss': summary['train_loss'],
                'best_epoch': best_epoch,
                'epochs': epochs,
                'duration_sec': duration,
            },
        },
        save_path,
    )
    return reranker, summary


@torch.inference_mode()
def _eval_action_split(
    model: ActionSelectorStudent,
    examples: Sequence[CascadeActionExample],
    device: torch.device,
    *,
    batch_size: int = 32,
    sq_threshold: float = DEFAULT_STATUS_QUERY_THRESHOLD,
) -> dict[str, Any]:
    """Evaluate exact action match, `is_status_query` accuracy, and unweighted NLL on `examples`."""
    model.eval()
    pad_id = model.special_ids['pad_id']
    exact_hits = 0
    sq_hits = 0
    sq_probs: list[float] = []
    sq_labels: list[bool] = []
    nll_sum = 0.0
    n_decisions = 0

    for start in range(0, len(examples), batch_size):
        chunk = examples[start : start + batch_size]
        packed_pairs: list[tuple[int, Any]] = []
        for local_i, ex in enumerate(chunk):
            for seq in model.pack(ex.context, ex.questions):
                packed_pairs.append((local_i, seq))
        if not packed_pairs:
            continue

        seqs = [p[1] for p in packed_pairs]
        feed_np = collate_action_packed_numpy(seqs, pad_id)
        feed = {k: torch.from_numpy(v).to(device) for k, v in feed_np.items()}
        with _autocast(device):
            out = model(**feed)
        logits_t, span_t = out if isinstance(out, tuple) else (out, None)
        logits_np = logits_t.detach().cpu().float().numpy()
        span_np = span_t.detach().cpu().float().numpy() if span_t is not None else None

        by_ex: dict[int, dict[str, Any]] = {i: {} for i in range(len(chunk))}
        for row_i, (local_i, seq) in enumerate(packed_pairs):
            ex = chunk[local_i]
            _, row_nll, row_n = set_state_sequence_loss_and_nll(
                logits_t[row_i],
                seq,
                ex.targets,
                span_logits_row=span_t[row_i] if span_t is not None else None,
            )
            if row_nll is not None:
                nll_sum += float(row_nll.item())
                n_decisions += int(row_n)

            for name, ans in decode_action_to_response([seq], logits_np[row_i : row_i + 1]):
                by_ex[local_i][name] = ans
            if span_np is not None:
                for name, ans in decode_span_answers([seq], span_np[row_i : row_i + 1]).items():
                    by_ex[local_i][name] = ans

        for local_i, ex in enumerate(chunk):
            ans_map = by_ex[local_i]
            sq_ans = ans_map.get(STATUS_QUERY_QUESTION_NAME)
            sq_p = float(sq_ans.noul) if sq_ans is not None else 0.0
            sq_pred = sq_p >= sq_threshold
            sq_probs.append(sq_p)
            sq_labels.append(bool(ex.is_status_query))
            if sq_pred == bool(ex.is_status_query):
                sq_hits += 1

            # Check exact match over status query + all active write targets.
            ok = sq_pred == bool(ex.is_status_query)
            if ok and not ex.is_status_query:
                skipped = inactive_timer_slots(ex.questions, ex.targets)
                for qname, qspec in ex.questions.items():
                    if qname in skipped:
                        continue
                    qtype = qspec.get('type')
                    if qtype == 'noul':
                        want = bool(ex.targets.get(qname, False))
                        got_ans = ans_map.get(qname)
                        got = bool(got_ans is not None and float(got_ans.noul) >= 0.5)
                        if got != want:
                            ok = False
                            break
                    elif qtype == 'choice':
                        if qname not in ex.targets:
                            continue
                        want = str(ex.targets[qname])
                        got_ans = ans_map.get(qname)
                        got = max(got_ans.choices, key=lambda c: c.confidence).name if (got_ans and got_ans.choices) else ''
                        if got != want:
                            ok = False
                            break
                    elif qtype == 'span':
                        want = str(ex.targets.get(qname, '') or '')
                        if not want or not ex.targets.get(f'include_{qname}', True):
                            continue
                        got_ans = ans_map.get(qname)
                        got = str(got_ans.text) if got_ans is not None else ''
                        if _normalize_span(got) != _normalize_span(want):
                            ok = False
                            break
            if ok:
                exact_hits += 1

    n = max(1, len(examples))
    mean_nll = nll_sum / max(1, n_decisions)
    return {
        'val_exact': exact_hits / n,
        'status_query_acc': sq_hits / n,
        'val_loss': mean_nll,
        'val_ppl': _safe_ppl(mean_nll),
        'sq_probs': sq_probs,
        'sq_labels': sq_labels,
    }


def _sweep_status_query_threshold(sq_probs: Sequence[float], sq_labels: Sequence[bool]) -> float:
    """Select the `is_status_query` probability threshold maximizing validation F1 / accuracy."""
    best_th = DEFAULT_STATUS_QUERY_THRESHOLD
    best_acc = -1.0
    for th in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        hits = sum(1 for p, y in zip(sq_probs, sq_labels) if (p >= th) == y)
        acc = hits / max(1, len(sq_labels))
        if acc > best_acc or (acc == best_acc and abs(th - 0.50) < abs(best_th - 0.50)):
            best_acc = acc
            best_th = float(th)
    return best_th


def train_action_selector(
    train_examples: Sequence[CascadeActionExample],
    val_examples: Sequence[CascadeActionExample],
    *,
    save_path: Path,
    base: str = CASCADE_ACTION_BACKBONE,
    epochs: int = 14,
    batch_size: int = 12,
    backbone_lr: float = 4.5e-5,
    head_lr: float = 5.0e-4,
    weight_decay: float = 0.01,
    llrd: float = 0.92,
    rdrop_alpha: float = 0.4,
    ema_decay: float = 0.992,
    patience: int = 5,
    seed: int = 42,
    device: torch.device | None = None,
) -> tuple[ActionSelectorStudent, dict[str, Any]]:
    """Train the 32M Stage 3 ActionSelector (`ParamSelector` arch v3 + `is_status_query`) with SORD, EMD, ASL, and R-Drop."""
    _seed_all(seed)
    dev = device or _resolve_device()
    rng = random.Random(seed)
    t0 = time.perf_counter()

    model = ActionSelectorStudent(
        base=base,
        max_tokens=CASCADE_ACTION_MAX_TOKENS,
        compact_choice_labels=True,
        arch_version=DEFAULT_ARCH_VERSION,
        backbone_dropout=0.10,
    ).to(dev)
    pad_id = model.special_ids['pad_id']

    # Pre-pack all training sequences once for fast GPU throughput (zero per-epoch re-tokenization).
    packed_train: list[tuple[Any, dict[str, Any]]] = []
    for ex in train_examples:
        for seq in model.pack(ex.context, ex.questions):
            packed_train.append((seq, ex.targets))

    micro_bsz = batch_size
    grad_accum = 1
    if dev.type == 'cuda' and torch.cuda.is_available():
        try:
            if (torch.cuda.get_device_properties(dev).total_memory / 1e9) <= 6.0 and batch_size > 4:
                grad_accum = max(1, math.ceil(batch_size / 4))
                micro_bsz = max(1, math.ceil(batch_size / grad_accum))
        except Exception:
            pass

    steps_per_epoch = max(1, math.ceil(len(packed_train) / (micro_bsz * grad_accum)))
    opt = _make_optimizer(model, backbone_lr=backbone_lr, head_lr=head_lr, weight_decay=weight_decay, llrd=llrd)
    sched = _wsd_schedule(opt, total_steps=max(1, epochs * steps_per_epoch), warmup_ratio=0.10, stable_ratio=0.40)
    ema = _ModelEMA(model, decay=ema_decay) if ema_decay > 0.0 else None

    best_exact = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    best_metrics: dict[str, Any] = {}
    stale = 0

    for epoch in range(1, epochs + 1):
        model.train()
        # Length-bucketed mini-batches avoid padding short light queries to 850-token timer lengths (prevents WDDM/4GB OOM).
        noisy_order = sorted(
            range(len(packed_train)),
            key=lambda i: len(packed_train[i][0].input_ids) + rng.randint(-24, 24),
        )
        batches = [noisy_order[s : s + micro_bsz] for s in range(0, len(noisy_order), micro_bsz)]
        rng.shuffle(batches)
        loss_sum = 0.0
        n_steps = 0
        opt.zero_grad(set_to_none=True)
        has_grad = False

        for mb_idx, idxs in enumerate(batches, start=1):
            seqs = [packed_train[i][0] for i in idxs]
            targs = [packed_train[i][1] for i in idxs]
            feed_np = collate_action_packed_numpy(seqs, pad_id)
            feed = {k: torch.from_numpy(v).to(dev) for k, v in feed_np.items()}

            with _autocast(dev):
                out1 = model(**feed)
                logits1, span1 = out1 if isinstance(out1, tuple) else (out1, None)
                losses1 = []
                for r_i, (seq, tgt) in enumerate(zip(seqs, targs)):
                    row_loss, _, _ = set_state_sequence_loss_and_nll(
                        logits1[r_i],
                        seq,
                        tgt,
                        span_logits_row=span1[r_i] if span1 is not None else None,
                    )
                    if row_loss is not None:
                        losses1.append(row_loss)
                if not losses1:
                    if (mb_idx % grad_accum == 0 or mb_idx == len(batches)) and has_grad:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                        sched.step()
                        if ema is not None:
                            ema.update(model)
                        has_grad = False
                    continue
                loss = torch.stack(losses1).mean()

                if rdrop_alpha > 0.0:
                    out2 = model(**feed)
                    logits2, span2 = out2 if isinstance(out2, tuple) else (out2, None)
                    losses2 = []
                    for r_i, (seq, tgt) in enumerate(zip(seqs, targs)):
                        row_loss2, _, _ = set_state_sequence_loss_and_nll(
                            logits2[r_i],
                            seq,
                            tgt,
                            span_logits_row=span2[r_i] if span2 is not None else None,
                        )
                        if row_loss2 is not None:
                            losses2.append(row_loss2)
                    if losses2:
                        loss = 0.5 * (loss + torch.stack(losses2).mean())
                        # Symmetric MSE/KL consistency across choice & noul marker logits.
                        p1 = torch.sigmoid(logits1.float()[..., NOUL_CHANNEL]).clamp(1e-6, 1.0 - 1e-6)
                        p2 = torch.sigmoid(logits2.float()[..., NOUL_CHANNEL]).clamp(1e-6, 1.0 - 1e-6)
                        kl_noul = 0.5 * (
                            p1 * torch.log(p1 / p2) + (1.0 - p1) * torch.log((1.0 - p1) / (1.0 - p2))
                            + p2 * torch.log(p2 / p1) + (1.0 - p2) * torch.log((1.0 - p2) / (1.0 - p1))
                        ).mean()
                        loss = loss + float(rdrop_alpha) * kl_noul

            window_start = ((mb_idx - 1) // grad_accum) * grad_accum
            window_len = min(grad_accum, len(batches) - window_start)
            (loss / window_len).backward()
            has_grad = True
            loss_sum += float(loss.detach().item())
            n_steps += 1

            if mb_idx % grad_accum == 0 or mb_idx == len(batches):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                if ema is not None:
                    ema.update(model)
                has_grad = False

        eval_ctx = ema.apply_to(model) if ema is not None else torch.no_grad()
        with eval_ctx:
            val_res = _eval_action_split(model, val_examples, dev)
            tr_loss = loss_sum / max(1, n_steps)
            print(
                f'[cascade-action] ep {epoch:02d}/{epochs} '
                f'train_loss={tr_loss:.4f} val_exact={val_res["val_exact"]:.4f} '
                f'sq_acc={val_res["status_query_acc"]:.4f} val_ppl={val_res["val_ppl"]:.3f}',
                flush=True,
            )
            if val_res['val_exact'] > best_exact:
                best_exact = val_res['val_exact']
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_metrics = {
                    'train_loss': round(tr_loss, 5),
                    'val_exact': round(val_res['val_exact'], 5),
                    'val_loss': round(val_res['val_loss'], 5),
                    'val_ppl': round(val_res['val_ppl'], 4),
                    'status_query_acc': round(val_res['status_query_acc'], 5),
                }
                stale = 0
            else:
                stale += 1

        if patience > 0 and stale >= patience:
            print(f'[cascade-action] early stop at epoch {epoch} (best ep {best_epoch})', flush=True)
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    # Calibrate status_query_threshold on val split.
    val_final = _eval_action_split(model, val_examples, dev)
    sq_th = _sweep_status_query_threshold(val_final['sq_probs'], val_final['sq_labels'])
    model.status_query_threshold = sq_th
    val_cal = _eval_action_split(model, val_examples, dev, sq_threshold=sq_th)
    duration = round(time.perf_counter() - t0, 1)

    summary = {
        **best_metrics,
        'val_exact': round(val_cal['val_exact'], 5),
        'status_query_acc': round(val_cal['status_query_acc'], 5),
        'status_query_threshold': sq_th,
        'best_epoch': best_epoch,
        'epochs': epochs,
        'duration_sec': duration,
    }
    print(f'[cascade-action] calibrated val_exact={summary["val_exact"]:.4f} sq_th={sq_th:.2f}', flush=True)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            'arch': 'cascade_action',
            'arch_version': DEFAULT_ARCH_VERSION,
            'has_span_head': True,
            'base': base,
            'max_tokens': CASCADE_ACTION_MAX_TOKENS,
            'compact_choice_labels': True,
            'context_mode': CASCADE_CONTEXT_MODE,
            'status_query_threshold': sq_th,
            'status_query_question_name': STATUS_QUERY_QUESTION_NAME,
            'status_query_question_text': STATUS_QUERY_QUESTION_TEXT,
            'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
            'val_exact': summary['val_exact'],
            'val_loss': summary['val_loss'],
            'val_ppl': summary['val_ppl'],
            'training_info': {
                'stage': 'cascade_action_sft',
                'method': 'sord_emd_asl_span_rdrop',
                'accuracy': summary['val_exact'],
                'primary_metric': 'val_exact',
                'train_loss': summary['train_loss'],
                'val_loss': summary['val_loss'],
                'val_ppl': summary['val_ppl'],
                'best_epoch': best_epoch,
                'epochs': epochs,
                'duration_sec': duration,
                'breakdown': {'status_query_acc': summary['status_query_acc']},
            },
        },
        save_path,
    )
    return model, summary


def train_shared_speak_state_with_negatives(
    agentic_raw: dict[str, Any],
    cascade_bundle: CascadeDatasetBundle,
    *,
    save_path: Path,
    base: str = DEFAULT_SPEAK_BACKBONE,
    epochs: int = 12,
    batch_size: int = 16,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Train shared 17M `ReadoutSelectorStudent` with answer-negative weather/comparison rows for local vs. LLM routing."""
    _seed_all(seed)
    dev = device or _resolve_device()
    train_speak = augment_speak_examples_with_answer_negatives(
        agentic_raw['train_speak'],
        cascade_bundle.train_speak_neg,
        agentic_raw['train_eps'],
        neg_repeat=1,
        include_generic_forecast_positives=True,
    )
    val_speak = list(agentic_raw['val_speak']) + list(cascade_bundle.val_speak_neg)

    model = ReadoutSelectorStudent(
        base=base,
        context_mode=CASCADE_CONTEXT_MODE,
        arch_version=DEFAULT_SPEAK_ARCH_VERSION,
    ).to(dev)
    stats: dict[str, Any] = {}
    best_exact = train_speak_state_sft(
        model,
        train_speak,
        val_speak,
        device=dev,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        save_path=save_path,
        out_stats=stats,
        note='Shared 17M ReadoutSelector with negative weather_answer examples for Agentic + Cascade.',
    )
    return {'val_exact': round(float(best_exact), 5), 'train_rows': len(train_speak), 'val_rows': len(val_speak), **stats}


def train_all_cascade(
    dataset_path: Path,
    out_dir: Path,
    *,
    stage: str = 'all',
    entity_epochs: int = 18,
    reranker_epochs: int = 12,
    action_epochs: int = 14,
    speak_epochs: int = 12,
    speak_save_path: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Train requested Cascade stages (`entity`, `reranker`, `action`, optionally `speak`) and write metrics JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / 'cascade_dataset_cache.pt'
    bundle, agentic_raw = load_or_build_cascade_bundle(dataset_path, cache_path=cache_path)
    ds_summary = summarize_cascade_bundle(bundle)
    print(f'[cascade] dataset summary: {json.dumps(ds_summary)}', flush=True)

    dev = _resolve_device()
    results: dict[str, Any] = {'dataset': ds_summary}
    bi_ckpt = out_dir / 'cascade_entity.pt'
    rr_ckpt = out_dir / 'cascade_entity_reranker.pt'
    act_ckpt = out_dir / 'cascade_action.pt'

    bi_model: EntitySelectorStudent | None = None
    if stage in ('all', 'entity'):
        bi_model, ent_res = train_entity_selector(
            bundle.train_entity,
            bundle.val_entity,
            bundle.entity_texts,
            save_path=bi_ckpt,
            epochs=entity_epochs,
            seed=seed,
            device=dev,
        )
        results['entity'] = ent_res

    if stage in ('all', 'reranker'):
        if bi_model is None:
            ckpt = torch.load(bi_ckpt, map_location='cpu', weights_only=True)
            bi_model = EntitySelectorStudent(
                base=str(ckpt.get('base', CASCADE_ENTITY_BACKBONE)),
                entity_dim=int(ckpt.get('entity_dim', CASCADE_ENTITY_DIM)),
                max_tokens=int(ckpt.get('max_tokens', CASCADE_ENTITY_MAX_TOKENS)),
            ).to(dev)
            bi_model.load_state_dict(ckpt['state_dict'])
        _, rr_res = train_entity_reranker(
            bi_model,
            bundle.train_entity,
            bundle.val_entity,
            bundle.entity_texts,
            save_path=rr_ckpt,
            epochs=reranker_epochs,
            seed=seed,
            device=dev,
        )
        results['reranker'] = rr_res

    if stage in ('all', 'action', 'action_and_speak'):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _, act_res = train_action_selector(
            bundle.train_action,
            bundle.val_action,
            save_path=act_ckpt,
            epochs=action_epochs,
            seed=seed,
            device=dev,
        )
        results['action'] = act_res

    if stage in ('all', 'speak', 'action_and_speak') and speak_save_path is not None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        sp_res = train_shared_speak_state_with_negatives(
            agentic_raw,
            bundle,
            save_path=speak_save_path,
            epochs=speak_epochs,
            seed=seed,
            device=dev,
        )
        results['speak_state'] = sp_res

    (out_dir / 'cascade_train_summary.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Train 3-Stage Cascade models on ROCm/CUDA/CPU')
    parser.add_argument('--dataset', type=Path, required=True, help='Path to shared Agentic dataset_bundle.pt')
    parser.add_argument('--out-dir', type=Path, required=True, help='Output checkpoint directory')
    parser.add_argument('--stage', choices=('all', 'entity', 'reranker', 'action', 'speak', 'action_and_speak'), default='all')
    parser.add_argument('--entity-epochs', type=int, default=18)
    parser.add_argument('--reranker-epochs', type=int, default=12)
    parser.add_argument('--action-epochs', type=int, default=14)
    parser.add_argument('--speak-epochs', type=int, default=12)
    parser.add_argument('--speak-save-path', type=Path, default=None)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args(argv)

    train_all_cascade(
        args.dataset,
        args.out_dir,
        stage=args.stage,
        entity_epochs=args.entity_epochs,
        reranker_epochs=args.reranker_epochs,
        action_epochs=args.action_epochs,
        speak_epochs=args.speak_epochs,
        speak_save_path=args.speak_save_path,
        seed=args.seed,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
