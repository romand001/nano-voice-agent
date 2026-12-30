"""ONNX export, OpenVINO CPU f32 parity checks, latency benchmarks, and 400-ep closed-loop eval for Cascade."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from collections.abc import Sequence
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

try:
    import torch
except ImportError:  # Allow torch-free OpenVINO eval-only execution in runtime venvs.
    torch = None  # type: ignore[assignment]

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from nano_voice_agent.config import atomic_write
from nano_voice_agent.contract.contract import NONE_ENTITY_TEXT
from nano_voice_agent.contract.splits import categorize_episode
from nano_voice_agent.runtime.agentic.speak_state import ReadoutSelectorModel
from nano_voice_agent.runtime.cascade.action import ActionSelectorModel
from nano_voice_agent.runtime.cascade.entity import EntitySelectorModel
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
from nano_voice_agent.runtime.registry import normalize_model_card
from nano_voice_agent.sim.env import CascadeEnv
from nano_voice_agent.training.agentic.export import (
    _benchmark_feeds,
    _compile_ov,
    _require_torch,
    _save_and_verify_tokenizer,
)


def _write_cascade_model_card(
    model_type: str,
    out_dir: Path,
    meta: dict[str, Any],
    ckpt: dict[str, Any],
    *,
    parity_max_diff: float | None = None,
    note: str = '',
    lineage: dict[str, Any] | None = None,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Write canonical `model_card.json` (including `weights_sha256`) for an exported Cascade model."""
    tinfo = dict(ckpt.get('training_info') or {})
    raw_card = {
        'note': str(note or tinfo.get('note') or ''),
        'backbone': str(meta.get('base') or ''),
        'arch': str(meta.get('arch') or model_type),
        'arch_version': meta.get('arch_version'),
        'metrics': {
            'train_loss': tinfo.get('train_loss'),
            'val_loss': tinfo.get('val_loss') or ckpt.get('val_loss'),
            'val_ppl': tinfo.get('val_ppl') or ckpt.get('val_ppl'),
            'accuracy': tinfo.get('accuracy') or ckpt.get('val_exact'),
            'primary_metric': tinfo.get('primary_metric') or 'val_exact',
            'breakdown': dict(tinfo.get('breakdown') or {}),
        },
        'training': {
            k: tinfo[k]
            for k in ('stage', 'method', 'epochs', 'best_epoch', 'duration_sec')
            if k in tinfo and tinfo[k] is not None
        },
        'lineage': dict(lineage or {}),
        'runtime': {
            'benchmark_ms': dict(meta.get('benchmark_ms') or {}),
            **({'onnx_parity_max_diff': round(float(parity_max_diff), 8)} if parity_max_diff is not None else {}),
        },
    }
    card = normalize_model_card(model_type, model_id or out_dir.name, raw_card, meta=meta, dir_path=out_dir)
    atomic_write(out_dir / 'model_card.json', json.dumps(card, indent=2) + '\n')
    return card


def export_cascade_entity(
    bi_checkpoint: Path,
    out_dir: Path,
    *,
    reranker_checkpoint: Path | None = None,
    benchmark_runs: int = 20,
    threads: int = 4,
    note: str = '',
    lineage: dict[str, Any] | None = None,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Export 32M `EntitySelectorStudent` (+ optional 32M `EntityRerankerStudent`) to OpenVINO-verified ONNX."""
    _t = _require_torch()
    from nano_voice_agent.training.cascade.models import EntityRerankerStudent, EntitySelectorStudent

    out_dir.mkdir(parents=True, exist_ok=True)
    bi_ckpt = _t.load(bi_checkpoint, map_location='cpu', weights_only=True)
    base = str(bi_ckpt.get('base', CASCADE_ENTITY_BACKBONE))
    entity_dim = int(bi_ckpt.get('entity_dim', CASCADE_ENTITY_DIM))
    max_tokens = int(bi_ckpt.get('max_tokens', CASCADE_ENTITY_MAX_TOKENS))
    arch_version = int(bi_ckpt.get('arch_version', 2))

    bi_student = EntitySelectorStudent(
        base=base,
        entity_dim=entity_dim,
        max_tokens=max_tokens,
        arch_version=arch_version,
    ).float().eval()
    bi_student.load_state_dict(bi_ckpt['state_dict'])

    bi_tok_path = out_dir / 'entity-tokenizer.json'
    bi_onnx_path = out_dir / 'entity.onnx'
    _save_and_verify_tokenizer(bi_student.tokenizer, bi_tok_path, 'cascade_entity')

    # 1. Export bi-encoder ONNX graph (`input_ids`, `attention_mask` -> `query_emb`, `key_emb`).
    ex_ids = _t.randint(10, 500, (2, 32), dtype=_t.long)
    ex_mask = _t.ones((2, 32), dtype=_t.long)
    b_dim = _t.export.Dim('batch', min=1, max=64)
    s_dim = _t.export.Dim('seq', min=4, max=max_tokens)
    _t.onnx.export(
        bi_student,
        (ex_ids, ex_mask),
        str(bi_onnx_path),
        dynamo=True,
        input_names=['input_ids', 'attention_mask'],
        output_names=['query_emb', 'key_emb'],
        dynamic_shapes=({0: b_dim, 1: s_dim}, {0: b_dim, 1: s_dim}),
    )

    req = _compile_ov(bi_onnx_path, threads=threads)
    bench_feeds: dict[str, dict[str, np.ndarray]] = {}
    parity_max_diff = 0.0
    for label, bsz, slen in (('query_32', 1, 32), ('query_64', 1, 64), ('catalog_56', 56, 20)):
        p_ids = _t.randint(10, 500, (bsz, slen), dtype=_t.long)
        p_mask = _t.ones((bsz, slen), dtype=_t.long)
        with _t.inference_mode():
            want_q, want_k = bi_student(p_ids, p_mask)
        feed = {'input_ids': p_ids.numpy(), 'attention_mask': p_mask.numpy()}
        req.infer(feed)
        got_q = req.get_output_tensor(0).data.copy()
        got_k = req.get_output_tensor(1).data.copy()
        dq = float(np.abs(got_q - want_q.numpy()).max())
        dk = float(np.abs(got_k - want_k.numpy()).max())
        parity_max_diff = max(parity_max_diff, dq, dk)
        print(f'[cascade_entity] parity {label}: q_diff={dq:.2e} k_diff={dk:.2e}', flush=True)
        if max(dq, dk) >= 1e-3:
            raise AssertionError(f'Cascade entity bi-encoder parity exceeded 1e-3: {dq:.2e}, {dk:.2e}')
        if bsz == 1:
            bench_feeds[label] = feed

    bench = _benchmark_feeds(bi_onnx_path, bench_feeds, runs=benchmark_runs, threads=threads) if benchmark_runs > 0 else {}

    bi_thresholds = dict(bi_ckpt.get('bi_encoder_thresholds') or {})
    top_thresholds = {
        'entity_threshold': float(bi_thresholds.get('entity_threshold', 0.50)),
        'none_threshold': float(bi_thresholds.get('none_threshold', 0.50)),
        'multi_entity_margin': bi_thresholds.get('multi_entity_margin'),
        'max_selected': int(bi_thresholds.get('max_selected', CASCADE_MAX_SELECTED)),
    }

    # 2. Export optional top-K cross-encoder reranker (`entity_reranker.onnx`).
    reranker_meta: dict[str, Any] = {'enabled': False}
    reranker_weight = 1.0
    reranker_top_k = CASCADE_RERANKER_TOP_K
    primary_ckpt = bi_ckpt

    if reranker_checkpoint is not None and reranker_checkpoint.is_file():
        rr_ckpt = _t.load(reranker_checkpoint, map_location='cpu', weights_only=True)
        rr_base = str(rr_ckpt.get('base', base))
        rr_max = int(rr_ckpt.get('max_tokens', CASCADE_RERANKER_MAX_TOKENS))
        rr_top_k = int(rr_ckpt.get('top_k', CASCADE_RERANKER_TOP_K))
        rr_arch_v = int(rr_ckpt.get('arch_version', 2))

        rr_student = EntityRerankerStudent(
            base=rr_base,
            max_tokens=rr_max,
            arch_version=rr_arch_v,
        ).float().eval()
        rr_student.load_state_dict(rr_ckpt['state_dict'])

        rr_tok_path = out_dir / 'entity_reranker-tokenizer.json'
        rr_onnx_path = out_dir / 'entity_reranker.onnx'
        _save_and_verify_tokenizer(rr_student.tokenizer, rr_tok_path, 'cascade_reranker')

        ex_len = 96
        ex_ctx = 24
        ex_k = 7
        r_ids = _t.randint(10, 500, (2, ex_len), dtype=_t.long)
        r_mask = _t.ones((2, ex_len), dtype=_t.long)
        r_cmask = _t.cat([_t.ones((2, ex_ctx), dtype=_t.long), _t.zeros((2, ex_len - ex_ctx), dtype=_t.long)], dim=1)
        r_pos = _t.linspace(ex_ctx + 2, ex_len - 2, ex_k).long().unsqueeze(0).expand(2, -1).contiguous()
        rb_dim = _t.export.Dim('batch', min=1, max=32)
        rs_dim = _t.export.Dim('seq', min=8, max=rr_max)
        rk_dim = _t.export.Dim('cands', min=2, max=32)

        _t.onnx.export(
            rr_student,
            (r_ids, r_mask, r_cmask, r_pos),
            str(rr_onnx_path),
            dynamo=True,
            input_names=['input_ids', 'attention_mask', 'ctx_mask', 'cand_pos'],
            output_names=['logits'],
            dynamic_shapes=(
                {0: rb_dim, 1: rs_dim},
                {0: rb_dim, 1: rs_dim},
                {0: rb_dim, 1: rs_dim},
                {0: rb_dim, 1: rk_dim},
            ),
        )

        rr_req = _compile_ov(rr_onnx_path, threads=threads)
        rr_bench_feeds: dict[str, dict[str, np.ndarray]] = {}
        for label, slen, n_c in (('rerank_k6_128', 128, 7), ('rerank_k6_192', 192, 7)):
            p_ctx = 36
            p_ids = _t.randint(10, 500, (1, slen), dtype=_t.long)
            p_mask = _t.ones((1, slen), dtype=_t.long)
            p_cmask = _t.cat([_t.ones((1, p_ctx), dtype=_t.long), _t.zeros((1, slen - p_ctx), dtype=_t.long)], dim=1)
            p_pos = _t.linspace(p_ctx + 2, slen - 2, n_c).long().unsqueeze(0)
            with _t.inference_mode():
                want = rr_student(p_ids, p_mask, p_cmask, p_pos).numpy()
            feed = {
                'input_ids': p_ids.numpy(),
                'attention_mask': p_mask.numpy(),
                'ctx_mask': p_cmask.numpy(),
                'cand_pos': p_pos.numpy(),
            }
            rr_req.infer(feed)
            got = rr_req.get_output_tensor(0).data.copy()
            diff = float(np.abs(got - want).max())
            parity_max_diff = max(parity_max_diff, diff)
            print(f'[cascade_reranker] parity {label}: max_diff={diff:.2e}', flush=True)
            if diff >= 1e-3:
                raise AssertionError(f'Cascade reranker parity exceeded 1e-3: {diff:.2e}')
            rr_bench_feeds[label] = feed

        rr_bench = _benchmark_feeds(rr_onnx_path, rr_bench_feeds, runs=benchmark_runs, threads=threads) if benchmark_runs > 0 else {}
        bench.update(rr_bench)

        rr_th = dict(rr_ckpt.get('thresholds') or top_thresholds)
        reranker_weight = float(rr_ckpt.get('reranker_weight', 1.0))
        reranker_top_k = rr_top_k
        top_thresholds = {
            'entity_threshold': float(rr_th.get('entity_threshold', 0.50)),
            'none_threshold': float(rr_th.get('none_threshold', 0.50)),
            'multi_entity_margin': rr_th.get('multi_entity_margin'),
            'max_selected': int(rr_th.get('max_selected', CASCADE_MAX_SELECTED)),
        }
        reranker_meta = {
            'enabled': True,
            'arch_version': rr_arch_v,
            'base': rr_base,
            'onnx_file': rr_onnx_path.name,
            'tokenizer_file': rr_tok_path.name,
            'max_tokens': rr_max,
            'top_k': rr_top_k,
            'reranker_weight': reranker_weight,
            **rr_student.special_ids,
            **top_thresholds,
        }
        primary_ckpt = rr_ckpt

    meta = {
        'arch': 'cascade_entity',
        'arch_version': arch_version,
        'base': base,
        'context_mode': CASCADE_CONTEXT_MODE,
        'bi_encoder_file': bi_onnx_path.name,
        'bi_encoder_tokenizer': bi_tok_path.name,
        'onnx_file': bi_onnx_path.name,
        'tokenizer_file': bi_tok_path.name,
        'max_tokens': max_tokens,
        'entity_dim': entity_dim,
        'logit_scale': float(bi_student.logit_scale_value),
        'bce_bias': float(bi_student.bce_bias.detach().item()),
        'none_entity_id': CASCADE_NONE_ENTITY_ID,
        'none_entity_text': NONE_ENTITY_TEXT,
        **bi_student.special_ids,
        **top_thresholds,
        'bi_encoder_thresholds': bi_thresholds,
        'reranker_top_k': reranker_top_k,
        'reranker_weight': reranker_weight,
        'reranker': reranker_meta,
        'benchmark_ms': bench,
        'onnx_parity_max_diff': round(parity_max_diff, 8),
    }
    atomic_write(out_dir / 'meta.json', json.dumps(meta, indent=2) + '\n')
    _write_cascade_model_card(
        'entity',
        out_dir,
        meta,
        primary_ckpt,
        parity_max_diff=parity_max_diff,
        note=note or 'Cascade Stage 2: 32M bi-encoder + 32M top-K cross-encoder reranker.',
        lineage=lineage,
        model_id=model_id,
    )
    print(f'[cascade_entity] exported -> {out_dir}', flush=True)
    return meta


def export_cascade_action(
    checkpoint_path: Path,
    out_dir: Path,
    *,
    benchmark_runs: int = 20,
    threads: int = 4,
    note: str = '',
    lineage: dict[str, Any] | None = None,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Export 32M `ActionSelectorStudent` (`ParamSelector` arch v3 + `is_status_query`) to OpenVINO-verified ONNX."""
    _t = _require_torch()
    from nano_voice_agent.training.cascade.models import ActionSelectorStudent

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = _t.load(checkpoint_path, map_location='cpu', weights_only=True)
    base = str(ckpt.get('base', CASCADE_ACTION_BACKBONE))
    max_tokens = int(ckpt.get('max_tokens', CASCADE_ACTION_MAX_TOKENS))
    compact = bool(ckpt.get('compact_choice_labels', True))
    arch_version = int(ckpt.get('arch_version', 3))
    sq_th = float(ckpt.get('status_query_threshold', DEFAULT_STATUS_QUERY_THRESHOLD))

    student = ActionSelectorStudent(
        base=base,
        max_tokens=max_tokens,
        compact_choice_labels=compact,
        arch_version=arch_version,
        status_query_threshold=sq_th,
    ).float().eval()
    student.load_state_dict(ckpt['state_dict'])

    tok_path = out_dir / 'action-tokenizer.json'
    onnx_path = out_dir / 'action.onnx'
    _save_and_verify_tokenizer(student.tokenizer, tok_path, 'cascade_action')

    has_span_head = bool(student.has_span_head)
    ex_len = 64
    ex_ctx = 16
    ex_m = _t.linspace(ex_ctx + 2, ex_len - 2, 6).long().unsqueeze(0).expand(2, -1).contiguous()
    ex_q = _t.full((2, 6), ex_ctx + 1, dtype=_t.long)
    ex = (
        _t.randint(10, 500, (2, ex_len), dtype=_t.long),
        _t.ones((2, ex_len), dtype=_t.long),
        _t.cat([_t.ones((2, ex_ctx), dtype=_t.long), _t.zeros((2, ex_len - ex_ctx), dtype=_t.long)], dim=1),
        ex_m,
        ex_q,
    )
    b_dim = _t.export.Dim('batch', min=1, max=32)
    s_dim = _t.export.Dim('seq', min=8, max=max_tokens)
    m_dim = _t.export.Dim('markers', min=1, max=512)

    _t.onnx.export(
        student,
        ex,
        str(onnx_path),
        dynamo=True,
        input_names=['input_ids', 'attention_mask', 'ctx_mask', 'marker_pos', 'q_pos'],
        output_names=['logits', 'span_logits'] if has_span_head else ['logits'],
        dynamic_shapes=(
            {0: b_dim, 1: s_dim},
            {0: b_dim, 1: s_dim},
            {0: b_dim, 1: s_dim},
            {0: b_dim, 1: m_dim},
            {0: b_dim, 1: m_dim},
        ),
    )

    req = _compile_ov(onnx_path, threads=threads)
    bench_feeds: dict[str, dict[str, np.ndarray]] = {}
    parity_max_diff = 0.0
    for label, slen, n_m in (('act_light', 260, 26), ('act_media', 380, 63), ('act_timer', 850, 235)):
        p_ctx = 48
        p_ids = _t.randint(10, 500, (1, slen), dtype=_t.long)
        p_mask = _t.ones((1, slen), dtype=_t.long)
        p_cmask = _t.cat([_t.ones((1, p_ctx), dtype=_t.long), _t.zeros((1, slen - p_ctx), dtype=_t.long)], dim=1)
        p_m = _t.linspace(p_ctx + 2, slen - 2, n_m).long().unsqueeze(0)
        p_q = _t.full((1, n_m), p_ctx + 1, dtype=_t.long)
        with _t.inference_mode():
            out = student(p_ids, p_mask, p_cmask, p_m, p_q)
        feed = {
            'input_ids': p_ids.numpy(),
            'attention_mask': p_mask.numpy(),
            'ctx_mask': p_cmask.numpy(),
            'marker_pos': p_m.numpy(),
            'q_pos': p_q.numpy(),
        }
        req.infer(feed)
        if has_span_head:
            want_l, want_s = out[0].numpy(), out[1].numpy()
            got_l = req.get_output_tensor(0).data.copy()
            got_s = req.get_output_tensor(1).data.copy()
            dl = float(np.abs(got_l - want_l).max())
            ds = float(np.abs(got_s - want_s).max())
            parity_max_diff = max(parity_max_diff, dl, ds)
            print(f'[cascade_action] parity {label}: logits_diff={dl:.2e} span_diff={ds:.2e}', flush=True)
            if max(dl, ds) >= 1e-3:
                raise AssertionError(f'Cascade action parity exceeded 1e-3: {dl:.2e}, {ds:.2e}')
        else:
            want = out.numpy()
            got = req.get_output_tensor(0).data.copy()
            diff = float(np.abs(got - want).max())
            parity_max_diff = max(parity_max_diff, diff)
            print(f'[cascade_action] parity {label}: max_diff={diff:.2e}', flush=True)
            if diff >= 1e-3:
                raise AssertionError(f'Cascade action parity exceeded 1e-3: {diff:.2e}')
        bench_feeds[label] = feed

    bench = _benchmark_feeds(onnx_path, bench_feeds, runs=benchmark_runs, threads=threads) if benchmark_runs > 0 else {}
    meta = {
        'arch': 'cascade_action',
        'arch_version': arch_version,
        'has_span_head': has_span_head,
        'base': base,
        'max_tokens': max_tokens,
        'compact_choice_labels': compact,
        'context_mode': CASCADE_CONTEXT_MODE,
        'status_query_threshold': sq_th,
        'status_query_question_name': str(ckpt.get('status_query_question_name', STATUS_QUERY_QUESTION_NAME)),
        'status_query_question_text': str(ckpt.get('status_query_question_text', STATUS_QUERY_QUESTION_TEXT)),
        **student.special_ids,
        'onnx_file': onnx_path.name,
        'tokenizer_file': tok_path.name,
        'benchmark_ms': bench,
        'onnx_parity_max_diff': round(parity_max_diff, 8),
    }
    atomic_write(out_dir / 'meta.json', json.dumps(meta, indent=2) + '\n')
    _write_cascade_model_card(
        'action',
        out_dir,
        meta,
        ckpt,
        parity_max_diff=parity_max_diff,
        note=note or 'Cascade Stage 3: 32M ParamSelector arch v3 + is_status_query + extractive span head.',
        lineage=lineage,
        model_id=model_id,
    )
    print(f'[cascade_action] exported -> {out_dir}', flush=True)
    return meta


def verify_cascade_openvino_end_to_end(
    entity_dir: Path,
    action_dir: Path,
    speak_dir: Path,
    episodes: Sequence[Any],
    *,
    threads: int = 4,
) -> dict[str, Any]:
    """Run real OpenVINO Cascade models through `CascadeEnv` across `episodes` for apples-to-apples evaluation."""
    entity_model = EntitySelectorModel(entity_dir, threads=threads)
    action_model = ActionSelectorModel(action_dir, threads=threads)
    readout_model = ReadoutSelectorModel(speak_dir, threads=threads)
    env = CascadeEnv(
        entity_model=entity_model,
        action_model=action_model,
        readout_model=readout_model,
    )

    async def _run() -> dict[str, Any]:
        world_hits = 0
        speech_hits = 0
        joint_hits = 0
        unintended_eps = 0
        llm_calls = 0
        latencies_ms: list[float] = []
        by_family: dict[str, dict[str, int]] = {}
        by_category: dict[str, dict[str, int]] = {}
        failures: list[dict[str, Any]] = []

        for ep in episodes:
            t0 = time.perf_counter()
            ev = await env.run_episode(ep.scenario, ep.home.build_entities, area_names=ep.home.area_names)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)

            both = bool(ev.world_match and ev.speech_match)
            world_hits += int(ev.world_match)
            speech_hits += int(ev.speech_match)
            joint_hits += int(both)
            if ev.unintended_writes:
                unintended_eps += 1
            llm_calls += int(ev.llm_answer_count)

            fam_rec = by_family.setdefault(ep.family, {'n': 0, 'pass': 0, 'world': 0, 'speech': 0})
            fam_rec['n'] += 1
            fam_rec['pass'] += int(both)
            fam_rec['world'] += int(ev.world_match)
            fam_rec['speech'] += int(ev.speech_match)

            cat = ep.category or categorize_episode(ep.family, ep.oracle_steps)
            if isinstance(cat, tuple):
                cat_str = f'{cat[0]}:{cat[1]}'
            else:
                cat_str = str(cat or ep.family)
            cat_rec = by_category.setdefault(cat_str, {'n': 0, 'pass': 0})
            cat_rec['n'] += 1
            cat_rec['pass'] += int(both)

            if not both and len(failures) < 40:
                failures.append({
                    'family': ep.family,
                    'command': ep.scenario.command,
                    'world_match': ev.world_match,
                    'speech_match': ev.speech_match,
                    'unintended_writes': list(ev.unintended_writes),
                    'speech': ev.loop_result.result.speech,
                    'steps': [(s.op, s.entity_id, s.trace_line) for s in ev.loop_result.steps],
                })

        n = max(1, len(episodes))
        arr = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.zeros((1,), dtype=np.float64)
        return {
            'episodes': len(episodes),
            'overall_pass': round(joint_hits / n, 5),
            'world_match': round(world_hits / n, 5),
            'speech_match': round(speech_hits / n, 5),
            'unintended_write_rate': round(unintended_eps / n, 5),
            'llm_answer_rate': round(llm_calls / n, 5),
            'episode_p50_ms': round(float(np.percentile(arr, 50)), 2),
            'episode_p95_ms': round(float(np.percentile(arr, 95)), 2),
            'by_family': {
                fam: {
                    'n': r['n'],
                    'pass_rate': round(r['pass'] / max(1, r['n']), 4),
                    'world_rate': round(r['world'] / max(1, r['n']), 4),
                    'speech_rate': round(r['speech'] / max(1, r['n']), 4),
                }
                for fam, r in sorted(by_family.items())
            },
            'by_category': {
                c: {'n': r['n'], 'pass_rate': round(r['pass'] / max(1, r['n']), 4)}
                for c, r in sorted(by_category.items())
            },
            'sample_failures': failures,
        }

    return asyncio.run(_run())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Export 3-Stage Cascade checkpoints to OpenVINO-verified ONNX')
    parser.add_argument('--ckpt-dir', type=Path, required=True, help='Directory holding cascade_*.pt checkpoints')
    parser.add_argument('--out-root', type=Path, required=True, help='Output root (creates entity/ and action/)')
    parser.add_argument('--speak-dir', type=Path, default=None, help='Exported speak_state/ dir for closed-loop eval')
    parser.add_argument('--dataset', type=Path, default=None, help='Shared dataset_bundle.pt for closed-loop eval')
    parser.add_argument('--benchmark-runs', type=int, default=20)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args(argv)

    bi_ckpt = args.ckpt_dir / 'cascade_entity.pt'
    rr_ckpt = args.ckpt_dir / 'cascade_entity_reranker.pt'
    act_ckpt = args.ckpt_dir / 'cascade_action.pt'

    summary: dict[str, Any] = {}
    if bi_ckpt.is_file():
        summary['entity'] = export_cascade_entity(
            bi_ckpt,
            args.out_root / 'entity',
            reranker_checkpoint=rr_ckpt if rr_ckpt.is_file() else None,
            benchmark_runs=args.benchmark_runs,
            threads=args.threads,
        )
    if act_ckpt.is_file():
        summary['action'] = export_cascade_action(
            act_ckpt,
            args.out_root / 'action',
            benchmark_runs=args.benchmark_runs,
            threads=args.threads,
        )

    if args.dataset is not None and args.speak_dir is not None and args.dataset.is_file():
        _t = _require_torch()
        raw = _t.load(args.dataset, map_location='cpu', weights_only=False)
        eval_res = verify_cascade_openvino_end_to_end(
            args.out_root / 'entity',
            args.out_root / 'action',
            args.speak_dir,
            raw['test_eps'],
            threads=args.threads,
        )
        summary['test_eval'] = eval_res
        print(
            f'[cascade_eval] test ({eval_res["episodes"]} eps): '
            f'pass={eval_res["overall_pass"]:.2%} world={eval_res["world_match"]:.2%} '
            f'speech={eval_res["speech_match"]:.2%} p50={eval_res["episode_p50_ms"]:.1f}ms',
            flush=True,
        )

    atomic_write(args.out_root / 'cascade_export_summary.json', json.dumps(summary, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
