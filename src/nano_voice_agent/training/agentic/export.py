"""ONNX export, OpenVINO CPU f32 parity checks, latency benchmarks, and end-to-end eval for agentic S1 specialists."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Mapping, Sequence
import contextlib
import io
import json
import math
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
from nano_voice_agent.contract.splits import categorize_episode
from nano_voice_agent.runtime.agentic.set_state import ParamSelectorModel, align_span_target
from nano_voice_agent.runtime.agentic.speak_state import ReadoutSelectorModel
from nano_voice_agent.runtime.agentic.stepper import StepPlannerModel
from nano_voice_agent.runtime.agentic.types import AGENTIC_MAX_TOKENS, DEFAULT_CONTEXT_MODE, normalize_context_mode
from nano_voice_agent.runtime.registry import normalize_model_card
from nano_voice_agent.sim.env import AgenticEnv
from nano_voice_agent.training.agentic.calibration import CalibrationTracker
from nano_voice_agent.training.agentic.data_gen import materialize_dataset, sample_episodes

_TIMER_DURATION_SLOTS: frozenset[str] = frozenset({'hours', 'minutes', 'seconds'})
_TIMER_CLOCK_SLOTS: frozenset[str] = frozenset({'clock_hour', 'clock_minute'})


def _safe_prob_nll(prob: float) -> float:
    """Convert a predicted probability in `[0, 1]` to a clamped negative log-likelihood."""
    return -math.log(max(1e-12, min(1.0, float(prob))))


def _safe_ppl(mean_nll: float) -> float:
    """Convert mean negative log-likelihood (nats) to perplexity `exp(nll)`, safely clamped."""
    return math.exp(max(0.0, min(20.0, float(mean_nll))))


def _require_torch():
    """Return `torch` or raise a clear error when PyTorch is unavailable."""
    if torch is None:
        raise RuntimeError('PyTorch is required for ONNX export and loading .pt dataset bundles')
    return torch


def _write_agentic_model_card(
    model_type: str,
    out_dir: Path,
    meta: dict[str, Any],
    ckpt: dict[str, Any],
    *,
    parity_max_diff: float | None = None,
    note: str = '',
    lineage: dict[str, Any] | None = None,
    fallback_stats: dict[str, Any] | None = None,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Assemble and write a canonical `model_card.json` inside `out_dir` from checkpoint and export metadata."""
    tinfo = dict(ckpt.get('training_info') or fallback_stats or {})
    accuracy = tinfo.get('accuracy')
    if accuracy is None:
        accuracy = ckpt.get('val_acc') if model_type == 'stepper' else ckpt.get('val_exact')
    val_loss = tinfo.get('val_loss')
    if val_loss is None:
        val_loss = ckpt.get('val_loss')
    val_ppl = tinfo.get('val_ppl')
    if val_ppl is None:
        val_ppl = ckpt.get('val_ppl')
    effective_note = str(note or tinfo.get('note') or '')
    training_block = {
        k: tinfo[k]
        for k in ('stage', 'method', 'epochs', 'best_epoch', 'duration_sec', 'hyperparams', 'rl_algo', 'rl_updates')
        if k in tinfo and tinfo[k] is not None
    }
    raw_card = {
        'note': effective_note,
        'backbone': str(meta.get('base') or ''),
        'arch': str(meta.get('arch') or model_type),
        'arch_version': meta.get('arch_version'),
        'metrics': {
            'train_loss': tinfo.get('train_loss'),
            'val_loss': val_loss,
            'train_ppl': tinfo.get('train_ppl'),
            'val_ppl': val_ppl,
            'accuracy': accuracy,
            'primary_metric': tinfo.get('primary_metric') or ('val_acc' if model_type == 'stepper' else 'val_exact'),
            'breakdown': dict(tinfo.get('breakdown') or {}),
        },
        'samples': dict(tinfo.get('samples') or {}),
        'training': training_block,
        'lineage': dict(lineage or {}),
        'runtime': {
            'benchmark_ms': dict(meta.get('benchmark_ms') or {}),
            **({'onnx_parity_max_diff': round(float(parity_max_diff), 8)} if parity_max_diff is not None else {}),
        },
    }
    card = normalize_model_card(model_type, model_id or out_dir.name, raw_card, meta=meta, dir_path=out_dir)
    atomic_write(out_dir / 'model_card.json', json.dumps(card, indent=2) + '\n')
    return card

_PARITY_SAMPLES = (
    'turn off the living room lamp',
    'if the bedroom lamp is on, set the desk lamp to dim',
    'tell me the bedroom humidity and turn on the lights',
    'Take your action:',
    'Q:turn off the living room lamp\nAct:',
)


def _save_and_verify_tokenizer(hf_tok, tok_path: Path, label: str) -> None:
    """Save fast tokenizer JSON and assert exact encode and offset parity with HuggingFace tokenizer."""
    from tokenizers import Tokenizer

    tok_path.parent.mkdir(parents=True, exist_ok=True)
    hf_tok.backend_tokenizer.save(str(tok_path))
    raw = Tokenizer.from_file(str(tok_path))
    raw.no_truncation()
    raw.no_padding()
    for text in _PARITY_SAMPLES:
        want = hf_tok.encode(text, add_special_tokens=False)
        raw_enc = raw.encode(text, add_special_tokens=False)
        got = raw_enc.ids
        if got != want:
            raise AssertionError(f'{label}: tokenizer mismatch on {text!r}: {got} != {want}')
        want_offs = [tuple(p) for p in hf_tok.backend_tokenizer.encode(text, add_special_tokens=False).offsets]
        got_offs = [tuple(p) for p in raw_enc.offsets]
        if got_offs != want_offs:
            raise AssertionError(f'{label}: tokenizer offset mismatch on {text!r}: {got_offs} != {want_offs}')
    print(f'[{label}] tokenizer parity verified -> {tok_path}', flush=True)


def _compile_ov(onnx_path: Path, threads: int = 4):
    import openvino as ov

    core = ov.Core()
    model = core.read_model(str(onnx_path))
    return core.compile_model(
        model,
        'CPU',
        {
            'PERFORMANCE_HINT': 'LATENCY',
            'INFERENCE_NUM_THREADS': str(threads),
            'ENABLE_HYPER_THREADING': False,
            'INFERENCE_PRECISION_HINT': 'f32',
        },
    ).create_infer_request()


def _benchmark_feeds(onnx_path: Path, feeds: dict[str, dict[str, np.ndarray]], *, runs: int = 20, threads: int = 4) -> dict[str, float]:
    req = _compile_ov(onnx_path, threads=threads)
    stats: dict[str, float] = {}
    for name, feed in feeds.items():
        for _ in range(3):
            req.infer(feed)
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            req.infer(feed)
            times.append((time.perf_counter() - t0) * 1000.0)
        arr = np.asarray(times, dtype=np.float64)
        stats[f'{name}_p50_ms'] = round(float(np.percentile(arr, 50)), 2)
        stats[f'{name}_p95_ms'] = round(float(np.percentile(arr, 95)), 2)
        print(f'[bench] {onnx_path.name} {name}: p50={stats[f"{name}_p50_ms"]:.2f}ms p95={stats[f"{name}_p95_ms"]:.2f}ms', flush=True)
    return stats


def export_stepper(
    checkpoint_path: Path,
    out_dir: Path,
    *,
    benchmark_runs: int = 20,
    threads: int = 4,
    note: str = '',
    lineage: dict[str, Any] | None = None,
    fallback_stats: dict[str, Any] | None = None,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Export `StepPlannerStudent` -> `stepper.onnx` + `stepper-tokenizer.json` + `meta.json` + `model_card.json`."""
    _t = _require_torch()
    from nano_voice_agent.training.agentic.students import DEFAULT_BACKBONE, StepPlannerStudent

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = _t.load(checkpoint_path, map_location='cpu', weights_only=True)
    base = str(ckpt.get('base', DEFAULT_BACKBONE))
    max_tokens = int(ckpt.get('max_tokens', AGENTIC_MAX_TOKENS))
    context_mode = normalize_context_mode(ckpt.get('context_mode', DEFAULT_CONTEXT_MODE))
    arch_version = int(ckpt.get('arch_version', 1))

    student = StepPlannerStudent(
        base=base,
        max_tokens=max_tokens,
        context_mode=context_mode,
        arch_version=arch_version,
    ).float().eval()
    student.load_state_dict(ckpt['state_dict'])

    tok_path = out_dir / 'stepper-tokenizer.json'
    onnx_path = out_dir / 'stepper.onnx'
    _save_and_verify_tokenizer(student.tokenizer, tok_path, 'stepper')

    # Export 5-input -> 2-output ONNX graph with dynamic batch, seq, and num_entities axes.
    ex_len = 64
    ex_ctx = 16
    ex_n = 6
    ids = torch.randint(10, 500, (2, ex_len), dtype=torch.long)
    mask = torch.ones((2, ex_len), dtype=torch.long)
    cmask = torch.cat([torch.ones((2, ex_ctx), dtype=torch.long), torch.zeros((2, ex_len - ex_ctx), dtype=torch.long)], dim=1)
    gpos = torch.tensor([[ex_ctx, ex_ctx + 2], [ex_ctx, ex_ctx + 2]], dtype=torch.long)
    epos = torch.linspace(ex_ctx + 4, ex_len - 2, ex_n).long().unsqueeze(0).expand(2, -1).contiguous()

    b_dim = torch.export.Dim('batch', min=1, max=16)
    s_dim = torch.export.Dim('seq', min=8, max=max_tokens)
    n_dim = torch.export.Dim('entities', min=1, max=256)

    torch.onnx.export(
        student,
        (ids, mask, cmask, gpos, epos),
        str(onnx_path),
        dynamo=True,
        input_names=['input_ids', 'attention_mask', 'ctx_mask', 'global_pos', 'ent_pos'],
        output_names=['global_logits', 'ent_logits'],
        dynamic_shapes=(
            {0: b_dim, 1: s_dim},
            {0: b_dim, 1: s_dim},
            {0: b_dim, 1: s_dim},
            {0: b_dim},
            {0: b_dim, 1: n_dim},
        ),
    )

    # Verify OpenVINO CPU f32 parity across realistic home catalog shapes.
    req = _compile_ov(onnx_path, threads=threads)
    bench_feeds: dict[str, dict[str, np.ndarray]] = {}
    parity_max_diff = 0.0
    for label, slen, n_ent in (('home_20', 280, 20), ('home_40', 520, 40), ('home_64_cmp', 480, 64), ('home_64_std', 760, 64)):
        p_ctx = 64
        p_ids = torch.randint(10, 500, (1, slen), dtype=torch.long)
        p_mask = torch.ones((1, slen), dtype=torch.long)
        p_cmask = torch.cat([torch.ones((1, p_ctx), dtype=torch.long), torch.zeros((1, slen - p_ctx), dtype=torch.long)], dim=1)
        p_gpos = torch.tensor([[p_ctx, p_ctx + 2]], dtype=torch.long)
        p_epos = torch.linspace(p_ctx + 4, slen - 2, n_ent).long().unsqueeze(0)
        with torch.inference_mode():
            want_g, want_e = student(p_ids, p_mask, p_cmask, p_gpos, p_epos)
        feed = {
            'input_ids': p_ids.numpy(),
            'attention_mask': p_mask.numpy(),
            'ctx_mask': p_cmask.numpy(),
            'global_pos': p_gpos.numpy(),
            'ent_pos': p_epos.numpy(),
        }
        req.infer(feed)
        got_g = req.get_output_tensor(0).data.copy()
        got_e = req.get_output_tensor(1).data.copy()
        diff_g = float(np.abs(got_g - want_g.numpy()).max())
        diff_e = float(np.abs(got_e - want_e.numpy()).max())
        parity_max_diff = max(parity_max_diff, diff_g, diff_e)
        print(f'[stepper] parity {label}: global_diff={diff_g:.2e} ent_diff={diff_e:.2e}', flush=True)
        if max(diff_g, diff_e) >= 1e-3:
            raise AssertionError(f'Stepper OpenVINO parity exceeded 1e-3: {diff_g:.2e}, {diff_e:.2e}')
        bench_feeds[label] = feed

    bench = _benchmark_feeds(onnx_path, bench_feeds, runs=benchmark_runs, threads=threads) if benchmark_runs > 0 else {}
    meta = {
        'arch': 'step_planner',
        'arch_version': arch_version,
        'base': base,
        'max_tokens': max_tokens,
        'context_mode': context_mode,
        **student.special_ids,
        'onnx_file': onnx_path.name,
        'tokenizer_file': tok_path.name,
        'benchmark_ms': bench,
        'onnx_parity_max_diff': round(parity_max_diff, 8),
    }
    (out_dir / 'meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    _write_agentic_model_card(
        'stepper',
        out_dir,
        meta,
        ckpt,
        parity_max_diff=parity_max_diff,
        note=note,
        lineage=lineage,
        fallback_stats=fallback_stats,
        model_id=model_id,
    )
    print(f'[stepper] exported -> {out_dir}', flush=True)
    return meta


def export_set_state(
    checkpoint_path: Path,
    out_dir: Path,
    *,
    benchmark_runs: int = 20,
    threads: int = 4,
    note: str = '',
    lineage: dict[str, Any] | None = None,
    fallback_stats: dict[str, Any] | None = None,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Export `ParamSelectorStudent` -> `set_state.onnx` + `set_state-tokenizer.json` + `meta.json` + `model_card.json`."""
    _t = _require_torch()
    from nano_voice_agent.training.agentic.students import DEFAULT_BACKBONE, ParamSelectorStudent

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = _t.load(checkpoint_path, map_location='cpu', weights_only=True)
    base = str(ckpt.get('base', DEFAULT_BACKBONE))
    max_tokens = int(ckpt.get('max_tokens', AGENTIC_MAX_TOKENS))
    compact = bool(ckpt.get('compact_choice_labels', True))
    context_mode = normalize_context_mode(ckpt.get('context_mode', DEFAULT_CONTEXT_MODE))
    arch_version = int(ckpt.get('arch_version', 1))

    student = ParamSelectorStudent(
        base=base,
        max_tokens=max_tokens,
        compact_choice_labels=compact,
        context_mode=context_mode,
        arch_version=arch_version,
    ).float().eval()
    student.load_state_dict(ckpt['state_dict'])

    tok_path = out_dir / 'set_state-tokenizer.json'
    onnx_path = out_dir / 'set_state.onnx'
    _save_and_verify_tokenizer(student.tokenizer, tok_path, 'set_state')

    has_span_head = bool(student.has_span_head)

    # Export 5-input -> 1-output (or 2-output with span_logits for arch_version >= 3) ONNX graph.
    ex_len = 64
    ex_ctx = 16
    ex_m = torch.linspace(ex_ctx + 2, ex_len - 2, 6).long().unsqueeze(0).expand(2, -1).contiguous()
    ex_q = torch.full((2, 6), ex_ctx + 1, dtype=torch.long)
    ex = (
        torch.randint(10, 500, (2, ex_len), dtype=torch.long),
        torch.ones((2, ex_len), dtype=torch.long),
        torch.cat([torch.ones((2, ex_ctx), dtype=torch.long), torch.zeros((2, ex_len - ex_ctx), dtype=torch.long)], dim=1),
        ex_m,
        ex_q,
    )
    b_dim = torch.export.Dim('batch', min=1, max=32)
    s_dim = torch.export.Dim('seq', min=8, max=max_tokens)
    m_dim = torch.export.Dim('markers', min=1, max=512)

    torch.onnx.export(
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
    for label, slen, n_m in (('set_light', 260, 25), ('set_media', 380, 62), ('set_timer', 850, 234)):
        p_ctx = 48
        p_ids = torch.randint(10, 500, (1, slen), dtype=torch.long)
        p_mask = torch.ones((1, slen), dtype=torch.long)
        p_cmask = torch.cat([torch.ones((1, p_ctx), dtype=torch.long), torch.zeros((1, slen - p_ctx), dtype=torch.long)], dim=1)
        p_m = torch.linspace(p_ctx + 2, slen - 2, n_m).long().unsqueeze(0)
        p_q = torch.full((1, n_m), p_ctx + 1, dtype=torch.long)
        with torch.inference_mode():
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
            want_logits, want_span = out[0].numpy(), out[1].numpy()
            got_logits = req.get_output_tensor(0).data.copy()
            got_span = req.get_output_tensor(1).data.copy()
            diff_logits = float(np.abs(got_logits - want_logits).max())
            diff_span = float(np.abs(got_span - want_span).max())
            parity_max_diff = max(parity_max_diff, diff_logits, diff_span)
            print(f'[set_state] parity {label}: logits_diff={diff_logits:.2e} span_diff={diff_span:.2e}', flush=True)
            if max(diff_logits, diff_span) >= 1e-3:
                raise AssertionError(f'SetState OpenVINO parity exceeded 1e-3: {diff_logits:.2e}, {diff_span:.2e}')
        else:
            want = out.numpy()
            got = req.get_output_tensor(0).data.copy()
            diff = float(np.abs(got - want).max())
            parity_max_diff = max(parity_max_diff, diff)
            print(f'[set_state] parity {label}: max_diff={diff:.2e}', flush=True)
            if diff >= 1e-3:
                raise AssertionError(f'SetState OpenVINO parity exceeded 1e-3: {diff:.2e}')
        bench_feeds[label] = feed

    bench = _benchmark_feeds(onnx_path, bench_feeds, runs=benchmark_runs, threads=threads) if benchmark_runs > 0 else {}
    meta = {
        'arch': 'param_selector',
        'arch_version': arch_version,
        'has_span_head': has_span_head,
        'base': base,
        'max_tokens': max_tokens,
        'compact_choice_labels': compact,
        'context_mode': context_mode,
        **student.special_ids,
        'onnx_file': onnx_path.name,
        'tokenizer_file': tok_path.name,
        'benchmark_ms': bench,
        'onnx_parity_max_diff': round(parity_max_diff, 8),
    }
    (out_dir / 'meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    _write_agentic_model_card(
        'set_state',
        out_dir,
        meta,
        ckpt,
        parity_max_diff=parity_max_diff,
        note=note,
        lineage=lineage,
        fallback_stats=fallback_stats,
        model_id=model_id,
    )
    print(f'[set_state] exported -> {out_dir}', flush=True)
    return meta


def export_speak_state(
    checkpoint_path: Path,
    out_dir: Path,
    *,
    benchmark_runs: int = 20,
    threads: int = 4,
    note: str = '',
    lineage: dict[str, Any] | None = None,
    fallback_stats: dict[str, Any] | None = None,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Export `ReadoutSelectorStudent` -> `speak_state.onnx` + `speak_state-tokenizer.json` + `meta.json` + `model_card.json`."""
    _t = _require_torch()
    from nano_voice_agent.training.agentic.students import DEFAULT_SPEAK_BACKBONE, ReadoutSelectorStudent

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = _t.load(checkpoint_path, map_location='cpu', weights_only=True)
    base = str(ckpt.get('base', DEFAULT_SPEAK_BACKBONE))
    max_tokens = int(ckpt.get('max_tokens', AGENTIC_MAX_TOKENS))
    context_mode = normalize_context_mode(ckpt.get('context_mode', DEFAULT_CONTEXT_MODE))
    arch_version = int(ckpt.get('arch_version', 1))

    student = ReadoutSelectorStudent(
        base=base,
        max_tokens=max_tokens,
        context_mode=context_mode,
        arch_version=arch_version,
    ).float().eval()
    student.load_state_dict(ckpt['state_dict'])

    tok_path = out_dir / 'speak_state-tokenizer.json'
    onnx_path = out_dir / 'speak_state.onnx'
    _save_and_verify_tokenizer(student.tokenizer, tok_path, 'speak_state')

    # Export 4-input -> 1-output (B, M) ONNX graph with dynamic batch, seq, and markers axes.
    ex_len = 48
    ex_ctx = 16
    ex_m = torch.linspace(ex_ctx + 1, ex_len - 2, 4).long().unsqueeze(0).expand(2, -1).contiguous()
    ex = (
        torch.randint(10, 500, (2, ex_len), dtype=torch.long),
        torch.ones((2, ex_len), dtype=torch.long),
        torch.cat([torch.ones((2, ex_ctx), dtype=torch.long), torch.zeros((2, ex_len - ex_ctx), dtype=torch.long)], dim=1),
        ex_m,
    )
    b_dim = torch.export.Dim('batch', min=1, max=32)
    s_dim = torch.export.Dim('seq', min=8, max=max_tokens)
    m_dim = torch.export.Dim('markers', min=1, max=128)

    torch.onnx.export(
        student,
        ex,
        str(onnx_path),
        dynamo=True,
        input_names=['input_ids', 'attention_mask', 'ctx_mask', 'marker_pos'],
        output_names=['logits'],
        dynamic_shapes=(
            {0: b_dim, 1: s_dim},
            {0: b_dim, 1: s_dim},
            {0: b_dim, 1: s_dim},
            {0: b_dim, 1: m_dim},
        ),
    )

    req = _compile_ov(onnx_path, threads=threads)
    bench_feeds: dict[str, dict[str, np.ndarray]] = {}
    parity_max_diff = 0.0
    for label, slen, n_m in (('speak_light', 110, 4), ('speak_humidifier', 140, 6)):
        p_ctx = 48
        p_ids = torch.randint(10, 500, (1, slen), dtype=torch.long)
        p_mask = torch.ones((1, slen), dtype=torch.long)
        p_cmask = torch.cat([torch.ones((1, p_ctx), dtype=torch.long), torch.zeros((1, slen - p_ctx), dtype=torch.long)], dim=1)
        p_m = torch.linspace(p_ctx + 1, slen - 2, n_m).long().unsqueeze(0)
        with torch.inference_mode():
            want = student(p_ids, p_mask, p_cmask, p_m).numpy()
        feed = {
            'input_ids': p_ids.numpy(),
            'attention_mask': p_mask.numpy(),
            'ctx_mask': p_cmask.numpy(),
            'marker_pos': p_m.numpy(),
        }
        req.infer(feed)
        got = req.get_output_tensor(0).data.copy()
        diff = float(np.abs(got - want).max())
        parity_max_diff = max(parity_max_diff, diff)
        print(f'[speak_state] parity {label}: max_diff={diff:.2e}', flush=True)
        if diff >= 1e-3:
            raise AssertionError(f'SpeakState OpenVINO parity exceeded 1e-3: {diff:.2e}')
        bench_feeds[label] = feed

    bench = _benchmark_feeds(onnx_path, bench_feeds, runs=benchmark_runs, threads=threads) if benchmark_runs > 0 else {}
    meta = {
        'arch': 'readout_selector',
        'arch_version': arch_version,
        'base': base,
        'max_tokens': max_tokens,
        'context_mode': context_mode,
        **student.special_ids,
        'onnx_file': onnx_path.name,
        'tokenizer_file': tok_path.name,
        'benchmark_ms': bench,
        'onnx_parity_max_diff': round(parity_max_diff, 8),
    }
    (out_dir / 'meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    _write_agentic_model_card(
        'speak_state',
        out_dir,
        meta,
        ckpt,
        parity_max_diff=parity_max_diff,
        note=note,
        lineage=lineage,
        fallback_stats=fallback_stats,
        model_id=model_id,
    )
    print(f'[speak_state] exported -> {out_dir}', flush=True)
    return meta


# Scheme 1 aliases for export entrypoints.
export_step_planner = export_stepper
export_param_selector = export_set_state
export_readout_selector = export_speak_state


def _write_progress_atomic(path: Path | None, payload: dict[str, Any]) -> None:
    """Atomically write live stage progress JSON when a progress path is configured."""
    if path is None:
        return
    try:
        atomic_write(path, json.dumps(payload, indent=2) + '\n')
    except OSError:
        pass


def _inactive_timer_slots(
    question_names: Sequence[str] | Mapping[str, Any],
    targets: Mapping[str, Any],
) -> frozenset[str]:
    """Return timer choice names ignored by `TimerEntity.write()` for `targets` (torch-free mirror)."""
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


def _episode_tags(ep: Any) -> dict[str, str]:
    """Return normalized `(domain, pattern, category, source, family)` metadata for an episode."""
    family = str(getattr(ep, 'family', None) or 'unknown')
    domain = str(getattr(ep, 'domain', '') or '').strip()
    pattern = str(getattr(ep, 'pattern', '') or '').strip()
    if not domain or not pattern:
        scen = getattr(ep, 'scenario', None)
        domain, pattern = categorize_episode(
            str(getattr(scen, 'command', '') or ''),
            history=getattr(scen, 'history', ()) or (),
            oracle_steps=getattr(ep, 'oracle_steps', ()) or (),
            expected_states=getattr(scen, 'expected_states', None),
            family=family,
        )
    source = str(getattr(ep, 'source', '') or '').strip()
    if source not in ('real', 'real_aug', 'llm_aug', 'sim'):
        if 'llm_aug' in family:
            source = 'llm_aug'
        elif 'real_aug' in family or family == 'real_failure_aug':
            source = 'real_aug'
        elif family.startswith('real'):
            source = 'real'
        else:
            source = 'sim'
    return {
        'domain': domain,
        'pattern': pattern,
        'category': f'{domain}:{pattern}',
        'source': source,
        'family': family,
    }


def _summarize_eval_slice(evals: Sequence[Any]) -> dict[str, Any]:
    """Summarize closed-loop episode outcomes for an overall or grouped slice."""
    total = len(evals)
    denom = max(1, total)
    passed = sum(1 for e in evals if e.world_match and e.speech_match)
    world_ok = sum(1 for e in evals if e.world_match)
    speech_ok = sum(1 for e in evals if e.speech_match)
    zero_unintended_ok = sum(1 for e in evals if not e.unintended_writes)
    return {
        'total': total,
        'passed': passed,
        'episodes': total,
        'success_rate': round(passed / denom, 4),
        'world_match_rate': round(world_ok / denom, 4),
        'spoken_match_rate': round(speech_ok / denom, 4),
        'world_match': round(world_ok / denom, 4),
        'speech_match': round(speech_ok / denom, 4),
        'zero_unintended': round(zero_unintended_ok / denom, 4),
        'avg_reward': round(sum(float(e.reward) for e in evals) / denom, 4),
    }


def evaluate_openvino_specialists(
    stepper: StepPlannerModel,
    set_state_model: ParamSelectorModel,
    speak_state_model: ReadoutSelectorModel,
    episodes: Sequence[Any],
    *,
    progress_cb: Any = None,
) -> dict[str, Any]:
    """Compute per-specialist OpenVINO test accuracy on materialized oracle examples."""
    mat_cache: dict[str, tuple[list[Any], list[Any], list[Any]]] = {}

    def _get_mat(ctx_mode: str) -> tuple[list[Any], list[Any], list[Any]]:
        mode = normalize_context_mode(ctx_mode)
        if mode not in mat_cache:
            mat_cache[mode] = materialize_dataset(episodes, context_mode=mode)
        return mat_cache[mode]

    stepper_examples, _, _ = _get_mat(getattr(stepper, 'context_mode', DEFAULT_CONTEXT_MODE))
    _, set_state_examples, _ = _get_mat(getattr(set_state_model, 'context_mode', DEFAULT_CONTEXT_MODE))
    _, _, speak_state_examples = _get_mat(getattr(speak_state_model, 'context_mode', DEFAULT_CONTEXT_MODE))

    total_items = max(1, len(stepper_examples) + len(set_state_examples) + len(speak_state_examples))
    done_items = 0

    # 1. Stepper accuracy, exact perplexity (overall + per-op + real/sim), and calibration.
    st_passed = 0
    st_op_total: dict[str, int] = {}
    st_op_passed: dict[str, int] = {}
    st_cal = CalibrationTracker()
    st_op_nll_sum: dict[str, float] = {}
    st_op_nll_cnt: dict[str, int] = {}
    st_real_nll = st_sim_nll = 0.0
    st_real_cnt = st_sim_cnt = 0
    stepper_predict_scored = getattr(stepper, 'predict_scored', None)
    for ex in stepper_examples:
        if callable(stepper_predict_scored):
            pred, action_probs = stepper_predict_scored(ex.context, ex.candidates)
        else:
            pred, action_probs = stepper.predict(ex.context, ex.candidates), None
        if ex.target_op in ('stop', 'answer'):
            ok = pred.op == ex.target_op
            target_key: tuple[str, str | None] = (ex.target_op, None)
        else:
            ok = (pred.op == ex.target_op) and (pred.entity_id == ex.target_entity_id)
            target_key = (ex.target_op, ex.target_entity_id)

        # Enumerate exact valid unmasked action keys so uniform baseline ln(K) and temp scaling stay exact.
        valid_keys: list[tuple[str, str | None]] = [('stop', None), ('answer', None)]
        for cand in ex.candidates:
            if cand.can_get:
                valid_keys.append(('get_state', cand.entity_id))
            if cand.can_set:
                valid_keys.append(('set_state', cand.entity_id))
            if cand.can_speak:
                valid_keys.append(('speak_state', cand.entity_id))
        if target_key not in valid_keys:
            valid_keys.append(target_key)
        t_idx = valid_keys.index(target_key)

        if action_probs is not None:
            prob_vec = [float(action_probs.get(k, 1e-12)) for k in valid_keys]
            nll = st_cal.add_categorical_probs(prob_vec, t_idx)
        else:
            if ok:
                t_prob = float(getattr(pred, 'confidence', 1.0))
            else:
                op_probs = getattr(pred, 'op_probs', None) or {}
                t_prob = float(op_probs.get(ex.target_op, 1e-12))
            t_prob = max(1e-12, min(1.0, t_prob))
            k = len(valid_keys)
            rem = max(0.0, 1.0 - t_prob) / max(1, k - 1)
            prob_vec = [t_prob if j == t_idx else max(1e-12, rem) for j in range(k)]
            nll = st_cal.add_categorical_probs(prob_vec, t_idx)

        st_op_nll_sum[ex.target_op] = st_op_nll_sum.get(ex.target_op, 0.0) + nll
        st_op_nll_cnt[ex.target_op] = st_op_nll_cnt.get(ex.target_op, 0) + 1
        if str(getattr(ex, 'family', '') or '').startswith('real'):
            st_real_nll += nll
            st_real_cnt += 1
        else:
            st_sim_nll += nll
            st_sim_cnt += 1
        st_passed += int(ok)
        st_op_total[ex.target_op] = st_op_total.get(ex.target_op, 0) + 1
        st_op_passed[ex.target_op] = st_op_passed.get(ex.target_op, 0) + int(ok)
        done_items += 1
        if progress_cb is not None and (done_items % 25 == 0 or done_items == total_items):
            progress_cb(done_items, total_items)

    # 2. SetState accuracy, per-head perplexity (choices, nouls, spans), and calibration.
    set_exact = 0
    set_strict = 0
    choice_ok = choice_tot = 0
    span_ok = span_tot = 0
    set_tp = set_fp = set_fn = 0
    set_cal = CalibrationTracker()
    set_ch_nll = set_nl_nll = set_sp_nll = 0.0
    set_ch_cnt = set_nl_cnt = set_sp_cnt = 0
    set_real_nll = set_sim_nll = 0.0
    set_real_cnt = set_sim_cnt = 0
    set_predict_scored = getattr(set_state_model, 'predict_scored', None)
    for ex in set_state_examples:
        if callable(set_predict_scored):
            pred_obj, span_rows = set_predict_scored(ex.context, ex.questions)
        else:
            pred_obj, span_rows = set_state_model.predict(ex.context, ex.questions), []
        pred = pred_obj.response
        span_by_name: dict[str, tuple[Any, Any]] = {}
        for seq, srow in span_rows:
            for sl in seq.slices:
                if sl.q_type == 'span':
                    span_by_name[sl.name] = (seq, srow)
        skipped = _inactive_timer_slots(ex.questions, ex.targets)
        ok_canon = True
        ok_strict = True
        ex_nll = 0.0
        ex_cnt = 0
        for qname, qspec in ex.questions.items():
            qtype = qspec.get('type') if isinstance(qspec, Mapping) else None
            if qtype == 'noul':
                want = bool(ex.targets.get(qname, False))
                prob_yes = float(pred.noul_answers[qname].noul) if qname in pred.noul_answers else 0.5
                nll = set_cal.add_binary_prob(prob_yes, want)
                set_nl_nll += nll
                set_nl_cnt += 1
                ex_nll += nll
                ex_cnt += 1
                got = bool(prob_yes > 0.5)
                if got and want:
                    set_tp += 1
                elif got and not want:
                    set_fp += 1
                elif not got and want:
                    set_fn += 1
                if got != want:
                    ok_canon = False
                    ok_strict = False
            elif qtype == 'span':
                if qname in ex.targets and ex.targets.get(f'include_{qname}', True):
                    want_raw = str(ex.targets[qname])
                    want_txt = want_raw.strip().lower()
                    ans_s = pred.span_answers.get(qname)
                    got_txt = ans_s.text.strip().lower() if ans_s is not None else ''
                    span_tot += 1
                    matched = bool(want_txt) and got_txt == want_txt
                    span_ok += int(matched)
                    if not matched:
                        ok_canon = False
                        ok_strict = False
                    # Compute exact span boundary NLL and calibration when raw span logits are exposed.
                    if qname in span_by_name:
                        seq, srow = span_by_name[qname]
                        s_arr = np.asarray(srow, dtype=np.float64)
                        start_tok = seq.cmd_tok_start
                        end_tok = min(seq.cmd_tok_end, s_arr.shape[0])
                        aligned = align_span_target(seq, want_raw)
                        if aligned is not None and end_tok > start_tok:
                            t_s, t_e = aligned
                            n_toks = end_tok - start_tok
                            if 0 <= t_s < n_toks and 0 <= t_e < n_toks:
                                ls = set_cal.add_categorical_logits(s_arr[start_tok:end_tok, 0], t_s, weight=0.5)
                                le = set_cal.add_categorical_logits(s_arr[start_tok:end_tok, 1], t_e, weight=0.5)
                                nll = 0.5 * (ls + le)
                                set_sp_nll += nll
                                set_sp_cnt += 1
                                ex_nll += nll
                                ex_cnt += 1
                    elif ans_s is not None and matched:
                        nll = set_cal.add_binary_prob(float(ans_s.confidence), True)
                        set_sp_nll += nll
                        set_sp_cnt += 1
                        ex_nll += nll
                        ex_cnt += 1
            elif qname in ex.targets:
                want_lbl = str(ex.targets[qname])
                ans = pred.choice_answers.get(qname)
                got_lbl = max(ans.choices, key=lambda c: c.confidence).name if ans and ans.choices else None
                if qname not in skipped:
                    choice_tot += 1
                    choice_ok += int(got_lbl == want_lbl)
                    if ans and ans.choices:
                        opt_names = [c.name for c in ans.choices]
                        opt_probs = [float(c.confidence) for c in ans.choices]
                        if want_lbl in opt_names:
                            nll = set_cal.add_categorical_probs(opt_probs, opt_names.index(want_lbl))
                        else:
                            nll = _safe_prob_nll(1e-12)
                        set_ch_nll += nll
                        set_ch_cnt += 1
                        ex_nll += nll
                        ex_cnt += 1
                if got_lbl != want_lbl:
                    ok_strict = False
                    if qname not in skipped:
                        ok_canon = False
        if ex_cnt > 0:
            if str(getattr(ex, 'family', '') or '').startswith('real'):
                set_real_nll += ex_nll
                set_real_cnt += ex_cnt
            else:
                set_sim_nll += ex_nll
                set_sim_cnt += ex_cnt
        set_exact += int(ok_canon)
        set_strict += int(ok_strict)
        done_items += 1
        if progress_cb is not None and (done_items % 25 == 0 or done_items == total_items):
            progress_cb(done_items, total_items)

    # 3. SpeakState accuracy, exact binary perplexity, and calibration.
    spk_exact = 0
    spk_tp = spk_fp = spk_fn = 0
    spk_cal = CalibrationTracker()
    spk_real_nll = spk_sim_nll = 0.0
    spk_real_cnt = spk_sim_cnt = 0
    for ex in speak_state_examples:
        pred = speak_state_model.predict(ex.context, ex.questions).response
        ok = True
        ex_nll = 0.0
        ex_cnt = 0
        for qname in ex.questions:
            want = bool(ex.targets.get(qname, False))
            prob_yes = float(pred.noul_answers[qname].noul) if qname in pred.noul_answers else 0.5
            nll = spk_cal.add_binary_prob(prob_yes, want)
            ex_nll += nll
            ex_cnt += 1
            got = bool(prob_yes > 0.5)
            if got and want:
                spk_tp += 1
            elif got and not want:
                spk_fp += 1
            elif not got and want:
                spk_fn += 1
            if got != want:
                ok = False
        if ex_cnt > 0:
            if str(getattr(ex, 'family', '') or '').startswith('real'):
                spk_real_nll += ex_nll
                spk_real_cnt += ex_cnt
            else:
                spk_sim_nll += ex_nll
                spk_sim_cnt += ex_cnt
        spk_exact += int(ok)
        done_items += 1
        if progress_cb is not None and (done_items % 25 == 0 or done_items == total_items):
            progress_cb(done_items, total_items)

    if progress_cb is not None:
        progress_cb(total_items, total_items)

    st_total = len(stepper_examples)
    set_total = len(set_state_examples)
    spk_total = len(speak_state_examples)
    set_f1 = (2.0 * set_tp) / max(1.0, float(2 * set_tp + set_fp + set_fn))
    spk_f1 = (2.0 * spk_tp) / max(1.0, float(2 * spk_tp + spk_fp + spk_fn))

    st_cs = st_cal.summarize()
    set_cs = set_cal.summarize()
    spk_cs = spk_cal.summarize()

    st_out: dict[str, Any] = {
        'total': st_total,
        'passed': st_passed,
        'accuracy': round(st_passed / max(1, st_total), 4),
        'perplexity': round(st_cs['ppl'], 4),
        'calibrated_perplexity': round(st_cs['calibrated_ppl'], 4),
        'cal_temp': round(st_cs['cal_temp'], 4),
        'uniform_perplexity': round(st_cs['uniform_ppl'], 4),
        'ce_skill': round(st_cs['ce_skill'], 4),
        'ece': round(st_cs['ece'], 4),
        'by_op': {
            op: {
                'total': cnt,
                'passed': st_op_passed.get(op, 0),
                'accuracy': round(st_op_passed.get(op, 0) / max(1, cnt), 4),
                'perplexity': round(
                    _safe_ppl(st_op_nll_sum.get(op, 0.0) / max(1, st_op_nll_cnt.get(op, 0))), 4
                )
                if st_op_nll_cnt.get(op, 0) > 0
                else 1.0,
            }
            for op, cnt in sorted(st_op_total.items())
        },
    }
    if st_real_cnt > 0:
        st_out['real_perplexity'] = round(_safe_ppl(st_real_nll / st_real_cnt), 4)
    if st_sim_cnt > 0:
        st_out['sim_perplexity'] = round(_safe_ppl(st_sim_nll / st_sim_cnt), 4)

    set_out: dict[str, Any] = {
        'total': set_total,
        'passed': set_exact,
        'accuracy': round(set_exact / max(1, set_total), 4),
        'perplexity': round(set_cs['ppl'], 4),
        'calibrated_perplexity': round(set_cs['calibrated_ppl'], 4),
        'cal_temp': round(set_cs['cal_temp'], 4),
        'uniform_perplexity': round(set_cs['uniform_ppl'], 4),
        'ce_skill': round(set_cs['ce_skill'], 4),
        'ece': round(set_cs['ece'], 4),
        'exact': round(set_exact / max(1, set_total), 4),
        'strict_exact': round(set_strict / max(1, set_total), 4),
        'choice_acc': round(choice_ok / max(1, choice_tot), 4),
        'noul_f1': round(set_f1, 4),
        'span_em': round(span_ok / max(1, span_tot), 4) if span_tot > 0 else 1.0,
    }
    if set_ch_cnt > 0:
        set_out['choice_perplexity'] = round(_safe_ppl(set_ch_nll / set_ch_cnt), 4)
    if set_nl_cnt > 0:
        set_out['noul_perplexity'] = round(_safe_ppl(set_nl_nll / set_nl_cnt), 4)
    if set_sp_cnt > 0:
        set_out['span_perplexity'] = round(_safe_ppl(set_sp_nll / set_sp_cnt), 4)
    if set_real_cnt > 0:
        set_out['real_perplexity'] = round(_safe_ppl(set_real_nll / set_real_cnt), 4)
    if set_sim_cnt > 0:
        set_out['sim_perplexity'] = round(_safe_ppl(set_sim_nll / set_sim_cnt), 4)

    spk_out: dict[str, Any] = {
        'total': spk_total,
        'passed': spk_exact,
        'accuracy': round(spk_exact / max(1, spk_total), 4),
        'perplexity': round(spk_cs['ppl'], 4),
        'calibrated_perplexity': round(spk_cs['calibrated_ppl'], 4),
        'cal_temp': round(spk_cs['cal_temp'], 4),
        'uniform_perplexity': round(spk_cs['uniform_ppl'], 4),
        'ce_skill': round(spk_cs['ce_skill'], 4),
        'ece': round(spk_cs['ece'], 4),
        'exact': round(spk_exact / max(1, spk_total), 4),
        'noul_f1': round(spk_f1, 4),
    }
    if spk_real_cnt > 0:
        spk_out['real_perplexity'] = round(_safe_ppl(spk_real_nll / spk_real_cnt), 4)
    if spk_sim_cnt > 0:
        spk_out['sim_perplexity'] = round(_safe_ppl(spk_sim_nll / spk_sim_cnt), 4)

    return {
        'stepper': st_out,
        'set_state': set_out,
        'speak_state': spk_out,
    }


def verify_openvino_end_to_end(
    stepper_dir: Path,
    set_state_dir: Path,
    speak_state_dir: Path,
    n_episodes: int = 40,
    *,
    episodes: Sequence[Any] | None = None,
    tag: str = 'ov-test',
    progress_cb: Any = None,
    include_specialists: bool = True,
    specialist_progress_cb: Any = None,
) -> dict[str, Any]:
    """Load exported OpenVINO specialist models into `AgenticEnv` and run unified `test_eval` on CPU."""
    stepper = StepPlannerModel(stepper_dir)
    set_state_model = ParamSelectorModel(set_state_dir)
    speak_state_model = ReadoutSelectorModel(speak_state_dir)
    env = AgenticEnv(
        planner_model=stepper,
        param_model=set_state_model,
        readout_model=speak_state_model,
        max_steps=6,
    )
    eval_episodes = list(episodes) if episodes is not None else sample_episodes(n_episodes, seed=99_999, media_split='test')
    total_eps = max(1, len(eval_episodes))

    async def _run():
        out = []
        with contextlib.redirect_stdout(io.StringIO()):
            for idx, ep in enumerate(eval_episodes, start=1):
                out.append(await env.run_episode(ep.scenario, ep.home.build_entities, area_names=ep.home.area_names))
                if progress_cb is not None and (idx % 4 == 0 or idx == total_eps):
                    progress_cb(idx, total_eps)
        return out

    t0 = time.perf_counter()
    evals = asyncio.run(_run())
    dt = time.perf_counter() - t0
    n = max(1, len(evals))

    # Group outcomes along all evaluation axes (domain, pattern, category, source, family).
    by_domain_groups: dict[str, list[Any]] = {}
    by_pattern_groups: dict[str, list[Any]] = {}
    by_category_groups: dict[str, list[Any]] = {}
    by_source_groups: dict[str, list[Any]] = {}
    by_family_groups: dict[str, list[Any]] = {}
    for ep, ev in zip(eval_episodes, evals):
        tags = _episode_tags(ep)
        by_domain_groups.setdefault(tags['domain'], []).append(ev)
        by_pattern_groups.setdefault(tags['pattern'], []).append(ev)
        by_category_groups.setdefault(tags['category'], []).append(ev)
        by_source_groups.setdefault(tags['source'], []).append(ev)
        by_family_groups.setdefault(tags['family'], []).append(ev)

    per_specialist: dict[str, Any] = {}
    if include_specialists and eval_episodes:
        per_specialist = evaluate_openvino_specialists(
            stepper,
            set_state_model,
            speak_state_model,
            eval_episodes,
            progress_cb=specialist_progress_cb,
        )

    res: dict[str, Any] = {
        **_summarize_eval_slice(evals),
        'avg_ms_per_episode': round((dt / n) * 1000.0, 2),
        'per_specialist': per_specialist,
        'by_domain': {k: _summarize_eval_slice(v) for k, v in sorted(by_domain_groups.items())},
        'by_pattern': {k: _summarize_eval_slice(v) for k, v in sorted(by_pattern_groups.items())},
        'by_category': {k: _summarize_eval_slice(v) for k, v in sorted(by_category_groups.items())},
        'by_source': {k: _summarize_eval_slice(v) for k, v in sorted(by_source_groups.items())},
        'by_family': {k: _summarize_eval_slice(v) for k, v in sorted(by_family_groups.items())},
    }
    print(f'[{tag}] {json.dumps(res)}', flush=True)
    return res


def _load_eval_bundle(bundle_path: Path) -> Any:
    """Load a `.pt` dataset bundle (or JSON bundle for tests) on CPU."""
    if bundle_path.suffix.lower() == '.json':
        return json.loads(bundle_path.read_text(encoding='utf-8'))
    _t = _require_torch()
    return _t.load(bundle_path, map_location='cpu', weights_only=False)


def _read_meta_if_exists(model_dir: Path) -> dict[str, Any] | None:
    meta_path = model_dir / 'meta.json'
    if not meta_path.is_file():
        return None
    try:
        loaded = json.loads(meta_path.read_text(encoding='utf-8'))
        return loaded if isinstance(loaded, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _parse_lineage_json(raw: str) -> dict[str, Any]:
    """Parse `--lineage-json` from either a JSON object string or a JSON file path."""
    text = (raw or '').strip()
    if not text:
        return {}
    p = Path(text)
    if p.is_file():
        text = p.read_text(encoding='utf-8')
    try:
        parsed = json.loads(text)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _load_summary_per_model(checkpoint_dir: Path) -> dict[str, Any]:
    """Read optional `per_model` stats from `agentic_train_summary.json` in `checkpoint_dir`."""
    summary_path = checkpoint_dir / 'agentic_train_summary.json'
    if not summary_path.is_file():
        return {}
    try:
        parsed = json.loads(summary_path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    if isinstance(parsed, dict) and isinstance(parsed.get('per_model'), dict):
        return dict(parsed['per_model'])
    return {}


def main() -> None:
    # Ensure Windows stdout/stderr tolerate UTF-8 glyphs (e.g. torch.onnx status symbols).
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, 'reconfigure', None)
        if callable(reconf):
            try:
                reconf(encoding='utf-8', errors='replace')
            except Exception:
                pass

    parser = argparse.ArgumentParser(description='Export agentic S1 specialist checkpoints to OpenVINO-verified ONNX.')
    parser.add_argument('--checkpoint-dir', type=Path, default=_REPO_ROOT / 'data' / 'checkpoints')
    parser.add_argument('--out-root', type=Path, default=_REPO_ROOT / 'models' / 'agentic')
    parser.add_argument('--stepper-dir', type=Path, default=None, help='Override exported stepper dir (for --eval-only combo eval)')
    parser.add_argument('--set-state-dir', type=Path, default=None, help='Override exported set_state dir (for --eval-only combo eval)')
    parser.add_argument('--speak-state-dir', type=Path, default=None, help='Override exported speak_state dir (for --eval-only combo eval)')
    parser.add_argument('--eval-only', action='store_true', help='Skip ONNX export and run unified OpenVINO test_eval only')
    parser.add_argument('--benchmark-runs', type=int, default=20)
    parser.add_argument('--e2e-episodes', type=int, default=40, help='Fallback sim test episodes when no --eval-bundle is supplied')
    parser.add_argument('--test-episodes', type=int, default=0, help='Optional positive cap on bundle test_eps (0 = evaluate full test split)')
    parser.add_argument('--eval-bundle', type=Path, default=None, help='Optional .pt dataset bundle with test_eps')
    parser.add_argument('--report-out', type=Path, default=None, help='Optional JSON report output path')
    parser.add_argument('--metrics-dir', type=Path, default=None, help='Optional metrics directory for live progress.json + metrics.jsonl')
    parser.add_argument('--note', default='', help='Optional human note written to exported model_card.json files')
    parser.add_argument('--lineage-json', default='', help='Optional JSON string or path with lineage metadata')
    parser.add_argument(
        '--models',
        nargs='+',
        choices=('stepper', 'set_state', 'speak_state'),
        default=['stepper', 'set_state', 'speak_state'],
        help='Subset of specialist models to export',
    )
    args = parser.parse_args()

    # Set up optional live progress + metrics logging for Stage 6 dashboard telemetry.
    progress_path = (args.metrics_dir / 'progress.json') if args.metrics_dir is not None else None
    metrics_path = (args.metrics_dir / 'metrics.jsonl') if args.metrics_dir is not None else None
    if args.metrics_dir is not None:
        args.metrics_dir.mkdir(parents=True, exist_ok=True)
    stage_t0 = time.time()
    metric_step = [0]

    def _log_metric(row: dict[str, Any]) -> None:
        if metrics_path is None:
            return
        try:
            with metrics_path.open('a', encoding='utf-8') as fh:
                fh.write(json.dumps({'step': metric_step[0], 'ts': time.time(), 'metrics': row}) + '\n')
                fh.flush()
            metric_step[0] += 1
        except OSError:
            pass

    models_to_export = [] if args.eval_only else list(args.models)
    has_eval_phase = (args.eval_bundle is not None) or (args.test_episodes > 0) or (args.e2e_episodes > 0)
    total_phases = len(models_to_export) + (1 if has_eval_phase else 0)
    total_phases = max(1, total_phases)

    def _emit_progress(phase_idx: int, phase_id: str, label: str, phase_frac: float, detail: str, *, done: bool = False) -> None:
        if progress_path is None:
            return
        now = time.time()
        elapsed = max(0.0, now - stage_t0)
        stage_frac = 1.0 if done else max(0.0, min(1.0, ((phase_idx - 1) + phase_frac) / total_phases))
        eta = 0.0 if done else (max(0.0, (elapsed / stage_frac) * (1.0 - stage_frac)) if stage_frac >= 0.08 else max(0.0, (total_phases - stage_frac * total_phases) * 18.0))
        _write_progress_atomic(
            progress_path,
            {
                'stage': 'combo_eval' if args.eval_only else '06_export_eval',
                'phase': phase_id,
                'phase_label': label,
                'phase_index': phase_idx,
                'phase_total': total_phases,
                'phase_fraction': round(phase_frac, 4),
                'stage_fraction': round(stage_frac, 4),
                'elapsed_sec': round(elapsed, 1),
                'stage_eta_sec': round(eta, 1),
                'stage_started_ts': stage_t0,
                'updated_ts': now,
                'detail': detail,
                'done': done,
            },
        )

    stepper_out = args.stepper_dir or (args.out_root / 'stepper')
    set_state_out = args.set_state_dir or (args.out_root / 'set_state')
    speak_state_out = args.speak_state_dir or (args.out_root / 'speak_state')
    lineage = _parse_lineage_json(args.lineage_json)
    summary_per_model = {} if args.eval_only else _load_summary_per_model(args.checkpoint_dir)

    models_meta: dict[str, Any] = {}
    phase_cursor = 0
    if 'stepper' in models_to_export:
        phase_cursor += 1
        _emit_progress(phase_cursor, 'export_stepper', 'Export StepPlanner ONNX', 0.1, 'Exporting & verifying StepPlanner…')
        models_meta['stepper'] = export_stepper(
            args.checkpoint_dir / 'agentic_stepper.pt',
            stepper_out,
            benchmark_runs=args.benchmark_runs,
            note=args.note,
            lineage=lineage,
            fallback_stats=summary_per_model.get('stepper'),
        )
        _emit_progress(phase_cursor, 'export_stepper', 'Export StepPlanner ONNX', 1.0, 'StepPlanner exported & parity verified')
    else:
        models_meta['stepper'] = _read_meta_if_exists(stepper_out)

    if 'set_state' in models_to_export:
        phase_cursor += 1
        _emit_progress(phase_cursor, 'export_set_state', 'Export ParamSelector ONNX', 0.1, 'Exporting & verifying ParamSelector…')
        models_meta['set_state'] = export_set_state(
            args.checkpoint_dir / 'agentic_set_state.pt',
            set_state_out,
            benchmark_runs=args.benchmark_runs,
            note=args.note,
            lineage=lineage,
            fallback_stats=summary_per_model.get('set_state'),
        )
        _emit_progress(phase_cursor, 'export_set_state', 'Export ParamSelector ONNX', 1.0, 'ParamSelector exported & parity verified')
    else:
        models_meta['set_state'] = _read_meta_if_exists(set_state_out)

    if 'speak_state' in models_to_export:
        phase_cursor += 1
        _emit_progress(phase_cursor, 'export_speak_state', 'Export ReadoutSelector ONNX', 0.1, 'Exporting & verifying ReadoutSelector…')
        models_meta['speak_state'] = export_speak_state(
            args.checkpoint_dir / 'agentic_speak_state.pt',
            speak_state_out,
            benchmark_runs=args.benchmark_runs,
            note=args.note,
            lineage=lineage,
            fallback_stats=summary_per_model.get('speak_state'),
        )
        _emit_progress(phase_cursor, 'export_speak_state', 'Export ReadoutSelector ONNX', 1.0, 'ReadoutSelector exported & parity verified')
    else:
        models_meta['speak_state'] = _read_meta_if_exists(speak_state_out)

    all_onnx_present = all(
        (d / f'{name}.onnx').is_file()
        for name, d in (
            ('stepper', stepper_out),
            ('set_state', set_state_out),
            ('speak_state', speak_state_out),
        )
    )

    test_eval: dict[str, Any] | None = None
    if all_onnx_present:
        eval_eps: list[Any] | None = None
        if args.eval_bundle is not None and args.eval_bundle.is_file():
            bundle = _load_eval_bundle(args.eval_bundle)
            if isinstance(bundle, Mapping):
                if 'test_eps' in bundle and bundle.get('test_eps'):
                    eval_eps = list(bundle['test_eps'])
                else:
                    # Legacy bundle fallback when evaluating historical dataset_bundle.pt files.
                    eval_eps = list(bundle.get('golden_real_eps') or ()) + list(bundle.get('capability_eval_eps') or ())
                if eval_eps and args.test_episodes > 0:
                    eval_eps = eval_eps[: int(args.test_episodes)]
        if eval_eps is None:
            n_fallback = int(args.test_episodes) if args.test_episodes > 0 else int(args.e2e_episodes)
            if n_fallback > 0:
                eval_eps = sample_episodes(n_fallback, seed=99_999, media_split='test')

        if eval_eps:
            phase_cursor += 1
            n_eval_eps = len(eval_eps)
            _emit_progress(phase_cursor, 'test_eval', 'OpenVINO Test Eval', 0.0, f'0/{n_eval_eps} test episodes')
            test_eval = verify_openvino_end_to_end(
                stepper_out,
                set_state_out,
                speak_state_out,
                episodes=eval_eps,
                tag='ov-test-eval',
                include_specialists=True,
                progress_cb=lambda i, n: _emit_progress(
                    phase_cursor, 'test_eval', 'OpenVINO Test Eval', 0.75 * (i / max(1, n)), f'Test Eval {i}/{n} episodes'
                ),
                specialist_progress_cb=lambda i, n: _emit_progress(
                    phase_cursor, 'test_eval', 'OpenVINO Test Eval', 0.75 + 0.25 * (i / max(1, n)), f'Specialist Eval {i}/{n}'
                ),
            )
            metric_row: dict[str, Any] = {
                f'test_eval/{k}': v for k, v in test_eval.items() if isinstance(v, (int, float))
            }
            for sp_name, sp_stats in (test_eval.get('per_specialist') or {}).items():
                if not isinstance(sp_stats, Mapping):
                    continue
                for m_key in ('perplexity', 'calibrated_perplexity', 'ce_skill', 'ece'):
                    if isinstance(sp_stats.get(m_key), (int, float)):
                        metric_row[f'test_eval/{sp_name}_{m_key}'] = float(sp_stats[m_key])
            _log_metric(metric_row)

    latency_summary: dict[str, Any] = {
        name: (meta.get('benchmark_ms') or {}) if isinstance(meta, dict) else {}
        for name, meta in models_meta.items()
    }
    if test_eval is not None and 'avg_ms_per_episode' in test_eval:
        latency_summary['test_avg_ms_per_episode'] = test_eval['avg_ms_per_episode']

    if args.report_out is not None:
        report = {
            'models': models_meta,
            'test_eval': test_eval,
            'latency_summary': latency_summary,
        }
        atomic_write(args.report_out, json.dumps(report, indent=2) + '\n')
        print(f'[report] wrote {args.report_out}', flush=True)
    _emit_progress(total_phases, 'done', 'Eval Complete' if args.eval_only else 'Export & Eval Complete', 1.0, 'Completed', done=True)


if __name__ == '__main__':
    main()
