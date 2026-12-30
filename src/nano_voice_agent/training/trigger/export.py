"""ONNX export, OpenVINO CPU parity verification, and latency benchmarking for Model 1 (Trigger Gate)."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nano_voice_agent.training.common.export_utils import (
    TOKENIZER_PARITY_SAMPLES,
    export_onnx_model,
    load_checkpoint_cpu,
    save_and_verify_tokenizer,
    verify_openvino_parity,
    write_export_meta,
)
from nano_voice_agent.training.common.model_cards import normalize_model_card, write_model_card
from nano_voice_agent.training.trigger.model import (
    DEFAULT_ACCIDENTAL_STREAM_THRESHOLD,
    DEFAULT_STREAM_THRESHOLD,
    DEFAULT_TURN_END_THRESHOLD,
    GATE_LABELS,
    MIN_ACCIDENTAL_WORDS,
    TRIGGER_BASE,
    TRIGGER_MAX_TOKENS,
    TriggerGateStudent,
)


def _benchmark_openvino_cpu(
    onnx_path: Path,
    *,
    seq_lens: tuple[int, ...] = (16, 48),
    max_tokens: int = TRIGGER_MAX_TOKENS,
    tok_lo: int = 4,
    tok_hi: int = 100,
    runs: int = 50,
    threads: int = 4,
) -> dict[str, dict[str, float]]:
    """Measure OpenVINO CPU f32 batch=1 p50/p95 latency (ms) across target sequence lengths."""
    import openvino as ov

    core = ov.Core()
    core.set_property('CPU', {'INFERENCE_NUM_THREADS': str(threads), 'NUM_STREAMS': '1'})
    req = core.compile_model(
        core.read_model(str(onnx_path)),
        'CPU',
        {'INFERENCE_PRECISION_HINT': 'f32'},
    ).create_infer_request()

    results: dict[str, dict[str, float]] = {}
    warmup = min(5, max(1, runs))
    for seq_len in seq_lens:
        if seq_len > max_tokens:
            continue
        ids = np.random.randint(tok_lo, tok_hi, size=(1, seq_len), dtype=np.int64)
        mask = np.ones((1, seq_len), dtype=np.int64)
        feed = {'input_ids': ids, 'attention_mask': mask}

        # Warm up OpenVINO execution graph before timing.
        for _ in range(warmup):
            req.infer(feed)

        latencies_ms: list[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            req.infer(feed)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        p50 = float(np.percentile(latencies_ms, 50))
        p95 = float(np.percentile(latencies_ms, 95))
        results[f'seq_{seq_len}'] = {'p50_ms': round(p50, 3), 'p95_ms': round(p95, 3)}
        print(f'trigger bench (bsz=1, seq={seq_len}, {threads}T): p50={p50:.2f}ms, p95={p95:.2f}ms')
    return results


def export_trigger(
    checkpoint_path: Path,
    out_dir: Path,
    *,
    stream_threshold: float | None = None,
    turn_end_threshold: float | None = None,
    accidental_stream_threshold: float | None = None,
    min_accidental_words: int | None = None,
    benchmark_runs: int = 50,
    note: str = '',
    lineage: dict[str, Any] | None = None,
    metrics_summary: dict[str, Any] | None = None,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Export `TriggerGateStudent` to `trigger.onnx`, `trigger-tokenizer.json`, `meta.json`, and `model_card.json`."""
    # 1. Load checkpoint weights and architecture metadata onto CPU.
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = load_checkpoint_cpu(checkpoint_path)
    ckpt_tinfo: dict[str, Any] = {}
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        base = str(ckpt.get('base', TRIGGER_BASE))
        max_tokens = int(ckpt.get('max_tokens', TRIGGER_MAX_TOKENS))
        ckpt_stream_t = float(ckpt.get('stream_threshold', DEFAULT_STREAM_THRESHOLD))
        ckpt_end_t = float(ckpt.get('turn_end_threshold', DEFAULT_TURN_END_THRESHOLD))
        ckpt_acc_t = float(ckpt.get('accidental_stream_threshold', DEFAULT_ACCIDENTAL_STREAM_THRESHOLD))
        ckpt_min_words = int(ckpt.get('min_accidental_words', MIN_ACCIDENTAL_WORDS))
        if isinstance(ckpt.get('training_info'), dict):
            ckpt_tinfo = dict(ckpt['training_info'])
        state_dict = ckpt['state_dict']
    else:
        base = TRIGGER_BASE
        max_tokens = TRIGGER_MAX_TOKENS
        ckpt_stream_t = DEFAULT_STREAM_THRESHOLD
        ckpt_end_t = DEFAULT_TURN_END_THRESHOLD
        ckpt_acc_t = DEFAULT_ACCIDENTAL_STREAM_THRESHOLD
        ckpt_min_words = MIN_ACCIDENTAL_WORDS
        state_dict = ckpt

    student = TriggerGateStudent(base=base, max_tokens=max_tokens).float().eval()
    student.load_state_dict(state_dict)

    # 2. Save fast tokenizer JSON and assert raw `tokenizers.Tokenizer` encode parity.
    tok_path = out_dir / 'trigger-tokenizer.json'
    onnx_path = out_dir / 'trigger.onnx'
    save_and_verify_tokenizer(student.tokenizer, tok_path, samples=TOKENIZER_PARITY_SAMPLES, label='trigger')

    # 3. Export 2-input / 1-output ONNX graph with dynamic batch (1..128) and seq (2..max_tokens).
    vocab_size = int(getattr(student.backbone.config, 'vocab_size', 1000))
    tok_hi = max(5, min(1000, vocab_size))
    tok_lo = min(4, tok_hi - 1)
    ex_len = min(16, max_tokens)
    ex = (
        torch.randint(tok_lo, tok_hi, (2, ex_len), dtype=torch.long),
        torch.ones((2, ex_len), dtype=torch.long),
    )
    b_dim = torch.export.Dim('batch', min=1, max=128)
    s_dim = torch.export.Dim('seq', min=2, max=max_tokens)
    export_onnx_model(
        student,
        ex,
        onnx_path,
        input_names=['input_ids', 'attention_mask'],
        output_names=['gate_logits'],
        dynamic_shapes=({0: b_dim, 1: s_dim}, {0: b_dim, 1: s_dim}),
    )

    # 4. Verify OpenVINO CPU f32 numerical parity against PyTorch across probe shapes.
    cases = []
    for label, bsz, seq_len in [('short', 1, 12), ('continuation', 1, 48), ('batch', 4, 16)]:
        if seq_len > max_tokens:
            continue
        ids = torch.randint(tok_lo, tok_hi, (bsz, seq_len), dtype=torch.long)
        mask = torch.ones((bsz, seq_len), dtype=torch.long)
        if bsz > 1 and seq_len >= 8:
            mask[-1, -3:] = 0
        with torch.inference_mode():
            want = student(ids, mask).numpy()
        cases.append((
            f'{label} (bsz={bsz}, {seq_len} tok)',
            {'input_ids': ids.numpy(), 'attention_mask': mask.numpy()},
            want,
        ))
    parity_diffs = verify_openvino_parity(onnx_path, cases, atol=1e-3, label_prefix='trigger')
    parity_max_diff = max(parity_diffs.values()) if parity_diffs else None

    # 5. Benchmark OpenVINO CPU latency (batch=1, seq=16 & seq=48, 4 threads).
    benchmark: dict[str, dict[str, float]] = {}
    if benchmark_runs > 0:
        benchmark = _benchmark_openvino_cpu(
            onnx_path,
            seq_lens=(16, 48),
            max_tokens=max_tokens,
            tok_lo=tok_lo,
            tok_hi=tok_hi,
            runs=benchmark_runs,
            threads=4,
        )

    # 6. Write runtime metadata with exact 5-class contract keys.
    meta = {
        'arch': 'trigger_gate',
        'base': base,
        'gate_labels': list(GATE_LABELS),
        'max_tokens': max_tokens,
        'stream_threshold': float(ckpt_stream_t if stream_threshold is None else stream_threshold),
        'turn_end_threshold': float(ckpt_end_t if turn_end_threshold is None else turn_end_threshold),
        'accidental_stream_threshold': float(
            ckpt_acc_t if accidental_stream_threshold is None else accidental_stream_threshold
        ),
        'min_accidental_words': int(
            ckpt_min_words if min_accidental_words is None else min_accidental_words
        ),
        **student.special_ids,
    }
    write_export_meta(out_dir, meta)

    # 7. Write canonical model_card.json merging checkpoint `training_info` with `metrics_summary`.
    msum = dict(metrics_summary or {})
    msum_tinfo = msum.get('training_info') if isinstance(msum.get('training_info'), dict) else {}
    tinfo: dict[str, Any] = {**ckpt_tinfo, **msum_tinfo}
    val_m = msum.get('val') if isinstance(msum.get('val'), dict) else {}
    test_m = msum.get('test') if isinstance(msum.get('test'), dict) else {}

    # Deep-merge breakdown dicts and always backfill scalar numeric metrics from `val`/`test`.
    ckpt_bd = ckpt_tinfo.get('breakdown') if isinstance(ckpt_tinfo.get('breakdown'), dict) else {}
    msum_bd = msum_tinfo.get('breakdown') if isinstance(msum_tinfo.get('breakdown'), dict) else {}
    breakdown: dict[str, Any] = {**ckpt_bd, **msum_bd}
    for split_m in (val_m, test_m):
        for k, v in split_m.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                breakdown[k.replace('/', '_')] = round(float(v), 5)
    tinfo['breakdown'] = breakdown

    # Deep-merge sample counts and update from `msum` (`train_rows`/`val_rows`/`test_rows`) when provided.
    ckpt_samples = ckpt_tinfo.get('samples') if isinstance(ckpt_tinfo.get('samples'), dict) else {}
    msum_samples = msum_tinfo.get('samples') if isinstance(msum_tinfo.get('samples'), dict) else {}
    samples: dict[str, Any] = {**ckpt_samples, **msum_samples}
    if msum.get('train_rows') is not None:
        samples['train'] = int(msum['train_rows'])
    if msum.get('val_rows') is not None:
        samples['val'] = int(msum['val_rows'])
    if msum.get('test_rows') is not None:
        samples['test'] = int(msum['test_rows'])
    tinfo['samples'] = samples
    raw_card = {
        'note': str(note or tinfo.get('note') or msum.get('note') or ''),
        'backbone': base,
        'arch': 'trigger_gate',
        'metrics': {
            'train_loss': tinfo.get('train_loss', msum.get('best_train_loss')),
            'val_loss': tinfo.get('val_loss', val_m.get('val/loss', msum.get('best_val_loss'))),
            'train_ppl': tinfo.get('train_ppl', msum.get('best_train_ppl')),
            'val_ppl': tinfo.get('val_ppl', val_m.get('val/perplexity', msum.get('best_val_ppl'))),
            'accuracy': tinfo.get('accuracy', val_m.get('val/gate_accuracy', test_m.get('test/gate_accuracy'))),
            'primary_metric': 'gate_accuracy',
            'breakdown': breakdown,
        },
        'samples': samples,
        'training': {
            k: tinfo[k]
            for k in ('stage', 'method', 'epochs', 'best_epoch', 'duration_sec', 'hyperparams')
            if k in tinfo and tinfo[k] is not None
        },
        'lineage': dict(lineage or {}),
        'runtime': {
            'benchmark_ms': benchmark,
            **({'onnx_parity_max_diff': round(float(parity_max_diff), 8)} if parity_max_diff is not None else {}),
        },
    }
    card = normalize_model_card('trigger', model_id or out_dir.name, raw_card, meta=meta, dir_path=out_dir)
    write_model_card(out_dir, card)
    print(f'wrote {out_dir}')
    return {**meta, 'benchmark': benchmark, 'model_card': card}
