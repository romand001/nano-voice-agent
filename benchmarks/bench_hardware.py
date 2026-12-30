"""Standalone multi-backend ONNX latency benchmark (OpenVINO CPU, ORT CUDA, Intel NPU).

Measures batch=1 p50/p95 latency across realistic sequence lengths for all exported
``nano-voice-agent`` ONNX models, and benchmarks the Intel Arrow Lake NPU
``strip_isnan_select()`` IR rewrite (comparing raw ONNX vs. rewritten OpenVINO IR).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import time
from typing import Any

import numpy as np


def _make_feed(arch: str, seq_len: int, *, n_extra: int) -> dict[str, np.ndarray]:
    """Build exact valid batch=1 input tensors matching each exported ONNX graph's contract."""
    rng = np.random.default_rng(2026 + seq_len + n_extra)
    ids = rng.integers(10, 500, size=(1, seq_len), dtype=np.int64)
    mask = np.ones((1, seq_len), dtype=np.int64)

    if arch in ('trigger', 'cascade_entity'):
        return {'input_ids': ids, 'attention_mask': mask}

    p_ctx = min(48, max(8, seq_len // 4))
    cmask = np.concatenate(
        [np.ones((1, p_ctx), dtype=np.int64), np.zeros((1, seq_len - p_ctx), dtype=np.int64)],
        axis=1,
    )
    if arch in ('stepper', 'step_planner'):
        gpos = np.array([[p_ctx, p_ctx + 2]], dtype=np.int64)
        epos = np.linspace(p_ctx + 4, seq_len - 2, n_extra).astype(np.int64).reshape(1, n_extra)
        return {
            'input_ids': ids,
            'attention_mask': mask,
            'ctx_mask': cmask,
            'global_pos': gpos,
            'ent_pos': epos,
        }
    if arch == 'cascade_reranker':
        cpos = np.linspace(p_ctx + 2, seq_len - 2, n_extra).astype(np.int64).reshape(1, n_extra)
        return {
            'input_ids': ids,
            'attention_mask': mask,
            'ctx_mask': cmask,
            'cand_pos': cpos,
        }
    if arch in ('set_state', 'param_selector', 'cascade_action'):
        mpos = np.linspace(p_ctx + 2, seq_len - 2, n_extra).astype(np.int64).reshape(1, n_extra)
        qpos = np.full((1, n_extra), p_ctx + 1, dtype=np.int64)
        return {
            'input_ids': ids,
            'attention_mask': mask,
            'ctx_mask': cmask,
            'marker_pos': mpos,
            'q_pos': qpos,
        }
    if arch in ('speak_state', 'readout_selector'):
        mpos = np.linspace(p_ctx + 1, seq_len - 2, n_extra).astype(np.int64).reshape(1, n_extra)
        return {
            'input_ids': ids,
            'attention_mask': mask,
            'ctx_mask': cmask,
            'marker_pos': mpos,
        }
    raise ValueError(f'Unknown arch {arch!r}')


def _time_callable(fn, *, warmup: int = 5, runs: int = 30, slow_ms: float = 500.0) -> dict[str, float]:
    t_first = time.perf_counter()
    fn()
    first_ms = (time.perf_counter() - t_first) * 1000.0
    eff_warmup = 1 if first_ms >= slow_ms else max(1, warmup - 1)
    eff_runs = min(runs, 5) if first_ms >= slow_ms else runs
    for _ in range(eff_warmup):
        fn()
    times_ms: list[float] = []
    for _ in range(eff_runs):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        'p50_ms': round(float(np.percentile(arr, 50)), 2),
        'p95_ms': round(float(np.percentile(arr, 95)), 2),
        'mean_ms': round(float(arr.mean()), 2),
        'runs': eff_runs,
    }


def strip_isnan_select_ir(model: Any) -> int:
    """Bypass ModernBERT attention `Select(IsNaN(softmax), 0.0, softmax)` -> `softmax` for NPU DPU execution."""
    replaced = 0
    for op in list(model.get_ops()):
        if op.get_type_name() != 'Select':
            continue
        if op.input_value(0).get_node().get_type_name() != 'IsNaN':
            continue
        softmax_out = op.input_value(2)
        for target in list(op.output(0).get_target_inputs()):
            target.replace_source_output(softmax_out)
        replaced += 1
    if replaced:
        model.validate_nodes_and_infer_types()
    return replaced


def bench_openvino_cpu(
    onnx_path: Path,
    arch: str,
    shapes: list[tuple[str, int, int]],
    *,
    threads: int,
    runs: int,
) -> dict[str, Any]:
    import openvino as ov

    core = ov.Core()
    model = core.read_model(str(onnx_path))
    compiled = core.compile_model(
        model,
        'CPU',
        {
            'PERFORMANCE_HINT': 'LATENCY',
            'INFERENCE_NUM_THREADS': str(threads),
            'ENABLE_HYPER_THREADING': False,
            'INFERENCE_PRECISION_HINT': 'f32',
        },
    )
    req = compiled.create_infer_request()
    out: dict[str, Any] = {}
    for label, sl, n_extra in shapes:
        feed = _make_feed(arch, sl, n_extra=n_extra)
        out[label] = {'seq_len': sl, **_time_callable(lambda f=feed: req.infer(f), runs=runs)}
    return out


def bench_ort_cuda(
    onnx_path: Path,
    arch: str,
    shapes: list[tuple[str, int, int]],
    *,
    runs: int,
) -> dict[str, Any]:
    import onnxruntime as ort

    avail = ort.get_available_providers()
    if 'CUDAExecutionProvider' not in avail:
        return {'available': False, 'providers': avail}
    try:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=['CUDAExecutionProvider'])
        if 'CUDAExecutionProvider' not in sess.get_providers():
            return {'available': False, 'error': f'CUDA provider fell back to {sess.get_providers()}'}
        out: dict[str, Any] = {'available': True}
        for label, sl, n_extra in shapes:
            feed = _make_feed(arch, sl, n_extra=n_extra)
            out[label] = {'seq_len': sl, **_time_callable(lambda f=feed: sess.run(None, f), warmup=8, runs=runs)}
        return out
    except Exception as exc:
        return {'available': False, 'error': str(exc).splitlines()[0][:200]}


def bench_openvino_npu(
    onnx_path: Path,
    arch: str,
    shapes: list[tuple[str, int, int]],
    *,
    runs: int,
    raw_timeout_sec: int = 60,
) -> dict[str, Any]:
    """Benchmark Intel NPU with static shapes, comparing raw ONNX vs. `strip_isnan_select()` rewrite."""
    import openvino as ov
    import signal

    core = ov.Core()
    if 'NPU' not in core.available_devices:
        return {'available': False, 'devices': list(core.available_devices)}

    has_alarm = hasattr(signal, 'SIGALRM')

    def _on_alarm(signum, frame):
        raise TimeoutError(f'exceeded {raw_timeout_sec}s timeout')

    res: dict[str, Any] = {'available': True, 'without_rewrite': {}, 'with_strip_isnan_select': {}}
    for label, sl, n_extra in shapes:
        feed = _make_feed(arch, sl, n_extra=n_extra)
        static_shapes = {k: list(v.shape) for k, v in feed.items()}

        # 1. Rewritten IR with `strip_isnan_select()` first (fast DPU native path).
        rw_out0 = None
        try:
            print(f'  [npu:rewritten] {onnx_path.name} {label}...', flush=True)
            m_rw = core.read_model(str(onnx_path))
            stripped = strip_isnan_select_ir(m_rw)
            m_rw.reshape(static_shapes)
            t_c0 = time.perf_counter()
            c_rw = core.compile_model(m_rw, 'NPU', {'PERFORMANCE_HINT': 'LATENCY'})
            compile_ms = round((time.perf_counter() - t_c0) * 1000.0, 1)
            req = c_rw.create_infer_request()
            timing = _time_callable(lambda f=feed, r=req: r.infer(f), warmup=5, runs=runs)
            rw_out0 = req.get_output_tensor(0).data.copy()
            print(f'    -> p50={timing["p50_ms"]}ms (stripped {stripped} IsNaN+Select, compile={compile_ms}ms)', flush=True)
            res['with_strip_isnan_select'][label] = {
                'ok': True,
                'seq_len': sl,
                'stripped_nodes': stripped,
                'compile_ms': compile_ms,
                **timing,
            }
        except Exception as exc:
            res['with_strip_isnan_select'][label] = {'ok': False, 'seq_len': sl, 'error': str(exc).splitlines()[0][:200]}

        # 2. Raw ONNX without IR rewrite (IsNaN+Select spills attention to SHAVE DSPs on Arrow Lake NPU).
        raw_out0 = None
        prev_handler = signal.signal(signal.SIGALRM, _on_alarm) if has_alarm else None
        try:
            print(f'  [npu:raw]       {onnx_path.name} {label}...', flush=True)
            if has_alarm and raw_timeout_sec > 0:
                signal.alarm(raw_timeout_sec)
            m_raw = core.read_model(str(onnx_path))
            m_raw.reshape(static_shapes)
            t_c0 = time.perf_counter()
            c_raw = core.compile_model(m_raw, 'NPU', {'PERFORMANCE_HINT': 'LATENCY'})
            compile_ms = round((time.perf_counter() - t_c0) * 1000.0, 1)
            req = c_raw.create_infer_request()
            timing = _time_callable(lambda f=feed, r=req: r.infer(f), warmup=3, runs=min(runs, 15))
            raw_out0 = req.get_output_tensor(0).data.copy()
            if has_alarm:
                signal.alarm(0)
            print(f'    -> raw p50={timing["p50_ms"]}ms (compile={compile_ms}ms)', flush=True)
            res['without_rewrite'][label] = {'ok': True, 'seq_len': sl, 'compile_ms': compile_ms, **timing}
        except Exception as exc:
            try:
                if has_alarm:
                    signal.alarm(0)
            except TimeoutError:
                pass
            print(f'    -> raw failed/timed out: {exc}', flush=True)
            res['without_rewrite'][label] = {'ok': False, 'seq_len': sl, 'error': str(exc).splitlines()[0][:200]}
        finally:
            if has_alarm and prev_handler is not None:
                try:
                    signal.alarm(0)
                except TimeoutError:
                    pass
                signal.signal(signal.SIGALRM, prev_handler)

        # Attach parity & speedup ratios onto rewritten entry when both ran cleanly.
        rw_entry = res['with_strip_isnan_select'].get(label, {})
        raw_entry = res['without_rewrite'].get(label, {})
        if rw_entry.get('ok') and raw_entry.get('ok'):
            if raw_out0 is not None and rw_out0 is not None and raw_out0.shape == rw_out0.shape:
                rw_entry['parity_vs_raw_max_diff'] = round(float(np.abs(rw_out0 - raw_out0).max()), 6)
            if raw_entry.get('p50_ms', 0) > 0 and rw_entry.get('p50_ms', 0) > 0:
                rw_entry['speedup_vs_raw_x'] = round(raw_entry['p50_ms'] / rw_entry['p50_ms'], 2)

    return res


def main() -> None:
    parser = argparse.ArgumentParser(description='Benchmark exported ONNX models on CPU, CUDA, and Intel NPU.')
    parser.add_argument('--models-root', type=Path, required=True)
    parser.add_argument('--label', default=platform.node() or 'host')
    parser.add_argument('--backends', nargs='+', choices=('cpu', 'cuda', 'npu'), default=['cpu'])
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--runs', type=int, default=30)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    # Realistic operating shapes matching the 55-entity demo house runtime workloads (Agentic + Cascade).
    specs: list[tuple[str, str, Path, list[tuple[str, int, int]]]] = [
        ('trigger_17m', 'trigger', args.models_root / 'agentic' / 'trigger' / 'trigger.onnx', [
            ('seq_16', 16, 0),
            ('seq_48', 48, 0),
        ]),
        ('step_planner_32m_compressed', 'step_planner', args.models_root / 'agentic' / 'stepper' / 'stepper.onnx', [
            ('home_55_cmp_s420', 420, 55),
        ]),
        ('step_planner_32m_standard', 'step_planner', args.models_root / 'agentic_standard' / 'stepper' / 'stepper.onnx', [
            ('home_55_std_s680', 680, 55),
        ]),
        ('param_selector_32m', 'param_selector', args.models_root / 'agentic' / 'set_state' / 'set_state.onnx', [
            ('light_s260', 260, 25),
            ('media_s380', 380, 62),
        ]),
        ('readout_selector_17m', 'readout_selector', args.models_root / 'agentic' / 'speak_state' / 'speak_state.onnx', [
            ('readout_s120', 120, 6),
        ]),
        ('cascade_entity_32m', 'cascade_entity', args.models_root / 'cascade' / 'entity' / 'entity.onnx', [
            ('query_s32', 32, 0),
            ('query_s64', 64, 0),
        ]),
        ('cascade_reranker_32m', 'cascade_reranker', args.models_root / 'cascade' / 'entity' / 'entity_reranker.onnx', [
            ('rerank_k6_s128', 128, 7),
            ('rerank_k6_s192', 192, 7),
        ]),
        ('cascade_action_32m', 'cascade_action', args.models_root / 'cascade' / 'action' / 'action.onnx', [
            ('light_s260', 260, 26),
            ('media_s380', 380, 63),
        ]),
    ]

    report: dict[str, Any] = {
        'host_label': args.label,
        'platform': platform.platform(),
        'processor': platform.processor(),
        'threads': args.threads,
        'runs': args.runs,
        'models': {},
    }

    for key, arch, onnx_path, shapes in specs:
        if not onnx_path.is_file():
            print(f'[skip] missing {onnx_path}', flush=True)
            continue
        entry: dict[str, Any] = {'onnx_file': onnx_path.name, 'arch': arch}
        if 'cpu' in args.backends:
            print(f'[cpu] {key}...', flush=True)
            entry['openvino_cpu'] = bench_openvino_cpu(onnx_path, arch, shapes, threads=args.threads, runs=args.runs)
        if 'cuda' in args.backends:
            print(f'[cuda] {key}...', flush=True)
            entry['ort_cuda'] = bench_ort_cuda(onnx_path, arch, shapes, runs=args.runs)
        if 'npu' in args.backends:
            print(f'[npu] {key}...', flush=True)
            entry['openvino_npu'] = bench_openvino_npu(onnx_path, arch, shapes, runs=args.runs)
        report['models'][key] = entry

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'[done] wrote hardware benchmark -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
