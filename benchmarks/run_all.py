"""Aggregate all Phase 2 benchmark results and run the controlled Context Compression A/B benchmark.

Produces clean, reproducible JSON artifacts and ``benchmarks/results/SUMMARY.md``:
1. ``context_compression.json``: Standard vs. Compressed ``StepPlanner`` (32M) on identical 400 test episodes.
2. ``agentic_vs_cascade.json``: Agentic Loop vs. 3-Stage Cascade apples-to-apples 400-episode comparison.
3. ``hardware_latency.json``: Combined workstation + edge-node CPU / CUDA / NPU latency matrix.
4. ``SUMMARY.md``: Human-readable Markdown tables summarizing every benchmark.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from nano_voice_agent.config import DATA_DIR, REPO_ROOT, RUNS_DIR
from nano_voice_agent.runtime.agentic.stepper import StepPlannerModel
from nano_voice_agent.training.agentic.calibration import CalibrationTracker


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding='utf-8'))


def evaluate_context_compression(
    *,
    std_bundle_path: Path,
    cmp_bundle_path: Path,
    std_stepper_dir: Path,
    cmp_stepper_dir: Path,
    out_path: Path,
) -> dict[str, Any]:
    """Compare Standard vs. Compressed context on the exact same 400 held-out test episodes."""
    report: dict[str, Any] = {'modes': {}}
    for mode, bundle_p, model_dir in (
        ('standard', std_bundle_path, std_stepper_dir),
        ('compressed', cmp_bundle_path, cmp_stepper_dir),
    ):
        if not (bundle_p.is_file() and (model_dir / 'stepper.onnx').is_file()):
            continue
        bundle = torch.load(bundle_p, map_location='cpu', weights_only=False)
        test_s = list(bundle['test_s'])
        stepper = StepPlannerModel(model_dir=model_dir, threads=4)

        ctx_tok_lens: list[int] = []
        tot_tok_lens: list[int] = []
        lat_ms: list[float] = []
        passed = 0
        by_op_ok: dict[str, int] = {}
        by_op_tot: dict[str, int] = {}
        cal = CalibrationTracker()

        # Warm up OpenVINO execution graph on the first 5 test examples.
        for ex in test_s[:5]:
            stepper.predict(ex.context, ex.candidates)

        for ex in test_s:
            c_len = len(stepper._tokenizer(ex.context))
            t_len = c_len + stepper._get_compiled_tail(ex.candidates).tail_len + 3
            ctx_tok_lens.append(c_len)
            tot_tok_lens.append(t_len)
            t0 = time.perf_counter()
            pred, probs = stepper.predict_scored(ex.context, ex.candidates)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)

            if ex.target_op in ('stop', 'answer'):
                ok = pred.op == ex.target_op
                t_key = (ex.target_op, None)
            else:
                ok = (pred.op == ex.target_op) and (pred.entity_id == ex.target_entity_id)
                t_key = (ex.target_op, ex.target_entity_id)

            valid_keys: list[tuple[str, str | None]] = [('stop', None), ('answer', None)]
            for cand in ex.candidates:
                if cand.can_get:
                    valid_keys.append(('get_state', cand.entity_id))
                if cand.can_set:
                    valid_keys.append(('set_state', cand.entity_id))
                if cand.can_speak:
                    valid_keys.append(('speak_state', cand.entity_id))
            if t_key not in valid_keys:
                valid_keys.append(t_key)
            p_vec = [float(probs.get(k, 1e-12)) for k in valid_keys]
            cal.add_categorical_probs(p_vec, valid_keys.index(t_key))

            passed += int(ok)
            by_op_tot[ex.target_op] = by_op_tot.get(ex.target_op, 0) + 1
            by_op_ok[ex.target_op] = by_op_ok.get(ex.target_op, 0) + int(ok)

        cs = cal.summarize()
        ctx_arr = np.asarray(ctx_tok_lens, dtype=np.float64)
        tot_arr = np.asarray(tot_tok_lens, dtype=np.float64)
        lat_arr = np.asarray(lat_ms, dtype=np.float64)
        report['modes'][mode] = {
            'n_steps': len(test_s),
            'accuracy': round(passed / max(1, len(test_s)), 4),
            'perplexity': round(float(cs['ppl']), 4),
            'calibrated_perplexity': round(float(cs['calibrated_ppl']), 4),
            'ece': round(float(cs['ece']), 4),
            'context_tokens_mean': round(float(ctx_arr.mean()), 1),
            'tokens_mean': round(float(tot_arr.mean()), 1),
            'tokens_p50': round(float(np.percentile(tot_arr, 50)), 1),
            'tokens_p95': round(float(np.percentile(tot_arr, 95)), 1),
            'cpu_latency_p50_ms': round(float(np.percentile(lat_arr, 50)), 2),
            'cpu_latency_p95_ms': round(float(np.percentile(lat_arr, 95)), 2),
            'by_op': {
                op: round(by_op_ok.get(op, 0) / max(1, cnt), 4)
                for op, cnt in sorted(by_op_tot.items())
            },
        }

    # Compute exact compression savings deltas when both modes are present.
    if 'standard' in report['modes'] and 'compressed' in report['modes']:
        s = report['modes']['standard']
        c = report['modes']['compressed']
        report['deltas'] = {
            'token_reduction_pct': round((1.0 - c['tokens_mean'] / max(1e-6, s['tokens_mean'])) * 100.0, 1),
            'p50_latency_speedup_x': round(s['cpu_latency_p50_ms'] / max(1e-6, c['cpu_latency_p50_ms']), 2),
            'accuracy_delta_pp': round((c['accuracy'] - s['accuracy']) * 100.0, 2),
        }

    out_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'[bench] wrote {out_path}', flush=True)
    return report


def build_agentic_vs_cascade(
    results_dir: Path,
    *,
    trigger_metrics_path: Path,
    out_path: Path,
) -> dict[str, Any]:
    """Assemble apples-to-apples comparison of Agentic Loop vs. 3-Stage Cascade on the same 400 test episodes."""
    agentic_eval = _load_json(results_dir / 'agentic_test_eval.json')
    cascade_eval = _load_json(results_dir / 'cascade_test_eval.json')
    trig_m = _load_json(trigger_metrics_path)

    report = {
        'agentic_loop': {
            'total_params_m': 98,
            'active_params_per_step_m': '17-32',
            'models': {
                'trigger_gate': 'ettin-encoder-17m',
                'step_planner': 'ettin-encoder-32m',
                'param_selector': 'ettin-encoder-32m',
                'readout_selector': 'ettin-encoder-17m',
            },
            'closed_loop_test': {
                k: agentic_eval.get(k)
                for k in (
                    'total', 'passed', 'success_rate', 'world_match', 'speech_match',
                    'zero_unintended', 'avg_ms_per_episode', 'avg_reward',
                )
                if k in agentic_eval
            },
            'by_domain': agentic_eval.get('by_domain', {}),
            'by_pattern': agentic_eval.get('by_pattern', {}),
            'per_specialist': agentic_eval.get('per_specialist', {}),
            'trigger_test': trig_m.get('test', {}),
        },
        'cascade_3stage': {
            'total_params_m': 130,
            'active_params_per_step_m': '17-32',
            'models': {
                'trigger_gate': 'ettin-encoder-17m',
                'entity_bi_encoder': 'ettin-encoder-32m',
                'entity_reranker': 'ettin-encoder-32m',
                'action_selector': 'ettin-encoder-32m',
                'readout_selector': 'ettin-encoder-17m',
            },
            'closed_loop_test': {
                'total': cascade_eval.get('episodes'),
                'success_rate': cascade_eval.get('overall_pass'),
                'world_match': cascade_eval.get('world_match'),
                'speech_match': cascade_eval.get('speech_match'),
                'zero_unintended': round(1.0 - float(cascade_eval.get('unintended_write_rate', 0.0)), 5),
                'unintended_write_rate': cascade_eval.get('unintended_write_rate'),
                'llm_answer_rate': cascade_eval.get('llm_answer_rate'),
                'episode_p50_ms': cascade_eval.get('episode_p50_ms'),
                'episode_p95_ms': cascade_eval.get('episode_p95_ms'),
            },
            'by_family': cascade_eval.get('by_family', {}),
            'by_category': cascade_eval.get('by_category', {}),
        },
    }
    out_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'[bench] wrote {out_path}', flush=True)
    return report


def write_markdown_summary(results_dir: Path) -> None:
    """Render concise Markdown benchmark tables into `benchmarks/results/SUMMARY.md`."""
    avc = _load_json(results_dir / 'agentic_vs_cascade.json')
    cc = _load_json(results_dir / 'context_compression.json')
    rl_c = _load_json(results_dir / 'rl_ablation_constrained.json')
    rl_v = _load_json(results_dir / 'rl_ablation_converged.json')
    hw = _load_json(results_dir / 'hardware_latency.json')

    lines: list[str] = [
        '# Core Benchmark Suite Results',
        '',
        '> Generated cleanly from synthetic zero-leakage datasets on `configs/demo_house_catalog.json`.',
        '',
    ]

    # 1. Agentic Loop vs 3-Stage Cascade apples-to-apples summary
    ag = avc.get('agentic_loop', {})
    ag_cl = ag.get('closed_loop_test', {})
    tr = ag.get('trigger_test', {})
    ca = avc.get('cascade_3stage', {})
    ca_cl = ca.get('closed_loop_test', {})
    lines.extend([
        '## 1. Agentic Loop vs. 3-Stage Cascade (Identical 400 Held-Out Episodes)',
        '',
        '| System | Params (Active) | Held-Out Primary Metric | Safety / Latency |',
        '| --- | --- | --- | --- |',
        f'| **Agentic Loop** (`TriggerGate` + `StepPlanner` + `ParamSelector` + `ReadoutSelector`) | 98M (17M-32M/step) | Full Success: **{ag_cl.get("success_rate", 0)*100:.1f}%**, World: **{ag_cl.get("world_match", 0)*100:.1f}%**, Speech: **{ag_cl.get("speech_match", 0)*100:.1f}%** ({ag_cl.get("total", 0)} eps) | Zero unintended writes: **{ag_cl.get("zero_unintended", 0)*100:.1f}%**, Avg episode: **{ag_cl.get("avg_ms_per_episode", 0):.1f} ms** |',
        f'| **3-Stage Cascade** (`TriggerGate` + `EntitySelector`/Reranker + `ActionSelector` + `ReadoutSelector`) | 130M (17M-32M/step) | Full Success: **{ca_cl.get("success_rate", 0)*100:.1f}%**, World: **{ca_cl.get("world_match", 0)*100:.1f}%**, Speech: **{ca_cl.get("speech_match", 0)*100:.1f}%** ({ca_cl.get("total", 0)} eps) | Zero unintended writes: **{ca_cl.get("zero_unintended", 0)*100:.1f}%**, Episode P50/P95: **{ca_cl.get("episode_p50_ms", 0):.1f} / {ca_cl.get("episode_p95_ms", 0):.1f} ms** |',
        f'| **Shared TriggerGate (17M)** | 17M | Gate Acc: **{tr.get("test/gate_accuracy", 0)*100:.1f}%**, Action F1: **{tr.get("test/action_f1", 0)*100:.1f}%** | False early drop: **{tr.get("test/traj_false_early_drop_rate", 0)*100:.2f}%**, Accidental F1: **{tr.get("test/accidental_f1", 0)*100:.1f}%** |',
        '',
    ])

    # 2. Context Compression A/B
    modes = cc.get('modes', {})
    if modes:
        lines.extend([
            '## 2. Context Compression A/B (`StepPlanner` 32M on 400 Held-Out Episodes)',
            '',
            '| Context Mode | Mean Tokens | P95 Tokens | Step Accuracy | Calibrated PPL | CPU P50 (ms) | CPU P95 (ms) |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
        ])
        for mname in ('standard', 'compressed'):
            m = modes.get(mname)
            if not m:
                continue
            lines.append(
                f'| `{mname}` | {m["tokens_mean"]:.1f} | {m["tokens_p95"]:.1f} | '
                f'{m["accuracy"]*100:.2f}% | {m["calibrated_perplexity"]:.3f} | '
                f'{m["cpu_latency_p50_ms"]:.2f} | {m["cpu_latency_p95_ms"]:.2f} |'
            )
        if 'deltas' in cc:
            d = cc['deltas']
            lines.append('')
            lines.append(
                f'- **Token reduction:** `{d["token_reduction_pct"]:.1f}%` fewer tokens · '
                f'**CPU speedup:** `{d["p50_latency_speedup_x"]:.2f}x` faster P50 · '
                f'**Accuracy delta:** `{d["accuracy_delta_pp"]:+.2f} pp`'
            )
        lines.append('')

    # 3. 5-Algorithm RL Ablation
    if rl_c.get('algorithms'):
        lines.extend([
            '## 3. RL Head-to-Head Ablation (GRPO, RLOO, DAPO, CISPO, AWR)',
            '',
            '### Experiment A — Constrained Base Stepper',
            '',
            '| Algorithm | Pre World Match | Best World Match | Delta (pp) | Reward Delta | Updates | Wall Time (s) |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
        ])
        for algo, row in rl_c['algorithms'].items():
            pre_w = row['pre_eval'].get('world_match', 0.0) * 100.0
            best_w = row['best_eval'].get('world_match', 0.0) * 100.0
            lines.append(
                f'| **{algo.upper()}** | {pre_w:.1f}% | {best_w:.1f}% | '
                f'{row["delta_world_match"]*100:+.2f} | {row["delta_mean_reward"]:+.4f} | '
                f'{row["updates"]} | {row["elapsed_sec"]:.1f} |'
            )
        lines.append('')

    if rl_v.get('algorithms'):
        lines.extend([
            '### Experiment B — Converged SFT + DAgger Stepper (Monotonic Rollback Verification)',
            '',
            '| Algorithm | Pre World Match | Best World Match | Delta (pp) | Rolled Back | Updates |',
            '| --- | ---: | ---: | ---: | :---: | ---: |',
        ])
        for algo, row in rl_v['algorithms'].items():
            pre_w = row['pre_eval'].get('world_match', 0.0) * 100.0
            best_w = row['best_eval'].get('world_match', 0.0) * 100.0
            lines.append(
                f'| **{algo.upper()}** | {pre_w:.1f}% | {best_w:.1f}% | '
                f'{row["delta_world_match"]*100:+.2f} | {"Yes" if row["rolled_back"] else "No"} | {row["updates"]} |'
            )
        lines.append('')

    # 4. Hardware latency matrix
    hosts = hw.get('hosts', {})
    if hosts:
        lines.extend([
            '## 4. Multi-Backend Inference Latency Matrix (Batch = 1)',
            '',
            '| Host / Backend | Model | Seq Len | P50 (ms) | P95 (ms) | Notes |',
            '| --- | --- | ---: | ---: | ---: | --- |',
        ])
        for host_name, hdata in hosts.items():
            for mkey, mval in (hdata.get('models') or {}).items():
                for backend_key, blabel in (
                    ('openvino_cpu', 'OpenVINO CPU'),
                    ('ort_cuda', 'ORT CUDA'),
                ):
                    bdata = mval.get(backend_key)
                    if not isinstance(bdata, dict) or bdata.get('available') is False:
                        continue
                    for sk, sv in bdata.items():
                        if not isinstance(sv, dict) or 'p50_ms' not in sv:
                            continue
                        lines.append(
                            f'| {host_name} ({blabel}) | `{mkey}` | {sk} ({sv.get("seq_len", "?")}) | '
                            f'{sv["p50_ms"]:.2f} | {sv["p95_ms"]:.2f} | — |'
                        )
                npu = mval.get('openvino_npu')
                if isinstance(npu, dict) and npu.get('available'):
                    for sk, sv in (npu.get('with_strip_isnan_select') or {}).items():
                        raw_sv = (npu.get('without_rewrite') or {}).get(sk, {})
                        raw_note = (
                            'raw NPU fence timeout (ZE_RESULT_NOT_READY)'
                            if not raw_sv.get('ok')
                            else f'raw p50={raw_sv.get("p50_ms")}ms ({sv.get("speedup_vs_raw_x", "?")}x speedup)'
                        )
                        if sv.get('ok'):
                            lines.append(
                                f'| {host_name} (Intel NPU) | `{mkey}` | {sk} ({sv.get("seq_len", "?")}) | '
                                f'{sv["p50_ms"]:.2f} | {sv["p95_ms"]:.2f} | '
                                f'stripped {sv.get("stripped_nodes", 0)} `IsNaN+Select` ({raw_note}) |'
                            )
                        else:
                            lines.append(
                                f'| {host_name} (Intel NPU) | `{mkey}` | {sk} ({sv.get("seq_len", "?")}) | '
                                f'— | — | {sv.get("error", "error")[:80]} |'
                            )
        lines.append('')

    out_md = results_dir / 'SUMMARY.md'
    out_md.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'[bench] wrote {out_md}', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description='Run context compression A/B and consolidate all Phase 2 results.')
    parser.add_argument('--datasets-dir', type=Path, default=DATA_DIR / 'datasets')
    parser.add_argument('--exported-dir', type=Path, default=DATA_DIR / 'exported')
    parser.add_argument('--results-dir', type=Path, default=REPO_ROOT / 'benchmarks' / 'results')
    parser.add_argument('--hardware-jsons', nargs='*', type=Path, default=[])
    parser.add_argument('--reuse-compression', action='store_true', help='Reuse existing context_compression.json')
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    if not (args.reuse_compression and (args.results_dir / 'context_compression.json').is_file()):
        evaluate_context_compression(
            std_bundle_path=args.datasets_dir / 'demo_agentic_standard.pt',
            cmp_bundle_path=args.datasets_dir / 'demo_agentic_compressed.pt',
            std_stepper_dir=args.exported_dir / 'agentic_standard' / 'stepper',
            cmp_stepper_dir=args.exported_dir / 'agentic' / 'stepper',
            out_path=args.results_dir / 'context_compression.json',
        )
    build_agentic_vs_cascade(
        args.results_dir,
        trigger_metrics_path=RUNS_DIR / 'demo_trigger' / 'trigger_metrics.json',
        out_path=args.results_dir / 'agentic_vs_cascade.json',
    )

    if args.hardware_jsons:
        merged: dict[str, Any] = {'hosts': {}}
        for hp in args.hardware_jsons:
            if hp.is_file():
                d = _load_json(hp)
                merged['hosts'][str(d.get('host_label') or hp.stem)] = d
        (args.results_dir / 'hardware_latency.json').write_text(
            json.dumps(merged, indent=2) + '\n',
            encoding='utf-8',
        )
        print(f'[bench] wrote {args.results_dir / "hardware_latency.json"}', flush=True)

    write_markdown_summary(args.results_dir)


if __name__ == '__main__':
    main()
