"""Export all Phase 2 checkpoints to ONNX (f32), verify OpenVINO parity, and run held-out test eval.

Run with an environment containing ``torch``, ``onnx``, and ``openvino`` (CPU export venv).
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import time
from typing import Any

from nano_voice_agent.config import DATA_DIR, REPO_ROOT, RUNS_DIR
from nano_voice_agent.training.agentic.export import (
    export_set_state,
    export_speak_state,
    export_stepper,
    verify_openvino_end_to_end,
)
from nano_voice_agent.training.cascade.export import (
    export_cascade_action,
    export_cascade_entity,
    verify_cascade_openvino_end_to_end,
)
from nano_voice_agent.training.trigger.export import export_trigger


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description='Export all demo-house checkpoints to OpenVINO-verified ONNX.')
    parser.add_argument('--checkpoints-dir', type=Path, default=DATA_DIR / 'checkpoints')
    parser.add_argument('--datasets-dir', type=Path, default=DATA_DIR / 'datasets')
    parser.add_argument('--out-root', type=Path, default=DATA_DIR / 'exported')
    parser.add_argument('--results-dir', type=Path, default=REPO_ROOT / 'benchmarks' / 'results')
    parser.add_argument('--benchmark-runs', type=int, default=25)
    parser.add_argument('--skip-test-eval', action='store_true')
    args = parser.parse_args()

    t_all = time.perf_counter()
    args.out_root.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    # Prefer DAgger-tuned compressed agentic checkpoint directory when available.
    agentic_dir = args.checkpoints_dir / 'agentic_compressed_dagger'
    if not (agentic_dir / 'agentic_stepper.pt').is_file():
        agentic_dir = args.checkpoints_dir / 'agentic_compressed'

    export_summary: dict[str, Any] = {
        'agentic_source_dir': str(agentic_dir.name),
        'models': {},
    }

    # 1. Export TriggerGate (17M) -> exported/agentic/trigger
    trig_ckpt = args.checkpoints_dir / 'trigger_gate.pt'
    if trig_ckpt.is_file():
        trig_metrics = _load_json_if_exists(RUNS_DIR / 'demo_trigger' / 'trigger_metrics.json')
        trig_out = args.out_root / 'agentic' / 'trigger'
        trig_meta = export_trigger(
            trig_ckpt,
            trig_out,
            benchmark_runs=args.benchmark_runs,
            note='Public demo house TriggerGate 17M',
            metrics_summary=trig_metrics,
            model_id='demo_trigger_17m',
        )
        export_summary['models']['trigger'] = {
            'dir': str(trig_out),
            'benchmark': trig_meta.get('benchmark'),
            'parity_max_diff': (trig_meta.get('model_card') or {}).get('runtime', {}).get('onnx_parity_max_diff'),
        }

    # 2. Export Agentic compressed specialists -> exported/agentic/{stepper,set_state,speak_state}
    stepper_out = args.out_root / 'agentic' / 'stepper'
    set_out = args.out_root / 'agentic' / 'set_state'
    spk_out = args.out_root / 'agentic' / 'speak_state'

    # Prefer shared ReadoutSelector trained with weather-answer negatives when available.
    shared_readout_ckpt = args.checkpoints_dir / 'cascade_v1' / 'agentic_speak_state_shared.pt'
    readout_ckpt = shared_readout_ckpt if shared_readout_ckpt.is_file() else (agentic_dir / 'agentic_speak_state.pt')

    st_meta = export_stepper(
        agentic_dir / 'agentic_stepper.pt',
        stepper_out,
        benchmark_runs=args.benchmark_runs,
        note='Public demo house StepPlanner 32M (compressed)',
        model_id='demo_step_planner_32m_compressed',
    )
    set_meta = export_set_state(
        agentic_dir / 'agentic_set_state.pt',
        set_out,
        benchmark_runs=args.benchmark_runs,
        note='Public demo house ParamSelector 32M (compressed)',
        model_id='demo_param_selector_32m_compressed',
    )
    spk_meta = export_speak_state(
        readout_ckpt,
        spk_out,
        benchmark_runs=args.benchmark_runs,
        note='Public demo house shared ReadoutSelector 17M (Agentic + Cascade, compressed)',
        model_id='demo_readout_selector_17m_compressed',
    )
    export_summary['models']['stepper_compressed'] = {
        'dir': str(stepper_out),
        'benchmark_ms': st_meta.get('benchmark_ms'),
        'context_mode': st_meta.get('context_mode'),
    }
    export_summary['models']['set_state'] = {
        'dir': str(set_out),
        'benchmark_ms': set_meta.get('benchmark_ms'),
        'context_mode': set_meta.get('context_mode'),
    }
    export_summary['models']['speak_state'] = {
        'dir': str(spk_out),
        'benchmark_ms': spk_meta.get('benchmark_ms'),
        'context_mode': spk_meta.get('context_mode'),
    }

    # 3. Export Standard-context Stepper ablation -> exported/agentic_standard/stepper
    std_ckpt = args.checkpoints_dir / 'agentic_standard' / 'agentic_stepper.pt'
    if std_ckpt.is_file():
        std_out = args.out_root / 'agentic_standard' / 'stepper'
        std_meta = export_stepper(
            std_ckpt,
            std_out,
            benchmark_runs=args.benchmark_runs,
            note='Public demo house JointStepper 32M (standard context ablation)',
            model_id='demo_stepper_32m_standard',
        )
        export_summary['models']['stepper_standard'] = {
            'dir': str(std_out),
            'benchmark_ms': std_meta.get('benchmark_ms'),
            'context_mode': std_meta.get('context_mode'),
        }

    # 4. Export 3-Stage Cascade (32M Entity + 32M Reranker + 32M ActionSelector) -> exported/cascade/{entity,action}
    cascade_ckpt_dir = args.checkpoints_dir / 'cascade_v1'
    cascade_ent_out = args.out_root / 'cascade' / 'entity'
    cascade_act_out = args.out_root / 'cascade' / 'action'
    if (cascade_ckpt_dir / 'cascade_entity.pt').is_file():
        rr_ckpt = cascade_ckpt_dir / 'cascade_entity_reranker.pt'
        c_ent_meta = export_cascade_entity(
            cascade_ckpt_dir / 'cascade_entity.pt',
            cascade_ent_out,
            reranker_checkpoint=rr_ckpt if rr_ckpt.is_file() else None,
            benchmark_runs=args.benchmark_runs,
            note='Public demo house Cascade EntitySelector 32M + Top-K Reranker 32M',
            model_id='demo_cascade_entity_32m',
        )
        export_summary['models']['cascade_entity'] = {
            'dir': str(cascade_ent_out),
            'benchmark_ms': c_ent_meta.get('benchmark_ms'),
            'parity_max_diff': c_ent_meta.get('onnx_parity_max_diff'),
        }
    if (cascade_ckpt_dir / 'cascade_action.pt').is_file():
        c_act_meta = export_cascade_action(
            cascade_ckpt_dir / 'cascade_action.pt',
            cascade_act_out,
            benchmark_runs=args.benchmark_runs,
            note='Public demo house Cascade ActionSelector 32M (arch v3 + is_status_query)',
            model_id='demo_cascade_action_32m',
        )
        export_summary['models']['cascade_action'] = {
            'dir': str(cascade_act_out),
            'benchmark_ms': c_act_meta.get('benchmark_ms'),
            'parity_max_diff': c_act_meta.get('onnx_parity_max_diff'),
        }

    # 5. Held-out 400-episode OpenVINO closed-loop test evaluation for BOTH Agentic and Cascade stacks.
    if not args.skip_test_eval:
        import torch

        bundle_path = args.datasets_dir / 'demo_agentic_compressed.pt'
        bundle = torch.load(bundle_path, map_location='cpu', weights_only=False)
        test_eps = list(bundle['test_eps'])
        print(f'\n[eval] running OpenVINO closed-loop Agentic test eval on {len(test_eps)} held-out episodes...', flush=True)
        test_eval = verify_openvino_end_to_end(
            stepper_out,
            set_out,
            spk_out,
            episodes=test_eps,
            tag='demo-test-400',
            include_specialists=True,
        )
        (args.results_dir / 'agentic_test_eval.json').write_text(
            json.dumps(test_eval, indent=2) + '\n',
            encoding='utf-8',
        )
        export_summary['agentic_test_eval_summary'] = {
            k: test_eval[k]
            for k in (
                'total',
                'passed',
                'success_rate',
                'world_match',
                'speech_match',
                'zero_unintended',
                'avg_steps',
                'avg_ms_per_episode',
                'avg_reward',
            )
            if k in test_eval
        }

        if (cascade_ent_out / 'entity.onnx').is_file() and (cascade_act_out / 'action.onnx').is_file():
            print(f'\n[eval] running OpenVINO closed-loop Cascade test eval on {len(test_eps)} held-out episodes...', flush=True)
            cascade_eval = verify_cascade_openvino_end_to_end(
                cascade_ent_out,
                cascade_act_out,
                spk_out,
                test_eps,
                threads=4,
            )
            (args.results_dir / 'cascade_test_eval.json').write_text(
                json.dumps(cascade_eval, indent=2) + '\n',
                encoding='utf-8',
            )
            export_summary['cascade_test_eval_summary'] = {
                k: cascade_eval[k]
                for k in ('episodes', 'overall_pass', 'world_match', 'speech_match', 'unintended_write_rate', 'episode_p50_ms', 'episode_p95_ms')
                if k in cascade_eval
            }

        # Smoke-test `DemoSession(allow_mock=False)` in BOTH `agentic` and `cascade` modes on all SHOWCASE_PRESETS.
        from nano_voice_agent.demo.cli import DemoSession, SHOWCASE_PRESETS

        smoke_by_mode: dict[str, Any] = {}
        for mode_name in ('agentic', 'cascade'):
            session = DemoSession(mode=mode_name, allow_mock=False)
            assert not session.using_mock_models, f'DemoSession({mode_name}) fell back to mock models!'
            preset_checks: list[dict[str, Any]] = []

            async def _run_presets() -> None:
                for label, cmd in SHOWCASE_PRESETS:
                    session.reset()
                    turn = await session.run_command(cmd)
                    preset_checks.append({
                        'label': label,
                        'command': cmd,
                        'trigger_action': turn.trigger_action,
                        'n_steps': len(turn.steps),
                        'reply': turn.reply,
                        'total_ms': turn.total_ms,
                        'n_state_diffs': len(turn.state_diff),
                    })

            asyncio.run(_run_presets())
            smoke_by_mode[mode_name] = {
                'using_mock_models': session.using_mock_models,
                'presets_passed': len(preset_checks),
                'presets': preset_checks,
            }
            print(f'[smoke] DemoSession({mode_name}, allow_mock=False) ran {len(preset_checks)} presets cleanly!', flush=True)

        export_summary['demo_session_smoke'] = smoke_by_mode
        (args.results_dir / 'demo_smoke.json').write_text(json.dumps(smoke_by_mode, indent=2) + '\n', encoding='utf-8')

    export_summary['total_sec'] = round(time.perf_counter() - t_all, 2)
    (args.results_dir / 'export_summary.json').write_text(
        json.dumps(export_summary, indent=2) + '\n',
        encoding='utf-8',
    )
    print(f'[done] export + parity + eval complete in {export_summary["total_sec"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()
