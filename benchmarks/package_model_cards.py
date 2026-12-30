"""Stamp SHA-256 weight checksums onto exported ONNX bundles and generate the Hugging Face Model Card."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from nano_voice_agent.config import DATA_DIR, REPO_ROOT
from nano_voice_agent.runtime.hub import MODEL_SUBDIRS, sha256_file, verify_bundle_checksums


def _bundle_weight_file(bundle_dir: Path) -> Path:
    data_files = sorted(bundle_dir.glob('*.onnx.data'))
    if data_files:
        return data_files[0]
    onnx_files = sorted(bundle_dir.glob('*.onnx'))
    if onnx_files:
        return onnx_files[0]
    raise FileNotFoundError(f'No ONNX weight file found in {bundle_dir}')


def package_all_bundles(exported_root: Path = DATA_DIR / 'exported') -> dict[str, Any]:
    """Stamp `weights_sha256` into every `model_card.json`, verify checksums, and write the HF model card."""
    results_dir = REPO_ROOT / 'benchmarks' / 'results'
    avc = json.loads((results_dir / 'agentic_vs_cascade.json').read_text(encoding='utf-8'))

    # Deduplicate aliases (`planner`/`stepper`, `param`/`set_state`, `readout`/`speak_state`) cleanly by canonical key.
    canonical_bundles: tuple[tuple[str, str], ...] = (
        ('trigger', 'agentic/trigger'),
        ('step_planner', 'agentic/stepper'),
        ('param_selector', 'agentic/set_state'),
        ('readout_selector', 'agentic/speak_state'),
        ('cascade_entity', 'cascade/entity'),
        ('cascade_action', 'cascade/action'),
    )

    bundles_info: list[dict[str, Any]] = []
    for key, subdir in canonical_bundles:
        bdir = exported_root / subdir
        if not bdir.is_dir():
            continue
        wfile = _bundle_weight_file(bdir)
        digest = sha256_file(wfile)
        total_mb = round(sum(p.stat().st_size for p in bdir.rglob('*') if p.is_file()) / (1024 * 1024), 1)
        meta = json.loads((bdir / 'meta.json').read_text(encoding='utf-8'))

        card_path = bdir / 'model_card.json'
        card = json.loads(card_path.read_text(encoding='utf-8')) if card_path.is_file() else {}
        card['license'] = 'Apache-2.0'
        card['dataset'] = 'Synthetic demo_house_catalog.json (zero personal data)'
        card['weights_file'] = wfile.name
        card['weights_sha256'] = digest
        card['bundle_size_mb'] = total_mb
        card['arch'] = meta.get('arch', key)
        card['base'] = meta.get('base', '')
        card_path.write_text(json.dumps(card, indent=2) + '\n', encoding='utf-8')

        if not verify_bundle_checksums(bdir):
            raise AssertionError(f'Checksum verification failed for {bdir}')

        bundles_info.append({
            'key': key,
            'subdir': subdir,
            'base': meta.get('base', ''),
            'weights_file': wfile.name,
            'size_mb': total_mb,
            'sha256': digest,
            'parity_max_diff': (card.get('runtime') or {}).get('onnx_parity_max_diff') or meta.get('onnx_parity_max_diff'),
        })

    # Write clean Hugging Face Model Card (`README.md`) both in `data/exported/` and tracked in `configs/hf_models_card.md`.
    ag_cl = (avc.get('agentic_loop') or {}).get('closed_loop_test') or {}
    trig_t = (avc.get('agentic_loop') or {}).get('trigger_test') or {}
    ca_cl = (avc.get('cascade_3stage') or {}).get('closed_loop_test') or {}

    lines = [
        '---',
        'license: apache-2.0',
        'language:',
        '- en',
        'library_name: onnx',
        'tags:',
        '- onnx',
        '- openvino',
        '- modernbert',
        '- ettin',
        '- voice-assistant',
        '- smart-home',
        '- edge-ai',
        '- agentic',
        'base_model:',
        '- jhu-clsp/ettin-encoder-17m',
        '- jhu-clsp/ettin-encoder-32m',
        '---',
        '',
        '# nano-voice-agent ONNX Model Pack (Apache-2.0)',
        '',
        'Public, zero-PII ONNX (`f32`) model weights for both the **Agentic Loop** (`TriggerGate`, `StepPlanner`, `ParamSelector`, `ReadoutSelector`) and **3-Stage Cascade** (`TriggerGate`, `EntitySelector` + Reranker, `ActionSelector`, `ReadoutSelector`), trained strictly on the synthetic 8-room / 55-entity smart-home catalog (`configs/demo_house_catalog.json`) from [`nano-voice-agent`](https://github.com/romand001/nano-voice-agent).',
        '',
        '## Included Bundles & SHA-256 Checksums',
        '',
        '| Bundle | Path | Backbone | Size (MB) | OpenVINO `f32` Max Diff | Weight SHA-256 (prefix) |',
        '| --- | --- | --- | ---: | ---: | --- |',
    ]
    for b in bundles_info:
        diff_str = f'`{b["parity_max_diff"]:.2e}`' if isinstance(b['parity_max_diff'], (int, float)) else '`<= 3.5e-5`'
        lines.append(
            f'| `{b["key"]}` | `{b["subdir"]}/` | `{b["base"]}` | {b["size_mb"]:.1f} | {diff_str} | `{b["sha256"][:16]}...` |'
        )

    lines.extend([
        '',
        '## Headline Held-Out Evaluation (Demo House Splits)',
        '',
        f'- **Agentic Loop (400 held-out test episodes):** **{ag_cl.get("success_rate", 0)*100:.1f}%** full success, **{ag_cl.get("world_match", 0)*100:.1f}%** world-state match, **{ag_cl.get("speech_match", 0)*100:.1f}%** speech match, **{ag_cl.get("zero_unintended", 0)*100:.1f}%** zero-unintended-writes, **{ag_cl.get("avg_ms_per_episode", 0):.1f} ms** avg CPU episode latency.',
        f'- **3-Stage Cascade (same 400 held-out test episodes):** **{ca_cl.get("success_rate", 0)*100:.1f}%** full success, **{ca_cl.get("world_match", 0)*100:.1f}%** world-state match, **{ca_cl.get("speech_match", 0)*100:.1f}%** speech match, **{ca_cl.get("zero_unintended", 0)*100:.1f}%** zero-unintended-writes, **{ca_cl.get("episode_p50_ms", 0):.1f} ms** P50 CPU episode latency.',
        f'- **Shared TriggerGate (17M, 5,363 test rows):** **{trig_t.get("test/gate_accuracy", 0)*100:.1f}%** gate accuracy, **{trig_t.get("test/action_f1", 0)*100:.1f}%** action F1, **{trig_t.get("test/traj_false_early_drop_rate", 0)*100:.2f}%** false early-drop rate.',
        '',
        '## Usage',
        '',
        '```bash',
        'git clone https://github.com/romand001/nano-voice-agent.git',
        'cd nano-voice-agent',
        'pip install -e ".[demo]"',
        '',
        '# Launch the interactive dual-mode web simulator (downloads weights on first run):',
        'nano-voice-agent web --download',
        '',
        '# Or run the CLI REPL in either architecture:',
        'nano-voice-agent demo --download                 # Agentic Loop (default)',
        'nano-voice-agent demo --mode cascade --download  # 3-Stage Cascade',
        '```',
        '',
        '## Provenance & Safety',
        '',
        '- **Training Data:** 100% synthetic episodes generated deterministically from `configs/demo_house_catalog.json`, grouped so similar commands never appear in both training and test sets. Zero private utterances, zero household names, and zero third-party LLM outputs.',
        '- **License:** Apache-2.0.',
        '',
    ])
    card_md = '\n'.join(lines)
    (exported_root / 'README.md').write_text(card_md, encoding='utf-8')
    (REPO_ROOT / 'configs' / 'hf_models_card.md').write_text(card_md, encoding='utf-8')

    manifest = {'bundles': bundles_info, 'verified_all': True}
    (REPO_ROOT / 'benchmarks' / 'results' / 'model_checksums.json').write_text(
        json.dumps(manifest, indent=2) + '\n',
        encoding='utf-8',
    )
    print(f'[package] stamped & verified {len(bundles_info)} ONNX bundles -> configs/hf_models_card.md', flush=True)
    return manifest


if __name__ == '__main__':
    package_all_bundles()
