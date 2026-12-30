---
license: apache-2.0
language:
- en
library_name: onnx
tags:
- onnx
- openvino
- modernbert
- ettin
- voice-assistant
- smart-home
- edge-ai
- agentic
base_model:
- jhu-clsp/ettin-encoder-17m
- jhu-clsp/ettin-encoder-32m
---

# nano-voice-agent ONNX Model Pack (Apache-2.0)

Public, zero-PII ONNX (`f32`) model weights for both the **Agentic Loop** (`TriggerGate`, `StepPlanner`, `ParamSelector`, `ReadoutSelector`) and **3-Stage Cascade** (`TriggerGate`, `EntitySelector` + Reranker, `ActionSelector`, `ReadoutSelector`), trained strictly on the synthetic 8-room / 55-entity smart-home catalog (`configs/demo_house_catalog.json`) from [`nano-voice-agent`](https://github.com/romand001/nano-voice-agent).

## Included Bundles & SHA-256 Checksums

| Bundle | Path | Backbone | Size (MB) | OpenVINO `f32` Max Diff | Weight SHA-256 (prefix) |
| --- | --- | --- | ---: | ---: | --- |
| `trigger` | `agentic/trigger/` | `jhu-clsp/ettin-encoder-17m` | 68.3 | `5.25e-06` | `4c79ae2c401c95d1...` |
| `step_planner` | `agentic/stepper/` | `jhu-clsp/ettin-encoder-32m` | 131.2 | `9.48e-06` | `5fdcdaa20718535e...` |
| `param_selector` | `agentic/set_state/` | `jhu-clsp/ettin-encoder-32m` | 134.6 | `5.95e-05` | `e6053c538ecabce2...` |
| `readout_selector` | `agentic/speak_state/` | `jhu-clsp/ettin-encoder-17m` | 70.1 | `2.12e-06` | `0af5060472d30614...` |
| `cascade_entity` | `cascade/entity/` | `jhu-clsp/ettin-encoder-32m` | 261.8 | `2.03e-05` | `01838d8e067ff502...` |
| `cascade_action` | `cascade/action/` | `jhu-clsp/ettin-encoder-32m` | 134.6 | `4.91e-04` | `edbc7646747dafb8...` |

## Headline Held-Out Evaluation (Demo House Splits)

- **Agentic Loop (400 held-out test episodes):** **90.2%** full success, **91.8%** world-state match, **98.2%** speech match, **99.0%** zero-unintended-writes, **105.7 ms** avg CPU episode latency.
- **3-Stage Cascade (same 400 held-out test episodes):** **94.2%** full success, **95.8%** world-state match, **97.8%** speech match, **98.0%** zero-unintended-writes, **45.6 ms** P50 CPU episode latency.
- **Shared TriggerGate (17M, 5,363 test rows):** **97.9%** gate accuracy, **94.8%** action F1, **0.14%** false early-drop rate.

## Usage

```bash
git clone https://github.com/romand001/nano-voice-agent.git
cd nano-voice-agent
pip install -e ".[demo]"

# Launch the interactive dual-mode web simulator (downloads weights on first run):
nano-voice-agent web --download

# Or run the CLI REPL in either architecture:
nano-voice-agent demo --download                 # Agentic Loop (default)
nano-voice-agent demo --mode cascade --download  # 3-Stage Cascade
```

## Provenance & Safety

- **Training Data:** 100% synthetic episodes generated deterministically from `configs/demo_house_catalog.json`, grouped so similar commands never appear in both training and test sets. Zero private utterances, zero household names, and zero third-party LLM outputs.
- **License:** Apache-2.0.
