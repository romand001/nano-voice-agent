# nano-voice-agent

`nano-voice-agent` is an agentic system powered by encoder models, trained to listen to voice commands and take actions on every word in real time. It includes two architectures: a 3-stage cascade optimized for smart home control, and an exploratory agentic loop able to read and write the environment's state and carry out multi-step tasks.

You can try out both architectures with already-trained models in the included smart home simulation. See the [interactive CLI REPL + web UI](#quickstart).

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](./pyproject.toml)
[![CI](https://github.com/romand001/nano-voice-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/romand001/nano-voice-agent/actions/workflows/ci.yml)
[![Hugging Face Models](https://img.shields.io/badge/HF%20Models-ONNX%20f32-FFD21E.svg)](https://huggingface.co/romand001/nano-voice-agent-models)
[![Technical Report](https://img.shields.io/badge/Docs-Site%20%26%20PDF%20Report-6E56CF.svg)](https://romand001.github.io/nano-voice-agent/)

<p align="center">
  <img src="./docs/assets/demo_walkthrough.gif" alt="Interactive smart home simulator running local encoder models on CPU" width="960" />
</p>

## Motivation
LLM-powered agentic systems excel at complex, open-ended tasks, but their local compute requirements are prohibitive for many applications such as smart home control. The models are large enough to hold diverse information, understand how to generate language, and use it to carry out tasks. When the application does not require vast knowledge, complex reasoning, or text generation, the model(s) can be orders of magnitude smaller with minimal performance degradation. Furthermore, the flexible output format of LLMs can prove to be a downside when the set of possible actions is small and easily presentable to the model.

## 3-Stage Cascade
The **3-Stage Cascade** is a feed-forward pipeline whose architecture is explicitly designed for maximum speed and accuracy in smart home control. Rather than relying on a general-purpose agent, it shows how a well-defined use case can be replaced with a custom chain of small encoder models (`17M`–`32M` each) that runs end-to-end in tens of milliseconds on CPU, GPU, or NPU.

1. **`TriggerGate` (17M)** runs on every incoming word from speech recognition, allowing commands to fire as soon as a clause is complete and silently ignoring false activations. On each word it picks from 5 choices:
   - `wait` - keep listening
   - `execute_now` - act on the active clause immediately
   - `execute_prev` - act on the previous clause when the user has started a new one
   - `conversation` - escalate to an LLM
   - `accidental` - end the session, accidental activation
2. **`EntitySelector` (32M + 32M)** identifies which devices the command refers to. All home devices are pre-encoded once at startup, so at runtime a fast retrieval encoder pulls the closest candidates and a reranker chooses the exact target set (zero, one, or multiple devices). If nothing matches by the end of a turn, the request falls back to an LLM.
3. **`ActionSelector` (32M)** decides what to do with each selected device. Before it runs, the harness fetches the current state of each selected device in parallel and runs a single batched pass. Having each target device's live state up front lets the pipeline handle relative changes (*"make the kitchen lights brighter"*), while also pulling open-ended values like unseen song or movie titles straight from the command. It also recognizes when the user is only asking about a device's status rather than changing it.
4. **`ReadoutSelector` (17M)** handles read-only devices (such as weather) and status questions by choosing which live fields to read back directly, avoiding an LLM call when text generation isn't needed. Only open-ended questions or complex forecasts escalate to an LLM.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./docs/assets/cascade-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./docs/assets/cascade-light.svg" />
    <img alt="3-Stage Cascade harness diagram" src="./docs/assets/cascade-dark.svg" width="880" />
  </picture>
</p>

Because the stages are fixed and target devices have to be chosen from the spoken command alone before any state is read, the cascade is fast and reliable whenever the target devices are clear upfront, but it cannot explore the environment first. Requests that depend on discovering state before deciding what to act on (like *"dim whichever lights are currently on in the kitchen"*) are where the agentic loop comes in.

## Agentic Loop
The **Agentic Loop** takes the opposite approach: instead of hardcoding a fixed pipeline, it gives small encoder models (`17M`–`32M` each) control over the sequence of actions to take. Its purpose is to showcase generalization and emergent agentic capabilities learned through training. Even without a large generative model, small encoders can learn when to inspect the environment, react to what they find, and carry out multi-step tasks.

1. **`TriggerGate` (17M)** is the same word-by-word streaming gate used by the cascade. It triggers the start of an agentic loop.
2. **`StepPlanner` (32M)** drives the loop. On each step, it reads the user's command, the history of actions and readings taken so far, and the list of available home devices, then chooses the next operation: 
    - `get_state` - fetch a device's current state
    - `set_state` - update a device's state
    - `speak_state` - read a device's state back to the user
    - `answer` - hand off to an LLM
    - `stop` - end the turn

    Because these decisions happen iteratively, the model learns to check state before acting, chain multiple steps together, filter devices based on what is actually on, or adapt if an action fails.
3. **`ParamSelector` (32M)** fills in the concrete settings whenever `StepPlanner` chooses `set_state`. Rather than generating free-form text or JSON, it selects directly from that device's valid options (power, brightness, volume, input, etc.) and pulls open-ended values like unseen media titles straight out of the command.
4. **`ReadoutSelector` (17M)** is the same shared readout model used by the cascade, picking which live attributes to speak back directly when `StepPlanner` chooses `speak_state`.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./docs/assets/agentic-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./docs/assets/agentic-light.svg" />
    <img alt="Agentic Loop harness diagram" src="./docs/assets/agentic-dark.svg" width="640" />
  </picture>
</p>

Two design details help keep the loop fast and trainable:
- **Compact device & context formatting:** Shortening the 55 home device descriptions (along with compact prefixes for past steps) cuts `StepPlanner` input length by about a third, making both CPU inference and GPU training roughly 1.6x faster with minimal accuracy loss.
- **Shared simulator and live environment:** The offline smart-home simulator and live Home Assistant integration use the exact same device definitions, value bounds, and state rules. That keeps training behavior aligned with real execution and allows closed-loop reinforcement learning directly inside the simulator.

## Quickstart
The simulator can be run without any hardware or API keys. It includes an 8-room, 55-entity virtual smarthome (`configs/demo_house_catalog.json`) and pre-trained model weights hosted on Hugging Face.

```bash
# 1. Clone and install with OpenVINO CPU + demo dependencies
git clone https://github.com/romand001/nano-voice-agent.git
cd nano-voice-agent
pip install -e ".[demo]"

# 2. Launch the interactive dual-mode web UI (http://127.0.0.1:7860)
nano-voice-agent web --download
```

You can also run the simulator from the CLI (useful for scripting, quick checks, or testing audio):

```bash
nano-voice-agent demo --download                                          # Interactive REPL (Agentic Loop)
nano-voice-agent demo --mode cascade --download --presets                 # Run all 9 showcase presets
nano-voice-agent demo --download --once "make the kitchen lights brighter" # Single command (--json supported)
nano-voice-agent demo --mic --download                                    # 3s mic test (requires [mic])
```

*Optional — run the web UI in Docker:* `docker build -t nano-voice-agent . && docker run --rm -p 7860:7860 -e NVA_AUTO_DOWNLOAD=1 nano-voice-agent`

Optional extras in [`pyproject.toml`](./pyproject.toml): `[cpu]`, `[cuda]`, `[demo]`, `[ha]`, `[llm]`, `[speech]`, `[mic]`, `[train]`, `[mcp]`, and `[dev]`.

## Benchmarks
All results below were measured on the synthetic 8-room, 55-entity demo house ([`configs/demo_house_catalog.json`](./configs/demo_house_catalog.json)). Models were trained from scratch on data splits grouped so similar commands never appear in both training and test sets, then exported to ONNX (`f32`) and checked against OpenVINO.

- **Raw data:** [`benchmarks/results/`](./benchmarks/results/)
- **Interactive charts:** [`docs/index.html`](./docs/index.html)
- **Technical report:** [`docs/nano_voice_agent_technical_report.pdf`](./docs/nano_voice_agent_technical_report.pdf)

### 1. Agentic Loop vs. 3-Stage Cascade (Identical 400 Held-Out Episodes)

| Metric | 3-Stage Cascade | Agentic Loop (Compressed) |
| --- | --- | --- |
| **Full Success** | **94.2%** | **90.2%** |
| **Zero Unintended Writes** | **98.0%** | **99.0%** |
| **GPU** (`NVIDIA RTX A400`, ORT CUDA) | **16.0 ms** P50 / 42.6 ms P95 / 19.2 ms avg | **40.9 ms** P50 / 66.3 ms P95 / 45.3 ms avg |
| **CPU** (`Intel(R) Core(TM) Ultra 5 235`, OV 4t) | **39.2 ms** P50 / 97.3 ms P95 / 45.2 ms avg | **91.8 ms** P50 / 147.5 ms P95 / 99.4 ms avg |
| **NPU** (`Intel(R) AI Boost`, Arrow Lake OV) | **42.0 ms** P50 / 104.1 ms P95 / 56.5 ms avg | **124.8 ms** P50 / 183.5 ms P95 / 116.8 ms avg |

Key architectural takeaways across the 400 held-out test episodes:
- **3-Stage Cascade** shines on relative commands (`98.2%` vs `75.0%`), multi-entity compound commands (`85.7%` vs `71.4%`), and follow-up continuations (`96.6%` vs `89.7%`), while cutting CPU latency by **2.3x** (`39.2 ms` vs `91.8 ms` P50).
- **Agentic Loop** shines on conditional actions that check state first (`92.3%` vs `76.9%`), cross-entity matching (`95.5%` vs `90.9%`), and status readouts (`89.5%` vs `86.8%`), while achieving slightly better safety (`99.0%` vs `98.0%` zero unintended writes).

### 2. Context Compression A/B (`StepPlanner` 32M)

Compares verbose formatting (`standard`) against a shorter structured format (`compressed`) for the **Agentic Loop's** `StepPlanner` 32M model, evaluated on the same 4,000 train / 350 validation / 400 test episodes (958 test steps) with identical training settings. Compression cuts input length by a third and makes both CPU inference and GPU training over 1.6x faster, with only a 0.63 percentage point drop in accuracy:

| Context Mode | Mean Input Tokens | Test Step Accuracy | CPU Latency (P50) | GPU Train Time (6 epochs) |
| --- | ---: | ---: | ---: | ---: |
| `standard` | 578.2 | 99.06% | 78.27 ms | 56.4 min |
| **`compressed`** | **379.0 (-34.5%)** | **98.43% (-0.63 pp)** | **48.00 ms (1.63x)** | **34.4 min (1.64x)** |

Almost all of that token reduction (~198 of the 199.2 tokens saved per step) comes from shortening the **55 candidate device descriptions** appended to every `StepPlanner` call (`538.0` → `340.0` tokens, saving ~3–4 tokens per device), while the compact prompt and step-history prefixes only save about 1.2 tokens (`40.2` → `39.0`):

**`standard`**
```text
# Candidate devices (4 of 55 — ~538 tokens total)
All lights in Kitchen (area_lights)
Pendant Lamp (light, Kitchen)
Living Room TV (media_player)
Home Weather Current (weather_current)

# Prompt & step history (~40 tokens)
"Make the bedroom lights brighter"
Bedroom lights brightness 50% -> 75%
"and dim the kitchen lights if they're on"
[get] Kitchen lights: on, brightness 80%
Take your action:
```

**`compressed`**
```text
# Candidate devices (4 of 55 — ~340 tokens total)
area:Kitchen
Pendant Lamp|Kitchen
media:Living Room TV
weather now:Home Weather

# Prompt & step history (~39 tokens)
H:Make the bedroom lights brighter -> Bedroom lights brightness 50% -> 75%
Q:and dim the kitchen lights if they're on
G:Kitchen lights: on, brightness 80%
Act:
```

### 3. RL Comparison (`GRPO`, `RLOO`, `DAPO`, `CISPO`, `AWR`)

This test compares five reinforcement learning (RL) algorithms on the **Agentic Loop's** `StepPlanner` 32M model, starting from the exact same weights and training pools and evaluated on 150 held-out validation episodes. Every algorithm uses the same stability setup (exact masked reverse KL, Outcome-Mass Alignment, GiGPO anchor-state credit, and unanimous-success KL anchoring). Below, **World Match** measures whether the final home device states are right, and **Full Success** requires both the device states and spoken reply to be right.

**Experiment A — Undertrained base `StepPlanner` (400-episode base, 12 RL updates):** Starting from a weak 66.7% baseline to test how much RL can recover:

| Algorithm | Pre World Match | Best World Match | World Delta | Full Success Delta | Reward Delta | Wall Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **GRPO** | 66.7% | **71.3%** | **+4.67 pp** | +4.00 pp | **+0.0429** | 122 s |
| **AWR** | 66.7% | **71.3%** | **+4.67 pp** | +4.00 pp | +0.0419 | 111 s |
| **DAPO** | 66.7% | 70.7% | +4.00 pp | +3.33 pp | +0.0396 | 113 s |
| **RLOO** | 66.7% | 69.3% | +2.67 pp | +2.67 pp | +0.0296 | 115 s |
| **CISPO** | 66.7% | 69.3% | +2.67 pp | +2.67 pp | +0.0197 | 106 s |

**Experiment B — Converged Off-policy SFT + On-policy SFT (DAgger) `StepPlanner` (8 RL updates):** Starting from an already-converged planner (91.3% world match, 98.8% step accuracy), further `CISPO` and `GRPO` updates hold steady at 91.3% with minimal drift (`KL < 0.0005`) and no degradation. Training the model from simulator interactions did not add any benefit over off-policy and on-policy SFT. This may be because the agentic behaviours the model must learn are simple enough and have few enough action choices that SFT fully covers it.

### 4. Per-Model Latency Benchmarks

While [Section 1](#1-agentic-loop-vs-3-stage-cascade-identical-400-held-out-episodes) shows total **end-to-end** episode latency across GPU, CPU, and NPU, the table below breaks down median (P50) latency for each individual model at one representative input length (see [`benchmarks/results/SUMMARY.md`](./benchmarks/results/SUMMARY.md) for all tested lengths):

| Model (Input Length) | Ryzen AI 9 CPU | Core Ultra 5 CPU | Arrow Lake NPU |
| --- | ---: | ---: | ---: |
| `trigger_17m` (`seq=16`) | **1.02 ms** | 1.05 ms | 2.57 ms |
| `readout_selector_17m` (`seq=120`) | **3.07 ms** | 3.35 ms | 3.22 ms |
| `cascade_entity_32m` (`seq=64`) | 4.96 ms | 5.44 ms | **4.08 ms** |
| `cascade_reranker_32m` (`k=6, seq=192`) | 13.57 ms | 13.91 ms | **8.20 ms** |
| `cascade_action_32m` (`light, seq=260`) | **19.52 ms** | 19.84 ms | 21.01 ms |
| `param_selector_32m` (`light, seq=260`) | **19.23 ms** | 19.59 ms | 20.91 ms |
| `step_planner_32m_compressed` (`seq=420`) | **32.56 ms** | 33.03 ms | 36.83 ms |
| `step_planner_32m_standard` (`seq=680`) | 66.09 ms | 69.70 ms | **39.47 ms** |

## Repository Overview

| Path | Contents |
| --- | --- |
| [`src/nano_voice_agent/contract/`](./src/nano_voice_agent/contract/) | Word tokenization, wake-word stripping, multi-device selection helpers, and train/test split utilities that keep similar commands separated. |
| [`src/nano_voice_agent/entities/`](./src/nano_voice_agent/entities/) | Shared smart-home device definitions (lights, room groups, media players, weather, humidifier, vacuum, scenes, switches, camera privacy, timers, and auto-lights). |
| [`src/nano_voice_agent/sim/`](./src/nano_voice_agent/sim/) | Offline smart-home simulator (`SimulatedHATools`), error injection, closed-loop environments for both architectures, and synthetic house sampling. |
| [`src/nano_voice_agent/runtime/`](./src/nano_voice_agent/runtime/) | PyTorch-free inference runner (`OpenVINORunner` for CPU, NPU, and CUDA), the Agentic and Cascade loops, Home Assistant integration, LLM fallback backends, and Hugging Face model downloads. |
| [`src/nano_voice_agent/speech/`](./src/nano_voice_agent/speech/) | Audio input/output (WAV files, mic/speaker, or network streaming), wake-word spotting, voice activity detection, speech recognition with spoken-number formatting, and Kokoro-82M text-to-speech. |
| [`src/nano_voice_agent/training/`](./src/nano_voice_agent/training/) | Training scripts for the Agentic Loop (off-policy SFT, on-policy SFT / DAgger, and 5 RL algorithms), the 3-Stage Cascade, and `TriggerGate`, plus ONNX export and accuracy checks. |
| [`src/nano_voice_agent/mlops/`](./src/nano_voice_agent/mlops/) | Local training pipeline tracker (SQLite), dataset curation runner, background GPU job manager, 19-tool MCP server, and live training dashboard (`mlops/dashboard.py`). |
| [`src/nano_voice_agent/demo/`](./src/nano_voice_agent/demo/) | Interactive CLI REPL (`--mode agentic\|cascade`, `--wav`, `--mic`, `--presets`, `--json`) and web simulator UI (`demo/web.py`). |
| [`benchmarks/`](./benchmarks/) | Scripts to generate datasets, train and export models, run RL and hardware latency benchmarks, and store the resulting JSON files. |
| [`docs/`](./docs/) | Interactive project page ([`docs/index.html`](./docs/index.html)) and technical report PDF ([`docs/nano_voice_agent_technical_report.pdf`](./docs/nano_voice_agent_technical_report.pdf)). |

## Reproducing the Benchmarks

```bash
# 1. Generate synthetic demo-house datasets (keeping similar commands in separate splits)
python benchmarks/build_demo_datasets.py

# 2. Train TriggerGate (17M), the standard StepPlanner baseline (32M), and all 3-Stage Cascade models
python benchmarks/train_demo_models.py --only all

# 3. Train the compressed Agentic Loop (off-policy SFT, then on-policy SFT / DAgger)
python -m nano_voice_agent.training.agentic.train --phase sft --context-mode compressed \
  --dataset-bundle data/datasets/demo_agentic_compressed.pt \
  --checkpoint-dir data/checkpoints/agentic_compressed --sim-anneal-end-frac 1.0
python -m nano_voice_agent.training.agentic.train --phase post_train --context-mode compressed \
  --dataset-bundle data/datasets/demo_agentic_compressed.pt \
  --init-checkpoint-dir data/checkpoints/agentic_compressed \
  --checkpoint-dir data/checkpoints/agentic_compressed_dagger --rl-algo none

# 4. Run the 5-algorithm RL comparison (undertrained and converged baselines)
python benchmarks/run_rl_ablation.py --experiment constrained \
  --stepper-ckpt data/checkpoints/agentic_rl_constrained_base/agentic_stepper.pt
python benchmarks/run_rl_ablation.py --experiment converged \
  --stepper-ckpt data/checkpoints/agentic_compressed_dagger/agentic_stepper.pt

# 5. Export models to ONNX (f32), verify accuracy in OpenVINO, and evaluate both architectures on the 400 test episodes
python benchmarks/export_demo_models.py

# 6. Measure CPU inference latency and rebuild the summary tables
python benchmarks/bench_hardware.py --models-root data/exported --backends cpu --out benchmarks/results/hw_cpu.json
python benchmarks/run_all.py --hardware-jsons benchmarks/results/hw_cpu.json
```

## Limitations
- **Home-specific training:** Training the small `17M`–`32M` models on a specific home's device list is what allows them to reach over 94% accuracy. Adding many new rooms or device types requires updating the house catalog and running a short fine-tune (~5–15 minutes).
- **Cascade vs. Agentic tradeoff:** The 3-Stage Cascade is faster (2.3x lower CPU latency) and more accurate overall on the 400-episode test set, while the Agentic Loop performs better when commands require checking device state before acting or matching across devices, with slightly fewer unintended writes.
- **Open-ended conversation:** General knowledge questions and detailed weather forecasts still rely on an external or local LLM (`OPENAI_BASE_URL` for Ollama/vLLM, `OPENAI_API_KEY`, or `GEMINI_API_KEY`). Without API keys, `DemoAnswerer` only answers using live home device states.
- **NPU fixed input lengths:** OpenVINO's NPU plugin compiles a few fixed input lengths (`64`, `256`, `512`, `768`) and caches them after the first run. Very short inputs like `TriggerGate` (`16` tokens) spend most of their time on launch overhead on the NPU (`2.6 ms`) and run faster on CPU (`1.0 ms`).

## License
Apache License 2.0 — see [LICENSE](./LICENSE). Built by Darie Roman (`romand001`).
