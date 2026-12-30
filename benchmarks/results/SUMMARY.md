# Core Benchmark Suite Results

> Generated cleanly from synthetic zero-leakage datasets on `configs/demo_house_catalog.json`.

## 1. Agentic Loop vs. 3-Stage Cascade (Identical 400 Held-Out Episodes)

| System | Params (Active) | Held-Out Primary Metric | Safety / Latency |
| --- | --- | --- | --- |
| **Agentic Loop** (`TriggerGate` + `StepPlanner` + `ParamSelector` + `ReadoutSelector`) | 98M (17M-32M/step) | Full Success: **90.2%**, World: **91.8%**, Speech: **98.2%** (400 eps) | Zero unintended writes: **99.0%**, Avg episode: **105.7 ms** |
| **3-Stage Cascade** (`TriggerGate` + `EntitySelector`/Reranker + `ActionSelector` + `ReadoutSelector`) | 130M (17M-32M/step) | Full Success: **94.2%**, World: **95.8%**, Speech: **97.8%** (400 eps) | Zero unintended writes: **98.0%**, Episode P50/P95: **45.6 / 105.9 ms** |
| **Shared TriggerGate (17M)** | 17M | Gate Acc: **97.9%**, Action F1: **94.8%** | False early drop: **0.14%**, Accidental F1: **86.8%** |

## 2. Context Compression A/B (`StepPlanner` 32M on 400 Held-Out Episodes)

| Context Mode | Mean Tokens | P95 Tokens | Step Accuracy | Calibrated PPL | CPU P50 (ms) | CPU P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `standard` | 578.2 | 615.0 | 99.06% | 1.045 | 78.27 | 88.76 |
| `compressed` | 379.0 | 417.0 | 98.43% | 1.062 | 48.00 | 56.91 |

- **Token reduction:** `34.5%` fewer tokens · **CPU speedup:** `1.63x` faster P50 · **Accuracy delta:** `-0.63 pp`

## 3. RL Head-to-Head Ablation (GRPO, RLOO, DAPO, CISPO, AWR)

### Experiment A — Constrained Base Stepper

| Algorithm | Pre World Match | Best World Match | Delta (pp) | Reward Delta | Updates | Wall Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **GRPO** | 66.7% | 71.3% | +4.67 | +0.0429 | 12 | 122.2 |
| **RLOO** | 66.7% | 69.3% | +2.67 | +0.0296 | 12 | 115.1 |
| **DAPO** | 66.7% | 70.7% | +4.00 | +0.0396 | 12 | 112.7 |
| **CISPO** | 66.7% | 69.3% | +2.67 | +0.0197 | 12 | 105.7 |
| **AWR** | 66.7% | 71.3% | +4.67 | +0.0419 | 12 | 111.3 |

### Experiment B — Converged SFT + DAgger Stepper (Monotonic Rollback Verification)

| Algorithm | Pre World Match | Best World Match | Delta (pp) | Rolled Back | Updates |
| --- | ---: | ---: | ---: | :---: | ---: |
| **CISPO** | 91.3% | 91.3% | +0.00 | No | 8 |
| **GRPO** | 91.3% | 91.3% | +0.00 | No | 8 |

## 4. Multi-Backend Inference Latency Matrix (Batch = 1)

| Host / Backend | Model | Seq Len | P50 (ms) | P95 (ms) | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| AMD Ryzen AI 9 HX PRO 370 (Windows) (OpenVINO CPU) | `trigger_17m` | seq_16 (16) | 1.02 | 1.42 | — |
| AMD Ryzen AI 9 HX PRO 370 (Windows) (OpenVINO CPU) | `trigger_17m` | seq_48 (48) | 1.61 | 2.49 | — |
| AMD Ryzen AI 9 HX PRO 370 (Windows) (OpenVINO CPU) | `step_planner_32m_compressed` | home_55_cmp_s420 (420) | 32.56 | 34.20 | — |
| AMD Ryzen AI 9 HX PRO 370 (Windows) (OpenVINO CPU) | `step_planner_32m_standard` | home_55_std_s680 (680) | 66.09 | 67.77 | — |
| AMD Ryzen AI 9 HX PRO 370 (Windows) (OpenVINO CPU) | `param_selector_32m` | light_s260 (260) | 19.23 | 19.73 | — |
| AMD Ryzen AI 9 HX PRO 370 (Windows) (OpenVINO CPU) | `param_selector_32m` | media_s380 (380) | 29.76 | 30.67 | — |
| AMD Ryzen AI 9 HX PRO 370 (Windows) (OpenVINO CPU) | `readout_selector_17m` | readout_s120 (120) | 3.07 | 3.22 | — |
| AMD Ryzen AI 9 HX PRO 370 (Windows) (OpenVINO CPU) | `cascade_entity_32m` | query_s32 (32) | 3.04 | 3.66 | — |
| AMD Ryzen AI 9 HX PRO 370 (Windows) (OpenVINO CPU) | `cascade_entity_32m` | query_s64 (64) | 4.96 | 5.06 | — |
| AMD Ryzen AI 9 HX PRO 370 (Windows) (OpenVINO CPU) | `cascade_reranker_32m` | rerank_k6_s128 (128) | 9.37 | 9.60 | — |
| AMD Ryzen AI 9 HX PRO 370 (Windows) (OpenVINO CPU) | `cascade_reranker_32m` | rerank_k6_s192 (192) | 13.57 | 13.67 | — |
| AMD Ryzen AI 9 HX PRO 370 (Windows) (OpenVINO CPU) | `cascade_action_32m` | light_s260 (260) | 19.52 | 20.57 | — |
| AMD Ryzen AI 9 HX PRO 370 (Windows) (OpenVINO CPU) | `cascade_action_32m` | media_s380 (380) | 29.81 | 31.10 | — |
| Intel Core Ultra 5 235 + Arrow Lake NPU (Linux) (OpenVINO CPU) | `trigger_17m` | seq_16 (16) | 1.05 | 1.12 | — |
| Intel Core Ultra 5 235 + Arrow Lake NPU (Linux) (OpenVINO CPU) | `trigger_17m` | seq_48 (48) | 1.55 | 1.94 | — |
| Intel Core Ultra 5 235 + Arrow Lake NPU (Linux) (Intel NPU) | `trigger_17m` | seq_16 (16) | 2.57 | 2.77 | stripped 7 `IsNaN+Select` (raw p50=2.3ms (0.89x speedup)) |
| Intel Core Ultra 5 235 + Arrow Lake NPU (Linux) (Intel NPU) | `trigger_17m` | seq_48 (48) | 2.81 | 3.48 | stripped 7 `IsNaN+Select` (raw p50=3.36ms (1.2x speedup)) |
| Intel Core Ultra 5 235 + Arrow Lake NPU (Linux) (OpenVINO CPU) | `step_planner_32m_compressed` | home_55_cmp_s420 (420) | 33.03 | 33.28 | — |
| Intel Core Ultra 5 235 + Arrow Lake NPU (Linux) (Intel NPU) | `step_planner_32m_compressed` | home_55_cmp_s420 (420) | 36.83 | 37.34 | stripped 10 `IsNaN+Select` (raw p50=134.72ms (3.66x speedup)) |
| Intel Core Ultra 5 235 + Arrow Lake NPU (Linux) (OpenVINO CPU) | `step_planner_32m_standard` | home_55_std_s680 (680) | 69.70 | 70.82 | — |
| Intel Core Ultra 5 235 + Arrow Lake NPU (Linux) (Intel NPU) | `step_planner_32m_standard` | home_55_std_s680 (680) | 39.47 | 40.13 | stripped 10 `IsNaN+Select` (raw NPU fence timeout (ZE_RESULT_NOT_READY)) |
| Intel Core Ultra 5 235 + Arrow Lake NPU (Linux) (OpenVINO CPU) | `param_selector_32m` | light_s260 (260) | 19.59 | 19.67 | — |
| Intel Core Ultra 5 235 + Arrow Lake NPU (Linux) (OpenVINO CPU) | `param_selector_32m` | media_s380 (380) | 30.01 | 30.19 | — |
| Intel Core Ultra 5 235 + Arrow Lake NPU (Linux) (Intel NPU) | `param_selector_32m` | light_s260 (260) | 20.91 | 21.49 | stripped 10 `IsNaN+Select` (raw p50=59.2ms (2.83x speedup)) |
| Intel Core Ultra 5 235 + Arrow Lake NPU (Linux) (Intel NPU) | `param_selector_32m` | media_s380 (380) | 41.12 | 42.13 | stripped 10 `IsNaN+Select` (raw p50=80.13ms (1.95x speedup)) |
| Intel Core Ultra 5 235 + Arrow Lake NPU (Linux) (OpenVINO CPU) | `readout_selector_17m` | readout_s120 (120) | 3.35 | 4.71 | — |
| Intel Core Ultra 5 235 + Arrow Lake NPU (Linux) (Intel NPU) | `readout_selector_17m` | readout_s120 (120) | 3.22 | 3.33 | stripped 7 `IsNaN+Select` (raw p50=7.02ms (2.18x speedup)) |
| Intel Core Ultra 5 235 + Arrow Lake NPU (Linux) (OpenVINO CPU) | `cascade_entity_32m` | query_s32 (32) | 3.72 | 4.41 | — |
| Intel Core Ultra 5 235 + Arrow Lake NPU (Linux) (OpenVINO CPU) | `cascade_entity_32m` | query_s64 (64) | 5.44 | 5.58 | — |
| Intel Core Ultra 5 235 + Arrow Lake NPU (Linux) (Intel NPU) | `cascade_entity_32m` | query_s32 (32) | 3.95 | 5.20 | stripped 10 `IsNaN+Select` (raw p50=5.37ms (1.36x speedup)) |
| Intel Core Ultra 5 235 + Arrow Lake NPU (Linux) (Intel NPU) | `cascade_entity_32m` | query_s64 (64) | 4.08 | 5.70 | stripped 10 `IsNaN+Select` (raw p50=7.51ms (1.84x speedup)) |
| Intel Core Ultra 5 235 + Arrow Lake NPU (Linux) (OpenVINO CPU) | `cascade_reranker_32m` | rerank_k6_s128 (128) | 9.83 | 10.09 | — |
| Intel Core Ultra 5 235 + Arrow Lake NPU (Linux) (OpenVINO CPU) | `cascade_reranker_32m` | rerank_k6_s192 (192) | 13.91 | 14.12 | — |
| Intel Core Ultra 5 235 + Arrow Lake NPU (Linux) (Intel NPU) | `cascade_reranker_32m` | rerank_k6_s128 (128) | 6.08 | 9.68 | stripped 10 `IsNaN+Select` (raw p50=14.1ms (2.32x speedup)) |
| Intel Core Ultra 5 235 + Arrow Lake NPU (Linux) (Intel NPU) | `cascade_reranker_32m` | rerank_k6_s192 (192) | 8.20 | 11.23 | stripped 10 `IsNaN+Select` (raw p50=26.37ms (3.22x speedup)) |
| Intel Core Ultra 5 235 + Arrow Lake NPU (Linux) (OpenVINO CPU) | `cascade_action_32m` | light_s260 (260) | 19.84 | 19.96 | — |
| Intel Core Ultra 5 235 + Arrow Lake NPU (Linux) (OpenVINO CPU) | `cascade_action_32m` | media_s380 (380) | 30.12 | 30.31 | — |
| Intel Core Ultra 5 235 + Arrow Lake NPU (Linux) (Intel NPU) | `cascade_action_32m` | light_s260 (260) | 21.01 | 21.35 | stripped 10 `IsNaN+Select` (raw p50=59.6ms (2.84x speedup)) |
| Intel Core Ultra 5 235 + Arrow Lake NPU (Linux) (Intel NPU) | `cascade_action_32m` | media_s380 (380) | 41.07 | 42.00 | stripped 10 `IsNaN+Select` (raw p50=79.82ms (1.94x speedup)) |

