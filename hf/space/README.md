---
title: ForgeBench Stacked Solver
emoji: 🧩
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.0.0
app_file: app.py
pinned: false
license: other
license_name: aegean-license-1.1
license_link: https://github.com/AegeanWorks/Forgebench/blob/main/LICENSE
---

# ForgeBench Stacked Solver

Inference-time coding solver built on `Qwen/Qwen2.5-Coder-1.5B-Instruct` with ForgeBench's
**Entropy-Triggered Tree Search + Amnesiac Repair**.

## Results (same stock model, zero training, zero ground-truth test leakage)

| Suite | Single-shot | Stacked solver | Delta | McNemar p |
|---|---|---|---|---|
| MBPP test-200 | 60/200 (30.0%) | 91/200 (45.5%) | +15.5 pp (31g/0l) | 9.3e-10 |
| HumanEval test-164 | 92/164 (56.1%) | 133/164 (81.1%) | +25.0 pp (41g/0l) | 9.1e-13 |

## How it works

1. Pass-1 generation with logprobs (`temperature=0`).
2. If tests fail, pick the peak-entropy token and fork the top-4 alternative tokens, continuing each branch greedily.
3. If all branches fail, one **Amnesiac Repair** round: a clean-context prompt containing only the problem and the runtime error, instructing a different algorithm.

The demo runs against the Hugging Face Inference Providers router, so it needs no GPU.
Requires the `HF_TOKEN` Space secret with Inference Providers permission.

## Trained-weight companion

The first significant ForgeBench GRPO/RLVR model (full merged weights, weight-only +6.5 pp
MBPP-200, p=0.029, replicated) is published at
[`AegeanWorks/ForgeBench-GRPO-1.5B-V1-1912`](https://huggingface.co/AegeanWorks/ForgeBench-GRPO-1.5B-V1-1912)
(LoRA adapters at
[`AegeanWorks/ForgeBench-GRPO-1.5B-V1-1912-LoRA`](https://huggingface.co/AegeanWorks/ForgeBench-GRPO-1.5B-V1-1912-LoRA)).

Code: <https://github.com/AegeanWorks/Forgebench>
