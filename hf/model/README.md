---
license: apache-2.0
base_model: Qwen/Qwen2.5-Coder-1.5B-Instruct
library_name: peft
tags:
  - lora
  - grpo
  - rlvr
  - code
  - forgebench
---

# ForgeBench-GRPO-1.5B-V1-1912 — LoRA adapters

> Bundle source copy: these adapters now live under `lora/` inside the single published repo
> [`AegeanWorks/ForgeBench-GRPO-1.5B-V1-1912`](https://huggingface.co/AegeanWorks/ForgeBench-GRPO-1.5B-V1-1912)
> (`lora/v11-ckpt-75/`, `lora/v12-ckpt-75/`, `lora/gguf/`). The separate `-LoRA` repo was removed.
> Naming: `ForgeBench-<method>-<base-size>-V<major>-<DDMM>`.

Two LoRA adapters (`r=16`, attention + MLP projections, PEFT) trained with online **GRPO/RLVR**
on top of `Qwen/Qwen2.5-Coder-1.5B-Instruct` using a 7,702-problem decontaminated Python pool
(MBPP train/val + KodCode-V1, 0% overlap with MBPP-test and HumanEval).

This is the first trained-weight result in the ForgeBench project to clear McNemar `p < 0.05`
on a locked held-out slice, and it replicated across two independent checkpoints.

## Results — single-shot MBPP test-200 (`slices/mbpp-test-200.jsonl`, hash `94404757c32cad48`)

| Model | Passed | Wilson 95% | Δ vs base | Gains / losses | McNemar p |
|---|---|---|---|---|---|
| Qwen2.5-Coder-1.5B-Instruct (single-shot) | 60/200 (30.0%) | [24.1%, 36.7%] | — | — | — |
| **`v11-ckpt-75`, scale 0.5** | **73/200 (36.5%)** | [30.1%, 43.4%] | **+6.5 pp** | 20 / 7 | **0.0192** |
| **`v12-ckpt-75`, scale 0.75** (replication) | **73/200 (36.5%)** | [30.1%, 43.4%] | **+6.5 pp** | 22 / 9 | **0.0294** |

Strictly unseen 140 items (MBPP test items 60–199, never used for development):

| Model | Passed | Δ vs base | Gains / losses | McNemar p |
|---|---|---|---|---|
| Qwen2.5-Coder-1.5B-Instruct | 41/140 (29.3%) | — | — | — |
| **`v11-ckpt-75`, scale 0.5** | **51/140 (36.4%)** | **+7.14 pp** | 15 / 5 | **0.0414** |
| **`v12-ckpt-75`, scale 0.75** | **52/140 (37.1%)** | **+7.86 pp** | 18 / 7 | **0.0433** |

Dev slice MBPP-60 (used for checkpoint selection; single-shot baseline 19/60 = 31.7%):
`v11-ckpt-75` scored 22/60 at both scales 0.5 and 0.75 (p = 0.453);
`v12-ckpt-75` scored 20/60 at 0.5 and 21/60 at 0.75.

### Caveats (read before citing)

- **Selection bias:** checkpoint and LoRA scale were chosen from a 12-config dev MBPP-60 sweep,
  so the quoted p-values do not correct for selection. The replication (`v12-ckpt-75`, scale 0.75)
  reproduced the same 73/200 result independently of the v11 adapter.
- **Single benchmark:** no HumanEval confirmation for the adapters yet; both adapters are single-seed.
- **Weight-only gain:** this LoRA adds +6.5 pp on MBPP-200 by itself. ForgeBench's inference-time
  stacked Entropy-Tree + Amnesiac Repair solver gives much larger lifts on the same base
  (+15.5 pp MBPP-200, +25.0 pp HumanEval-164) and can be combined with it.

## Usage

### llama.cpp (GGUF LoRA adapters, tested)

> These are **LoRA adapter GGUFs** (36.9 MB each), not standalone models — pair them with the
> base GGUF (`qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` or `qwen2.5-coder-1.5b-instruct-Q8_0.gguf`).
> For a standalone Q8_0 GGUF of the merged model, download
> [`gguf/ForgeBench-GRPO-1.5B-V1-1912-Q8_0.gguf`](https://huggingface.co/AegeanWorks/ForgeBench-GRPO-1.5B-V1-1912/blob/main/gguf/ForgeBench-GRPO-1.5B-V1-1912-Q8_0.gguf)
> from the full model repo.

`lora/gguf/` holds F16 GGUF LoRA adapters converted with llama.cpp `convert_lora_to_gguf.py`
(alpha = 32, r = 16). Use `--lora-scaled` with the scale the evaluation used:

```bash
llama-server -m qwen2.5-coder-1.5b-instruct-q4_k_m.gguf \
  --lora-scaled lora/gguf/forgebench-grpo-v11-ckpt75-f16.gguf 0.5

# replication adapter
llama-server -m qwen2.5-coder-1.5b-instruct-q4_k_m.gguf \
  --lora-scaled lora/gguf/forgebench-grpo-v12-ckpt75-f16.gguf 0.75
```

(The runtime `/lora-adapters` scale is equivalent.)

### PEFT

The subfolders `lora/v11-ckpt-75/` and `lora/v12-ckpt-75/` contain the LoRA weights with `lora_alpha`
adjusted for the tested scaling (`lora_alpha=16` ⇒ llama.cpp scale 0.5; `lora_alpha=24` ⇒ 0.75):

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-Coder-1.5B-Instruct", dtype="bfloat16")
model = PeftModel.from_pretrained(
    base,
    "AegeanWorks/ForgeBench-GRPO-1.5B-V1-1912",
    subfolder="lora/v11-ckpt-75",
)
```

## Training details

- **Base:** `Qwen/Qwen2.5-Coder-1.5B-Instruct` (Apache-2.0)
- **Adapter:** LoRA `r=16`, `lora_alpha=32`, dropout 0, targets `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`
- **Algorithm:** online GRPO/RLVR — G=8 on-policy rollouts per prompt (temperature 0.8, top-k 50,
  max_new 128), dense per-test reward (`1.0` if all unit tests pass, `0.05 + 0.25 * passed_fraction`
  otherwise), group-relative advantage normalization (uniform groups skipped), one optimizer step per
  rollout batch (PPO ratio ≡ 1 ⇒ REINFORCE), no KL penalty for v11/v12, cosine LR `2e-5` (v11) then
  `1e-5` (v12), AdamW, grad-norm clip 1.0
- **Pool:** 7,702 verified unique problems — 464 MBPP train/val + 7,238 KodCode-V1 — decontaminated
  against MBPP-test-200, MBPP-test-60 and HumanEval
- **Hardware:** AMD Radeon RX 9060 XT (15.8 GB) via ROCm 7.2.0 on WSL2; ~0.86 s/prompt update
- **Run chain:** v2 → v3b → v8/v9b (lr 2e-5) → v11 (90 updates, KL-free) → v12 (continuation from
  v11 `ckpt-final`, lr 1e-5, seed 44; `v12-ckpt-75` published here)

## Links

- Full merged model (safetensors + Q8_0 GGUF): <https://huggingface.co/AegeanWorks/ForgeBench-GRPO-1.5B-V1-1912>
- Code and benchmark suite: <https://github.com/AegeanWorks/Forgebench>
- Benchmark card: <https://github.com/AegeanWorks/Forgebench/blob/main/docs/BENCHMARK_CARD.md>
- Stacked inference-time solver source: `forgebench/search.py` and `hf/space/app.py` in the Forgebench repository
- Result records: `results/T-coder15-grpo-v11-ckpt75-mbpp200.json` in the Forgebench repository

## License

Apache-2.0, the same license as the base model `Qwen/Qwen2.5-Coder-1.5B-Instruct`
(see the base model card for attribution).

## Citation

If you use this adapter, please cite the Forgebench repository:
<https://github.com/AegeanWorks/Forgebench>
