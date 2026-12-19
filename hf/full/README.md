---
license: apache-2.0
base_model: Qwen/Qwen2.5-Coder-1.5B-Instruct
library_name: transformers
tags:
  - code
  - qwen2.5
  - grpo
  - rlvr
  - forgebench
language:
  - en
---

# ForgeBench-GRPO-1.5B-V1-1912

Full merged model: `Qwen/Qwen2.5-Coder-1.5B-Instruct` with ForgeBench's first statistically
significant GRPO/RLVR LoRA merged in (`v12-ckpt-75`, LoRA scale 0.75 = `lora_alpha=24`, `r=16`).

> Naming: `ForgeBench-<method>-<base-size>-V<major>-<DDMM>` — this is
> **ForgeBench-GRPO-1.5B-V1**, released **19.12** (19 December 2026).

This is a weight-only model: the improvement comes purely from online RLVR on top of the stock
`Qwen2.5-Coder-1.5B-Instruct` weights, with no inference-time search or tool use.

## Results — single-shot MBPP test-200 (`slices/mbpp-test-200.jsonl`, hash `94404757c32cad48`)

| Model | Passed | Wilson 95% | Δ vs base | Gains / losses | McNemar p |
|---|---|---|---|---|---|
| Qwen2.5-Coder-1.5B-Instruct (single-shot) | 60/200 (30.0%) | [24.1%, 36.7%] | — | — | — |
| **ForgeBench-GRPO-1.5B-V1-1912** | **73/200 (36.5%)** | [30.1%, 43.4%] | **+6.5 pp** | 22 / 9 | **0.0294** |
| `lora/v11-ckpt-75` adapter (scale 0.5) | 73/200 (36.5%) | [30.1%, 43.4%] | +6.5 pp | 20 / 7 | 0.0192 |

Strictly unseen 140 items (MBPP test items 60–199, never used for development):

| Model | Passed | Δ vs base | Gains / losses | McNemar p |
|---|---|---|---|---|
| Qwen2.5-Coder-1.5B-Instruct | 41/140 (29.3%) | — | — | — |
| **ForgeBench-GRPO-1.5B-V1-1912** | **52/140 (37.1%)** | **+7.86 pp** | 18 / 7 | **0.0433** |
| `lora/v11-ckpt-75` adapter (scale 0.5) | 51/140 (36.4%) | +7.14 pp | 15 / 5 | 0.0414 |

Dev slice MBPP-60 (used for checkpoint selection; single-shot baseline 19/60 = 31.7%):
this model scores **21/60 (35.0%)**.

### Caveats (read before citing)

- **Selection bias:** checkpoint and LoRA scale were selected from a 12-config dev MBPP-60 sweep,
  so the quoted p-values do not correct for selection. The result replicated across two
  independent checkpoints (`v11-ckpt-75` scale 0.5 and `v12-ckpt-75` scale 0.75, both 73/200).
- **Single benchmark:** no HumanEval confirmation for the weight-only adapter yet.
- **Modest effect:** weight-only gains are +6.5 pp on MBPP-200; ForgeBench's inference-time
  stacked Entropy-Tree + Amnesiac Repair solver on the same base gives +15.5 pp MBPP-200 and
  +25.0 pp HumanEval-164, and can be applied on top of this model.

## Download — GGUF (llama.cpp)

| File | Quant | Size | SHA-256 |
|---|---|---|---|
| [`gguf/ForgeBench-GRPO-1.5B-V1-1912-Q8_0.gguf`](./gguf/ForgeBench-GRPO-1.5B-V1-1912-Q8_0.gguf) | Q8_0 | 1.65 GB | `5b7f499f1b2e689a2eac0c154ffe383eb10d23ad9e18ebcf9d34fa26a7d3052f` |

Converted from the merged bf16 weights with `llama.cpp/convert_hf_to_gguf.py --outtype q8_0`
and smoke-tested with `llama-server` (Vulkan, `-np 1 -t 8 -c 2048`).

```bash
huggingface-cli download AegeanWorks/ForgeBench-GRPO-1.5B-V1-1912 \
  gguf/ForgeBench-GRPO-1.5B-V1-1912-Q8_0.gguf --local-dir .

llama-server -m gguf/ForgeBench-GRPO-1.5B-V1-1912-Q8_0.gguf \
  --host 127.0.0.1 --port 8280 -np 1 -t 8 -c 4096
```

The files under `lora/gguf/` are **LoRA adapter GGUFs** (36.9 MB each), not standalone models —
pair them with the base GGUF via `--lora-scaled`.

The unmodified base quant is at
[`AegeanWorks/qwen2.5-coder-1.5b-instruct-Q8_0`](https://huggingface.co/AegeanWorks/qwen2.5-coder-1.5b-instruct-Q8_0).

## Usage (transformers)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "AegeanWorks/ForgeBench-GRPO-1.5B-V1-1912"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype="bfloat16")

messages = [
    {"role": "system", "content": "Write the Python solution. Reply with a short plan, then the code in one python fenced block, nothing after it."},
    {"role": "user", "content": "Write a function has_close_elements(numbers, threshold) ..."},
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## LoRA adapters

This repo also bundles the source LoRA adapters used to build the merged model:

| Path | Checkpoint | `lora_alpha` (scale) | Role |
|---|---|---|---|
| `lora/v11-ckpt-75/` | v11 step 75 | 16 (0.5) | first significant adapter, 73/200 |
| `lora/v12-ckpt-75/` | v12 step 75 | 24 (0.75) | merged into `model.safetensors` above |
| `lora/gguf/forgebench-grpo-v11-ckpt75-f16.gguf` | v11 F16 GGUF LoRA | 32 runtime × 0.5 | llama.cpp adapter |
| `lora/gguf/forgebench-grpo-v12-ckpt75-f16.gguf` | v12 F16 GGUF LoRA | 32 runtime × 0.75 | llama.cpp adapter |

### PEFT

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

### llama.cpp with adapter GGUF

```bash
llama-server -m qwen2.5-coder-1.5b-instruct-q4_k_m.gguf \
  --lora-scaled lora/gguf/forgebench-grpo-v11-ckpt75-f16.gguf 0.5

llama-server -m qwen2.5-coder-1.5b-instruct-q4_k_m.gguf \
  --lora-scaled lora/gguf/forgebench-grpo-v12-ckpt75-f16.gguf 0.75
```

## Training details

- **Base:** `Qwen/Qwen2.5-Coder-1.5B-Instruct` (Apache-2.0)
- **Adapter:** LoRA `r=16`, `lora_alpha=24` after scaling for release (trained at `alpha=32`
  with effective scale 0.75), dropout 0, targets `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`
- **Algorithm:** online GRPO/RLVR — G=8 on-policy rollouts per prompt (temperature 0.8, top-k 50,
  max_new 128), dense per-test reward (`1.0` if all unit tests pass, `0.05 + 0.25 * passed_fraction`
  otherwise), group-relative advantage normalization (uniform groups skipped), one optimizer step per
  rollout batch (PPO ratio ≡ 1 ⇒ REINFORCE), no KL penalty, cosine LR `2e-5` (v11, 90 updates) then
  `1e-5` (v12, 75 updates into continuation, seed 44), AdamW, grad-norm clip 1.0
- **Pool:** 7,702 verified unique problems — 464 MBPP train/val + 7,238 KodCode-V1 — decontaminated
  against MBPP-test-200, MBPP-test-60 and HumanEval
- **Hardware:** AMD Radeon RX 9060 XT (15.8 GB) via ROCm 7.2.0 on WSL2; ~0.86 s/prompt update
- **Merge:** `peft` `merge_and_unload` on CPU in bfloat16 (verified: merged logits match
  base+adapter argmax on test prompts)

## Links

- Code and benchmark suite: <https://github.com/AegeanWorks/Forgebench>
- Benchmark card: <https://github.com/AegeanWorks/Forgebench/blob/main/docs/BENCHMARK_CARD.md>
- Result record: `results/T-coder15-grpo-v11-ckpt75-mbpp200.json` in the Forgebench repository

## License

Apache-2.0, the same license as the base model `Qwen/Qwen2.5-Coder-1.5B-Instruct`
(see the base model card for attribution).
