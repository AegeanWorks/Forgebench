# ForgeBench working methods

A practical list of the methods that are known to work in this project, how to run them, and
what was tried and rejected. Use this as the starting playbook for future work.

All commands assume the repo root `projects/forgebench` unless stated otherwise. Windows host
with an AMD RX 9060 XT (15.8 GB) runs training in WSL2 ROCm and evaluation via llama.cpp Vulkan
on Windows.

## 1. Inference-time stacked solver (proven, shipped)

Method: `Qwen2.5-Coder-1.5B-Instruct` + pass-1 with logprobs -> if tests fail, fork the top-4
alternative tokens at the highest-entropy token (`--entropy-branches 4 --entropy-threshold 0.8`)
-> if all branches fail, one clean-context `--amnesiac-repair` round that shows only the problem
and the runtime error and asks for a different algorithm. Zero training, zero test-data leakage
(amnesiac uses runtime errors only). Implemented in `forgebench/search.py`, wired into
`forgebench/runner.py`.

Measured (stock Qwen2.5-Coder-1.5B-Instruct Q4_K_M, llama.cpp Vulkan `-np 1 -t 8 -c 4096`):

| Suite | Single-shot | Stacked solver | Delta | McNemar p |
|---|---|---|---|---|
| MBPP test-200 | 60/200 (30.0%) | 91/200 (45.5%) | +15.5pp (31g/0l) | 9.3e-10 |
| HumanEval test-164 | 92/164 (56.1%) | 133/164 (81.1%) | +25.0pp (41g/0l) | 9.1e-13 |

Run it:

```bash
# start llama-server with the model
python -m forgebench run --slice slices/mbpp-test-200.jsonl --spec runs/spec.json \
  --baseline runs/mbpp200-coder15-base.json --backend-kind http \
  --base-url http://127.0.0.1:8280/v1 --model qwen2.5-coder-1.5b \
  --entropy-branches 4 --entropy-threshold 0.8 --repair-rounds 1 --amnesiac-repair --budget-s 5400
```

Notes:
- HumanEval slices need `check(<entry_point>)` appended to the test code; `forgebench/slice.py`
  does this on fetch and `forgebench/grade.py` defensively for old pinned slices (verified by
  `tests/test_forgebench.py::test_humaneval_check_invoked`).
- Repair-only (`--repair-rounds 1`, no amnesiac) also works: confirmed on MBPP-200 at +3.5pp
  (7g/0l, p=0.0156) for Qwen2.5-Coder-1.5B; `--repair-rounds 2` did not add more.
- The stacked solver has NOT been measured on top of the trained LoRAs yet; that is the obvious
  next eval to run (start `llama-server` with `--lora-scaled`).

## 2. Online GRPO/RLVR on one consumer GPU (proven, best trained weights)

Method: LoRA (`r=16`, `lora_alpha=32`, attention + MLP projections) trained with dense per-test
verifiable rewards on a decontaminated Python pool. Best checkpoint `v16c-final`:
locked MBPP-200 **80/200 (40.0%) vs 60/200 base, +10.0pp, 27g/7l, McNemar p=0.00082**; strictly
unseen 140 items **56/140 (+10.71pp, p=0.0041)** at LoRA scale 0.75. Adapter:
`runs/rocm_grpo/checkpoints_v16c/ckpt-final`.

Key ingredients that made it work (each was measured):
- **Dense per-test reward**: `1.0` when all unit tests pass; `0.05 + 0.25 * passed_fraction` on
  failure; `0.1` when code fence is missing/invalid; `0.0` no code. Single subprocess verifier
  (`verify_code` in `runs/rocm_grpo/train_grpo_v15.py`).
- **Group-relative advantages** over G=8 on-policy rollouts per prompt (uniform all-pass /
  all-fail groups are skipped), one optimizer step per rollout batch so PPO ratio is exactly 1
  (pure REINFORCE/GRPO), **no KL term** (`--beta-kl 0`; skipping the frozen-base ref pass saves
  the reference forward and worked).
- **Merged-adapter decode**: `model.merge_adapter()` during generation and `unmerge_adapter()`
  after (drift over 60 cycles max 5e-4, argmax-identical). Combined with shared-prefill KV decode
  (prefill each prompt once, `cache.batch_repeat_interleave(G)`, per-step shrink on EOS / closing
  code fence) and **unsorted bf16 top-k** sampling
  (`torch.topk(logits, 50, dim=-1, sorted=False)`; sorted f32 topk sorted the 151k vocab and cost
  112 ms/step vs 3 ms/step).
- **Verify pipeline**: submit test verification as futures; they run on CPU while the GPU
  generates the next batch, then apply the optimizer step on the previous batch.
- **Per-microbatch padding crop**: sort rows by real length, slice left-pad prompt and right-pad
  completion columns; `logits_to_keep=comp_len+1` in each logprob pass.
- **max_new_tokens=192**: at 128, 65.6% of rollouts were truncated mid-code; at 192 only 3.9%
  hit the cap (prompt tokens <= 384; median completion ~145 tokens).
- **Microbatch mb=4 with max_new=192** (mb=6 OOMs on the 15.8 GB card for 192-token sequences);
  `--prompt-batch 48` (P=96 was slower, P=32 slightly slower per prompt).
- **Resume-safe checkpoints**: `--save-every 10` plus `--resume <ckpt>` and `--skip-prompts N`
  (curriculum order is deterministic for a fixed `--seed`).

Measured throughput progression (mean per prompt): v2 serial ~14 s -> v12 0.86 s/prompt ->
v13 merged decode 0.48 s/prompt -> **v14/v14b 0.41-0.44 s/prompt (~21 s per 48-prompt update)**.

Environment and launch (WSL2 Ubuntu 24.04, venv `/home/yunus-emre/venv-rocm`):

```bash
# one-time environment: ROCm 7.2.0 PyTorch wheel, transformers+peft; see runs/rocm_setup/
# model on native ext4: /home/yunus-emre/models/coder15-instruct (Qwen/Qwen2.5-Coder-1.5B-Instruct)
# pool: /home/yunus-emre/grpo_data/train_pool_wide3.jsonl (9,465 verified unique problems)
bash runs/rocm_grpo/run_grpo_v19.sh      # example launcher (edit output dir/lr/seed)
```

Required env vars in the launcher:
`LD_LIBRARY_PATH=/opt/rocm-7.2.0/lib`, `HSA_ENABLE_SDMA=0`, `HSA_NO_SCRATCH_RECLAIM=1`,
`TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`. Start detached with
`setsid nohup bash <script> > ~/run.log 2>&1 < /dev/null &`. WSL can restart under memory
pressure; re-run from the last `ckpt-*` with `--skip-prompts <prompts_seen>`.

Data pools (`runs/rocm_grpo/`):
- `train_pool_wide.jsonl` (7,702 items), `train_pool_wide2.jsonl` (8,751), `train_pool_wide3.jsonl`
  (**9,465** = 464 MBPP train/val + 9,001 KodCode-V1), built by `fetch_more_pool*.py`
  (KodCode-V1 via datasets-server rows API, adapted tests, self-verified with `grade_code`,
  decontaminated against MBPP-test-200/60 and HumanEval-20/164). The server rate-limits after
  ~27-41 requests (HTTP 429), so fetch in paced chunks.
- `hard_prompts.jsonl`: 127 prompts with mixed pass/fail rollouts (from `harvest_hard.py`,
  600 prompts x G=8 on v16c-final), replicated x12 -> 1,524 rows (v21, kept 80% of batches
  informative, pass rate ~49%, locked 76/200 - did not beat the best).
- `train_pool_mbpp8.jsonl`: wide3 with MBPP train/val replicated x8 (12,713 rows; v22).

Variants tried on top of `v16c-final` and their locked MBPP-200 results (all below the best 80):

| Run | Change vs v16c-final | Locked MBPP-200 | p |
|---|---|---|---|
| v16c-final @0.75 | best (max_new 192, lr 2.5e-6 final leg) | 80/200 (+10.0pp) | 0.00082 |
| v17b-final @1.0 | lr 2e-6, seed 47, 51 upd | 76/200 (+8.0pp) | 0.0052 |
| v18b-final @1.0 | lr 1e-6, seed 48, 50 upd | 78/200 (+9.0pp) | 0.0021 |
| v19-final @1.0 | wide3 pool, lr 1.5e-6, seed 49, 60 upd | 74/200 (+7.0pp) | 0.020 |
| v20-final @1.0 | G=16, P=24, lr 1e-6, seed 50 | 77/200 (+8.5pp) | 0.0033 |
| v21-final @1.0 | hard-prompt pool | 76/200 (+8.0pp) | 0.0052 |
| soup-16c-18b @1.0 | averaged v16c+v18b LoRA weights | 78/200 (+9.0pp) | 0.0021 |
| v16c-final @1.0 | scale sensitivity check | 78/200 (+9.0pp) | 0.0029 |

LoRA soups (`runs/rocm_grpo/make_soups.py`): averaging F32 adapter tensors with matching shapes
works and is cheap, but did not beat the best single checkpoint.

## 3. Evaluation protocol (screening -> locked confirmation)

1. **Dev screen (MBPP-60, never the claim)**: `runs/rocm_grpo/screen_ckpt.py --gguf <f16.gguf>
   --server-exe <llama-server.exe> --base-gguf <qwen2.5-coder-1.5b-instruct-q4_k_m.gguf>
   --dev-baseline results/K2-coder15-mbpp60-full.json --scales 0.5,0.75,1.0`. Baseline for
   Qwen2.5-Coder-1.5B-Instruct is 19/60. Use this to pick checkpoint and scale only.
2. **Locked confirmation (MBPP-200)**: `runs/rocm_grpo/locked_v11.py <gguf> <scale> <server-exe>
   <base-gguf> <out.json>`. Baseline 60/200. Reports paired Wilson 95% CI and McNemar p, plus
   strictly unseen items 60..199 (baseline 41/140) which were never used for development.
3. **Record it**: write `results/T-coder15-*.json` (schema in existing files, `division:
   single-shot`, `verdict: gain_candidate`), then `python -m forgebench board --results results
   --out docs/leaderboard`. Log the finding in `docs/P0.md` and commit.
4. **Warnings learned the hard way**: dev gains above 24/60 have not translated into locked gains
   (v17b 25/60 dev -> 76/200 locked); scale selection is sensitive (v16c-final 0.75 -> 80/200,
   1.0 -> 78/200); do not pick the scale on the locked slice itself. `max_new=192` dev eval is
   what the trainer uses.

## 4. Convert, merge, publish

- **LoRA -> GGUF F16** (needed before `screen_ckpt.py`/`locked_v11.py`):
  `python projects/llamacpp/convert_lora_to_gguf.py <adapter_dir> --base runs/coder15-base
  --outtype f16 --outfile <out.gguf>`. `runs/coder15-base/` is the base model config/tokenizer
  (downloaded by `runs/rocm_grpo/download_model.py` / HF snapshot). Use Windows Python, NOT WSL:
  the WSL path stalled mid-write once (truncated GGUF -> llama-server health timeout).
- **Merge LoRA into full model** (`runs/rocm_grpo/merge_full_model.py`): set the adapter's
  `lora_alpha` to `32 * scale` (0.75 -> 24) in `adapter_config.json`, then
  `PeftModel.from_pretrained(base, adapter).merge_and_unload()`, save under `hf/full/`, and verify
  merged logits match base+adapter (`runs/rocm_grpo/verify_merged.py`).
- **Full model -> Q8_0 GGUF**: `python projects/llamacpp/convert_hf_to_gguf.py hf/full
  --outtype q8_0 --outfile hf/full/gguf/<name>-Q8_0.gguf` (1.65 GB). Smoke test with
  `runs/rocm_grpo/smoke_full_gguf.py`.
- **Publish**: `runs/rocm_grpo/publish_hf.py`, `upload_full_model.py`, `upload_full_gguf.py`,
  `consolidate_hf.py` (token read from a local secret file; never print it). Naming:
  `ForgeBench-<method>-<base-size>-V<major>-<DDMM>`; the published full model is
  `AegeanWorks/ForgeBench-GRPO-1.5B-V1-1912` (model.safetensors + `gguf/...Q8_0.gguf` +
  `lora/v11-ckpt-75`, `lora/v12-ckpt-75`, `lora/gguf/*.gguf`), Apache-2.0. `-LoRA` repo was
  merged and deleted. Candidate for V2: `v16c-final` (needs merge at scale 0.75 + Q8_0 GGUF).

## 5. Baking entropy-tree + amnesiac into the model (proposed, not yet validated)

What cannot be put into weights: branching on logprobs and retrying after running hidden tests
is test-time search; amnesiac repair needs the runtime error from tests the model cannot see at
inference. So "into the model" can only mean **distilling the search's rescues**:

1. Run the stacked solver (`entropy-tree + amnesiac`) over training prompts where `v16c-final`
   fails single-shot, keep only verified (prompt -> winning solution) pairs. Compare per prompt:
   stacked solver vs single-shot on MBPP-200 first (should be ~90+ / 200).
2. Train the LoRA on those pairs, either SFT (winning solution, ~1-3 epochs, lr 1e-5..2e-5) or
   as extra GRPO curriculum rows (the model now gets positive rollouts from prompts that always
   gave all-fail groups before).
3. Alternatively, train a "self-repair" pattern: (prompt + first attempt + `AssertionError` from
   *visible* tests) -> corrected code, which the model can reproduce without a harness only if it
   can self-critique; evaluate single-shot.
4. Locked confirmation on MBPP-200 + unseen-140 as in section 3.

Prior evidence: 8 CPU SFT/STaR LoRA runs on older pools were null (best +1.5pp, p=0.607);
a scaled 1,064-unique-item 1-epoch STaR run was 0.0pp on MBPP-200. The new ingredients here are
the stronger base (`v16c-final`), the 9,465-item pool, the stacked solver as teacher, and
GPU GRPO/SFT speed (0.4 s/prompt), so the distillation experiment is worth one clean try but is
not yet a proven method.

## 6. Tried and rejected (do not repeat blindly)

- **Sorting float32 top-k** in the decode sampler: 112 ms/step vs 3 ms/step for unsorted bf16
  top-k. Always use `sorted=False` on bf16 logits.
- **Adaptive group size** (generate G/2 then top up) and **length-bucketed prompt batches**:
  both slower in wall time on this GPU (small batches do not amortize generation latency).
- **P=96 prompts per batch**: slower per prompt (~0.64 s/prompt vs 0.41 s/prompt at P=48).
- **mb >= 8 with cropped rows**: 13.8 GB peak and transient HSA alloc failures; **mb=9 OOM**.
  **mb=6 with max_new=192 OOM** at update 26; use mb=4.
- **`torch.compile` on ROCm 7.2 WSL2**: ~290 s compile then `HSA exception:
  MemoryRegion::BlockAllocator::alloc failed` - unusable.
- **Frozen-base KL pass** (`beta_kl > 0`): doubles the update cost; KL-free (`beta_kl=0`) worked
  better in the v11+ runs and is what produced the significant results.
- **Multi-pass SFT / STaR on a small pool** (Gen2/Gen3 same 900 items): train solve rate rose,
  held-out dropped (overfit). One epoch on unique data only.
- **CPU LoRA training**: ~40x slower; use WSL ROCm (`runs/rocm_setup/`).

## 7. Quick reference: file map

| Purpose | Path |
|---|---|
| Stacked solver code | `forgebench/search.py`, `forgebench/runner.py` |
| GRPO trainer (latest) | `runs/rocm_grpo/train_grpo_v15.py` |
| Launchers | `runs/rocm_grpo/run_grpo_v*.sh` (best final: v16c = `run_grpo_v16b.sh` resume chain + `run_grpo_v16c.sh`) |
| Pools | `runs/rocm_grpo/train_pool_wide3.jsonl`, `hard_prompts.jsonl`, `train_pool_mbpp8.jsonl` |
| Pool builders | `runs/rocm_grpo/fetch_more_pool*.py`, `harvest_hard.py`, `build_mbpp8_pool.py` |
| Checkpoint screening | `runs/rocm_grpo/screen_ckpt.py`, `eval_v*.ps1` |
| Locked MBPP-200 | `runs/rocm_grpo/locked_v11.py` |
| Best adapter | `runs/rocm_grpo/checkpoints_v16c/ckpt-final` |
| Adapter GGUF | `runs/rocm_grpo/eval_v16/v16c-final.gguf` |
| Merged full model | `hf/full/` (local) -> `AegeanWorks/ForgeBench-GRPO-1.5B-V1-1912` (HF) |
| Results + leaderboard | `results/T-*.json`, `docs/leaderboard/` |
| Run history | `docs/P0.md` |
