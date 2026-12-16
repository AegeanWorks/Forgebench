# ForgeBench usage (v1)

ForgeBench applies a model-edit spec and benchmarks it on **public
reasoning/coding slices** (facts live in tools/context, not the model),
under a hard 60 s cap (55 s internal watchdog). Verdicts from early
stops are `SCREEN_INCOMPLETE`, never converted into claims.

## Commands

```bash
# Pin a public slice (GSM8K/MBPP/HumanEval via HF datasets server) + manifest hash
python -m forgebench fetch --dataset gsm8k --split train --count 200 --out slices/gsm8k-train-200.jsonl

# Instrument qualification (distinctness, headroom, determinism repeat)
python -m forgebench qualify --slice slices/gsm8k-train-200.jsonl --baseline runs/baseline.json

# One-time parent baseline (outside the per-candidate 60 s clock)
python -m forgebench baseline --slice slices/gsm8k-train-200.jsonl --out runs/baseline.json --base-url http://127.0.0.1:8280/v1 --backend-kind http

# One candidate (Gate 0 -> stage-1 screen -> full slice -> verdict)
python -m forgebench run --slice slices/gsm8k-train-200.jsonl --spec runs/spec.json --baseline runs/baseline.json --ledger runs/ledger.jsonl --out runs/result.json --base-url http://127.0.0.1:8280/v1 --backend-kind http

# Bake-off (predeclared candidate list, both divisions)
python -m forgebench bakeoff --slice slices/gsm8k-train-200.jsonl --config runs/bakeoff.json --baseline runs/baseline.json --ledger runs/ledger.jsonl --out-dir results

# Leaderboard (static site from result JSON; fake tier never enters gains)
python -m forgebench board --results results --out site
python -m forgebench ledger --path runs/ledger.jsonl
```

Fake backends (`--backend-kind fake --backend-mode oracle|mixed|wrong|empty`)
exist for pipeline tests only; their tier is `fake` and the board renders
them under "never gains".

## Specs (Gate 0)

```json
{"name": "parent", "kind": "none", "model_id": "qwen2.5-0.5b"}
{"name": "row-edit", "kind": "gguf-patch", "model_id": "qwen2.5-0.5b",
 "tensor": "blk.0.ffn_down.weight", "channel": "down_proj",
 "rows": [80, 81], "dose": 0.5, "quant": "Q8_0"}
```

Q8_0 doses must be exact powers of two; rows cap at 16; channel must
match the tensor. Closed classes (SmolLM2-135M single-neuron FFN) are
refused unless `allow_closed` records a new hypothesis. Experts/LoRA
specs carry `adapter_path` (async-trained candidates; the 60 s clock
starts when the spec is handed to the loop).

## Verdicts and divisions

- `gain_candidate`: dev-slice gain past the ledger-corrected alpha.
  Adoption additionally needs test-slice confirmation + async full suites.
- `no_gain` / `reject` / `SCREEN_INCOMPLETE` / `gate0_reject`: ledgered,
  no leaderboard gain entry.
- Divisions: `single-shot` (standard public protocol) and
  `tool-assisted` (`--tools` CALC rounds and/or `--repair-rounds` code
  test-feedback loops). Never mixed in one score.

## Speed options

- `--concurrency N` (default 1) parallelizes **single-shot** `baseline`, `run` and
  `bakeoff` requests. It is rejected for tool-assisted (`--tools`, `--repair-rounds`)
  and sampled-majority runs, which stay sequential. The server must expose enough
  slots (for llama.cpp, start it with `-np N`).
- `train_lora` defaults to `attn_implementation="sdpa"` and omits the padding
  attention mask. For right-padded causal LM the loss is unchanged (measured
  bit-identical); this is the fast CPU lane. `device` also accepts `"dml"`.


## Training speed and screening

Train a LoRA adapter as a first-class command (one epoch, fast lane, resumable checkpoints):

```bash
python -m forgebench train --model runs/model15-base --data runs/train-single630.jsonl \
  --out runs/ft15-fast-630 --threads 12 --bucket-by-length --save-every 5 --no-merge-model
```

The defaults are the memory-safe lane (batch 2 x grad-accum 4, gradient checkpointing on).
`--no-gradient-checkpointing --batch-size 8 --grad-accum 1` is faster when memory allows.
`--max-steps N` is the pilot cap (still saves `adapter-ep1`); `--resume` continues from
`checkpoint.pt`; `--no-merge-model` skips the multi-GB fp32 copy when only the adapter is
needed. `--device dml` is experimental and slower for this model; use `cpu` (or `cuda` once a
ROCm driver is available).

Measured on this host (i5-14400F, 32 GB, CPU-only; `runs/bench_train_lane.py`):

| lane | 0.5B step (8 examples) | 1.5B step |
|---|---|---|
| 4 threads, gradient checkpointing, batch 2 x accum 4 (old) | 31.4 s | ~150 s |
| 8 threads, gradient checkpointing, batch 2 x accum 4 | 27.1 s | - |
| 8 threads, no checkpointing, batch 8 x accum 1 | 27.0 s | - |
| **12 threads, no checkpointing, batch 8 x accum 1** | **20.8 s** | **52-66 s** |
| length-bucketed batches | 28.6% fewer padded tokens | - |

Recommended lane: `threads=12, batch_size=8, grad_accum=1,
gradient_checkpointing=False, bucket_by_length=True, save_every=5`. The 1.5B run uses
about 7.9 GB RSS, so gradient checkpointing is unnecessary on a 32 GB host. `max_steps=N`
stops after N optimizer steps and still saves `adapter-ep1`; use it for a pilot (for
example 20 steps) before a full dose.

Screening rule: a dev30 `no_gain` is a stop signal. Do not scale the same class or data
volume next: the 300 -> 630 scale-up cost 2.5 h and produced another 0.0 pp null (both
doses are recorded in `docs/P0.md`). A full dose needs a positive pilot signal or a new
hypothesis; the data-volume axis is exhausted at this dose.

## Search & preference harvesting (ADR-003)

Two verified `tool-assisted` code search modes are built into `run`, `bakeoff`, and `harvest`
(sequential only; `--concurrency > 1` is rejected):

- **Entropy-triggered tree search** (`--entropy-branches N --entropy-threshold 0.8`):
  requests `logprobs` on pass-1; if a code item fails, locates the peak-entropy token and
  forks up to `N` top-logprob alternative continuations via `/completions`.
- **Amnesiac frame-breaking repair** (`--repair-rounds 2 --amnesiac-repair`):
  on repair round >= 2, drops prior broken assistant code from chat history and asks for a
  fresh algorithm using only the problem statement and the runtime test error.
- **Preference harvesting** (`forgebench harvest`): collects `(id, prompt, rejected, chosen, method)`
  JSONL pairs from pass-1 failures rescued by entropy tree search and/or amnesiac repair:

```bash
python -m forgebench harvest --slice slices/mbpp-train-60.jsonl --out runs/pairs.jsonl \
  --backend-kind http --base-url http://127.0.0.1:8280/v1 --model qwen2.5-coder-1.5b \
  --entropy-branches 4 --repair-rounds 2 --amnesiac-repair
```