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